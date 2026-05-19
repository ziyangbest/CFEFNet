


import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
from einops.einops import rearrange
from timm.models.layers import trunc_normal_
import math
import torch
import torch.nn as nn
import torch.fft
import einops
def rearrange(t, pattern, **kwargs):
    return einops.rearrange(t, pattern, **kwargs)

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)
    

class CrossAttention(nn.Module):
    def __init__(self, dim):
        super(CrossAttention, self).__init__()


        self.to_hidden = nn.Conv2d(dim, dim * 3, kernel_size=1)
        self.to_hidden_dw = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3)
        self.norm = LayerNorm(dim , LayerNorm_type='WithBias')
        self.patch_size = 5
        

    def forward(self, x1, x2,H,W):
        B, N, C = x1.shape

        # Reshape x1 and x2 for patches
        x1 = x1.reshape(B,  C,H,W)
        x2 = x2.reshape(B,  C,H,W)
        # Get queries and keys
        
        
        hidden = self.to_hidden(x1)

        q1, k1, v1 = self.to_hidden_dw(hidden).chunk(3, dim=1)

        hidden2 = self.to_hidden(x2)

        q2, k2, v2 = self.to_hidden_dw(hidden2).chunk(3, dim=1)

        
        
        # Rearrange for patches
        q1_patch = rearrange(q1, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size, patch2=self.patch_size).float()
        q2_patch = rearrange(q2, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size, patch2=self.patch_size).float()
        k1_patch = rearrange(k1, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size, patch2=self.patch_size).float()
        k2_patch = rearrange(k2, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size, patch2=self.patch_size).float()


        # Apply FFT
        q1_fft = torch.fft.rfft2(q1_patch)
        q2_fft = torch.fft.rfft2(q2_patch)
        k1_fft = torch.fft.rfft2(k1_patch)
        k2_fft = torch.fft.rfft2(k2_patch)
        
        ctx1 = torch.fft.irfft2((q1_fft * k2_fft) , s=(self.patch_size, self.patch_size))
        
        ctx2 = torch.fft.irfft2((q2_fft * k1_fft) , s=(self.patch_size, self.patch_size))
        
        ctx1=rearrange(ctx1, 'b c h w patch1 patch2 -> b c (h patch1) (w patch2)', patch1=self.patch_size,
                        patch2=self.patch_size)
        ctx2=rearrange(ctx2, 'b c h w patch1 patch2 -> b c (h patch1) (w patch2)', patch1=self.patch_size,
                        patch2=self.patch_size)
       
        ctx1=self.norm(ctx1)
        ctx2=self.norm(ctx2)
        ctx1=ctx1*v2
        ctx2=ctx2*v1
        ctx1=ctx1.flatten(2).transpose(1, 2).contiguous()
        ctx2=ctx2.flatten(2).transpose(1, 2).contiguous()
        
        return ctx1, ctx2


class CrossPath(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.cross_attn = CrossAttention(dim)

    def forward(self, x1, x2,H,W):
        v1, v2= self.cross_attn(x1, x2,H,W) 
    
        out=v1+v2+x1+x2
        return out




class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x



class ChannelEmbed1(nn.Module):
    def __init__(self, in_channels, out_channels,  norm_layer=nn.BatchNorm2d):
        super(ChannelEmbed1, self).__init__()
        self.out_channels = out_channels
        self.channel_embed = nn.Sequential(
            Residual(nn.Sequential(
                        nn.Conv2d(in_channels, in_channels // 4, kernel_size=(1, 1)),
                         nn.Conv2d(in_channels//4, in_channels//4, kernel_size=(3, 3), groups=in_channels//4, stride=1, padding=1),
                        nn.GELU(),
                        
                        nn.Conv2d(in_channels // 4, in_channels, kernel_size=(1, 1)),
                ))
            
        )
        self.norm = norm_layer(out_channels)

    def forward(self, x):
        x = self.channel_embed(x)
        out = self.norm(x)
        return out
    

class transformer(nn.Module):
    def __init__(self, dim,   norm_layer=nn.BatchNorm2d):
        super().__init__()
        self.cross = CrossPath(dim=dim)
        self.channel_emb = ChannelEmbed1(in_channels=dim , out_channels=dim,
                                        norm_layer=norm_layer)
        self.apply(self._init_weights)


    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x1, x2):

        B, C, H, W = x1.shape
        x1 = x1.flatten(2).transpose(1, 2)
        x2 = x2.flatten(2).transpose(1, 2)
        x1 = self.cross(x1, x2,H,W)  
        B, N, _C = x1.shape
        x1 = x1.permute(0, 2, 1).reshape(B, _C, H, W).contiguous()

        merge = x1
        merge = self.channel_emb(merge)

        return merge
