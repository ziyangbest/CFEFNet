import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_
import math
from thop import clever_format, profile
import torch.nn.functional as F

    
class BFE(nn.Module):
    def __init__(self, dim, reduction=1):
        super(BFE, self).__init__()
        self.dim = dim
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  #GMP
        self.max_pool = nn.AdaptiveMaxPool2d(1)  #GAP
        self.mlp=nn.Sequential(
            nn.Linear(self.dim , self.dim * 4 // reduction),
            nn.ReLU(inplace=True),

            nn.Linear(self.dim * 4 // reduction, self.dim )
            )

    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        
        rt=x1-x2
        rt_avg = self.avg_pool(rt).view(B, self.dim )
        rt_max = self.max_pool(rt).view(B, self.dim )
        rt_pool = rt_avg+rt_max
        rt_w=self.mlp(rt_pool).view(B, self.dim,1,1)

        tr=x2-x1
        tr_avg = self.avg_pool(tr).view(B, self.dim )
        tr_max = self.max_pool(tr).view(B, self.dim )
        tr_pool = tr_avg+tr_max
        tr_w=self.mlp(tr_pool).view(B, self.dim,1,1)
        
        main_out = x1 + x2 * tr_w
        aux_out = x2 + rt_w* x1
        return main_out,aux_out


