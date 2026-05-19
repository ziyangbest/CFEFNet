



import torch
import torch.nn as nn
class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6

class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)



# 深度可分离卷积
class DSC(nn.Module):
    def __init__(self, inchannels, outchannels, kenelsize, padding, dilation):
        super(DSC, self).__init__()
        self.depthwiseConv = nn.Conv2d(inchannels, inchannels, kenelsize, groups=inchannels, padding=padding, dilation=dilation)
        self.pointwiseConv = nn.Conv2d(inchannels, outchannels, 1)
        self.BN = nn.BatchNorm2d(outchannels)
        self.relu = nn.ReLU()
    def forward(self, x):
        x = self.depthwiseConv(x)
        x = self.pointwiseConv(x)
        x = self.relu(self.BN(x))
        return x

class ELA(nn.Module):
    def __init__(self, in_channels, phi):
        super(ELA, self).__init__()
        '''
        ELA-T 和 ELA-B 设计为轻量级，非常适合网络层数较少或轻量级网络的 CNN 架构
        ELA-B 和 ELA-S 在具有更深结构的网络上表现最佳
        ELA-L 特别适合大型网络。
        '''
        Kernel_size = {'T': 5, 'B': 7, 'S': 5, 'L': 7}[phi]
        groups = {'T': in_channels, 'B': in_channels, 'S': in_channels//8, 'L': in_channels//8}[phi]
        num_groups = {'T': 32, 'B': 16, 'S': 16, 'L': 16}[phi]
        pad = Kernel_size//2
        self.con1 = nn.Conv1d(in_channels, in_channels, kernel_size=Kernel_size, padding=pad, groups=groups, bias=False)
        self.GN = nn.GroupNorm(num_groups, in_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input):
        b, c, h, w = input.size()
        x_h = torch.mean(input, dim=3, keepdim=True).view(b,c,h)
        x_w = torch.mean(input, dim=2, keepdim=True).view(b,c,w)
        x_h = self.con1(x_h)    # [b,c,h]
        x_w = self.con1(x_w)    # [b,c,w]
        x_h = self.sigmoid(self.GN(x_h)).view(b, c, h, 1)   # [b, c, h, 1]
        x_w = self.sigmoid(self.GN(x_w)).view(b, c, 1, w)   # [b, c, 1, w]
        return x_h * x_w * input
   

class SAFI(nn.Module):
    def __init__(self, inchanel):
        super(SAFI, self).__init__()
        self.conv0 = DSC(inchannels=inchanel, outchannels=inchanel // 4, kenelsize=3, padding=1, dilation=1)
        self.conv1 = DSC(inchannels=inchanel, outchannels=inchanel // 4, kenelsize=3, padding=2, dilation=2)
        self.conv2 = DSC(inchannels=inchanel, outchannels=inchanel // 4, kenelsize=3, padding=3, dilation=3)
        self.conv3 = DSC(inchannels=inchanel, outchannels=inchanel // 4, kenelsize=3, padding=4, dilation=4)
        self.conv4 = DSC(inchannels=inchanel, outchannels=inchanel // 4, kenelsize=3, padding=9, dilation=9)
        self.merge = nn.Sequential(
            nn.Conv2d(inchanel*2, inchanel, 1, 1),
            nn.BatchNorm2d(num_features=inchanel),
            nn.ReLU(inplace=True)
        )
        self.ela= ELA(in_channels=inchanel, phi='B')

    def forward(self,x,y):
        addition=x+y
        mulation=x*y
        input=torch.cat([addition, mulation], dim=1)
        input=self.merge(input)
        res=input
        d1 = self.conv0(input)
        d2 = self.conv1(input)
        d3 = self.conv2(input)
        d4 = self.conv3(input)
        out = torch.cat((d1, d2, d3, d4), dim=1)
        temp=out+self.ela(res)
        return temp

 