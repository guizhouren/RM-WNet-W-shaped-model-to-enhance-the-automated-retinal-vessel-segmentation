from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class channel_attention(nn.Module):
    def __init__(self,channel,ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel,channel//ratio,False),
            nn.ReLU(),
            nn.Linear(channel//ratio,channel,False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self,x):
        b,c,h,w = x.size()
        avg_pool_out = self.avg_pool(x).view([b,c])
        max_pool_out = self.max_pool(x).view([b,c])

        max_fc_out = self.fc(max_pool_out)
        avg_fc_out = self.fc(avg_pool_out)

        out = max_fc_out+avg_fc_out
        out = self.sigmoid(out).view([b,c,1,1])
        return out*x


class ECA_block(nn.Module):
    def __init__(self,channel,gamma=2,b=1):
        super().__init__()
        kernel_size = int(abs((math.log(channel,2)+b)/gamma))
        kernel_size = kernel_size if kernel_size %2 else kernel_size+1
        padding = kernel_size//2

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1,1,kernel_size,padding=padding,bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self,x):
        b,c,h,w = x.size()

        avg = self.avg_pool(x).view([b,1,c])
        out =self.conv(avg)
        out = self.sigmoid(out).view([b,c,1,1])
        return out*x


class spatial_attetnion(nn.Module):
    def __init__(self,kernel_size=7):
        super().__init__()
        padding = 7//2
        self.conv = nn.Conv2d(2,1,kernel_size,1,padding,bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self,x):
        b,c,h,w = x.size()
        max_pool_out,_ = torch.max(x,dim=1,keepdim=True)
        mean_pool_out = torch.mean(x,dim=1,keepdim=True)
        pool_out = torch.cat([max_pool_out,mean_pool_out],dim=1)
        out = self.conv(pool_out)
        out = self.sigmoid(out)
        return out*x


class Cbam(nn.Module):
    def __init__(self,channel,ratio=16,kernel_size=7):
        super().__init__()
        self.eca = ECA_block(channel)
        self.senet = channel_attention(channel,ratio)
        self.spacial_attention = spatial_attetnion(kernel_size)

    def forward(self,x):
        #x = self.eca(x)
        x = self.spacial_attention(x)
        #x = self.senet(x)
        x = self.eca(x)
        return x

class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        if mid_channels is None: # 如果中间mid_channels为None,则使用out_channels代替
            mid_channels = out_channels
        super(DoubleConv, self).__init__(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

class Res_Block(nn.Module):
    def __init__(self,in_channels,out_channels,mid_channels=None):
        super().__init__()
        self.double_conv = DoubleConv(in_channels,out_channels,mid_channels)
        self.tran_conv = nn.Conv2d(in_channels,out_channels,kernel_size=1,padding=0)
        self.cbam = Cbam(out_channels)

    def forward(self,x):
        x1 = self.double_conv(x)
        x = self.tran_conv(x)
        x = self.cbam(x)
        return F.relu(x+x1)


class Down(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__(
            nn.MaxPool2d(2, stride=2),
            Res_Block(in_channels, out_channels)
        )


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()
        #self.spa = spatial_attetnion()
        self.cbam =Cbam(in_channels//2)
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = Res_Block(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = Res_Block(in_channels, out_channels)


    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # [N, C, H, W]
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        # padding_left, padding_right, padding_top, padding_bottom
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        x2 = self.cbam(x2)
        #x2 = self.spa(x2)
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x


class OutConv(nn.Sequential):
    def __init__(self, in_channels, num_classes):
        super(OutConv, self).__init__(
            nn.Conv2d(in_channels, num_classes, kernel_size=1)
        )


class RWANet(nn.Module):
    def __init__(self,
                 in_channels: int = 1,
                 num_classes: int = 2,
                 bilinear: bool = True,
                 base_c: int = 64):
        super(RWANet, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear

        self.in_conv = Res_Block(in_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor)
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.out_conv = OutConv(base_c, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.out_conv(x)
        logits = F.softmax(logits,dim=1)

        return logits