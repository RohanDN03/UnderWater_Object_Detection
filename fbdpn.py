from collections import OrderedDict
import math
import torch
import torch.nn as nn
from torch.nn import functional as F

# Fixed imports for your folder structure
from resnet50_backbone import ResNet50
from swim_transformer import SwinTransformerBlock
from einops import rearrange

#   1*1 Conv with ReLU
class Conv_1x1(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, 1),
            nn.LeakyReLU(0.1),
        )
    def forward(self, x):
        return self.conv(x)

#   1*1 Conv without ReLU
class Conv_1x1_noReLU(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, 1)
    def forward(self, x):
        return self.conv(x)

#   Conv-BN-ReLU
def conv2d(filter_in, filter_out, kernel_size):
    pad = (kernel_size - 1) // 2 if kernel_size else 0
    return nn.Sequential(OrderedDict([
        ("conv", nn.Conv2d(filter_in, filter_out, kernel_size, stride=1, padding=pad, bias=False)),
        ("bn", nn.BatchNorm2d(filter_out)),
        ("relu", nn.LeakyReLU(0.1)),
    ]))

# Conv-BN without ReLU
def conv2d_noreLu(filter_in, filter_out, kernel_size):
    pad = (kernel_size - 1) // 2 if kernel_size else 0
    return nn.Sequential(OrderedDict([
        ("conv", nn.Conv2d(filter_in, filter_out, kernel_size, stride=1, padding=pad, bias=False)),
        ("bn", nn.BatchNorm2d(filter_out)),
    ]))

# ----------------- NSFBM -----------------
class NSFBM(nn.Module):
    def __init__(self, channels, resolutions:tuple, resolution):
        super(NSFBM,self).__init__()
        self.channels = channels
        self.resolution = resolution
        self.STB1 = SwinTransformerBlock(channels, resolutions, 4)
        self.STB2 = SwinTransformerBlock(channels, resolutions, 4)
        self.conv1x1_attention = Conv_1x1(channels * 2, channels)
        self.conv1x1_out = conv2d(channels * 2, channels, 1)
        self.fc_attention = nn.Linear(channels, channels)

    def Interaction_Branch(self, Fa_reshape, Fb_reshape):
        fu1_tf = self.STB1(Fa_reshape)
        fu2_tf = self.STB2(Fb_reshape)
        fu1_tf_reshape = rearrange(fu1_tf, 'b (h w) c -> b h w c', h=self.resolution, w=self.resolution)
        fu2_tf_reshape = rearrange(fu2_tf, 'b (h w) c -> b h w c', h=self.resolution, w=self.resolution)
        fu1_fu2 = (torch.cat((fu1_tf_reshape, fu2_tf_reshape), dim=3)).permute(0, 3, 1, 2)
        return self.conv1x1_attention(fu1_fu2)
    
    def correlation(self, Fa, Fb):
        return Fa * Fb

    def Correlation_Branch(self, x):
        GAP_x = torch.mean(torch.mean(x, dim=2, keepdim=True), dim=3, keepdim=True)
        fc = torch.relu(self.fc_attention(GAP_x.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        return x * fc
        
    def forward(self, Fa, Fb):
        Fa_reshape = rearrange(Fa, 'b c h w -> b (h w) c')
        Fb_reshape = rearrange(Fb, 'b c h w -> b (h w) c')
        Interaction_Branch_out = self.Interaction_Branch(Fa_reshape, Fb_reshape)
        correlation_out = self.correlation(Fa, Fb)
        attention_out = self.Correlation_Branch(correlation_out)
        out = self.conv1x1_out(torch.cat((Interaction_Branch_out, attention_out), dim=1))
        return out

# ----------------- CSFDM / CNN -----------------
class CNN1(nn.Module):
    def __init__(self, channel, map_size, pad):
        super(CNN1,self).__init__()
        self.weight = nn.Parameter(torch.ones(channel,channel,map_size,map_size),requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(channel),requires_grad=False)
        self.pad = pad
        self.norm = nn.BatchNorm2d(channel)
        self.relu = nn.ReLU()

    def forward(self,x):
        out = F.conv2d(x, self.weight, self.bias, stride=1, padding=self.pad)
        out = self.norm(out)
        out = self.relu(out)
        return out

class CSFDM(nn.Module):
    def __init__(self, CSFDM_out_Channel:int, conv_3, conv_5):
        super().__init__()
        self.conv_3 = conv_3
        self.conv_5 = conv_5
        self.out_deal = nn.Sequential(
            nn.Conv2d(CSFDM_out_Channel, CSFDM_out_Channel, kernel_size=3, padding=1),
            nn.BatchNorm2d(CSFDM_out_Channel), 
            nn.LeakyReLU(inplace=True))
        
    def forward(self, Bi, Bj, size_Bi:list):
        Bj_up = F.interpolate(Bj, size=size_Bi, mode='bilinear')
        Bi_map1 = self.conv_3(Bi)
        Bj_up_map1 = self.conv_3(Bj_up)
        Bi_map2 = self.conv_5(Bi)
        Bj_up_map2 = self.conv_5(Bj_up)
        return self.out_deal(abs(Bj_up - Bi) + abs(Bj_up_map1 - Bi_map1) + abs(Bj_up_map2 - Bi_map2))

# ----------------- FBDPN -----------------
class FBDPN(nn.Module):
    def __init__(self, anchors_mask, num_classes, pretrained=False):
        super(FBDPN, self).__init__()

        # ---------------- Head layer sizes ----------------
        self.last_layers_number0 = len(anchors_mask[0]) * (num_classes + 5)
        self.last_layers_number1 = len(anchors_mask[1]) * (num_classes + 5)
        self.last_layers_number2 = len(anchors_mask[2]) * (num_classes + 5)

        # Backbone conv
        self.Bb_Conv0 = conv2d(256, 64, 3)
        self.Bb_Conv1 = conv2d(512, 64, 3)
        self.Bb_Conv2 = conv2d(1024, 64, 3)
        self.Bb_Conv3 = conv2d(2048, 64, 3)

        # NSFBM
        self.NSFBM1  = NSFBM(64, (80, 80), 80)
        self.NSFBM2  = NSFBM(64, (40, 40), 40)
        self.NSFBM3  = NSFBM(64, (20, 20), 20)

        # CSFDM
        self.conv_3_1 = CNN1(64, 3, 1)
        self.conv_5_1 = CNN1(64, 5, 2)
        self.conv_3_2 = CNN1(64, 3, 1)
        self.conv_5_2 = CNN1(64, 5, 2)
        self.conv_3_3 = CNN1(64, 3, 1)
        self.conv_5_3 = CNN1(64, 5, 2)
        self.CSFDM1 = CSFDM(64, self.conv_3_1, self.conv_5_1)
        self.CSFDM2 = CSFDM(64, self.conv_3_2, self.conv_5_2)
        self.CSFDM3 = CSFDM(64, self.conv_3_3, self.conv_5_3)

        # DFCM
        self.DFCM_weights1 = nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 2.0, 3.0]), requires_grad=True)
        self.DFCM_weights2 = nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 2.0]), requires_grad=True)
        self.DFCM_weights3 = nn.Parameter(torch.tensor([1.0, 1.0, 1.0]), requires_grad=True)

        # FBDPN Conv
        self.FBDPN_Conv1 = conv2d(64, 64, 3)
        self.FBDPN_Conv2 = conv2d(64, 64, 3)
        self.FBDPN_Conv3 = conv2d(64, 64, 3)

        # Head prediction
        self.predict1 = Conv_1x1_noReLU(64, self.last_layers_number0)
        self.predict2 = Conv_1x1_noReLU(64, self.last_layers_number1)
        self.predict3 = Conv_1x1_noReLU(64, self.last_layers_number2)

        # Backbone
        self.Backbone = ResNet50()

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, x):
        Backbone_out = self.Backbone(x)
        Backbone_out0 = self.Bb_Conv0(Backbone_out[0])
        Backbone_out1 = self.Bb_Conv1(Backbone_out[1])
        Backbone_out2 = self.Bb_Conv2(Backbone_out[2])
        Backbone_out3 = self.Bb_Conv3(Backbone_out[3])

        # Interpolations
        Backbone_out0_1 = F.interpolate(Backbone_out0, size=[80, 80], mode='bilinear')
        Backbone_out1_2 = F.interpolate(Backbone_out1, size=[40, 40], mode='bilinear')
        Backbone_out1_3 = F.interpolate(Backbone_out1, size=[20, 20], mode='bilinear')
        Backbone_out2_1 = F.interpolate(Backbone_out2, size=[80, 80], mode='bilinear')
        Backbone_out2_3 = F.interpolate(Backbone_out2, size=[20, 20], mode='bilinear')
        Backbone_out3_1 = F.interpolate(Backbone_out3, size=[80, 80], mode='bilinear')
        Backbone_out3_2 = F.interpolate(Backbone_out3, size=[40, 40], mode='bilinear')

        # NSFBM
        NSFBM_1 = self.NSFBM1(Backbone_out0_1, Backbone_out1) + Backbone_out1
        NSFBM_2 = self.NSFBM2(Backbone_out1_2, Backbone_out2) + Backbone_out2
        NSFBM_3 = self.NSFBM3(Backbone_out2_3, Backbone_out3) + Backbone_out3

        # CSFDM
        CSFDM_B1_B2 = self.CSFDM1(NSFBM_1, NSFBM_2, [80, 80])
        CSFDM_B1_B3
