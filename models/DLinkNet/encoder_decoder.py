import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
# from config import config
from models.DLinkNet.resnet import resnet50, resnet101, resnet152

import matplotlib.pyplot as plt
import numpy as np
from torchvision import models
from functools import partial

import os
bn_eps = 1e-5
bn_momentum = 0.1

from functools import partial

nonlinearity = partial(F.relu, inplace=True)

class Dblock(nn.Module):
    def __init__(self, channel):
        super(Dblock, self).__init__()
        self.dilate1 = nn.Conv2d(channel, channel, kernel_size=3, dilation=1, padding=1)
        self.dilate2 = nn.Conv2d(channel, channel, kernel_size=3, dilation=2, padding=2)
        self.dilate3 = nn.Conv2d(channel, channel, kernel_size=3, dilation=4, padding=4)
        self.dilate4 = nn.Conv2d(channel, channel, kernel_size=3, dilation=8, padding=8)
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if m.bias is not None:
                    m.bias.data.zero_()
                    
    def forward(self, x):
        d1 = nonlinearity(self.dilate1(x))
        d2 = nonlinearity(self.dilate2(d1))
        d3 = nonlinearity(self.dilate3(d2))
        d4 = nonlinearity(self.dilate4(d3))
        return x + d1 + d2 + d3 + d4

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, n_filters):
        super(DecoderBlock, self).__init__()
        # 1x1 Conv 降维/调整通道
        self.conv1 = nn.Conv2d(in_channels, in_channels // 4, 1)
        self.norm1 = nn.BatchNorm2d(in_channels // 4)
        self.relu1 = nonlinearity

        # 转置卷积上采样
        self.deconv2 = nn.ConvTranspose2d(in_channels // 4, in_channels // 4, 3, stride=2, padding=1, output_padding=1)
        self.norm2 = nn.BatchNorm2d(in_channels // 4)
        self.relu2 = nonlinearity

        # 1x1 Conv 恢复通道
        self.conv3 = nn.Conv2d(in_channels // 4, n_filters, 1)
        self.norm3 = nn.BatchNorm2d(n_filters)
        self.relu3 = nonlinearity

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)
        x = self.deconv2(x)
        x = self.norm2(x)
        x = self.relu2(x)
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.relu3(x)
        return x
    
class EncoderNetwork(nn.Module):
    def __init__(self, num_classes, norm_layer=nn.BatchNorm2d, back_bone=None, pretrained_model=None):
        super(EncoderNetwork, self).__init__()
        if back_bone == 101:
            self.backbone = resnet101(pretrained_model, norm_layer=norm_layer,
                                      bn_eps=bn_eps,
                                      bn_momentum=bn_momentum,
                                      deep_stem=True, stem_width=64)
            self.filters = [256, 512, 1024, 2048]
        elif back_bone == 152:
            self.backbone = resnet152(pretrained_model, norm_layer=norm_layer,
                                     bn_eps=bn_eps,
                                     bn_momentum=bn_momentum,
                                     deep_stem=True, stem_width=64)
            self.filters = [256, 512, 1024, 2048]
        else:
            self.backbone = resnet50(pretrained_model, norm_layer=norm_layer,
                                     bn_eps=bn_eps,
                                     bn_momentum=bn_momentum,
                                     deep_stem=True, stem_width=64)
            self.filters = [64, 128, 256, 512]

        # 提取 ResNet 各层
        self.firstconv = self.backbone.conv1
        self.firstbn = self.backbone.bn1
        self.firstrelu = self.backbone.relu
        self.firstmaxpool = self.backbone.maxpool
        self.encoder1 = self.backbone.layer1
        self.encoder2 = self.backbone.layer2
        self.encoder3 = self.backbone.layer3
        self.encoder4 = self.backbone.layer4

        self.business_layer = []
        self.dblock = Dblock(self.filters[3])
        self.business_layer.append(self.dblock)

    def forward(self, data):
        x = self.firstconv(data)
        x = self.firstbn(x)
        x = self.firstrelu(x)
        x = self.firstmaxpool(x)

        # Encoder Layers
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        # Center (Dblock)
        center = self.dblock(e4)

        # 返回列表以支持 U-Net 结构的 Skip Connections
        return [e1, e2, e3, center]


def _l2_normalize(d):
    d_reshaped = d.reshape(d.shape[0], -1, *(1 for _ in range(d.dim() - 2)))
    d = d / (torch.norm(d_reshaped, dim=1, keepdim=True) + 1e-8)
    return d


def get_r_adv_t(x, decoder1, it=1, xi=1e-1, eps=10.0, topology_weight=0.01):
    """
    x: (B, C, H, W)
    gt: (B, H, W)  → ground truth mask
    decoder1: model
    """
    decoder1.eval()
    
    x_detached = x.detach().clone() + 0.0
    with torch.no_grad():
        pred = F.softmax(decoder1.upsample(x_detached)[0], dim=1)  # teacher output

    d = torch.rand(x.shape).sub(0.5).to(x.device)
    d = _l2_normalize(d)

    # loss_fn = soft_dice_cldice(alpha=0.5)


    # ---- Iterative Adversarial Perturbation ----
    for _ in range(it):
        d.requires_grad_()

        pred_hat = decoder1.upsample(x_detached + xi * d)[0]
        logp_hat = F.log_softmax(pred_hat, dim=1)

        adv_distance = F.kl_div(logp_hat, pred, reduction='batchmean', log_target=False)

        # adv_distance = adv_distance - topology_weight * topo_loss
        # adv_distance.backward()

        grad_d = torch.autograd.grad(
            outputs=adv_distance, 
            inputs=d, 
            retain_graph=False
        )[0]


        d = _l2_normalize(grad_d).detach()
    
    r_adv = d * eps

    return r_adv

class upsample(nn.Module):
    def __init__(self, in_channels, out_channels, data_shape, norm_act=nn.BatchNorm2d):
        super(upsample, self).__init__()
        self.data_shape = data_shape
        
        mid_channels = 32
        
        self.last_conv = nn.Sequential(
            nn.ConvTranspose2d(in_channels, mid_channels, kernel_size=4, stride=2, padding=1),
            norm_act(mid_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            norm_act(mid_channels),
            nn.ReLU(inplace=False)
        )
        
        # 最终分类器 (1x1 Conv)
        self.classifier = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x, data_shape=None):

        f = self.last_conv(x)  # 得到特征图 feat
        pred = self.classifier(f) # 得到预测图 pred

        # 动态处理输出尺寸
        if self.training:
            h, w = self.data_shape[0], self.data_shape[1]
        else:
            if data_shape is not None:
                h, w = data_shape[0], data_shape[1]
            else:
                h, w = self.data_shape[0], self.data_shape[1]

        return F.interpolate(pred, size=(h, w), mode='bilinear', align_corners=True), \
               F.interpolate(f, size=(h, w), mode='bilinear', align_corners=True)

class DecoderNetwork(nn.Module):
    def __init__(self, num_classes, data_shape, backbone_filters):
        """
        backbone_filters: 来自 Encoder 的 [c1, c2, c3, c4] 通道列表
        """
        super(DecoderNetwork, self).__init__()
        
        filters = backbone_filters # e.g. [64, 128, 256, 512] for ResNet34
        
        self.decoder4 = DecoderBlock(filters[3], filters[2])
        self.decoder3 = DecoderBlock(filters[2], filters[1])
        self.decoder2 = DecoderBlock(filters[1], filters[0])
        self.decoder1 = DecoderBlock(filters[0], filters[0])

        self.upsample = upsample(in_channels=filters[0], 
                                 out_channels=num_classes, 
                                 data_shape=data_shape,
                                 norm_act=nn.BatchNorm2d)

        self.business_layer = []
        self.business_layer.append(self.decoder4)
        self.business_layer.append(self.decoder3)
        self.business_layer.append(self.decoder2)
        self.business_layer.append(self.decoder1)
        self.business_layer.append(self.upsample)

    def forward(self, features, data_shape=None):
        # 解包 Encoder 特征 [e1, e2, e3, center]
        e1, e2, e3, center = features

        # 逐级解码与融合 (Add)
        d4 = self.decoder4(center) + e3
        d3 = self.decoder3(d4) + e2
        d2 = self.decoder2(d3) + e1
        d1 = self.decoder1(d2)

        # 最终上采样与分类
        pred, feat = self.upsample(d1, data_shape)
        
        return pred, feat


class VATDecoderNetwork(nn.Module):
    def __init__(self, num_classes, data_shape, backbone_filters):
        """
        backbone_filters: 来自 Encoder 的 [c1, c2, c3, c4] 通道列表
        """
        super(VATDecoderNetwork, self).__init__()
        
        filters = backbone_filters  # e.g. [64, 128, 256, 512]
        
        self.decoder4 = DecoderBlock(filters[3], filters[2])
        self.decoder3 = DecoderBlock(filters[2], filters[1])
        self.decoder2 = DecoderBlock(filters[1], filters[0])
        self.decoder1 = DecoderBlock(filters[0], filters[0]) # 输出 d1, 通道数为 filters[0] (如 64)

        self.upsample = upsample(in_channels=filters[0], 
                                 out_channels=num_classes, 
                                 data_shape=data_shape,
                                 norm_act=nn.BatchNorm2d)

        self.business_layer = []
        self.business_layer.append(self.decoder4)
        self.business_layer.append(self.decoder3)
        self.business_layer.append(self.decoder2)
        self.business_layer.append(self.decoder1)
        self.business_layer.append(self.upsample.last_conv)
        self.business_layer.append(self.upsample.classifier)

    def forward(self, features, data_shape=None, t_model=None):

        e1, e2, e3, center = features

        d4 = self.decoder4(center) + e3
        d3 = self.decoder3(d4) + e2
        d2 = self.decoder2(d3) + e1
        d1 = self.decoder1(d2)

        if t_model is not None:
            t_upsample = t_model[0] if isinstance(t_model, (list, tuple)) else t_model.upsample
            
            r_adv = get_r_adv_t(d1, t_upsample, it=1, xi=1e-6, eps=2.0)

            d1 = d1 + r_adv

        pred, feat = self.upsample(d1, data_shape)
        
        return pred, feat


class ASPP(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 dilation_rates=(12, 24, 36),
                 hidden_channels=256,
                 norm_act=nn.BatchNorm2d,
                 pooling_size=None):
        super(ASPP, self).__init__()
        self.pooling_size = pooling_size

        self.map_convs = nn.ModuleList([
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.Conv2d(in_channels, hidden_channels, 3, bias=False, dilation=dilation_rates[0],
                      padding=dilation_rates[0]),
            nn.Conv2d(in_channels, hidden_channels, 3, bias=False, dilation=dilation_rates[1],
                      padding=dilation_rates[1]),
            nn.Conv2d(in_channels, hidden_channels, 3, bias=False, dilation=dilation_rates[2],
                      padding=dilation_rates[2])
        ])
        self.map_bn = norm_act(hidden_channels * 4)

        self.global_pooling_conv = nn.Conv2d(in_channels, hidden_channels, 1, bias=False)
        self.global_pooling_bn = norm_act(hidden_channels)

        self.red_conv = nn.Conv2d(hidden_channels * 4, out_channels, 1, bias=False)
        self.pool_red_conv = nn.Conv2d(hidden_channels, out_channels, 1, bias=False)
        self.red_bn = norm_act(out_channels)

        self.leak_relu = nn.LeakyReLU()

    def forward(self, x):
        # Map convolutions
        out = torch.cat([m(x) for m in self.map_convs], dim=1)
        out = self.map_bn(out)
        out = self.leak_relu(out)       # add activation layer
        out = self.red_conv(out)

        # Global pooling
        pool = self._global_pooling(x)
        pool = self.global_pooling_conv(pool)
        pool = self.global_pooling_bn(pool)
        pool = self.leak_relu(pool)  # add activation layer
        pool = self.pool_red_conv(pool)
        if self.training or self.pooling_size is None:
            pool = pool.repeat(1, 1, x.size(2), x.size(3))

        out += pool
        out = self.red_bn(out)
        out = self.leak_relu(out)  # add activation layer
        return out

    def _global_pooling(self, x):
        if self.training or self.pooling_size is None:
            pool = x.view(x.size(0), x.size(1), -1).mean(dim=-1)
            pool = pool.view(x.size(0), x.size(1), 1, 1)
        else:
            raise NotImplementedError
        return pool


class Head(nn.Module):
    def __init__(self, classify_classes, norm_act=nn.BatchNorm2d, bn_momentum=0.0003):
        super(Head, self).__init__()

        self.classify_classes = classify_classes
        self.aspp = ASPP(2048, 256, [6, 12, 18], norm_act=norm_act)

        self.reduce = nn.Sequential(
            nn.Conv2d(256, 48, 1, bias=False),
            norm_act(48, momentum=bn_momentum),
            nn.ReLU(),
        )
        self.last_conv = nn.Sequential(nn.Conv2d(304, 256, kernel_size=3, stride=1, padding=1, bias=False),
                                       norm_act(256, momentum=bn_momentum),
                                       nn.ReLU(),
                                       nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
                                       norm_act(256, momentum=bn_momentum),
                                       nn.ReLU(),
                                       )

    def forward(self, f_list):
        f = f_list[-1]
        f = self.aspp(f)
        low_level_features = f_list[0]
        low_h, low_w = low_level_features.size(2), low_level_features.size(3)
        low_level_features = self.reduce(low_level_features)
        f = F.interpolate(f, size=(low_h, low_w),
                          mode='bilinear', align_corners=True)
        f = torch.cat((f, low_level_features), dim=1)
        return f


