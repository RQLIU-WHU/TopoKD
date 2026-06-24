import torch
import torch.nn as nn
from models.DLinkNet.encoder_decoder import EncoderNetwork, DecoderNetwork, VATDecoderNetwork

class TopoKD_Inference(nn.Module):
    """
    TopoKD Simplified version exclusively for inference.
    All training-specific modules (AKDM, CADT, TA-VAT losses) are removed.
    """
    def __init__(self, num_classes, config):
        super(TopoKD_Inference, self).__init__()

        self.encoder1 = EncoderNetwork(
            num_classes=num_classes, norm_layer=nn.BatchNorm2d,
            pretrained_model=None, back_bone=config['static_teacher']['resnet']
        )
        self.decoder1 = DecoderNetwork(
            num_classes=num_classes, data_shape=config.get('data_h_w', None),
            backbone_filters=config['static_teacher']['backbone_filters']
        )

        self.encoder2 = EncoderNetwork(
            num_classes=num_classes, norm_layer=nn.BatchNorm2d,
            pretrained_model=None, back_bone=config['dynamic_teacher']['resnet']
        )
        self.decoder2 = DecoderNetwork(
            num_classes=num_classes, data_shape=config.get('data_h_w', None),
            backbone_filters=config['dynamic_teacher']['backbone_filters']
        )
        
        self.encoder_s = EncoderNetwork(
            num_classes=num_classes, 
            norm_layer=nn.BatchNorm2d,
            pretrained_model=None, 
            back_bone=config['student']['resnet']
        )
        
        self.decoder_s = VATDecoderNetwork(
            num_classes=num_classes, 
            data_shape=config.get('data_h_w', None),
            backbone_filters=config['student']['backbone_filters']
        )

    def forward(self, x):

        data_shape = x.shape[-2:]
        
        features_s = self.encoder_s(x)
        
        pred_s, _ = self.decoder_s(features_s, data_shape=data_shape, t_model=None)
        
        return pred_s