import torch.nn
from itertools import chain
from Base.base_model import BaseModel
from models.DLinkNet.encoder_decoder import *
from Utils.losses import *
from Utils.cldice import soft_dice_cldice
import cv2
from models.AKDM import *

res_net = "models/DLinkNet/Backbones/pretrained/resnet{}.pth"


class TopoKD(BaseModel):
    def __init__(self, num_classes, config, sup_loss=None, cons_w_unsup=None, ignore_index=None,
                 pretrained=True, beta=0.05):
        super(TopoKD, self).__init__()
        self.encoder1 = EncoderNetwork(num_classes=num_classes, norm_layer=nn.BatchNorm2d,
                                       pretrained_model=res_net.format(str(config['static_teacher']['resnet'])), back_bone=config['static_teacher']['resnet'])
        self.decoder1 = DecoderNetwork(num_classes=num_classes, data_shape=config['data_h_w'],backbone_filters=config['static_teacher']['backbone_filters'])
        self.encoder2 = EncoderNetwork(num_classes=num_classes, norm_layer=nn.BatchNorm2d, pretrained_model=res_net.format(str(config['dynamic_teacher']['resnet'])), back_bone=config['dynamic_teacher']['resnet'])
        self.decoder2 = DecoderNetwork(num_classes=num_classes, data_shape=config['data_h_w'],backbone_filters=config['dynamic_teacher']['backbone_filters'])
        self.encoder_s = EncoderNetwork(num_classes=num_classes, norm_layer=nn.BatchNorm2d,
                                        pretrained_model=res_net.format(str(config['student']['resnet'])),
                                        back_bone=config['student']['resnet'])
        self.decoder_s = VATDecoderNetwork(num_classes=num_classes, data_shape=config['data_h_w'],backbone_filters=config['student']['backbone_filters'])
        self.mode = "semi" if config['semi'] else "sup"
        self.sup_loss = sup_loss
        self.ignore_index = ignore_index
        self.unsup_loss_w = cons_w_unsup
        bg_init = config.get('bg_init_th', 0.8)
        road_init = config.get('road_init_th', 0.5)
        uncer_th = config.get('uncer_th', 0.6)
        self.unsuper_loss = CADTLoss(num_classes=2, alpha=0.996, 
                 bg_init_th=bg_init, road_init_th=road_init, uncer_th=uncer_th)
        self.loss_fn = soft_dice_cldice(alpha=0.5)
        self.beta = beta
        self.akdm = AKDM(in_channels_enc=2048, in_channels_dec=32)


    def freeze_teachers_parameters(self):
        for p in self.encoder1.parameters():
            p.requires_grad = False
        for p in self.decoder1.parameters():
            p.requires_grad = False

        for p in self.encoder2.parameters():
            p.requires_grad = False
        for p in self.decoder2.parameters():
            p.requires_grad = False

        self.encoder1.eval()
        self.decoder1.eval()
        self.encoder2.eval()
        self.decoder2.eval()
    

    def forward(self, x_sl=None, target_sl=None, x_tl=None, target_tl=None, x_ul=None, target_ul=None, curr_iter=None, epoch=None, warm_up=False):
        
        data_shape = x_sl.shape[-2:]
        curr_losses = {}
        bs_sl = x_sl.shape[0]

        with torch.no_grad():
            features_t_sl = self.encoder1(x_sl)
            pred_t_sl, feat_t_dec_sl = self.decoder1(features_t_sl, data_shape=data_shape)
            self.akdm.update_queues(feat_t_dec_sl, target_sl)

        features_s_sl = self.encoder_s(x_sl)
        
        features_fused_sl = self.akdm.forward_encoder(features_s_sl, features_t_sl)
        
        # 解码源域融合特征
        pred_s_sl, feat_s_dec_sl = self.decoder_s(
            features_fused_sl, data_shape=data_shape, t_model=None
        )
        
        loss_sup = self.sup_loss(pred_s_sl, target_sl, ignore_index=self.ignore_index)

        if x_tl is not None and target_tl is not None:
            features_s_tl = self.encoder_s(x_tl)

            pred_s_tl, feat_s_dec_tl = self.decoder_s(
                features_s_tl, data_shape=data_shape, t_model=None
            )
            
            loss_sup_tl = self.sup_loss(pred_s_tl, target_tl, ignore_index=self.ignore_index)
            loss_sup = loss_sup + loss_sup_tl

        curr_losses['loss_sup'] = loss_sup

        if x_ul is not None:
            features_s_ul = self.encoder_s(x_ul)
        
            pred_s_ul, _ = self.decoder_s(
                features_s_ul, data_shape=data_shape, t_model=[self.decoder2]
            )

        loss_akdm_cl = self.akdm.compute_contrastive_loss(
            feat_s_dec=feat_s_dec_sl, # 仅使用经过 AKDM 增强的源域解码特征
            logits_s=pred_s_sl, 
            target=target_sl
        )
        curr_losses['loss_akdm'] = loss_akdm_cl

        loss_cadt = torch.tensor(0.0, device=x_sl.device)
        if x_ul is not None and target_ul is not None:
            loss_cadt = self.unsuper_loss(
                logits_s=pred_s_ul, 
                logits_dt=target_ul  
            )
            
            unsup_weight = self.unsup_loss_w(epoch=epoch, curr_iter=curr_iter)
            loss_cadt = loss_cadt * unsup_weight
            
            curr_losses['loss_cadt'] = loss_cadt

        total_loss = loss_sup + (self.beta * loss_akdm_cl) + loss_cadt

        current_thres = self.unsuper_loss.thres.clone().detach()

        outputs = {'sup_pred': pred_s_tl, 'unsup_pred': pred_s_ul,
            'cadt_thres': current_thres}

        return total_loss, curr_losses, outputs

    def get_other_params(self, id):
        if id == 1:
            return chain(self.encoder1.get_module_params(), self.decoder1.parameters())
        elif id == 2:
            return chain(self.encoder2.get_module_params(), self.decoder2.parameters())
        else:
            return chain(self.encoder_s.get_module_params(), self.decoder_s.parameters())

    def get_backbone_params(self, id):
        if id == 1:
            return self.encoder1.get_backbone_params()
        elif id == 2:
            return self.encoder2.get_backbone_params()
        else:
            return self.encoder_s.get_backbone_params()


