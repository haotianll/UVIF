import copy
from abc import abstractmethod
from typing import Optional

import torch
import torch.nn.functional as F
from mmcv.cnn import build_norm_layer
from mmengine.model import BaseModule
from mmengine.model.weight_init import normal_init
from torch import Tensor, nn

from mmpretrain.registry import MODELS


class BaseVideoHead(BaseModule):
    def __init__(self,
                 loss_module: dict = dict(type='CrossEntropyLoss', loss_weight=1.0),
                 init_cfg: Optional[dict] = None):
        super().__init__(init_cfg=init_cfg)

        if not isinstance(loss_module, nn.Module):
            loss_module = MODELS.build(loss_module)
        self.loss_module = loss_module

    @abstractmethod
    def forward(self, inputs, data_samples=None):
        pass

    def loss(self, cls_score, data_samples=None, target=None, task_name=None, **kwargs):
        if target is None:
            if data_samples is None:
                raise ValueError(data_samples)

            if 'gt_score' in data_samples[0].tasks(task_name):
                target = torch.stack([i.tasks(task_name).gt_score for i in data_samples])
            else:
                target = torch.cat([i.tasks(task_name).gt_label for i in data_samples])

        # compute loss
        losses = dict()
        loss = self.loss_module(cls_score, target, avg_factor=cls_score.size(0), **kwargs)
        losses[f'loss_{task_name}'] = loss
        return losses

    def predict(self, pred, data_samples, task_name=None):
        """Post-process the output of head."""

        if pred.ndim == 3:  # NEW: for video multiple clips
            pred_scores = F.softmax(pred, dim=2)
            pred_scores = pred_scores.mean(dim=1).squeeze(1)
            pred_labels = pred_scores.argmax(dim=1, keepdim=True).detach()
        else:
            pred_scores = F.softmax(pred, dim=1)
            pred_labels = pred_scores.argmax(dim=1, keepdim=True).detach()

        for data_sample, score, label in zip(data_samples, pred_scores, pred_labels):
            sub_data_sample = data_sample.tasks(task_name)
            sub_data_sample.set_pred_score(score).set_pred_label(label)

        return data_samples


@MODELS.register_module()
class VideoClsHead(BaseVideoHead):
    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 fc_norm=False,
                 dropout_ratio=0.,
                 norm_cfg=dict(type='LN', eps=1e-6),
                 init_cfg: dict = dict(type='TruncNormal', layer='Linear', std=0.02),
                 window_size=32,
                 transpose=False,  # for 2D backbone
                 **kwargs):
        super().__init__(init_cfg=init_cfg, **kwargs)
        self.in_channels = in_channels
        self.num_classes = num_classes

        if self.num_classes <= 0:
            raise ValueError(
                f'num_classes={num_classes} must be a positive integer')

        if fc_norm:
            self.fc_norm = build_norm_layer(norm_cfg, in_channels)[1]
        else:
            self.fc_norm = nn.Identity()

        if dropout_ratio != 0.:
            self.dropout = nn.Dropout(p=dropout_ratio)
        else:
            self.dropout = nn.Identity()

        self.fc_cls = nn.Linear(self.in_channels, self.num_classes)

        self.window_size = window_size
        self.transpose = transpose

    def forward_multiple_clips(self, feats, data_samples=None):
        if self.transpose:
            raise NotImplementedError()

        feats = feats.mean(dim=(4, 5))  # B,N,C,T,H,W -> B,N,C,T

        if data_samples is None:
            print('masks is not found in data_samples')
            masks = torch.ones(1, self.window_size).int()
        else:
            masks = torch.stack([i.tasks('video').masks for i in data_samples])  # B, N, T

        B, N = feats.shape[:2]
        feats = feats.reshape(B * N, *feats.shape[2:])
        masks = masks.reshape(B * N, *masks.shape[2:])

        window_size = masks.shape[-1] if self.window_size is None else self.window_size
        if feats.shape[2] != window_size:
            feats = F.interpolate(feats, size=window_size, mode='linear', align_corners=False)

        valid_counts = masks.sum(dim=1).clamp(min=1).unsqueeze(-1)
        feats = feats * masks.unsqueeze(1)
        feats = feats.sum(dim=2) / valid_counts

        pre_logits = self.fc_norm(feats)
        pre_logits = self.dropout(pre_logits)
        cls_score = self.fc_cls(pre_logits)

        cls_score = cls_score.reshape(B, N, -1)
        return cls_score

    def forward(self, feats, data_samples=None) -> torch.Tensor:
        if isinstance(feats, dict):
            feats = feats['video']

        if isinstance(feats, (tuple, list)):
            feats = feats[-1]

        if feats.ndim == 6:
            return self.forward_multiple_clips(feats, data_samples)

        feats = feats.mean(dim=(3, 4))

        if self.transpose:
            feats = feats.transpose(1, 2)  # B, T, C -> B, C, T  for 2D backbone

        if data_samples is None:
            masks = torch.ones(1, self.window_size).int()
        else:
            masks = torch.vstack([i.tasks('video').masks for i in data_samples])

        window_size = masks.shape[1] if self.window_size is None else self.window_size
        if feats.shape[2] != window_size:
            feats = F.interpolate(feats, size=window_size, mode='linear', align_corners=False)

        valid_counts = masks.sum(dim=1).clamp(min=1).unsqueeze(-1)
        feats = feats * masks.unsqueeze(1)
        feats = feats.sum(dim=2) / valid_counts

        pre_logits = self.fc_norm(feats)
        pre_logits = self.dropout(pre_logits)
        cls_score = self.fc_cls(pre_logits)
        return cls_score


@MODELS.register_module()
class VideoClsHeadWithFrames(VideoClsHead):
    def __init__(self,
                 dropout_ratio_frame: float = 0.,
                 **kwargs) -> None:
        super().__init__(**kwargs)

        self.fc_cls_frame = copy.deepcopy(self.fc_cls)

        if dropout_ratio_frame != 0:
            self.dropout_frame = nn.Dropout(p=dropout_ratio_frame)
        else:
            self.dropout_frame = None

        self.avg_pool_frame = nn.AdaptiveAvgPool2d((1, 1))

    def init_weights(self) -> None:
        super().init_weights()
        normal_init(self.fc_cls_frame, std=0.001)

    def forward_frame(self, x: Tensor, **kwargs) -> Tensor:
        if isinstance(x, (tuple, list)):
            x = x[-1]

        if len(x.shape) == 5:
            x = x.flatten(0, 1)  # B, T, C, H, W -> B*T, C, H, W

        if self.avg_pool_frame is not None:
            x = self.avg_pool_frame(x)  # B*T, C, 1, 1

        x = torch.flatten(x, 1)  # B*T, C

        if self.dropout_frame is not None:
            x = self.dropout_frame(x)

        cls_scores = self.fc_cls_frame(x)
        return cls_scores.squeeze(1)
