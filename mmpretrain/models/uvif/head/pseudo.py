import random
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule

from mmpretrain.registry import MODELS


# pseudo labeling
@MODELS.register_module()
class VideoPseudoLabeling(BaseModule):
    def __init__(self,
                 loss_pseudo_module=dict(type='CrossEntropyLoss', loss_weight=1.0),
                 transpose_feat=False,  # BCTHW -> BTCHW (standard input)
                 **kwargs):
        super().__init__(**kwargs)

        if not isinstance(loss_pseudo_module, nn.Module):
            loss_pseudo_module = MODELS.build(loss_pseudo_module)
        self.loss_pseudo_module = loss_pseudo_module
        self.transpose_feat = transpose_feat

    def loss(self, inputs: torch.Tensor, data_samples: Optional[list] = None, decoder_modules=None, **kwargs):
        if isinstance(inputs, list):
            inputs = inputs[1]

        feats = inputs['video']
        feats_weak = inputs['video_weak']

        if self.transpose_feat:
            feats = tuple([x.transpose(1, 2) for x in feats])
            feats_weak = tuple([x.transpose(1, 2) for x in feats_weak])

        frame_logits = decoder_modules['video'].forward_frame(feats)

        losses = dict()

        with torch.no_grad():
            feats_weak = tuple([x.contiguous().view((-1,) + x.shape[2:]) for x in feats_weak])
            pseudo_labels = decoder_modules['image'](feats_weak)
            pseudo_labels = torch.softmax(pseudo_labels, dim=1)

        losses['loss_pseudo'] = self.loss_pseudo_module(frame_logits, pseudo_labels.detach())
        return losses


# pseudo labeling + feature alignment
@MODELS.register_module()
class VideoPseudoLabelingV2(BaseModule):
    def __init__(self,
                 loss_pseudo_module=dict(type='CrossEntropyLoss', loss_weight=1.0),
                 loss_align_module=dict(type='CrossEntropyLoss', loss_weight=0.5),
                 transpose_feat=False,  # BCTHW -> BTCHW
                 align_mode='image_biased',
                 align_index=(0, 2),
                 num=64,
                 fake_tau=0.9,
                 **kwargs):
        super().__init__(**kwargs)

        self.loss_pseudo_module = MODELS.build(loss_pseudo_module)
        self.loss_align_module = MODELS.build(loss_align_module)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.transpose_feat = transpose_feat

        assert align_mode in ['image_biased', 'video_biased', 'unbiased']
        self.align_mode = align_mode
        self.align_index = align_index
        self.num = num
        self.fake_tau = fake_tau
        self.samples_list = ['real_image', 'fake_image', 'real_frame', 'fake_frame']

    def process_inputs(self, inputs, data_samples):
        if isinstance(inputs, list):
            feats = inputs[1]['video']
            feats_weak = inputs[1]['video_weak']
            feats_image = inputs[0]
        elif isinstance(inputs, dict):
            feats = inputs['video']
            feats_weak = inputs['video_weak']
            feats_image = inputs['image']

        if self.transpose_feat:
            feats = tuple(x.transpose(1, 2) for x in feats)
            feats_weak = tuple([x.transpose(1, 2) for x in feats_weak])
            feats_image = tuple(x.transpose(1, 2) for x in feats_image)

        T = feats[-1].shape[1]

        feats = tuple(x.flatten(0, 1) for x in feats)
        feats_weak = tuple(x.flatten(0, 1).contiguous() for x in feats_weak)
        feats_image = tuple(x.flatten(0, 1) for x in feats_image) if feats_image[0].ndim == 5 else feats_image

        if isinstance(data_samples, list):
            image_labels = torch.cat([i.tasks('image').gt_label for i in data_samples[0]])
            labels_video = torch.cat([i.tasks('video').gt_label for i in data_samples[1]])
        elif isinstance(data_samples, dict):
            image_labels = torch.cat([i.tasks('image').gt_label for i in data_samples['image']])
            labels_video = torch.cat([i.tasks('video').gt_label for i in data_samples['video']])

        labels = labels_video.repeat_interleave(T)

        return feats, feats_weak, feats_image, labels, image_labels

    def get_samples(self, mix_feats, frame_labels, pseudo_labels, feats_image, image_labels):
        feats = []
        labels = []
        sources = []

        if 'real_image' in self.samples_list:
            mask = image_labels == 0
            feats.append(feats_image[mask])
            labels.append(F.one_hot(image_labels[mask], num_classes=2).float())
            sources.append(image_labels.new_zeros(image_labels[mask].size(0)))

        if 'fake_image' in self.samples_list:
            mask = image_labels == 1
            feats.append(feats_image[mask])
            labels.append(F.one_hot(image_labels[mask], num_classes=2).float())
            sources.append(image_labels.new_zeros(image_labels[mask].size(0)))

        if 'real_frame' in self.samples_list:
            mask = frame_labels == 0
            index = mask.nonzero(as_tuple=True)[0]
            if index.numel() > 0:
                index = index[
                    torch.topk(pseudo_labels[index, 0], k=min(self.num // 2, index.numel()), largest=True).indices]
                feats.append(mix_feats[index])
                labels.append(pseudo_labels[index])
                sources.append(frame_labels.new_ones(index.size(0)))

        if 'fake_frame' in self.samples_list:
            mask = (frame_labels == 1) & (pseudo_labels[:, 1] > self.fake_tau)
            index = mask.nonzero(as_tuple=True)[0]
            if index.numel() > 0:
                index = index[
                    torch.topk(pseudo_labels[index, 1], k=min(self.num // 2, index.numel()), largest=True).indices]
                feats.append(mix_feats[index])
                labels.append(pseudo_labels[index])
                sources.append(frame_labels.new_ones(index.size(0)))

        feats = torch.cat(feats, dim=0)
        labels = torch.cat(labels, dim=0)
        sources = torch.cat(sources, dim=0)
        return feats, labels, sources

    def loss(self, inputs, data_samples, decoder_modules=None, extract_feat_intermediate=None, **kwargs):

        feats_frame, feats_frame_weak, feats_image, frame_labels, image_labels \
            = self.process_inputs(inputs, data_samples)

        losses = dict()

        # pseudo labeling
        logits = decoder_modules['video'].forward_frame(feats_frame)

        with torch.no_grad():
            pseudo_labels = decoder_modules['image'](feats_frame_weak)
            pseudo_labels = torch.softmax(pseudo_labels, dim=1)

        losses[f'loss_pseudo'] = self.loss_pseudo_module(logits, pseudo_labels.detach())

        # feature alignment
        index = random.randint(*self.align_index)
        feats_frame, feats_image = feats_frame[index], feats_image[index]

        feats, labels, sources = self.get_samples(feats_frame, frame_labels, pseudo_labels, feats_image, image_labels)

        if feats.size(0) == 0 or (sources == 0).sum() == 0:
            losses[f'loss_align'] = feats.new_tensor(0.)
            return losses

        idx0, idx1 = torch.where(~((sources[:, None] == 1) & (sources[None, :] == 1)))
        idx = torch.randint(idx0.numel(), (self.num,), device=feats.device)
        idx = (idx0[idx], idx1[idx])

        if self.align_mode == 'image_biased':
            lambda_ = torch.distributions.Beta(1, 1).sample((self.num,)).to(feats.device)
            mask = sources[idx[0]] != sources[idx[1]]
            lambda_[mask] = torch.where(sources[idx[0]][mask] == 0,
                                        torch.maximum(lambda_[mask], 1 - lambda_[mask]),
                                        torch.minimum(lambda_[mask], 1 - lambda_[mask]))
        elif self.align_mode == 'video_biased':
            lambda_ = torch.distributions.Beta(1, 1).sample((self.num,)).to(feats.device)
            mask = sources[idx[0]] != sources[idx[1]]
            lambda_[mask] = torch.where(sources[idx[0]][mask] == 1,
                                        torch.maximum(lambda_[mask], 1 - lambda_[mask]),
                                        torch.minimum(lambda_[mask], 1 - lambda_[mask]))
        else:
            lambda_ = torch.distributions.Beta(1, 1).sample((self.num,)).to(feats.device)

        lambda_ = lambda_.unsqueeze(-1)
        mix_labels = lambda_ * labels[idx[0]] + (1 - lambda_) * labels[idx[1]]

        lambda_ = lambda_.unsqueeze(-1).unsqueeze(-1)
        z = lambda_ * feats[idx[0]] + (1 - lambda_) * feats[idx[1]]
        z = extract_feat_intermediate(z, index=index)
        z = self.avg_pool(z).flatten(1)

        mix_logits = decoder_modules['image'].fc_cls(z)
        losses[f'loss_align'] = self.loss_align_module(mix_logits, mix_labels.detach())
        return losses
