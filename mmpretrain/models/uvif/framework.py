from typing import List, Optional, Tuple, Sequence, Dict

import torch
import torch.nn as nn
from mmengine.logging import MMLogger
from mmengine.model import BaseModel, BaseModule, ModuleDict
from mmengine.structures import BaseDataElement as DataSample

from mmpretrain.registry import MODELS
from mmpretrain.structures.unified_data_sample import UnifiedDataSample


@MODELS.register_module()
class UnifiedDetector(BaseModel):
    def __init__(self,
                 backbone: dict,
                 neck: Optional[dict] = None,
                 head: Optional[dict] = None,
                 pretrained: Optional[str] = None,
                 train_cfg: Optional[dict] = None,
                 data_preprocessor: Optional[dict] = None,
                 init_cfg: Optional[dict] = None,
                 ):
        if pretrained is not None:
            init_cfg = dict(type='Pretrained', checkpoint=pretrained)

        data_preprocessor = data_preprocessor or {}

        if isinstance(data_preprocessor, dict):
            data_preprocessor = MODELS.build(data_preprocessor)
        elif not isinstance(data_preprocessor, nn.Module):
            raise TypeError('data_preprocessor should be a `dict` or '
                            f'`nn.Module` instance, but got {type(data_preprocessor)}')

        super().__init__(init_cfg=init_cfg, data_preprocessor=data_preprocessor)

        if not isinstance(backbone, nn.Module):
            backbone = MODELS.build(backbone)
        if neck is not None and not isinstance(neck, nn.Module):
            neck = MODELS.build(neck)
        if head is not None and not isinstance(head, nn.Module):
            head = MODELS.build(head)

        self.backbone = backbone
        self.neck = neck
        self.head = head

    @property
    def with_neck(self) -> bool:
        return hasattr(self, 'neck') and self.neck is not None

    @property
    def with_head(self) -> bool:
        return hasattr(self, 'head') and self.head is not None

    def forward(self,
                inputs: torch.Tensor,
                data_samples: Optional[List[DataSample]] = None,
                mode: str = 'tensor',
                **kwargs):

        if mode == 'tensor':
            feats = self.extract_feat(inputs, data_samples=data_samples)
            return self.head(feats) if self.with_head else feats
        elif mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        else:
            raise RuntimeError(f'Invalid mode "{mode}".')

    def extract_feat_origin(self, x):
        x = self.backbone(x)
        if self.with_neck:
            x = self.neck(x)
        out = x
        if isinstance(out, list):
            out = tuple(out)
        return out

    def extract_feat_image(self, image, data_samples=None):
        image = self.backbone(image)

        if self.with_neck:
            image = self.neck(image, data_samples=data_samples)

        if isinstance(image, list):
            image = tuple(image)
        return image

    def extract_feat_video(self, video, data_samples=None):
        if video.ndim == 6:
            B, N = video.shape[:2]
            video_feats = []
            for i in range(N):
                video_feats.append(self.backbone(video[:, i]))
            video = tuple([torch.stack(x, dim=1) for x in zip(*video_feats)])
        else:
            video = self.backbone(video)

        if self.with_neck:
            video = self.neck(video, data_samples=data_samples)

        if isinstance(video, list):
            video = tuple(video)
        return video

    def extract_feat(self, inputs, data_samples=None, **kwargs):
        if not isinstance(inputs, dict):
            return self.extract_feat_origin(inputs)

        if data_samples is None:
            raise NotImplementedError()

        outs = []

        for x, data_type, data_sample in zip(inputs['data'], inputs['data_types'], data_samples):
            if data_type == 'image':
                out = self.extract_feat_image(x, data_samples=data_sample)
            elif data_type == 'video':
                if not isinstance(x, List):
                    out = self.extract_feat_video(x, data_samples=data_sample)
                else:
                    video, video_weak = x
                    out = dict()
                    out['video'] = self.extract_feat_video(video, data_samples=data_sample)
                    with torch.no_grad():
                        out['video_weak'] = self.extract_feat_video(video_weak, data_samples=data_sample)
            else:
                raise NotImplementedError()
            outs.append(out)
        return outs

    def extract_feats(self, multi_inputs: Sequence[torch.Tensor], **kwargs) -> list:
        assert isinstance(multi_inputs, Sequence), \
            '`extract_feats` is used for a sequence of inputs tensor. If you ' \
            'want to extract on single inputs tensor, use `extract_feat`.'
        return [self.extract_feat(inputs, **kwargs) for inputs in multi_inputs]

    def extract_feat_intermediate(self, inputs, index, **kwargs) -> dict:
        x = self.backbone.forward_intermediate(inputs, index=index)

        if isinstance(x, list):
            x = tuple(x)
        return x

    def extract_feat_flops(self, x):
        if len(x.shape) == 5:
            x = self.extract_feat_video(x)
            task_name = 'video'
        elif len(x.shape) == 4:
            x = self.extract_feat_image(x)
            task_name = 'image'
        elif len(x.shape) == 6:
            x = x.transpose(0, 1).squeeze(3)
            x = [self.extract_feat_image(i) for i in x]
            task_name = 'image'
        x = self.head.predict_flops(x, task_name=task_name)
        return x

    def loss(self, inputs: torch.Tensor, data_samples: List[DataSample], **kwargs) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            inputs (torch.Tensor): The input tensor with shape
                (N, C, ...) in general.
            data_samples (List[DataSample]): The annotation data of
                every sample.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """

        feats = self.extract_feat(inputs, data_samples=data_samples)
        loss = self.head.loss(feats, data_samples, extract_feat_intermediate=self.extract_feat_intermediate)
        return loss

    def predict(self,
                inputs: torch.Tensor,
                data_samples: Optional[List[DataSample]] = None,
                **kwargs) -> List[DataSample]:
        feats = self.extract_feat(inputs, data_samples=data_samples)
        return self.head.predict(feats, data_samples, **kwargs)

    def train_step(self, data, optim_wrapper):
        with optim_wrapper.optim_context(self):
            data = self.data_preprocessor(data, True)
            losses = self._run_forward(data, mode='loss')  
        parsed_losses, log_vars = self.parse_losses(losses)  
        optim_wrapper.update_params(parsed_losses)
        return log_vars


@MODELS.register_module()
class UnifiedHead(BaseModule):
    def __init__(self,
                 in_channels=None,
                 decoder_dict: dict = dict(),
                 auxiliary_dict: dict = dict(),
                 init_cfg: Optional[dict] = None,

                 train_tasks=['video'],
                 test_tasks=['video'],
                 ):
        super().__init__(init_cfg=init_cfg)

        self.train_tasks = train_tasks
        self.test_tasks = test_tasks

        self.decoder_modules = ModuleDict()
        self.auxiliary_modules = ModuleDict()

        for task_name, decoder_module in decoder_dict.items():
            if task_name not in self.train_tasks:
                logger = MMLogger.get_current_instance()
                logger.info(f'Based on train_tasks {train_tasks}, skip building module: {task_name}')
                continue

            if in_channels is not None and decoder_module.get('in_channels') is None:
                decoder_module['in_channels'] = in_channels

            self.decoder_modules.register_module(task_name, MODELS.build(decoder_module))

        for task_name, auxiliary_module in auxiliary_dict.items():
            if auxiliary_module is None or task_name not in self.train_tasks:
                continue
            self.auxiliary_modules.register_module(task_name, MODELS.build(auxiliary_module))

    def forward(self, feats: Dict, data_samples=None):
        results = []

        for _feats, _data_samples in zip(feats, data_samples):
            feat_tasks = _data_samples[0].training_tasks()

            _results = dict()

            for task_name, decoder in self.decoder_modules.items():
                if task_name not in feat_tasks:
                    continue

                sub_results = decoder(_feats, data_samples=_data_samples)
                _results[task_name] = sub_results

            results.append(_results)
        return results

    def loss(self, feats: Dict, data_samples: List[DataSample], extract_feat_intermediate=None, **kwargs) -> dict:
        results = self(feats, data_samples)

        losses = dict()

        for i, (_results, _data_samples) in enumerate(zip(results, data_samples)):
            feat_tasks = _data_samples[0].training_tasks()

            for task_name, decoder in self.decoder_modules.items():
                if task_name not in feat_tasks:
                    continue

                pred = _results[task_name]

                loss = decoder.loss(pred, _data_samples, task_name=task_name)
                losses.update(loss)

        for name, auxiliary_module in self.auxiliary_modules.items():
            loss = auxiliary_module.loss(feats, data_samples, self.decoder_modules,
                                         extract_feat_intermediate=extract_feat_intermediate)
            losses.update(loss)
        return losses

    def predict(self,
                feats: Dict,
                data_samples: Optional[List[Optional[DataSample]]] = None) -> List[DataSample]:
        if data_samples is None:
            raise NotImplementedError()

        results = self(feats, data_samples)

        for i, (_results, _data_samples) in enumerate(zip(results, data_samples)):
            feat_tasks = _data_samples[0].training_tasks()

            for task_name, decoder in self.decoder_modules.items():
                if task_name not in self.test_tasks or task_name not in feat_tasks:
                    continue

                pred = _results[task_name]

                new_data_samples = decoder.predict(pred, _data_samples, task_name=task_name)
                data_samples[i] = new_data_samples

        return data_samples

    def predict_flops(self,
                      feats,
                      task_name=None):
        out = []
        decoder = self.decoder_modules[task_name]
        if hasattr(decoder, 'predict_flops'):
            pred = decoder.predict_flops(feats, task_name=task_name)
        else:
            pred = decoder(feats)
        out.append(pred)
        return out



@MODELS.register_module()
class UnifiedDetector2D(BaseModel):
    def __init__(self,
                 backbone: dict,
                 neck: Optional[dict] = None,
                 head: Optional[dict] = None,
                 pretrained: Optional[str] = None,
                 train_cfg: Optional[dict] = None,
                 data_preprocessor: Optional[dict] = None,
                 init_cfg: Optional[dict] = None,
                 with_temporal=True,
                 with_kwargs=True,
                 ):
        if pretrained is not None:
            init_cfg = dict(type='Pretrained', checkpoint=pretrained)

        data_preprocessor = data_preprocessor or {}

        if isinstance(data_preprocessor, dict):
            data_preprocessor = MODELS.build(data_preprocessor)
        elif not isinstance(data_preprocessor, nn.Module):
            raise TypeError('data_preprocessor should be a `dict` or '
                            f'`nn.Module` instance, but got {type(data_preprocessor)}')

        super().__init__(init_cfg=init_cfg, data_preprocessor=data_preprocessor)

        if not isinstance(backbone, nn.Module):
            backbone = MODELS.build(backbone)
        if neck is not None and not isinstance(neck, nn.Module):
            neck = MODELS.build(neck)
        if head is not None and not isinstance(head, nn.Module):
            head = MODELS.build(head)

        self.backbone = backbone
        self.neck = neck
        self.head = head

        self.with_temporal = with_temporal
        self.with_kwargs = with_kwargs

    @property
    def with_neck(self) -> bool:
        return hasattr(self, 'neck') and self.neck is not None

    @property
    def with_head(self) -> bool:
        return hasattr(self, 'head') and self.head is not None

    def forward(self,
                inputs: torch.Tensor,
                data_samples: Optional[List[DataSample]] = None,
                mode: str = 'tensor',
                **kwargs):

        if mode == 'tensor':
            feats = self.extract_feat(inputs)
            return self.head(feats) if self.with_head else feats
        elif mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        else:
            raise RuntimeError(f'Invalid mode "{mode}".')

    def extract_feat_origin(self, x):
        x = self.backbone(x)
        if self.with_neck:
            x = self.neck(x)
        out = x
        return tuple(out)

    def extract_feat_image(self, image):
        if self.with_kwargs:
            image = self.backbone(image, with_temporal=False)
        else:
            image = self.backbone(image)

        if self.with_neck:
            image = self.neck(image)

        return tuple(image)

    def extract_feat_video(self, video):
        bs = video.shape[0]
        video = video.view((-1,) + video.shape[2:])

        if self.with_kwargs:
            video = self.backbone(video, with_temporal=self.with_temporal)
        else:
            video = self.backbone(video)

        if self.with_neck:
            video = self.neck(video)

        if isinstance(video, tuple) and len(video[0].shape) == 4:
            video = tuple([i.reshape((bs, -1) + i.shape[1:]) for i in video])
        return video

    def extract_feat(self, inputs, **kwargs):
        if isinstance(inputs, dict):
            out = dict()
            if 'image' in inputs.keys():
                out['image'] = self.extract_feat_image(inputs['image'])

            if 'video' in inputs.keys():
                if not isinstance(inputs['video'], List):
                    out['video'] = self.extract_feat_video(inputs['video'])
                else:
                    video = inputs['video'][0]
                    video_weak = inputs['video'][1]

                    out['video'] = self.extract_feat_video(video)
                    with torch.no_grad():
                        out['video_weak'] = self.extract_feat_video(video_weak)
        else:
            out = self.extract_feat_origin(inputs)
        return out

    def extract_feats(self, multi_inputs: Sequence[torch.Tensor], **kwargs) -> list:
        assert isinstance(multi_inputs, Sequence), \
            '`extract_feats` is used for a sequence of inputs tensor. If you ' \
            'want to extract on single inputs tensor, use `extract_feat`.'
        return [self.extract_feat(inputs, **kwargs) for inputs in multi_inputs]

    def extract_feat_intermediate(self, inputs, index, **kwargs) -> dict:
        x = self.backbone.forward_intermediate(inputs, index=index)

        if isinstance(x, list):
            x = tuple(x)
        return x

    def extract_feat_flops(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)

        video = self.backbone(x, with_temporal=True)
        if self.with_neck:
            video = self.neck(video)
        if isinstance(video, tuple) and len(video[0].shape) == 4:
            x = tuple([i.reshape((B, -1) + i.shape[1:]) for i in video])
        x = self.head.predict_flops(x, task_name='video')
        return x

    def loss(self, inputs: torch.Tensor, data_samples: List[DataSample], **kwargs) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            inputs (torch.Tensor): The input tensor with shape
                (N, C, ...) in general.
            data_samples (List[DataSample]): The annotation data of
                every sample.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """

        feats = self.extract_feat(inputs)
        loss = self.head.loss(feats, data_samples, extract_feat_intermediate=self.extract_feat_intermediate)
        return loss

    def predict(self,
                inputs: torch.Tensor,
                data_samples: Optional[List[DataSample]] = None,
                **kwargs) -> List[DataSample]:
        feats = self.extract_feat(inputs)
        return self.head.predict(feats, data_samples, **kwargs)

    def train_step(self, data, optim_wrapper):
        with optim_wrapper.optim_context(self):
            data = self.data_preprocessor(data, True)
            losses = self._run_forward(data, mode='loss')  
        parsed_losses, log_vars = self.parse_losses(losses)  
        optim_wrapper.update_params(parsed_losses)
        return log_vars


@MODELS.register_module()
class UnifiedHead2D(BaseModule):
    def __init__(self,
                 in_channels,
                 in_index=-1,
                 decoder_dict: dict = dict(),
                 auxiliary_dict: dict = dict(),
                 init_cfg: Optional[dict] = None,
                 norm_cfg: dict = dict(type='BN', requires_grad=True),

                 train_tasks=['video', 'image'],
                 test_tasks=['video'],
                 task_types={
                     'image': 'image',
                     'video': 'video',
                 },
                 ):
        super().__init__(init_cfg=init_cfg)

        self.train_tasks = train_tasks
        self.test_tasks = test_tasks

        self.task_types = task_types

        self.decoder_modules = ModuleDict()
        self.auxiliary_modules = ModuleDict()

        for task_name, decoder_module in decoder_dict.items():
            if task_name not in self.train_tasks:
                raise NotImplementedError(task_name)

            decoder_module['in_channels'] = in_channels

            self.decoder_modules.register_module(task_name, MODELS.build(decoder_module))

        for task_name, auxiliary_module in auxiliary_dict.items():
            if auxiliary_module is None or task_name not in self.train_tasks:
                continue
            self.auxiliary_modules.register_module(task_name, MODELS.build(auxiliary_module))

    def forward(self, feats, data_samples, task_names=None) -> torch.Tensor:
        pred_results = dict()

        for task_name, decoder in self.decoder_modules.items():
            if task_names is not None and task_name not in task_names:
                continue

            key = self.task_types[task_name]
            _feats = feats[key]
            _data_samples = data_samples[key]
            pred_results[key] = decoder(_feats, data_samples=_data_samples)

        return pred_results

    def loss(self, feats: Tuple[torch.Tensor], data_samples: List[DataSample],
             extract_feat_intermediate=None, **kwargs) -> dict:
        pred_results = self(feats, data_samples, task_names=self.train_tasks)

        losses = dict()
        for task_name, decoder in self.decoder_modules.items():
            if task_name not in self.train_tasks:
                continue

            key = self.task_types[task_name]
            pred = pred_results[key]
            sub_data_samples = data_samples[key]

            loss = decoder.loss(pred, sub_data_samples, task_name=task_name, **kwargs)
            losses.update(loss)

        for name, auxiliary_module in self.auxiliary_modules.items():
            loss = auxiliary_module.loss(feats, data_samples, self.decoder_modules,
                                         extract_feat_intermediate=extract_feat_intermediate, **kwargs)
            losses.update(loss)

        return losses

    def predict(self,
                feats: Tuple[torch.Tensor],
                data_samples: Optional[List[Optional[UnifiedDataSample]]] = None) -> List[UnifiedDataSample]:
        pred_results = self(feats, data_samples, task_names=self.test_tasks)

        if data_samples is None:
            raise NotImplementedError()

        for task_name, decoder in self.decoder_modules.items():
            if task_name not in self.test_tasks:
                continue

            key = self.task_types[task_name]
            pred = pred_results[key]
            _data_samples = data_samples[key]

            _data_samples = decoder.predict(pred, _data_samples, task_name=task_name)
            data_samples[key] = _data_samples

        return data_samples

    def predict_flops(self,
                      feats,
                      task_name=None):
        out = []
        decoder = self.decoder_modules[task_name]
        pred = decoder(feats)
        out.append(pred)
        return out
