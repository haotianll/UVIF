_base_ = [
    '../_base_/datasets/forgerynet_video_image.py',
    '../_base_/schedules/default_sgd_50k.py',
    '../_base_/default_runtime.py',
]

model = dict(
    type='UnifiedDetector2D',
    backbone=dict(
        type='ResNetTSM',
        depth=50,
        num_stages=4,
        style='pytorch',
        pretrained='torchvision://resnet50',
        num_segments=32,
        is_shift=True,
        shift_div=8,
        output_all=True,
    ),
    head=dict(
        type='UnifiedHead2D',
        in_channels=2048,
        decoder_dict={
            'video': dict(
                type='VideoClsHeadWithFrames',
                transpose=True,
                num_classes=2,
                loss_module=dict(type='CrossEntropyLoss', loss_weight=1.0),
            ),
            'image': dict(
                type='ImageClsHead',
                num_classes=2,
                loss_module=dict(type='CrossEntropyLoss', loss_weight=1.0)
            ),
        },
        auxiliary_dict={
            'pseudo': dict(
                type='VideoPseudoLabelingV2',
                transpose_feat=False,
                loss_pseudo_module=dict(type='CrossEntropyLoss', loss_weight=1.0),
                loss_align_module=dict(type='CrossEntropyLoss', loss_weight=0.5),
            ),
        },
        train_tasks=['video', 'image', 'pseudo'],
        test_tasks=['video'],
    ),
)
