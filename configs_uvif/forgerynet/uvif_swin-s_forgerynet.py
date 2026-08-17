_base_ = [
    '../_base_/datasets_v2/forgerynet_video_image.py',
    '../_base_/schedules/default_adamw_50k.py',
    '../_base_/default_runtime.py',
]

model = dict(
    type='UnifiedDetector',
    backbone=dict(
        type='SwinTransformerOmni',
        checkpoint_name='omnivore_swinS',
        patch_size=(2, 4, 4),
        embed_dim=96,
        depths=[2, 2, 18, 2],
        num_heads=[3, 6, 12, 24],
        window_size=(8, 7, 7),
        drop_path_rate=0.3,
        out_feat_keys=['input', 'all'],
        with_cp=False,
    ),
    head=dict(
        type='UnifiedHead',
        in_channels=768,
        decoder_dict={
            'video': dict(
                type='VideoClsHeadWithFrames',
                transpose=False,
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
                transpose_feat=True,
                loss_pseudo_module=dict(type='CrossEntropyLoss', loss_weight=1.0),
                loss_align_module=dict(type='CrossEntropyLoss', loss_weight=0.5),
            ),
        },
        train_tasks=['video', 'image', 'pseudo'],
        test_tasks=['video'],
    ),
)
