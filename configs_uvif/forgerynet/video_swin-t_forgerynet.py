_base_ = [
    '../_base_/datasets_v2/forgerynet_video.py',
    '../_base_/schedules/default_adamw_50k.py',
    '../_base_/default_runtime.py',
]

model = dict(
    type='UnifiedDetector',
    backbone=dict(
        type='SwinTransformerOmni',
        checkpoint_name='omnivore_swinT',
        patch_size=(2, 4, 4),
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=(8, 7, 7),
        drop_path_rate=0.2,
        with_cp=False,
    ),
    head=dict(
        type='UnifiedHead',
        in_channels=768,
        decoder_dict={
            'video': dict(
                type='VideoClsHead',
                transpose=False,
                num_classes=2,
                loss_module=dict(type='CrossEntropyLoss', loss_weight=1.0),
            ),
        },
        train_tasks=['video'],
        test_tasks=['video'],
    ),
)
