_base_ = (
    '../coco/base/yolov8_s_syncbn_fast_8xb16-500e_coco.py')
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# hyper-parameters
num_classes = 12
num_training_classes = 12
metainfo = dict(classes=('bicycle', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cup', 'dog', 'motorbike', 'person', 'table'))
max_epochs = 80 
close_mosaic_epochs = 10
save_epoch_intervals = 5
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 2e-4
weight_decay = 0.05
train_batch_size_per_gpu = 1
load_from='pretrained_models/yolo_world_s.pth'
persistent_workers = False

# model settings
model = dict(
    type='VLODTTAYOLOWorldDetector',
    mm_neck=True,
    num_train_classes=num_training_classes,
    num_test_classes=num_classes,
    embedding_path='embeddings/exdark_embed.npy',
    prompt_dim=text_channels,
    data_preprocessor=dict(type='YOLOv5DetDataPreprocessor'),
    backbone=dict(
        _delete_=True,
        type='MultiModalYOLOBackbone',
        image_model=dict(type='YOLOv8CSPDarknetConvAdapters',
        arch='P5',
        last_stage_out_channels=_base_.last_stage_out_channels,
        deepen_factor=_base_.deepen_factor,
        widen_factor=_base_.widen_factor,
        norm_cfg=_base_.norm_cfg,
        act_cfg=dict(type='SiLU', inplace=True), adapter_reduction = 4, adapter_kernel = 3),
        frozen_stages=4,
        text_model = None,
        with_text_model=False),
    neck=dict(type='YOLOWorldDualPAFPNConvAdapters',
              freeze_all=True,
              guide_channels=text_channels,
              embed_channels=neck_embed_channels,
              num_heads=neck_num_heads,
              block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
            ),
    bbox_head=dict(type='VLODTTAYOLOWorldHead',
                   text_prompt = dict(embed_path = 'embeddings/exdark_multi_embed.npy', num = 16, use_it = True),
                   head_module=dict(type='VLODTTAYOLOWorldHeadModule',
                                    embed_dims=text_channels,
                                    freeze_all=True,
                                    num_classes=num_training_classes)),
    train_cfg=dict(assigner=dict(num_classes=num_training_classes)),
    test_cfg = dict(cache = dict(score_thr = 1., weightage = 0.))
 )

# dataset settings
# dataset settings
text_transform = [
    dict(type='LoadText',),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                    'flip_direction', 'texts'))
]
text_transform2 = [
    dict(type='RandomLoadText',
         num_neg_samples=(num_classes, num_classes),
         max_num_samples=num_training_classes,
         padding_to_max=True,
         padding_value=''),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                    'flip_direction', 'texts'))
]

tta_transform = [
    dict(
        type='RandAugment',
        aug_num = 1,
        ),
]

train_pipeline = [
    *_base_.pre_transform,
    #*tta_transform,
    dict(
        type='ReSize',
        scale = (800, 800),
       ),
    *_base_.last_transform[:-1],
    *text_transform
]
train_pipeline2 = [
    *_base_.pre_transform,
    #dict(
    #    type='ReSize',
    #    scale = (800, 800),
    #   ),
    _base_.last_transform[0],
    *text_transform
]

train_pipeline_stage2 = [
    *_base_.train_pipeline_stage2[:-1],
    *text_transform
]


coco_train_dataset = dict(
    _delete_=True,
    type='MultiModalDatasetAug',
    dataset=dict(
        type='YOLOv5CocoDataset',
        data_root='datasets/coco',
        ann_file='annotations/instances_train2017.json',
        data_prefix=dict(img='train2017/'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='data/texts/coco_class_texts.json',
    pipeline=train_pipeline)

train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset,
    sampler=dict(shuffle=True, type='TTASampler', num_copies=train_batch_size_per_gpu))


tta_lr = dict(batch_norm = 0,  res = 0, v_proj = 0, t_proj = 1e-3, adapters = 5e-3, iou_thresh = .5) #4e-3, 2e-3
#bs =1 , 5e-3

img_scale = (640,640)
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=_base_.backend_args),
    dict(type='YOLOv5KeepRatioResize', scale=img_scale),
    dict(
        type='LetterResize',
        scale=img_scale,
        allow_scale_up=False,
        pad_val=dict(img=114)),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts'))
]

coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        metainfo = metainfo,
        type='YOLOv5CocoDataset',
        data_root='datasets/exdark',
        ann_file='val.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='data/texts/exdark_class_texts.json',
    pipeline=test_pipeline)

val_dataloader = dict(dataset=coco_val_dataset, batch_size=train_batch_size_per_gpu)
test_dataloader = val_dataloader

# training settings
default_hooks = dict(
    param_scheduler=dict(
        scheduler_type='linear',
        lr_factor=0.01,
        max_epochs=max_epochs),
    checkpoint=dict(
        max_keep_ckpts=-1,
        save_best=None,
        interval=save_epoch_intervals))
custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0001,
        update_buffers=True,
        strict_load=False,
        priority=49),
    dict(
        type='mmdet.PipelineSwitchHook',
        switch_epoch=max_epochs - close_mosaic_epochs,
        switch_pipeline=train_pipeline_stage2)
]
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                        _base_.val_interval_stage2)])
optim_wrapper = dict(
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        custom_keys={'backbone': dict(lr_mult=0.00),
                     'logit_scale': dict(weight_decay=0.0)}),
    constructor='YOLOWv5OptimizerConstructor')

test_cfg = dict(type='TTALoop')

# evaluation settings
val_evaluator = [dict(
    #_delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file='datasets/exdark/val.json',
    metric='bbox')]

test_evaluator = val_evaluator