_base_ = ['../../configs/_base_/models/fc_siam_diff.py',
          '../../configs/common/standard_256x256_40k_levircd.py']
data_root = '{{$OPENCD_DATA_ROOT:data/LEVIR-CD}}'
test_pipeline = [dict(type='MultiImgLoadImageFromFile'),dict(type='MultiImgLoadAnnotations'),dict(type='MultiImgPackSegInputs')]
train_dataloader = dict(batch_size=2,num_workers=0,persistent_workers=False,
    sampler=dict(_delete_=True,type='DefaultSampler',shuffle=True),dataset=dict(data_root=data_root))
val_dataloader = dict(batch_size=1,num_workers=0,persistent_workers=False,dataset=dict(data_root=data_root,pipeline=test_pipeline))
test_dataloader = dict(batch_size=1,num_workers=0,persistent_workers=False,dataset=dict(data_root=data_root,pipeline=test_pipeline))
train_cfg = dict(_delete_=True,type='EpochBasedTrainLoop',max_epochs=1,val_interval=1)
param_scheduler = []
default_hooks = dict(checkpoint=dict(by_epoch=True,interval=1),logger=dict(interval=50,log_metric_by_epoch=True))
randomness = dict(seed=42,deterministic=False)
custom_imports = dict(imports=['projects.arxiv_2403_17909_rerun_e74e80f0a5e0.backbone'],allow_failed_imports=False)
model = dict(data_preprocessor={'mean': [127.5, 127.5, 127.5, 127.5, 127.5, 127.5], 'std': [127.5, 127.5, 127.5, 127.5, 127.5, 127.5]}, backbone=dict(_delete_=True,type='Integration_arxiv_2403_17909_rerun_e74e80f0a5e0_Pair'),
             decode_head=dict(_delete_=True,type='Integration_arxiv_2403_17909_rerun_e74e80f0a5e0_Head',in_channels=2,in_index=0,
                              num_classes=2,out_channels=2,align_corners=False,threshold=0.5,
                              loss_decode=dict(type='mmseg.CrossEntropyLoss',use_sigmoid=False)))
