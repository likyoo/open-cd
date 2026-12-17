"""Native selection-method service using real batch inputs rather than six-channel dummy inputs."""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def run(args,runtime):
    sys.path.extend(runtime.get('shared_dependencies',[]))
    sys.path.insert(0,str(args.repo_root))
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    if runtime.get('defer_optional_mmcv_ops'):
        entry=Path(os.environ['OPENCD_EXPERIMENT_ENTRY'])
        spec=importlib.util.spec_from_file_location('_selection_extensions',entry)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.deferred_extensions()
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from opencd.registry import MODELS, DATASETS
    from research_agent.adapter_runner import tensor_leaves
    import opencd.models
    import opencd.datasets
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(runtime.get('cpu_threads',4))
    cfg=Config.fromfile(str(args.config),lazy_import=False)
    torch.manual_seed(cfg.get('randomness',{}).get('seed',42))
    init_default_scope(cfg.default_scope)
    signature={k:cfg.get(k) for k in ('model','optim_wrapper','param_scheduler','train_cfg','val_cfg','test_cfg','randomness')}
    signature['batch_size']=cfg.train_dataloader.batch_size
    signature=hashlib.sha256(json.dumps(signature,sort_keys=True,default=str).encode()).hexdigest()
    facts=dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,comparison_signature=signature)
    cfg.work_dir=str(args.work_dir)
    for split in ('train','val','test'):
        cfg[split+'_dataloader'].num_workers=0
        cfg[split+'_dataloader'].persistent_workers=False
    initial=args.initial_checkpoint
    if args.action=='check':
        datasets={split:DATASETS.build(cfg[split+'_dataloader'].dataset) for split in ('train','val','test')}
        counts={split:len(ds) for split,ds in datasets.items()}
        if not all(counts.values()):raise ValueError('Empty real dataset split')
        records={split:[{k:ds.get_data_info(i)[k] for k in ('img_path','seg_map_path') if k in ds.get_data_info(i)} for i in range(len(ds))] for split,ds in datasets.items()}
        write(args.work_dir/'dataset-samples.json',records)
        torch.manual_seed(cfg.get('randomness',{}).get('seed',42))
        model=MODELS.build(cfg.model).cuda().eval()
        model.init_weights()
        if initial.exists():model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True)['state_dict'],strict=True)
        else:
            initial.parent.mkdir(parents=True,exist_ok=True)
            torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()}},initial)
        batch=model.data_preprocessor(pseudo_collate([datasets['test'][0]]),training=False)
        with torch.inference_mode():outputs=model(**batch,mode='tensor')
        tensors=tensor_leaves(outputs)
        if not tensors or any(not torch.isfinite(t).all() for t in tensors):raise ValueError('Nonfinite or absent native output')
        result=dict(runtime=facts,dataset_counts=counts,finite_output=True,initial_checkpoint_sha256=hashlib.sha256(initial.read_bytes()).hexdigest())
    else:
        cfg.train_cfg=dict(type='EpochBasedTrainLoop',max_epochs=1,val_interval=1)
        cfg.default_hooks.checkpoint=dict(type='CheckpointHook',by_epoch=True,interval=1,max_keep_ckpts=1)
        cfg.load_from=str(args.checkpoint if args.action=='test' else initial)
        cfg.resume=False
        runner=Runner.from_cfg(cfg)
        if args.action=='train':
            runner.train()
            checkpoint=Path(cfg.work_dir)/'epoch_1.pth'
            if not checkpoint.is_file():raise ValueError('Native epoch checkpoint missing')
            result=dict(runtime=facts,checkpoint=str(checkpoint),epoch=runner.epoch,iteration=runner.iter,
                        batch_size=cfg.train_dataloader.batch_size,sampler=cfg.train_dataloader.sampler.type)
        else:
            metrics=runner.test()
            result=dict(runtime=facts,checkpoint=str(args.checkpoint),metrics=metrics)
    facts.update(model_type=cfg.model.type,backbone_type=cfg.model.get('backbone',{}).get('type',''))
    return dict(action=args.action,state='succeeded',exit_code=0,result=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','train','test'])
    for name in ('repo-root','runtime','config','work-dir','initial-checkpoint'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path)
    args=parser.parse_args()
    args.work_dir.mkdir(parents=True,exist_ok=True)
    runtime=json.loads(args.runtime.read_text(encoding='utf-8'))
    if os.environ.get('OPENCD_NATIVE_CHILD')!='1':
        sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
        from research_agent.process_control import run_owned
        env=os.environ|runtime.get('env',{})|{'OPENCD_NATIVE_CHILD':'1'}
        if 'PYTHONPATH' not in runtime.get('env', {}):
            env.pop('PYTHONPATH', None)
        result=run_owned([runtime['python'],'-X','utf8','-B','-u',str(Path(__file__)),*sys.argv[1:]],env=env,timeout=runtime.get('stage_timeout_seconds',1800))
        raise SystemExit(result.returncode)
    with (args.work_dir/(args.action+'.log')).open('w',encoding='utf-8',buffering=1) as output, contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
        result=run(args,runtime)
    write(args.work_dir/(args.action+'-result.json'),result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
