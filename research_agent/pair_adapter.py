from .experience import advice
from .task_skills import task_guidance
"""Adapt an author's paired-image logits network using native Open-CD segmentation."""

import ast
import hashlib
import json
from pathlib import Path
import re

from .discovery import write_json
from .selector_adapter import modules


def prompt_evidence(sources: dict[str, str], model_paths: set[str], budget: int = 180000) -> dict[str, str]:
    entry_names = {'test','train','cal_acc','data_loader','cd_dataset','data_utils',
                   'trainer','evaluator','evaluate','main_cd','eval_cd','networks'}
    selected = [p for p in sources if p in model_paths or Path(p).stem.lower() in entry_names
                or (Path(p).suffix.lower()=='.json' and any(token in p.lower() for token in ('normaliz','config','preset')))]
    selected.sort(key=lambda p: (0 if p in model_paths else 1 if Path(p).suffix.lower()=='.json' else 2, p))
    result = {}
    for path in selected:
        if budget <= 0:
            break
        text = sources[path]
        allowance = min(budget, 64000)
        if len(text) > allowance:
            marker = '\n\n[...middle omitted for prompt budget...]\n\n'
            half = max(0, (allowance-len(marker))//2)
            text = text[:half] + marker + text[-half:] if half else text[-allowance:]
        result[path] = text
        budget -= len(text)
    return result


def unique_registrations(files: dict[str,str], slug: str) -> dict[str,str]:
    prefix='Integration_'+re.sub(r'[^a-zA-Z0-9_]','_',slug)
    names={'PublishedPairNetwork':prefix+'_Pair','PublishedHead':prefix+'_Head','PublishedPIL512':prefix+'_PIL512'}
    result=dict(files)
    for filename in ('backbone.py','candidate.py','control.py','spatial.py'):
        if filename in result:
            for old,new in names.items(): result[filename]=re.sub(r'\b'+old+r'\b',new,result[filename])
    return result


def generate_pair(plan: dict, checkout: Path, attempt: Path, slug: str, *, emit=None, protocol_path: Path | None = None) -> dict | None:

    sources=json.loads((attempt/"source-excerpts.json").read_text(encoding="utf-8"))
    candidates={}
    for path,source in sources.items():
        if not path.endswith(".py"):
            continue
        try:
            tree=ast.parse(source)
        except SyntaxError:
            continue
        for cls in tree.body:
            if not isinstance(cls,ast.ClassDef):
                continue
            forward=next((m for m in cls.body if isinstance(m,ast.FunctionDef) and m.name=="forward"),None)
            if forward and 2 <= len(forward.args.posonlyargs + forward.args.args) and len(forward.args.posonlyargs + forward.args.args) - len(forward.args.defaults) <= 3 and not forward.args.vararg:
                candidates[path+"@"+cls.name]=ast.get_source_segment(source,forward)[-2200:]
    if not candidates:
        return None
    prompt="""Select only the COMPLETE paper model whose forward takes two RGB images separately or a tuple (first,second), constructor arguments are supported by the author factory,
and returns binary-change logits or evidenced single-channel probabilities at evaluation. Exclude subblocks and baselines. Return JSON key (exact path@class, or null
if unavailable), output_index (null for a tensor, otherwise integer index of the principal prediction according to the author test code),
input_mode:pair or tuple, input_evidence:{path,quote} of the actual forward unpack/call, channels (1 or 2 evaluation channels), output_kind:logits or probabilities for evaluation only. Training may return a different tensor channel count consumed intact by the author_module loss; do not slice or drop training channels. spatial_protocol:null normally, or {type:pil_tile_256_to_512_gt_positive,evidence:{path,quote},label_evidence:{path,quote}} only when author explicitly resizes original 256 tiles with PIL default resize((512,512)) and binarizes resized labels >0. The evidence quote must include all three A/B/GT resize calls and label_evidence must cite GT>0. Preserve this evaluation protocol; do not silently evaluate original 256 tiles. constructor_kwargs (literal JSON object), and training_loss: {kind:cross_entropy/bce_logits/author_function/author_module, path and name for author_function, output_indices:all supervised output indices or null for tensor, output_weights:positive scalar per output, label_resize_mode:null or nearest, evidence:{path,quote}, output_weights_evidence:{path,quote}, label_resize_evidence:{path,quote}}. For author_function also provide target_layout NHW/N1HW and target_dtype float/long with target_evidence:{path,quote} or a list of such objects from the trainer. Every quote must be a literal contiguous source substring; never insert ellipses or invented comments. Use separate references for distant dtype/reshape statements. output_weights must be a list of positive finite numbers, never null; use [1.0] only for source-evidenced unweighted single-output loss. Cite actual trainer and training script semantics; preserve weighted multi-scale supervision, never silently train only inference output. Optionally include mean and std arrays of six finite numbers in 0..255 pixel units (first RGB then second RGB), taken from author's inference preprocessing, otherwise null. changed_logit_bias is the explicit bias added to the change logit ONLY during two-channel inference, otherwise 0. Include a short output_evidence exact quote from the author's evaluation or training code where the prediction index is consumed; do not quote the forward definition if available. Return null key if probability/logit interpretation or principal output is unclear."""
    prompt += advice('candidate',attempt)
    prompt += task_guidance('candidate',attempt)
    cues=prompt_evidence(sources,{key.split('@')[0] for key in candidates})
    from .pair_protocol import request_choice
    def request(messages):
        from litellm import completion
        from minisweagent.config import get_config_from_spec
        from minisweagent.models import get_model_name
        cfg=get_config_from_spec("mini.yaml").get("model",{})
        response=completion(model=get_model_name(config=cfg),messages=messages,
            **(cfg.get("model_kwargs",{})|{"temperature":0,"timeout":120,"response_format":{"type":"json_object"}}))
        return response.choices[0].message.content
    if protocol_path is not None:
        from .pair_protocol import validate_choice
        choice = json.loads(protocol_path.read_text(encoding='utf-8'))
        validate_choice(choice, sources, candidates)
        write_json(attempt / 'pair-choice.json', choice)
        write_json(attempt / 'pair-protocol-replay.json', {'path': str(protocol_path.resolve()),
                   'sha256': hashlib.sha256(protocol_path.read_bytes()).hexdigest(), 'scope': 'validated_source_bound_protocol_only'})
    else:
        choice=request_choice(request,[{"role":"system","content":prompt},
            {"role":"user","content":json.dumps({"paper":plan["paper"],"source_plan":plan["mechanism"],"available":candidates,"entry_points":cues})}],sources,candidates,attempt)
    if choice.get("key") not in candidates:
        return None
    path,cls=choice["key"].split("@")
    input_mode=choice.get('input_mode','pair')
    if input_mode not in {'pair','tuple'}:
        raise ValueError('Unsupported paired input calling convention')
    if input_mode=='tuple':
        cite=choice.get('input_evidence',{})
        if len(cite.get('quote','').strip())<8 or cite['quote'] not in sources.get(cite.get('path'),''):
            raise ValueError('Tuple input lacks author source evidence')
    if emit:
        emit("候选起草 · 定位模型", f"{path} → {cls}")
    index,channels=choice["output_index"],choice["channels"]
    output_kind=choice.get('output_kind','logits')
    if output_kind not in {'logits','probabilities'} or (output_kind=='probabilities' and channels!=1):
        raise ValueError('Unsupported author evaluation output semantics')
    if (index is not None and type(index) is not int) or channels not in (1,2):
        raise ValueError("Invalid output binding")
    from .author_dependencies import collect_dependencies, package_files
    from .repository import fetch_source
    from urllib.parse import quote
    tree = fetch_source(f"https://api.github.com/repos/{plan['repo']}/git/trees/{plan['commit']}", params={'recursive': 1}, timeout=30).json()
    if tree.get('truncated'):
        raise ValueError('Author repository inventory is truncated; dependency closure cannot be verified')
    available = {row['path'] for row in tree['tree'] if row['type'] == 'blob' and row.get('mode') in {'100644', '100755'}}
    def fetch(path):
        return fetch_source(f"https://raw.githubusercontent.com/{plan['repo']}/{plan['commit']}/{quote(path)}", timeout=30).content.decode('utf-8-sig')
    graph = collect_dependencies(path, sources, available, fetch)
    files, receipts = package_files(graph)
    for receipt in receipts.values():
        receipt['author_commit'] = plan['commit']
    choice['source_layout_version'] = 2
    choice['entry_module'] = 'author_model.' + path.removesuffix('.py').replace('/', '.')
    from math import isfinite
    normalization = {}
    mean,std = choice.get("mean"),choice.get("std")
    if all(isinstance(row,list) and len(row)==6 and all(type(x) in {float,int} and isfinite(x) for x in row) for row in (mean,std)) and min(std)>0:
        factor=255 if max(std)<=1 and max(mean)<=1 else 1
        normalization={"mean":[x*factor for x in mean],"std":[x*factor for x in std]}
        choice["opencd_normalization"]=normalization
    bias=choice.get("changed_logit_bias",0) or 0
    if type(bias) not in (float,int) or not isfinite(bias):
        raise ValueError("Invalid inference bias")
    from .paper_training import validate_training_spec
    training_loss = choice.get('training_loss')
    validate_training_spec(training_loss,sources)
    if training_loss['kind'] not in {'cross_entropy','bce_logits','author_function','author_module'}:
        raise ValueError('Unsupported native training loss')
    function_loss = training_loss['kind'] == 'author_function'
    module_loss=training_loss['kind']=='author_module'
    if module_loss or function_loss:
        from .official_runner import author_loss_definition
        loss_code=author_loss_definition(sources[training_loss['path']],training_loss['name'])
        files['training_loss.py']=loss_code
    supervised=training_loss.get('output_indices')
    if index is None and supervised is not None:
        raise ValueError('Tensor prediction cannot use indexed supervision')
    weights=training_loss.get('output_weights',[1.0]*(len(supervised) if supervised is not None else 1))
    resize=training_loss.get('label_resize_mode')
    choice['supervised_output_indices']=supervised
    kwargs=choice.get('constructor_kwargs',{})
    if not isinstance(kwargs,dict) or any(not k.isidentifier() for k in kwargs):
        raise ValueError('Invalid author constructor arguments')
    spatial=choice.get('spatial_protocol')
    if spatial:
        files['spatial_protocol.py']=Path(__file__).with_name('spatial_protocol.py').read_text(encoding='utf-8')
        files['spatial.py']="""from mmcv.transforms import BaseTransform
from opencd.registry import TRANSFORMS
from .spatial_protocol import load_pair, load_label

@TRANSFORMS.register_module()
class PublishedPIL512(BaseTransform):
    def transform(self, results):
        results['img']=[image[:,:,::-1].copy() for image in load_pair(results['img_path'])]
        results['gt_seg_map']=load_label(results['seg_map_path'])
        results['img_shape']=results['ori_shape']=(512,512)
        results.setdefault('seg_fields',[]).append('gt_seg_map')
        return results
"""
    folder="projects/"+re.sub(r"[^a-zA-Z0-9_]","_",slug)
    package=folder.replace("/",".")
    files["__init__.py"]=""
    files["backbone.py"]=f"""from torch import nn
import torch
import torch.nn.functional as F
from opencd.registry import MODELS
from opencd.models.decode_heads.identity_head import IdentityHead
from .{choice['entry_module']} import {cls}
{('from .spatial import PublishedPIL512') if spatial else ''}
{('from .training_loss import '+training_loss['name']+' as AuthorLoss') if module_loss or function_loss else ''}


@MODELS.register_module()
class PublishedPairNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = {cls}(**{kwargs!r})

    def forward(self, first, second):
        outputs = self.network((first, second)) if {input_mode!r} == 'tuple' else self.network(first, second)
        logits = {('outputs' if index is None else 'outputs['+str(index)+']')}
        if logits.ndim != 4 or (not self.training and logits.shape[1] != {channels}):
            raise ValueError('Unexpected author prediction shape')
        if not self.training and {output_kind!r} == 'probabilities':
            logits = torch.logit(logits.clamp(1e-7,1-1e-7))
        if not self.training and {channels} == 2 and {bias!r}:
            logits = logits.clone()
            logits[:, 1] += {bias!r}
        if not self.training or {supervised!r} is None:
            return (logits,)
        return tuple(outputs[i] for i in {supervised!r})


@MODELS.register_module()
class PublishedHead(IdentityHead):
    def loss(self, inputs, batch_data_samples, train_cfg):
        labels = torch.stack([sample.gt_sem_seg.data for sample in batch_data_samples])
        if len(inputs) != len({weights!r}):
            raise ValueError('Supervised output count differs from source protocol')
        losses = {{}}
        for index,(coefficient,logits) in enumerate(zip({weights!r},inputs)):
            target = labels
            if logits.shape[-2:] != target.shape[-2:]:
                if {resize!r} != 'nearest':
                    raise ValueError('Label resizing not evidenced by author')
                target = F.interpolate(target.float(),size=logits.shape[-2:],mode='nearest')
            if {module_loss!r}:
                value = AuthorLoss().to(logits.device)(logits,target.squeeze(1).float())
            elif {function_loss!r}:
                target = target.squeeze(1) if {training_loss.get('target_layout')!r} == 'NHW' else target
                target = target.float() if {training_loss.get('target_dtype')!r} == 'float' else target.long()
                value = AuthorLoss(logits, target)
            elif {channels} == 2:
                value = F.cross_entropy(logits,target.squeeze(1).long(),ignore_index=255)
            else:
                valid = target != 255
                value = F.binary_cross_entropy_with_logits(logits[valid],target.float()[valid])
            losses[f'output_{{index}}.loss'] = coefficient*value
        return losses
"""
    base="""_base_ = ['../../configs/_base_/models/fc_siam_diff.py',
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
"""
    if spatial:
        base=base.replace("[dict(type='MultiImgLoadImageFromFile'),dict(type='MultiImgLoadAnnotations'),dict(type='MultiImgPackSegInputs')]",
                          "[dict(type='PublishedPIL512'),dict(type='MultiImgPackSegInputs')]")
        base=base.replace('dataset=dict(data_root=data_root))','dataset=dict(data_root=data_root,pipeline=test_pipeline))')
    base += "model = dict(data_preprocessor=" + repr(normalization) + ")\n" if normalization else ""
    files["control.py"]=base
    files["candidate.py"]=base.split("model = dict(data_preprocessor=")[0]+f"""custom_imports = dict(imports=['{package}.backbone'],allow_failed_imports=False)
model = dict(data_preprocessor={normalization!r}, backbone=dict(_delete_=True,type='PublishedPairNetwork'),
             decode_head=dict(_delete_=True,type='PublishedHead',in_channels={channels},in_index=0,
                              num_classes=2,out_channels={channels},align_corners=False,threshold=0.5,
                              loss_decode=dict(type='mmseg.CrossEntropyLoss',use_sigmoid={channels==1!r})))
"""
    files=unique_registrations(files,slug)
    dest=checkout/folder
    dest.mkdir(parents=True,exist_ok=False)
    for name,src in files.items():
        if name.endswith('.py'):
            compile(src,name,"exec")
        (dest/name).parent.mkdir(parents=True, exist_ok=True)
        (dest/name).write_text(src,encoding="utf-8")
        if emit:
            emit("候选起草 · 已写入文件", dest / name)
    manifest={"directory":folder,"files":sorted(files),"pair_binding":choice,"adapter_digest":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"source_receipts":receipts,
              "mechanism":plan["mechanism"],"limitations":"Default model acceptance: same official checkpoint and equivalent inputs for pinned author and native Open-CD inference on the complete test split. Default acceptance also requires source-evidenced loss/gradient/update parity and short native training from official weights, save/resume and complete validation/test; short metrics do not establish convergence. The generated one-epoch training configuration is an engineering template, not the paper reproduction protocol. Missing official-weight evidence blocks collection; full training requires an explicit user request.",
              "source_hashes":{n:hashlib.sha256((dest/n).read_bytes()).hexdigest() for n in files}}
    from .glue_repair import glue_contract
    manifest['repair_contract'] = glue_contract({n:t for n,t in files.items() if n.endswith('.py')},
        set(receipts) | ({'training_loss.py'} & set(files)))
    write_json(attempt/"candidate.json",manifest)
    write_json(attempt/"source-excerpts.json",sources)
    return manifest
