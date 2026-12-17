"""Check training math and native Runner persistence without claiming convergence."""

import argparse
import ctypes
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference-runner", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if root.drive.upper() != "D:":
        raise ValueError("Use a new D: artifact directory")
    root.mkdir(parents=True, exist_ok=False)
    runtime = json.loads(args.runtime.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    sys.path.extend(runtime.get("shared_dependencies", []))
    sys.path.insert(0, str(args.checkout))
    entry = Path(os.environ.get('OPENCD_EXPERIMENT_ENTRY', str(Path(__file__).with_name('experiment.py')))).resolve(strict=True)
    if runtime.get("defer_optional_mmcv_ops"):
        module("experiment_entry", entry).deferred_extensions()
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.registry import init_default_scope
    from opencd.registry import DATASETS, MODELS
    import opencd.models
    import opencd.datasets

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(4)
    cfg = Config.fromfile(str(args.config))
    candidate_hashes = {p.relative_to(args.config.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in args.config.parent.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    init_default_scope(cfg.default_scope)
    spec = dict(cfg.train_dataloader.dataset)
    spec["pipeline"] = cfg.test_dataloader.dataset.pipeline
    dataset = DATASETS.build(spec)
    data_root = Path(os.environ['OPENCD_DATA_ROOT']).resolve()
    expected_counts = {split: len(list((data_root/split/'A').glob('*.png'))) for split in ('train','val','test')}
    assert len(dataset) == expected_counts['train'] and all(expected_counts.values())
    models = manifest["author_model"].split("@")
    runner = module("official_runner", args.reference_runner)
    author_module = runner.load_author(Path(manifest["author_directory"]), models[0])
    author = getattr(author_module, models[1])(**manifest["protocol"]["constructor_kwargs"]).cuda().train()
    native = MODELS.build(cfg.model).cuda().train()
    weight = Path(manifest["weight"]["path"])
    assert hashlib.sha256(weight.read_bytes()).hexdigest() == manifest["weight"]["sha256"]
    state = runner.load_checkpoint(weight)
    if not all(isinstance(v, torch.Tensor) for v in state.values()):
        state = state[manifest["protocol"]["state_dict_key"]]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    author.load_state_dict(state, strict=True)
    native.backbone.network.load_state_dict(state, strict=True)
    sources = json.loads((args.manifest.parent / "official-source-evidence.json").read_text(encoding="utf-8")) if (args.manifest.parent / "official-source-evidence.json").exists() else None
    if sources is None:
        raise ValueError("Author loss source evidence required beside manifest")
    loss_spec = manifest['protocol']['training_loss']
    evidence = loss_spec['evidence']
    assert len(evidence['quote'].strip()) >= 12 and evidence['quote'] in sources[evidence['path']]
    from math import isfinite
    indices=loss_spec.get('output_indices')
    count=1 if indices is None else len(indices)
    weights=loss_spec.get('output_weights',[1.0]*count)
    assert len(weights)==count and all(type(w) in (int,float) and isfinite(w) and w>0 for w in weights)
    assert loss_spec.get('label_resize_mode') in (None,'nearest')
    for field,needed in (('output_weights_evidence',weights!=[1.0]*count),
                          ('label_resize_evidence',loss_spec.get('label_resize_mode') is not None)):
        if needed:
            cite=loss_spec[field]
            assert len(cite['quote'].strip())>=12 and cite['quote'] in sources[cite['path']]
    if loss_spec['kind'] in {'author_function','author_module'}:
        loss_file = root / 'author_losses.py'
        loss_file.write_text(runner.author_loss_definition(sources[loss_spec['path']],loss_spec['name']) if loss_spec['kind']=='author_module' else runner.author_loss_definition(sources[loss_spec['path']],loss_spec['name']), encoding='utf-8')
        author_loss = getattr(module('author_losses',loss_file),loss_spec['name'])
        if loss_spec['kind']=='author_module':
            author_loss=author_loss().cuda()
            assert not list(author_loss.parameters()), 'Trainable author loss modules unsupported'
    elif loss_spec['kind'] == 'cross_entropy':
        author_loss = torch.nn.CrossEntropyLoss(ignore_index=255)
    elif loss_spec['kind'] == 'bce_logits':
        author_loss = torch.nn.BCEWithLogitsLoss()
    else:
        raise ValueError('Unsupported author training loss')
    # SGD makes the update directly proportional to the gradient; Adam can amplify
    # harmless near-zero GPU reduction differences into different first-step signs.
    oa = torch.optim.SGD(author.parameters(), lr=1e-3)
    on = torch.optim.SGD(native.parameters(), lr=1e-3)
    cases = []
    # Three real batches, including change pixels, are numerical unit checks, not a dataset-quality experiment.
    indices = []
    for i in range(len(dataset)):
        sample = dataset[i]
        if sample["data_samples"].gt_sem_seg.data.sum().item() > 0:
            indices.append(i)
        if len(indices) == 6:
            break
    assert len(indices) == 6, 'Need three real batches with change pixels for training-math checks'
    for offset in range(0, 6, 2):
        author.load_state_dict(state, strict=True)
        native.backbone.network.load_state_dict(state, strict=True)
        batch = native.data_preprocessor(pseudo_collate([dataset[i] for i in indices[offset:offset+2]]), training=True)
        inputs = batch["inputs"]
        target = torch.stack([s.gt_sem_seg.data.squeeze(0) for s in batch["data_samples"]])
        oa.zero_grad(); on.zero_grad()
        torch.manual_seed(42 + offset)
        outputs = runner.call_author(author,inputs[:, :3],inputs[:, 3:],manifest['protocol'])
        chosen = [outputs] if loss_spec['output_indices'] is None else [outputs[i] for i in loss_spec['output_indices']]
        target_loss = target.float().unsqueeze(1) if loss_spec['kind'] == 'bce_logits' else target
        weights = loss_spec.get('output_weights',[1.0]*len(chosen))
        assert len(weights) == len(chosen)
        reference = 0
        for coefficient,logits in zip(weights,chosen):
            labels = target_loss.float() if loss_spec['kind']=='author_module' else target_loss
            if loss_spec['kind']=='author_function':
                labels = runner.loss_target(loss_spec, labels)
            if logits.shape[-2:] != labels.shape[-2:]:
                assert loss_spec.get('label_resize_mode') == 'nearest'
                labels = torch.nn.functional.interpolate(labels.float().unsqueeze(1) if labels.ndim==3 else labels.float(),size=logits.shape[-2:],mode='nearest')
                if loss_spec['kind']=='author_function':
                    labels=runner.loss_target(loss_spec, labels)
                elif target_loss.ndim==3: labels=labels.squeeze(1).long()
            reference = reference + coefficient*author_loss(logits,labels)
        reference.backward()
        torch.manual_seed(42 + offset)
        losses = native(**batch, mode="loss")
        actual = sum(v for k,v in losses.items() if "loss" in k)
        actual.backward()
        assert torch.isfinite(actual) and torch.allclose(reference, actual, rtol=1e-5, atol=1e-6)
        gradients = []
        for (name, pa), (other, pn) in zip(author.named_parameters(), native.backbone.network.named_parameters()):
            assert name == other and (pa.grad is None) == (pn.grad is None)
            if pa.grad is not None:
                assert torch.isfinite(pa.grad).all() and torch.isfinite(pn.grad).all()
                relative_error = (pa.grad-pn.grad).norm() / pa.grad.norm().clamp_min(1e-8)
                assert relative_error < 1e-3 or (pa.grad-pn.grad).abs().max() < 1e-5, (name,relative_error.item())
                gradients.append((pa.grad-pn.grad).abs().max().item())
        assert gradients
        first = next(author.parameters()).detach().clone()
        oa.step(); on.step()
        assert not torch.equal(first, next(author.parameters()))
        parameter_difference = 0.0
        for pa,pn in zip(author.parameters(),native.backbone.network.parameters()):
            assert torch.allclose(pa,pn,rtol=1e-4,atol=1e-5)
            parameter_difference = max(parameter_difference,(pa-pn).abs().max().item())
        cases.append(dict(indices=indices[offset:offset+2], author_loss=reference.item(), opencd_loss=actual.item(),
                          finite_gradient_tensors=len(gradients), max_gradient_difference=max(gradients),
                          max_parameter_difference=parameter_difference))
        print("Training math batch passed",len(cases),flush=True)
    write(root / "training-math.json", dict(passed=True, cases=cases, scope="same-input author CE / Open-CD loss, gradients and SGD updates; native Adam checked separately"))
    native.backbone.network.load_state_dict(state,strict=True)
    initial_checkpoint = root / 'official-native-init.pth'
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in native.state_dict().items()}},initial_checkpoint)
    del author, native, oa, on, batch, inputs, target, target_loss, outputs, chosen, reference, actual, losses, pa, pn, first, state
    gc.collect(); torch.cuda.empty_cache()
    config = root / "training-function.py"
    config.write_text("_base_ = "+repr(str(args.config.resolve()).replace("\\","/"))+"\n"+
        "train_cfg = dict(_delete_=True,type='IterBasedTrainLoop',max_iters=64,val_interval=64)\n"+
        "optim_wrapper = dict(_delete_=True,type='OptimWrapper',optimizer=dict(type='Adam',lr=0.0001))\n"+
        "default_hooks = dict(checkpoint=dict(by_epoch=False,interval=64,max_keep_ckpts=2),logger=dict(interval=8))\n",encoding="utf-8")
    work = root / "native"
    actions = []
    for action, extra in [("check",[]),("train",[]),("resume",["--cfg-options","train_cfg.max_iters=128"]),("test",[])]:
        if action == 'train':
            extra = ['--checkpoint',str(initial_checkpoint)]
        command=[sys.executable,"-X","utf8","-B",str(entry),action,"--repo-root",str(args.checkout),
                 "--runtime",str(args.runtime),"--config",str(config),"--work-dir",str(work),*extra]
        print("Running",action,"log:",work/(action+".log"),flush=True)
        result=subprocess.run(command,capture_output=True,text=True,encoding="utf-8")
        (root/(action+"-stdout.txt")).write_text(result.stdout+result.stderr,encoding="utf-8")
        assert result.returncode == 0, result.stdout[-2000:]+result.stderr[-2000:]
        response=json.loads(result.stdout)
        actions.append(response)
        write(root/"actions.json",actions)
        print("Completed",action,flush=True)
    one=torch.load(work/"iter_64.pth",map_location="cpu",weights_only=False)
    two=torch.load(work/"iter_128.pth",map_location="cpu",weights_only=False)
    assert (one["meta"]["iter"],two["meta"]["iter"]) == (64,128)
    assert {float(v["step"]) for v in one["optimizer"]["state"].values()} == {64.0}
    assert {float(v["step"]) for v in two["optimizer"]["state"].values()} == {128.0}
    assert any(not torch.equal(one["state_dict"][k],two["state_dict"][k]) for k in one["state_dict"])
    assert actions[0]["result"]["dataset_counts"] == expected_counts
    for checkpoint in (one,two):
        assert all(torch.isfinite(v).all() for v in checkpoint['state_dict'].values())
        assert all(torch.isfinite(v).all() for state in checkpoint['optimizer']['state'].values() for v in state.values() if isinstance(v,torch.Tensor))
    assert candidate_hashes == {p.relative_to(args.config.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in args.config.parent.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    write(root/"acceptance.json",dict(passed=True,scope="training_function_only_not_convergence",training_math=cases,
          candidate_source_hashes=candidate_hashes,
          initialization='official_checkpoint',initial_checkpoint_sha256=hashlib.sha256(initial_checkpoint.read_bytes()).hexdigest(),
          manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
          candidate_config=str(args.config.resolve()),dataset_counts=expected_counts,updates=128,complete_training_epoch=False,
          verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          checks=["author_loss_gradient_update_parity","full_dataset_configuration","native_train_validate",
                  "optimizer_resume_64_to_128","changed_checkpoint_weights","new_process_full_test"],actions=actions))
    print("PASS",root/"acceptance.json",flush=True)


if __name__ == "__main__":
    if os.name == "nt" and not ctypes.windll.kernel32.SetThreadExecutionState(0x80000003):
        raise RuntimeError("Awake request failed")
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
