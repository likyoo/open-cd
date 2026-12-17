"""Trusted staged verifier for source-bound generated Open-CD adapters."""

import gc
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def normalize_map(value):
    while value.ndim > 2 and value.shape[0] == 1:
        value = value.squeeze(0)
    if value.ndim != 2:
        raise ValueError('Each per-sample class map must be HxW')
    return value


def confusion_scores(matrix):
    total = sum(map(sum, matrix))
    if total <= 0:
        raise ValueError('No valid labeled pixels')
    result = []
    for k in range(len(matrix)):
        tp = matrix[k][k]
        fp = sum(row[k] for row in matrix)-tp
        fn = sum(matrix[k])-tp
        result.append(dict(class_index=k, tp=tp, fp=fp, fn=fn,
                           f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                           iou=tp/(tp+fp+fn) if tp+fp+fn else None))
    return dict(confusion_matrix=matrix, valid_pixels=total, classes=result)


def attr(value, path):
    for part in path.split('.'):
        value = getattr(value, part)
    return value


def tensor_leaves(value):
    import torch
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in tensor_leaves(v)]
    if isinstance(value, (tuple,list)):
        return [t for v in value for t in tensor_leaves(v)]
    return []


def main(request_path, stage):
    request = json.loads(request_path.read_text(encoding='utf-8'))
    runtime = json.loads(Path(request['settings']['runtime']).read_text(encoding='utf-8'))
    sys.path.extend(runtime.get('shared_dependencies', []))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    checkout = Path(request['checkout']).resolve()
    sys.path.insert(0, str(checkout))
    os.environ.update(runtime.get('env', {}))
    os.environ.update(request['settings'].get('env', {}))
    os.environ['OPENCD_ENGINEERING_INIT'] = 'random'
    from research_agent.runtime_protocol import fingerprint_files, validate_runtime_protocol
    from research_agent.official_runner import load_author, load_checkpoint, install_compatibility
    from research_agent.paper_experiment import digest
    candidate, plan = request['candidate'], request['plan']
    project = checkout/candidate['directory']
    sources = json.loads(Path(request['sources']).read_text(encoding='utf-8'))
    files = {name:(project/name).read_text(encoding='utf-8') for name in candidate['files'] if name.endswith('.py')}
    protocol = candidate['runtime_protocol']
    validate_runtime_protocol(protocol, sources, files)
    before = fingerprint_files(project, candidate['files'])
    run = Path(request['output'])
    if runtime.get('defer_optional_mmcv_ops'):
        load('_adapter_experiment', Path(request['settings']['entry'])).deferred_extensions()
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.registry import init_default_scope
    from opencd.registry import DATASETS, MODELS
    import opencd.datasets
    import opencd.models
    install_compatibility()
    torch.set_num_threads(runtime.get('cpu_threads', 4))
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cpu' if stage == 'data' else 'cuda'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for model verification; no implicit CPU fallback')
    cfg = Config.fromfile(str(project/'candidate.py'),import_custom_modules=False,lazy_import=False)
    if stage=='data':
        for name in protocol['data_modules']:
            importlib.import_module(candidate['directory'].replace('/','.')+'.'+name.removesuffix('.py'))
    elif cfg.get('custom_imports'):
        from mmengine.utils import import_modules_from_strings
        import_modules_from_strings(**cfg.custom_imports)
    init_default_scope(cfg.default_scope)
    datasets = {split:DATASETS.build(cfg[f'{split}_dataloader'].dataset) for split in ('train','val','test')}
    counts = {split:len(ds) for split, ds in datasets.items()}
    expected = request['settings']['dataset']
    if not all(counts.values()) or counts['test'] != expected['test_pairs']:
        raise ValueError('Complete configured dataset split counts required')
    if cfg.test_dataloader.dataset.type != protocol['dataset_type']:
        raise ValueError('Configured dataset class differs from actual consumer')
    from research_agent.dataset_identity import verify_dataset_rows
    coverage=verify_dataset_rows(Path(os.environ['OPENCD_DATA_ROOT']),datasets,protocol['splits'],sources)
    reference = importlib.import_module(candidate['directory'].replace('/', '.')+'.'+protocol['reference_adapter'].removesuffix('.py'))
    if stage=='data':
        from types import SimpleNamespace
        native=SimpleNamespace(data_preprocessor=MODELS.build(cfg.model.data_preprocessor).cpu().eval())
    else:
        native = MODELS.build(cfg.model).to(device)
        native.eval()
    # Configured test pipeline is used for deterministic unit checks, not training augmentation.
    dataset = datasets['test']
    def batch_at(index):
        row = dataset.get_data_info(index)
        inputs = reference.inputs(row, device)
        if not isinstance(inputs, dict) or set(inputs) != {'args','kwargs','native_inputs'}:
            raise ValueError('Reference inputs must expose args, kwargs and independent normalized native_inputs')
        batch = native.data_preprocessor(pseudo_collate([dataset[index]]), training=False)
        if not isinstance(batch['inputs'], torch.Tensor) or inputs['native_inputs'].shape != batch['inputs'].shape:
            raise ValueError('Independent author/native input shapes differ')
        difference = (inputs['native_inputs'].to(device)-batch['inputs'].to(device)).abs().max().item()
        if not torch.isfinite(batch['inputs']).all() or difference > 1e-5:
            raise ValueError('Independent author/native input values differ')
        return row, inputs, batch, difference
    if stage == 'data':
        rows = []
        for split, ds in datasets.items():
            info = ds.get_data_info(0)
            rows.append(dict(split=split, sample_keys=sorted(info)))
        # A CPU preprocessing instance must genuinely stay on CPU.
        _, _, batch, difference = batch_at(0)
        if batch['inputs'].device.type != 'cpu':
            raise ValueError('Data probe unexpectedly used CUDA')
        report = dict(version=1, passed=True, scope='adapter_interface_only_not_acceptance',
                      dataset_counts=counts, sample_information=rows, input_shape=list(batch['inputs'].shape),
                      split_coverage=coverage,
                      max_absolute_input_difference=difference, execution_contract=plan['execution_contract'],
                      source_hashes=before, inputs_sha256=request['inputs_sha256'], verifier_sha256=digest(Path(__file__)))
    else:
        manifest_path = Path(request['manifest'])
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        binding = protocol['author']
        module_path, symbol = binding['key'].split('@')
        author = getattr(load_author(Path(manifest['author_directory']), module_path), symbol)(**binding['kwargs']).to(device)
        state = load_checkpoint(Path(manifest['weight']['path']))
        if digest(Path(manifest['weight']['path'])) != manifest['weight']['sha256']:
            raise ValueError('Official checkpoint changed')
        if manifest['protocol']['state_dict_key'] is not None:
            state = state[manifest['protocol']['state_dict_key']]
        converted = {key.removeprefix(manifest['protocol']['strip_prefix']):value for key,value in state.items()}
        if len(converted) != len(state):
            raise ValueError('Checkpoint key collision after prefix removal')
        state = converted
        author.load_state_dict(state, strict=True)
        attr(native, binding['network_path']).load_state_dict(state, strict=True)
        author.eval(); native.eval()
        if stage in {'forward','parity'}:
            matrices = {side:{h['name']:torch.zeros((h['classes'],h['classes']), dtype=torch.int64, device=device) for h in protocol['heads']} for side in ('author','opencd')}
            differences = {h['name']:0 for h in protocol['heads']}
            maximum = 0.
            limit = len(dataset) if stage == 'parity' else 1
            with torch.inference_mode():
                for index in range(limit):
                    row, inputs, batch, diff = batch_at(index)
                    maximum = max(maximum, diff)
                    actual = native(**batch, mode='predict')[0]
                    raw = author(*inputs['args'], **inputs['kwargs'])
                    tensors = tensor_leaves(raw)
                    if not tensors or any(not torch.isfinite(t).all() for t in tensors):
                        raise ValueError('Author output has no tensors or contains nonfinite values')
                    outputs = reference.predictions(raw)
                    targets = reference.targets(row, device)
                    for head in protocol['heads']:
                        name, classes = head['name'], head['classes']
                        target = normalize_map(targets[name]).to(device)
                        native_target = normalize_map(getattr(actual, head['native_target']).data).to(device)
                        pred = normalize_map(outputs[name]).to(device)
                        integrated = normalize_map(getattr(actual, head['native_prediction']).data).to(device)
                        if not torch.isfinite(getattr(actual,head['native_scores']).data).all():
                            raise ValueError('Nonfinite native score map: '+name)
                        if not torch.equal(target, native_target) or pred.shape != target.shape or integrated.shape != target.shape:
                            raise ValueError('Reference/native labels or output dimensions differ: '+name)
                        valid = target != head.get('ignore_index', 255)
                        if any(not torch.isfinite(v).all() or torch.any(v != v.long()) for v in (target,pred,integrated)):
                            raise ValueError('Class maps must contain finite integer indices')
                        if torch.any((target[valid] < 0)|(target[valid] >= classes)):
                            raise ValueError('Ground-truth class outside declared classes')
                        for side, value in (('author',pred),('opencd',integrated)):
                            if torch.any((value[valid]<0)|(value[valid]>=classes)):
                                raise ValueError('Prediction class outside declared classes')
                            matrices[side][name] += torch.bincount((classes*target[valid].long()+value[valid].long()).flatten(), minlength=classes**2).reshape(classes,classes)
                        differences[name] += ((pred != integrated)&valid).sum().item()
                    if (index+1)%128 == 0:
                        print(f'{index+1}/{limit} test pairs | differences={differences}', flush=True)
            report = dict(passed=not any(differences.values()), stage=stage, test_pairs=limit, dataset_counts=counts,
                          scope='full_test_inference_only' if stage=='parity' else 'single_forward_only',
                          mask_disagreements=differences, max_absolute_input_difference=maximum,
                          metrics={side:{name:confusion_scores(matrix.tolist()) for name,matrix in heads.items()} for side,heads in matrices.items()},
                          candidate_source_hashes=before, manifest_sha256=digest(manifest_path), checkpoint_keys_loaded_strictly=len(state),
                          verifier_sha256=digest(Path(__file__)))
        elif stage == 'training':
            author.train(); native.train()
            cases = []
            for index in range(min(3, len(dataset))):
                _, _, batch, _ = batch_at(index)
                # Raw source-evidenced loss is evaluated on exactly the native training inputs.
                author.load_state_dict(state, strict=True)
                attr(native, binding['network_path']).load_state_dict(state, strict=True)
                author.zero_grad(set_to_none=True); native.zero_grad(set_to_none=True)
                inputs = reference.training_inputs(batch)
                target = {head['name']:getattr(batch['data_samples'][0], head['native_target']).data.unsqueeze(0) for head in protocol['heads']}
                cpu_rng=torch.random.get_rng_state()
                cuda_rng=torch.cuda.get_rng_state_all()
                expected_loss = reference.loss(author(*inputs['args'], **inputs['kwargs']), target)
                torch.random.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state_all(cuda_rng)
                losses = native(**batch, mode='loss')
                actual_loss = sum(sum(v) if isinstance(v,list) else v for key,v in losses.items() if 'loss' in key)
                torch.testing.assert_close(actual_loss, expected_loss, atol=1e-6, rtol=1e-5)
                expected_loss.backward(); actual_loss.backward()
                native_parameters = dict(attr(native, binding['network_path']).named_parameters())
                compared = 0
                for name, parameter in author.named_parameters():
                    other = native_parameters[name]
                    if (parameter.grad is None) != (other.grad is None):
                        raise ValueError('Gradient coverage differs: '+name)
                    if parameter.grad is not None:
                        if not torch.isfinite(parameter.grad).all() or not torch.isfinite(other.grad).all():
                            raise ValueError('Nonfinite gradient: '+name)
                        torch.testing.assert_close(parameter.grad, other.grad, atol=1e-5, rtol=1e-3)
                        compared += 1
                if not compared:
                    raise ValueError('No parameter gradients')
                torch.optim.SGD(author.parameters(),lr=1e-3).step()
                torch.optim.SGD(native.parameters(),lr=1e-3).step()
                for name, parameter in author.named_parameters():
                    torch.testing.assert_close(parameter, native_parameters[name], atol=1e-5, rtol=1e-4)
                cases.append(dict(author_loss=expected_loss.item(), native_loss=actual_loss.item(), finite_gradient_tensors=compared))
            attr(native,binding['network_path']).load_state_dict(state,strict=True)
            initial = run/'official-native-init.pth'
            torch.save({'state_dict':native.state_dict()},initial)
            del author, native, native_parameters, parameter, other, expected_loss, actual_loss, losses, batch
            gc.collect(); torch.cuda.empty_cache()
            actions = []
            for action in ('check','train','resume','test'):
                result = subprocess.run([sys.executable,'-X','utf8','-B',str(Path(__file__)),str(request_path),'native-'+action], capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=request['settings'].get('stage_timeout_seconds',1800))
                (run/('native-'+action+'.log')).write_text(result.stdout+result.stderr,encoding='utf-8')
                if result.returncode:
                    raise RuntimeError('Native '+action+' failed: '+str(run/('native-'+action+'.log')))
                actions.append(json.loads((run/('native-'+action+'.json')).read_text(encoding='utf-8')))
            first = torch.load(run/'native/iter_64.pth', map_location='cpu',weights_only=False)
            second = torch.load(run/'native/iter_128.pth', map_location='cpu',weights_only=False)
            if first['meta']['iter'] != 64 or second['meta']['iter'] != 128 or not first['optimizer']['state'] or not second['optimizer']['state']:
                raise ValueError('Optimizer/checkpoint persistence missing')
            if not any(not torch.equal(first['state_dict'][key],second['state_dict'][key]) for key in first['state_dict']):
                raise ValueError('Native parameters did not update across resume')
            for saved in (first,second):
                if not all(torch.isfinite(v).all() for v in saved['state_dict'].values()):
                    raise ValueError('Nonfinite saved model state')
            report = dict(passed=True, initialization='official_checkpoint', candidate_source_hashes=before,
                          manifest_sha256=digest(manifest_path), updates=128, dataset_counts=counts, actions=actions,
                          training_math=cases, scope='training_function_only_not_convergence', verifier_sha256=digest(Path(__file__)),
                          checks=['author_loss_gradient_update_parity','full_dataset_configuration','native_train_validate',
                                  'optimizer_resume_64_to_128','changed_checkpoint_weights','new_process_full_test'])
        elif stage.startswith('native-'):
            action = stage.removeprefix('native-')
            del author,native,state,converted
            gc.collect();torch.cuda.empty_cache()
            if action == 'check':
                report = dict(action=action,state='succeeded',result={'dataset_counts':counts})
            else:
                from mmengine.runner import Runner
                for split in ('train','val','test'):
                    cfg[f'{split}_dataloader'].num_workers = 0
                    cfg[f'{split}_dataloader'].persistent_workers = False
                cfg.work_dir = str(run/'native')
                cfg.train_cfg = dict(type='IterBasedTrainLoop', max_iters=64 if action=='train' else 128,val_interval=64)
                cfg.default_hooks.checkpoint = dict(type='CheckpointHook',by_epoch=False,interval=64,max_keep_ckpts=2)
                cfg.load_from = str(run/'official-native-init.pth' if action=='train' else run/'native/iter_64.pth' if action=='resume' else run/'native/iter_128.pth')
                cfg.resume = action == 'resume'
                # MMEngine optimizer/history metadata is from this verifier's own checkpoint.
                if not Path(cfg.load_from).resolve(strict=True).is_relative_to(run.resolve()):
                    raise ValueError('Native checkpoint is outside this verification run')
                os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
                runner = Runner.from_cfg(cfg)
                metrics = runner.test() if action=='test' else runner.train()
                report = dict(action=action,state='succeeded',result={'iteration':runner.iter,'dataset_counts':counts},work_dir=cfg.work_dir)
            report.setdefault('work_dir',str(run/'native'))
        else:
            raise ValueError('Unknown verification stage')
    if before != fingerprint_files(project, candidate['files']):
        raise ValueError('Candidate changed during staged verification')
    write(run/(stage+'.json'), report)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
