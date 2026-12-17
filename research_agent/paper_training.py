"""Contribution-aware training-function evidence, separate from paper convergence."""

import json
import os
import shutil
from pathlib import Path
import subprocess
from threading import Event, Thread

from .discovery import write_json
from .paper_experiment import digest, latest_progress


def exact_evidence(value, sources: dict, field: str, *, allow_multiple: bool = False) -> list[dict]:
    if isinstance(value, list) and not allow_multiple:
        raise ValueError(field + ' requires one {path,quote} object')
    refs = value if isinstance(value, list) else [value]
    if not refs:
        raise ValueError(field + ' must contain at least one exact source reference')
    for index, cite in enumerate(refs):
        if not isinstance(cite, dict) or not isinstance(cite.get('path'), str) or not isinstance(cite.get('quote'), str):
            raise ValueError(f'{field}[{index}] requires string path and quote')
        if len(cite['quote'].strip()) < 12 or cite['quote'] not in sources.get(cite['path'], ''):
            raise ValueError(f'{field}[{index}].quote is not an exact contiguous substring of {cite["path"]}; copy literal source without omitted lines or paraphrase. Use a list of separate exact references for distant statements.')
    return refs


def validate_training_spec(spec, sources):
    if not isinstance(spec,dict) or spec.get('kind') not in {'author_function','author_module','cross_entropy','bce_logits'}:
        raise ValueError('尚未确认作者训练损失，不能以推理通过代替训练验收。')
    exact_evidence(spec.get('evidence'), sources, 'training_loss.evidence')
    indices=spec.get('output_indices')
    if indices is not None and (not isinstance(indices,list) or not indices or any(type(i) is not int for i in indices)):
        raise ValueError('训练监督输出索引无效。')
    from math import isfinite
    count = 1 if indices is None else len(indices)
    weights = spec.get('output_weights', [1.0] * count)
    if (not isinstance(weights,list) or len(weights)!=count
        or any(type(w) not in (int,float) or not isfinite(w) or w<=0 for w in weights)):
        raise ValueError('训练输出权重必须逐输出匹配且为有限正数。')
    if spec.get('label_resize_mode') not in (None,'nearest'):
        raise ValueError('不支持的作者标签缩放模式。')
    for field, needed in (('output_weights_evidence', weights != [1.0]*count),
                          ('label_resize_evidence',spec.get('label_resize_mode') is not None)):
        if needed or spec.get(field) is not None:
            exact_evidence(spec.get(field), sources, 'training_loss.' + field)
    if spec['kind'] in {'author_function','author_module'} and (spec.get('path') not in sources or not spec.get('name','').isidentifier()):
        raise ValueError('作者损失函数入口尚未确认。')
    if spec['kind']=='author_function' and (spec.get('target_layout') not in {'NHW','N1HW'} or spec.get('target_dtype') not in {'float','long'}):
        raise ValueError('Author function requires evidenced target_layout NHW/N1HW and target_dtype float/long')
    if spec['kind']=='author_function':
        exact_evidence(spec.get('target_evidence'), sources, 'training_loss.target_evidence', allow_multiple=True)
    if spec['kind'] in {'author_module', 'author_function'}:
        from .official_runner import author_loss_definition
        author_loss_definition(sources[spec['path']],spec['name'])


def check_training_receipt(report, run, source_hashes):
    path=Path(report['training_function_report']).resolve(strict=True)
    if not path.is_relative_to(run.resolve()) or digest(path)!=report['training_function_report_sha256']:
        raise ValueError('训练验收报告归属或哈希不符。')
    evidence=json.loads(path.read_text(encoding='utf-8'))
    required={'author_loss_gradient_update_parity','full_dataset_configuration','native_train_validate',
              'optimizer_resume_64_to_128','changed_checkpoint_weights','new_process_full_test'}
    if (evidence.get('passed') is not True or evidence.get('initialization')!='official_checkpoint'
        or evidence.get('candidate_source_hashes')!=source_hashes or not required<=set(evidence.get('checks',[]))
        or evidence.get('updates')!=128):
        raise ValueError('训练功能证据不满足收录条件。')
    if evidence.get('manifest_sha256') != report.get('official_manifest_sha256'):
        raise ValueError('训练与推理使用了不同的官方协议清单。')
    actions=evidence.get('actions',[])
    if ([a.get('action') for a in actions]!=['check','train','resume','test']
        or any(a.get('state')!='succeeded' for a in actions)
        or actions[1]['result'].get('iteration')!=64 or actions[2]['result'].get('iteration')!=128
        or actions[0]['result'].get('dataset_counts')!=evidence.get('dataset_counts')):
        raise ValueError('原生训练、恢复或完整数据检查证据不完整。')
    return evidence


def verifier_for(settings: dict, candidate: dict) -> Path:
    spec = candidate.get('pair_binding', {}).get('training_loss', {})
    if candidate.get('pair_binding', {}).get('source_layout_version') == 2 or (spec.get('kind') == 'author_function' and spec.get('target_layout')):
        return Path(__file__).with_name('training_verifier.py')
    return Path(settings['entry']).resolve().with_name('verify_model_training.py')


def reuse_training(checkout, candidate, settings, run, parity):
    verifier=verifier_for(settings, candidate)
    expected={n:digest(checkout/candidate['directory']/n) for n in candidate['files']}
    receipts=[]
    for checkpoint in sorted((run.parent/'checkpoints').glob('*.json'),reverse=True):
        saved=json.loads(checkpoint.read_text(encoding='utf-8'))
        current_inputs=digest(run.parent/'execution-inputs.json') if (run.parent/'execution-inputs.json').is_file() else None
        if (saved.get('execution_inputs_sha256') is not None or (run.parent/'execution-environment-revision.json').exists()) and saved.get('execution_inputs_sha256') != current_inputs:
            continue
        if saved.get('stage')=='training_completed' and saved.get('source_hashes')==expected:
            receipts.append(saved.get('evidence',{}))
    for prior in sorted(run.parent.glob('validation-*')):
        if (run.parent/'execution-environment-revision.json').exists():continue
        saved=prior/'training-resume-result.json'
        if saved.is_file(): receipts.append(json.loads(saved.read_text(encoding='utf-8')))
    for result in receipts:
        if result.get('training_function_validation')!='passed': continue
        try:
            path=Path(result['training_function_report']).resolve(strict=True)
            if not path.is_relative_to(run.parent.resolve()) or result.get('training_verifier_sha256')!=digest(verifier): continue
            evidence=check_training_receipt(result|{'official_manifest_sha256':parity['official_manifest_sha256']},path.parent.parent,expected)
            if evidence.get('verifier_sha256')!=digest(verifier): continue
            data=Path(settings['env']['OPENCD_DATA_ROOT']).resolve(strict=True)
            counts={split:len(list((data/split/'A').glob('*.png'))) for split in ('train','val','test')}
            manifest=json.loads(Path(parity['official_manifest']).read_text(encoding='utf-8'))
            if evidence.get('dataset_counts')!=counts or counts['test']!=manifest['dataset']['test_pairs'] or not all(counts.values()): continue
            actions=evidence['actions']
            if any(not Path(action['work_dir']).resolve().is_relative_to(run.parent.resolve()) for action in actions): continue
            work=Path(actions[1]['work_dir'])
            if not all((work/name).is_file() for name in ('iter_64.pth','iter_128.pth')): continue
            if path.parent.parent.resolve()!=run.resolve():
                destination=run/'training-function'/'acceptance.json'
                destination.parent.mkdir(exist_ok=True)
                if destination.exists() and digest(destination)!=digest(path): raise ValueError('Different training receipt already exists')
                if not destination.exists(): shutil.copyfile(path,destination)
                result=result|{'training_function_report':str(destination)}
            check_training_receipt(result|{'official_manifest_sha256':parity['official_manifest_sha256']},run,expected)
            write_json(run/'training-stage-reuse.json',{'source_report':str(path),'source_sha256':digest(path),'source_work_dir':str(work),
                        'scope':'same-attempt validated 128-update stage; no new GPU execution'})
            return result|{'training_stage_reused':True}
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return None


def training(plan,checkout,candidate,settings,run,parity,emit):
    if parity.get('author_checkpoint_equivalence')!='passed':
        return {'training_function_validation':'pending','training_function_reason':'先完成官方权重效果保持验收。'}
    reused=reuse_training(checkout,candidate,settings,run,parity)
    if reused is not None:
        if emit: emit('复用已验证训练功能','严格复核128步训练、恢复、完整测试和验收来源；未重跑GPU。')
        return reused
    manifest_path=Path(parity['official_manifest'])
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    sources=json.loads((run/'official-source-evidence.json').read_text(encoding='utf-8'))
    try:
        validate_training_spec(manifest['protocol'].get('training_loss'),sources)
    except ValueError as error:
        return {'training_function_validation':'pending','training_function_reason':str(error)}
    verifier=verifier_for(settings, candidate)
    if not verifier.is_file():
        return {'training_function_validation':'pending','training_function_reason':'缺少通用训练功能检查工具。'}
    runtime=Path(settings['runtime']).resolve(strict=True)
    rt=json.loads(runtime.read_text(encoding='utf-8'))
    config=checkout/candidate['directory']/'candidate.py'
    before={n:digest(config.parent/n) for n in candidate['files']}
    verifier_hash=digest(verifier)
    root=run/'training-function'
    command=[rt['python'],'-X','utf8','-B',str(verifier),'--manifest',str(manifest_path),
             '--config',str(config),'--checkout',str(checkout),'--runtime',str(runtime),'--root',str(root),
             '--reference-runner',str(Path(__file__).with_name('official_runner.py'))]
    env=os.environ|rt.get('env',{})|settings['env']
    env['OPENCD_EXPERIMENT_ENTRY']=str(Path(settings['entry']).resolve(strict=True))
    env['OPENCD_DATA_ROOT']=Path(env['OPENCD_DATA_ROOT']).resolve(strict=True).as_posix()
    if rt.get('torch_home'):
        env['TORCH_HOME']=rt['torch_home']
    if emit:
        from .paper_terminal import format_command
        emit('训练功能验收','官方权重起点；完整训练池；64 步保存并恢复到 128 步；完整验证和测试。短程分数不作收敛判断。')
        emit('运行命令',format_command(command),copyable=True)
    done=Event()
    def watch():
        previous=None
        while not done.wait(15):
            logs=sorted((root/'native').glob('*.log'),key=lambda p:p.stat().st_mtime,reverse=True)
            progress=latest_progress(logs[0]) if logs else None
            if progress and progress!=previous:
                emit('训练功能验收进度',progress)
                previous=progress
    monitor=Thread(target=watch,daemon=True) if emit else None
    if monitor: monitor.start()
    try:
        completed=subprocess.run(command,cwd=checkout,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    finally:
        done.set()
        if monitor: monitor.join()
    (run/'training-function.log').write_text(completed.stdout+completed.stderr,encoding='utf-8')
    path=root/'acceptance.json'
    if completed.returncode or not path.is_file():
        raise RuntimeError(f'训练功能验收未通过，日志：{run / "training-function.log"}\n' + completed.stdout[-5500:] + completed.stderr[-5500:])
    if before!={n:digest(config.parent/n) for n in candidate['files']} or verifier_hash!=digest(verifier):
        raise ValueError('训练验收期间候选源码或检查工具变化。')
    result={'training_function_validation':'passed','training_function_report':str(path),
            'training_function_report_sha256':digest(path),'training_verifier_sha256':verifier_hash}
    check_training_receipt(result | {'official_manifest_sha256':parity['official_manifest_sha256']},run,before)
    if emit: emit('训练功能验收通过',f'损失/梯度/更新对比、64→128 步恢复、完整验证与测试完成。\n{path}',style='green')
    return result
