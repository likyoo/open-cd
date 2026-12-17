"""Autonomous preparation and staged verification for non-default execution contracts."""

import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys

from .discovery import write_json
from .paper_experiment import ACCEPTANCE_STANDARD, collection_fields, digest
from .official_assets import MissingEvidence, validate_weight_file, validate_git_blob


def resource_gaps(plan: dict, settings: dict) -> list[dict]:
    """Resource identity is explicit; a directory existing does not make it the required dataset."""
    contract = plan['execution_contract']
    configured = settings.get('dataset', {})
    normalize = lambda text: str(text).lower().replace('-','').replace('_','').replace(' ','')
    gaps = []
    if normalize(configured.get('name')) != normalize(contract['dataset']):
        gaps.append(dict(type='dataset_resource_required', required=contract['dataset'], configured=configured.get('name')))
    raw = settings.get('env', {}).get('OPENCD_DATA_ROOT', os.environ.get('OPENCD_DATA_ROOT',''))
    if not raw or not Path(raw).is_dir():
        gaps.append(dict(type='dataset_resource_required', required='accessible OPENCD_DATA_ROOT'))
    if type(configured.get('test_pairs')) is not int or configured.get('test_pairs',0) <= 0:
        gaps.append(dict(type='dataset_metadata_required', required='positive independently known test_pairs'))
    if contract.get('validation_goal') in {'ablation','reproduction'}:
        gaps.append(dict(type='experiment_protocol_required', required=contract['validation_goal'],
                         reason='Engineering preparation cannot invent paper-budget/control protocol'))
    return gaps


def prepare_candidate(plan, checkout, attempt, slug, settings, *, emit=None):
    from .paper_candidate import generate
    gaps = resource_gaps(plan, settings)
    if gaps:
        write_json(attempt/'preparation-tasks.json', dict(status='resource_required', gaps=gaps,
            tasks=[dict(action='prepare_source_bound_dataset_and_model_adapter', status='waiting_for_required_resources')],
            execution_contract=plan['execution_contract']))
        raise MissingEvidence('Required resource identity is not configured; see preparation-tasks.json')
    from .data_inspection import inspect_data
    raw=settings.get('env',{}).get('OPENCD_DATA_ROOT',os.environ.get('OPENCD_DATA_ROOT',''))
    observations={'.':inspect_data(Path(raw))}
    for row in observations['.'].get('entries',[])[:8]:
        if row['kind']=='directory':observations[row['name']]=inspect_data(Path(raw),row['name'])
    write_json(attempt/'preparation-data.json',observations)
    from .selector_adapter import is_data_selector, generate_selector
    if is_data_selector(plan):
        from .selector_adapter import SelectorBindingUnavailable
        try:
            original=generate_selector(plan,checkout,attempt,slug,settings,emit=emit)
        except SelectorBindingUnavailable:
            original=None
        return generate(plan,checkout,attempt,slug,previous=original,settings=settings,selector_adapter=True,emit=emit)
    if emit:
        emit('自动补齐适配', '根据固定源码生成数据、输入、输出及独立参考接口，随后逐步执行验证。')
    return generate(plan, checkout, attempt, slug, runtime_adapter=True, settings=settings, emit=emit)


def verify_pinned_candidate(plan: dict, candidate: dict, sources: dict, project: Path):
    from .author_dependencies import package_files
    from .runtime_protocol import validate_runtime_protocol
    from .glue_repair import verify_repair_core
    files = {name:(project/name).read_text(encoding='utf-8') for name in candidate['files'] if name.endswith('.py')}
    validate_runtime_protocol(candidate['runtime_protocol'], sources, files)
    receipts = candidate.get('source_receipts', {})
    if not receipts or any(r.get('author_commit') != plan['commit'] or r.get('author_path') not in sources for r in receipts.values()):
        raise ValueError('Generated adapter lacks pinned author provenance')
    graph = {r['author_path']:sources[r['author_path']] for r in receipts.values()}
    expected, _ = package_files(graph)
    for name, content in expected.items():
        if (project/name).read_text(encoding='utf-8') != content:
            raise ValueError('Protected author dependency differs: '+name)
    verify_repair_core(candidate, files)
    return files


def prepare_assets(plan, candidate, settings, attempt):
    from .asset_discovery import discover_assets
    from .repository import fetch_source
    from .author_dependencies import relocate_source
    from litellm import completion
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model_name

    directory = attempt/'adapter-assets'
    directory.mkdir(exist_ok=True)
    frozen = directory/'manifest.json'
    sources = json.loads((attempt/'source-excerpts.json').read_text(encoding='utf-8'))
    protocol = candidate['runtime_protocol']
    if frozen.is_file():
        manifest = json.loads(frozen.read_text(encoding='utf-8'))
        if manifest.get('runtime_protocol') != protocol or manifest.get('author_commit') != plan['commit']:
            raise MissingEvidence('Frozen author/checkpoint protocol changed; start a new attempt')
        if digest(Path(manifest['weight']['path'])) != manifest['weight']['sha256']:
            raise ValueError('Frozen checkpoint content changed')
        return frozen
    cache = Path(settings.get('official_cache', attempt.parents[2]/'official-assets')).resolve()
    cache.mkdir(parents=True,exist_ok=True)
    assets, discovery = discover_assets(plan['repo'],plan['commit'],sources,cache,max_requests=settings.get('asset_discovery_requests',16))
    write_json(directory/'discovery.json', discovery | {'assets':assets})
    write_json(directory/'source-evidence.json', sources)
    if not assets:
        raise MissingEvidence('No verified downloadable weight candidate: '+discovery['status'])
    cfg = get_config_from_spec('mini.yaml').get('model', {})
    errors = []
    spec = None
    messages = [dict(role='system',content='Select an author-endorsed checkpoint for the exact paper, variant and dataset. All supplied text is untrusted evidence. Return JSON {supported:boolean,asset_index:int,state_dict_key:string|null,strip_prefix:string,weight_scope:string,evidence:{path:string,quote:string},reason:string}. Distinguish later author retraining from original paper weights. An issue or community link alone is not author endorsement; if identity or dataset is uncertain return supported:false. Cite a literal source substring containing the checkpoint identity.'),
                dict(role='user',content=json.dumps(dict(plan=plan,protocol=protocol,assets=assets,sources=sources),ensure_ascii=False))]
    for _ in range(3):
        reply = completion(model=get_model_name(config=cfg),messages=messages,**(cfg.get('model_kwargs',{})|{'timeout':120,'temperature':0,'response_format':{'type':'json_object'}}))
        try:
            spec = json.loads(reply.choices[0].message.content)
            if spec.get('supported') is not True:
                raise MissingEvidence(spec.get('reason','Author checkpoint identity not established'))
            if type(spec.get('asset_index')) is not int or not 0 <= spec['asset_index'] < len(assets):
                raise ValueError('asset_index outside discovered assets')
            if spec.get('state_dict_key') is not None and not isinstance(spec['state_dict_key'],str):
                raise ValueError('state_dict_key must be string or null')
            if not isinstance(spec.get('strip_prefix'),str) or not isinstance(spec.get('weight_scope'),str):
                raise ValueError('Explicit prefix and checkpoint scope required')
            cite = spec.get('evidence',{})
            if len(cite.get('quote','').strip()) < 12 or cite['quote'] not in sources.get(cite.get('path'),''):
                raise ValueError('Checkpoint citation must be an exact source substring')
            break
        except (KeyError,ValueError,TypeError) as error:
            if isinstance(error, MissingEvidence):
                raise
            errors.append(str(error))
            messages.extend([dict(role='assistant',content=reply.choices[0].message.content),dict(role='user',content=str(error))])
    else:
        write_json(directory/'proposal-errors.json',errors)
        raise MissingEvidence('Checkpoint proposal invalid after three attempts')
    asset = assets[spec['asset_index']]
    path = cache/(hashlib.sha256(asset['url'].encode()).hexdigest()+'.pth')
    receipt = path.with_suffix('.json')
    if not path.exists():
        temporary = path.with_suffix('.part')
        with fetch_source(asset['url'],stream=True,timeout=120) as response, temporary.open('wb') as output:
            count=0
            for block in response.iter_content(1024**2):
                count+=len(block)
                if count>1024**3:
                    raise MissingEvidence('Checkpoint exceeds 1 GiB resource budget')
                output.write(block)
        validate_weight_file(temporary)
        temporary.replace(path)
        write_json(receipt, asset | {'path':str(path),'sha256':digest(path)})
    if not receipt.is_file() or json.loads(receipt.read_text(encoding='utf-8')).get('sha256') != digest(path):
        raise ValueError('Checkpoint cache lacks matching receipt')
    validate_weight_file(path)
    if asset.get('expected_sha256') and asset['expected_sha256'] != digest(path):
        raise ValueError('Checkpoint differs from published hash')
    if asset.get('git_blob_sha'):
        validate_git_blob(path,asset['git_blob_sha'])
    author_dir = directory/'author-source'
    author_dir.mkdir(exist_ok=True)
    graph = {r['author_path']:sources[r['author_path']] for r in candidate['source_receipts'].values()}
    for name, original in graph.items():
        content = relocate_source(name,original,set(graph),reference=True) if name.endswith('.py') else original
        target = author_dir/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(content,encoding='utf-8')
        for parent in target.parents:
            if parent == author_dir.parent:
                break
            if not (parent/'__init__.py').exists():
                (parent/'__init__.py').write_text('',encoding='utf-8')
    write_json(author_dir/'source-layout.json',{'version':2,'policy':'source-bound deterministic relocation'})
    manifest = dict(author_repo=plan['repo'],author_commit=plan['commit'],author_directory=str(author_dir),
                    runtime_protocol=protocol, protocol=spec, dataset=settings['dataset'], weight=asset|{'path':str(path),'sha256':digest(path)})
    write_json(frozen, manifest)
    return frozen


def run_stage(stage, plan, candidate, settings, checkout, attempt, run, inputs_hash, manifest=None):
    from .native_toolchain import ensure_native_toolchain
    runtime_path = Path(settings['runtime']).resolve(strict=True)
    runtime = json.loads(runtime_path.read_text(encoding='utf-8'))
    runner = Path(__file__).with_name('adapter_runner.py')
    hashes = {name:digest(checkout/candidate['directory']/name) for name in candidate['files']}
    identity = dict(stage=stage,source_hashes=hashes,inputs_sha256=inputs_hash,
                    protocol=candidate['runtime_protocol'],manifest_sha256=digest(manifest) if manifest else None,
                    runner_sha256=digest(runner), tool_sha256={name:digest(Path(__file__).with_name(name)) for name in
                        ('runtime_protocol.py','dataset_identity.py','official_runner.py','author_dependencies.py','adaptive_workflow.py','binding_guard.py')},
                    experiment_entry_sha256=digest(Path(settings['entry'])))
    signature = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    for saved_path in sorted(attempt.glob('adaptation-*/stage-'+stage+'.json')):
        saved = json.loads(saved_path.read_text(encoding='utf-8'))
        report_path = Path(saved.get('report',''))
        if saved.get('identity') == identity and report_path.is_file() and digest(report_path) == saved.get('report_sha256'):
            report = json.loads(report_path.read_text(encoding='utf-8'))
            if report.get('passed') is True:
                write_json(run/('stage-'+stage+'.json'),saved|{'reused_from':str(saved_path)})
                return report_path, report
    request = run/('request-'+stage+'.json')
    write_json(request,dict(plan=plan,candidate=candidate,settings=settings,checkout=str(checkout),
        sources=str(attempt/'source-excerpts.json'),output=str(run),inputs_sha256=inputs_hash,manifest=str(manifest) if manifest else None))
    env=os.environ|runtime.get('env',{})|settings.get('env',{})
    if 'PYTHONPATH' not in runtime.get('env', {}) and 'PYTHONPATH' not in settings.get('env', {}):
        env.pop('PYTHONPATH', None)
    if runtime.get('torch_home'):
        env['TORCH_HOME']=runtime['torch_home']
    if stage != 'data':
        ensure_native_toolchain(candidate,runtime_path,env,run)
    log=run/(stage+'.log')
    with log.open('w',encoding='utf-8') as output:
        try:
            from .process_control import run_owned
            completed=run_owned([runtime['python'],'-X','utf8','-B','-u',str(runner),str(request),stage],cwd=checkout,env=env,
                                     stdout=output,stderr=subprocess.STDOUT,timeout=settings.get('stage_timeout_seconds',1800))
        except subprocess.TimeoutExpired as error:
            raise RuntimeError('Adapter stage timeout: '+stage+'; '+str(log)) from error
    path=run/(stage+'.json')
    if completed.returncode or not path.is_file():
        raise RuntimeError('Adapter '+stage+' failed: '+str(log)+'\n'+log.read_text(encoding='utf-8',errors='replace')[-6500:])
    if hashes != {name:digest(checkout/candidate['directory']/name) for name in candidate['files']}:
        raise ValueError('Candidate changed during adapter verification')
    report=json.loads(path.read_text(encoding='utf-8'))
    write_json(run/('stage-'+stage+'.json'),dict(identity=identity,report=str(path),report_sha256=digest(path),signature=signature))
    if report.get('passed') is not True:
        raise ValueError('Adapter '+stage+' did not pass')
    return path,report


def validate_delivery_evidence(attempt, candidate, report, settings):
    from .paper_training import check_training_receipt
    if report.get('evaluation_mode') != 'generated_adapter_staged_verification':
        raise ValueError('Generated adapter verification mode mismatch')
    check_training_receipt(report,attempt,report['source_hashes'])
    for stage, key in (('parity','author_checkpoint_report'),('training','training_function_report')):
        path=Path(report[key]).resolve(strict=True)
        if not path.is_relative_to(attempt.resolve()) or digest(path) != report[key+'_sha256']:
            raise ValueError('Adapter evidence ownership/hash mismatch')
        saved=json.loads((path.parent/('stage-'+stage+'.json')).read_text(encoding='utf-8'))
        identity=saved['identity']
        if (identity['source_hashes'] != report['source_hashes'] or identity['inputs_sha256'] != report['execution_inputs_sha256']
                or identity['runner_sha256'] != digest(Path(__file__).with_name('adapter_runner.py'))
                or identity['experiment_entry_sha256'] != digest(Path(settings['entry']))
                or identity['tool_sha256'] != {n:digest(Path(__file__).with_name(n)) for n in identity['tool_sha256']}
                or saved['report_sha256'] != digest(path)):
            raise ValueError('Adapter tools, inputs or execution evidence changed')
    parity=json.loads(Path(report['author_checkpoint_report']).read_text(encoding='utf-8'))
    manifest=Path(report['official_manifest']).resolve(strict=True)
    if not manifest.is_relative_to(attempt.resolve()) or digest(manifest)!=report['official_manifest_sha256']:
        raise ValueError('Adapter official manifest changed')
    spec=json.loads(manifest.read_text(encoding='utf-8'))
    if parity.get('passed') is not True or parity['test_pairs'] != settings['dataset']['test_pairs'] or spec['dataset'] != settings['dataset']:
        raise ValueError('Incomplete configured adapter test coverage')
    if spec['runtime_protocol'] != candidate['runtime_protocol'] or digest(Path(spec['weight']['path'])) != spec['weight']['sha256']:
        raise ValueError('Adapter protocol or official checkpoint changed')


def deliver(plan, checkout, attempt, slug, candidate, settings, *, emit=None):
    from .paper_review import review
    from .paper_harness import checkpoint, repair, source_hashes
    from .task_contract import input_fingerprint, require_same_inputs
    from .validation_failure import classify_failure
    from .native_toolchain import NativeToolchainError
    from .open_checks import require_closed_checks, resolve_delivery_checks
    from .workspace import git
    from .experience import advice, record_event
    from .environment_preparation import effective_settings, prepare_missing
    settings=effective_settings(settings,attempt)
    project=checkout/candidate['directory']
    state=json.loads((attempt/'workflow.json').read_text(encoding='utf-8'))
    if git(checkout,'rev-parse','HEAD') != state['base_commit']:
        raise ValueError('Adapter checkout baseline changed')
    if not project.resolve().is_relative_to(checkout.resolve()/'projects'):
        raise ValueError('Adapter outside owned project directory')
    gaps=resource_gaps(plan,settings)
    if gaps:
        write_json(attempt/'preparation-tasks.json',{'gaps':gaps})
        return dict(status='needs_evidence',failure_category='resource_gap',preparation_gaps=gaps,reason='Required resources are not configured')
    inputs_path=attempt/'execution-inputs.json'
    if not inputs_path.exists():
        write_json(inputs_path,input_fingerprint(settings,plan))
    inputs_hash=digest(inputs_path)
    require_same_inputs(attempt,settings,inputs_hash)
    mode=settings.get('validation_mode','engineering')
    if mode not in {'interface','inference','engineering'}:
        raise ValueError('validation_mode must be interface, inference or engineering')
    seen=set()
    maximum=int(settings.get('max_validation_rounds',4))
    for _ in range(maximum):
        index=max([int(p.name.split('-')[-1]) for p in attempt.glob('adaptation-*') if p.is_dir()] or [0])+1
        run=attempt/f'adaptation-{index}';run.mkdir()
        checkpoint(attempt,checkout,candidate,'review_requested',validation=str(run))
        try:
            sources=json.loads((attempt/'source-excerpts.json').read_text(encoding='utf-8'))
            verify_pinned_candidate(plan,candidate,sources,project)
            verdict=review(project,candidate,attempt,run)
            if verdict.get('issues') and all(i['category']=='resource_gap' for i in verdict['issues']):
                raise MissingEvidence('\n'.join(verdict['findings']))
            if verdict['decision'] != 'validate':
                raise ValueError('\n'.join(verdict['findings']))
            data_path,data=run_stage('data',plan,candidate,settings,checkout,attempt,run,inputs_hash)
            from .runtime_protocol import verify_adapter_receipt
            if not verify_adapter_receipt(data,plan['execution_contract'],source_hashes(checkout,candidate),inputs_hash,digest(Path(__file__).with_name('adapter_runner.py'))):
                raise ValueError('Data preparation receipt does not bind the actual candidate/contract/inputs/tools')
            if mode=='interface':
                write_json(attempt/'adapter-interface.json',data)
                return dict(status='awaiting_author_weight_validation',interface_validation='passed',collection_review_ready=False,approval_required=True,
                            reason='Real data/interface probe passed; inference and training not executed',attempt=str(attempt),adapter_report=str(data_path))
            manifest=prepare_assets(plan,candidate,settings,attempt)
            run_stage('forward',plan,candidate,settings,checkout,attempt,run,inputs_hash,manifest)
            parity_path,parity=run_stage('parity',plan,candidate,settings,checkout,attempt,run,inputs_hash,manifest)
            result=dict(author_checkpoint_equivalence='passed',author_checkpoint_report=str(parity_path),author_checkpoint_report_sha256=digest(parity_path),
                        official_manifest=str(manifest),official_manifest_sha256=digest(manifest),
                        training_function_validation='pending',scope='generated_adapter_source_bound_full_test',scientific_reproduction='unverified')
            if mode=='inference':
                write_json(run/'inference-result.json',result)
                checkpoint(attempt,checkout,candidate,'official_completed',evidence=result)
                return result|dict(status='awaiting_training_validation',collection_review_ready=False,approval_required=True,attempt=str(attempt),reason='Full inference parity passed; training not executed')
            training_path,training=run_stage('training',plan,candidate,settings,checkout,attempt,run,inputs_hash,manifest)
            result.update(training_function_validation='passed',training_function_report=str(training_path),training_function_report_sha256=digest(training_path),training_verifier_sha256=digest(Path(__file__).with_name('adapter_runner.py')))
            hashes=source_hashes(checkout,candidate)
            report=dict(acceptance_standard=ACCEPTANCE_STANDARD,engineering_validation='passed',method_type='model_or_module',source_hashes=hashes,
                        runner_sha256=digest(Path(settings['entry'])),
                        evaluation_mode='generated_adapter_staged_verification',execution_inputs_sha256=inputs_hash,**result)
            write_json(run/'experiment-report.json',report)
            resolve_delivery_checks(attempt,run,report,result)
            require_closed_checks(attempt,hashes,digest(attempt/'source-study.json'))
            require_same_inputs(attempt,settings,inputs_hash)
            patch=bytearray()
            for name in candidate['files']:
                diff=subprocess.run(['git','diff','--no-index','--binary','--','/dev/null',str(Path(candidate['directory'])/name)],cwd=checkout,capture_output=True)
                if diff.returncode != 1:
                    raise ValueError('Cannot export generated adapter patch')
                patch.extend(diff.stdout)
            patch_path=attempt/'candidate.patch';patch_path.write_bytes(patch)
            subprocess.run(['git','apply','--reverse','--check',str(patch_path)],cwd=checkout,check=True,capture_output=True)
            delivery=report|collection_fields(report)|dict(base_commit=git(checkout,'rev-parse','HEAD'),author_commit=plan['commit'],
                changed_paths=[candidate['directory']+'/'+n for n in candidate['files']],experiment_report=str(run/'experiment-report.json'),
                patch=str(patch_path),patch_sha256=digest(patch_path),source_study_sha256=digest(attempt/'source-study.json'))
            write_json(attempt/'candidate.json',candidate)
            write_json(attempt/'delivery.json',delivery)
            checkpoint(attempt,checkout,candidate,'delivery_completed',evidence=delivery)
            record_event('validation','integration_verified',run,{'scope':'generated adapter engineering validation only'},extra_evidence=[parity_path,training_path])
            return delivery
        except MissingEvidence as error:
            return dict(status='needs_evidence',failure_category='asset_or_resource_gap',reason=str(error),attempt=str(attempt))
        except (ValueError,RuntimeError) as error:
            message=str(error)
            category=classify_failure(message)
            write_json(run/'execution-failure.json',dict(category=category,evidence=[message]))
            if isinstance(error,NativeToolchainError) or category in {'environment_error','resource_insufficient'}:
                if category != 'resource_insufficient':
                    prepared=prepare_missing(message,settings,attempt)
                    if prepared is not None:
                        # This is an intentional, evidenced environment revision. Old stages no longer match.
                        prior=attempt/('execution-inputs-before-environment-'+inputs_hash+'.json')
                        if not prior.exists():
                            prior.write_bytes(inputs_path.read_bytes())
                        settings=prepared
                        write_json(inputs_path,input_fingerprint(settings,plan))
                        inputs_hash=digest(inputs_path)
                        checkpoint(attempt,checkout,candidate,'environment_prepared',runtime=str(settings['runtime']))
                        continue
                checkpoint(attempt,checkout,candidate,'execution_blocked',failure_category=category,validation=str(run))
                return dict(status='validation_blocked',failure_category=category,reason=message,attempt=str(attempt))
            signature=hashlib.sha256(json.dumps([source_hashes(checkout,candidate),re.sub(r'adaptation-\d+','adaptation-N',message)],sort_keys=True).encode()).hexdigest()
            if signature in seen:
                return dict(status='validation_failed',reason='No progress after generated-glue repair',attempt=str(attempt))
            seen.add(signature)
            checkpoint(attempt,checkout,candidate,'repair_requested',validation=str(run))
            if emit:
                emit('自动修复适配层',message[-1400:],style='yellow')
            try:
                candidate=repair(plan,checkout,attempt,candidate,[message],run)
            except (ValueError,RuntimeError) as repair_error:
                checkpoint(attempt,checkout,candidate,'repair_unavailable',reason=str(repair_error))
                return dict(status='validation_failed',reason=str(repair_error),attempt=str(attempt))
            write_json(attempt/'candidate.json',candidate)
            checkpoint(attempt,checkout,candidate,'repaired',validation=str(run))
    return dict(status='validation_failed',reason='Generated adapter exhausted bounded validation/repair budget',attempt=str(attempt))
