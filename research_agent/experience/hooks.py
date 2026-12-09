import json
import os
from pathlib import Path

from .store import ExperienceStore, redact


def context() -> tuple[ExperienceStore, dict] | None:
    root=os.environ.get('OPENCD_EXPERIENCE_ROOT')
    return (ExperienceStore(Path(root)),json.loads(os.environ.get('OPENCD_EXPERIENCE_ENV','{"runtime":"unidentified"}'))) if root else None


def attempt_root(directory: Path) -> Path:
    return next((p for p in (directory,*directory.parents) if (p/'workflow.json').is_file()),directory)


def stage_environment(environment: dict, stage: str) -> dict:
    result={k:v for k,v in environment.items() if k!='stage_scopes'}
    source_stages={'workflow','source_study','candidate','review','repair'}
    scope=environment.get('stage_scopes',{}).get(stage,'source_only' if stage in source_stages else environment.get('execution_scope','unidentified'))
    if scope not in {'source_only','cpu','cuda'}: raise ValueError('Invalid stage execution scope')
    return result|{'execution_scope':scope}


def advice(stage: str, directory: Path, symptoms: list[str] | None = None) -> str:
    configured=context()
    if not configured: return ''
    store,environment=configured
    root=attempt_root(directory)
    try:
        snapshot=root/'experience-snapshot.json'
        if not snapshot.exists():
            rows=[store.skill(p.stem)|{'_skill_sha256':__import__('hashlib').sha256(p.read_bytes()).hexdigest(), '_validation_sha256':__import__('hashlib').sha256((store.root/'validations'/(p.stem+'.json')).read_bytes()).hexdigest()} for p in sorted((store.root/'skills').glob('*.json')) if store.state(p.stem)=='active' and store.validated(p.stem)]
            store.write(snapshot,{'environment':environment,'skills':rows,'tool_sha256':{p.name:__import__('hashlib').sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}})
        frozen=json.loads(snapshot.read_text(encoding='utf-8'))
        if frozen['environment']!=environment: raise ValueError('Experience environment changed within attempt')
        query_environment=stage_environment(environment,stage)
        matches=[]
        for row in frozen['skills']:
            scope=row['scope']
            proof=store.root/'validations'/(row['version']+'.json')
            if (scope['stage']==stage and set(scope['symptoms'])<=set(symptoms or ['stage_entry'])
                and all(query_environment.get(k)==v for k,v in scope['environment'].items())
                and store.valid_evidence(row['evidence']) and proof.is_file()
                and store.validated(row['version'])
                and row['_skill_sha256']==__import__('hashlib').sha256((store.root/'skills'/(row['version']+'.json')).read_bytes()).hexdigest()
                and row['_validation_sha256']==__import__('hashlib').sha256(proof.read_bytes()).hexdigest()):
                matches.append(row)
        store.write(root/('experience-query-'+stage+'.json'),dict(stage=stage,query_environment=query_environment,snapshot_sha256=__import__('hashlib').sha256(snapshot.read_bytes()).hexdigest(),versions=[r['version'] for r in matches]))
        return '\nAdvisory experience only: recheck current source/evidence; never override approval or acceptance.\n'+json.dumps(redact(matches),ensure_ascii=False)[:12000] if matches else ''
    except Exception as error:
        store.write(root/'experience-error.json',{'stage':stage,'error':redact(str(error))})
        return ''


def observed_execution(directory: Path) -> tuple[str, bool]:
    checkpoints=sorted((attempt_root(directory)/'checkpoints').glob('*.json'),key=lambda p:p.stat().st_mtime_ns)
    if checkpoints and json.loads(checkpoints[-1].read_text(encoding='utf-8')).get('stage') in {'review_requested','review_completed'}:
        return 'source_only',False
    for path in directory.rglob('parity-report.json'):
        report=json.loads(path.read_text(encoding='utf-8'))
        if type(report.get('test_pairs')) is int and report['test_pairs']>0:
            return 'cuda',True
    requested=any(directory.rglob('experiment-report.json'))
    for path in (attempt_root(directory)/'checkpoints').glob('*.json'):
        if json.loads(path.read_text(encoding='utf-8')).get('stage') in {'official_requested','training_requested','official_completed','training_completed'}:
            requested=True
    return ('unknown' if requested else 'source_only'),False


def record_event(stage: str, outcome: str, directory: Path, details: dict, symptoms: list[str] | None = None) -> str | None:
    configured=context()
    if not configured: return None
    store,environment=configured
    try:
        paths=[p for p in directory.glob('*.json') if not p.name.startswith('experience-') and p.name!='workflow.json']
        workflow=directory/'workflow.json'
        if workflow.is_file():
            content=workflow.read_bytes()
            frozen_workflow=directory/('experience-workflow-'+__import__('hashlib').sha256(content).hexdigest()+'.json')
            if frozen_workflow.exists() and frozen_workflow.read_bytes()!=content:
                raise ValueError('Immutable workflow evidence snapshot was modified')
            if not frozen_workflow.exists(): frozen_workflow.write_bytes(content)
            paths.append(frozen_workflow)
        paths.extend(directory.glob('pair-choice-*.raw.txt'))
        event_stage=stage
        observed,gpu_observed=observed_execution(directory)
        if outcome=='delivery_completed' and gpu_observed: event_stage='validation'
        elif stage=='validation' and observed=='source_only': event_stage='review'
        event_environment=stage_environment(environment,event_stage)
        event_environment['execution_scope']=observed
        provenance={'configured_execution_scope':environment.get('execution_scope','unidentified'),
                    'observed_execution_scope':observed,'gpu_execution_observed':gpu_observed,'workflow_stage':stage}
        identity=store.case(event_stage,outcome,symptoms or ['stage_entry'],event_environment,paths,details|{'provenance':provenance})
        store.write(directory/'experience-event.json',{'case_id':identity,'stage':event_stage,'workflow_stage':stage,'outcome':outcome})
        if os.environ.get('OPENCD_EXPERIENCE_DISTILL')=='1':
            from .distill import distill
            distill(store,identity)
        return identity
    except Exception as error:
        store.write(directory/'experience-error.json',{'stage':stage,'error':redact(str(error))})
        return None
