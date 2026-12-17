"""Isolated fixed-paper A/B/C/D runs; reports engineering outcomes, never paper reproduction."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Optional

import typer

from .discovery import write_json
from .experience.store import redact

ARMS = {
    'A':dict(secondary=False,preparation=False,glue=False,experience=False),
    'B':dict(secondary=True,preparation=False,glue=False,experience=False),
    'C':dict(secondary=True,preparation=True,glue=True,experience=False),
    'D':dict(secondary=True,preparation=True,glue=True,experience=True),
}


def summarize(results: list[dict]) -> dict:
    summaries = {}
    for arm in ARMS:
        rows = [r for r in results if r['arm']==arm]
        if not rows:
            continue
        summaries[arm] = dict(tasks=len(rows),collection_ready=sum(r.get('collection_review_ready') is True for r in rows),
            interface_passed=sum(r.get('interface_validation')=='passed' for r in rows),
            inference_passed=sum(r.get('author_checkpoint_equivalence')=='passed' for r in rows),
            resource_blocked=sum(r.get('failure_category') in {'resource_gap','asset_or_resource_gap','capability_or_resource_gap'} for r in rows),
            experience_matched=sum(r.get('experience_matches',0)>0 for r in rows),
            seconds=sum(r.get('seconds',0) for r in rows),
            human_interventions=sum(r.get('human_interventions',0) for r in rows))
    return summaries


def benchmark(papers: Path = typer.Argument(...,exists=True,dir_okay=False),
              config: Path = typer.Option(...,exists=True,dir_okay=False),
              output: Path = typer.Option(...),
              validation_mode: str = typer.Option('interface'),
              timeout_seconds: int = typer.Option(1800,min=60,max=14400),
              execute: bool = typer.Option(False,'--execute',help='Without this flag, only prepare reviewable isolated commands.')) -> None:
    """PAPERS JSON list: [{paper_id, category, expected_outcome?}], fixed identically across all arms."""
    if validation_mode not in {'interface','inference','engineering'}:
        raise ValueError('Invalid validation mode')
    selected=json.loads(papers.read_text(encoding='utf-8'))
    if not isinstance(selected,list) or not selected or len(selected)>30 or any(not isinstance(p,dict) or not p.get('paper_id') or not p.get('category') for p in selected):
        raise ValueError('Provide 1..30 fixed paper_id/category entries')
    if len({p['paper_id'] for p in selected}) != len(selected):
        raise ValueError('Duplicate benchmark paper IDs')
    from .arxiv import normalize_id
    selected=[p|{'paper_id':'{}v{}'.format(*normalize_id(str(p['paper_id'])))} for p in selected]
    if len({p['paper_id'] for p in selected}) != len(selected):
        raise ValueError('Duplicate normalized benchmark paper IDs')
    output=output.resolve(); output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(config.read_text(encoding='utf-8'))
    for key in ('source_root','workspace_root','artifact_root','experience_root'):
        if cfg.get(key): cfg[key]=str((config.parent/Path(cfg[key])).resolve())
    for key in ('entry','runtime'):
        if cfg.get('experiment',{}).get(key):
            cfg['experiment'][key]=str((config.parent/Path(cfg['experiment'][key])).resolve())
    experience=output/'experience-frozen'
    if cfg.get('experience_root') and Path(cfg['experience_root']).is_dir():
        shutil.copytree(cfg['experience_root'],experience)
    else:
        experience.mkdir()
    tool_hashes={p.relative_to(Path(__file__).parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in Path(__file__).parent.rglob('*.py')}
    write_json(output/'manifest.json',dict(papers=selected,papers_sha256=hashlib.sha256(papers.read_bytes()).hexdigest(),
        validation_mode=validation_mode,arms=ARMS,tool_sha256=tool_hashes,
        experience_index_sha256=hashlib.sha256((experience/'index.json').read_bytes()).hexdigest() if (experience/'index.json').is_file() else None,
        scope='feature-flag ablation at one code version; no historical version claim; short engineering only'))
    commands=[]; results=[]
    for arm, switches in ARMS.items():
        arm_root=output/arm;arm_root.mkdir()
        arm_cfg=json.loads(json.dumps(cfg))
        arm_cfg['artifact_root']=str(arm_root/'artifacts')
        arm_cfg['workspace_root']=str(arm_root/'workspaces')
        arm_cfg['experience_root']=str(experience)
        arm_cfg.setdefault('experiment',{}).update(enable_preparation=switches['preparation'],validation_mode=validation_mode)
        arm_config=arm_root/'config.json';write_json(arm_config,arm_cfg)
        for paper in selected:
            command=[sys.executable,'-X','utf8','-B','-u','-m','research_agent','integrate',str(paper['paper_id']),'--fresh','--json','--config',str(arm_config)]
            env=os.environ|{'OPENCD_ASSET_SECONDARY':str(int(switches['secondary'])),
                'OPENCD_DISCOVERY_SECONDARY':str(int(switches['secondary'])),
                'OPENCD_GLUE_REPAIR':str(int(switches['glue'])),
                'OPENCD_EXPERIENCE_ENABLED':str(int(switches['experience'])),
                'OPENCD_EXPERIENCE_ROOT':str(experience),'OPENCD_EXPERIENCE_DISTILL':'0','OPENCD_EXPERIENCE_AUTO_ACTIVATE':'0'}
            commands.append(dict(arm=arm,paper=paper,command=command,environment_switches={k:v for k,v in env.items() if k.startswith('OPENCD_') and k in {'OPENCD_ASSET_SECONDARY','OPENCD_DISCOVERY_SECONDARY','OPENCD_GLUE_REPAIR','OPENCD_EXPERIENCE_ENABLED'}}))
            if not execute:
                continue
            start=time.monotonic()
            log=arm_root/(str(paper['paper_id']).replace('/','_')+'.log')
            try:
                with log.open('w',encoding='utf-8') as stream:
                    from .process_control import run_owned
                    completed=run_owned(command,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout_seconds)
                response={}
                for line in reversed(log.read_text(encoding='utf-8',errors='replace').splitlines()):
                    try:
                        value=json.loads(line)
                        if isinstance(value,dict) and 'task_id' in value:
                            response=value;break
                    except ValueError:
                        continue
                response.setdefault('status','process_failed')
                response['exit_code']=completed.returncode
            except subprocess.TimeoutExpired:
                response={'status':'budget_exceeded','failure_category':'time_budget'}
            matches=0
            if response.get('directory'):
                for path in Path(response['directory']).glob('experience-query-*.json'):
                    matches+=len(json.loads(path.read_text(encoding='utf-8')).get('versions',[]))
            results.append(response|dict(arm=arm,paper=paper,seconds=time.monotonic()-start,experience_matches=matches,
                human_interventions=0,expected_outcome=paper.get('expected_outcome'),
                adoption='not_measured; injection does not prove adoption',false_acceptance='requires independent expected-outcome adjudication'))
            write_json(output/'results.json',redact(results))
            write_json(output/'summary.json',summarize(results))
    write_json(output/'commands.json',commands)
    typer.echo(json.dumps(dict(output=str(output),executed=execute,task_commands=len(commands),summary=summarize(results)),ensure_ascii=False))
