"""Interface-only mode for the existing paired-RGB/selector execution route."""

import json
import os
from pathlib import Path
import subprocess

from .discovery import write_json
from .native_toolchain import ensure_native_toolchain
from .process_control import run_owned


def probe(checkout, candidate, settings, run):
    runtime_path=Path(settings['runtime']).resolve(strict=True)
    runtime=json.loads(runtime_path.read_text(encoding='utf-8'))
    env=os.environ|runtime.get('env',{})|settings.get('env',{})|{'OPENCD_ENGINEERING_INIT':'random'}
    env['OPENCD_EXPERIMENT_ENTRY']=str(Path(settings.get('extension_entry',settings['entry'])).resolve())
    ensure_native_toolchain(candidate,runtime_path,env,run)
    command=[runtime['python'],'-X','utf8','-B',str(Path(settings['entry']).resolve()),'check','--repo-root',str(checkout),
             '--runtime',str(runtime_path),'--config',str(checkout/candidate['directory']/'candidate.py'),'--work-dir',str(run/'interface')]
    if candidate.get('adapter_strategy')=='generated_selector_v1':
        command.extend(['--initial-checkpoint',str(run/'carrier-init.pth')])
    log=run/'interface-launcher.log'
    with log.open('w',encoding='utf-8') as output:
        result=run_owned(command,cwd=checkout,env=env,stdout=output,stderr=subprocess.STDOUT,timeout=settings.get('stage_timeout_seconds',1800))
    if result.returncode:
        raise RuntimeError('Interface probe failed: '+str(log)+'\n'+log.read_text(encoding='utf-8',errors='replace')[-5500:])
    values=[]
    for line in log.read_text(encoding='utf-8',errors='replace').splitlines():
        try:
            value=json.loads(line)
            if isinstance(value,dict) and value.get('action')=='check':
                values.append(value)
        except ValueError:
            continue
    if not values or values[-1].get('state')!='succeeded' or values[-1].get('exit_code')!=0:
        raise ValueError('Interface check lacks a successful execution receipt')
    write_json(run/'interface-report.json',values[-1]|{'scope':'interface_only_no_training_no_acceptance'})
    return dict(status='awaiting_author_weight_validation',interface_validation='passed',collection_review_ready=False,approval_required=True,
                reason='Interface/forward probe passed; official-weight parity and training not executed',adapter_report=str(run/'interface-report.json'))
