"""Optional, explicitly authorized task-local missing-package preparation."""

import hashlib
import json
from pathlib import Path
import re
import sys
import subprocess

from .discovery import write_json
from .paper_experiment import digest
from .process_control import run_owned


def effective_settings(settings: dict, attempt: Path) -> dict:
    path=attempt/'prepared-environment.json'
    if not path.is_file():
        return settings
    receipt=json.loads(path.read_text(encoding='utf-8'))
    source=Path(settings['runtime']).resolve(strict=True)
    if receipt['original_runtime'] != str(source) or receipt['original_sha256'] != digest(source) or receipt['policy'] != settings.get('environment_policy',{}):
        raise ValueError('Prepared environment no longer matches runtime or authorization policy')
    prepared=Path(receipt['runtime'])
    if not prepared.resolve().is_relative_to(attempt.resolve()) or digest(prepared) != receipt['runtime_sha256']:
        raise ValueError('Prepared runtime ownership/hash mismatch')
    for name, expected in receipt['installed_files'].items():
        file=attempt/name
        if not file.resolve().is_relative_to(attempt.resolve()) or digest(file) != expected:
            raise ValueError('Prepared dependency content changed')
    return settings|{'runtime':str(prepared)}


def prepare_missing(message: str, settings: dict, attempt: Path) -> dict | None:
    policy=settings.get('environment_policy',{})
    match=re.search(r"No module named ['\"]([A-Za-z0-9_.]+)['\"]",message)
    module=match.group(1).split('.')[0] if match else 'ninja' if 'Ninja executable' in message else None
    selection=policy.get('modules',{}).get(module,{}) if module else {}
    plan=dict(module=module,policy='task_local_only',authorization=policy.get('allow_task_local_install') is True,
              action='install_exact_allowed_package' if selection else 'requires_supported_toolchain_or_explicit_package_mapping')
    write_json(attempt/'environment-preparation-plan.json',plan)
    if not selection or policy.get('allow_task_local_install') is not True:
        return None
    package,version=selection.get('package',''),selection.get('version','')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',package) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.+!-]*',version):
        raise ValueError('Dependency policy needs a package name and exact version, never shell/options/URLs')
    if package.lower() in {'torch','torchvision','torchaudio','mmcv','mmcv-full','mmsegmentation'}:
        raise ValueError('Core tensor/framework replacement needs a separately prepared runtime')
    original=Path(settings['runtime']).resolve(strict=True)
    previous=attempt/'prepared-environment.json'
    if previous.is_file():
        old=json.loads(previous.read_text(encoding='utf-8'))
        original=Path(old['original_runtime'])
        if module in old.get('modules',[]):
            return None
        runtime=json.loads(Path(old['runtime']).read_text(encoding='utf-8'))
    else:
        old={};runtime=json.loads(original.read_text(encoding='utf-8'))
    overlay=attempt/'dependencies'/(package+'-'+version)
    overlay.mkdir(parents=True,exist_ok=False)
    log=overlay.parent/(package+'-'+version+'.log')
    command=[sys.executable,'-m','pip','--python',runtime['python'],'install','--no-input','--disable-pip-version-check','--no-deps','--target',str(overlay),package+'=='+version]
    with log.open('w',encoding='utf-8') as output:
        completed=run_owned(command,stdout=output,stderr=subprocess.STDOUT,timeout=policy.get('timeout_seconds',600))
    if completed.returncode:
        raise RuntimeError('Authorized task-local package preparation failed; see '+str(log))
    runtime['shared_dependencies']=[str(overlay),*runtime.get('shared_dependencies',[])]
    paths=[overlay/'bin',*(p.parent for p in overlay.rglob('ninja.exe'))]
    import os
    runtime.setdefault('env',{})['PATH']=os.pathsep.join(str(p) for p in paths)+os.pathsep+runtime.get('env',{}).get('PATH',os.environ.get('PATH',''))
    prepared=attempt/'runtime.prepared.json';write_json(prepared,runtime)
    installed=dict(old.get('installed_files',{}))
    installed.update({p.relative_to(attempt).as_posix():digest(p) for p in overlay.rglob('*') if p.is_file() and '__pycache__' not in p.parts})
    receipt=dict(original_runtime=str(original),original_sha256=digest(original),policy=policy,runtime=str(prepared),runtime_sha256=digest(prepared),
                 installed_files=installed,modules=[*old.get('modules',[]),module],scope='authorized_task_local_dependencies_only',command=command)
    write_json(previous,receipt)
    return settings|{'runtime':str(prepared)}
