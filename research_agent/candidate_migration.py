"""Source-preserving migration of old paired candidates before mandatory re-audit."""

import copy
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from .author_dependencies import package_files, safe_relative
from .discovery import write_json
from .glue_repair import glue_contract
from .paper_experiment import digest


def migrate_pair(plan, candidate, checkout, attempt):
    from . import pair_adapter
    if candidate.get('adapter_digest') == digest(Path(pair_adapter.__file__)):
        return candidate
    if candidate.get('pair_binding',{}).get('source_layout_version') != 2:
        raise ValueError('Legacy flat author layout requires source-bound regeneration')
    sources=json.loads((attempt/'source-excerpts.json').read_text(encoding='utf-8'))
    project=checkout/candidate['directory']
    graph={}
    for name, row in candidate.get('source_receipts',{}).items():
        if not safe_relative(name) or row.get('author_commit') != plan['commit'] or row['author_path'] not in sources:
            raise ValueError('Old author provenance is invalid')
        original=sources[row['author_path']]
        actual=(project/name).read_text(encoding='utf-8')
        if hashlib.sha256(original.encode()).hexdigest()!=row['original_sha256'] or hashlib.sha256(actual.encode()).hexdigest()!=row['compatible_sha256']:
            raise ValueError('Old author source differs from its provenance receipt')
        graph[row['author_path']]=original
    if not graph:
        raise ValueError('No pinned author graph for migration')
    files,receipts=package_files(graph)
    if not set(files)<=set(candidate['files']):
        raise ValueError('Migration would add unreviewed author dependencies; regenerate the candidate')
    updated=copy.deepcopy(candidate)
    folder=attempt/'migrations'/uuid4().hex
    folder.mkdir(parents=True)
    before={name:digest(project/name) for name in candidate['files']}
    for name in files:
        backup=folder/name;backup.parent.mkdir(parents=True,exist_ok=True);backup.write_bytes((project/name).read_bytes())
    write_json(folder/'before-candidate.json',candidate)
    after={}
    for name, content in files.items():
        temporary=(project/name).with_name(Path(name).name+'.migration-part')
        temporary.write_text(content,encoding='utf-8')
        after[name]=digest(temporary)
    write_json(folder/'migration.json',dict(state='prepared',policy='deterministic_author_import_resource_flag_compatibility_only',before=before,after=before|after))
    for name in files:
        temporary=(project/name).with_name(Path(name).name+'.migration-part')
        temporary.replace(project/name)
    for row in receipts.values():row['author_commit']=plan['commit']
    updated['source_receipts']=receipts
    updated['adapter_digest']=digest(Path(pair_adapter.__file__))
    updated['source_hashes']={name:digest(project/name) for name in updated['files']}
    updated['repair_contract']=glue_contract({n:(project/n).read_text(encoding='utf-8') for n in updated['files'] if n.endswith('.py')},set(receipts)|({'training_loss.py'}&set(updated['files'])))
    write_json(folder/'migration.json',dict(state='completed',policy='source_preserving_reaudit_required',before=before,after=updated['source_hashes']))
    write_json(attempt/'candidate.json',updated)
    return updated


def recover_migration(checkout, attempt):
    """Restore an interrupted owned migration or journal an already completed one."""
    from .paper_harness import checkpoint
    saved=json.loads((attempt/'checkpoint.json').read_text(encoding='utf-8'))
    for path in sorted(attempt.glob('migrations/*/migration.json')):
        journal=json.loads(path.read_text(encoding='utf-8'))
        if journal.get('recovered') or journal['before'] != saved['source_hashes']:
            continue
        candidate=json.loads((path.parent/'before-candidate.json').read_text(encoding='utf-8'))
        project=(checkout/candidate['directory']).resolve()
        if not project.is_relative_to(checkout.resolve()/'projects'):
            raise ValueError('Migration outside owned project')
        for name, before in journal['before'].items():
            if not safe_relative(name) or digest(project/name) not in {before,journal['after'].get(name)}:
                raise ValueError('Concurrent edit prevents migration recovery')
        if journal['state']=='prepared':
            for name in journal['before']:
                backup=path.parent/name
                if backup.is_file():
                    if digest(backup)!=journal['before'][name]:raise ValueError('Migration backup changed')
                    (project/name).write_bytes(backup.read_bytes())
                    temporary=(project/name).with_name(Path(name).name+'.migration-part')
                    if temporary.exists():
                        if digest(temporary)!=journal['after'][name]:raise ValueError('Concurrent temporary-file edit')
                        temporary.unlink()
            write_json(attempt/'candidate.json',candidate)
            journal.update(state='rolled_back',recovered=True)
        else:
            current=json.loads((attempt/'candidate.json').read_text(encoding='utf-8'))
            if current.get('source_hashes')!=journal['after']:raise ValueError('Migrated candidate record changed')
            checkpoint(attempt,checkout,current,'candidate_migration_recovered_reaudit_required')
            journal['recovered']=True
        write_json(path,journal)


def refresh_environment_inputs(plan, settings, attempt):
    from .task_contract import input_fingerprint
    path=attempt/'execution-inputs.json'
    if not path.is_file():return
    old=json.loads(path.read_text(encoding='utf-8'))
    new=input_fingerprint(settings,plan)
    if old==new:return
    stable=lambda row:{k:v for k,v in row.items() if k not in {'runtime_sha256','environment_sha256'}}
    if stable(old)!=stable(new):
        raise ValueError('Dataset/assets/task changed; cannot migrate a frozen execution input set')
    previous=digest(path)
    backup=attempt/('execution-inputs-before-environment-'+previous+'.json')
    if not backup.exists():backup.write_bytes(path.read_bytes())
    write_json(path,new)
    write_json(attempt/'execution-environment-revision.json',dict(before=previous,after=digest(path),policy='explicit_configured_environment_change_requires_revalidation'))


def migrate_selector(plan,candidate,checkout,attempt):
    from tempfile import TemporaryDirectory
    from . import selector_adapter
    current=digest(Path(selector_adapter.__file__))
    if candidate.get('integration_contract',{}).get('adapter_generator_sha256')==current:return candidate
    with TemporaryDirectory(prefix='selector-render-',dir=attempt) as folder:
        scratch=Path(folder);metadata=scratch/'metadata';metadata.mkdir()
        (metadata/'source-excerpts.json').write_bytes((attempt/'source-excerpts.json').read_bytes())
        rendered=selector_adapter.generate_selector(plan,scratch/'checkout',metadata,Path(candidate['directory']).name,{},verified_binding=copy.deepcopy(candidate['author_binding']))
        project=checkout/candidate['directory']
        expected=scratch/'checkout'/rendered['directory']
        if set(rendered['files'])!=set(candidate['files']) or any((project/n).read_text(encoding='utf-8')!=(expected/n).read_text(encoding='utf-8') for n in rendered['files']):
            raise ValueError('Old selector glue differs from current deterministic renderer; regenerate and validate')
    updated=copy.deepcopy(candidate)
    updated['integration_contract']['adapter_generator_sha256']=current
    updated['repair_contract']=glue_contract({n:(project/n).read_text(encoding='utf-8') for n in candidate['files']},set(candidate['verified_author_files']))
    write_json(attempt/'selector-metadata-migration.json',dict(policy='identical_rendered_source_only',before=candidate,after=updated))
    write_json(attempt/'candidate.json',updated)
    return updated
