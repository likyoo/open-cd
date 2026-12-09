import hashlib
import json
import re
import subprocess
from pathlib import Path
from uuid import uuid4


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def redact(value):
    if isinstance(value,dict):
        return {k:('[REDACTED]' if re.search(r'key|token|secret|password|authorization',k,re.I) else redact(v)) for k,v in value.items()}
    if isinstance(value,list): return [redact(v) for v in value]
    if isinstance(value,str):
        value=re.sub(r'(?i)(api[_-]?key|token|password|secret|authorization)(\s*[:=]\s*|\s+)[^\s,;]+',r'\1=[REDACTED]',value)
        return re.sub(r'\b(?:sk-|Bearer\s+)[A-Za-z0-9_.-]+','[REDACTED]',value)
    return value


class ExperienceStore:
    def __init__(self, root: Path):
        self.root=root.resolve()
        for folder in ('cases','skills','skill_versions','validations','transitions'):
            (self.root/folder).mkdir(parents=True,exist_ok=True)

    def write(self, path: Path, value: dict) -> None:
        temporary=path.with_name(uuid4().hex+'.tmp')
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        temporary.replace(path)

    def case(self, stage: str, outcome: str, symptoms: list[str], environment: dict, evidence: list[Path], details: dict) -> str:
        refs=[{'path':str(p.resolve()),'sha256':digest(p)} for p in evidence if p.is_file()]
        record=redact(dict(stage=stage,outcome=outcome,symptoms=symptoms,environment=environment,evidence=refs,details=details))
        identity=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
        self.write(self.root/'cases'/(identity+'.json'),record|{'id':identity})
        return identity

    def draft(self, case_id: str, title: str, guidance: str, scope: dict, *, parent: str | None = None) -> str:
        if not re.fullmatch('[0-9a-f]{64}',case_id): raise ValueError('Invalid case id')
        case=json.loads((self.root/'cases'/(case_id+'.json')).read_text(encoding='utf-8'))
        if scope.get('stage')!=case['stage'] or not scope.get('symptoms') or scope.get('environment',{}).get('execution_scope') not in {'cpu','cuda','source_only'}:
            raise ValueError('Explicit stage, symptoms and environment scope required')
        if scope['environment']!=case['environment']:
            raise ValueError('Draft scope cannot expand beyond observed case environment')
        version=uuid4().hex
        folder=self.root/'skill_versions'/version
        folder.mkdir()
        markdown=folder/'SKILL.md'
        safe_title=redact(title)
        markdown.write_text('---\nname: experience-'+version[:12]+'\ndescription: '+json.dumps(safe_title,ensure_ascii=False)+'\n---\n\n'+
            '# '+safe_title+'\n\n'+redact(guidance)+'\n\n'+
            'Apply only within this observed scope:\n\n```json\n'+json.dumps(scope,ensure_ascii=False,indent=2)+'\n```\n\n'+
            'Check lifecycle status in the JSON index before use. Draft and deprecated versions are not active guidance. '+
            'This skill advises engineering work; it never grants acceptance, collection approval, or scientific reproduction.\n\n'+
            f'[Case evidence](../../cases/{case_id}.json) · [Validation receipt](../../validations/{version}.json)\n',encoding='utf-8')
        self.write(self.root/'skills'/(version+'.json'),redact(dict(version=version,parent=parent,case_id=case_id,
            title=title,guidance=guidance,scope=scope,evidence=case['evidence'],authority='advisory_only',
            skill_md=str(markdown.resolve()),skill_md_sha256=digest(markdown))))
        self.transition(version,'draft')
        return version

    def state(self, version: str) -> str:
        if not re.fullmatch('[0-9a-f]{32}',version): raise ValueError('Invalid version')
        rows=sorted((self.root/'transitions'/version).glob('*.json'))
        return json.loads(rows[-1].read_text())['state'] if rows else 'draft'

    def valid_evidence(self, refs: list[dict]) -> bool:
        return bool(refs) and all(Path(r['path']).is_file() and digest(Path(r['path']))==r['sha256'] for r in refs)

    def validate(self, version: str, evidence: list[Path], environment: dict, *, passed: bool, command: list[str]) -> None:
        skill=self.skill(version)
        if self.state(version)!='draft' or not passed or environment!=skill['scope']['environment']:
            raise ValueError('Validation must pass within exact draft scope')
        refs=[{'path':str(p.resolve()),'sha256':digest(p)} for p in evidence]
        if not self.valid_evidence(skill['evidence']) or not self.valid_evidence(refs):
            raise ValueError('Missing or stale validation evidence')
        if not command or not all(isinstance(arg,str) for arg in command): raise ValueError('Validation command required')
        completed=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace')
        log=self.root/'validations'/(version+'.log')
        log.write_text(redact(completed.stdout+completed.stderr),encoding='utf-8')
        if completed.returncode: raise ValueError('Experience validation command failed')
        refs.append({'path':str(log.resolve()),'sha256':digest(log)})
        self.write(self.root/'validations'/(version+'.json'),dict(environment=environment,evidence=refs,passed=True,
            command=redact(command),exit_code=completed.returncode,skill_sha256=digest(self.root/'skills'/(version+'.json')),
            scope='experience_applicability_only_not_paper_acceptance'))
        self.transition(version,'scoped_validated')

    def validate_and_activate(self, version: str, evidence: list[Path], environment: dict, *, command: list[str]) -> str:
        self.validate(version,evidence,environment,passed=True,command=command)
        self.transition(version,'active')
        return version

    def transition(self, version: str, state: str) -> None:
        if state not in {'draft','scoped_validated','active','deprecated'}:
            raise ValueError('Unsupported lifecycle state')
        current=self.state(version)
        if state=='active':
            proof=self.root/'validations'/(version+'.json')
            if current!='scoped_validated' or not self.validated(version):
                raise ValueError('Activation requires scoped validation')
        elif state=='scoped_validated' and not self.validated(version):
            raise ValueError('Validation receipt required')
        folder=self.root/'transitions'/version
        folder.mkdir(exist_ok=True)
        self.write(folder/f'{len(list(folder.glob("*.json"))):08d}-{uuid4().hex}.json',dict(state=state))

    def skill(self, version: str) -> dict:
        if not re.fullmatch('[0-9a-f]{32}',version): raise ValueError('Invalid version')
        return json.loads((self.root/'skills'/(version+'.json')).read_text(encoding='utf-8'))

    def validated(self, version: str) -> bool:
        path=self.root/'validations'/(version+'.json')
        if not path.is_file(): return False
        proof=json.loads(path.read_text())
        return (proof.get('passed') is True and proof.get('exit_code')==0 and bool(proof.get('command'))
                and proof.get('scope')=='experience_applicability_only_not_paper_acceptance'
                and proof.get('skill_sha256')==digest(self.root/'skills'/(version+'.json'))
                and Path(self.skill(version)['skill_md']).is_file()
                and digest(Path(self.skill(version)['skill_md']))==self.skill(version)['skill_md_sha256']
                and proof.get('environment')==self.skill(version)['scope']['environment']
                and self.valid_evidence(proof.get('evidence',[])))

    def retrieve(self, stage: str, symptoms: list[str], environment: dict) -> list[dict]:
        found=[]
        for path in sorted((self.root/'skills').glob('*.json')):
            row=json.loads(path.read_text(encoding='utf-8'));scope=row['scope']
            if (self.state(row['version'])=='active' and scope['stage']==stage
                and set(scope['symptoms'])<=set(symptoms)
                and all(environment.get(k)==v for k,v in scope['environment'].items())
                and self.valid_evidence(row['evidence'])
                and self.validated(row['version'])):
                found.append(row)
        return found

    def rollback(self, version: str) -> str:
        row=self.skill(version);parent=row.get('parent')
        if not parent: raise ValueError('No prior version to restore')
        prior=self.skill(parent)
        if not self.valid_evidence(prior['evidence']): raise ValueError('Prior evidence stale')
        self.transition(version,'deprecated')
        self.transition(parent,'scoped_validated')
        self.transition(parent,'active')
        return parent
