"""Run source-evidenced official-checkpoint acceptance without paper-ID dispatch."""

import json
import hashlib
import shutil
import math
import os
from pathlib import Path
import subprocess

from .discovery import write_json
from .official_assets import MissingEvidence, prepare
from .paper_experiment import digest


def assess_report(report, manifest, manifest_path, config):
    if (Path(report["config"]).resolve() != config.resolve()
        or report["author_commit"] != manifest["author_commit"]
        or report["weight_sha256"] != manifest["weight"]["sha256"]
        or report["manifest_sha256"] != digest(manifest_path)):
        raise ValueError("Official parity provenance mismatch")
    pixels, pairs, different = (report[k] for k in ("test_pixels","test_pairs","mask_disagreement_pixels"))
    if any(type(x) is not int for x in (pixels,pairs,different)) or min(pixels,pairs)<=0 or not 0<=different<=pixels:
        raise ValueError("Invalid parity coverage")
    if pairs != manifest["dataset"]["test_pairs"]:
        raise ValueError("Test coverage differs from configured full split")
    for side in ("author","opencd"):
        counts=[report[side][key] for key in ("tn","fp","fn","tp")]
        if any(type(x) is not int or x<0 for x in counts) or sum(counts)!=pixels:
            raise ValueError("Invalid confusion matrix coverage")
        tn,fp,fn,tp=counts
        if tp+fp+fn == 0:
            raise ValueError("Undefined change-class metrics")
        for metric,expected in (("changed_f1",2*tp/(2*tp+fp+fn)),("changed_iou",tp/(tp+fp+fn))):
            actual=report[side][metric]
            if type(actual) not in (int,float) or not math.isfinite(actual) or abs(actual-expected)>1e-12:
                raise ValueError("Metrics disagree with confusion matrix")
    limits=manifest["tolerances"]
    return (different/pixels<=limits["mask_fraction"] and
            all(abs(report["author"][m]-report["opencd"][m])<=limits["metric_absolute"]
                for m in ("changed_f1","changed_iou")))


def reuse_official(checkout: Path, candidate: dict, settings: dict, run: Path) -> dict | None:
    """Validate a completed official stage in this exact run; None requires a fresh official run."""
    records=sorted((run.parent/'checkpoints').glob('*.json'),reverse=True)
    for path in records:
        saved=json.loads(path.read_text(encoding='utf-8'))
        if saved.get('stage')!='official_completed': continue
        current_inputs=digest(run.parent/'execution-inputs.json') if (run.parent/'execution-inputs.json').is_file() else None
        if (saved.get('execution_inputs_sha256') is not None or (run.parent/'execution-environment-revision.json').exists()) and saved.get('execution_inputs_sha256') != current_inputs:
            continue
        evidence=saved.get('evidence',{})
        report_path=run/'official-parity/parity-report.json'
        manifest_path=run/'official-manifest.json'
        if Path(evidence.get('author_checkpoint_report','')).resolve()!=report_path.resolve(): continue
        try:
            if (set(saved.get('inputs',{}))!={'source-study.json','source-excerpts.json'} or saved.get('candidate')!=candidate or evidence.get('author_checkpoint_equivalence')!='passed'
                or evidence.get('official_manifest_sha256')!=digest(manifest_path)
                or evidence.get('official_runner_sha256')!=digest(Path(__file__).with_name('official_runner.py'))
                or saved.get('source_hashes')!={n:digest(checkout/candidate['directory']/n) for n in candidate['files']}
                or any(digest(run.parent/name)!=checksum for name,checksum in saved.get('inputs',{}).items())):
                return None
            manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
            if manifest['dataset']!=settings.get('dataset'): return None
            author_dir=Path(manifest['author_directory'])
            if evidence.get('author_source_hashes')!={p.relative_to(author_dir).as_posix():digest(p) for p in author_dir.rglob('*') if p.is_file() and '__pycache__' not in p.parts}:
                return None
            if manifest['author_model']!=candidate['pair_binding']['key'] or digest(Path(manifest['weight']['path']))!=manifest['weight']['sha256']:
                return None
            report=json.loads(report_path.read_text(encoding='utf-8'))
            if not assess_report(report,manifest,manifest_path,checkout/candidate['directory']/'candidate.py'):
                return None
            if not isinstance(report.get('test_data_sha256'),str) or len(report['test_data_sha256'])!=64: return None
            if report.get('test_data_sha256'):
                data_root=Path(settings['env']['OPENCD_DATA_ROOT']).resolve(strict=True)/'test'
                names=sorted(p.name for p in (data_root/'A').glob('*.png'))
                if len(names)!=manifest['dataset']['test_pairs'] or any(set(names)!={p.name for p in (data_root/kind).glob('*.png')} for kind in ('B','label')):
                    return None
                data_hash=hashlib.sha256()
                for name in names:
                    for kind in ('A','B','label'): data_hash.update((data_root/kind/name).read_bytes())
                if data_hash.hexdigest()!=report['test_data_sha256']: return None
            frozen_sources=json.loads((run/'official-source-evidence.json').read_text(encoding='utf-8'))
            current_sources=json.loads((run.parent/'source-excerpts.json').read_text(encoding='utf-8'))
            if any(frozen_sources.get(name)!=text for name,text in current_sources.items()): return None
            return evidence|{'official_stage_reused':True,'official_reused_checkpoint':str(path),
                             'author_checkpoint_report_sha256':digest(report_path)}
        except (OSError,ValueError,KeyError,TypeError):
            return None
    return None


def official(plan, checkout, candidate, settings, run, emit):
    previous=sorted(run.parent.glob('validation-*'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
    for prior in previous:
        reused=reuse_official(checkout,candidate,settings,prior)
        if reused is None: continue
        manifest=json.loads(Path(reused['official_manifest']).read_text(encoding='utf-8'))
        if manifest['author_repo']!=plan['repo'] or manifest['author_commit']!=plan['commit']: continue
        if prior.resolve()!=run.resolve():
            shutil.copyfile(prior/'official-source-evidence.json',run/'official-source-evidence.json')
        write_json(run/'official-stage-reuse.json',reused)
        if emit: emit('复用已验证完整官方对测',f"已复核来源、候选、runner、权重和测试数据哈希：{prior}")
        return reused
    from .native_toolchain import ensure_native_toolchain
    if any(Path(name).suffix.lower() in {'.cu', '.cpp', '.c', '.cuh'} for name in candidate['files']):
        runtime_path = Path(settings['runtime']).resolve(strict=True)
        rt = json.loads(runtime_path.read_text(encoding='utf-8'))
        ensure_native_toolchain(candidate, runtime_path, os.environ | rt.get('env', {}) | settings.get('env', {}), run)
    try:
        manifest_path=prepare(plan,candidate,settings,run,emit)
    except MissingEvidence as error:
        reason=str(error)
        write_json(run/"official-pending.json",{"reason":reason,"author_repo":plan["repo"],"author_commit":plan["commit"]})
        if emit:
            emit("官方权重验收 · 待补证据",reason,style="yellow")
        return {"author_checkpoint_equivalence":"unverified","reason":reason}
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    runtime=Path(settings["runtime"]).resolve(strict=True)
    runtime_settings=json.loads(runtime.read_text(encoding="utf-8"))
    config=checkout/candidate["directory"]/"candidate.py"
    project=config.parent
    before={n:digest(project/n) for n in candidate["files"]}
    runner=Path(__file__).with_name("official_runner.py")
    runner_hash=digest(runner)
    author_dir=Path(manifest["author_directory"])
    author_hashes={p.relative_to(author_dir).as_posix():digest(p) for p in author_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    env=os.environ | runtime_settings.get("env",{}) | settings["env"]
    if runtime_settings.get("torch_home"):
        env["TORCH_HOME"]=str(Path(runtime_settings["torch_home"]).resolve())
    env["OPENCD_EXPERIMENT_ENTRY"]=str(Path(settings["entry"]).resolve(strict=True))
    env["OPENCD_DATA_ROOT"]=Path(env["OPENCD_DATA_ROOT"]).resolve(strict=True).as_posix()
    command=[runtime_settings["python"],"-X","utf8","-B","-u",str(runner),str(manifest_path),str(checkout),str(config),str(runtime)]
    if emit:
        from .paper_terminal import format_command
        emit("官方权重对测清单",manifest_path)
        emit("运行命令",format_command(command),copyable=True)
    result_dir=run/"official-parity"
    with subprocess.Popen(command,cwd=checkout,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace") as child:
        with (result_dir/"official-run.log").open("w",encoding="utf-8") as log:
            for line in child.stdout:
                log.write(line)
                log.flush()
                if emit and "test pairs |" in line:
                    emit("官方权重对测进度",line.strip())
        if child.wait():
            raise RuntimeError(f"Official parity failed: {result_dir/'official-run.log'}")
    if (before!={n:digest(project/n) for n in candidate["files"]} or runner_hash!=digest(runner)
        or author_hashes!={p.relative_to(author_dir).as_posix():digest(p) for p in author_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts}):
        raise ValueError("Source changed during official acceptance")
    path=result_dir/"parity-report.json"
    report=json.loads(path.read_text(encoding="utf-8"))
    passed=assess_report(report,manifest,manifest_path,config)
    if emit:
        emit("官方权重对比","\n".join(f"{label}: F1 {report[key]['changed_f1']:.4%}, IoU {report[key]['changed_iou']:.4%}"
                                     for key,label in (("author","作者原版"),("opencd","Open-CD"))))
    return {"author_checkpoint_equivalence":"passed" if passed else "failed","author_checkpoint_report":str(path),
            "official_manifest":str(manifest_path),"official_manifest_sha256":digest(manifest_path),
            "official_runner_sha256":runner_hash,"author_source_hashes":author_hashes}
