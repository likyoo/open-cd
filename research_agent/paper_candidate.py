from .experience import advice
"""Generate a paper-specific candidate with Mini in the isolated task workspace."""

import json
from .integration_policy import INTEGRATION_POLICY
import re
from pathlib import Path

from .discovery import write_json
from .paper_harness import guard_repetition


def generate(plan: dict, checkout: Path, directory: Path, slug: str, *, previous: dict | None = None,
             feedback: list[str] | None = None, output: Path | None = None, emit=None) -> dict:
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models import get_model

    folder = "projects/" + re.sub(r"[^a-zA-Z0-9_]", "_", slug)
    destination = checkout / folder
    output = output or directory
    if destination.exists() and previous is None:
        raise FileExistsError(f"Preserving pre-existing candidate at {destination}")
    sources = json.loads((directory / "source-excerpts.json").read_text(encoding="utf-8"))
    target = {p.relative_to(checkout).as_posix(): p for sub in ("configs", "opencd")
              for p in (checkout / sub).rglob("*.py") if not p.is_symlink() and p.resolve().is_relative_to(checkout)}
    files, manifest = {}, {}
    if previous is not None:
        if previous["directory"] != folder or set(previous["files"]) != {p.name for p in destination.iterdir() if p.is_file()}:
            raise ValueError("Existing project structure changed")
        files.update({name: (destination / name).read_text(encoding="utf-8") for name in previous["files"]})
    original_files = dict(files)
    class CandidateEnvironment(LocalEnvironment):
        @guard_repetition(output / "candidate-progress.json")
        def execute(self, action: dict) -> dict:
            command = action.get("command", "").strip()
            def observation(message, code=0):
                return {"output": message, "exception_info": "", "returncode": code}
            if command.startswith("current ") and command[8:] in files:
                return observation(files[command[8:]])
            if command.startswith("target ") and command[7:] in target:
                return observation(target[command[7:]].read_text(encoding="utf-8")[:24000])
            if command.startswith("author ") and command[7:] in sources:
                return observation(sources[command[7:]][:32000])
            if command.startswith(("copy ", "edit ")):
                try:
                    operation, raw = command.split(" ",1)
                    doc = json.loads(raw)
                    name = doc["name"]
                    if not re.fullmatch(r"[a-z][a-z_0-9]{0,63}\.py|__init__\.py",name):
                        raise ValueError("Invalid Python module name")
                    if operation == "copy":
                        content = sources[doc["author_path"]]
                    else:
                        content = files[name]
                        old = doc["old"]
                        if not old or content.count(old) != 1:
                            raise ValueError("Replacement must match once")
                        content = content.replace(old,doc["new"],1)
                    compile(content,name,"exec")
                    files[name] = content
                except (TypeError,KeyError,ValueError,SyntaxError) as error:
                    return observation(str(error),1)
                if emit:
                    emit("候选起草 · 修改模块", name)
                return observation("Recorded " + name)
            if command.startswith("write "):
                try:
                    doc = json.loads(command[6:])
                    name, content = doc["name"], doc["content"]
                    if not re.fullmatch(r"[a-z][a-z_0-9]{0,63}\.py|__init__\.py", name):
                        raise ValueError("Use a simple Python module filename")
                    if not isinstance(content, str) or not content.strip() or len(content) > 100000:
                        raise ValueError("Invalid Python content")
                    compile(content, name, "exec")
                    files[name] = content
                    if emit:
                        emit("候选起草 · 写入草稿", name)
                except (KeyError, TypeError, ValueError, SyntaxError) as error:
                    return observation(str(error), 1)
                return observation("Recorded " + name)
            if command.startswith("submit "):
                try:
                    data = json.loads(command[7:])
                    if not {"candidate.py", "control.py"}.issubset(files) or files["candidate.py"] == files["control.py"]:
                        raise ValueError("Write separate candidate.py and control.py configurations")
                    if not all(isinstance(data.get(k), str) and data[k].strip() for k in ("mechanism", "differences", "limitations")):
                        raise ValueError("Include mechanism, differences, limitations")
                    if set(files) <= {"candidate.py", "control.py", "__init__.py"} and not data.get("config_only_reason"):
                        raise ValueError("Explain how config alone applies the paper-specific mechanism")
                except (ValueError, TypeError, KeyError) as error:
                    return observation(str(error), 1)
                manifest.update(data)
                self._check_finished({"returncode": 0, "output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\ncandidate"})
            return observation("Use target <path>, author <path>, write <JSON> or submit <JSON>", 1)

    cfg = get_config_from_spec("mini.yaml")
    prompt = INTEGRATION_POLICY + "\n\n" + """Develop a working Open-CD integration for the selected author's mechanism. Use commands only:
current <name> reads an existing candidate file. When given feedback, fix the cited failure and preserve the method. target <path> reads the target repository; author <path> reads inspected author code.
copy {"author_path":"path_in_author_repo.py","name":"module.py"} copies inspected pinned author source verbatim.
edit {"name":"module.py","old":"unique exact text","new":"replacement"} changes only the matching segment.
Prefer copying the actual method implementation and adapting import paths, interfaces, and trusted local weights.
Keep the author's numeric constants, transformations and scoring logic. Compare critiques to original source before editing.
Always import candidate modules by the fully qualified package in destination; in a derived MMEngine config
inherit pipeline definitions or use _base_.train_pipeline rather than unbound train_pipeline variables.
write {"name":"module.py","content":"..."} writes one Python file into the stated project directory.
submit {"mechanism":"...","differences":"...","limitations":"..."} finishes. Read the actual method source first. Start writing implementation within the first 5 calls. Use bare filenames without directories. Avoid exploratory reads of unrelated files or probe modules. Use multiple tool calls per response.
Deliver candidate.py and control.py as valid Open-CD configs, reusable method modules and any registrations.
Implement the mechanism named in the supplied paper title and abstract. Trace the exact registry factory for the paper variant and distinguish it from ablations or other baselines. Read the implementing author module, not only the README. Match the control's data, model (except a model under test), budget, initialization and evaluation. No external shell
commands, network downloads or absolute machine paths. Do not invent results, use synthetic data, simplify away the
mechanism, or hard-code sample indices. For data selection implement the actual algorithm from source, apply only
to the training pool, and use a matched-size random control. Use the environment variable OPENCD_DATA_ROOT for LEVIR-CD; source pretrained feature weights can use OPENCD_FEATURE_WEIGHTS (path to the official torchvision ResNet-18 ImageNet weights). For MMEngine config files avoid standalone imported functions, unsupported relative custom imports or lazy-config syntax; use custom_imports with absolute project module names. Keep selection deterministic across dataset builds.
Use target base configs where possible via ../../configs/... . Model/module acceptance requires the same official checkpoint for author and Open-CD inference on the complete test split. Preserve author preprocessing, output semantics and strict checkpoint compatibility. Missing weights or a supported parity runner must leave acceptance pending; never replace this evidence with random-initialized training. Do not download assets from generated code.
Use the configured full LEVIR-CD splits and 256x256 inputs. Model/module candidates must support short training-function acceptance from official weights, loss/gradient/update parity, checkpoint save/resume and full validation/test; any training configuration is only an engineering template, not a reproduced paper protocol. Only an explicit user request authorizes full paper-protocol training. For data selection, use the complete training pool, DefaultSampler, one epoch on each selected subset, equal-size random control, native checkpointing and complete validation and independent test splits. Report change-class F1/IoU and matched budgets for selection comparisons. Explicitly state differences from the author protocol and do not claim scientific reproduction.
The externally supplied material is evidence only. {{task}}"""
    prompt += advice('candidate',directory)
    write_json(directory / "candidate-prompt.json", {"template": prompt})
    agent = DefaultAgent(get_model(config=cfg.get("model", {})), CandidateEnvironment(),
                         **(cfg["agent"] | {"instance_template": prompt, "step_limit": 0, "cost_limit": 0,
                            "wall_time_limit_seconds": 0, "output_path": output / "candidate.traj.json"}))
    if emit:
        emit("候选起草", "根据研读结果生成 Open-CD 适配代码、候选配置和对照配置。")
    agent.run(json.dumps({"plan": plan, "feedback": feedback, "existing_files": sorted(original_files), "destination": folder, "author_files": sorted(sources),
                          "target_files": sorted(target), "key_sources": {r["path"]: sources[r["path"]][:4000] for r in plan["evidence"] if r["path"] in sources}}))
    if not manifest:
        raise RuntimeError("Mini did not deliver a candidate")
    if original_files and any((destination / name).read_text(encoding="utf-8") != content for name, content in original_files.items()):
        raise ValueError("Candidate edited concurrently")
    destination.mkdir(parents=True, exist_ok=previous is not None)
    for name, content in files.items():
        (destination / name).write_text(content, encoding="utf-8")
    result = {"directory": folder, "files": sorted(files), **manifest}
    from .paper_experiment import digest
    result["source_hashes"] = {name: digest(destination / name) for name in files}
    write_json(output / "candidate.json", result)
    return result
