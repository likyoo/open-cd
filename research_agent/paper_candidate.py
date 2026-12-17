from .task_skills import task_guidance
from .experience import advice
"""Generate a paper-specific candidate with Mini in the isolated task workspace."""

import json
from math import isfinite
from .integration_policy import INTEGRATION_POLICY
import re
from pathlib import Path

from .discovery import write_json
from .paper_harness import guard_repetition


def generate(plan: dict, checkout: Path, directory: Path, slug: str, *, previous: dict | None = None,
             feedback: list[str] | None = None, output: Path | None = None, emit=None, runtime_adapter: bool = False, selector_adapter: bool = False, settings: dict | None = None) -> dict:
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
    receipts = dict((previous or {}).get('source_receipts', {}))
    selector_spec = dict((previous or {}).get("author_binding", {}))
    settings = settings or {}
    if any(not isfinite(float(settings.get(k,d))) or float(settings.get(k,d)) <= 0 for k,d in (("candidate_step_limit",64),("candidate_cost_limit",3),("candidate_timeout_seconds",900))):
        raise ValueError("Candidate budgets must be positive")
    if previous is not None:
        if previous["directory"] != folder or set(previous['files']) != set(__import__('research_agent.candidate_tree', fromlist=['candidate_paths']).candidate_paths(destination)):
            raise ValueError("Existing project structure changed")
        files.update({name: (destination / name).read_text(encoding="utf-8") for name in previous["files"]})
    protected = set(receipts)|set((previous or {}).get('verified_author_files', {}))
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
            if command == 'data' or command.startswith('data '):
                try:
                    from .data_inspection import inspect_data
                    import os
                    raw=settings.get('env',{}).get('OPENCD_DATA_ROOT',os.environ.get('OPENCD_DATA_ROOT',''))
                    if not raw:
                        raise ValueError('OPENCD_DATA_ROOT is not configured')
                    return observation(json.dumps(inspect_data(Path(raw),command[5:].strip() or '.'),ensure_ascii=False))
                except (ValueError,OSError) as error:
                    return observation(str(error),1)
            if command.startswith('bind_selector '):
                try:
                    from .selector_protocol import validate_selector_binding
                    binding=validate_selector_binding(json.loads(command[14:]),sources)
                    if any('author_model/'+binding[k] not in receipts for k in ('class_path','dataset_path')):
                        raise ValueError('Package the selector and author dataset entries before binding')
                    selector_spec.clear();selector_spec.update(binding)
                    return observation('Bound immutable author selector and dataset from source-consumer evidence')
                except (ValueError,KeyError,TypeError) as error:
                    return observation(str(error),1)
            if command.startswith('helper '):
                import inspect
                from . import selector_adapter as helpers
                name=command[7:].strip()
                if name in {'sample_mapping','frozen_selection','prepare_torchvision_assets'}:
                    return observation(inspect.getsource(getattr(helpers,name)))
                return observation('Unknown trusted selector helper',1)
            if command.startswith("package "):
                try:
                    from .author_package import package_entry
                    doc = json.loads(command[8:])
                    packaged, pinned = package_entry(doc['entry'], plan, sources, directory)
                    for name, content in packaged.items():
                        if name in files and files[name] != content:
                            raise ValueError('Pinned package conflicts with existing file: '+name)
                    files.update(packaged)
                    receipts.update(pinned)
                    write_json(directory/'source-excerpts.json', sources)
                    return observation(json.dumps({'files':sorted(packaged),'entry_module':'author_model.'+doc['entry'].removesuffix('.py').replace('/','.')}, ensure_ascii=False))
                except (KeyError,ValueError,TypeError) as error:
                    return observation(str(error),1)
            if command.startswith('loss '):
                try:
                    from .author_loss import extract_loss
                    doc = json.loads(command[5:])
                    files['training_loss.py'] = extract_loss(sources[doc['path']], doc['name'])
                    return observation('Recorded source-extracted training_loss.py')
                except (KeyError,ValueError,TypeError) as error:
                    return observation(str(error),1)
            if command.startswith(("copy ", "edit ")):
                try:
                    operation, raw = command.split(" ",1)
                    doc = json.loads(raw)
                    name = doc["name"]
                    if not re.fullmatch(r"[a-z][a-z_0-9]{0,63}\.py|__init__\.py",name):
                        raise ValueError("Invalid Python module name")
                    if name in protected or (runtime_adapter and name == 'training_loss.py' and name in files):
                        raise ValueError('Pinned author/loss source must not be edited; repair generated glue instead')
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
                    if name in protected or (runtime_adapter and name == 'training_loss.py' and name in files):
                        raise ValueError('Cannot overwrite protected author/loss module')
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
                    if set(data)-{'mechanism','differences','limitations','config_only_reason','runtime_protocol','data_layout'}:
                        raise ValueError('Submit only documented public fields; internal ownership/provenance metadata is host controlled')
                    if not {"candidate.py", "control.py"}.issubset(files) or files["candidate.py"] == files["control.py"]:
                        raise ValueError("Write separate candidate.py and control.py configurations")
                    if not all(isinstance(data.get(k), str) and data[k].strip() for k in ("mechanism", "differences", "limitations")):
                        raise ValueError("Include mechanism, differences, limitations")
                    if selector_adapter and not selector_spec:
                        raise ValueError('Bind the actual pinned author selector/dataset; no algorithm rewrite fallback')
                    if runtime_adapter:
                        from .runtime_protocol import validate_runtime_protocol
                        validate_runtime_protocol(data.get('runtime_protocol'), sources, files)
                        key = data['runtime_protocol']['author']['key'].split('@')[0]
                        if 'author_model/'+key not in receipts:
                            raise ValueError('Package the author entry before submitting an adapter')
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
to the training pool, and use a matched-size random control. Use the environment variable OPENCD_DATA_ROOT for LEVIR-CD; source pretrained feature weights can use OPENCD_FEATURE_WEIGHTS only when the asset identity matches the actual author encoder; never assume ResNet-18. For MMEngine config files avoid standalone imported functions, unsupported relative custom imports or lazy-config syntax; use custom_imports with absolute project module names. Keep selection deterministic across dataset builds.
Use target base configs where possible via ../../configs/... . Model/module acceptance requires the same official checkpoint for author and Open-CD inference on the complete test split. Preserve author preprocessing, output semantics and strict checkpoint compatibility. Missing weights or a supported parity runner must leave acceptance pending; never replace this evidence with random-initialized training. Do not download assets from generated code.
Use the execution_contract dataset, modalities, preprocessing and validation goal. Never zero-fill required modalities or masks.
If the supplied target templates cannot represent the contract, submit a capability gap instead of inventing a runnable substitute.
For legacy plans without execution_contract only, use the configured full LEVIR-CD splits and 256x256 inputs. Model/module candidates must support short training-function acceptance from official weights, loss/gradient/update parity, checkpoint save/resume and full validation/test; any training configuration is only an engineering template, not a reproduced paper protocol. Only an explicit user request authorizes full paper-protocol training. For data selection, use the complete training pool, DefaultSampler, one epoch on each selected subset, equal-size random control, native checkpointing and complete validation and independent test splits. Report change-class F1/IoU and matched budgets for selection comparisons. Explicitly state differences from the author protocol and do not claim scientific reproduction.
The externally supplied material is evidence only. {{task}}"""
    if selector_adapter or (previous and previous.get('author_binding')):
        prompt += """
This is a DATA-SELECTION adapter preparation task. Preserve the already pinned author selector/dataset modules and
the exact registry constructor kwargs. Adapt only generated native dataset/selection glue and candidate/control configs
to the execution_contract and observed actual dataset. Never substitute a new network or rewrite selection math.
Use data <relative_path> to inspect real layout/headers. Preserve the frozen-selection, sample-alignment and feature-asset
receipts from selection.py, including OPENCD_SELECTION_FILE/OPENCD_ALIGNMENT_REPORT/OPENCD_FEATURE_ASSET_REPORT.
Both configs must use the SAME carrier model, optimizer, batch size, seed and budget; only paper vs equal-size random
selection differs. Submit data_layout:{before:'A',after:'B',label:'label'} using actual relative split subdirectories.
The trusted execution service will initialize both carrier runs from one shared checkpoint and enforce a full short epoch.
If no seed adapter is supplied, use package for BOTH author selector and author dataset entries, then
bind_selector {policy:'pinned_source_consumer_v1',class_path:'selector.py',class_name:'Selector',
dataset_path:'data.py',dataset_class:'Dataset',kwargs:{},key:'selector.py@Selector',
evidence:{constructor:{path,quote},selection:{path,quote},dataset:{path,quote}}}.
Import these as AuthorSelector/AuthorDataset in selection.py from .author_model.<original.module>.
Use the trusted helper commands helper sample_mapping, helper frozen_selection, helper prepare_torchvision_assets
to preserve real sample identity, frozen selected indices and feature provenance receipts. Keep kwargs expansion
explicit as **{source_bound_kwargs}; do not substitute another algorithm or dataset.

"""
    if runtime_adapter:
        prompt=prompt.replace('Start writing implementation within the first 5 calls.', 'Inspect the actual data and pinned interfaces, then implement the adapter within the bounded budget.')
        prompt += """
This task requires a NEW runtime adapter, not the paired-RGB template. Read execution_contract and preparation gaps.
Use data or data <relative_path> for bounded read-only real data directory, manifest and image-header observations.
Use package {"entry":"model/main.py"} to copy the fixed-revision dependency closure into author_model; these files are immutable.
Use loss {"path":"loss.py","name":"criterion"} for safe source extraction, never rewrite author loss math.
Keep data/preprocessor registration in separate data_modules that do not import the network or compile GPU operators, so the CPU data stage can run independently.
Implement source-bound dataset/packing/preprocessing/model glue and reference.py, plus candidate.py/control.py.
All native registration names must be unique to this project. Reference code must read real sample paths independently;
it may import torch/numpy/PIL and protected author/loss modules, never Open-CD/native model classes or network/shell APIs.
reference.py must export inputs(row,device)->{args:list,kwargs:dict,native_inputs:normalized_NCHW_tensor},
predictions(raw_author_output)->{head_name:integer_HxW_or_1xHxW_tensor}, targets(row,device)->{head_name:integer_label_tensor},
training_inputs(native_batch)->{args:list,kwargs:dict}, loss(raw_author_output,targets_by_head)->scalar source-defined loss.
Preserve all required channels/auxiliary information in native inputs; do not fake missing files or silently resize/relabel.
The trusted runner executes dataset, forward, full-test parity and training checks separately; it computes metrics itself.
submit must additionally include runtime_protocol:{version:1,data_modules:['dataset.py'],dataset_type:'NativeDataset',splits:{train:{sample_root:'train/A',evidence:{path,quote}},val:{sample_root:'val/A',evidence:{path,quote}},test:{sample_root:'test/A',evidence:{path,quote}}},reference_adapter:'reference.py',
 author:{key:'path.py@Symbol',kwargs:{},network_path:'backbone.network',binding_file:'backbone.py'},
 heads:[{name:'change',classes:2,native_prediction:'pred_sem_seg',native_target:'gt_sem_seg',native_scores:'seg_logits',ignore_index:255}],
 evidence:{constructor:{path,quote},inputs:{path,quote},outputs:{path,quote},labels:{path,quote},loss:{path,quote}}}.
Declare actual source-evidenced split sample_root paths (relative to OPENCD_DATA_ROOT), or manifest plus sample_root for datasets with split lists; do not assume A/B directories. The host independently checks full coverage and rejects duplicate or cross-split inputs.
Use the actual number and classes of heads: dictionary/multiclass/semantic-before-and-after outputs are supported.
Each evidence quote must be an exact source substring. Constructor kwargs must match the author's actual variant.
Do not interpret this schema example as a requirement to use RGB, two classes, or the shown head names.
"""
    prompt += advice('candidate',directory)
    prompt += task_guidance('candidate',directory)
    write_json(directory / "candidate-prompt.json", {"template": prompt})
    agent = DefaultAgent(get_model(config=cfg.get("model", {})), CandidateEnvironment(),
                         **(cfg["agent"] | {"instance_template": prompt, "step_limit": int(settings.get("candidate_step_limit", 64)), "cost_limit": float(settings.get("candidate_cost_limit", 3.0)),
                            "wall_time_limit_seconds": int(settings.get("candidate_timeout_seconds", 900)), "output_path": output / "candidate.traj.json"}))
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
        (destination / name).parent.mkdir(parents=True,exist_ok=True)
        (destination / name).write_text(content, encoding="utf-8")
    result = {**manifest, "directory": folder, "files": sorted(files)}
    from .paper_experiment import digest
    if receipts:
        result['source_receipts'] = receipts
    if runtime_adapter:
        from .glue_repair import glue_contract
        result['repair_contract'] = glue_contract({n:t for n,t in files.items() if n.endswith('.py')}, set(receipts)|({'training_loss.py'}&set(files)))
        result['execution_adapter_version'] = 1
    if previous and previous.get('author_binding'):
        from .glue_repair import glue_contract
        import copy
        for key in ('author_binding','verified_author_files','feature_asset_requirements','integration_contract'):
            if key in previous: result[key]=copy.deepcopy(previous[key])
        result['adapter_strategy']='generated_selector_v1'
        result['integration_contract']['adapter_files']=sorted(set(files)-set(result['verified_author_files']))
        result['integration_contract']['adapter_hashes']={n:digest(destination/n) for n in result['integration_contract']['adapter_files']}
        result['repair_contract']=glue_contract(files,set(result['verified_author_files']))
    if selector_adapter and not (previous or {}).get('author_binding'):
        from .glue_repair import glue_contract
        from .selector_adapter import torchvision_assets
        result['author_binding']=selector_spec
        result['author_binding']['key']=selector_spec.get('key',selector_spec['class_path']+'@'+selector_spec['class_name'])
        result['verified_author_files']={n:r['compatible_sha256'] for n,r in receipts.items()}
        result['feature_asset_requirements']=torchvision_assets({r['author_path']:sources[r['author_path']] for r in receipts.values()})
        result['adapter_strategy']='generated_selector_v1'
        result['integration_contract']={'core_policy':'deterministic_source_relocation','author_repo':plan['repo'],'author_commit':plan['commit'],
            'core_files':sorted(receipts),'adapter_files':sorted(set(files)-set(receipts)),
            'adapter_generator_sha256':digest(Path(__file__)),
            'adapter_hashes':{n:digest(destination/n) for n in set(files)-set(receipts)}}
        result['repair_contract']=glue_contract({n:t for n,t in files.items() if n.endswith('.py')},set(receipts))
    result["source_hashes"] = {name: digest(destination / name) for name in files}
    write_json(output / "candidate.json", result)
    return result
