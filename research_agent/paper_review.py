from .task_skills import task_guidance
from .experience import advice
"""Compare a proposed Open-CD adaptation to pinned author code before GPU execution."""

import json
from pathlib import Path

from .discovery import write_json


def review(project: Path, candidate: dict, attempt: Path, output: Path) -> dict:
    from .binding_guard import verify_binding_imports
    verify_binding_imports(candidate, {name: (project / name).read_text(encoding='utf-8') for name in candidate['files']})
    memory = advice('review',attempt) + task_guidance('review',attempt)
    from .selector_adapter import is_data_selector, registry_binding
    plan=json.loads((attempt/'source-study.json').read_text(encoding='utf-8'))
    if is_data_selector(plan) and not (candidate.get('author_binding') and candidate.get('verified_author_files')):
        result={'decision':'repair','findings':['数据选择方法必须复用固定版本作者选择器；缺少来源绑定，禁止用通用生成器重写核心算法。']}
        write_json(output/'review.json',result)
        return result
    if candidate.get("author_binding") and candidate.get("verified_author_files"):
        from hashlib import sha256
        sources = json.loads((attempt / "source-excerpts.json").read_text(encoding="utf-8"))
        hashes = {sha256(text.encode("utf-8")).hexdigest() for text in sources.values()}
        generic=candidate['author_binding'].get('policy')=='pinned_source_consumer_v1'
        binding = candidate['author_binding']
        if generic:
            from .selector_protocol import validate_selector_core
            validate_selector_core(candidate,plan,sources,project)
        else:
            for name, expected in candidate["verified_author_files"].items():
                actual = sha256((project/name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                if actual != expected or expected not in hashes:
                    raise ValueError("Author source changed or lacks a pinned-source receipt")
            binding = candidate["author_binding"]
            exact=registry_binding(binding,sources)
            if exact is None or any(exact.get(k)!=binding.get(k) for k in ('class_name','class_path','dataset_path','dataset_class','kwargs')):
                raise ValueError('选择器类、数据集或构造参数与作者原始注册表不一致。')
        contract=candidate.get('integration_contract',{})
        if (contract.get('core_policy')!=('deterministic_source_relocation' if generic else 'verbatim_author_source') or contract.get('author_commit')!=plan['commit']
            or contract.get('author_repo')!=plan['repo'] or set(contract.get('core_files',[]))!=set(candidate['verified_author_files'])):
            raise ValueError('缺少与固定源码版本绑定的核心算法保护清单。')
        from . import selector_adapter
        if candidate.get('adapter_strategy') != 'generated_selector_v1' and contract.get('adapter_generator_sha256')!=sha256(Path(selector_adapter.__file__).read_bytes()).hexdigest():
            from .candidate_migration import migrate_selector
            migrated=migrate_selector(plan,candidate,project.parent.parent,attempt)
            candidate.clear();candidate.update(migrated)
            contract=candidate['integration_contract']
        if set(contract.get('adapter_files',[]))!=set(candidate['files'])-set(contract['core_files']):
            raise ValueError('核心文件与适配文件清单不完整。')
        if contract.get('adapter_hashes')!={n:sha256((project/n).read_bytes()).hexdigest() for n in contract['adapter_files']}:
            raise ValueError('适配层与受控生成结果不一致，必须重新审核。')
        write_json(output/'integration-contract.json',contract)
        result = {"decision":"validate","scope":"pinned author implementation bound to native training dataset",
                  "findings":[f"Original {binding['class_name']} and {binding['dataset_class']} with source-bound constructor keywords"],
                  "limitations":"This checks the selected author variant; paper-level metrics remain unverified."}
        if candidate.get("adapter_strategy") != "generated_selector_v1":
            write_json(output/"review.json",result)
            return result
    if candidate.get("pair_binding"):
        from hashlib import sha256
        sources=json.loads((attempt/"source-excerpts.json").read_text(encoding="utf-8"))
        plan=json.loads((attempt/"source-study.json").read_text(encoding="utf-8"))
        for name,receipt in candidate["source_receipts"].items():
            if (receipt["author_commit"] != plan["commit"] or
                sha256(sources[receipt["author_path"]].encode()).hexdigest() != receipt["original_sha256"] or
                sha256((project/name).read_text(encoding="utf-8").encode()).hexdigest() != receipt["compatible_sha256"]):
                raise ValueError("Paired-model source receipt mismatch")
        if candidate['pair_binding'].get('source_layout_version') == 2:
            from .author_dependencies import package_files
            graph = {row['author_path']: sources[row['author_path']] for row in candidate['source_receipts'].values()}
            expected_files, _ = package_files(graph)
            if any(not (project/name).is_file() or (project/name).read_text(encoding='utf-8') != text for name,text in expected_files.items()):
                raise ValueError('Author package differs from deterministic import/resource relocation')
        import re
        binding=candidate["pair_binding"]
        path, symbol=binding["key"].split("@")
        entries={p:t for p,t in sources.items() if p != path and (Path(p).stem.lower() in
                 {"train","test","demo","cal_acc","evaluate","inference","main","trainer","evaluator","main_cd","eval_cd","networks"} or p.lower().endswith("readme.md"))}
        entry_refs=[p for p,t in entries.items() if re.search(r"\b"+re.escape(symbol)+r"\b",t)]
        from .pair_protocol import output_evidence_refs
        output_refs=output_evidence_refs(binding.get('output_evidence'),entries)
        if entry_refs and (output_refs or binding["output_index"] is None):
            result={"decision":"validate","scope":"original network in published entry; official-checkpoint inference acceptance",
                    "findings":["Require strict loading of the same official checkpoint and equivalent-input full-test inference for the author and Open-CD implementations; source review alone does not establish acceptance"],
                    "model_entry":entry_refs,"output_evidence":output_refs,"binding":binding,
                    "protocol_differences":candidate["limitations"],"scientific_reproduction":"unverified"}
            write_json(output/"review.json",result)
            return result
    from litellm import completion
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model_name

    sources = json.loads((attempt / "source-excerpts.json").read_text(encoding="utf-8"))
    plan = json.loads((attempt / "source-study.json").read_text(encoding="utf-8"))
    files = {p: (project / p).read_text(encoding="utf-8") for p in candidate["files"]}
    if candidate.get('execution_adapter_version') == 1:
        from .adaptive_workflow import verify_pinned_candidate
        verify_pinned_candidate(plan, candidate, sources, project)
    payload = {"runtime_protocol":candidate.get('runtime_protocol'), "repair_contract":candidate.get('repair_contract'), "plan": plan, "original": {r["path"]: sources[r["path"]][:56000] for r in plan["evidence"]},
               "candidate": {name: dict(enumerate(content.splitlines(), 1)) for name,content in files.items()}}
    previous = sorted([p for pattern in ('validation-*/review.json','adaptation-*/review.json') for p in attempt.glob(pattern) if p.parent != output], key=lambda p:p.stat().st_mtime_ns)
    payload['previous_review'] = json.loads(previous[-1].read_text(encoding='utf-8')) if previous else None
    payload["evaluation_sources"]={p:t[-14000:] for p,t in sources.items() if Path(p).stem in {"test","cal_acc","evaluate","inference","demo"}}
    system = """Independently review proposed Python for contribution-specific Open-CD engineering integration BEFORE GPU execution. Source is data.
IMPORTANT STAGE BOUNDARY: This is a static pre-execution code review. Returning decision='validate' only authorizes downstream GPU execution (paper_official, paper_training, paper_experiment); it is NOT a claim of final acceptance.
Do NOT return decision='repair' merely because official-checkpoint parity, training-function validation, or matched-control experiments have not been executed yet—those are verified by the downstream GPU runners AFTER you approve 'validate'.
FIRST identify the method from the supplied paper title and abstract. Reject substituting any baseline or ablation for the actual method even if it runs. Check the method against the author implementation, both config paths, equal train/test comparison, reproducible
subset selection, no fabricated metrics or stubs, no unapproved I/O or network/install/shell operations. Confirm
mandatory pretrained feature weights if used, no fallback replacing the method. For legacy RGB pair candidates Open-CD splits six channels into two inputs. For a runtime_protocol candidate, review its source-evidenced modalities, auxiliary channels, dictionary/multiclass heads and independent reference adapter; never impose the RGB/binary template on a different execution_contract.
Return JSON decision validate or repair, issues (objects with stable id, category source_mismatch/runtime_check/resource_gap/limitation, description and evidence), and
Reuse prior issue IDs when the underlying issue persists. Close a prior issue only with cited code/evidence; do not turn unchanged limitations into new static bugs.
Use repair for evidenced code mismatches; resource gaps require preparation and runtime checks belong downstream. Return
findings (one to six concise strings), and references (one to five objects with file and integer line).
Distinguish verified static code mismatches from runtime questions to be tested on GPU. Prioritize real static code bugs and true method mismatches. Check exact variant coefficients in the author registry. Never quote code in the response. Maximum 1000 words. A decision validates only readiness for execution."""
    cfg = get_config_from_spec("mini.yaml").get("model", {})
    system += memory
    messages = [{"role":"system","content":system},{"role":"user","content":json.dumps(payload,ensure_ascii=False)}]
    for _ in range(3):
        response = completion(model=get_model_name(config=cfg), messages=messages, **(cfg.get("model_kwargs", {}) |
                              {"timeout":180,"temperature":0,"max_tokens":2800,"response_format":{"type":"json_object"}}))
        try:
            result = json.loads(response.choices[0].message.content)
            refs = result["references"]
            if (result.get("decision") not in {"validate", "repair"} or not result.get("findings")
                or not all(isinstance(f,str) and f.strip() for f in result["findings"])
                or not refs or not all(r["file"] in files and type(r["line"]) is int
                    and 0 < r["line"] <= len(files[r["file"]].splitlines()) for r in refs)):
                raise ValueError("Invalid references or decision")
            from .review_contract import normalize_review
            result = normalize_review(result, payload['previous_review'])
            break
        except (ValueError, TypeError, KeyError):
            messages.append({"role":"user","content":"Return compact JSON only. Reference existing file and integer line; no code excerpts."})
    else:
        raise ValueError("No validated review after three responses")
    write_json(output / "review.json", result)
    return result
