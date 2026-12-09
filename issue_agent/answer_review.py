"""Grounded review of answer claims against a fixed repository commit."""

import ast
import json
from pathlib import Path
import re
import subprocess


def source(repo, commit, path):
    if not isinstance(path, str) or not re.fullmatch(r"[a-zA-Z0-9_./-]+", path) or ".." in Path(path).parts:
        raise ValueError("Invalid evidence path")
    result = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"],
                            capture_output=True,text=True,encoding="utf8")
    if result.returncode:
        raise ValueError("Evidence file does not exist: "+path)
    return result.stdout


def draft_facts(repo, commit, draft):
    facts = []
    for path in sorted(set(re.findall(r"(?:tools|configs|opencd)/[a-zA-Z0-9_./-]+\.py", draft))):
        try:
            text = source(repo,commit,path)
        except ValueError:
            facts.append(dict(path=path,exists=False))
            continue
        tree = ast.parse(text)
        options = [[a.value for a in node.args if isinstance(a,ast.Constant) and isinstance(a.value,str)]
                   for node in ast.walk(tree) if isinstance(node,ast.Call)
                   and isinstance(node.func,ast.Attribute) and node.func.attr=="add_argument"]
        facts.append(dict(path=path,exists=True,literal_argument_options=options))
    return facts


def validate_review(text, repo, commit):
    last = text.strip().splitlines()[-1] if text.strip() else ""
    if not last.startswith("ANSWER_REVIEW: "):
        raise ValueError("Missing ANSWER_REVIEW")
    result = json.loads(last[len("ANSWER_REVIEW: "):])
    if not isinstance(result,dict) or result.get("verdict") not in ("pass","revise"):
        raise ValueError("Invalid review verdict")
    claims = result.get("claims")
    findings = result.get("findings")
    if not isinstance(claims,list) or not claims or not isinstance(findings,list) or any(not isinstance(x,str) for x in findings):
        raise ValueError("Review requires claims and findings")
    for claim in claims:
        if not isinstance(claim,dict) or not isinstance(claim.get("statement"),str) or not claim["statement"].strip():
            raise ValueError("Invalid claim")
        if claim.get("status") not in ("supported","qualified","unsupported","contradicted"):
            raise ValueError("Invalid claim status")
        evidence = claim.get("evidence")
        if not isinstance(evidence,list) or (claim["status"]=="supported" and not evidence):
            raise ValueError("Supported claims require source evidence")
        for item in evidence:
            if not isinstance(item,dict) or not isinstance(item.get("quote"),str) or len(item["quote"].strip())<12:
                raise ValueError("Evidence requires a literal source excerpt")
            if item["quote"] not in source(repo,commit,item.get("path","")):
                raise ValueError("Evidence quote does not match fixed source")
    if result["verdict"]=="pass" and any(c["status"] in ("unsupported","contradicted") for c in claims):
        raise ValueError("Unresolved claims cannot pass")
    if result["verdict"]=="revise" and not findings:
        raise ValueError("Revision requires actionable findings")
    return result
