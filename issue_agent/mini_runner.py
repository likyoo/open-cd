"""统一启动 Mini 的只读分析任务，并将执行轨迹保存到 D 盘脚本旁的 records 目录。

自动模式限制可执行的 Git 只读命令，交互模式保留逐条确认。
"""

import json
import hashlib
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from prompt_loader import load_prompt
from project_settings import ProjectConfig, load_project_config

from terminal_ui import event
from dataclasses import asdict
from contracts import ClassificationResult, TaskContext


@dataclass
class StageResult:
    exit_status: str
    final_text: str
    trajectory_path: Path
    trace: dict

    @classmethod
    def from_trace(cls, path: Path, trace: dict) -> "StageResult":
        final = next((message.get("content") for message in reversed(trace["messages"])
                      if message.get("role") == "assistant"), None)
        return cls(trace["info"]["exit_status"], final if isinstance(final, str) else "", path, trace)

    def save_reply(self, reply: str) -> None:
        self.trace["final_reply"] = reply
        self.trajectory_path.write_text(json.dumps(self.trace, ensure_ascii=False, indent=2), encoding="utf-8")


def verification_python(project: ProjectConfig | None = None) -> Path:
    path = (project or load_project_config()).verification_python
    if not path.is_file():
        raise ValueError(f"验证解释器不存在：{path}")
    return path


def verification_env(project: ProjectConfig | None = None) -> dict[str, str]:
    python = verification_python(project)
    env = {"PATH": str(python.parent) + os.pathsep + os.environ["PATH"],
           "PYTHONDONTWRITEBYTECODE": "1"}
    if (python.parent.parent / "pyvenv.cfg").is_file():
        env["VIRTUAL_ENV"] = str(python.parent.parent)
    return env


def run_readonly_task(issue: dict, number: int, task_type: str, instructions: str, *, interactive: bool = False, verbose: bool = False, project: ProjectConfig | None = None, context: TaskContext | None = None, classification: ClassificationResult | None = None, required_final_marker: str | None = None) -> StageResult:
    project = project or load_project_config()
    repo_path = project.source_root
    if not repo_path.is_dir():
        raise ValueError(f"目标仓库目录不存在：{repo_path}")

    records = context.artifact_root if context else Path(__file__).resolve().parent / "records"
    records.mkdir(parents=True, exist_ok=True)
    payload = issue if context is None else {"issue": issue, "context": asdict(context),
                                             "classification": asdict(classification) if classification else None}
    trajectory = records / f"issue-{number}-{task_type}-{datetime.now():%Y%m%d-%H%M%S-%f}.traj.json"
    template = load_prompt("readonly", instructions=instructions, repository=project.github_repo, interactive=interactive)
    if not interactive:
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.config import get_config_from_spec
        from minisweagent.environments.local import LocalEnvironment
        from minisweagent.models import get_model

        from readonly_environment import ReadOnlyEnvironment

        config = get_config_from_spec("mini.yaml")
        context_config = config.setdefault("agent", {}).setdefault("context_manager", {})
        evidence_root = Path(context_config.get("evidence_root") or records / "evidence")
        if context_config.get("evidence_root"):
            evidence_root = evidence_root / hashlib.sha256(str(records.resolve()).encode()).hexdigest()[:12]
        context_config["evidence_root"] = str(evidence_root)
        class SubmissionCheckedAgent(DefaultAgent):
            def execute_actions(self, message):
                actions = message.get("extra", {}).get("actions", [])
                finishing = any(a.get("command", "").strip() == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" for a in actions)
                text = (message.get("content") or "").strip()
                last = text.splitlines()[-1] if text else ""
                if finishing and required_final_marker and not last.startswith(required_final_marker):
                    outputs = [dict(returncode=1, output="", exception_info=
                        "Submission rejected. Include the complete review JSON in assistant content, on the last line prefixed with "
                        + required_final_marker + ". Do not only call the completion tool.") for _ in actions]
                    return self.add_messages(*self.model.format_observation_messages(message,outputs,self.get_template_vars()))
                return super().execute_actions(message)

        agent = SubmissionCheckedAgent(
            get_model(config=config.get("model", {})), ReadOnlyEnvironment(cwd=str(repo_path), evidence_root=evidence_root),
            **(config.get("agent", {}) | {"instance_template": template, "output_path": trajectory,
                                        "step_limit": 30, "wall_time_limit_seconds": 240}),
        )
        event("诊断" if task_type == "diagnosis" else "问答", "正在读取仓库源码")
        if verbose:
            event("轨迹", trajectory)
        agent.run(json.dumps(payload, ensure_ascii=False, default=str))
        trace = agent.serialize()
    else:
        env = os.environ.copy()
        if task_type == "diagnosis":
            python = verification_python(project)
            env.update(verification_env(project))
            print("验证解释器：", python)
            template += load_prompt("verification", verification_python=str(python))
        print("目标仓库：", repo_path)
        print("轨迹位置：", trajectory)
        subprocess.run(
            [
                sys.executable, "-B", "-m", "minisweagent.run.mini",
                "-c", "mini.yaml",
                "-c", "agent.instance_template=" + json.dumps(template, ensure_ascii=False),
                "-t", json.dumps(payload, ensure_ascii=False, default=str),
                "-o", str(trajectory),
            ],
            cwd=repo_path,
            env=env,
            check=True,
        )
        trace = json.loads(trajectory.read_text(encoding="utf-8"))
    result = StageResult.from_trace(trajectory, trace)
    if result.exit_status != "Submitted":
        raise ValueError(f"{task_type} 未完成（{result.exit_status}），轨迹：{trajectory}")
    return result
