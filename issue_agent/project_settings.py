import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    github_repo: str
    source_root: Path
    verification_python: Path


def load_project_config() -> ProjectConfig:
    path = Path(__file__).with_name("project_config.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if not isinstance(data, dict):
        raise ValueError(f"项目配置必须是 JSON 对象：{path}")
    # Defaults retain compatibility with existing interpreter-only configurations.
    values = {
        "github_repo": data.get("github_repo", "likyoo/open-cd"),
        "source_root": os.environ.get("OPENCD_SOURCE_ROOT") or data.get(
            "source_root", r"D:\大二\open-cd\open-cd" if os.name == "nt" else "../../open-cd"
        ),
        "verification_python": os.environ.get("OPENCD_VERIFY_PYTHON") or data.get("verification_python", sys.executable),
    }
    for key, value in values.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"项目配置 {key} 必须是非空字符串：{path}")
    repository = values["github_repo"].strip()
    if len(repository.split("/")) != 2 or not all(repository.split("/")):
        raise ValueError(f"github_repo 必须使用 owner/repo 格式：{path}")

    def local_path(value: str) -> Path:
        result = Path(value).expanduser()
        return (result if result.is_absolute() else path.parent / result).resolve()

    return ProjectConfig(repository, local_path(values["source_root"]), local_path(values["verification_python"]))
