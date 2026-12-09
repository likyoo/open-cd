"""Version-bound handoff from discovery/screening into a single research task."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .arxiv import ArxivClient, normalize_id, parse_feed
from .relevance import assess, validate


@dataclass(frozen=True)
class SelectedPaper:
    paper: dict
    assessment: dict
    metadata_source: str
    assessment_source: str


def load(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def select(identifier: str, records: Path, cache: Path, snapshot: Path | None = None, *, reassess: bool = False) -> SelectedPaper:
    number, specified = normalize_id(identifier)
    versioned = bool(re.search(r"v[1-9]\d*(?:\.pdf)?$", identifier.strip()))
    batches = [Path(load(snapshot)["source"])] if snapshot else sorted(records.glob("*/candidates.json"))
    matches = [(paper["version"], str(batch), paper) for batch in batches for row in load(batch)
               if (paper := row["paper"])["paper_id"] == number and (not versioned or paper["version"] == specified)]
    if matches:
        _, source, paper = max(matches, key=lambda match: match[:2])
    elif snapshot:
        raise ValueError("The screening snapshot has no matching paper version")
    else:
        import requests
        try:
            raw, source = ArxivClient(cache_dir=cache).fetch("id:" + number + (f"v{specified}" if versioned else ""), 0, 1)
            found, _, _ = parse_feed(raw)
            if len(found) != 1 or found[0].paper_id != number or (versioned and found[0].version != specified):
                raise ValueError("The requested paper/version was not returned by arXiv")
            paper = asdict(found[0])
        except (requests.RequestException,ValueError,TimeoutError):
            from .abstract_metadata import from_abstract
            paper,source=from_abstract(number,specified if versioned else None)

    compatible = {Path(batch).resolve() for _, batch, data in matches if data == paper}
    snapshots = [snapshot] if snapshot else sorted(
        (path for batch in compatible for path in batch.parent.glob("*/assessments.json")),
        key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)
    for path in ([] if reassess else snapshots):
        report = load(path)
        if report.get("schema_version") != 2 or Path(report["source"]).resolve() not in compatible:
            continue
        for row in report["rows"]:
            if (row["paper_id"], row["version"], row["title"]) == (number, paper["version"], paper["title"]):
                return SelectedPaper(paper, validate(row["assessment"], paper), report["source"], str(path))
    if snapshot:
        raise ValueError("No compatible version-bound assessment in the selected snapshot")
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model_name

    config = get_config_from_spec("mini.yaml").get("model", {})
    model = get_model_name(config=config)
    return SelectedPaper(paper, assess(paper, model, config.get("model_kwargs", {})), source, model)
