from pathlib import Path


def load_prompt(name: str, **variables) -> str:
    text = (Path(__file__).resolve().parent / "prompts" / f"{name}.md").read_text(encoding="utf-8")
    if not variables:
        return text
    from jinja2 import StrictUndefined, Template

    return Template(text, undefined=StrictUndefined).render(task="{{task}}", **variables)
