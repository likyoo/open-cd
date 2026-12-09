"""Presentation for the Issue Agent terminal."""
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

console = Console(highlight=False)


def header(number: int, title: str, url: str) -> None:
    task_header(f"#{number}", title, url)


def task_header(label: str, title: str, url: str) -> None:
    console.print(Panel(Text(f"{title}\n{url}"), title=f"OPEN-CD  /  {label}",
                        title_align="left", border_style="bright_cyan", padding=(1, 2)))


def event(stage: str, message: object, *, style: str = "cyan", copyable: bool = False) -> None:
    if copyable:
        console.rule(stage, style=style, align="left")
        console.print(Text(str(message)), soft_wrap=True)
        return
    console.print(Panel(Text(str(message)), title=stage, title_align="left",
                        border_style=style, padding=(0, 1)))


def analysis(body: str) -> None:
    if body.strip():
        console.print(Panel(Markdown(body.strip()), title="内部分析 · 供维护方查阅",
                            title_align="left", border_style="cyan", padding=(0, 1)))


def show_reply(body: str) -> None:
    console.print(Panel(Text(body), title="可供回复", subtitle="未发布",
                        title_align="left", border_style="green", padding=(0, 1)))


def show_workflow(result) -> None:
    """Render artifacts after workflow has persisted its final result."""
    if result.diagnosis:
        event("诊断", result.diagnosis.summary or result.diagnosis.evidence)
        event("诊断轨迹", result.diagnosis.log_ref)
        from pathlib import Path
        from contracts import read_report

        if result.diagnosis.log_ref and Path(result.diagnosis.log_ref).is_file():
            trace = read_report(Path(result.diagnosis.log_ref))
            final = next((m.get("content", "") for m in reversed(trace.get("messages", []))
                          if m.get("role") == "assistant"), "")
            if isinstance(final, str):
                analysis(final.rsplit("DIAGNOSIS_RESULT:", 1)[0].partition("<final_reply>")[0])
    if result.repair:
        event("修复结果", f"{result.repair.status} / {result.repair.delivery_status}")
        event("验证记录", result.repair.report_path)
        if result.repair.patch_path:
            from pathlib import Path

            path = Path(result.repair.patch_path)
            event("补丁", path)
            if path.is_file():
                event("补丁内容", path.read_text(encoding="utf-8", errors="replace"))
    if result.reply:
        show_reply(result.reply.body)
    if result.repair:
        import sys
        from pathlib import Path

        import os
        if not os.environ.get("MSWEA_ISSUE_RECORDS_ROOT") and sys.stdin.isatty():
            while choice := input(("[d] 查看补丁  " if result.repair.patch_path else "") + "[l] 查看验证日志  [Enter] 退出 > ").strip():
                if choice == "d" and result.repair.patch_path:
                    event("补丁内容", Path(result.repair.patch_path).read_text(encoding="utf-8", errors="replace"))
                elif choice == "l":
                    event("验证日志", Path(result.repair.report_path).read_text(encoding="utf-8"))
