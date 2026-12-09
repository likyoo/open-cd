"""处理 question 类 Issue：读取本地代码，保存内部分析和简短的中文回复。"""

import json
import subprocess

from answer_review import draft_facts, validate_review
from prompt_loader import load_prompt
from project_settings import ProjectConfig, load_project_config

from mini_runner import run_readonly_task
from terminal_ui import analysis
from contracts import ClassificationResult, ReplyRequest, ReplyResult, TaskContext, save_reply, write_report


def answer_issue(issue: dict, number: int, *, project: ProjectConfig | None = None,
                 context: TaskContext | None = None, classification: ClassificationResult | None = None,
                 **options: bool) -> ReplyResult | None:
    project = project or load_project_config()
    commit = subprocess.check_output(["git","-C",str(project.source_root),"rev-parse","HEAD"],text=True).strip()
    feedback = None
    draft = ""
    for version in range(1,4):
        if not (feedback and feedback.get("review_invalid")):
            payload = issue if feedback is None else {"original_issue":issue,"previous_draft":draft,"review_feedback":feedback}
            stage = run_readonly_task(
                payload, number, f"question-v{version}", load_prompt("question"),
                project=project, context=context, classification=classification, **options)
            final = stage.final_text
            internal, _, public = final.rpartition("<final_reply>")
            analysis(internal if public else final)
            body, closing, _ = public.partition("</final_reply>")
            root = stage.trajectory_path.parent
            draft = body.strip()
            write_report(root / f"answer-v{version}.json",dict(draft=draft,analysis=final,
                         commit=commit,trajectory=str(stage.trajectory_path)))
            if not closing or not draft:
                feedback = {"error":"Missing nonempty final_reply"}
                continue
        packet = {"original_issue":issue,"draft":draft,"commit":commit,
                  "source_facts":draft_facts(project.source_root,commit,draft),
                  "previous_review_error":feedback if feedback and feedback.get("review_invalid") else None}
        review = run_readonly_task(packet,number,f"question-review-v{version}",
            load_prompt("question-review"),project=project,context=context,
            classification=classification,required_final_marker="ANSWER_REVIEW: ",**options)
        try:
            feedback = validate_review(review.final_text,project.source_root,commit)
        except ValueError as error:
            feedback = {"verdict":"revise","findings":[str(error)],"review_invalid":True}
        write_report(root / f"answer-review-v{version}.json",
                     dict(commit=commit,result=feedback,trajectory=str(review.trajectory_path)))
        if subprocess.check_output(["git","-C",str(project.source_root),"rev-parse","HEAD"],text=True).strip()!=commit:
            raise ValueError("Repository changed during answer review")
        if feedback.get("verdict") == "pass":
            stage.save_reply(draft)
            if context and classification:
                return save_reply(ReplyRequest(context,classification),draft,
                                  str(stage.trajectory_path),str(root/f"answer-review-v{version}.json"))
            return None
    raise ValueError("Answer quality review unresolved after 3 versions; drafts and review evidence retained")
