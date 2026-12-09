# Current behavior after task-effect audit (2026-12-06)

This section supersedes the original V1 policy description below.

The threshold estimates only API-visible fields, excluding extra metadata and raw response copies. Below 16000 estimated tokens the model-visible history is unchanged. Above it, only old successful identical read observations with a later complete copy may be archived. Unique code and the latest copy remain complete. Multi-call results are associated by tool-call ID or ordered text results. No code head/tail compaction is applied by this policy. COMPACT remains reserved for a future validated policy. Existing per-query estimates are explicitly labelled api_visible_utf8_json_bytes_div_3, and actual prompt usage is recorded when returned by the model.

Issue read-only stages support bounded, numbered windows and fixed-string git grep through the existing Bash dispatch. Example: git show HEAD:opencd/datasets/transforms/transforms.py | sed -n '241,360p'. Search with git grep -n -F -- "MultiImgResize" HEAD. Results include total lines and a next-window command. Full subprocess output is selected into a window before formatting instead of truncating raw output to 16000 characters. Evidence JSON may be read through cat with the same window syntax, restricted to the current task evidence root. The same read behavior applies with context management enabled and disabled.

These changes borrow specific mechanisms from SWE-agent ClosedWindowHistoryProcessor/LastNObservations (retain latest views and explicit keep semantics) and Pi shouldCompact/token estimation (threshold on model-visible context). No performance claim follows from those references. Current task-effect evaluation retains raw paired traces under records/context-task-eval-v2.

---

# Context Manager V1

Enable with `agent.context_manager: {enabled: true}` in the existing agent YAML configuration. Disable with `enabled: false` (the default); the original message list is then sent directly, without archive writes or context statistics. Issue mini_runner/repair and Research source_study/paper_candidate already forward that configuration to DefaultAgent.

The execution history and serialized trajectory remain complete. Before querying the model, a deep copied view is built. No calls or result messages are removed: text Bash, Chat tool IDs and Responses call IDs remain paired. All system/task messages, model reasoning, approvals, format errors, unknown commands, failures, writes and recent observations remain intact. Successful simple read observations older than `recent_observations` (6) may be shortened only above `budget_tokens` (16000). PIN also accepts observation extra.context_policy=PIN. KEEP preserves content. COMPACT retains the beginning/end and evidence reference. ARCHIVE replaces old exact repeated successful read output with its evidence reference. This is deliberately a soft budget: critical information can exceed it. No LLM summary or semantic inference of resolved failures is attempted.

Each run has a unique evidence directory, adjacent to output_path or beneath `.mini-context` (override evidence_root). Observations are archived on addition, raw environment output batches before formatting, and complete history before each managed query. Evidence pointers use absolute paths and SHA256. These are the outputs returned by the environment; output truncated inside an existing environment cannot be recovered here. Files and failed attempts stay in the complete trajectory; failures remain PIN until the run ends. State is not inferred from shell command text.

Existing Issue TaskContext/Classification/Diagnosis/Repair contracts and reports continue to carry stage results and constraints. Research workflow.json, source-study.json, source-excerpts.json, candidate manifests and paper_harness checkpoints retain their current authority and hash validation. A new stage gets its existing structured task input and a fresh manager. Context management neither grants approval nor marks a checkpoint successful, and never shares another task's history. No workflow transitions, guard_repetition logic, Bash dispatch or loop execution decisions are changed.

Trajectory context_manager.token_stats records per-query before/after UTF-8 JSON byte / 3 estimates, policy counts and soft-budget overflow. Estimates include stored metadata and are not provider tokenizer counts or billing measurements. Original provider usage/cost metadata remains untouched. Disabling the feature is the explicit rollback; archive I/O errors are surfaced rather than silently discarding evidence. Old evidence directories are preserved, not automatically deleted.

Verification is offline with deterministic models and temporary artifacts. No research experiment, paid model query, Git push, or V4.0 checklist update is part of these checks.

## Local verification (2026-12-04)

Target: D:/大二/mini-SWE-agent/mini-swe-agent; initial elevated git status was clean. Tests use that checkout's src via PYTHONPATH and an existing Python environment, not its installed minisweagent package.

New context tests plus Issue contracts, Research harness, single-paper handoff, workspace and discovery: 43 passed before adding two extra shell-substitution/preprocessor cases; final context-only result is recorded in the task response. Original default/multimodal suite: 33 passed, 31 failed. Loading the unmodified HEAD default.py into memory and rerunning those same suites reproduced the exact same 31 failing test IDs and 33 passes. These tests use POSIX shell syntax while the existing Windows LocalEnvironment dispatches through cmd.exe. No environment implementation was changed. Interactive/init collection is blocked by prompt_toolkit NoConsoleScreenBufferError in the non-console runner. No claim of a fully green regression suite is made.
