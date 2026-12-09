# Issue interface implementation v1

Scope: P0-04 source review and P1-01 interface design were accepted on 2026-11-23.
The implementation below is delivered for review, not recorded as user-accepted implementation.

- Existing Agent Loop and Open-CD source are unchanged.
- `contracts.py` defines versioned task, classification, diagnosis, repair, execution, validation and reply boundaries.
- `workflow.py` aggregates results and writes `records/workflow-<issue>-<run_id>/workflow.result.json`.
- The same directory contains `reply.md`, analysis traces, and the nested `repair/` artifacts.
- Classification and full diagnosis are included in the repair request; base-commit changes are rejected.
- Invalid diagnosis output is retried once; a second invalid result cannot trigger repair or claim success.
- NEEDS_INFO requires issue-specific missing information. Absent fields produce a recorded failure and a review draft.
- Execution failures, regression outcomes, patch delivery and human acceptance remain separate.
- Existing repair report readers keep legacy status keys. `read_report` accepts unversioned records; `repair_outcome` reads their evidence without rewriting them.
- Patch and frozen-check hashes guard deliverability. Existing generated checks remain the verification scope; this is not full Open-CD regression or training validation.
- `legacy_stage_policy` describes the current policy; the contracts do not implement P3 permission enforcement or P2 persistence/recovery.

## Validation

No dependency installation, model API requests or training is needed for these checks.

```powershell
python -B tests/run_contract_checks.py
python -B issue_agent/issue_agent.py --help
```

The test functions in `tests/test_issue_contracts.py` are also pytest-compatible. The direct runner is provided because the existing interpreters do not have pytest installed. It runs the same assertions, without mocks, and is not a substitute claim that pytest was run.

Coverage includes malformed classifications and diagnoses, targeted information requests, classify-only runs, feature drafts, legacy report/trace reading, real subprocess checks and timeout, frozen-script/patch integrity, saved workflow errors, and repair preflight failure. Live model-driven question/diagnosis/repair regression remains untested in this delivery.
