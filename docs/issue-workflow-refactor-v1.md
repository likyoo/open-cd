# Issue Workflow 第一批重构（2026-11-27）

实现已交付供审核，用户验收尚未完成；不更新 V4.0 Todo。

## 职责与交接

- `workflow.handle_issue` 持有分类、诊断、修复调用、回复和最终状态。
- `bug.diagnose_issue` 只执行诊断及一次格式重试，返回 `DiagnosisResult`。不再接收 `workflow_result`，也不再触发修复或展示结果；仓库内调用点已更新。
- `DiagnosisResult.reply_draft` 为有默认值的新增字段，保留模型对环境/用法问题的具体回复。原有字段与报告读取保持兼容。
- `reply.generate_reply` 从结构化证据生成待审核回复。可交付检查失败时不得生成成功回复。
- `validation.check` 和 `validation.repair_outcome` 承接原修复模块的检查与证据判定，算法保持原样。`repair` 继续导出这两个名称以兼容原有调用方。
- `terminal_ui.show_workflow` 展示诊断、补丁、回复及交互式日志浏览。流程保存后才进入终端浏览。
- 失败记录包含失败阶段，无效诊断保留 diagnosis 阶段；verified 但补丁不可交付时记失败。

## 验证范围

新增检查覆盖结构化诊断回复交接、无效诊断失败、不可交付补丁拒绝成功回复，以及真实子进程修复前后证据汇总。没有 mock 或 patch。

`verified` 仍只表示生成回归脚本的检查范围，不等于 Open-CD 全量回归、真实训练效果或用户验收。

本批不修改 Mini 核心、训练源码、实验产物或研究流程，不执行模型请求或训练，不发布 GitHub 分支/PR。统一研究任务、可迁移工作区、审批持久化和完整实验编排属于后续批次。
