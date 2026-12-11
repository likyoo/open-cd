# 研读待检查项：步骤 01 与步骤 02 最小闭环

`implement` 表示允许隔离适配与验证，不代表已经通过兼容性或正式验收。
研读提交必须包含 `open_checks`、`blockers`、`scope_notes`；有进入阶段的阻断时不能提交 `implement`。
运行时才能验证的问题交给下游，不要求研读阶段提前完成实验。

每个检查项包含唯一 `id`、`type`、布尔值 `required`、`resolve_at`、`description`、`expected_evidence`。
解决阶段取 adaptation、assets、experiment、training、validation。
Workflow 保存原始声明，并在 `open-checks.json` 初始化为 open。重新初始化不会覆盖已有关闭状态。
候选生成继续接收完整 plan；UI 显示检查项及目标阶段。

## 关闭接口与证据边界

负责模块在实际验证通过后写入 JSON 回执，再调用
`close_check(attempt, check_id, receipt_path, candidate_source_hashes)`。
回执至少包含：

```json
{
  "check_id": "alignment",
  "passed": true,
  "source_study_sha256": "研读声明文件的 SHA256",
  "source_hashes": {"adapter.py": "当前候选文件 SHA256"}
}
```

回执应附带具体检查数据和原始报告引用。文件必须位于本次 attempt 内；关闭记录保存路径和文件哈希。
验收入口复核检查 ID、通过值、计划绑定、候选绑定与文件哈希。
只写 `status: closed` 或引用不匹配的回执不能通过。

此接口是现有验证器的记录接口，不是对任意 JSON 的科研真实性证明。
当前不根据自然语言说明或通用实验通过自动关闭检查项。
已接入 dataset_alignment 的完整池运行报告验证器；其他类型仍待逐类接入。
因此新增必需检查项在没有负责验证器的通过回执时会保留为待补证据，不能自动交付。

## 验收入口

- 交付：实验完成后检查必需项；未关闭则保留实验报告与检查点，返回 needs_evidence，不导出新交付。
- 历史复用：重新验证检查项，不以历史 passed 状态替代当前核查。
- 人工收录：预检与确认应用前都执行统一校验。

新交付记录绑定研读文件哈希，删除或修改研读声明会阻止复用与收录。
候选源码变化会使旧关闭回执失效，需要重新验证。
非必需检查项可以保持 open，闭合的非必需项同样需要有效证据。

兼容已有无检查项契约的历史交付，它们仍按旧有完整验收标准核查；不能据此宣称已补做新契约审核。
旧研读结果不再直接复用于新任务，需重新研读生成新契约；fresh 也明确跳过研读复用。

## 下载入口

选择器作者依赖文件统一通过 `repository.fetch_source` 获取，复用其重试与请求策略。
当前公共入口只向 GitHub API 域名附加 Token；此次未扩展 raw 域名认证策略。
