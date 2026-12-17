# Agent 自动适配与兼容边界

本次改动增加了源码固定版本约束下的数据、模型和参考接口生成流程。原有双时相适配器继续使用原流程；识别到新数据、辅助输入、多头或多类别需求时，进入准备与分阶段验证。

流程为：检查实际资源身份 → 读取实际数据布局 → 生成适配层并锁定作者源码 → 独立审核 → CPU 数据检查 → GPU 前向 → 同权重全测试集对照 → 短训、保存、恢复和独立测试。失败后可修复生成的形状、类型和输出绑定代码，必须重新审核和运行；不能改作者算法、损失公式、网络构造、数据划分或验收预算。

`experiment.validation_mode` 支持 `interface`、`inference`、`engineering`，默认沿用工程验收。前两种分别在接口、推理验证后停止，不能作为完整收录证据。`enable_preparation=false` 可关闭新增准备流程。

新适配器使用 `runtime_protocol.version=1`，显式记录作者入口、构造参数、网络属性、数据模块、独立参考接口、数据划分和每个输出头的类别/标签/分数映射。数据必须配置真实 `OPENCD_DATA_ROOT`、`experiment.dataset.name` 和独立确认的 `test_pairs`；不能拿 RGB 数据冒充多模态输入。当前独立样本身份检查支持目录以及文本/JSON 清单，不代表已覆盖所有遥感文件格式。

权重发现增加 Releases、权重相关 Issues/评论、Google Drive、Git LFS 和链接到的 Hugging Face 模型。所有候选保留来源；社区上传和后来重训不能自动视为论文原版权重。请求和下载有界，仍需来源、数据集、内容哈希及严格加载检查。

依赖安装默认关闭。只有 `experiment.environment_policy.allow_task_local_install=true` 且 `modules` 为缺失模块指定准确 `package`/`version` 时，才能安装到当前任务目录。不会自动替换核心 PyTorch/MMCV 或系统驱动；缺少外部权限、真实数据或支持的编译环境时保留明确的阻塞证据。

阶段缓存绑定源码、数据/环境指纹、协议、权重清单和验证工具。更改输入后不复用旧结果。旧候选迁移保留记录并重新审核；无法安全迁移时保留原产物。最终收录继续要求全部必要检查关闭和人工确认。

经验召回仍是建议，不能替代本次执行证据。新增验证流程记录经验查询和执行失败；固定论文消融可使用 `python -m research_agent benchmark papers.json --config config.json --output output`。不加 `--execute` 仅生成隔离配置与命令；加后运行 A/B/C/D 四组，默认仅接口检查。论文清单为 `[{"paper_id":"2603.19606v1","category":"custom_loss"}]`。A/B/C/D 在同一代码版本切换检索、准备修复和经验，不能宣称是历史版本对比。真实提升幅度与错误放行率须经固定论文集独立判定，尚不能由代码测试推算。
