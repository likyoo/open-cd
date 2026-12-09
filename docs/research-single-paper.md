# 单篇论文进入 Open-CD

## 启动与重新执行

在 PowerShell 运行；不传论文参数时会提示输入 arXiv 链接。

```powershell
& 'D:/大二/mini-SWE-agent/mini-swe-agent/integrate-paper.ps1' 'https://arxiv.org/abs/2403.17909v1' --fresh
```

启动器启用 UTF-8，并默认使用 LiteLLM 本地模型成本表。终端复用 Issue Agent 面板，显示判断、源码依据、候选文件、实际命令、实验进度和结果。`--json` 输出结构化结果，不弹出交互确认。

`--fresh` 重新判断并分配独立方案和工作区；可以复用固定输入文件，但不会以历史指标替代本次实验。普通运行允许经一致性检查后复用已验收候选。已有上游筛选记录可以用 `--snapshot`，也可用 `--variant` 区分方案；二者不能与 `--fresh` 同用。上游论文发现和筛选仍保留。

## 工作区与证据

`research_agent/workspace_config.local.json` 指定目标仓库、独立 Git 工作区根目录、产物根目录及 `experiment.entry/runtime/env`。`OPENCD_DATA_ROOT` 指向共享 LEVIR-CD 数据；`OPENCD_FEATURE_WEIGHTS` 为数据选择方法需要的预训练特征权重。各任务共享配置好的 GPU Python 环境，不会自动创建容器或安装任意论文依赖。

每个任务在产物目录下建立独立 `attempts/<id>`。`workflow.json` 记录阶段、状态和版本；`selected.json`、`repository.json`、`feasibility.json`、`source-study.json`、`source-excerpts.json` 保存判断和源码依据；`candidate.json` 保存候选来源和文件哈希。`validation-*` 保存审核与真实实验报告，`delivery.json` 关联报告、基线、文件清单和 `candidate.patch`。

候选源码位于独立 Open-CD 工作区，数据、权重、日志和检查点保存在 D: 的外部目录。历史报告保留实际发生的训练预算和结果，不将旧短训练记录改写成官方权重验收。

## 默认验收政策

默认任务是工程集成，按论文贡献类型验收。

- 模型或模块：核对核心实现与 Open-CD 接口，严格加载同一份官方权重，对比作者原版与 Open-CD 接入版的等价输入及预测输出，在同一完整独立测试集报告变化类 F1 和 IoU。默认不从头复现论文训练精度。官方权重效果保持通过后，必须继续验收训练功能：同权重同输入的作者损失/梯度/单步更新对比、从官方权重开始的原生短程训练、验证、保存与恢复、新进程测试。当前预算为 batch=2、64 步保存恢复到 128 步，使用完整训练池而未遍历完整一轮，评估使用完整验证与测试集；短程 F1 不作精度门槛。生成的训练配置只是工程模板，不意味着执行了训练或复现了论文训练协议。
- 数据选择：使用完整训练池，核验作者选择算法、索引到样本的映射、等大小随机对照和不变的评估划分。当前 LEVIR-CD 协议使用 7,120/1,024/2,048 对训练/验证/测试样本，选择比例 10%，分别在各自选择子集上训练一轮并保存、加载检查点测试。输出候选与对照名称、预算、样本量、变化类 F1/IoU 和百分点差。这些结果只支持工程验收，不证明论文收益或收敛。
- 完整效果复现：仅在用户明确要求复现论文效果或比较收益时，制定并执行完整训练集与论文规定轮数/迭代数的协议，记录数据、优化器、批量和评估偏差。当前默认候选中的一轮训练模板不能直接视作该协议。

现行标准为 `opencd-engineering-v2`，模型必须同时满足效果保持和训练功能验收；旧标准报告不能直接收录。模型缺少官方权重、对测执行器或有效报告时保持 `awaiting_author_weight_validation`，不得进入收录确认。效果保持通过但训练证据不足时为 `awaiting_training_validation`，训练检查失败为 `validation_failed`，均不能申请收录。训练证据包括 `training-function/acceptance.json`、报告哈希、候选文件指纹及与推理相同的协议清单哈希。对测失败也不得收录。科学训练复现状态单独记录为 `scientific_reproduction`，不能由工程验收成功推导为已完成。

## 当前执行能力

实际训练通过统一 `tools/experiment.py` 调用原生 Open-CD/MMEngine Runner，支持 check/train/resume/test/status/stop，要求 CUDA，缺失必需编译算子时明确失败。每个 work_dir 保存日志、状态、实际环境、展开配置和检查点。

模型官方权重验收不再按论文编号分支。`official_assets.py` 从固定作者源码/README 中发现权重链接，解析 Hugging Face 模型资产或直接检查点链接，并由 Agent 提取有源码引文的构造、权重加载、归一化和输出协议。`official-manifest.json` 记录论文、源码版本、资产来源/修订/SHA256、数据集、协议和容差；`official_runner.py` 根据清单运行独立作者实现与本次 Open-CD 候选。

当前通用执行器支持双 RGB 输入、标准通道归一化、原尺寸二分类输出的模型，以及按 test/A、B、label 组织的 PNG 完整测试集；支持纯 tensor state_dict 或有源码依据的容器键，严格加载参数。数据集配置必须包含 `experiment.dataset.name/type/test_pairs`，不能从本地目录名猜测权重所对应的数据集。非标准输入、特殊预处理、登录下载或其他托管方式需要补充适配，缺少证据时明确报告原因，不按论文名称排除。

当前这类二分类等价性验收使用变化类 F1/IoU 各不超过 0.05 个百分点差、掩码差异不超过 0.01%的固定容差；不是论文效果排名或其他任务的通用质量门槛。每次测试记录完整样本/像素覆盖、测试数据内容摘要、混淆矩阵、官方权重哈希与执行器哈希。新流程不再调用历史 ELGC-Net verify-parity.py，但历史结果与输入文件保留。官方对测目前仍是独立 GPU 执行器，尚未统一为 experiment.py 子命令。

模型终端只显示作者原版与 Open-CD 接入版的两组实际测试指标；数据选择终端显示候选与匹配对照。训练功能状态和报告单独展示，不能将继续训练后的分数替代官方权重效果保持分数。`paper_training.py` 调用统一训练检查工具，实际 check/train/resume/test 仍由 tools/experiment.py 执行。训练损失目前支持有源码依据的普通交叉熵、BCEWithLogitsLoss 或可直接导入的作者函数；其他复合损失需补适配，不得替换成更简单的损失。

## 收录确认

`needs_evidence` 表示证据不足，`deferred` 表示暂缓；`existing_candidate_needs_review` 表示工作区归属或改动需核查；`validation_failed` 或 `failed` 需查看阶段日志。`awaiting_collection_review` 表示满足当前技术验收条件，等待用户确认，尚未应用到目标仓库。

交互终端完成验收后会显示目标分支和补丁清单，并询问是否应用，默认不应用。也可以重新打开已有任务进行确认，不重跑实验：

```powershell
& 'D:/大二/mini-SWE-agent/mini-swe-agent/integrate-paper.ps1' review '<本次尝试目录的绝对路径>'
```

追加 `--check` 只做收录预检。确认前核对报告与补丁哈希、基线提交、目标工作区清洁状态和文件冲突。用户确认后应用补丁、核对文件哈希、保存 `collection.json` 并更新状态为 `applied_to_target`。此动作只写入目标本地工作区，不自动 Git commit、push 或创建上游 PR。

## 源码研读未完成

源码研读按贡献判断模型或数据选择接口；没有新模型、没有专属模型权重不是排除数据选择论文的理由。按用户配置，源码研读与候选起草的 step_limit、cost_limit、wall_time_limit_seconds 均为 0，表示不设累计调用次数、累计费用及阶段总时长上限；无第 28 次停止读取限制。网络单次请求超时、格式验证和有限修复重试仍独立生效。源码读取逐次保存；预算耗尽或格式问题导致没有有效报告时，保存 source-study-incomplete.json 并返回 needs_evidence，明确是研读未完成，不将其改写成不可集成结论。精确引用不匹配时指出 evidence 的索引和文件，要求修正原文引用。

数据选择候选优先绑定作者注册表及原始选择器，构造参数由 AST 从实际 factory 提取，数据集接口在判断前补齐。研读报告明确引用唯一目标数据集 preset 时直接按该精确名称绑定；存在歧义则继续判断。绑定失败保持 needs_evidence，不退回通用模型生成器重写评分、归一化或迭代选择算法。算法审核发现不等价时仍拒绝收录。
