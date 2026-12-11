# 步骤 03–06：实现与验证边界

## 03 适配器

- 选择器支持零参数 lambda、仅含 return 的命名工厂、直接引用的导入类，以及 import alias。
- 构造参数必须能从固定版本源码静态求值；含副作用、动态参数或歧义的工厂仍不支持。
- 作者核心文件继续原样复制。原选择器仍按作者数据集顺序运行；输出索引通过唯一 sample ID 映射到目标顺序。
- 样本集合不一致、ID 重复、非法输出索引均阻断。当前 ID 为文件名去扩展名，不支持同名但不同目录的歧义样本。
- 配对模型候选发现允许 forward 含可选位置参数；最终调用、输出、损失和效果仍须单独验证。
- 无法绑定时生成 adapter-gap.json；尚未支持任意 select_samples(features) 或 run(dataloader) 接口，禁止退回重写核心算法。

## 04 恢复

原修复循环支持 import 修改及 candidate.py/control.py 的 custom_imports 绑定修复。
配置只能绑定本候选已有模块，allow_failed_imports 必须为 False；其他 AST 语义保持不变。
作者核心、模型计算、损失、评分、预算及验收标准均不能借此修改。
候选导入错误可进入修复循环，独立审核、版本记录、重新验收及无进展停止仍保留。
这不是任意适配代码自主修改权限。

完整池运行时，选择器在控制器指定目录保存 sample-alignment.json。
交付模块核对完整 7120 样本的双射后，可自动关闭 dataset_alignment 检查项。
关闭回执绑定原始映射报告、候选哈希及研读哈希，原报告变更会阻断复用与收录。
其他类型仍需明确的负责验证器，不按通用实验通过自动关闭。

## 05 源码与经验

仓库发现增加有大小上限的 arXiv PDF 提取，并核验二次来源仓库 README 的论文身份。
PDF 支持可选 pypdf、已安装的 PyMuPDF 或 pdftotext。缺少工具或无法解析时记录 extraction_error；不自动安装依赖。
请求故障、未找到、多候选和提取错误分别记录 network_error、not_found、ambiguous、extraction_error。
未找到不等于作者未开源。仓库网络重试沿用 fetch_source，未更改 Token 的发送域名策略。

经验查询记录 disabled/configuration_error/no_match/matched，候选总数、冻结数量、过滤原因及返回指导内容的哈希。
experience-advice-阶段.md 保存返回文本；source-study-prompt.json/candidate-prompt.json 保存最终模板，便于核对注入。
匹配经验不等于模型已遵循经验。

## 06 离线验证与分组审计

test_unseen_interfaces.py 使用独立接口写法、真实本地文件、真实 PDF 与完整数量的 ID 映射测试；不调用模型、网络或 GPU。
这些测试验证接口扩展和拒绝边界，不能当作陌生论文成功率或真实训练结果。
evaluation 模块读取人工预先确定的 A/B/C/D 分组 manifest，区分历史复用与未运行，并检查论文身份及重复计数。
manifest 为 JSON 列表，条目字段为 group、paper（带版本）、attempt（绝对路径）。

```powershell
python -m research_agent.evaluation manifest.json audit.json
```

该工具只审计观察状态和复用来源，不认证验收、不推断资产缓存隔离、不把未运行记成失败。
真实论文的受控分组、GPU/模型全流程及消融尚未执行，不能据本轮离线测试宣布泛化能力改善。
