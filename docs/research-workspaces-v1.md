# 论文任务独立工作区

## 入口与范围

在 mini-swe-agent 仓库根目录运行 `python -B -m research_agent workspace --help`。

本页为底层工作区工具说明；单篇 integrate 已自动调用该能力，完整流程见 [单篇论文集成](research-single-paper.md)。search、screen、audit 不会自动创建工作区。它不安装依赖、不复制数据集、不自动提交、不推送、不训练；也不构成人工实验审批系统。

## 路径配置

默认读取 `research_agent/workspace_config.local.json`（已忽略，不提交 Git）；也可通过 `--config PATH` 指定 JSON。相对路径以配置文件所在目录解析，不依赖调用时所在目录。没有配置文件时可以全部使用环境变量，相对环境变量路径以当前目录解析。

四个配置字段：`repository`（owner/name）、`source_root`（目标 Open-CD 主检出）、`workspace_root`、`artifact_root`。对应环境变量为 `OPENCD_REPOSITORY`、`OPENCD_SOURCE_ROOT`、`OPENCD_WORKSPACE_ROOT`、`OPENCD_ARTIFACT_ROOT`，环境变量优先于 JSON。

源码目录、工作区根目录、产物根目录必须互不包含。每个根目录应专用于配置的目标仓库；任务记录中的 repository 是身份标签，配置者需确保它与 source_root 对应。

本机配置指向：

- 源码：`D:/大二/open-cd/open-cd`
- worktree：`D:/大二/open-cd/workspaces`
- 产物：`D:/大二/open-cd/experiments`

根目录由本地配置指定；ELGC-Net 专用对测仍依赖已准备的本机资源。

## 创建、查看、记录检查点

创建所选论文的默认方案（在执行前明确选择论文及基线）：

```powershell
python -B -m research_agent workspace create --paper-id 2401.01234 --base main
```

用途：从本地 main 的明确 commit 创建 `research/arxiv-2401.01234-default` 分支及对应 worktree。输出 JSON 包含基线、当前 HEAD、路径、dirty 状态。不修改主检出的文件。

```powershell
python -B -m research_agent workspace status --paper-id 2401.01234
python -B -m research_agent workspace create --paper-id 2401.01234 --variant alternative --base main
```

用途：第一条只检查任务；第二条建立独立方案。相同论文、方案再次 create 会复用工作区并保留未提交改动。论文 ID 的版本后缀归一化，不会因 v2 自动新建或覆盖；需重做时显式选择新 variant。

在工作区内自行审核并提交候选代码后：

```powershell
python -B -m research_agent workspace checkpoint --paper-id 2401.01234
```

用途：只记录已经提交且工作区干净的 HEAD。脏工作区会拒绝；没有自动 git add/commit。checkpoint 不代表实验通过或用户验收。Git 忽略的权重、日志等须在产物目录单独持久化，Git 检查点不会保存它们。

## 产物与迁移

记录位于 `artifact_root/arxiv-论文ID-方案/workspace.json`，包含任务身份、分支、base_commit、saved_commit 和相对工作区名称，不含机器绝对路径。命令输出的绝对路径是运行时信息，不写入记录。

换机器后：保存并传输候选提交（推送分支、Git bundle 或其他明确备份方式），复制任务产物目录，在新机器配置三个根目录，然后再次 create。工具会从 saved_commit 重建 worktree；该 commit 必须已经存在于新源码仓库中。只复制 JSON 不能恢复未传输的 Git 对象或未提交改动。

不要直接复制 worktree 目录到另一机器：其 `.git` 链接依赖原仓库。新机器应从 Git 提交重建。若同一仓库的任务分支仍被旧 worktree 占用，Git 会拒绝创建，工具不会强制解锁、删除或 prune。先保存原工作区，再由维护者处理旧注册。

如果创建被中断，记录可能保留 preparing，可再次运行 create。任务锁防止同一任务并发操作；进程被强杀后若遗留锁文件，先确认没有活动操作再人工处理，工具不自动删除未知锁。

工作区创建不代表验收通过；最终收录由 paper_collection.py 核验报告并请求用户确认。
