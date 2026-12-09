# 上传前检查报告（2026-12-03）

## 范围与实际状态

实际检查目录：`D:\大二\mini-SWE-agent\mini-swe-agent`。
分支保持 `feature/fdc-feasibility`；原 HEAD `dbc857b2900a40d1ebf1f5c3e89714c950cf3af6`。
基线 `baseline/fdc-screening` 保持 `4134ebfdf30b51506fff3e237b066047e744b35c`。
`main` 保持 `04d809ceab9df28f9adaed044884180159172930`。
官方 origin 保持 `https://github.com/SWE-agent/mini-swe-agent.git`。
未创建 GitHub 仓库、未 push、未修改服务器或 Open-CD 环境，未标记 V4.0 完成。

## 秘密、历史、大型文件

对 `git rev-list --objects --all` 列出的所有引用可达对象逐个读取 blob：共 7,012 个历史 blob（提交前）。覆盖拟上传开发分支及基线的全部祖先，并额外覆盖其他本地引用。
检查私钥标记、GitHub/OpenAI/AWS 常见凭据格式、API key/token/password 字面赋值及带凭据 URL；不输出秘密值。
命中 8 个版本的 `tests/run/test_extra_config.py`：均为 existing-key、sk-test 等测试构造/断言；另一命中为历史 Actions 使用 `${REINDEER_TOKEN}` 的运行时变量 URL。未发现真实凭据。不是专业秘密扫描器，也不能保证识别任意格式或经过编码的秘密。
历史最大 blob：1,027,016 字节，文档 JavaScript source map；无 >=10 MiB blob。
工作区（排除 .git）扫描 7,162 个文件，包括已忽略配置、运行记录和修复副本；无 >=10 MiB 文件，唯一规则命中为上述测试样例。工作区计数为修改与测试前快照。
未重写历史：旧提交仍含本机 project_config.json 的 D 盘路径（无密钥），必要基线得以保留。

## 最小准备修改

- 忽略 `issue_agent/records/`，避免提交修复副本、轨迹、运行报告；已有 `research_records/` 忽略规则保留。
- 忽略 `.env.*`（允许 `.env.example`）及研究 Agent 本机 JSON。
- 本机 `issue_agent/project_config.json` 从索引移除，磁盘原文件保留；增加 `project_config.example.json`。
- Issue 源码路径支持 `OPENCD_SOURCE_ROOT` 环境变量，Linux 缺省使用相对路径；已有 Windows 默认及本机配置继续有效。
- 保留并提交用户已有的 Issue workflow 重构、论文流程、工作区、harness 和测试变更；不修改核心 Agent 架构。

## 兼容性与依赖

全部候选 Python 文件通过 Python 3.10 AST 语法检查。进程批处理区分 Windows Job 和 POSIX session/killpg；命令展示区分 PowerShell 引号和 shlex；GPU runner 的 Windows API 受 os.name 保护。
Linux 不需要 PowerShell 启动器，直接在仓库根目录执行 Python 模块。
pyproject 要求 Python >=3.10；本次独立验证环境实际为 Windows Python 3.14.3，安装本地 `.[dev]`，`pip check` 返回 No broken requirements found。
依赖无锁定，未来解析不保证与本次一致；GPU 部分需要单独兼容的 torch/numpy/Pillow/mmengine/Open-CD 及工具、权重、数据，不应装入或修改其他人的环境。
自定义 issue_agent/research_agent 位于仓库根目录，不包含在当前 setuptools 的 minisweagent wheel 中，运行须保留完整检出并从仓库根目录启动。
本机无可用 WSL，未执行 Linux 实机测试；未执行模型请求、GPU 训练或论文复现验收。现有离线结果不能替代这些验收。

## 验证证据

测试命令（独立环境；源码根及 src 加入 PYTHONPATH）：

```text
python -X utf8 -m pytest -q tests/test_issue_contracts.py tests/test_research_discovery.py tests/test_research_workspace.py tests/test_single_paper.py tests/test_source_report.py tests/test_official_protocol.py tests/test_training_gate.py tests/test_delivery_reuse.py tests/test_paper_harness.py
```

结果：`41 passed in 18.08s`。
`python -X utf8 -B -m research_agent --help` 成功；源码/解释器环境变量覆盖断言成功；git check-ignore 验证运行记录、本机配置和 .env.production 均已忽略；git diff --check 成功。
最初系统 Python 缺 pytest；独立环境安装尚未完成时首次收集缺 minisweagent，随后加入源码路径执行通过。未宣称上游全量测试通过。
独立验证日志、完整脱敏扫描 JSON 和安装版本列表位于当前 Codex 工作目录，不上传运行产物。

## Linux 配置方式（仅供后续操作，本次未执行）

在完整检出根目录、自己的隔离环境中安装 `python -m pip install -e '.[dev]'`。
复制 `issue_agent/project_config.example.json` 为 `project_config.json`，修改为自己的 Linux 绝对源码和验证 Python 路径；或设置 `OPENCD_SOURCE_ROOT`、`OPENCD_VERIFY_PYTHON`。
复制 `research_agent/workspace_config.example.json` 为 `workspace_config.local.json`，修改三类互不嵌套根目录、experiment 入口、运行时、数据集路径。模型密钥通过环境变量或被忽略的本机 .env 配置。
执行 `python -X utf8 -B -m research_agent --help` 检查入口。不要复制本机 Windows local JSON 到 Linux 后原样运行。

## 创建空私有仓库后的上传命令（本次未执行）

GitHub 创建 Private 空仓库，不初始化 README、许可证或 gitignore。
在 PowerShell 执行以下命令，输入你刚创建的仓库 HTTPS URL；保留官方 origin。若 private 已存在，先核对 `git remote get-url private`，不要盲目覆盖。

```powershell
Set-Location -LiteralPath 'D:\大二\mini-SWE-agent\mini-swe-agent'
$privateRepoUrl = Read-Host '粘贴新建私有仓库的 HTTPS URL'
git remote add private $privateRepoUrl
git remote -v
git push --atomic private feature/fdc-feasibility:feature/fdc-feasibility baseline/fdc-screening:baseline/fdc-screening
```

只上传这两个分支及其完整祖先；不使用 --all、--mirror、--tags 或 --force，不向 origin 推送。不上传 main，避免触发 main 的上游部署工作流；原有 CI 也不能作为本次新分支的自动验收保证。
上传后在 GitHub 将默认分支核对为 feature/fdc-feasibility。后续仍显式 `git push private feature/fdc-feasibility`，避免误向官方远程推送。
