# Recheck CLI 与环境变量参考

> **语言**：简体中文（本文件） | [English](CLI_REFERENCE.md) | [中文 README](../README.zh-CN.md) | [使用手册](USER_GUIDE.zh-CN.md) | [架构说明](ARCHITECTURE.zh-CN.md)

本文件中的每条命令、参数、模块入口、环境变量与退出码均已对照仓库中的 `argparse` 定义与源码核实。以下命令均假设当前目录为 `recheck` 仓库根目录，并使用 `uv run --offline ...` 在冻结的本地环境中执行。

## 1. `recheck` CLI（`recheck.cli`）

### 1.1 全局

```bash
recheck --version
```

输出 `recheck <version>`（本发布候选为 `0.1.0`），退出码 `0`。

### 1.2 `recheck doctor`

纯离线诊断：检查固定的兄弟仓库、本地工具、容器、harness CLI、加速器与模型提供商环境配置。不发起任何网络或云端调用（`network_calls_made` 恒为 `0`）。

```bash
recheck doctor [--json | --format human|json] [--workspace-root PATH]
               [--verifiers-dir PATH] [--sure-dir PATH] [--dagmem-dir PATH]
```

| 参数 | 含义 |
|---|---|
| `--json` | 输出机器可读 JSON（等价于 `--format json`）。 |
| `--format {human,json}` | 输出格式，默认人类可读文本。 |
| `--workspace-root PATH` | 包含可选兄弟仓库 `verifiers`、`SURE`、`dagmem` 的父目录。 |
| `--verifiers-dir PATH` | 显式指定 `verifiers` 仓库路径（覆盖工作区查找）。 |
| `--sure-dir PATH` | 显式指定 `SURE` 仓库路径。 |
| `--dagmem-dir PATH` | 显式指定 `dagmem` 仓库路径。 |

退出码：`overall_status` 为 `ok` 或 `ok_isolated` 时返回 `0`；任一固定仓库为 `mismatch` 时返回 `1`。JSON 输出包含 `overall_status`、`network_calls_made`、`repositories`、`tools`、`harnesses`、`containers`、`model_capabilities` 与 `exit_code`。

### 1.3 `recheck schema export`

确定性地写出冻结的 Draft 2020-12 JSON Schema，并打印 `{filename: sha256}` 摘要映射。

```bash
recheck schema export [--out-dir DIR]
```

不指定 `--out-dir` 时写入包内 schema 目录（`src/recheck/protocol/schemas/`）。退出码 `0`。

### 1.4 `recheck validate`

按冻结的 v1.0.0 核心协议模型校验一个 JSON 文件，成功时输出规范 JSON。

```bash
recheck validate MODEL FILE
```

`MODEL` 可选值：`ClaimRevision`、`Decision`、`Event`、`Evidence`、`Handoff`、`Receipt`、`RunManifest`。

退出码：`0` 合法（输出规范 JSON）；`1` 文件读取/JSON/校验错误（输出 `{"ok": false, ...}`）；`2` 命令行参数错误。

### 1.5 `recheck demo`

运行 P7.1 干净目录离线复现演示（四条核心流程），在 `--out-dir` 中写出 `sanitized_example.json` 与 `repro_summary.json`。

```bash
recheck demo --out-dir DIR
```

`ok` 为真时退出码 `0`，否则 `1`。

### 1.6 `recheck viz`

生成单文件、完全离线的交互式叙事 HTML 报告（等价于 `python -m recheck.delivery.viz`）。页面采用单列叙事结构，依次展示两个具体任务示例、跨框架接续回放、开源模型四臂消融、单步 RL 链路诊断，以及底部可折叠技术附录（内含 ARIA 标签页）；未提供证据目录时，任务与接续回放通过临时目录运行离线演示而始终可用，消融、deepseek-flash、记忆消融与 RL 数据集显示带准确命令的空状态说明。

```bash
recheck viz --out PATH [--evidence-dir DIR] [--demo-json PATH]
            [--p41-dir DIR] [--p52-dir DIR] [--p62-dir DIR]
            [--ablation-dir DIR] [--lang {en,zh}] [--title TEXT]
```

| 参数 | 含义 |
|---|---|
| `--out PATH` | 必需的独立 HTML 报告输出路径。 |
| `--evidence-dir DIR` | 证据根目录；自动发现 `P7.1/02/sanitized_example.json`（或 `P7.1/01`）、`P5.2/02`、`P4.1/02`、`P6.2/01` 与 `ablation_qwen7b_4arm`（`summary.json` + `episodes.jsonl`）。 |
| `--demo-json PATH` | 任务回放显式指定的 `sanitized_example.json`（覆盖自动发现；若不存在则在临时目录运行 `run_repro_demo`）。 |
| `--p41-dir DIR` | 覆盖包含 `results.json` 的 P4.1 目录。 |
| `--p52-dir DIR` | 覆盖 P5.2 目录（`results.json`、`arm_metrics.csv`、`paired_comparisons.csv`、`episodes.jsonl`、`auxiliary_episodes.jsonl`；适用于任意自定义 `experiments.runner` / `p52_analysis` 输出目录）。 |
| `--p62-dir DIR` | 覆盖 P6.2 目录（`results.json`、`blind_comparison.json`、`train_step_report.json`、`eval_base_episodes.jsonl`、`eval_step1_episodes.jsonl`；适用于任意自定义 `training.rl_loop` 输出目录）。 |
| `--ablation-dir DIR` | 显式指定开源模型四臂消融目录（包含 `summary.json` 与 `episodes.jsonl`）。未指定且传入 `--evidence-dir` 时，自动发现 `<evidence_dir>/ablation_qwen7b_4arm`。 |
| `--lang {en,zh}` | 初始显示语言（默认 `en`）；HTML 页面同时提供实时语言切换。 |
| `--title TEXT` | 自定义 HTML `<title>` 与页头标题。 |

内嵌 JSON 数据先经 `sanitize_obj` 脱敏再做脚本转义（`</`、`<`、`U+2028`、`U+2029`），从数学上杜绝 script 标签逃逸；所有 DOM 节点均通过 `createElement`/`textContent` 构建（不使用 `innerHTML`），HTML 中零外部脚本、样式、字体或 URL。四臂消融以紧凑的按题分组形式嵌入（48 题 × 4 臂 = 192 条轨迹，不含原始模型回复文本）。生成后使用 `run_leak_scan` 扫描；若 `leak_count != 0` 则失败关闭（退出码 `1`）。相同输入重复运行字节级完全一致。标准输出为紧凑脱敏 JSON 摘要（`ok`、`views_available`、`sha256`、`size_bytes`、`leak_count`、`default_lang`；绝不输出原始输出路径）。RL 诊断始终通过 `_recompute_p62_episode_pass_stats` 按 `outcome.perfect` 重算真实 P6.2 `strict_pass_rate`（`0/350 -> 0/350`），绝不使用历史别名字段。

退出码：`0` HTML 写出且泄漏扫描通过；`1` 泄漏扫描失败或生成错误（输出脱敏 JSON 错误）；`2` 非法 CLI 参数。

### 1.7 `recheck control`

基于 SQLite WAL `Ledger` + `ObjectStore` 的接管控制面。所有子命令都必须提供公共作用域参数 `--root DIR --experiment ID --branch ID --episode ID`，并接受 `--no-realtime-inject`（配置不支持实时注入的模拟 harness）。

```bash
recheck control init     --root DIR --experiment ID --branch ID --episode ID \
  --actor ACTOR --harness {claude,codex,pi} --goal TEXT --budget N \
  [--files-json JSON] [--identity-json JSON] [--no-realtime-inject]

recheck control pause    ... --actor ACTOR --idempotency-key KEY [--reason TEXT]
recheck control inspect  ... [--actor ACTOR] [--idempotency-key KEY]
recheck control inject   ... --actor ACTOR --idempotency-key KEY \
  --message-id ID --message TEXT [--target-actor ACTOR]
recheck control review   ... --actor ACTOR --idempotency-key KEY \
  [--reviewer NAME] [--cursor N]
recheck control takeover ... --actor ACTOR --target-actor ACTOR \
  --target-harness {claude,codex,pi} --idempotency-key KEY [--reason TEXT]
recheck control resume   ... --actor ACTOR --harness {claude,codex,pi} \
  --idempotency-key KEY [--identity-json JSON] [--task-data-hash H]
  [--task-config-hash H] [--grading-policy-version V]
  [--tool-versions-json JSON] [--run-identity TEXT]
recheck control fork     ... --actor ACTOR --new-branch BRANCH --cursor N \
  --idempotency-key KEY [--new-actor ACTOR] [--harness {claude,codex,pi}]
```

| 子命令 | 主要参数 |
|---|---|
| `init` | `--actor`、`--harness`（`claude`/`codex`/`pi`）、`--goal`、`--budget`、`--files-json`（相对路径到文件内容的 JSON 对象）、`--identity-json`（`RunIdentity` 预条件 JSON 对象）。 |
| `pause` | `--actor`、`--idempotency-key`、`--reason`。推进 epoch、撤销租约、取消未提交的工作区草稿。 |
| `inspect` | `--actor`（默认 `control:inspect`）、`--idempotency-key`。只读权威状态视图。 |
| `inject` | `--actor`、`--idempotency-key`、`--message-id`、`--message`、`--target-actor`。暂停期间失败关闭；恢复后实时注入生效并按 `message_id` 去重。 |
| `review` | `--actor`、`--idempotency-key`、`--reviewer`、`--cursor`。只读审阅会话；拒绝写入且不抢占租约。 |
| `takeover` | `--actor`、`--target-actor`、`--target-harness`、`--idempotency-key`、`--reason`。epoch +1、模式合法的 `Handoff`、经验证的快照/差异、保留预算。 |
| `resume` | `--actor`、`--harness`、`--idempotency-key`、`--identity-json`、`--task-data-hash`、`--task-config-hash`、`--grading-policy-version`、`--tool-versions-json`、`--run-identity`。严格身份预检。 |
| `fork` | `--actor`、`--new-branch`、`--cursor`、`--idempotency-key`、`--new-actor`、`--harness`。隔离分支继承预算、重试次数与任务状态。 |

退出码：`0` 命令生效或 inspect 成功；`1` 控制回执 `status != "applied"`；`2` `ProtocolError`、OS、取值或 JSON 解析错误（输出 JSON 错误对象）。

## 2. Python 模块入口

### 2.1 `python -m recheck.delivery.repro_demo`

```bash
python -m recheck.delivery.repro_demo --out-dir DIR
```

与 `recheck demo` 相同的四条核心流程。输出公开 JSON 结果；`ok` 时退出码 `0`，否则 `1`。

### 2.2 `python -m recheck.delivery.viz`

```bash
python -m recheck.delivery.viz --out PATH [--evidence-dir DIR] [--demo-json PATH] \
  [--p41-dir DIR] [--p52-dir DIR] [--p62-dir DIR] [--ablation-dir DIR] \
  [--lang {en,zh}] [--title TEXT]
```

等价于 `recheck viz`：参数、保证、紧凑 JSON 摘要与退出码完全一致。可导入辅助函数：`from recheck.delivery import generate_viz`。

### 2.3 `python -m recheck.delivery.package`

生成 P7.1 交付产物，或独立执行泄漏扫描。

```bash
python -m recheck.delivery.package package \
  --evidence-dir DIR --out-dir DIR \
  [--repo-dir DIR] [--oversight-events PATH] [--candidate-sha SHA] \
  [--non-strict] [--extra-scan PATH ...]

python -m recheck.delivery.package leak-scan \
  --scan-dir DIR --out PATH [--exclude NAME ...]
```

| 子命令 | 参数 |
|---|---|
| `package` | `--evidence-dir`（必需）、`--out-dir`（必需）、`--repo-dir`、`--oversight-events`、`--candidate-sha`、`--non-strict`（缺失指标/完整性/监督事件不报错）、`--extra-scan`（可重复，追加扫描文件）。写出 `run_manifest.json`、`results_table.{json,csv,md}`、`limitations_and_known_issues.md` 与 `leak_scan.json`。 |
| `leak-scan` | `--scan-dir`（必需）、`--out`（必需）、`--exclude NAME`（可重复；`SHA256SUMS` 总是排除）。打印简短 JSON 摘要。 |

只给 `--out-dir` 而不给子命令时默认按 `package` 处理。打包成功 / 泄漏扫描通过（`leak_count == 0`）时退出码 `0`，否则 `1`。

### 2.4 `python -m recheck.eval.frozen_suite`

运行 P5.1 冻结双域评测套件，在 `--out-dir` 写出 `frozen_manifest.json`、`split_summary.json`、`anticheat_results.json`、`cap_comparison.json` 与 `zero_denom_and_exceptions.json`。

```bash
python -m recheck.eval.frozen_suite --mode {public_test,formal_blind} --out-dir DIR
python -m recheck.eval.frozen_suite --formal-blind --out-dir DIR
```

| 参数 | 含义 |
|---|---|
| `--mode {public_test,formal_blind}` | 切分密钥模式。`public_test` 用于开发者验证；`formal_blind` 仅限评审方，只从 `RECHECK_GRADER_SPLIT_KEY_FILE` 读取密钥。 |
| `--formal-blind` | 等价于 `--mode formal_blind`；与 `--mode public_test` 冲突。 |
| `--out-dir DIR` | 必需的输出目录。 |

命令行不接受任何密钥字节。退出码：`0` 成功；`2` 抛出 `ProtocolError`（例如缺少正式密钥环境变量/文件时的 `RECHECK_E_MISSING_FORMAL_SPLIT_KEY`，绝不回退到测试密钥）。

### 2.5 `python -m recheck.harness.capabilities`

预检真实 `claude`、`codex`、`pi` CLI，报告能力、脱敏端点、鉴权状态与失败关闭错误码。

```bash
python -m recheck.harness.capabilities [--json]
```

退出码：`0` 全部 harness 正常（`all_ok` 为真）；`1` 至少一个被阻塞（输出 `BLOCKED <error_code>` 或 JSON 的 `errors`/`harnesses`）。

### 2.6 `python -m recheck.experiments.runner`

运行 P5.2 真实模型两阶段实验扫描，带硬停止预算保护与配对分析。

```bash
python -m recheck.experiments.runner --out-dir DIR --work-dir DIR \
  [--arms A,B,...] [--seeds 101,202,303] [--scenario-ids ID,...] \
  [--max-workers N] [--hard-stop-usd USD] [--estimate-per-call-usd USD] \
  [--timeout SEC] [--bootstrap-replicates N] [--bootstrap-seed N] \
  [--no-auxiliary] [--no-preflight] [--no-analysis] [--dry-run]
```

| 参数 | 默认值 / 含义 |
|---|---|
| `--out-dir`、`--work-dir` | 必需：输出目录与工作目录。 |
| `--arms` | 逗号分隔的实验臂；默认全部 5 个：`claude__no_memory`、`claude__flat_log`、`claude__dagmem`、`codex__dagmem`、`pi__dagmem`。 |
| `--seeds` | 逗号分隔随机种子；默认 `101,202,303`。 |
| `--scenario-ids` | 12 情景 dev 队列的逗号分隔子集。 |
| `--max-workers` | 默认 `6`。 |
| `--hard-stop-usd` | 硬停止预算（美元），默认 `45.0`；达到后不再发起调用。 |
| `--estimate-per-call-usd` | 运行前预算估算的单次调用成本，默认 `0.06`。 |
| `--timeout` | 单次 CLI 调用超时秒数，默认 `180.0`。 |
| `--bootstrap-replicates` | 分析用配对聚类 bootstrap 重复次数。 |
| `--bootstrap-seed` | bootstrap 随机种子。 |
| `--no-auxiliary` | 跳过 3 条辅助干预 episode。 |
| `--no-preflight` | 跳过真实 harness 预检。 |
| `--no-analysis` | 跳过扫描后的分析表生成。 |
| `--dry-run` | 选择队列/环境并打印预算估算，不发起模型调用。 |

真实运行需要已鉴权的 `claude`/`codex`/`pi` CLI 与模型端点；dagmem 臂要求 `RECHECK_DAGMEM_BIN` 的 SHA-256 与版本 `0.1.0` 匹配固定值。

### 2.7 `python -m recheck.experiments.p52_analysis`

从不可变轨迹文件离线重算 P5.2 实验臂指标、配对聚类 bootstrap 置信区间及全部 10 张确定性表。

```bash
python -m recheck.experiments.p52_analysis --recompute \
  --episodes PATH --auxiliary PATH --out-dir DIR \
  [--bootstrap-replicates N] [--bootstrap-seed N]
```

`--episodes`、`--auxiliary`（分别为 `episodes.jsonl` 与 `auxiliary_episodes.jsonl` 路径）以及 `--out-dir` 均为必需。`--recompute` 为文档约定的离线重算标志。退出码 `0`。

### 2.8 `python -m recheck.runners.offline`

对 Verifiers Trace 导出执行冷启动离线重评分（无需也不导入 `verifiers` 运行时、MCP 服务器或网络）。

```bash
python -m recheck.runners.offline \
  --export-dir DIR --private-store DIR [--output PATH]
```

退出码 `0`；打印 JSON 摘要，包含 `total`、`scorable`、`unscorable`、`rescoring_errors` 与 `verifiers_imported`。

### 2.9 `python -m recheck.training.p61_audit`

运行 P6.1 审计套件：训练栈锁定/配置校验、准入套件与血缘撤销传播。指定 `--out-dir` 时写出审计产物。

```bash
python -m recheck.training.p61_audit --out-dir DIR
```

打印 JSON 摘要（`all_gates_passed`、`admission_passed`、`admitted_groups`、`rejected_groups`、`lineage_passed`）。全部门禁通过时退出码 `0`，否则 `1`。

### 2.10 `python -m recheck.training.rl_loop`

P6.2 真实单步 RL 训练闭环与确定性贪心盲测评估。GPU 导入全部延迟加载；`--backend mock` 可在无 PyTorch 的离线环境中走通完整 CLI 路径。

```bash
python -m recheck.training.rl_loop train-step \
  --out-dir DIR [--backend {torch,mock}] [--model-id ID] [--model-path PATH] \
  [--device DEV] [--local-files-only] [--gpu-count N] \
  [--max-candidate-groups N] [--temperature F] [--max-seq-len N] \
  [--max-new-tokens N] [--max-turns-per-stage N] [--clip-eps F] \
  [--alignment-tolerance F] [--seed N] [--mock-checkpoint PATH]

python -m recheck.training.rl_loop eval-blind \
  --out-dir DIR [--checkpoint {base,step_1}] [--checkpoint-path PATH] \
  [--train-out-dir DIR] [--scenario-ids-file PATH] \
  [--backend {torch,mock}] [--model-id ID] [--model-path PATH] \
  [--device DEV] [--local-files-only] [--gpu-count N] \
  [--max-seq-len N] [--max-new-tokens N] [--max-turns-per-stage N] \
  [--seed N]
```

| 参数 / 行为 | 含义 |
|---|---|
| `train-step --out-dir` | 必需；写出 `train_step_report.json`、检查点与血缘产物。 |
| `--backend {torch,mock}` | 默认 `torch`；`mock` 仅单进程且可离线安全运行。 |
| `--gpu-count` | 记录在报告中的请求/分配 GPU 数量。 |
| `--max-candidate-groups` | 整组准入门禁扫描的候选训练组数。 |
| `--mock-checkpoint` | mock 检查点保存/加载位置。 |
| `eval-blind --out-dir` | 必需；写出 `episodes.jsonl`、`episodes/<scenario_id>.json`、`eval_blind_report.json`。 |
| `eval-blind --checkpoint` | `base`（默认）或 `step_1`；`step_1` 需要 `--train-out-dir` 或 `--checkpoint-path`。 |
| `--scenario-ids-file` | 非空且唯一的 scenario id JSON 列表，用于任意留出切片而无需正式密钥。 |
| `--train-out-dir` | 包含 `checkpoints/ckpt_p62_step1` 的训练输出目录。 |

真实多 GPU 运行请在命令前加上 `torchrun --nproc_per_node=4 --standalone` 并传入 `--local-files-only`。报告将 `strict_pass_rate`（按 `outcome.perfect` 计算的真实严格通过率；分母为 0 时为 `NA` 且 `value: null`）与 `mean_reward` 分开报告。成功退出码 `0`；参数冲突或运行时错误为非零。

## 3. 环境变量

| 变量 | 读取模块 | 用途与失败行为 |
|---|---|---|
| `RECHECK_GRADER_SPLIT_KEY_FILE` | `recheck.protocol.split` / `recheck.eval.frozen_suite` | 评审方持有的正式盲测密钥文件路径。`--mode formal_blind` / `--formal-blind` 必需；缺失/为空/非文件时抛出 `RECHECK_E_MISSING_FORMAL_SPLIT_KEY`，绝不回退到公开测试密钥。 |
| `RECHECK_DAGMEM_BIN` | `recheck.memory.dagmem_client`、`recheck.experiments.runner` | 锁定真实 `dagmem 0.1.0` 二进制路径（SHA-256 `d1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed`）。缺失时失败关闭（`RECHECK_E_DAGMEM_UNAVAILABLE` 或 runner 报错）；`@pytest.mark.dagmem` 测试失败而非跳过。 |
| `RECHECK_SURE_BIN` | `recheck.domains.software.sure_cli` | 锁定真实 `SURE 0.1.2` 二进制路径（SHA-256 `3c9306d1962f4a8f06c5caf8567ed1d3fd5c505b4edf1a1f0492c77e5b67c6f5`）。缺失时失败关闭（`RECHECK_E_SURE_UNAVAILABLE`）；`@pytest.mark.sure` 测试失败而非跳过。 |
| `RECHECK_VERIFIERS_WHEEL` | `tests/p*_evidence_runner.py` 证据脚本 | 锁定离线 Verifiers wheel `verifiers-0.5.2.dev29-py3-none-any.whl` 路径（SHA-256 `182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf`）。供全栈证据安装脚本使用；缺失时报错而不会下载。 |
| `RECHECK_WORKSPACE_ROOT` | `recheck.doctor` | 未提供 `--workspace-root` 时可选兄弟仓库的默认父目录。 |
| `RECHECK_VERIFIERS_DIR` | `recheck.doctor` | 覆盖 `verifiers` 仓库路径。 |
| `RECHECK_SURE_DIR` | `recheck.doctor` | 覆盖 `SURE` 仓库路径。 |
| `RECHECK_DAGMEM_DIR` | `recheck.doctor` | 覆盖 `dagmem` 仓库路径。 |
| `RECHECK_DAGMEM_REPO` | `recheck.memory.dagmem_client` | 可选仓库路径覆盖（用于定位元数据）。 |
| `RECHECK_SURE_REPO` | `recheck.domains.software.sure_cli` | 可选仓库路径覆盖（用于定位元数据）。 |
| `RECHECK_GATEWAY_URL` | `recheck.harness.gateway_client`、`recheck.experiments.gateway_client` | 受控实验期间注入 harness/求解器子进程环境的内部回环网关 URL，非用户配置项。 |
| `RECHECK_GATEWAY_TOKEN` | 网关客户端 | 注入子进程环境的内部签名/不透明网关令牌，切勿记录或持久化。 |
| `RECHECK_GATEWAY_IDENTITY_FILE` | `recheck.harness.gateway_client` | 独立网关客户端可选的身份文件路径覆盖。 |
| `WORLD_SIZE`、`RANK`、`LOCAL_RANK` | `recheck.training.rl_loop` | 标准 `torchrun` 分布式变量；默认 `1`/`0`/rank。 |
| `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`GEMINI_API_KEY`、`OPENROUTER_API_KEY`、`PRIME_API_KEY` | `recheck.doctor`（仅检测是否存在） | 在 `model_capabilities.provider_env_configured` 中以布尔值报告；`doctor` 从不调用任何提供商，也不打印密钥值。 |

## 4. 退出码汇总

| 命令 | `0` | `1` | `2` |
|---|---|---|---|
| `recheck doctor` | `ok` / `ok_isolated` | 固定仓库不匹配 | 参数错误 |
| `recheck validate` | 模型合法 | 文件/JSON/校验错误 | 参数错误 |
| `recheck demo` / `repro_demo` | `ok` | 演示失败 | 参数错误 |
| `recheck viz` / `delivery.viz` | HTML 写出且 `leak_count == 0` | 泄漏扫描失败 / 生成错误 | 参数错误 |
| `recheck control ...` | 生效 / inspect 成功 | 回执状态不是 `applied` | `ProtocolError` / OS / 取值 / JSON 错误 |
| `delivery.package package` | 打包成功 | 泄漏扫描失败 / ok 为假 | 参数错误 |
| `delivery.package leak-scan` | `leak_count == 0` | 发现命中 | 参数错误 |
| `eval.frozen_suite` | 套件完成 | — | `ProtocolError`（如缺少正式密钥） |
| `harness.capabilities` | 全部 harness 正常 | 至少一个被阻塞 | 参数错误 |
| `training.p61_audit` | `all_gates_passed` | 门禁失败 | 参数错误 |
| `runners.offline` | 重评分完成 | — | 参数错误 |
| `experiments.p52_analysis` | 表格已生成 | — | 参数错误 |
| `training.rl_loop` | 命令成功 | 运行时/门禁失败 | CLI 冲突 / 参数错误 |
