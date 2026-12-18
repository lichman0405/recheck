# Recheck 使用手册

> **语言**：简体中文（本文件） | [English](USER_GUIDE.md) | [中文 README](../README.zh-CN.md) | [架构说明](ARCHITECTURE.zh-CN.md) | [CLI 参考](CLI_REFERENCE.zh-CN.md) | [示例](../examples/README.md)

本手册面向新同事与外部使用者，按任务场景组织，命令均可直接复制运行。除特别说明外，均假设当前目录为 `recheck` 仓库根目录。

## 0. 什么可以分享，什么绝不能分享

**可以分享：** `recheck/` 仓库本身（源码、测试、文档、示例、`uv.lock`、冻结 schema 与公开证据摘要）。核心离线安装只依赖 `pydantic`、`jsonschema`、`pytest`。

**绝不能分享：**

- 任何外部 `.env` 文件或含提供商密钥的 shell 历史（`OPENAI_API_KEY`、`ANTHROPIC_API_KEY` 等）以及网关令牌 `RECHECK_GATEWAY_TOKEN`；
- 正式盲测切分密钥或 `RECHECK_GRADER_SPLIT_KEY_FILE` 指向的文件——它只属于独立评审方；
- 原始本地用户名、用户主目录绝对路径（带 home 目录前缀的路径）、IPv4 地址、主机名（统一使用 `[HOME]`、`[USER]`、`[TMP]`、`[REDACTED]`、`work-server`、`gpu-baremetal-8x3090`）或私钥；
- 历史证据目录 `evidence/P0.1/`–`evidence/P6.2/`、`evidence/P7.1/01/` 以及 `reviews/` 下的任何文件。

打包或发送任何文件前，请先运行：

```bash
uv run --offline python -m recheck.delivery.package leak-scan \
  --scan-dir <directory> --out <directory>/leak_scan.json
```

必须得到 `"leak_count": 0, "passed": true`。

## 场景 1 — 首次安装、doctor、demo 与产物解读

```bash
# 离线冻结安装（Python 3.12，无网络）
uv sync --frozen --offline --python 3.12

# 仅本地诊断
uv run --offline recheck doctor --json

# 离线端到端演示（在 --out-dir 写出两个 JSON 文件）
uv run --offline recheck demo --out-dir "${TMPDIR:-/tmp}/recheck-demo"

# 可选：运行三个核心离线示例
uv run --offline python examples/01_custom_materials_scenario.py --json
uv run --offline python examples/02_evaluate_custom_solver.py --json
uv run --offline python examples/03_ledger_graph_and_handoff.py --json

# 可选：生成独立离线交互式 HTML 可视化（视图 A 演示）
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"
```

输出目录中应重点查看：

- `repro_summary.json`：包含 `ok`、`deterministic_digest`、`flows`（四条流程摘要：`offline_materials_two_stage_abc`、`deterministic_event_replay`、`evidence_revision_and_dependency_recheck`、`multi_harness_control_handoff`），以及 `sanitized_example_sha256` / `repro_summary_sha256` 等元数据。
- `sanitized_example.json`：脱敏后的可重放轨迹包，包含材料第一阶段视图/封存/第二阶段查询/提交/评分、账本事件语义、依赖图游标摘要、控制面命令与 inspect 快照、可移植交接包（使用 `[VERIFIED_OBJECT_REF]`、`[REDACTED_ID]`、`[TIMESTAMP]` 占位）以及 harness 能力矩阵。不包含任何原始本地路径或密钥。

在没有兄弟仓库 `verifiers`/`SURE`/`dagmem` 的干净克隆中，`recheck doctor --json` 应显示 `"overall_status": "ok_isolated"` 且 `"network_calls_made": 0`。

## 场景 2 — 在 1,800 情景冻结套件上评估你自己的模型或策略

冻结双域数据池共有 1,800 个情景（900 材料 + 900 软件，分布在 900 个原子组中）。切分由 `recheck-split-v1` 按 60/20/20 生成。

### 2.1 运行内置套件

开发者使用公开测试密钥验证：

```bash
uv run --offline python -m recheck.eval.frozen_suite \
  --mode public_test --out-dir "${TMPDIR:-/tmp}/recheck-frozen-public"
```

独立评审方运行正式盲测（密钥只从环境变量读取；缺失时以 `RECHECK_E_MISSING_FORMAL_SPLIT_KEY` 失败关闭）：

```bash
RECHECK_GRADER_SPLIT_KEY_FILE=<reviewer-key-file> \
  uv run --offline python -m recheck.eval.frozen_suite \
  --mode formal_blind --out-dir "${TMPDIR:-/tmp}/recheck-frozen-formal"
```

`--out-dir` 中会写出 `frozen_manifest.json`、`split_summary.json`、`anticheat_results.json`、`cap_comparison.json`、`zero_denom_and_exceptions.json`。命令行同时打印可读摘要，包含切分计数、跨切分校验、预算不变量与策略判据。

### 2.2 接入你自己的策略

策略接收一个 `FrozenScenario` 并返回 `EpisodeOutcome`，也可以直接对自己的提交调用 grader。最小可运行代码：

```python
import json
from fractions import Fraction
from recheck.eval import compute_metrics, get_frozen_scenarios, run_policy

pool = {s.scenario_id: s for s in get_frozen_scenarios()}
slice_ids = [
    "materials_base_0000", "materials_base_0001",
    "software_base_0000", "software_base_0001",
]
outcomes = [run_policy(pool[sid], "golden_control") for sid in slice_ids]

metrics = compute_metrics(outcomes)
valid = [o for o in outcomes if o.status == "ok" and not o.excluded_from_model_error]
strict_pass_rate = (sum(1 for o in valid if o.perfect) / len(valid)) if valid else None
print(json.dumps({
    "mean_reward": metrics["episode_reward"]["value"],
    "strict_pass_rate": strict_pass_rate,
    "false_accept_rate": metrics["false_accept_rate"]["value"],
    "unnecessary_change_rate": metrics["unnecessary_change_rate"]["value"],
    "recheck_precision": metrics["recheck_precision"]["value"],
    "recheck_recall": metrics["recheck_recall"]["value"],
    "decidable_coverage": metrics["decidable_coverage"]["value"],
    "exception_rate": metrics["exception_rate"]["value"],
}, indent=2))
```

可直接用于对照的内置策略（`recheck.eval.POLICIES`）：`golden_control`、`always_defer`、`copy_stage1`、`query_all`、`forged_ref`、`wrong_evidence_version`。参见
[examples/02_evaluate_custom_solver.py](../examples/02_evaluate_custom_solver.py)，其中演示了两个自定义求解器封装以及 `strict_pass_rate` 与 `mean_reward` 的并列对比。

### 2.3 每个指标的含义

| 指标 | 定义 |
|---|---|
| `mean_reward`（`episode_reward`） | 在所有有效且未排除的 episode 上，取 `mean(封顶 stage1 分数, 封顶 stage2 分数)` 的平均值。它是部分得分，可能受 false-accept 封顶（默认 `0.25`）影响，**不是通过率**。 |
| `strict_pass_rate` | 在所有有效且未排除的 episode 中 `outcome.perfect == True`（两阶段所有 claim 均得 1 分）的比例。由 outcome 计算（如 `rl_loop._p62_summary_metric_block`；分母为 0 时为 `None`/`NA`），**与 `mean_reward` 有本质区别**。 |
| `false_accept_rate` | 提交结论为 `accept` 但金标准不是 accept，或证据错误/未获取的 claim 数，除以金标准非 accept 或出现此类无依据 accept 的 claim 数。 |
| `unnecessary_change_rate` | 金标准未受影响的 claim 中，两阶段金标准未翻转但提交结论发生变化的比例。 |
| `recheck_precision` | `sum(|model_recheck ∩ gold_recheck|) / sum(|model_recheck|)`；只依据真实 Stage-2 网关回执推导，从不信任自报集合。 |
| `recheck_recall` | `sum(|model_recheck ∩ gold_recheck|) / sum(|gold_recheck|)`。 |
| `decidable_coverage` | 金标准可判定（accept/reject）的 claim 中提交了非 `defer` 结论的比例。 |
| `exception_rate` | 被排除出模型错误统计（`excluded_from_model_error`）的 episode 占全部已评估 episode 的比例。checker/基础设施异常进入 `anomaly_queue` 并从模型准确率分母中排除；模型自身错误保留在分母中。 |

每个结构化指标都包含 `value`、`display`、`numerator`、`denominator`、`is_na` 与 `formula`。分母为 0 时结果为 `value = None`、`display = "NA"`、`is_na = True`——绝不会是 `0.0` 或抛出除零异常。

## 场景 3 — 编写自定义两阶段材料或软件场景并离线评分

以 [examples/01_custom_materials_scenario.py](../examples/01_custom_materials_scenario.py) 为模板。它构造了混合 MPa/kPa 单位与显式误差界的原始场景，然后：

```bash
uv run --offline python examples/01_custom_materials_scenario.py --json
```

脚本内部核心流程：

1. 构造符合 `materials_raw_v1` 的原始字典（`scenario_id`、任意允许单位的 5 MPa 阈值、`tool_budget == 2`、三个 claim、`initial_reports`、`revision`）。
2. `scenario = MaterialsScenario.from_raw(raw)`；`env = MaterialsEnvironment(scenario)`；第一阶段只能查看 `env.stage1_view()`。
3. 生成 Stage-1 提交并调用 `seal = env.seal_stage1(submission)`；随后 `notification = env.release_stage2(seal)`。
4. 打开受控工具网关 `gateway = env.open_tool_gateway(notification)`，查询被撤销的仪器；回执不可变且受预算约束。
5. 用 `MaterialsGrader(scenario).grade_episode(stage1_submission, stage2_submission, gateway.receipts)` 离线评分。grader 使用精确 `fractions.Fraction` 算术（先判定再舍入）。

软件任务可参考冻结套件中的软件情景与评分适配器（`recheck.eval.get_frozen_scenarios`、`run_policy`、`recheck.eval.grading.grade_software_episode`），完整用法见
[examples/02_evaluate_custom_solver.py](../examples/02_evaluate_custom_solver.py)。软件 grader 只信任 `SoftwareCheckGateway` 产生的固定检查回执，校验 SURE `JsonReport` v3，评估修复契约，并在项目指纹变化后规划细粒度复用。

## 场景 4 — 运行真实 CLI 智能体实验与离线重算

真实实验会调用 `claude`、`codex` 或 `pi` CLI，因此需要已鉴权的 CLI 与模型端点；dagmem 实验臂还需要将 `RECHECK_DAGMEM_BIN` 指向锁定的真实 `dagmem 0.1.0` 二进制。

```bash
# 1. 能力预检（端点脱敏；被阻塞时退出码非 0）
uv run --offline python -m recheck.harness.capabilities --json

# 2. 干跑：只选择队列并估算预算，不发起任何模型调用
RECHECK_DAGMEM_BIN=<dagmem-binary> uv run --offline python -m recheck.experiments.runner \
  --out-dir "${TMPDIR:-/tmp}/exp-out" --work-dir "${TMPDIR:-/tmp}/exp-work" \
  --dry-run --hard-stop-usd 45 --estimate-per-call-usd 0.06

# 3. 带硬停止预算保护的真实扫描
RECHECK_DAGMEM_BIN=<dagmem-binary> uv run --offline python -m recheck.experiments.runner \
  --out-dir "${TMPDIR:-/tmp}/exp-out" --work-dir "${TMPDIR:-/tmp}/exp-work" \
  --arms claude__no_memory,claude__flat_log,claude__dagmem,codex__dagmem,pi__dagmem \
  --seeds 101,202,303 --max-workers 6 \
  --hard-stop-usd 45 --estimate-per-call-usd 0.06 --timeout 180

# 4. 对不可变轨迹执行离线确定性重算（生成 10 张表）
uv run --offline python -m recheck.experiments.p52_analysis --recompute \
  --episodes "${TMPDIR:-/tmp}/exp-out/episodes.jsonl" \
  --auxiliary "${TMPDIR:-/tmp}/exp-out/auxiliary_episodes.jsonl" \
  --out-dir "${TMPDIR:-/tmp}/p52-reanalysis" \
  --bootstrap-replicates 2000 --bootstrap-seed 20261216
```

安全提示：

- `--hard-stop-usd`（默认 `45.0`）由 `BudgetGuard` 原子执行：累计记账支出达到上限后不再发起任何模型调用，扫描结果会记录 `hard_stop_triggered` / `hard_stop_reason`。
- `--dry-run` 打印所选队列摘要、主/辅助 episode 数量与运行前成本估算，不调用模型。
- `p52_analysis` 写出 `arm_metrics.{csv,json}`、`paired_comparisons.{csv,json}`、`seed_breakdown.csv`、`domain_breakdown.{csv,json}`、`auxiliary_scores.{csv,json}` 与 `failure_analysis.json`。
- 真实 harness 轨迹会做脱敏（密钥、路径、端点），可重放示例可离线重新评分。

## 场景 5 — 使用接管控制面

### 5.1 CLI 完整顺序

```bash
export ROOT="${TMPDIR:-/tmp}/recheck-control-demo"
recheck control init --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor executor-claude --harness claude --goal "Example takeover" --budget 5 \
  --files-json '{"notes.md":"initial notes\n"}'
recheck control pause --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --idempotency-key pause-1 --reason "operator inspection"
recheck control inspect --root "$ROOT" --experiment exp-demo --branch main --episode ep-1
# 暂停期间注入失败关闭（退出码 1，RECHECK_E_CONTROL_INVALID_STATE）
recheck control inject --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --idempotency-key inject-paused --message-id m1 --message "paused"
recheck control resume --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor executor-claude --harness claude --idempotency-key resume-1
recheck control inject --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --idempotency-key inject-1 --message-id m2 --message "recheck A and B"
recheck control review --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --idempotency-key review-1 --reviewer reviewer
recheck control takeover --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --target-actor executor-codex --target-harness codex \
  --idempotency-key takeover-1 --reason "handoff to codex"
recheck control pause --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --idempotency-key pause-2 --reason "successor identity preflight"
recheck control resume --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor executor-codex --harness codex --idempotency-key resume-codex
CURSOR=$(recheck control inspect --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["event_cursor"])')
recheck control fork --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --new-branch fork-pi --cursor "$CURSOR" --idempotency-key fork-1 \
  --new-actor executor-pi --harness pi
```

说明：`init` 自动授予首个租约。`takeover` 后目标 actor 持有租约；先 `pause` 再以该 actor `resume` 会执行严格身份预检（若初始化时显式提供了身份，需传入匹配的 `--identity-json` 或哈希参数）。`fork --cursor` 必须使用 `inspect` 返回的有效事件游标。每条命令都会输出规范的 JSON 回执/视图。

### 5.2 Python API

```python
from pathlib import Path
import tempfile
from recheck.control import ControlController, DeterministicHarnessRegistry
from recheck.core import DependencyGraph, Ledger, SourceScope
from recheck.protocol import ProtocolError

with tempfile.TemporaryDirectory() as tmp:
    # Ledger：预算 + 回执 + 视图重建
    ledger = Ledger(Path(tmp) / "ledger")
    scope = ("exp-demo", "main", "ep-1")
    lease = ledger.acquire_lease(*scope, "worker-a", ttl_seconds=600.0)
    token = lease.to_token()
    ledger.initialize_budget(token, amount=3, idempotency_key="budget-init", expected_version=0)
    ledger.record_receipt(
        token, idempotency_key="r1", tool_name="fetch_instrument_report",
        input_hash="sha256:" + "1" * 64, cost=1, expected_version=1,
        payload={"instrument_id": "inst_1", "version": "v1"},
    )
    assert ledger.online_state_view().digest == ledger.rebuild_state_view().digest
    ledger.close()

    # DependencyGraph：菱形撤销 -> 确认 -> 再次撤销
    g = DependencyGraph()
    axis = SourceScope(domain="materials", source_id="srcA", instrument_id="inst_1", is_complete=True)
    for node in ("R", "M1", "M2", "D"):
        g.add_node(node, kind="evidence" if node == "R" else "claim", scope=axis)
    for a, b in (("R", "M1"), ("R", "M2"), ("M1", "D"), ("M2", "D")):
        g.add_edge(a, b, "verified")
    g.revoke("R")
    g.confirm("D")
    g.revoke("R")
    assert g.get_node("D")["needs_recheck"] is True
    assert g.query_at(0) == DependencyGraph().snapshot()

    # ControlController：暂停、拒绝陈旧写入、inspect、fork
    with ControlController(Path(tmp) / "control", registry=DeterministicHarnessRegistry()) as c:
        s = c.initialize_scope(*scope, actor="executor-claude", harness="claude",
                               goal="demo", budget=5, workspace_files={"a.md": "x\n"})
        s.write_file("work/b.md", "y\n")
        s.commit_workspace("commit")
        c.pause(scope, actor="operator", idempotency_key="p1", reason="inspect")
        try:
            s.write_file("stale.md", "rejected")
        except ProtocolError as exc:
            assert exc.code.value == "RECHECK_E_EPOCH_STALE"
        view = c.inspect(scope, actor="operator")
        c.fork(scope, actor="operator", new_branch_id="fork-pi",
               cursor=view["event_cursor"], idempotency_key="f1",
               new_actor="executor-pi", harness="pi")
```

覆盖全部七条命令与陈旧写入断言的可运行完整版本见
[examples/03_ledger_graph_and_handoff.py](../examples/03_ledger_graph_and_handoff.py)。

## 场景 6 — 启用可选集成

干净核心安装刻意不包含可选产物；缺失时一律失败关闭。

### 真实 dagmem 0.1.0

```bash
export RECHECK_DAGMEM_BIN=<path-to-dagmem-binary>
RECHECK_DAGMEM_BIN="$RECHECK_DAGMEM_BIN" \
  uv run --offline pytest -m dagmem -ra
```

期望二进制 SHA-256：
`d1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed`，版本输出 `dagmem 0.1.0`。缺失时标记测试直接失败（`pytest.fail`），绝不跳过。

### 真实 SURE 0.1.2

```bash
export RECHECK_SURE_BIN=<path-to-sure-binary>
RECHECK_SURE_BIN="$RECHECK_SURE_BIN" \
  uv run --offline pytest -m sure -ra
```

期望二进制 SHA-256：
`3c9306d1962f4a8f06c5caf8567ed1d3fd5c505b4edf1a1f0492c77e5b67c6f5`，版本输出 `SURE 0.1.2`。缺失时失败关闭。

### 锁定 Verifiers wheel 0.5.2.dev29

```bash
uv venv --python 3.12 .venv-full
uv pip install --python .venv-full/bin/python --offline "$RECHECK_VERIFIERS_WHEEL" -e . pytest pytest-asyncio
.venv-full/bin/python -m pytest -m verifiers -ra
```

wheel 文件名 `verifiers-0.5.2.dev29-py3-none-any.whl`，SHA-256
`182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf`。
全栈验证：同时设置 `RECHECK_DAGMEM_BIN` 与 `RECHECK_SURE_BIN`，运行
`.venv-full/bin/python -m pytest -ra`（预期 0 failed、0 skipped）。

### 可选 GPU RL 闭环

```bash
# mock 后端（CPU/离线，验证 CLI 与链路）
uv run --offline python -m recheck.training.rl_loop eval-blind \
  --backend mock --checkpoint base --out-dir "${TMPDIR:-/tmp}/rl-mock" \
  --scenario-ids-file <ids.json>

# 真实 GPU 单步 + 贪心评估（需要 PyTorch CUDA 与本地权重）
torchrun --nproc_per_node=4 --standalone -m recheck.training.rl_loop train-step \
  --out-dir <dir> --backend torch --local-files-only --gpu-count 4
torchrun --nproc_per_node=4 --standalone -m recheck.training.rl_loop eval-blind \
  --out-dir <dir> --backend torch --local-files-only --checkpoint base --gpu-count 4
```

P6.2 单步闭环只证明链路可运行，不构成训练收益证明。核心测试套件从不需要 GPU 训练。

## 场景 7 — 交互式实验可视化（`recheck viz`）

`recheck viz`（或 `python -m recheck.delivery.viz`）生成单个完全离线的 HTML 文件，采用面向外部技术读者的单列叙事结构。文件内嵌全部 HTML、CSS、内联 SVG、JavaScript 与脱敏 JSON 数据，零外部脚本、样式、字体或网络 URL。

```bash
# 1. 独立模式：任务与接续回放来自离线演示；消融与附录数据集显示带准确命令的空状态
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"

# 2. 完整报告：自动发现 evidence/ablation_qwen7b_4arm 以及 P7.1/02、P5.2/02、P4.1/02、P6.2/01
uv run --offline recheck viz --evidence-dir <workspace>/evidence \
  --out "${TMPDIR:-/tmp}/recheck-viz-full.html" --lang zh

# 3. 显式指定消融目录或同事自定义输出目录
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz-custom.html" \
  --ablation-dir evidence/ablation_qwen7b_4arm \
  --p52-dir <experiments-or-p52-analysis-dir> \
  --p62-dir <training.rl_loop-out-dir> \
  --p41-dir <p41-evidence-dir> \
  --demo-json path/to/sanitized_example.json \
  --lang en --title "Custom Recheck Report"
```

参数速览：`--out PATH`（必需）、`--evidence-dir DIR`、`--demo-json PATH`、`--p41-dir DIR`、`--p52-dir DIR`、`--p62-dir DIR`、`--ablation-dir PATH`、`--lang {en,zh}`（默认 `en`）、`--title TEXT`。传入 `--evidence-dir` 且未指定 `--ablation-dir` 时，若 `<evidence_dir>/ablation_qwen7b_4arm` 下存在 `summary.json` 与 `episodes.jsonl` 则自动加载。

叙事报告内容：

- **1. 两个具体任务示例：** 交互式材料数轴（阈值 `5 MPa`、工具预算 `2`；A 改判 `accept → defer [5, 9]`，B 复核确认 `accept [8, 12] v2`，C 保持不变 `accept [6, 8] v1`；显示 Revise / Recheck & Confirm / Keep Unchanged 三类动作与预算消耗 `1 / 2`）以及 `software_var_0029` 软件依赖图（5 个 Rust 模块、4 项检查，第一阶段预算 4 / 第二阶段预算 1 / 总计 5；只有 `src/feature_0.rs` 与 `check:g0029:f0` 需要重跑，`f1 / f2 / ind` 复用第一阶段 SHA-256 回执），下方展示实测四臂结果卡片。
- **2. 跨框架接续与租约防写回放：** 15 步泳道图（`Claude Code → 控制面 → Codex → Pi`），支持 `上一步 / 下一步 / 播放` 与关键节点跳转，右侧实时状态卡显示 `Active Owner`、`Lease Epoch`、`Budget Remaining`、`Blocked Stale Writes`（`5/5 次拒绝，0 次成功`）、`Ledger Head` 与 `Active Step Detail`。
- **3. 受控消融：Verifiers + SURE + dagmem：** `Qwen/Qwen2.5-7B-Instruct` 48 题 × 4 臂消融（`bare`、`flat_log`、`dagmem`、`full_stack`；192 条轨迹；4 × RTX 3090；API 成本 `$0`；与公开/正式盲测 0 重叠；192/192 离线复评分一致），提供领域与指标切换、内联 SVG 横向条形图、随领域切换联动的 95% 配对聚类 Bootstrap 森林图、实测事实解读卡片、48 题单题四臂选择器，以及 `deepseek-flash` 12 情景 × 5 臂补充对照。
- **4. 单步 RL 链路诊断：** 首句声明仅验证链路可运行；给出 base 与 `step_1` 对比指标卡与 SVG 图（严格通过率 `0/350 → 0/350`、非零部分得分 `19/350 → 114/350`、平均奖励 `0.0081 → 0.1442`、不必要改判率 `15.4% → 66.7%`），以及 `software_base_0016` 单题剖析（base `0.00` → `step_1` `0.50`）。
- **5. 技术附录（`<details>`）：** 默认折叠，内含 ARIA 标签页：开源模型 192 条轨迹可搜索、可按领域过滤明细表；`deepseek-flash` 12 × 5 热力图与 180 条轨迹钻取表；60 情景确定性记忆消融；350 条 episode RL 浏览器与训练准入/谱系摘要核验表。

保证与提示：

- 页面提供实时 `EN / 中文` 语言切换与 `自动 / 浅色 / 深色` 主题切换（支持 `color-scheme`、`prefers-color-scheme` 与 `light-dark(...)`）。
- 附录标签页支持键盘导航（`ArrowLeft`、`ArrowRight`、`Home`、`End`）；非活动面板使用 `hidden="until-found"` 并通过 `beforematch` 同步。表格为带粘性表头的响应式滚动区域。
- 内嵌数据先脱敏再做脚本转义（`<`、`</`、`U+2028`、`U+2029`）；HTML 中不使用 `innerHTML`。生成后执行 `run_leak_scan`，若 `leak_count != 0` 则失败关闭。
- 标准输出为紧凑脱敏 JSON 摘要（`ok`、`views_available`、`sha256`、`size_bytes`、`leak_count`、`default_lang`），绝不输出原始输出路径；相同输入重复运行字节级一致。
- RL 诊断绝不把历史别名 P6.2 `strict_pass_rate` 字段当作严格通过率：始终通过 `_recompute_p62_episode_pass_stats` 从 `eval_base_episodes.jsonl` / `eval_step1_episodes.jsonl` 重算 `outcome.perfect` 统计。

## 场景 8 — 常见问题排查

| 现象 | 原因 / 处理 |
|---|---|
| `pytest -m dagmem` / `-m sure` 失败而非跳过 | 这是刻意的失败关闭行为。请将 `RECHECK_DAGMEM_BIN` / `RECHECK_SURE_BIN` 指向锁定二进制（SHA-256 与版本匹配），或使用 `-m "not verifiers and not dagmem and not sure"` 取消选择。预期 0 skipped。 |
| `frozen_suite --mode formal_blind` 报 `RECHECK_E_MISSING_FORMAL_SPLIT_KEY` | `RECHECK_GRADER_SPLIT_KEY_FILE` 未设置、为空或指向不存在的文件。正式密钥只由独立评审方提供，绝不回退到公开测试密钥；开发者请使用 `--mode public_test`。 |
| macOS 上回环 HTTP 网关测试失败或卡住 | macOS 受限沙箱可能阻止回环套接字绑定或临时目录访问。请在受限沙箱外运行测试，或在 Linux 主机（`work-server`）上运行全栈套件。核心离线测试不访问外网，且回环测试会绕过环境代理。 |
| `uv sync --frozen --offline` 报缓存缺失 | 离线同步要求 uv 缓存中已存在锁定 wheel（`pydantic`、`jsonschema`、`pytest` 等）。可先联网执行一次 `uv sync --frozen --python 3.12` 预热缓存，或提供已填充的缓存后再离线执行；不要通过修改 `uv.lock`/`pyproject.toml` 绕过。 |
| `recheck doctor` 显示 `"overall_status": "mismatch"` | 某个兄弟仓库（`verifiers`、`SURE`、`dagmem`）存在，但其 HEAD 或工作区清洁度不符合固定预期。请用 `--verifiers-dir`/`--sure-dir`/`--dagmem-dir` 指向干净的固定版本检出，或在没有这些仓库的目录运行（`ok_isolated`）。 |
| `recheck doctor` 显示 `ok_isolated` 但预期是 `ok` | 未发现兄弟仓库时 `doctor` 报告 `ok_isolated` 并返回退出码 `0`；只有三个兄弟仓库都处于固定提交时才为 `ok`。 |
| `harness.capabilities` 返回 `BLOCKED RECHECK_E_HARNESS_UNAVAILABLE` 或 `..._UNAUTHENTICATED` | 真实 `claude`/`codex`/`pi` CLI 未安装或未登录。核心离线流程与模拟 harness 不需要它们。 |
| 泄漏扫描在你的文档或输出中报告命中 | 将原始路径/用户名/IP/密钥替换为 `[HOME]`、`[USER]`、`[TMP]`、`[REDACTED]`、`work-server`、`gpu-baremetal-8x3090`；绝不包含正式密钥或 `.env` 内容。 |
| `recheck viz` 在独立模式下对消融或 RL 数据集显示空状态卡片 | 独立模式下属于预期：请传入 `--evidence-dir <workspace>/evidence`、`--ablation-dir <dir>` 或对应的 `--p52-dir` / `--p41-dir` / `--p62-dir` 覆盖目录；卡片会打印准确命令。 |
| `recheck viz` 因泄漏扫描失败而退出码 `1` | 数据字符串中含有未脱敏的密钥、原始路径、用户名、主机名或 IPv4 字面量。请清理或脱敏源产物；生成器失败关闭，绝不写出不安全报告。 |
| `pytest` 出现 skipped | 文档规定的核心命令 `pytest -m "not verifiers and not dagmem and not sure" -ra` 必须 `0 failed, 0 skipped`；可选标记被跳过通常意味着环境配置错误或标记用法陈旧——失败关闭测试在缺少产物时应失败而不是跳过。 |
