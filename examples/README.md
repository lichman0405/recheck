# Recheck Examples

> **Language**: English (this file) | [简体中文](#简体中文) | [Back to README](../README.md) | [User Guide](../docs/USER_GUIDE.md) | [CLI Reference](../docs/CLI_REFERENCE.md)

All three examples use **only the Python standard library + the core `recheck`
package**. They require no optional dependency (`verifiers`, `dagmem`, `SURE`,
`torch`), make zero network calls, and never print raw local paths or secrets.
Run them from the `recheck` repository root after the offline install:

```bash
uv sync --frozen --offline --python 3.12
uv run --offline python examples/01_custom_materials_scenario.py --json
uv run --offline python examples/02_evaluate_custom_solver.py --json
uv run --offline python examples/03_ledger_graph_and_handoff.py --json
```

| Script | What it demonstrates | Machine-readable schema |
|---|---|---|
| [01_custom_materials_scenario.py](01_custom_materials_scenario.py) | Custom two-stage materials scenario with mixed MPa/kPa units and explicit error bounds; strict `Stage1View`; Stage-1 sealing; Stage-2 revocation notification; controlled budgeted tool gateway with immutable receipt; `MaterialsGrader` exact grading (`reward_exact = "1/1"`). | `recheck.example.materials_custom.v1` |
| [02_evaluate_custom_solver.py](02_evaluate_custom_solver.py) | Two custom solver policies (`perfect_reference` → `golden_control`; `naive_partial_credit` → `copy_stage1`) on an 8-scenario slice of the frozen dual-domain pool (4 materials + 4 software); computes P5.1 metrics and shows `strict_pass_rate` separately from `mean_reward`; verifies deterministic offline re-evaluation consistency. | `recheck.example.custom_solver_eval.v1` |
| [03_ledger_graph_and_handoff.py](03_ledger_graph_and_handoff.py) | SQLite WAL `Ledger` budget/idempotent receipts/view rebuild; `DependencyGraph` diamond revoke/confirm/re-revoke and exact historical cursor replay; `ControlController` pause/inspect/rejected inject/resume/realtime inject/read-only review/takeover/stale-write rejection/fork with stale epoch fencing. Uses an auto-cleaned temporary directory. | `recheck.example.ledger_graph_handoff.v1` |

Each script exits `0` on success and prints a JSON summary (`--json` prints only
the JSON object). The default output prints a short human-readable summary
followed by the same JSON.

## Interactive Report (`recheck viz`)

The built-in visualizer is not a separate Python script: it is the `recheck viz`
CLI subcommand (also `python -m recheck.delivery.viz`). It writes one
self-contained offline HTML file with four interactive views (A: episode
replay, B: P5.2 five-arm attribution and heatmap drill-down, C: P4.1 memory
ablation, D: P6.2 single-step RL and 350-episode explorer). It uses only the
Python standard library + core `recheck`, makes zero network calls, embeds zero
external URLs/fonts/scripts, and fails closed on any leak-scan hit.

```bash
# Standalone: View A always works (embedded offline demo); B-D show empty states
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"

# Full report from auto-discovered evidence directories
uv run --offline recheck viz --evidence-dir <workspace>/evidence \
  --out "${TMPDIR:-/tmp}/recheck-viz-full.html" --lang zh

# Custom colleague experiment / analysis output directories
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz-custom.html" \
  --p52-dir <experiments-or-p52-analysis-dir> \
  --p62-dir <training.rl_loop-out-dir> --p41-dir <p41-evidence-dir>
```

See [docs/CLI_REFERENCE.md](../docs/CLI_REFERENCE.md) for every flag and
[docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) for the system overview.

---

## 简体中文

> **语言**：简体中文 | [English](#recheck-examples) | [返回中文 README](../README.zh-CN.md) | [中文使用手册](../docs/USER_GUIDE.zh-CN.md) | [中文 CLI 参考](../docs/CLI_REFERENCE.zh-CN.md)

三个示例均只依赖 **Python 标准库 + 核心 `recheck` 包**，不依赖任何可选组件（`verifiers`、`dagmem`、`SURE`、`torch`），不发起网络请求，也不会输出原始本地路径或密钥。在 `recheck` 仓库根目录完成离线安装后运行：

```bash
uv sync --frozen --offline --python 3.12
uv run --offline python examples/01_custom_materials_scenario.py --json
uv run --offline python examples/02_evaluate_custom_solver.py --json
uv run --offline python examples/03_ledger_graph_and_handoff.py --json
```

| 脚本 | 演示内容 | JSON 结构版本 |
|---|---|---|
| [01_custom_materials_scenario.py](01_custom_materials_scenario.py) | 自定义两阶段材料场景：混合 MPa/kPa 单位与显式误差界；严格公开的 `Stage1View`；Stage-1 封存；Stage-2 撤销通知；受控预算工具网关与不可变回执；`MaterialsGrader` 精确评分（`reward_exact = "1/1"`）。 | `recheck.example.materials_custom.v1` |
| [02_evaluate_custom_solver.py](02_evaluate_custom_solver.py) | 在冻结双域数据池的 8 情景切片（4 个材料 + 4 个软件）上接入两个自定义求解策略（`perfect_reference` 使用 `golden_control`；`naive_partial_credit` 使用 `copy_stage1`）；计算 P5.1 指标，明确区分 `strict_pass_rate` 与 `mean_reward`，并验证确定性离线重评一致性。 | `recheck.example.custom_solver_eval.v1` |
| [03_ledger_graph_and_handoff.py](03_ledger_graph_and_handoff.py) | SQLite WAL `Ledger` 预算、幂等回执与视图重建；`DependencyGraph` 菱形撤销/确认/再撤销与精确历史游标回放；`ControlController` 的 pause/inspect/暂停期注入拒绝/resume/实时注入/只读 review/takeover/陈旧写入拒绝/fork 与 epoch 隔离。临时目录自动清理。 | `recheck.example.ledger_graph_handoff.v1` |

脚本成功时退出码为 `0` 并输出 JSON 摘要（`--json` 仅输出 JSON 对象；默认先输出简短可读摘要，再输出同一份 JSON）。

## 交互式报告（`recheck viz`）

内置可视化并非独立 Python 脚本，而是 `recheck viz` CLI 子命令（等价于 `python -m recheck.delivery.viz`）。它生成单个自包含离线 HTML 文件，包含四个交互视图（A：单题回放；B：P5.2 五臂归因与热力图钻取；C：P4.1 记忆消融；D：P6.2 单步 RL 与 350 条 episode 浏览器）。仅依赖 Python 标准库 + 核心 `recheck`，零网络调用，内嵌零外部 URL/字体/脚本；若泄漏扫描命中则失败关闭。

```bash
# 独立模式：视图 A 始终可用（内嵌离线演示）；B–D 显示空状态卡片
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"

# 自动发现证据目录，生成四视图完整报告
uv run --offline recheck viz --evidence-dir <workspace>/evidence \
  --out "${TMPDIR:-/tmp}/recheck-viz-full.html" --lang zh

# 查看同事自定义实验 / 分析输出目录
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz-custom.html" \
  --p52-dir <experiments-or-p52-analysis-dir> \
  --p62-dir <training.rl_loop-out-dir> --p41-dir <p41-evidence-dir>
```

全部参数见 [docs/CLI_REFERENCE.zh-CN.md](../docs/CLI_REFERENCE.zh-CN.md)，系统概览见 [docs/ARCHITECTURE.zh-CN.md](../docs/ARCHITECTURE.zh-CN.md)。
