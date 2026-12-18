# Recheck

> [English](README.md) | **简体中文** | [使用手册](docs/USER_GUIDE.zh-CN.md) | [架构说明](docs/ARCHITECTURE.zh-CN.md) | [CLI 参考](docs/CLI_REFERENCE.zh-CN.md) | [示例](examples/README.md) | [许可证](LICENSE)

Recheck 是一个可复现的**证据变更智能体**基准与训练环境。它研究的基本单元是
**一次证据变更**：给定一个初始决策依赖版本化证据的任务，智能体必须在证据被修订后
判断哪些决策需要复核，只修改真正受影响的决策，并保留仍然有效的工作成果。整个流程
受硬性工具预算约束，具有不可变回执、自洽的事件账本、跨 harness 交接以及盲测评估。
核心离线流程仅需 Python 3.12 与锁定的 `uv` 环境（`pydantic`、`jsonschema`、`pytest`）。

## 核心结论与三仓整合目的

1. **三仓整合有效，且单独加 `dagmem` 不足以跨两域稳定胜出。** 在 `Qwen/Qwen2.5-7B-Instruct` 的 48 道开发题上，单用 `dagmem` 的总平均奖励为 `0.3679`，未超过 `flat_log` 的 `0.3804`，且在软件域触发 `35` 次预算违规；`verifiers + SURE + dagmem` 合用后升至 `0.4716`，对 `bare`、`flat_log`、`dagmem` 的 95% CI 均严格大于 0，预算违规降至 `2` 次，复核精确率与召回率均为 `1.000`。
2. **框架解决选择性复核与预算卡口，解决不了小模型自身算术短板。** 能力门槛在 `7B` 左右（`1.5B/3B` 在阶段 1 触底）；材料域 `full_stack` 已把不必要改判压到 `0.0%`，但 `7B` 重算新区间仍有算术偏差：材料严格通过仍为 `0/24`，软件严格通过从 `0/23` 升至 `9/23 = 39.1%`。
3. **强 API 模型（`deepseek-flash`）证实历史记忆显著有效，但 12 题上单测 `dagmem` 对 `flat_log` 区间触零。** `dagmem` 相对 `no_memory` 的差值为 `+0.141 [+0.083, +0.191]`，相对 `flat_log` 为 `+0.024 [0.000, +0.056]`；Claude、Codex、Pi 三框架在 `dagmem` 下表现接近。
4. **跨框架可控接续已完全成立，单步 RL 仅证训练与复评链路可运行。** 接续回放中旧执行者的 `5/5` 次陈旧写入均被 epoch 租约拒绝（`0` 次成功）；单步 RL 诊断的严格通过率仍为 `0/350 → 0/350`，平均奖励从 `0.0081` 升至 `0.1442` 主要来自阶段 1 JSON 格式，不必要改判从 `15.4%` 恶化至 `66.7%`。

三个仓库各司其职：

- **`verifiers`**：负责硬工具预算卡口、独立裁判与 RL 训练环境；能拦住无证据误判，但阶段 1 封存后模型缺少跨阶段记忆。
- **`dagmem`**：以有向无环依赖图传播上游撤回与取代事件，在材料域显著优于平面日志，但在多文件软件工程中仅靠依赖图仍会重复重跑检查并耗尽预算。
- **`SURE`**：解析结构化校验报告（JsonReport v3）、检测大小写冲突，并用内容指纹复用未变更检查的旧 SHA-256 回执，把有限预算留给真正受影响的检查。

## 关键实验结果

### `Qwen/Qwen2.5-7B-Instruct`：48 题 × 4 臂消融

`evidence/ablation_qwen7b_4arm/` 归档了 24 道材料 + 24 道软件题（48 题 × 4 臂 =
192 条轨迹；4 × RTX 3090；推理 API 成本 `$0`；与公开盲测及正式盲测均 0 重叠；
192/192 离线复评分一致）。实验臂为 `bare`、`flat_log`、`dagmem`（真实 Rust
`dagmem 0.1.0`）与 `full_stack`（Verifiers 网关 + SURE `parse_json_report_v3` /
`check_case_conflicts` / `plan_fine_grained_reuse` + `dagmem`）。

| 实验臂 | 平均奖励 | 预算违规数 | 严格通过率 | 复核精确率 / 召回率 |
|---|---|---|---|---|
| `bare` | `0.3037` | `33` | `0.0000` | `0.800 / 0.954` |
| `flat_log` | `0.3804` | `26` | `0.1489` | `0.890 / 0.963` |
| `dagmem` | `0.3679` | `35` | `0.0851` | `0.899 / 0.982` |
| `full_stack` | `0.4716` | `2` | `0.1915` | `1.000 / 1.000` |

配对平均奖励差值（95% 配对聚类 Bootstrap 置信区间，2,000 次重采样）：

- `full_stack − bare`：`+0.1679 [+0.0967, +0.2314]`
- `full_stack − flat_log`：`+0.0912 [+0.0214, +0.1527]`
- `full_stack − dagmem`：`+0.1038 [+0.0580, +0.1531]`

分域拆解：材料域（24 题）中，`dagmem − flat_log` 为 `+0.0694 [+0.0399, +0.0972]`，
`full_stack` 平均奖励达 `0.3559`、不必要改判率为 `0.0%`；软件域（24 题）中，单用
`dagmem` 仍触发 `35` 次预算违规（平均奖励 `0.4039`），`full_stack` 将预算违规降至
`2` 次、平均奖励升至 `0.5924`，严格通过率 `9/23 = 39.1%`（`bare` 为 `0/23`）。

### `deepseek-flash`：12 题 × 5 臂跨框架与记忆对照

`evidence/P5.2/02/` 仅覆盖单一模型 `deepseek-flash`（temperature `0.0`，随机种子
`[101, 202, 303]`），在 12 个 dev 情景上对比 5 个实验臂（`claude__no_memory`、
`claude__flat_log`、`claude__dagmem`、`codex__dagmem`、`pi__dagmem`；180 条主实验
轨迹 + 3 条辅助干预轨迹；总成本 `$21.491483`，低于 `$45` 硬停止上限）。记忆显著
有效，但 `dagmem` 相对 `flat_log` 的差值在此小切片上区间触零：

- `dagmem − no_memory`：`+0.141 [+0.083, +0.191]`
- `dagmem − flat_log`：`+0.024 [0.000, +0.056]`
- Claude、Codex、Pi 三框架在 `dagmem` 下表现接近；该结果不足以对其它模型或 harness
  宣称 `dagmem` 优于 `flat_log`。

### 跨框架接续与单步 RL 诚实声明

- **跨框架接续**：`9/9` 次真实交接全部通过，旧执行者的 `5/5` 次陈旧写入均被
  `RECHECK_E_EPOCH_STALE` 拒绝（`0` 次成功）。
- **单步 RL 诊断**：`single_step_claim_scope = "pipeline_operability_only_not_training_gain"`。
  它只验证训练与重评链路可运行，**不构成训练收益证明**。严格通过率
  （`outcome.perfect`，`strict_pass_rate`）保持 `0/350 → 0/350`，部分得分
  （`final_reward > 0`）从 `19/350 → 114/350`，平均奖励（`mean_reward`）从
  `0.0081 → 0.1442`，不必要改判率从 `15.4% → 66.7%`。任何训练收益结论都需要多随机
  种子、等预算、受控对照实验与独立盲测评估。

## 3 分钟离线快速开始

环境要求：Python `3.12` 与 [`uv`](https://docs.astral.sh/uv/)。核心离线复现不需要
网络、GPU、数据库服务器或任何可选集成。从干净检出目录开始：

```bash
git clone --no-local <path-to-recheck> recheck-clean
cd recheck-clean

# 1. 离线冻结安装到全新的 Python 3.12 虚拟环境
uv sync --frozen --offline --python 3.12
# 当 uv 缓存已预热或可联网时：
# uv sync --frozen --python 3.12

# 2. 仅本地诊断（JSON 输出；零网络调用）
uv run --offline recheck doctor --json

# 3. 离线端到端演示（四条核心流程，输出确定性 JSON）
uv run --offline recheck demo --out-dir "${TMPDIR:-/tmp}/recheck-demo"
# 等价模块入口：
# uv run --offline python -m recheck.delivery.repro_demo --out-dir "${TMPDIR:-/tmp}/recheck-demo"

# 4. 单文件离线交互式 HTML 报告（零外部 URL）
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"

# 5. 完整核心离线测试套件（预期 0 failed、0 skipped）
uv run --offline pytest -m "not verifiers and not dagmem and not sure" -ra

# 6. 运行三个仅依赖核心的离线示例
uv run --offline python examples/01_custom_materials_scenario.py --json
uv run --offline python examples/02_evaluate_custom_solver.py --json
uv run --offline python examples/03_ledger_graph_and_handoff.py --json
```

`recheck viz` 支持 `--evidence-dir DIR` 自动发现实验产物（包括含 `summary.json` 与
`episodes.jsonl` 的 `<evidence_dir>/ablation_qwen7b_4arm`），也支持
`--ablation-dir DIR` 显式指定消融目录，以及 `--lang {en,zh}`、`--title TEXT`、
`--demo-json`、`--p41-dir`、`--p52-dir`、`--p62-dir`。详见
[docs/CLI_REFERENCE.zh-CN.md](docs/CLI_REFERENCE.zh-CN.md)。

预期结果：`uv sync --frozen --offline --python 3.12` 退出码 `0`；`recheck doctor
--json` 退出码 `0`，在缺少可选兄弟仓库时报告 `"overall_status": "ok_isolated"` 与
`"network_calls_made": 0`；`recheck demo` 写出确定性的 `sanitized_example.json` 与
`repro_summary.json`；`recheck viz` 写出 `"leak_count": 0` 的自包含 HTML；核心
pytest 命令退出码 `0`，`0 failed`、`0 skipped`（可选集成测试被明确取消选择，绝不
静默跳过）。

## 目录结构、文档索引与锁定上游版本

```text
recheck/
├── README.md / README.zh-CN.md
├── LICENSE
├── pyproject.toml / uv.lock
├── docs/                  # 6 份核心双语指南
├── examples/              # 3 个可离线运行脚本 + README
├── src/
│   ├── recheck/           # protocol、core、domains、grading、control、harness、
│   │                      # memory、eval、experiments、runners、training、delivery
│   └── recheck_materials/ # Verifiers 原生插件包
└── tests/                 # 标记：verifiers、dagmem、sure
```

| 文档 | 内容 |
|---|---|
| [docs/USER_GUIDE.zh-CN.md](docs/USER_GUIDE.zh-CN.md)（[EN](docs/USER_GUIDE.md)） | 任务型手册：安装、评估策略、编写场景、运行实验、控制面、可选集成与排障 |
| [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md)（[EN](docs/ARCHITECTURE.md)） | 系统分层、核心设计不变量、源码目录树 |
| [docs/CLI_REFERENCE.zh-CN.md](docs/CLI_REFERENCE.zh-CN.md)（[EN](docs/CLI_REFERENCE.md)） | 所有 CLI 子命令/参数、模块入口、环境变量与退出码 |
| [examples/README.md](examples/README.md) | 可运行的核心离线示例与准确命令 |
| [examples/01_custom_materials_scenario.py](examples/01_custom_materials_scenario.py) | 构造并评分自定义两阶段材料场景 |
| [examples/02_evaluate_custom_solver.py](examples/02_evaluate_custom_solver.py) | 在冻结数据池切片上评估两个自定义求解器 |
| [examples/03_ledger_graph_and_handoff.py](examples/03_ledger_graph_and_handoff.py) | 账本、依赖图回放、控制面交接与分叉 |

锁定上游仓库（`recheck doctor` 离线校验）：

| 仓库 | 锁定 commit | 锁定产物 |
|---|---|---|
| `verifiers` | `38dedcf463855636bc79bbcc25d0101cf45a6b84` | wheel `0.5.2.dev29`，SHA-256 `182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf` |
| `SURE` | `5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7` | 二进制 `SURE 0.1.2`，SHA-256 `3c9306d1962f4a8f06c5caf8567ed1d3fd5c505b4edf1a1f0492c77e5b67c6f5` |
| `dagmem` | `a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4` | 二进制 `dagmem 0.1.0`，SHA-256 `d1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed` |

这些可选产物不随干净离线安装提供；对应标记测试在产物缺失时失败关闭，并被核心
pytest 命令取消选择。启用方式见 [docs/USER_GUIDE.zh-CN.md](docs/USER_GUIDE.zh-CN.md)。

**科学诚实与盲测隔离。** 所有公开开发与证据工作流均使用明确标注的 `public_test`
切分密钥。正式盲测私钥仅由独立评审方持有，绝不进入仓库、CLI 参数、日志、清单、
证据包或求解器环境；缺失时以 `RECHECK_E_MISSING_FORMAL_SPLIT_KEY` 失败关闭，绝不
回退到测试密钥。单步 RL 结果仅证明链路可运行，不构成训练收益证明。发布与公开决策
属于用户；项目工具只做本地提交，不做 push 或 publish。
