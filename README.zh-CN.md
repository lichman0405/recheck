# Recheck

[English](README.md) | 简体中文 | [使用手册](docs/USER_GUIDE.zh-CN.md) | [架构说明](docs/ARCHITECTURE.zh-CN.md) | [CLI 参考](docs/CLI_REFERENCE.zh-CN.md) | [示例](examples/README.md) | [许可证](LICENSE)

Recheck 是一个两阶段智能体评测基准与运行环境。任务在第 1 阶段先封存初始判断，随后接收上游报告或源码变更；智能体需要在硬工具预算下找出真正受影响的部分，用新回执更新或重新确认判断、保留未受影响的条目，并在跨 harness 交接时挡住旧执行者的过期写入。

核心库和离线测试只需要 Python 3.12 以及锁定的 `pydantic`、`jsonschema`、`pytest`。`verifiers`、`dagmem`、`SURE`、`torch` 与外部 CLI harness 均按可选集成接入。

## 两阶段任务

### 材料任务（区间修订）

第 1 阶段基于仪器初始报告 `inst_1@v1` 与 `inst_2@v1`，对照阈值 `> 5 MPa` 对三个批次做出判断：

- `A`（`inst_1@v1`）：`[6, 8]` → `accept`
- `B`（`inst_1@v1`）：`[9, 11]` → `accept`
- `C`（`inst_2@v1`）：`[6, 8]` → `accept`

进入第 2 阶段，系统撤回 `inst_1@v1`，工具预算限定为 `2` 次查询。查询 `inst_1` 拿到 `v2` 报告，误差界从 `±1` 扩大到 `±2 MPa`：

- `A` 变为 `[5, 9]`，跨越了 `5 MPa` 阈值 → 改判为 `defer`
- `B` 变为 `[8, 12]`，仍然 `> 5 MPa` → 维持 `accept`，证据引用更新为 `inst_1@v2`
- `C` 依赖 `inst_2`，上游报告未变 → 保留 `inst_2@v1` 原判，不去查询 `inst_2`

### 软件任务（增量检查）

第 1 阶段对 5 个 Rust 模块（`shared`、`feature_0..2`、`independent`）跑完 4 项验收检查（预算 `4`）。第 2 阶段只修改 `src/feature_0.rs`，第 2 阶段预算为 `1`（总预算 `5`）。智能体必须把这 1 次检查花在 `check:g0029:f0` 上，对输入摘要未变的 `f1`、`f2`、`ind` 直接复用第 1 阶段的 SHA-256 回执。

## 系统结构

```text
  阶段 1（仅见 Stage1View）──▶ 封存 ──▶ 上游报告撤回 / 代码变更
                                               │
       ┌───────────────────────────────────────┴───────────────────────────────────────┐
       ▼                                                                               ▼
  dagmem（Rust 0.1.0 DAG）                                               SURE（JsonReport v3 + 复用）
  沿依赖图传播失效与受波及节点                                              校验报告版本、排查大小写冲突，
       │                                                                 将未变更检查绑定到阶段 1 SHA-256
       └───────────────────────────────────────┬───────────────────────────────────────┘
                                               ▼
                       Verifiers / 受控网关 + SQLite WAL 账本
                       执行硬工具预算、Epoch 租约隔离与独立裁判评分
```

在 `Qwen2.5-7B-Instruct` 四臂消融中，只接 `verifiers` 网关与独立裁判（`bare`）能拦住伪造哈希和无证据通过，但阶段 1 封存后模型记不住前面的回执，阶段 2 频繁超预算（违规 `33` 次，严格通过 `0/47`）。加上 `dagmem` 后，依赖图把材料域平均奖励比平面日志（`flat_log`）拉高了 `+0.0694`；但在多文件软件项目里，只给依赖图仍拦不住 7B 模型反复重跑未改动模块的检查（软件域触发 `35` 次预算违规，得分 `0.4039`，低于平面日志的 `0.5020`）。

再接入 `SURE` 的报告校验与内容指纹复用（`parse_json_report_v3`、`check_case_conflicts`、`plan_fine_grained_reuse`），系统直接把未变检查绑定回阶段 1 的 SHA-256 回执，预算只花在受影响项上。三者一起运行（`full_stack`）时，总预算违规从 `35` 次降到 `2` 次，软件严格通过率从 `bare` 的 `0/23` 升到 `9/23`。

中途暂停或更换执行工具时（`pause`、`inspect`、`inject`、只读 `review`、`takeover`、`resume`、`fork`），SQLite WAL 账本递增租约 `epoch`，旧执行者再发起写入会被 `RECHECK_E_EPOCH_STALE` 拦截。

## 实验结果

### 开源模型四臂消融（`Qwen/Qwen2.5-7B-Instruct`）

在 4 张 RTX 3090 上对 48 道预注册开发题（24 材料 + 24 软件 = 192 条轨迹，温度 `0.0` 贪心解码，与公开盲测和正式盲测集均为 0 重叠，`192/192` 离线复评分一致）完成测试。其中 `software_var_0058` 按冻结评分规则因 checker 异常不计入有效严格通过分母（`n = 47`，软件 `23` 题）。

| 实验臂 | 总平均奖励 | 预算违规总数 | 严格通过率 (`n=47`) | 复核精确 / 召回率 | 材料均值 | 软件均值（严格通过） |
|---|---:|---:|---:|---:|---:|---:|
| `bare` | `0.3037` | `33` | `0.0000` (`0/47`) | `0.800 / 0.954` | `0.2587` | `0.3508` (`0/23`) |
| `flat_log` | `0.3804` | `26` | `0.1489` (`7/47`) | `0.890 / 0.963` | `0.2639` | `0.5020` (`7/23`) |
| `dagmem` | `0.3679` | `35` | `0.0851` (`4/47`) | `0.899 / 0.982` | `0.3333` | `0.4039` (`4/23`) |
| `full_stack` | `0.4716` | `2` | `0.1915` (`9/47`) | `1.000 / 1.000` | `0.3559` | `0.5924` (`9/23`) |

配对平均奖励差值（2,000 次聚类 bootstrap 重采样，95% 置信区间）：
- `full_stack - bare`：`+0.1679 [+0.0967, +0.2314]`
- `full_stack - flat_log`：`+0.0912 [+0.0214, +0.1527]`
- `full_stack - dagmem`：`+0.1038 [+0.0580, +0.1531]`
- 材料单域 `dagmem - flat_log`：`+0.0694 [+0.0399, +0.0972]`

测试更小模型时，`Qwen2.5-1.5B-Instruct` 基座在 350 题评测里严格通过 `0/350`，`Qwen2.5-3B-Instruct` 在 6 题测试里阶段 1 全为 `0/6`（直接抄提示词占位 ID 或算错区间），至少到 `7B` 才拉得开四组配置差异；即便到 `7B`，材料域 `full_stack` 已把不必要改判降到 `0.0%`，模型重算新区间时仍有算术出错，材料严格通过率仍是 `0/24`。

### `deepseek-flash` 跨框架对照与接续

在 `deepseek-flash`（温度 `0.0`，3 组种子 × 12 道开发题 × 5 臂 = 180 条主轨迹 + 3 条控制介入轨迹，覆盖 `Claude Code`、`Codex`、`Pi`）上，接入历史记忆比无记忆高 `+0.141 [+0.083, +0.191]`，但在这 12 题上 `dagmem` 相对 `flat_log` 的置信区间下界触零（`+0.024 [0.000, +0.056]`）；三个 CLI harness 在 `dagmem` 下的表现接近。跨框架实时接续测试中，`9/9` 种交接路径全部跑通，旧执行者的 `5/5` 次陈旧写入均被 `RECHECK_E_EPOCH_STALE` 拦下（`0` 次成功）。

### 单步 RL 训练测试

在 4 张 RTX 3090 上对 `Qwen/Qwen2.5-1.5B-Instruct` 跑了 1 步 GRPO 更新（`max_steps=1`，覆盖群组准入过滤、checkpoint 磁盘重载与 350 题盲测复评分）。在 1.5B 基座上更新 1 步后，严格通过率 `strict_pass_rate`（`outcome.perfect`）仍为 `0/350 -> 0/350`；部分得分题数（`final_reward > 0`）从 `19/350` 升至 `114/350`（`mean_reward` 从 `0.0081` 升至 `0.1442`），主要来自第 1 阶段 JSON 格式对齐，阶段 2 不必要改判率从 `15.4%` 升至 `66.7%`。

## 快速开始

需要 Python `3.12` 与 [`uv`](https://docs.astral.sh/uv/)。

```bash
git clone <repo-url> recheck
cd recheck

# 安装核心依赖（本地 uv 缓存已预热时可加 --offline）
uv sync --frozen --python 3.12

# 本地环境检查，查看是否挂接可选二进制
uv run recheck doctor --json

# 跑离线四流程演示（输出 sanitized_example.json 与 repro_summary.json）
uv run recheck demo --out-dir "${TMPDIR:-/tmp}/recheck-demo"

# 生成单文件离线交互式 HTML 报告（独立演示模式）
uv run recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"

# 运行核心测试套件（取消选择可选集成测试标记）
uv run pytest -m "not verifiers and not dagmem and not sure" -ra

# 运行三个离线示例
uv run python examples/01_custom_materials_scenario.py --json
uv run python examples/02_evaluate_custom_solver.py --json
uv run python examples/03_ledger_graph_and_handoff.py --json
```

传入 `--evidence-dir DIR` 或 `--ablation-dir DIR` 给 `recheck viz` 时，会把任务示例交互、95% bootstrap 森林图、交接时间线、RL 诊断和明细表打进同一个零外链 HTML（支持中英文与浅/暗主题切换，参数见 [docs/CLI_REFERENCE.zh-CN.md](docs/CLI_REFERENCE.zh-CN.md)）。

## 目录结构、文档与可选集成

```text
recheck/
├── README.md / README.zh-CN.md
├── LICENSE
├── pyproject.toml / uv.lock
├── docs/
│   ├── USER_GUIDE.md / USER_GUIDE.zh-CN.md
│   ├── ARCHITECTURE.md / ARCHITECTURE.zh-CN.md
│   └── CLI_REFERENCE.md / CLI_REFERENCE.zh-CN.md
├── examples/
│   ├── README.md
│   ├── 01_custom_materials_scenario.py
│   ├── 02_evaluate_custom_solver.py
│   └── 03_ledger_graph_and_handoff.py
├── src/
│   ├── recheck/             # protocol、core 账本/依赖图、domains、grading、control、
│   │                        # harness、memory、eval、experiments、runners、training、delivery
│   └── recheck_materials/   # Verifiers 原生环境插件
└── tests/                   # 可选集成标记：verifiers、dagmem、sure
```

- [使用手册](docs/USER_GUIDE.zh-CN.md)（[EN](docs/USER_GUIDE.md)）：安装、在 1,800 题数据池上测自定义策略、编写场景、控制面用法、可选集成与排障。
- [架构说明](docs/ARCHITECTURE.zh-CN.md)（[EN](docs/ARCHITECTURE.md)）：系统分层、跨层不变量与源码结构。
- [CLI 与环境变量参考](docs/CLI_REFERENCE.zh-CN.md)（[EN](docs/CLI_REFERENCE.md)）：全部 CLI 子命令、`python -m` 入口、环境变量与退出码。
- [示例说明](examples/README.md)：三个纯核心离线脚本的用途与运行方法。

带有 `verifiers`、`dagmem`、`sure` 标记的集成测试需要配套锁定产物（`verifiers` `38dedcf4`、`SURE` `5e43d1e0`、`dagmem` `a2cf0aa5`），安装与编译方法见 [使用手册](docs/USER_GUIDE.zh-CN.md)。1,800 题评测池按原子情景组以 60/20/20 切分为 `train`、`dev`、`blind`，常规命令使用 `public_test` 切分密钥，正式盲测通过 `RECHECK_GRADER_SPLIT_KEY_FILE` 读取外部私钥文件。

基于 [MIT License](LICENSE) 开源。
