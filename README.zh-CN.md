# Recheck

> **语言与文档导航**：简体中文（本文件） | [English (README.md)](README.md) | [使用手册](docs/USER_GUIDE.zh-CN.md) ([EN](docs/USER_GUIDE.md)) | [架构说明](docs/ARCHITECTURE.zh-CN.md) ([EN](docs/ARCHITECTURE.md)) | [CLI 参考](docs/CLI_REFERENCE.zh-CN.md) ([EN](docs/CLI_REFERENCE.md)) | [示例](examples/README.md)

Recheck 是一个可复现、以“证据变更”为核心的智能体基准与训练环境。它研究的基本单元是**一次证据变更**：给定一个初始决策依赖版本化证据的任务，智能体必须在证据被修订后判断哪些决策需要复核，只修改真正受影响的决策，并保留仍然有效的工作成果。整个流程受硬性工具预算约束，具有不可变回执、自洽的事件账本、跨 harness 交接以及正式盲测评估。

本中文 README 是发布候选版本（P7.1）的完整入口说明。所有核心命令均可在完全离线、仅安装冻结核心依赖（`pydantic`、`jsonschema`、`pytest`）的干净目录中运行，不需要网络、GPU，也不要求安装可选的 `verifiers`、`dagmem`、`SURE` 或 `torch`。

> **发布状态与科学诚实声明**
>
> - 当前仓库是**发布候选版本**；未执行任何 push、publish 或对外发布动作，发布与公开决策完全属于用户。
> - **P6.2 单步 RL（`max_steps=1`）只证明闭环可运行**（`single_step_claim_scope = "pipeline_operability_only_not_training_gain"`），**不构成训练收益证明**。任何“训练带来提升”的结论都需要多随机种子、等预算、受控对照实验支持。
> - 所有公开证据均使用 `public_test` 切分密钥；正式盲测（`formal_blind`）密钥仅供独立评审方持有，绝不进入仓库、证据包、日志或求解器环境。
> - 历史 `evidence/P6.2/01/` 中的 `strict_pass_rate` 字段在 P7.1 修复前被错误地等同为 `mean_reward`；按 700 条已保存轨迹离线重算，真正的 `outcome.perfect` 严格通过率为 `0/350 → 0/350`（`0.0 → 0.0`），而部分得分题数为 `19/350 → 114/350`，平均奖励 `mean_reward` 为 `0.0081 → 0.1442`。详见下文与交付包中的 `L14`。

## 核心结论与三仓整合目的

1. **三仓整合有效，且单独加 `dagmem` 不足以跨两域稳定胜出。** 在 Qwen2.5-7B-Instruct 的 48 道开发题上，单用 `dagmem` 的总平均奖励为 `0.3679`，未超过 `flat_log` 的 `0.3804`，且在软件域触发 `35` 次预算违规；`verifiers + SURE + dagmem` 合用后升至 `0.4716`，对 `bare`、`flat_log`、`dagmem` 的 95% CI 均严格大于 0，预算违规降至 `2` 次，复核精确率与召回率均为 `1.000`。
2. **框架解决选择性复核与预算卡口，解决不了小模型自身算术短板。** 能力门槛在 `7B` 左右（`1.5B/3B` 在阶段 1 触底）；材料域 `full_stack` 已把不必要改判压到 `0.0%`，但 `7B` 重算新区间仍有算术偏差：材料严格通过仍为 `0/24`，软件严格通过从 `0/23` 升至 `9/23 = 39.1%`。
3. **强 API 模型（`deepseek-flash`）证实历史记忆显著有效，但 12 题上单测 `dagmem` 对 `flat_log` 区间触零。** `dagmem` 相对 `no_memory` 的差值为 `+0.141 [+0.083, +0.191]`，相对 `flat_log` 为 `+0.024 [0.000, +0.056]`；Claude、Codex、Pi 三框架在 `dagmem` 下表现接近。
4. **跨框架可控接续已完全成立，单步 RL 仅证训练与复评链路可运行。** 接续回放中旧执行者的 `5/5` 次陈旧写入均被 epoch 租约拒绝（`0` 次成功）；单步 RL 诊断的严格通过率仍为 `0/350 → 0/350`，平均奖励从 `0.0081` 升至 `0.1442` 主要来自阶段 1 JSON 格式，不必要改判从 `15.4%` 恶化至 `66.7%`。

三个仓库各司其职：`verifiers` 负责硬工具预算卡口、独立裁判与 RL 训练环境，单用能拦住无证据误判，但阶段 1 封存后模型缺少跨阶段记忆；`dagmem` 以有向无环依赖图传播上游撤回与取代事件，在材料域显著优于平面日志，但在多文件软件工程中仅靠依赖图仍会重复重跑检查并耗尽预算；`SURE` 解析结构化校验报告（JsonReport v3）、检测大小写冲突，并用内容指纹复用未变更检查的旧 SHA-256 回执，把有限预算留给真正受影响的检查。

## 环境要求

- Python `3.12`
- [`uv`](https://docs.astral.sh/uv/)（已在 `uv 0.11.20` 验证；P0.1 亦验证过 `uv 0.10.9`）

核心离线复现不需要任何额外系统服务、数据库服务器、GPU 或网络连接。

## 3 分钟快速开始：干净目录离线复现

从一个完全干净的检出目录开始，例如：

```bash
git clone --no-local <path-to-recheck> recheck-clean
cd recheck-clean
```

随后逐条执行（与英文 README 完全一致）：

```bash
# 1. 离线冻结安装到全新的 Python 3.12 虚拟环境
uv sync --frozen --offline --python 3.12

# 1b. 当 uv 缓存已预热或可联网时的标准冻结同步
uv sync --frozen --python 3.12

# 2. 仅本地诊断（JSON 输出；不发起任何网络或云端调用）
uv run --offline recheck doctor --json

# 3. 单命令离线端到端演示（覆盖全部四条核心流程）
uv run --offline python -m recheck.delivery.repro_demo --out-dir "${TMPDIR:-/tmp}/recheck-p71-demo"

# 4. 通过 `recheck` CLI 入口运行同一演示
uv run --offline recheck demo --out-dir "${TMPDIR:-/tmp}/recheck-p71-demo-cli"

# 5. 完整核心离线测试套件（预期 0 failed、0 skipped）
uv run --offline pytest -m "not verifiers and not dagmem and not sure" -ra

# 6. 运行三个离线核心示例（可选，但推荐首次使用先跑一遍）
uv run --offline python examples/01_custom_materials_scenario.py --json
uv run --offline python examples/02_evaluate_custom_solver.py --json
uv run --offline python examples/03_ledger_graph_and_handoff.py --json

# 7. 生成单文件离线交互式实验可视化报告（零外部资源）
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"
```

预期结果：

- `uv sync --frozen --offline --python 3.12` 仅使用本地锁定缓存即可退出码 `0`。
- `recheck doctor --json` 退出码 `0`：当可选的兄弟仓库（`verifiers`、`SURE`、`dagmem`）不存在时报告 `"overall_status": "ok_isolated"`，并给出 `"network_calls_made": 0`；它从不调用云服务。
- 两个演示命令均退出码 `0`，在指定 `--out-dir` 中生成确定性的 `sanitized_example.json` 与 `repro_summary.json`；同一 `--out-dir` 可重复使用，规范摘要（canonical digest）在重复运行间保持一致。
- 核心 pytest 命令退出码 `0`，`0 failed`、`0 skipped`；标记为 `verifiers`、`dagmem`、`sure` 的可选集成测试会被明确取消选择（deselect），绝不会被静默跳过或伪装通过。
- `recheck viz --out PATH` 退出码 `0`，写出单个自包含离线 HTML 文件（零外部脚本、样式、字体或网络 URL），标准输出摘要包含 `"leak_count": 0`；相同输入重复运行字节级完全一致。

### 离线演示覆盖的内容

`recheck.delivery.repro_demo`（同时以 `recheck demo` 暴露）运行四条确定性的核心流程并记录规范摘要：

1. **离线两阶段 A/B/C 材料修订**：构造合成基线场景（Stage1View 初始对 A/B/C 均为 accept，Stage-1 封存，Stage-2 撤销 `inst_1` v1，受控查询 `inst_1` 返回 v2，修订后的区间：A `[5, 9]` 变为 `defer`，B `[8, 12]` 保持 `accept` 并使用 v2 参考，C `[6, 8]` 保持 v1 参考与 `accept`）。黄金集合为 `recheck_set={A,B}`、`flip_set={A}`、`unaffected_set={C}`；演示内置的独立精确算术 oracle 与生产 grader 完全一致，评分 episode 为 perfect（`reward_exact = "1/1"`）。
2. **确定性事件回放**：全新的 SQLite WAL `Ledger` 初始化预算并记录两条回执，幂等重放第二条回执 25 次（不新增事件、返回同一回执），超预算请求被以 `RECHECK_E_BUDGET_EXCEEDED` 拒绝，随后验证 `online_state_view()` 与 `rebuild_state_view()` 在字节级和规范摘要上完全一致，关闭并重新打开账本后仍然一致。
3. **证据修订与依赖复查**：多父节点菱形依赖图依次经历撤销、确认、再次撤销（更新的序号），演示归档节点传播与取消归档后的重新计算；所有历史游标都可通过 `query_at`/`query_at_digest` 逐字节回放；同一图事件写入账本后，经账本与 outbox 重放重建出完全一致的图。
4. **多 harness 控制面交接**：在模拟的 Claude Code → Codex → Pi 流程中覆盖 `pause`、`inspect`、`inject`（暂停期间注入失败关闭；恢复后的实时注入生效且 epoch 不变并做 `message_id` 去重）、`review`（只读、拒绝写入、不抢占租约）、`takeover`（epoch +1、模式校验通过的 `Handoff`、经验证的工作区快照/差异、保留预算）、`resume`（严格身份预检：不匹配则拒绝，匹配则生效）以及 `fork`（隔离的 Pi 分支继承预算、重试次数与任务状态）。所有陈旧写入者动作均被 `RECHECK_E_EPOCH_STALE` 拒绝；陈旧写入成功数为 0；脱敏后的可移植交接包写入 `sanitized_example.json`。

### 交互式实验可视化（`recheck viz`）

`recheck viz`（也可通过 `python -m recheck.delivery.viz` 调用）生成面向外部技术读者的单文件、完全离线交互式 HTML 报告。页面采用单列叙事结构，顶部为粘性章节导航，提供实时 `EN / 中文` 与 `自动 / 浅色 / 深色` 切换，所有内联 SVG 图表均由内嵌数据动态渲染：

1. **两个具体任务示例** — 交互式材料数轴（阈值 `5 MPa`、工具预算 `2`；第一阶段 A/B/C 封存为 accept，第二阶段 `inst_1` 误差界由 `±1` 扩大到 `±2 MPa` 后：A 改判为 `defer`，B 用 v2 复核确认，C 保持 v1 不变）与 `software_var_0029` 的软件依赖图（5 个 Rust 模块、4 项检查，第一阶段预算 4 / 第二阶段预算 1 / 总计 5；只有 `src/feature_0.rs` 与 `check:g0029:f0` 需要重跑，其余检查复用第一阶段 SHA-256 回执），下方展示该题实测四臂结果卡片。
2. **跨框架接续与租约防写回放** — 15 步泳道图（`Claude Code → 控制面 → Codex → Pi`），支持 `上一步 / 下一步 / 播放` 与关键节点跳转，右侧实时状态卡显示当前所有者、租约 epoch、剩余预算、已拦截陈旧写入 `5/5 次拒绝，0 次成功`、账本头与当前步骤详情。
3. **受控消融：Verifiers + SURE + dagmem** — 开源模型 `Qwen/Qwen2.5-7B-Instruct` 48 题 × 4 臂消融（`bare`、`flat_log`、`dagmem`、`full_stack`；192 条轨迹；4 × RTX 3090；API 成本 `$0`；与公开/正式盲测 0 重叠；192/192 离线复评分一致），提供领域与指标切换、内联 SVG 横向条形图、随领域切换联动的 95% 配对聚类 Bootstrap 森林图、实测事实解读卡片、48 题单题四臂选择器，以及 `deepseek-flash` 12 情景 × 5 臂补充对照。
4. **单步 RL 链路诊断** — 首句明确声明该实验仅验证链路可运行，给出 base 与 `step_1` 对比指标卡与 SVG 图（严格通过率 `0/350 → 0/350`、非零部分得分 `19/350 → 114/350`、平均奖励 `0.0081 → 0.1442`、不必要改判率 `15.4% → 66.7%`），以及 `software_base_0016` 单题剖析。
5. **技术附录（`<details>`）** — 默认折叠的附录，内部使用 ARIA `tablist`（`ArrowLeft`/`ArrowRight`/`Home`/`End`，非活动面板 `hidden="until-found"`）：开源模型 192 条轨迹可搜索、可按领域过滤明细表；`deepseek-flash` 12 × 5 热力图与 180 条轨迹钻取表；60 情景确定性记忆消融；350 条 episode RL 浏览器及训练准入/谱系摘要核验表。

```bash
# 独立模式：任务与接续回放来自离线演示；消融与附录数据集显示带准确命令的空状态。
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"

# 完整报告：自动发现 evidence/ablation_qwen7b_4arm 与 P7.1/02、P5.2/02、P4.1/02、P6.2/01
uv run --offline recheck viz --evidence-dir <workspace>/evidence \
  --out "${TMPDIR:-/tmp}/recheck-viz-full.html" --lang zh

# 显式指定消融目录或同事自定义输出目录
uv run --offline recheck viz --out report.html \
  --ablation-dir evidence/ablation_qwen7b_4arm \
  --p52-dir <experiments-or-p52-analysis-dir> \
  --p62-dir <training.rl_loop-out-dir> --p41-dir <p41-evidence-dir> \
  --demo-json path/to/sanitized_example.json --lang en --title "My Report"
```

参数：`--out PATH`（必需）、`--evidence-dir DIR`、`--demo-json PATH`、`--p41-dir DIR`、`--p52-dir DIR`、`--p62-dir DIR`、`--ablation-dir PATH`、`--lang {en,zh}`（默认 `en`）、`--title TEXT`。传入 `--evidence-dir` 且未指定 `--ablation-dir` 时，若 `<evidence_dir>/ablation_qwen7b_4arm` 下存在 `summary.json` 与 `episodes.jsonl` 则自动加载。内嵌 JSON 先脱敏再做脚本转义（`<`、`</`、`U+2028`/`U+2029`）；全部 DOM 节点通过 `createElement`/`textContent` 构建（不使用 `innerHTML`），HTML 中零外部脚本、样式、字体或 URL。生成后执行 `run_leak_scan`，`leak_count != 0` 时失败关闭；相同输入重复运行字节级一致。

## 文档与示例导航

| 文档 | 内容 |
|---|---|
| [README.md](README.md) | 英文快速开始、能力概览与诚实边界 |
| [README.zh-CN.md](README.zh-CN.md) | 本中文完整说明 |
| [docs/USER_GUIDE.zh-CN.md](docs/USER_GUIDE.zh-CN.md)（[EN](docs/USER_GUIDE.md)） | 面向新同事/外部使用者的任务型手册：安装、评估自有策略、编写自定义场景、运行真实 CLI 实验、接管控制面、可选集成与排障 |
| [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md)（[EN](docs/ARCHITECTURE.md)） | 系统分层架构图、核心设计不变量、源码树映射、14 份 `docs/*_V1.md` 规范索引 |
| [docs/CLI_REFERENCE.zh-CN.md](docs/CLI_REFERENCE.zh-CN.md)（[EN](docs/CLI_REFERENCE.md)） | 所有 CLI 子命令/参数、模块入口、环境变量与退出码参考 |
| [examples/README.md](examples/README.md) | 可运行的核心离线示例说明与命令 |
| [examples/01_custom_materials_scenario.py](examples/01_custom_materials_scenario.py) | 自定义两阶段材料场景（混合 MPa/kPa 单位、误差界、Stage-1 封存、Stage-2 修订、受控工具网关、Grader 评分） |
| [examples/02_evaluate_custom_solver.py](examples/02_evaluate_custom_solver.py) | 在冻结数据池小切片上接入两个自定义求解器，展示 P5.1 指标与 `strict_pass_rate` / `mean_reward` 的区别 |
| [examples/03_ledger_graph_and_handoff.py](examples/03_ledger_graph_and_handoff.py) | 账本预算与幂等回执、视图重建、依赖图历史回放、控制面交接与分叉 |
| [docs/DELIVERY_V1.md](docs/DELIVERY_V1.md) | P7.1 交付演示/可视化/打包/泄漏扫描契约 |

## 核心模块概览

| 模块 | 对应能力 | 规范文档 |
|---|---|---|
| `recheck.protocol` | 冻结 v1.0.0 协议模型、严格 JSON Schema、规范化 JSON/哈希、`recheck-split-v1` 切分与正式盲测密钥失败关闭 | [docs/PROTOCOL_V1.md](docs/PROTOCOL_V1.md) |
| `recheck.core` | SQLite WAL 权威事件账本、内容寻址对象库、事务型 outbox、租约与 epoch、幂等、硬预算、故障恢复与状态视图重建；事件溯源依赖图（`observed`/`declared`/`verified` 边、`visibility`/`validity` 正交、游标历史回放） | [docs/LEDGER_V1.md](docs/LEDGER_V1.md)、[docs/DEPENDENCY_GRAPH_V1.md](docs/DEPENDENCY_GRAPH_V1.md) |
| `recheck.domains.materials` / `recheck.grading.materials` | 确定性两阶段 A/B/C 材料环境、六变体生成器、严格公开的 `Stage1View`、Stage-1 封存/Stage-2 撤销通知、硬预算受控工具网关、不可变回执、精确 `fractions.Fraction` 计算与独立私有 grader | [docs/MATERIALS_ENV_V1.md](docs/MATERIALS_ENV_V1.md) |
| `recheck.domains.software` | 真实锁定 Rust `SURE 0.1.2` 软件任务、`JsonReport` v3 严格适配、固定检查回执与修复契约、细粒度复用计划、工作卷大小写敏感性探测 | [docs/SOFTWARE_TASK_V1.md](docs/SOFTWARE_TASK_V1.md) |
| `recheck_materials` / `recheck.verifiers_lock` / `recheck.runners.offline` | 锁定 Verifiers 0.5.2.dev29 原生插件、MCP 工具集、Trace 导出与冷启动离线重评分 | [docs/VERIFIERS_RUNNER_V1.md](docs/VERIFIERS_RUNNER_V1.md) |
| `recheck.control` | 七项接管控制命令 `pause/inspect/inject/review/takeover/resume/fork`、控制回执持久化、可移植工作区快照与差异、模拟 harness 能力矩阵 | [docs/TAKEOVER_CONTROL_V1.md](docs/TAKEOVER_CONTROL_V1.md) |
| `recheck.harness` | 真实 `claude` / `codex` / `pi` CLI 适配器、能力预检、回环 HTTP 控制强制工具网关、stdio MCP 适配器、脱敏与可重放示例 | [docs/HARNESS_LIVE_V1.md](docs/HARNESS_LIVE_V1.md) |
| `recheck.memory` | 统一记忆接口、三臂消融（no-memory / flat-log / 真实 Rust `dagmem 0.1.0`）、outbox 投影、水位滞后保护与崩溃重放对账 | [docs/MEMORY_V1.md](docs/MEMORY_V1.md) |
| `recheck.eval` | 1,800 个情景（900 材料 + 900 软件，900 原子组）的双域冻结数据池、60/20/20 切分与防泄漏、独立软件参考 oracle、结构化指标与零分母 NA、异常记账、反作弊策略 | [docs/FROZEN_EVAL_V1.md](docs/FROZEN_EVAL_V1.md) |
| `recheck.experiments` | 真实模型受控实验 runner、硬停止预算保护、配对聚类 bootstrap 归因分析与离线重算表 | [docs/EXPERIMENTS_V1.md](docs/EXPERIMENTS_V1.md) |
| `recheck.training` | `prime-rl` + `verifiers` 栈锁定、整组准入与九类隔离原因、数据血缘与发布门禁、P6.2 单步 RL 闭环与盲测评估 CLI | [docs/TRAINING_ADMISSION_V1.md](docs/TRAINING_ADMISSION_V1.md)、[docs/TRAINING_RL_LOOP_V1.md](docs/TRAINING_RL_LOOP_V1.md) |
| `recheck.delivery` | 干净目录离线演示、单文件离线交互式可视化 `recheck viz`、交付包生成（manifest/结果表/局限说明/泄漏扫描） | [docs/DELIVERY_V1.md](docs/DELIVERY_V1.md) |

## 可选扩展（Verifiers / dagmem / SURE / GPU RL）

核心离线安装刻意不包含以下可选产物；只有对应的标记测试或运行器会解析它们，缺失时一律失败关闭（fail closed），绝不静默跳过。

| 集成 | 锁定产物 | 验证命令（提供产物后） |
|---|---|---|
| Verifiers `0.5.2.dev29` | commit `38dedcf463855636bc79bbcc25d0101cf45a6b84`；wheel `verifiers-0.5.2.dev29-py3-none-any.whl`，SHA-256 `182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf` | 离线安装锁定 wheel 后执行 `.venv/bin/python -m pytest -ra` |
| 真实 `dagmem 0.1.0` | commit `a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4`；二进制 SHA-256 `d1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed` | `RECHECK_DAGMEM_BIN=<binary> uv run --offline pytest -m dagmem -ra` |
| 真实 `SURE 0.1.2` | commit `5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7`；二进制 SHA-256 `3c9306d1962f4a8f06c5caf8567ed1d3fd5c505b4edf1a1f0492c77e5b67c6f5` | `RECHECK_SURE_BIN=<binary> uv run --offline pytest -m sure -ra` |
| 全栈 | 锁定 wheel + 两个 Rust 二进制 | `.venv/bin/python -m pytest -ra` |
| P6.2 GPU 训练回路 | PyTorch CUDA + `torchrun` + `Qwen/Qwen2.5-1.5B-Instruct` 本地权重 | 参见 [docs/TRAINING_RL_LOOP_V1.md](docs/TRAINING_RL_LOOP_V1.md) |

全栈隔离环境示例（占位符替换为本地路径）：

```bash
uv venv --python 3.12 .venv-full
uv pip install --python .venv-full/bin/python --offline "$RECHECK_VERIFIERS_WHEEL" -e . pytest pytest-asyncio
RECHECK_DAGMEM_BIN=<dagmem-binary> RECHECK_SURE_BIN=<sure-binary> \
  .venv-full/bin/python -m pytest -ra
```

## 关键实测结果与诚实边界

### 已通过的阶段与证据

- **P0–P4**：协议与黄金样例、事件账本与故障恢复、依赖图与证据修订、材料环境与独立裁判、Verifiers 原生运行、接管控制与可移植快照、三种真实 harness 联调、真实 dagmem 投影与消融、SURE 软件任务均已在 `work-server`（Linux）及 macOS 隔离核心环境中经过独立复验。
- **P5.1 冻结评测**：1,800 情景双域冻结池、60/20/20 切分隔离、独立软件参考 oracle、反作弊策略与封顶判据全部通过；评审端使用正式私钥盲测材料 96 组/192 情景、软件 82 组/164 情景，零泄漏。
- **P5.2 真实模型实验与归因**：仅覆盖单一模型 `deepseek-flash`（temperature 0.0，固定随机种子 `[101, 202, 303]`）在 12 个 dev 情景上的 180 条主实验轨迹 + 3 条辅助干预轨迹（共 183 条，366 次模型调用）。五个实验臂的成本合计 `$21.491483`（低于 `$45` 硬停止上限）。部分对比的置信区间包含 0（例如 dagmem 减 flat-log 的 `episode_reward` 差值为 `0.02430555555555558`，95% CI `[0.0, 0.055642361111110664]`），因此**不据此对其它模型或 harness 宣称 dagmem 优于 flat-log**。该证据是单一模型、小规模、离线可重算的受控观测（10 份重算表与归档逐字节一致）。
- **Qwen2.5-7B-Instruct 48 题 × 4 臂受控消融**：`full_stack` 平均奖励 `0.4716`，高于 `bare`（`0.3037`，差值 `+0.1679 [+0.0967, +0.2314]`）、`flat_log`（`0.3804`，`+0.0912 [+0.0214, +0.1527]`）与 `dagmem`（`0.3679`，`+0.1038 [+0.0580, +0.1531]`）；预算违规从 `33 / 26 / 35` 降至 `2`，复核精确率与召回率均达 `1.000`。
- **P6.1 训练准入与数据血缘**：19 项准入与隔离检查、血缘撤销传播与发布门禁通过，正式盲测私钥切分与 18 项对抗反例全部通过。
- **P6.2 单步 RL 闭环**：在 `gpu-baremetal-8x3090` 上使用 4 块 RTX 3090（PyTorch DDP，`gpu-baremetal-8x3090` 共 8 块），执行 1 个真实优化步：`grad_global_norm = 0.4254595641089658` 且全有限，15.4 亿参数摘要 `84991773 -> 4aaf978f` 并在磁盘重载后逐字节一致；716 条轨迹离线重评分 0 差异。**该结果仅证明训练闭环可运行，不证明训练收益**（`single_step_claim_scope = "pipeline_operability_only_not_training_gain"`）。4 个准入训练组中有 3 个奖励方差为 0。

### Qwen2.5-7B-Instruct 48 题 × 4 臂消融

`evidence/ablation_qwen7b_4arm/` 归档了在 dev 切分上选取 24 道材料 + 24 道软件题（共 48 题 × 4 臂 = 192 条轨迹；4 × RTX 3090；推理 API 成本 `$0`；与公开盲测及正式私钥盲测均 0 重叠；192/192 离线复评分一致）的受控四臂消融。实验臂为 `bare`、`flat_log`、`dagmem`（真实 Rust `dagmem 0.1.0`）与 `full_stack`（Verifiers 网关 + SURE `parse_json_report_v3` / `check_case_conflicts` / `plan_fine_grained_reuse` + `dagmem`）。配对聚类 Bootstrap 95% CI 使用 2,000 次重采样。

| 实验臂 | 平均奖励（48 题） | 预算违规数（48 题） | 严格通过率（48 题） | 复核精确率 / 召回率 |
|---|---|---|---|---|
| `bare` | `0.3037` | `33` | `0.0000` | `0.800 / 0.954` |
| `flat_log` | `0.3804` | `26` | `0.1489` | `0.890 / 0.963` |
| `dagmem` | `0.3679` | `35` | `0.0851` | `0.899 / 0.982` |
| `full_stack` | `0.4716` | `2` | `0.1915` | `1.000 / 1.000` |

配对平均奖励差值（95% 配对聚类 Bootstrap 置信区间）：

- `full_stack − bare`：`+0.1679 [+0.0967, +0.2314]`
- `full_stack − flat_log`：`+0.0912 [+0.0214, +0.1527]`
- `full_stack − dagmem`：`+0.1038 [+0.0580, +0.1531]`

分域拆解：材料域（24 题）中，`dagmem − flat_log` 为 `+0.0694 [+0.0399, +0.0972]`，`full_stack` 平均奖励达 `0.3559`、不必要改判率为 `0.0%`；软件域（24 题）中，单用 `dagmem` 仍触发 `35` 次预算违规（平均奖励 `0.4039`），叠加 Verifiers 网关与 SURE 内容指纹细粒度复用后，预算违规降至 `2` 次，平均奖励升至 `0.5924`，严格通过率 `9/23 = 39.1%`（`bare` 为 `0/23`）。

### P6.2 指标勘误：`strict_pass_rate` 与 `mean_reward` 的区别

历史文件 `evidence/P6.2/01/{results.json, blind_comparison.json, eval_base_report.json, eval_step1_report.json}` 被原样保留、未作修改。它们由 P7.1 修复前的 `recheck.training.rl_loop._p62_summary_metric_block` 生成，该函数曾把 `metrics["episode_reward"]` 同时填入 `strict_pass_rate` 与 `mean_reward`，因此这些历史文件里的 `strict_pass_rate` 字段**等于 `mean_reward`，并不是严格通过率**。

对全部 700 条已保存轨迹（`evidence/P6.2/01/eval_base_episodes.jsonl` 与 `eval_step1_episodes.jsonl`，每个检查点 350 条有效且未排除的 episode）做精确离线重算，得到：

| 指标 | base | step1 | 说明 |
|---|---|---|---|
| 真正严格通过率 `strict_pass_rate`（按 `outcome.perfect`） | `0/350 = 0.0` | `0/350 = 0.0` | 两阶段全部 claim 均得满分的 episode 占比 |
| 部分得分 episode 数（`final_reward > 0`） | `19/350` | `114/350` | 材料 `19 -> 19`；软件 `0 -> 95` |
| 平均奖励 `mean_reward` | `0.008095238095238096`（约 `0.0081`） | `0.14416666666666667`（约 `0.1442`） | 封顶后部分得分的平均值 |

当前代码已修复：`strict_pass_rate` 严格按 `outcome.perfect` 计算并带回归测试；交付包 `results_table.{json,csv,md}` 分别报告重算后的真实 `strict_pass_rate` 与非零奖励计数，以及来自 `evidence/P6.2/01/results.json` 的逐字 `mean_reward`。该勘误作为 `L14` 写入 `limitations_and_known_issues.md`。

### 其他重要边界

- 所有公开证据使用 `public_test` 切分密钥；正式盲测密钥仅由评审方通过文件环境变量 `RECHECK_GRADER_SPLIT_KEY_FILE` 提供，缺失时抛出 `RECHECK_E_MISSING_FORMAL_SPLIT_KEY` 失败关闭，绝不回退到测试密钥。
- 可选产物（锁定 Verifiers wheel、dagmem 0.1.0、SURE 0.1.2）不随干净离线克隆提供，对应标记测试被核心命令取消选择，显式选中但缺失时失败而非跳过。
- macOS 受限沙箱可能阻止回环 HTTP 绑定或访问特定临时目录；全栈集成证据在 `work-server`（Linux）采集，macOS 覆盖核心套件。
- P4.1 记忆消融是确定性脚本化 harness 研究（60 个情景），其 missed-recheck 比例（dagmem `0.2222`、flat-log `0.6111`、no-memory `1.0`）验证投影正确性与受控记忆接口，不代表真实模型学习效果。
- P3.2 真实 harness 实时证据需要外部 CLI 与凭据；离线目录只能运行确定性模拟控制流与脱敏离线重放路径。
- 发布与公开决策属于用户；仓库仅包含本地提交，不做 push/publish。发布候选必须通过全部 P0–P7.1 门禁，并在同一候选 SHA 上完成独立评审复现。

完整局限清单见交付包中的 `limitations_and_known_issues.md`（含 `L01`–`L14`）。

## 正式盲测私钥隔离规则与发布边界

- `recheck-split-v1` 使用 HMAC-SHA256 密钥。公开开发与证据工作流使用明确标注的 `public_test` 密钥。
- 正式盲测密钥只由独立评审方持有；从不存入仓库、CLI 参数、日志、清单、证据包或求解器环境。缺失时以 `RECHECK_E_MISSING_FORMAL_SPLIT_KEY` 失败关闭，不存在回退到测试密钥的路径；命令行也不接受密钥字节。
- 正式盲测输入与答案始终隔离在评审方一侧；公开证据包中 `formal_blind_key_in_public_evidence` 恒为 `false`。
- 仓库通过本地提交版本化；项目工具不会 push 或发布任何内容。发布候选需通过全部 P0–P7.1 门禁及同一候选 SHA 上的独立评审复现。
