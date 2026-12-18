# Recheck 架构说明与规范索引

> **语言**：简体中文（本文件） | [English](ARCHITECTURE.md) | [中文 README](../README.zh-CN.md) | [使用手册](USER_GUIDE.zh-CN.md) | [CLI 参考](CLI_REFERENCE.zh-CN.md) | [示例](../examples/README.md)

本文说明 Recheck 的系统分层、跨层设计不变量、源码目录结构，以及 14 份规范文档 `docs/*_V1.md` 的阅读索引。

## 1. 系统架构图

```text
+-----------------------------------------------------------------------------------+
|                              交付与可复现层 DELIVERY                              |
|  recheck.delivery.repro_demo | recheck.delivery.viz | package | leak scan | examples/ |
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|                    训练准入、数据血缘与 RL 闭环 TRAINING                          |
|  recheck.training.lock      (prime-rl + verifiers 栈锁定与冻结配置)               |
|  recheck.training.admission (严格整组准入、9 类隔离原因码)                        |
|  recheck.training.lineage   (SQLite WAL 血缘、撤销传播与发布门禁)                 |
|  recheck.training.rl_loop   (P6.2 单步 RL 闭环 + eval-blind + 真实 strict 指标)   |
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|                       冻结评测与受控实验 FROZEN EVAL                              |
|  recheck.eval.datasets  (1,800 个双域情景、900 个原子组)                          |
|  recheck.eval.manifest  (recheck-split-v1 60/20/20、切分隔离、正式密钥)           |
|  recheck.eval.grading   (材料/软件评分适配、只信任网关回执)                       |
|  recheck.eval.metrics   (结构化指标、零分母 NA、异常记账)                         |
|  recheck.eval.anticheat (6 种策略、false-accept 封顶、判据)                       |
|  recheck.experiments.*  (cohort、预算保护、网关、runner、p52_analysis)            |
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|                接管控制、真实 HARNESS 与记忆层 CONTROL/MEMORY                    |
|  recheck.control.*      (pause/inspect/inject/review/takeover/resume/fork、       |
|                         控制回执、可移植快照/差异、模拟 harness)                  |
|  recheck.harness.*      (能力预检、真实 claude/codex/pi 适配器、回环控制网关、    |
|                          stdio MCP、脱敏)                                         |
|  recheck.memory.*       (no-memory / flat-log / 真实 dagmem 投影与三臂消融)      |
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|                       领域任务与独立裁判 DOMAINS/GRADERS                          |
|  recheck.domains.materials (Stage1View、封存->释放、预算工具网关、               |
|                              fractions.Fraction 精确算术、六变体)                 |
|  recheck.grading.materials (独立私有 grader，只读取网关回执)                      |
|  recheck.domains.software  (SURE JsonReport v3、固定检查回执、修复契约、          |
|                              细粒度复用、工作卷大小写敏感性)                      |
|  recheck_materials         (Verifiers 原生 Taskset/Task/Env/MCP Toolset 插件)     |
|  recheck.runners.*         (材料运行时、Trace 导出、离线冷启动重评分)             |
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|                   核心：SQLITE WAL 事件账本与依赖图 CORE                          |
|  recheck.core.ledger    (事件、内容寻址对象、outbox、租约、epoch、                |
|                          幂等、硬预算、故障恢复、状态视图重建)                    |
|  recheck.core.graph     (事件溯源依赖图：observed/declared/verified 边、          |
|                          visibility x validity x recheck 正交、游标回放、         |
|                          保守作用域扩展)                                          |
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|                      冻结协议与切分 PROTOCOL (v1.0.0)                             |
|  recheck.protocol.*     (严格 pydantic 模型、JSON Schema、规范 JSON、             |
|                          recheck-split-v1 HMAC-SHA256 切分、密钥失败关闭)         |
+-----------------------------------------------------------------------------------+
```

数据自下而上流动：上层只消费不可变协议模型与账本/图原语；底层从不导入可选集成或上层实验代码。

交付层还提供 `recheck.delivery.viz`（`recheck viz` / `python -m recheck.delivery.viz`）：仅依赖 Python 标准库 + 核心 `recheck`，只读加载脱敏 P7.1 示例与可选 ablation_qwen7b_4arm / P5.2 / P4.1 / P6.2 产物，输出单个自包含离线 HTML（内联 CSS、内联 SVG、内联 JavaScript、脱敏并脚本转义 JSON，零外部 URL）。视图 D 通过 `_recompute_p62_episode_pass_stats` 按 `outcome.perfect` 重算真实 P6.2 `strict_pass_rate`，不使用历史别名字段；若输出泄漏扫描非零则失败关闭。

## 2. 核心设计不变量

1. **阶段隔离与封存**：第一阶段只暴露 `Stage1View`；只有在提交与不可变 `Stage1Seal` 匹配后才释放第二阶段。封存提交哈希与视图哈希绑定握手，未来修订、隐藏答案与私有真值绝不进入公开输入。
2. **不可变 runner 回执**：grader 只信任 runner 侧工具/检查网关产生的回执，绝不信任模型提交中自报的工具调用、回执、复核集合或证据 ID；伪造尝试会被拒绝并计数。
3. **原子 SQLite WAL 预算**：预算初始化、预留、扣减、幂等回执重放、租约/epoch 校验和 outbox 写入都在原子 SQLite WAL 事务中完成；超预算请求以 `RECHECK_E_BUDGET_EXCEEDED` 失败且不新增任何事件。
4. **缺失密钥/可选二进制即失败关闭**：`formal_blind` 缺少 `RECHECK_GRADER_SPLIT_KEY_FILE` 时抛出 `RECHECK_E_MISSING_FORMAL_SPLIT_KEY`，绝不回退到公开测试密钥；请求可选路径但缺少 `RECHECK_DAGMEM_BIN`、`RECHECK_SURE_BIN` 或锁定 Verifiers wheel 时显式失败，绝不跳过。
5. **可见性、有效性与复核状态正交**：依赖图节点独立跟踪 `visibility`（`active`/`archived`）、`validity`（含版本 `supersedes`）以及派生的 `needs_recheck`/`recheck_reasons`。归档只把节点从默认可见性中隐藏，不抹除其传播语义。
6. **Epoch 栅栏与租约归属**：takeover/resume/pause 会推进 epoch 并撤销/授予租约；携带陈旧 epoch 或租约的动作以 `RECHECK_E_EPOCH_STALE` 拒绝，且不产生任何状态变化。
7. **事件溯源确定性**：账本状态视图、依赖图快照与历史游标都是有序事件流的纯函数；从事件重建的结果必须与在线视图在字节与规范摘要上完全一致。
8. **切分隔离**：`recheck-split-v1` 按原子组执行 60/20/20 train/dev/blind 切分；冻结 manifest 强制跨切分复用校验与公开/私有非泄漏检查。

## 3. 源码树结构

```text
src/
├── recheck/
│   ├── cli.py                      # `recheck` CLI：doctor、schema export、validate、demo、viz、control
│   ├── doctor.py                   # 离线环境与固定版本诊断
│   ├── pins.py                     # 上游仓库固定 commit
│   ├── verifiers_lock.py           # 锁定 Verifiers wheel 元数据与校验
│   ├── protocol/                   # 核心模型、Schema、规范 JSON、错误、切分、写入器
│   ├── core/                       # ledger.py、graph.py、objects.py、outbox.py、lease.py、view.py、models.py
│   ├── domains/
│   │   ├── materials/              # scenario.py、exact.py、environment.py、models.py
│   │   └── software/               # json_report.py、checkers.py、repair_contract.py、
│   │                               # sure_cli.py、workspace_case.py、control_reuse.py、fixtures.py
│   ├── grading/materials.py        # 独立私有材料 grader
│   ├── control/                    # controller.py、harness.py、simulation.py、store.py、workspace.py、models.py
│   ├── harness/                    # capabilities.py、adapter.py、gateway.py、gateway_client.py、
│   │                               # mcp_adapter.py、external.py、flow.py、redaction.py
│   ├── memory/                     # dagmem_client.py、projector.py、interface.py、arms.py、
│   │                               # ablation.py、contracts.py、scenarios.py、schema.py、independence.py
│   ├── eval/                       # datasets.py、manifest.py、grading.py、metrics.py、
│   │                               # anticheat.py、prompts.py、frozen_suite.py
│   ├── experiments/                # cohort.py、budget.py、gateway.py、gateway_client.py、
│   │                               # prompts.py、memory_context.py、runner.py、p52_analysis.py
│   ├── runners/                    # materials_runtime.py、offline.py
│   ├── training/                   # lock.py、admission.py、lineage.py、p61_audit.py、rl_loop.py、
│   │   └── configs/prime_rl_recheck_v1.toml
│   └── delivery/                   # repro_demo.py、viz.py、package.py、sanitize.py
├── recheck_materials/              # Verifiers 原生插件包（RecheckMaterialsEnv/Taskset）
examples/                           # 可运行的核心离线示例脚本
tests/                              # pytest 测试；标记：verifiers、dagmem、sure
```

## 4. 规范文档索引（`docs/*_V1.md`）

需要精确规则或数据模式时，阅读下列规范契约：

| # | 规范文档 | 何时阅读 |
|---|---|---|
| 1 | [PROTOCOL_V1.md](PROTOCOL_V1.md) | 需要冻结 v1.0.0 模型字段、严格校验、规范哈希、JSONL 写入器或 `recheck-split-v1` 规则时。 |
| 2 | [LEDGER_V1.md](LEDGER_V1.md) | 使用 `Ledger` API、故障恢复、租约/epoch、预算语义、outbox 或状态视图重建时。 |
| 3 | [DEPENDENCY_GRAPH_V1.md](DEPENDENCY_GRAPH_V1.md) | 建模证据修订、边类型、可见性/有效性/复核规则或游标历史回放时。 |
| 4 | [MATERIALS_ENV_V1.md](MATERIALS_ENV_V1.md) | 编写材料场景、封存阶段、调用工具网关或理解精确 grader 评分时。 |
| 5 | [VERIFIERS_RUNNER_V1.md](VERIFIERS_RUNNER_V1.md) | 集成锁定 Verifiers 构建、原生插件、MCP 工具集、Trace 导出或离线冷启动重评分时。 |
| 6 | [TAKEOVER_CONTROL_V1.md](TAKEOVER_CONTROL_V1.md) | 使用控制命令、回执、可移植快照/差异、交接包校验或模拟 harness 矩阵时。 |
| 7 | [HARNESS_LIVE_V1.md](HARNESS_LIVE_V1.md) | 运行真实 `claude`/`codex`/`pi` CLI、能力预检、回环网关、MCP 适配器或脱敏时。 |
| 8 | [MEMORY_V1.md](MEMORY_V1.md) | 使用记忆接口、真实 `dagmem` 投影、水位滞后保护或三臂消融时。 |
| 9 | [SOFTWARE_TASK_V1.md](SOFTWARE_TASK_V1.md) | 处理 SURE JsonReport v3、固定检查回执、修复契约、复用计划或大小写敏感性时。 |
| 10 | [FROZEN_EVAL_V1.md](FROZEN_EVAL_V1.md) | 运行冻结数据集/切分、指标、反作弊策略、false-accept 封顶或评测 manifest 时。 |
| 11 | [EXPERIMENTS_V1.md](EXPERIMENTS_V1.md) | 运行真实模型实验扫描、预算保护、配对 bootstrap 分析或离线重算表时。 |
| 12 | [TRAINING_ADMISSION_V1.md](TRAINING_ADMISSION_V1.md) | 校验训练栈锁定、整组准入/隔离、数据血缘或发布门禁时。 |
| 13 | [TRAINING_RL_LOOP_V1.md](TRAINING_RL_LOOP_V1.md) | 运行 P6.2 train-step/eval-blind 闭环、对齐/掩码证明、检查点重载或解读 P6.2 指标时。 |
| 14 | [DELIVERY_V1.md](DELIVERY_V1.md) | 复现 P7.1 演示、渲染离线交互式 `recheck viz` 报告、构建交付包或执行泄漏扫描时。 |
