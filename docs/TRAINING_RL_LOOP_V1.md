# Real Single-Step RL Training Loop (P6.2)

`recheck.training.rl_loop` implements the P6.2 real training closed loop and
deterministic blind re-evaluation.  Core `recheck` remains offline-installable
with zero `torch` / `transformers` / `verifiers` hard imports; every GPU or
Transformers import is lazy inside `TorchPolicyBackend`.

## CLI

```bash
# Real single-step RL loop (four GPUs via torchrun, e.g. CUDA_VISIBLE_DEVICES=4,5,6,7)
torchrun --nproc_per_node=4 --standalone -m recheck.training.rl_loop train-step \
  --out-dir <dir> --backend torch --local-files-only \
  --model-id Qwen/Qwen2.5-1.5B-Instruct --gpu-count 4 \
  --max-candidate-groups 16

# Deterministic greedy blind evaluation of base / step_1 on the public_test blind slice
torchrun --nproc_per_node=4 --standalone -m recheck.training.rl_loop eval-blind \
  --out-dir <eval-dir> --backend torch --local-files-only \
  --checkpoint base --gpu-count 4

torchrun --nproc_per_node=4 --standalone -m recheck.training.rl_loop eval-blind \
  --out-dir <eval-dir> --backend torch --local-files-only \
  --checkpoint step_1 --train-out-dir <dir> --gpu-count 4

# Reviewer-held-out slice without exposing the formal split key
python -m recheck.training.rl_loop eval-blind --checkpoint step_1 \
  --checkpoint-path <dir>/checkpoints/ckpt_p62_step1 \
  --out-dir <eval-dir> --scenario-ids-file <scenario_ids.json>

# Offline mock backend (offline tests / smoke only)
python -m recheck.training.rl_loop train-step --backend mock --out-dir <dir>
python -m recheck.training.rl_loop eval-blind --backend mock --checkpoint base \
  --out-dir <dir> --scenario-ids-file <scenario_ids.json>
```

The frozen config `prime_rl_recheck_v1.toml` and `TRAINING_CONFIG_SHA256` are
not modified; `--gpu-count 4` / `CUDA_VISIBLE_DEVICES=4,5,6,7` select the
runtime GPU allocation while the frozen config records host capacity.

## Minimal tool harness

`MinimalToolHarness` drives the real frozen `materials` and `software`
scenarios:

- **Stage 1 isolation**: only public Stage-1 data is rendered into the prompt;
  Stage-2 revision details are released solely after `seal_stage1`.
- **Materials tools**: `fetch_instrument_report(instrument_id)` enforces
  per-stage hard budgets, returns authentic initial / revised report values and
  versions, and emits canonical SHA-256 `ToolOperation` receipts.
- **Software tools**: `inspect_sure_report` / `run_check(check_id)` enforce
  stage and total check budgets through the real `SoftwareCheckGateway` and
  emit canonical SHA-256 `ToolOperation` receipts.
- **Strict post-seal grading**: real `grade_materials_episode_outcome` /
  `grade_software_episode` are invoked only after both stages are sealed.
  Reward = `0.5 * stage1_strict_pass + 0.5 * stage2_strict_pass` with
  `RewardComponent("stage1_strict_pass", s1, 0.5)` and
  `RewardComponent("stage2_strict_pass", s2, 0.5)`.

## Raw stream, admission and proofs

- Sampling uses custom token-by-token loops over HuggingFace
  `PreTrainedModel` with KV cache and `torch.no_grad()`.  Prompt chunks are
  encoded with explicit roles (`system`, `template`, `user`, `tool`) with
  `loss_mask=0`, `logprob_present=False`, `behavior_logprobs=0.0`.
  Assistant tokens are sampled at temperature `T=0.8` with exact
  `log_softmax(logits_fp32 / T)` behavior logprobs (top_p=1.0, no truncation)
  and recorded as `assistant_sampled`, `loss_mask=1`, `logprob_present=True`.
- Every rollout group passes P6.1's real `GroupAdmissionGate`; rejected groups
  are written to `quarantine.jsonl` and counted by `admission_rejection_rate`.
  Up to `--max-candidate-groups` strictly `train`-split groups are scanned
  until `batch_size=4` admitted groups include at least one non-zero reward
  variance group; zero-variance groups are reported transparently.
- `compute_grpo_advantages` computes population-std group-relative advantages.
- `verify_logprob_position_alignment` runs a full teacher-forced pre-update
  forward pass and compares every sampled position's forward logprob with the
  recorded behavior logprob (tolerance `1e-3`).
- `verify_masked_token_exclusion` proves structurally that all
  `system`/`user`/`tool`/`template`/`reviewer` tokens have `loss_mask=0`, and
  empirically perturbs masked prediction logits by `+10.0`, asserting
  `abs(loss_base - loss_perturbed) == 0.0`, masked-logit gradient exactly
  `0.0`, and sampled-logit gradient `> 0.0`.
- The clipped GRPO policy-gradient objective is computed only on
  `loss_mask == 1` tokens; gradients are averaged across ranks with
  `torch.distributed.all_reduce` when `world_size > 1`.  Model weights stay
  `torch.float32` with gradient checkpointing; AdamW optimizer moments are
  CPU-offloaded to keep the 4x RTX 3090 working set comfortably below 24 GiB.
- `train-step` records pre/post parameter digests, saves
  `checkpoints/ckpt_p62_step1` in safetensors format, reloads it in a clean
  model instance and asserts digest equality, and registers
  `EvidenceNode -> TrajectoryNode -> BatchNode -> CheckpointNode`
  (`ckpt_p62_base -> ckpt_p62_step1`) in `lineage.sqlite3` with release
  verification.

## Artifacts

`train-step` writes `train_step_report.json`, `quarantine.jsonl`,
`admitted_batch_manifest.json`, `admission_report.json`,
`episodes_train.jsonl`, `lineage.sqlite3` and
`checkpoints/ckpt_p62_step1/`.

`eval-blind` writes `eval_blind_report.json`, `episodes.jsonl` and
`episodes/<scenario_id>.json`.  P5.1 metrics are reported overall and by
domain (`materials`, `software`) with the summary keys `strict_pass_rate`,
`false_accept_rate`, `recheck_precision`, `recheck_recall`,
`revision_accuracy`, `unnecessary_change_rate`, `decidable_coverage`,
`avg_tool_calls`, `exception_rate`, `mean_reward`.  Every episode record can be
independently re-graded offline via `regrade_episode_record`; exported records
contain no private gold and never contain or require a formal split key.
Single-step success only proves pipeline operability, not training gain
(`single_step_claim_scope = "pipeline_operability_only_not_training_gain"`).
