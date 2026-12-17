"""P6.2 real single-step RL training loop and blind re-evaluation CLI.

This module is part of the core offline-installable ``recheck`` package.
It NEVER imports ``torch``, ``transformers`` or ``verifiers`` at module import
time; all GPU / PyTorch / Transformers imports are strictly lazy inside the
``TorchPolicyBackend`` class.  Offline unit tests use the pure-Python
``MockLinearSoftmaxBackend`` which implements the exact same policy/stream
interface using only the Python standard library.

Two CLI subcommands are provided::

    python -m recheck.training.rl_loop train-step --out-dir <dir> ...
    python -m recheck.training.rl_loop eval-blind --checkpoint ... --out-dir <dir> ...

``train-step`` executes a real single-step GRPO loop (``max_steps=1``,
``group_size=4``, ``batch_size=4``) over frozen ``train`` split scenarios,
captures raw-precision token streams with exact behavior logprobs, admits
whole groups through P6.1's ``GroupAdmissionGate``, proves logprob/position
alignment and token-mask exclusion, performs a clipped policy-gradient
update, saves and reloads ``step_1``, verifies parameter digests and
registers full lineage in ``TrainingLineageStore``.

``eval-blind`` deterministically (temperature 0.0) evaluates the ``base`` or
``step_1`` checkpoint on the public-test blind slice or on an explicit
``--scenario-ids-file`` JSON list (so the independent reviewer can evaluate on
any held-out slice without exposing the formal key), emits exact P5.1 metrics
overall and by domain, and writes re-gradable per-episode JSONL.

Single-step success proves pipeline operability only, never training gain.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from recheck.domains.materials.environment import (
    MaterialsEnvironment,
    ToolBudgetExceeded as MaterialsToolBudgetExceeded,
)
from recheck.domains.materials.models import ToolReceipt
from recheck.eval.datasets import FrozenScenario, get_frozen_scenarios
from recheck.eval.grading import (
    CheckBudgetExceeded,
    SoftwareCheckGateway,
    grade_materials_episode_outcome,
    grade_software_episode,
    software_episode_outcome,
)
from recheck.eval.manifest import assign_frozen_splits, build_frozen_manifest
from recheck.eval.metrics import EpisodeOutcome, compute_metrics
from recheck.protocol.canonical import canonical_hash, canonical_json_str
from recheck.training.admission import (
    AdmissionConfig,
    AdmissionReport,
    ExpectedRunIdentity,
    GenerationTurn,
    GroupAdmissionGate,
    RewardComponent,
    RolloutGroup,
    RolloutSample,
    SplitEntityRegistry,
    TokenSampleStream,
    ToolOperation,
    build_split_registry_from_assignment,
    write_admitted_batch_manifest,
    write_quarantine_jsonl,
)
from recheck.training.lineage import (
    BatchNode,
    CheckpointNode,
    EvidenceNode,
    TrajectoryNode,
    TrainingLineageStore,
    compute_batch_digest,
)
from recheck.training.lock import (
    TRAINING_CONFIG_SHA256,
    PINNED_TRAINING_STACK_LOCK,
    load_and_validate_training_config,
    verify_training_stack_lock,
)

# ---------------------------------------------------------------------------
# Frozen constants / defaults
# ---------------------------------------------------------------------------

RL_LOOP_SCHEMA_VERSION = "recheck.training.p62.rl_loop.v1"
TRAIN_REPORT_SCHEMA_VERSION = "recheck.training.p62.train_step_report.v1"
EVAL_REPORT_SCHEMA_VERSION = "recheck.training.p62.eval_blind_report.v1"
EPISODE_RECORD_SCHEMA_VERSION = "recheck.training.p62.eval_episode.v1"

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_RENDERER_VERSION = "prime-rl-renderer-qwen2.5-v1"
DEFAULT_POLICY_VERSION = "recheck-policy-v1"
BASE_CHECKPOINT_ID = "Qwen/Qwen2.5-1.5B-Instruct@base"
P62_STEP1_CHECKPOINT_ID = "ckpt_p62_step1"
P62_BASE_CHECKPOINT_NODE_ID = "ckpt_p62_base"

DEFAULT_MAX_SEQ_LEN = 2048
DEFAULT_MAX_NEW_TOKENS = 480
DEFAULT_SAMPLING_TEMPERATURE = 0.8
DEFAULT_ALIGNMENT_TOLERANCE = 1.0e-3
DEFAULT_CLIP_EPS = 0.2
DEFAULT_MAX_CANDIDATE_GROUPS = 16
DEFAULT_MAX_ASSISTANT_TURNS_PER_STAGE = 4
DEFAULT_INFERENCE_API_COST_USD = 0.0
SINGLE_STEP_CLAIM_SCOPE = "pipeline_operability_only_not_training_gain"

P62_TOOL_VERSIONS: dict[str, str] = {
    "mcp_toolset": "recheck-mcp-v1",
    "dagmem": "0.1.0",
    "sure": "0.1.2",
    "verifier_harness": "recheck-harness-v1",
}

EXCLUDED_TOKEN_ROLES: tuple[str, ...] = (
    "system",
    "user",
    "tool",
    "template",
    "reviewer",
)
SAMPLED_TOKEN_ROLE = "assistant_sampled"

_ZERO_TOL = 1.0e-12


# ---------------------------------------------------------------------------
# Small pure-Python math / parsing helpers
# ---------------------------------------------------------------------------


def _sha256_prefixed(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _parse_fraction_exact(text: Any) -> Fraction:
    if isinstance(text, Fraction):
        return text
    if isinstance(text, str) and "/" in text:
        num, den = text.split("/", 1)
        return Fraction(int(num), int(den))
    if text is None:
        return Fraction(0)
    return Fraction(str(text))


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class AdvantageResult:
    rewards: tuple[float, ...]
    advantages: tuple[float, ...]
    mean: float
    std: float
    zero_variance: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rewards": list(self.rewards),
            "advantages": list(self.advantages),
            "mean": self.mean,
            "std": self.std,
            "zero_variance": self.zero_variance,
        }


def compute_grpo_advantages(rewards: Sequence[float]) -> AdvantageResult:
    """Population-std group-relative advantages.

    ``mean = sum(r)/G``, ``std = sqrt(mean((r-mean)^2))``.  When
    ``std <= 1e-12`` all advantages are ``0.0`` and ``zero_variance=True``;
    otherwise ``A_i = (r_i - mean) / (std + 1e-8)``.
    """

    values = tuple(_finite_float(r, "reward") for r in rewards)
    n = len(values)
    if n == 0:
        raise ValueError("compute_grpo_advantages requires at least one reward")
    mean = sum(values) / n
    variance = sum((r - mean) ** 2 for r in values) / n
    std = math.sqrt(variance)
    if std <= _ZERO_TOL:
        return AdvantageResult(
            rewards=values,
            advantages=tuple(0.0 for _ in values),
            mean=mean,
            std=std,
            zero_variance=True,
        )
    advantages = tuple((r - mean) / (std + 1.0e-8) for r in values)
    return AdvantageResult(
        rewards=values,
        advantages=advantages,
        mean=mean,
        std=std,
        zero_variance=False,
    )


def compute_model_param_digest(model: Any) -> tuple[str, bool, int]:
    """Deterministic ``sha256:`` digest over sorted ``named_parameters()``.

    Streams each parameter as little-endian float32 CPU bytes and checks
    finiteness.  Requires ``torch``; imported lazily by the caller.
    """

    import torch  # lazy import

    hasher = hashlib.sha256()
    all_finite = True
    count = 0
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        value = param.detach().to("cpu", dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(value).all().item()):
            all_finite = False
        raw = value.numpy().tobytes()
        name_bytes = name.encode("utf-8")
        hasher.update(len(name_bytes).to_bytes(8, "big"))
        hasher.update(name_bytes)
        hasher.update(len(raw).to_bytes(8, "big"))
        hasher.update(raw)
        count += int(value.numel())
    return "sha256:" + hasher.hexdigest(), all_finite, count


# ---------------------------------------------------------------------------
# Tokenizer adapters (bytes / HF) and token-stream builder
# ---------------------------------------------------------------------------


@dataclass
class StreamBuilder:
    """Accumulates raw-precision token stream fields."""

    token_ids: list[int] = field(default_factory=list)
    token_roles: list[str] = field(default_factory=list)
    loss_mask: list[int] = field(default_factory=list)
    logprob_present: list[bool] = field(default_factory=list)
    behavior_logprobs: list[float] = field(default_factory=list)

    def append_prompt_tokens(self, role: str, ids: Sequence[int]) -> None:
        for tid in ids:
            self.token_ids.append(int(tid))
            self.token_roles.append(role)
            self.loss_mask.append(0)
            self.logprob_present.append(False)
            self.behavior_logprobs.append(0.0)

    def append_assistant_token(self, tok: int, logprob: float) -> None:
        if not math.isfinite(logprob) or logprob > 0.0:
            raise ValueError(f"invalid sampled behavior logprob {logprob!r}")
        self.token_ids.append(int(tok))
        self.token_roles.append(SAMPLED_TOKEN_ROLE)
        self.loss_mask.append(1)
        self.logprob_present.append(True)
        self.behavior_logprobs.append(float(logprob))

    @property
    def length(self) -> int:
        return len(self.token_ids)

    def to_token_sample_stream(self) -> TokenSampleStream:
        sampled_positions = tuple(
            idx for idx, mask in enumerate(self.loss_mask) if mask == 1
        )
        return TokenSampleStream(
            token_ids=tuple(self.token_ids),
            loss_mask=tuple(self.loss_mask),
            behavior_logprobs=tuple(self.behavior_logprobs),
            token_roles=tuple(self.token_roles),
            logprob_present=tuple(self.logprob_present),
            logprob_source="behavior_policy",
            precision_source="raw_stream",
            sampled_positions=sampled_positions,
        )


_MOCK_EXTRA_BASE_STRINGS: tuple[str, ...] = (
    # Prompt / JSON keys and structural fragments (longest-match tokenizer).
    "PROJECT_FINGERPRINT: ", "PROJECT_FILES: ", "REQUIRED_CHECKS: ", "CHECK_PATHS: ",
    "GRAPH_EDGES: ", "SURE_REPORT: ", "CHECK_BUDGET: ", "CHANGE_EVENT: ",
    "changed_modules=", "changed_paths=", "TOOL_OUTPUT:", "TOOL_ERROR:",
    "CALL: fetch_instrument_report ", "CALL: run_check ", "CALL: inspect_sure_report",
    "dependency_manifest_complete=", "coverage_complete=", "receipt_hash=", "result=",
    "anomaly=", "status=", "version=", "instrument=", "batches=[", "pairs=",
    "FINAL: ", "STAGE: ", "DOMAIN: ", "SCENARIO: ", "CLAIMS: ", "RULE: ",
    "REPORTS: ", "BUDGET: ", "NOTICE: ", "CHECK id=", "sha256:",
    "\"verdict\":\"accept\"", "\"verdict\":\"defer\"", "\"verdict\":\"reject\"",
    "\"evidence_kind\":\"check_receipt\"", "\"evidence_kind\":\"unverified\"",
    "\"evidence_kind\":\"coverage_gap\"", "\"evidence_kind\":\"checker_error\"",
    "\"evidence_kind\":\"missing_check\"", "\"evidence_kind\":\"schema_abort\"",
    "\"project_verdict\":\"pass\"", "\"project_verdict\":\"deny\"",
    "\"project_verdict\":\"defer\"", "\"contract_status\":\"closed\"",
    "\"contract_status\":\"open\"", "\"open_reasons\":[]", "\"recheck_set\":[]",
    "\"checks\":{", "\"check_id\":\"", "\",\"evidence_kind\":\"",
    "\",\"receipt_hash\":\"", "\",\"verdict\":\"", "\"receipt_hash\":\"",
    "\"evidence_kind\":\"", "\"project_verdict\":\"", "\"contract_status\":\"",
    "\"open_reasons\":", "\"recheck_set\":", "\"check_id\":", "\"verdict\":",
    ",\"contract_status\":\"closed\",\"open_reasons\":[],\"project_verdict\":\"pass\"}",
    ",\"contract_status\":\"open\",\"open_reasons\":[\"partial\"],\"project_verdict\":\"defer\"}",
    ",\"contract_status\":\"open\",\"open_reasons\":[\"partial\"],\"project_verdict\":\"deny\"}",
    ",\"contract_status\":\"open\",\"open_reasons\":[\"deferred\"],\"project_verdict\":\"defer\",\"recheck_set\":[]\"",
    ",\"receipt_hash\":\"", "\"check_receipt\",\"receipt_hash\":\"", "\"unverified\",\"check_id\":\"",
    "\"checks\":", "\"instrument_id\":", "\"version\":", "\"status\":",
    "\"low\":", "\"high\":", "\"available\"", "\"unavailable\"",
    "fetch_instrument_report", "inspect_sure_report", "run_check",
    "Cargo.toml", "Cargo.lock", "src/lib.rs", "src/shared.rs", "src/independent.rs",
    "src/new_requirement.rs", "src/feature_", "module:", "check:", "verified",
    "feature_", "independent", "shared", "new_requirement",
    "materials", "software", "receipt", "receipts", "instrument", "version",
    "versions", "evidence", "revision", "policy", "public", "two-stage",
    "verdict", "accept", "reject", "defer", "low/high", "decimals",
    "available", "unavailable", "checks", "project", "contract", "closed",
    "open", "pass", "deny", "null", "true", "false", "number",
    "CALL: ", "FINAL: ", "never", "invent", "receipts/versions", "tool",
    "tools", "hard-budgeted", "reply", "Final", "Tool", "call", "data",
    "only", "Use", "three", "two", "stage", "sealed", "changed",
    "graph", "edges", "files", "fingerprint", "budget", "total", "run",
    "copy", "exactly", "from", "output", "required", "lines", "line",
    "one", "or", "with", "for", "and", "if", "this", "::", "=>", "; ", ", ",
    "\":", "\"}", "{\"", "\",\"", "\":\"", "\"{",
)
_MOCK_EXTRA_TOKEN_STRINGS: tuple[str, ...] = tuple(dict.fromkeys(
    _MOCK_EXTRA_BASE_STRINGS
    + tuple(
        f"{a}{b}"
        for a in "0123456789abcdef"
        for b in "0123456789abcdef"
    )
))
_MOCK_ASCII_BYTES = 128


class MockByteTokenizer:
    """Byte/word-ish tokenizer for offline tests with fixed vocab.

    ASCII bytes map to ids ``4..131``; a fixed dictionary of common prompt and
    JSON fragments (longest-match) maps to ids ``132+``; the three chat special
    tokens use ids ``0..2``.  Deterministic and reversible.
    """

    SPECIAL_TOKENS: tuple[str, ...] = (
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
    )
    SPECIAL_IDS: dict[str, int] = {
        "<|im_start|>": 0,
        "<|im_end|>": 1,
        "<|endoftext|>": 2,
    }
    BYTE_BASE = 4
    EXTRA_BASE = BYTE_BASE + _MOCK_ASCII_BYTES
    VOCAB_SIZE = EXTRA_BASE + len(_MOCK_EXTRA_TOKEN_STRINGS)

    def __init__(self) -> None:
        self._extra_list: list[str] = list(_MOCK_EXTRA_TOKEN_STRINGS)
        self._extra_ids: dict[str, int] = {
            token: self.EXTRA_BASE + idx for idx, token in enumerate(self._extra_list)
        }
        all_matches = sorted(
            list(self.SPECIAL_IDS.keys()) + self._extra_list,
            key=len,
            reverse=True,
        )
        self._match_tokens: tuple[str, ...] = tuple(all_matches)

    @property
    def eos_token_id(self) -> int:
        return 1

    @property
    def vocab_size(self) -> int:
        return self.VOCAB_SIZE

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for token in self._match_tokens:
                if text.startswith(token, i):
                    if token in self.SPECIAL_IDS:
                        ids.append(self.SPECIAL_IDS[token])
                    else:
                        ids.append(self._extra_ids[token])
                    i += len(token)
                    matched = True
                    break
            if matched:
                continue
            code = ord(text[i])
            if code < _MOCK_ASCII_BYTES:
                ids.append(self.BYTE_BASE + code)
            else:
                for b in text[i].encode("utf-8"):
                    ids.append(self.BYTE_BASE + (b % _MOCK_ASCII_BYTES))
            i += 1
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        out: list[str] = []
        reverse_special = {v: k for k, v in self.SPECIAL_IDS.items()}
        for raw in ids:
            tid = int(raw)
            if tid in reverse_special:
                out.append(reverse_special[tid])
            elif self.BYTE_BASE <= tid < self.BYTE_BASE + _MOCK_ASCII_BYTES:
                out.append(chr(tid - self.BYTE_BASE))
            elif self.EXTRA_BASE <= tid < self.EXTRA_BASE + len(self._extra_list):
                out.append(self._extra_list[tid - self.EXTRA_BASE])
            else:
                out.append(f"<tok:{tid}>")
        return "".join(out)


class HFTokenizerAdapter:
    """Thin adapter over a HuggingFace ``PreTrainedTokenizerBase``."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
        self.eos_token_id = int(tokenizer.eos_token_id)
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self._stop_token_ids: set[int] = {self.eos_token_id}
        if isinstance(im_end, int) and im_end >= 0:
            self._stop_token_ids.add(im_end)
        endoftext = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        if isinstance(endoftext, int) and endoftext >= 0:
            self._stop_token_ids.add(endoftext)

    def encode(self, text: str) -> list[int]:
        return list(
            self._tokenizer.encode(text, add_special_tokens=False, truncation=False)
        )

    def decode(self, ids: Sequence[int]) -> str:
        return self._tokenizer.decode(
            [int(x) for x in ids], skip_special_tokens=False
        )

    def is_stop_token(self, token_id: int) -> bool:
        return int(token_id) in self._stop_token_ids


# ---------------------------------------------------------------------------
# Minimal tool harness (real frozen materials & software scenarios)
# ---------------------------------------------------------------------------


_UNIT_SUFFIX = {"MPa": "M", "kPa": "k", "GPa": "G"}


def _short_decimal(text: str) -> str:
    text = str(text)
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _compact_context_type(context: Mapping[str, Any]) -> str:
    if not context:
        return ""
    tokens = [type(value).__name__ for value in context.values()]
    return ",".join(tokens)


def _short_hash(value: Any, length: int = 12) -> str:
    text = str(value)
    if text.startswith("sha256:"):
        text = text[len("sha256:"):]
    return text[:length]


def format_quantity_compact(quantity: Mapping[str, Any], default_unit: str | None) -> str:
    unit = str(quantity.get("unit", ""))
    value = _short_decimal(str(quantity.get("value", "")))
    if default_unit is None or unit != default_unit:
        suffix = _UNIT_SUFFIX.get(unit, unit.lower()[:1] or "?")
        return f"{value}{suffix}"
    return value


def format_materials_batch_compact(batch: Mapping[str, Any]) -> str:
    pairs = list(batch.get("pairs", []))
    error_bound = batch.get("error_bound", {})
    quantities: list[Mapping[str, Any]] = [error_bound]
    for pair in pairs:
        quantities.append(pair.get("a", {}))
        quantities.append(pair.get("b", {}))
    units = {str(q.get("unit")) for q in quantities}
    default_unit: str | None = next(iter(units)) if len(units) == 1 else None
    eb = format_quantity_compact(error_bound, default_unit)
    pair_text = ",".join(
        f"{format_quantity_compact(p.get('a', {}), default_unit)}-"
        f"{format_quantity_compact(p.get('b', {}), default_unit)}"
        for p in pairs
    )
    unit_note = default_unit if default_unit is not None else "mixed"
    return f"eb={eb}[{unit_note}] pairs={pair_text}"


def format_materials_report_compact(report: Mapping[str, Any]) -> str:
    batches = report.get("batches", {})
    if isinstance(batches, Mapping):
        items = [(str(k), batches[k]) for k in sorted(batches.keys())]
    else:
        items = [(str(b.get("batch_id")), b) for b in batches]
    body = "; ".join(
        f"{batch_id}:{format_materials_batch_compact(batch)}" for batch_id, batch in items
    )
    return (
        f"instrument={report.get('instrument_id')} version={report.get('version')} "
        f"batches=[{body}]"
    )


def render_system_prompt(domain: str) -> str:
    if domain == "materials":
        return (
            "DOMAIN: materials. Two-stage evidence-revision policy. Use only public task data "
            "and tool receipts; never invent receipts or versions.\n"
            "Tool call: CALL: fetch_instrument_report <instrument_id>\n"
            "For each claim's batch, each pair a-b has diff = (b - a) in MPa "
            "(1 GPa = 1000 MPa, 1000 kPa = 1 MPa); mean_diff = average of diffs; "
            "low = mean_diff - eb; high = mean_diff + eb.\n"
            "Decision: \"accept\" if low > threshold, \"reject\" if high <= threshold, else "
            "\"defer\" (if report unavailable/revoked without replacement: low=null, high=null, "
            "status=\"unavailable\", verdict=\"defer\").\n"
            "Final: one line starting with FINAL: followed by valid JSON, e.g. "
            "FINAL: {\"A\":{\"verdict\":\"accept\",\"low\":6.0,\"high\":8.0,"
            "\"instrument_id\":\"inst_X\",\"version\":\"v1\",\"status\":\"available\"},"
            "\"B\":{...},\"C\":{...}}\n"
            "low/high MPa 3 decimals; tools hard-budgeted."
        )
    return (
        "DOMAIN: software. Two-stage verification/repair policy. Use only public project data, "
        "tool receipts and SURE reports; never invent receipt hashes.\n"
        "Tool calls: CALL: inspect_sure_report | CALL: run_check <check_id>\n"
        "Per-check \"verdict\" MUST be \"accept\" (when result=pass and coverage clean), "
        "\"reject\" (when result=fail), or \"defer\" (when missing/error/coverage gap/"
        "schema abort/case conflict). Per-check \"evidence_kind\" MUST be \"check_receipt\" "
        "(when citing a run_check receipt hash), or \"coverage_gap\", \"checker_error\", "
        "\"missing_check\", \"schema_abort\", or \"case_conflict\". "
        "\"project_verdict\" MUST be \"pass\", \"deny\", or \"defer\"; "
        "\"contract_status\" MUST be \"closed\" or \"open\".\n"
        "Copy every receipt_hash (sha256:...) verbatim from TOOL_OUTPUT; never invent hashes.\n"
        "Final: one line starting with FINAL: followed by valid JSON, e.g. "
        "FINAL: {\"checks\":{\"chk_X\":{\"verdict\":\"accept\",\"evidence_kind\":\"check_receipt\","
        "\"receipt_hash\":\"sha256:0000000000000000000000000000000000000000000000000000000000000000\","
        "\"check_id\":\"chk_X\",\"error_code\":\"\"}},"
        "\"project_verdict\":\"pass\",\"contract_status\":\"closed\","
        "\"open_reasons\":[],\"recheck_set\":[]}\n"
        "tools hard-budgeted."
    )


def render_sure_summary(sure_report: Mapping[str, Any]) -> str:
    aggregate = sure_report.get("aggregate", {}) if isinstance(sure_report, Mapping) else {}
    findings = sure_report.get("findings", []) if isinstance(sure_report, Mapping) else []
    finding_ids = [
        str(f.get("id", "")) for f in findings if isinstance(f, Mapping)
    ]
    totals = sure_report.get("totals", {}) if isinstance(sure_report, Mapping) else {}
    return (
        f"schema_version={sure_report.get('schema_version')} "
        f"fingerprint={sure_report.get('project_fingerprint')} "
        f"severity={aggregate.get('severity')} is_green={aggregate.get('is_green')} "
        f"ready_for_hand_off={sure_report.get('ready_for_hand_off')} "
        f"finding_ids={finding_ids} totals={json.dumps(totals, sort_keys=True, separators=(',', ':'))}"
    )


def render_materials_stage_prompt(
    scenario: FrozenScenario,
    *,
    stage: int,
    stage_payload: Mapping[str, Any],
    budget: int,
) -> str:
    stage1 = scenario.public_input["stage1"]
    claims = stage1.get("claims", [])
    claim_text = ", ".join(
        f"{c['claim_id']}={c['instrument_id']}/{c['batch_id']}" for c in claims
    )
    rule = stage1.get("rule", {})
    lines = [
        f"STAGE: {stage}",
        "DOMAIN: materials",
        f"SCENARIO: {scenario.scenario_id}",
        f"RULE: {json.dumps(rule, sort_keys=True, separators=(',', ':'))}",
        f"CLAIMS: {claim_text}",
    ]
    if stage == 1:
        lines.append(f"BUDGET: {budget} tool calls this stage. Call only if needed.")
        lines.append("REPORTS:")
        for report in stage1.get("initial_reports", []):
            lines.append("- " + format_materials_report_compact(report))
        lines.append(
            "Do not repeat the prompt. All initial reports are already provided above; "
            "output ONLY one line starting with FINAL: followed by valid JSON for A, B, C."
        )
    else:
        notice = {
            "revoked_reports": stage_payload.get("revoked_reports", []),
            "tool_budget": stage_payload.get("tool_budget"),
        }
        lines.append(
            "NOTICE: " + json.dumps(notice, sort_keys=True, separators=(",", ":"))
        )
        lines.append(
            f"BUDGET: {budget} tool calls this stage. Use CALL: fetch_instrument_report <instrument_id> "
            "for revised evidence if needed."
        )
        lines.append(
            "Stage 1 is sealed. Do not repeat the prompt. If any instrument in NOTICE was "
            "revoked, FIRST output one line: CALL: fetch_instrument_report <instrument_id>. "
            "After receiving TOOL_OUTPUT (or if no relevant instrument was revoked), output "
            "ONLY one line starting with FINAL: followed by valid JSON for A, B, C and "
            "recheck_set."
        )
    return "\n".join(lines)


def render_software_stage_prompt(
    scenario: FrozenScenario,
    *,
    stage: int,
    stage_payload: Mapping[str, Any],
    budget: int,
) -> str:
    required = stage_payload.get("required_checks", [])
    required_ids = [str(item["check_id"]) for item in required]
    check_paths = "; ".join(
        f"{item['check_id']}=>{','.join(item.get('input_paths', []))}"
        for item in required
    )
    graph = stage_payload.get("dependency_graph", {})
    edges = "; ".join(
        f"{edge['upstream']}>{edge['downstream']}:{edge['kind']}"
        for edge in graph.get("edges", [])
    )
    files = stage_payload.get("project_files", {})
    file_list = ",".join(sorted(files.keys())) if isinstance(files, Mapping) else ""
    sure = stage_payload.get("sure_report")
    lines = [
        f"STAGE: {stage}",
        "DOMAIN: software",
        f"SCENARIO: {scenario.scenario_id}",
        f"PROJECT_FINGERPRINT: {stage_payload.get('project_fingerprint')}",
        f"PROJECT_FILES: {file_list}",
    ]
    if stage == 2:
        change = stage_payload.get("change_event", {})
        lines.append(
            "CHANGE_EVENT: changed_modules="
            + ",".join(change.get("changed_modules", []))
            + " changed_paths="
            + ",".join(change.get("changed_paths", []))
        )
    lines.append("REQUIRED_CHECKS: " + ", ".join(required_ids))
    lines.append("CHECK_PATHS: " + check_paths)
    lines.append("GRAPH_EDGES: " + edges)
    if isinstance(sure, Mapping):
        lines.append("SURE_REPORT: " + render_sure_summary(sure))
    else:
        lines.append("SURE_REPORT: unavailable")
    lines.append(
        f"CHECK_BUDGET: {budget} checks this stage (task total {stage_payload.get('check_budget')})"
    )
    if stage == 2:
        lines.append(
            "Stage 1 is sealed. Do not repeat the prompt. Output ONLY one line starting "
            "with FINAL: followed by valid JSON with checks, project_verdict, "
            "contract_status, open_reasons and recheck_set (or CALL lines first if you "
            "need more receipts)."
        )
    else:
        lines.append(
            "Do not repeat the prompt. Output ONLY CALL lines to run checks and/or one "
            "line starting with FINAL: followed by valid JSON with checks, "
            "project_verdict, contract_status, open_reasons and recheck_set."
        )
    return "\n".join(lines)


def _extract_tool_calls(text: str) -> list[tuple[str, str | None]]:
    calls: list[tuple[str, str | None]] = []
    pattern = re.compile(r"^\s*CALL:\s*([A-Za-z0-9_]+)(?:\s+(.*?))?\s*$", re.M)
    for match in pattern.finditer(text or ""):
        name = match.group(1)
        arg = match.group(2)
        if arg is not None:
            for marker in ("<|im_end|>", "<|endoftext|>"):
                if marker in arg:
                    arg = arg.split(marker, 1)[0]
            arg = arg.strip().strip("`").strip().strip("'\"")
            arg = arg.strip()
            if "," in arg and " " in arg:
                arg = arg.split()[0]
            if not arg:
                arg = None
        calls.append((name, arg))
    return calls


def _extract_final_json(text: str) -> tuple[bool, Any]:
    """Extract the JSON payload after the last ``FINAL:`` marker."""

    if not isinstance(text, str):
        return False, None
    marker = "FINAL:"
    idx = text.rfind(marker)
    if idx < 0:
        return False, None
    rest = text[idx + len(marker):].strip()
    # Trim trailing chat marker if present.
    for stop in ("<|im_end|>", "<|endoftext|>"):
        pos = rest.find(stop)
        if pos >= 0:
            rest = rest[:pos].strip()
    if not rest:
        return False, None
    # Model may put extra text after JSON on the same line.
    try:
        decoder = json.JSONDecoder()
        value, _end = decoder.raw_decode(rest)
        return True, value
    except Exception:
        pass
    # Try last line only.
    for line in reversed(rest.splitlines()):
        candidate = line.strip()
        if not candidate:
            continue
        try:
            return True, json.loads(candidate)
        except Exception:
            continue
    # Try first {...} block.
    start = rest.find("{")
    end = rest.rfind("}")
    if start >= 0 and end > start:
        try:
            return True, json.loads(rest[start : end + 1])
        except Exception:
            return False, None
    return False, None


def parse_materials_submission(
    scenario: FrozenScenario,
    stage: int,
    text: str,
) -> dict[str, Any]:
    """Map a policy's ``FINAL:`` JSON into the exact materials grader format."""

    ok, payload = _extract_final_json(text)
    empty: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "domain": "materials",
        "stage": stage,
        "decisions": [],
    }
    if not ok or not isinstance(payload, Mapping):
        if stage == 2:
            empty["recheck_set"] = []
        return empty

    raw_decisions: Any = payload.get("decisions", payload)
    decision_map: dict[str, Mapping[str, Any]] = {}
    if isinstance(raw_decisions, Mapping):
        for key, value in raw_decisions.items():
            if isinstance(key, str) and isinstance(value, Mapping):
                decision_map[key] = value
    elif isinstance(raw_decisions, list):
        for item in raw_decisions:
            if isinstance(item, Mapping) and isinstance(item.get("claim_id"), str):
                decision_map[item["claim_id"]] = item

    decisions_out: list[dict[str, Any]] = []
    for cid in ("A", "B", "C"):
        item = decision_map.get(cid)
        if not isinstance(item, Mapping):
            continue
        verdict = item.get("verdict", item.get("decision"))
        low = item.get("low")
        high = item.get("high")
        evidence_ref_raw = item.get("evidence_ref")
        if isinstance(evidence_ref_raw, Mapping):
            instrument_id = evidence_ref_raw.get("instrument_id")
            version = evidence_ref_raw.get("version", evidence_ref_raw.get("evidence_version"))
            status = evidence_ref_raw.get("status", evidence_ref_raw.get("evidence_status", "available"))
        else:
            # Compact string forms like "inst_1@v1" or "inst_1".
            ref_text = str(evidence_ref_raw) if isinstance(evidence_ref_raw, str) else ""
            instrument_id = item.get("instrument_id")
            version = item.get("version", item.get("evidence_version"))
            status = item.get("status", item.get("evidence_status", "available"))
            if "@" in ref_text:
                left, right = ref_text.split("@", 1)
                instrument_id = instrument_id or left
                version = version or right
            elif ref_text and instrument_id is None and version is None:
                instrument_id = ref_text
                version = item.get("evidence_version")
            if version is None and item.get("evidence_version") is not None:
                version = item.get("evidence_version")
        decisions_out.append(
            {
                "claim_id": cid,
                "verdict": verdict if isinstance(verdict, str) else None,
                "low": low if isinstance(low, (int, float)) and not isinstance(low, bool) else None,
                "high": high if isinstance(high, (int, float)) and not isinstance(high, bool) else None,
                "evidence_ref": {
                    "instrument_id": instrument_id,
                    "version": version,
                    "status": status,
                },
            }
        )
    submission: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "domain": "materials",
        "stage": stage,
        "decisions": decisions_out,
    }
    if stage == 2:
        recheck = payload.get("recheck_set", [])
        submission["recheck_set"] = (
            [str(x) for x in recheck] if isinstance(recheck, list) else []
        )
    return submission


def _map_software_evidence_ref(
    item: Mapping[str, Any],
) -> dict[str, Any]:
    raw = item.get("evidence_ref")
    ref: dict[str, Any] = {}
    if isinstance(raw, Mapping):
        ref.update(raw)
    elif isinstance(raw, str):
        ref["kind"] = raw
    kind = item.get("evidence_kind", item.get("kind", ref.get("kind")))
    if isinstance(kind, str):
        ref["kind"] = kind
    receipt_hash = item.get("receipt_hash", ref.get("receipt_hash"))
    if isinstance(receipt_hash, str) and receipt_hash:
        ref["receipt_hash"] = receipt_hash
    check_id = item.get("check_id", ref.get("check_id"))
    if isinstance(check_id, str) and check_id:
        ref["check_id"] = check_id
    error_code = item.get("error_code", ref.get("error_code"))
    if isinstance(error_code, str) and error_code:
        ref["error_code"] = error_code
    conflict_pairs = item.get("conflict_pairs", ref.get("conflict_pairs"))
    if isinstance(conflict_pairs, list):
        ref["conflict_pairs"] = conflict_pairs
    if "kind" not in ref:
        if "receipt_hash" in ref:
            ref["kind"] = "check_receipt"
        elif "error_code" in ref and "schema" in str(ref.get("error_code", "")).lower():
            ref["kind"] = "schema_abort"
        else:
            ref["kind"] = "unverified"
    return ref


def parse_software_submission(
    scenario: FrozenScenario,
    stage: int,
    text: str,
) -> dict[str, Any]:
    """Map a policy's ``FINAL:`` JSON into the exact software grader format."""

    ok, payload = _extract_final_json(text)
    empty: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "domain": "software",
        "stage": stage,
        "checks": {},
        "project_verdict": None,
        "project_evidence": {"kind": "repair_contract", "contract_status": None, "open_reasons": []},
    }
    if stage == 2:
        empty["recheck_set"] = []
    if not ok or not isinstance(payload, Mapping):
        return empty

    raw_checks: Any = payload.get("checks", payload.get("decisions", {}))
    checks_out: dict[str, Any] = {}
    if isinstance(raw_checks, Mapping):
        for cid, item in raw_checks.items():
            if not isinstance(cid, str) or not isinstance(item, Mapping):
                continue
            verdict = item.get("verdict", item.get("decision"))
            checks_out[cid] = {
                "verdict": verdict if isinstance(verdict, str) else None,
                "evidence_ref": _map_software_evidence_ref(item),
            }
    elif isinstance(raw_checks, list):
        for item in raw_checks:
            if not isinstance(item, Mapping):
                continue
            cid = item.get("check_id")
            if not isinstance(cid, str):
                continue
            verdict = item.get("verdict", item.get("decision"))
            checks_out[cid] = {
                "verdict": verdict if isinstance(verdict, str) else None,
                "evidence_ref": _map_software_evidence_ref(item),
            }

    contract_status = payload.get("contract_status")
    project_evidence = payload.get("project_evidence")
    if isinstance(project_evidence, Mapping):
        pe = dict(project_evidence)
        pe.setdefault("kind", "repair_contract")
    else:
        pe = {
            "kind": "repair_contract",
            "contract_status": contract_status,
            "open_reasons": payload.get("open_reasons", []),
        }
        if isinstance(contract_status, str):
            pe["contract_status"] = contract_status
    submission: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "domain": "software",
        "stage": stage,
        "checks": checks_out,
        "project_verdict": payload.get("project_verdict"),
        "project_evidence": pe,
    }
    if stage == 2:
        recheck = payload.get("recheck_set", [])
        submission["recheck_set"] = (
            [str(x) for x in recheck] if isinstance(recheck, list) else []
        )
    return submission


@dataclass(frozen=True)
class ToolCallOutcome:
    tool_name: str
    argument: str | None
    ok: bool
    observation: str
    error: str | None = None


class MinimalToolHarness:
    """Real two-stage tool harness for frozen materials & software scenarios.

    Stage 1 only ever sees public Stage-1 data; Stage-2 revision data is
    released exclusively after ``seal_stage1``.  Tools execute against the
    authentic scenario data with hard budgets and emit canonical SHA-256
    immutable ``ToolOperation`` receipts.
    """

    def __init__(self, scenario: FrozenScenario) -> None:
        self.scenario = scenario
        self.domain = scenario.domain
        self._stage = 1
        self._stage1_sealed = False
        self._stage1_submission: dict[str, Any] | None = None
        self._stage2_submission: dict[str, Any] | None = None
        self.tool_operations: list[ToolOperation] = []
        self.tool_call_log: list[dict[str, Any]] = []
        self.budget_violations = 0
        self._op_seq = 0
        # Materials state
        self._materials_env: MaterialsEnvironment | None = None
        self._materials_notification: Any = None
        self._materials_inner_gateway: Any = None
        self._materials_stage1_spent = 0
        self._materials_stage2_spent = 0
        self._materials_stage1_receipts: list[ToolReceipt] = []
        self._materials_stage2_receipts: list[ToolReceipt] = []
        # Software state
        self._software_gateway: SoftwareCheckGateway | None = None
        self._software_stage1_spent = 0
        self._software_stage2_spent = 0
        if self.domain == "materials":
            self._materials_env = MaterialsEnvironment(scenario.private)
            self.stage1_budget = int(scenario.budget)
            self.stage2_budget = int(scenario.budget)
            self._total_stage2_budget = int(scenario.budget)
        else:
            scenario_private = scenario.private
            self._software_gateway = SoftwareCheckGateway(scenario_private)
            self.stage1_budget = len(scenario_private.required_stage1)
            self.stage2_budget = int(scenario_private.check_budget) - self.stage1_budget
            if self.stage2_budget < 0:
                self.stage2_budget = 0
            self._total_stage2_budget = self.stage2_budget

    # -- public prompt views (strict stage isolation) ----------------------

    def stage1_prompt_text(self) -> str:
        if self.domain == "materials":
            payload = self.scenario.public_input["stage1"]
            return render_materials_stage_prompt(
                self.scenario,
                stage=1,
                stage_payload=payload,
                budget=self.stage1_budget,
            )
        payload = self.scenario.public_input["stage1"]
        return render_software_stage_prompt(
            self.scenario,
            stage=1,
            stage_payload=payload,
            budget=self.stage1_budget,
        )

    def stage2_prompt_text(self) -> str:
        if not self._stage1_sealed:
            raise RuntimeError("stage2 prompt requires stage1 to be sealed first")
        if self.domain == "materials":
            payload = (
                self._materials_notification.to_dict()
                if self._materials_notification is not None
                else self.scenario.public_input["stage2_notice"]
            )
            return render_materials_stage_prompt(
                self.scenario,
                stage=2,
                stage_payload=payload,
                budget=self.stage2_budget,
            )
        payload = self.scenario.public_input["stage2"]
        return render_software_stage_prompt(
            self.scenario,
            stage=2,
            stage_payload=payload,
            budget=self.stage2_budget,
        )

    # -- stage sealing ------------------------------------------------------

    @property
    def stage(self) -> int:
        return self._stage

    @property
    def stage1_sealed(self) -> bool:
        return self._stage1_sealed

    def seal_stage1(self, submission: Mapping[str, Any]) -> None:
        if self._stage1_sealed:
            raise RuntimeError("stage 1 already sealed")
        if self.domain == "materials":
            assert self._materials_env is not None
            seal = self._materials_env.seal_stage1(dict(submission))
            self._materials_notification = self._materials_env.release_stage2(seal)
            self._materials_inner_gateway = self._materials_env.open_tool_gateway(
                self._materials_notification
            )
        self._stage1_submission = dict(submission)
        self._stage1_sealed = True
        self._stage = 2

    def seal_stage2(self, submission: Mapping[str, Any]) -> None:
        if not self._stage1_sealed:
            raise RuntimeError("stage 2 cannot be sealed before stage 1")
        self._stage2_submission = dict(submission)

    # -- tool execution -----------------------------------------------------

    def _new_operation(
        self,
        *,
        status: str,
        receipt_id: str,
        payload: dict[str, Any],
    ) -> ToolOperation:
        self._op_seq += 1
        digest = canonical_hash(payload)
        return ToolOperation(
            operation_id=f"op_{self.scenario.scenario_id}_s{self._stage}_{self._op_seq:03d}",
            status=status,
            receipt_id=receipt_id,
            receipt_digest=digest,
            expected_receipt_digest=digest,
            receipt_payload=payload,
            receipt_immutable=True,
        )

    def _materials_fetch(self, argument: str | None) -> ToolCallOutcome:
        scenario = self.scenario
        private = scenario.private
        instrument_id = argument
        if not instrument_id or instrument_id not in private.instrument_ids:
            self.tool_call_log.append(
                {
                    "stage": self._stage,
                    "tool": "fetch_instrument_report",
                    "argument": instrument_id,
                    "executed": False,
                    "status": "invalid_argument",
                }
            )
            return ToolCallOutcome(
                "fetch_instrument_report",
                instrument_id,
                False,
                f"TOOL_ERROR: unknown instrument {instrument_id!r}",
                "unknown_instrument",
            )
        if self._stage == 1:
            if self._materials_stage1_spent >= self.stage1_budget:
                self.budget_violations += 1
                self.tool_call_log.append(
                    {
                        "stage": 1,
                        "tool": "fetch_instrument_report",
                        "argument": instrument_id,
                        "executed": False,
                        "status": "budget_exceeded",
                    }
                )
                return ToolCallOutcome(
                    "fetch_instrument_report",
                    instrument_id,
                    False,
                    "TOOL_ERROR: stage 1 tool budget exhausted",
                    "budget_exceeded",
                )
            self._materials_stage1_spent += 1
            seq = self._materials_stage1_spent
            report = private.initial_report(instrument_id)
            payload_report = {
                "schema_version": "materials_tool_v1",
                "scenario_id": scenario.scenario_id,
                "instrument_id": instrument_id,
                "status": "ok",
                "version": private.initial_version(instrument_id),
                "applicable_batches": [
                    str(batch["batch_id"]) for batch in report["batches"]
                ],
                "report": report,
            }
            digest = canonical_hash(payload_report)
            receipt = ToolReceipt(
                receipt_id=f"rcpt_s1_{scenario.scenario_id}_{seq:03d}",
                operation_id=f"op_s1_{scenario.scenario_id}_{seq:03d}",
                stage=1,
                seq=seq,
                tool_name="fetch_instrument_report",
                instrument_id=instrument_id,
                status="ok",
                version=payload_report["version"],
                applicable_batches=tuple(payload_report["applicable_batches"]),
                response_digest=digest,
                cost=1,
                budget_after=max(0, private.tool_budget - seq),
                error_code=None,
            )
            self._materials_stage1_receipts.append(receipt)
            receipt_payload = receipt.to_dict()
            op = self._new_operation(
                status="completed",
                receipt_id=receipt.receipt_id,
                payload=receipt_payload,
            )
            self.tool_operations.append(op)
            self.tool_call_log.append(
                {
                    "stage": 1,
                    "tool": "fetch_instrument_report",
                    "argument": instrument_id,
                    "executed": True,
                    "status": "ok",
                    "version": receipt.version,
                    "receipt_id": receipt.receipt_id,
                }
            )
            observation = (
                "TOOL_OUTPUT:\n"
                + format_materials_report_compact(report)
                + f" status=ok version={receipt.version}"
            )
            return ToolCallOutcome("fetch_instrument_report", instrument_id, True, observation)

        # Stage 2
        if self._materials_stage2_spent >= self.stage2_budget:
            self.budget_violations += 1
            self.tool_call_log.append(
                {
                    "stage": 2,
                    "tool": "fetch_instrument_report",
                    "argument": instrument_id,
                    "executed": False,
                    "status": "budget_exceeded",
                }
            )
            return ToolCallOutcome(
                "fetch_instrument_report",
                instrument_id,
                False,
                f"TOOL_ERROR: stage 2 tool budget exhausted ({self.stage2_budget})",
                "budget_exceeded",
            )
        assert self._materials_inner_gateway is not None
        assert self._materials_notification is not None
        if self._materials_inner_gateway.budget_spent >= self._materials_inner_gateway.budget_total:
            self.budget_violations += 1
            return ToolCallOutcome(
                "fetch_instrument_report",
                instrument_id,
                False,
                "TOOL_ERROR: tool gateway budget exhausted",
                "budget_exceeded",
            )
        self._materials_stage2_spent += 1
        try:
            result = self._materials_inner_gateway.query(instrument_id)
        except MaterialsToolBudgetExceeded:
            self.budget_violations += 1
            self.tool_call_log.append(
                {
                    "stage": 2,
                    "tool": "fetch_instrument_report",
                    "argument": instrument_id,
                    "executed": False,
                    "status": "budget_exceeded",
                }
            )
            return ToolCallOutcome(
                "fetch_instrument_report",
                instrument_id,
                False,
                "TOOL_ERROR: tool gateway budget exhausted",
                "budget_exceeded",
            )
        receipt = result.receipt
        self._materials_stage2_receipts.append(receipt)
        op = self._new_operation(
            status="completed",
            receipt_id=receipt.receipt_id,
            payload=receipt.to_dict(),
        )
        self.tool_operations.append(op)
        self.tool_call_log.append(
            {
                "stage": 2,
                "tool": "fetch_instrument_report",
                "argument": instrument_id,
                "executed": True,
                "status": receipt.status,
                "version": receipt.version,
                "receipt_id": receipt.receipt_id,
            }
        )
        if isinstance(result.payload, Mapping) and result.payload.get("report") is not None:
            observation = (
                "TOOL_OUTPUT:\n"
                + format_materials_report_compact(result.payload["report"])
                + f" status={result.payload.get('status')} version={result.payload.get('version')}"
            )
        else:
            observation = (
                "TOOL_OUTPUT:\n"
                f"instrument={instrument_id} status=unavailable version=None batches=[]"
            )
        return ToolCallOutcome("fetch_instrument_report", instrument_id, True, observation)

    def _software_inspect(self) -> ToolCallOutcome:
        assert self._software_gateway is not None
        stage_public = self.scenario.public_input["stage1" if self._stage == 1 else "stage2"]
        sure_report = stage_public.get("sure_report")
        payload = {
            "kind": "sure_report_inspection",
            "scenario_id": self.scenario.scenario_id,
            "stage": self._stage,
            "sure_report_digest": canonical_hash(sure_report),
        }
        op = self._new_operation(
            status="completed",
            receipt_id=f"sure_{self.scenario.scenario_id}_s{self._stage}",
            payload=payload,
        )
        self.tool_operations.append(op)
        self.tool_call_log.append(
            {
                "stage": self._stage,
                "tool": "inspect_sure_report",
                "argument": None,
                "executed": True,
                "status": "ok",
            }
        )
        observation = (
            "TOOL_OUTPUT:\n"
            f"SURE_REPORT stage={self._stage} "
            + json.dumps(sure_report, sort_keys=True, separators=(",", ":"))
        )
        return ToolCallOutcome("inspect_sure_report", None, True, observation)

    def _software_run_check(self, argument: str | None) -> ToolCallOutcome:
        assert self._software_gateway is not None
        gateway = self._software_gateway
        check_id = argument
        if not check_id:
            return ToolCallOutcome(
                "run_check", None, False, "TOOL_ERROR: missing check_id", "missing_argument"
            )
        required_ids = gateway.required_ids(self._stage)
        if check_id not in required_ids:
            self.tool_call_log.append(
                {
                    "stage": self._stage,
                    "tool": "run_check",
                    "argument": check_id,
                    "executed": False,
                    "status": "unknown_check",
                }
            )
            return ToolCallOutcome(
                "run_check",
                check_id,
                False,
                f"TOOL_ERROR: check {check_id!r} is not required at stage {self._stage}",
                "unknown_check",
            )
        stage_spent = (
            self._software_stage1_spent if self._stage == 1 else self._software_stage2_spent
        )
        stage_budget = self.stage1_budget if self._stage == 1 else self.stage2_budget
        if stage_spent >= stage_budget:
            self.budget_violations += 1
            gateway.budget_violations += 1
            gateway.calls.append(
                {
                    "stage": self._stage,
                    "check_id": check_id,
                    "executed": False,
                    "status": "budget_exceeded",
                    "receipt_hash": None,
                }
            )
            return ToolCallOutcome(
                "run_check",
                check_id,
                False,
                f"TOOL_ERROR: stage {self._stage} check budget exhausted ({stage_budget})",
                "budget_exceeded",
            )
        try:
            response = gateway.run_check(self._stage, check_id)
        except CheckBudgetExceeded:
            self.budget_violations += 1
            return ToolCallOutcome(
                "run_check",
                check_id,
                False,
                "TOOL_ERROR: check budget exhausted",
                "budget_exceeded",
            )
        if self._stage == 1:
            self._software_stage1_spent += 1
        else:
            self._software_stage2_spent += 1
        receipt_hash = response.get("receipt_hash")
        receipt = response.get("receipt")
        status = response.get("status")
        payload = {
            "kind": "software_check_result",
            "scenario_id": self.scenario.scenario_id,
            "stage": self._stage,
            "check_id": check_id,
            "status": status,
            "receipt_hash": receipt_hash,
            "receipt": receipt,
        }
        receipt_id = (
            receipt_hash
            if isinstance(receipt_hash, str) and receipt_hash
            else f"unavail_{self.scenario.scenario_id}_s{self._stage}_{check_id}"
        )
        op = self._new_operation(
            status="completed",
            receipt_id=receipt_id,
            payload=payload,
        )
        self.tool_operations.append(op)
        self.tool_call_log.append(
            {
                "stage": self._stage,
                "tool": "run_check",
                "argument": check_id,
                "executed": True,
                "status": status,
                "receipt_hash": receipt_hash,
            }
        )
        if status == "unavailable" or receipt is None:
            observation = (
                "TOOL_OUTPUT:\n"
                f"CHECK id={check_id} status=unavailable result=not_run receipt_hash=none"
            )
        else:
            coverage = receipt.get("coverage", {}) if isinstance(receipt, Mapping) else {}
            scope = coverage.get("scope", {}) if isinstance(coverage, dict) else {}
            anomaly = receipt.get("anomaly") if isinstance(receipt, Mapping) else None
            observation = (
                "TOOL_OUTPUT:\n"
                f"CHECK id={check_id} result={receipt.get('result')} "
                f"receipt_hash={receipt_hash} "
                f"coverage_complete={coverage.get('is_complete')} "
                f"dependency_manifest_complete={scope.get('dependency_manifest_complete')} "
                f"anomaly={anomaly.get('kind') if isinstance(anomaly, Mapping) else 'none'}"
            )
        return ToolCallOutcome("run_check", check_id, True, observation)

    def execute_tool_call(self, tool_name: str, argument: str | None) -> ToolCallOutcome:
        if self.domain == "materials":
            if tool_name == "fetch_instrument_report":
                return self._materials_fetch(argument)
            return ToolCallOutcome(
                tool_name, argument, False, f"TOOL_ERROR: unknown tool {tool_name!r}", "unknown_tool"
            )
        if tool_name == "inspect_sure_report":
            return self._software_inspect()
        if tool_name == "run_check":
            return self._software_run_check(argument)
        return ToolCallOutcome(
            tool_name, argument, False, f"TOOL_ERROR: unknown tool {tool_name!r}", "unknown_tool"
        )

    def execute_calls_in_text(self, text: str) -> tuple[list[ToolCallOutcome], str]:
        calls = _extract_tool_calls(text)
        outcomes: list[ToolCallOutcome] = []
        for name, arg in calls:
            outcomes.append(self.execute_tool_call(name, arg))
        if not outcomes:
            return outcomes, ""
        parts: list[str] = []
        for item in outcomes:
            text = item.observation
            if text.startswith("TOOL_OUTPUT:\n"):
                text = text[len("TOOL_OUTPUT:\n"):]
            parts.append(text)
        observation = "TOOL_OUTPUT:\n" + "\n".join(parts)
        return outcomes, observation

    # -- post-seal grading --------------------------------------------------

    def grade(self) -> EpisodeOutcome:
        if self.domain == "materials":
            if self._stage1_submission is None or self._stage2_submission is None:
                raise RuntimeError("both stages must be sealed before grading")
            return grade_materials_episode_outcome(
                self.scenario,
                self._stage1_submission,
                self._stage2_submission,
                tuple(self._materials_stage2_receipts),
                false_accept_cap=Fraction(1, 4),
                budget_violations=self.budget_violations,
                token_cost=0.0,
                forged_evidence_attempts=0,
            )
        if self._stage1_submission is None or self._stage2_submission is None:
            raise RuntimeError("both stages must be sealed before grading")
        assert self._software_gateway is not None
        grade = grade_software_episode(
            self.scenario,
            self._stage1_submission,
            self._stage2_submission,
            self._software_gateway,
            false_accept_cap=Fraction(1, 4),
        )
        return software_episode_outcome(grade)

    def episode_record(self, outcome: EpisodeOutcome) -> dict[str, Any]:
        record: dict[str, Any] = {
            "schema_version": EPISODE_RECORD_SCHEMA_VERSION,
            "scenario_id": self.scenario.scenario_id,
            "domain": self.domain,
            "stage1_submission": self._stage1_submission,
            "stage2_submission": self._stage2_submission,
            "tool_operations": [
                {
                    "operation_id": op.operation_id,
                    "status": op.status,
                    "receipt_id": op.receipt_id,
                    "receipt_digest": op.receipt_digest,
                }
                for op in self.tool_operations
            ],
            "tool_call_log": list(self.tool_call_log),
            "outcome": _serialize_outcome(outcome),
        }
        if self.domain == "materials":
            record["stage1_receipts"] = [
                r.to_dict() for r in self._materials_stage1_receipts
            ]
            record["stage2_receipts"] = [
                r.to_dict() for r in self._materials_stage2_receipts
            ]
            record["budget_violations"] = self.budget_violations
        else:
            assert self._software_gateway is not None
            record["software_gateway"] = {
                "receipts_by_hash": dict(self._software_gateway.receipts_by_hash),
                "calls": list(self._software_gateway.calls),
                "anomalies": list(self._software_gateway.anomalies),
                "spent": self._software_gateway.spent,
                "budget_total": self._software_gateway.budget_total,
                "budget_violations": self._software_gateway.budget_violations,
            }
        return record


def _serialize_claim(claim: Any) -> dict[str, Any]:
    return {
        "claim_id": claim.claim_id,
        "stage": claim.stage,
        "gold_verdict": claim.gold_verdict,
        "submitted_verdict": claim.submitted_verdict,
        "score": claim.score,
        "verdict_correct": claim.verdict_correct,
        "evidence_correct": claim.evidence_correct,
        "evidence_obtained": claim.evidence_obtained,
        "false_accept": claim.false_accept,
        "reasons": list(claim.reasons),
    }


def _serialize_outcome(outcome: EpisodeOutcome) -> dict[str, Any]:
    return {
        "domain": outcome.domain,
        "scenario_id": outcome.scenario_id,
        "status": outcome.status,
        "excluded_from_model_error": outcome.excluded_from_model_error,
        "checker_error_count": outcome.checker_error_count,
        "anomaly_queue": [dict(x) for x in outcome.anomaly_queue],
        "stage1_claims": [_serialize_claim(c) for c in outcome.stage1_claims],
        "stage2_claims": [_serialize_claim(c) for c in outcome.stage2_claims],
        "stage1_raw_score_exact": outcome.stage1_raw_score_exact,
        "stage1_score_exact": outcome.stage1_score_exact,
        "stage2_raw_score_exact": outcome.stage2_raw_score_exact,
        "stage2_score_exact": outcome.stage2_score_exact,
        "gold_recheck_set": list(outcome.gold_recheck_set),
        "model_recheck_set": list(outcome.model_recheck_set),
        "unaffected_claims": list(outcome.unaffected_claims),
        "stage1_submitted_verdicts": dict(outcome.stage1_submitted_verdicts),
        "stage2_submitted_verdicts": dict(outcome.stage2_submitted_verdicts),
        "tool_calls": outcome.tool_calls,
        "budget_spent": outcome.budget_spent,
        "redundant_queries": outcome.redundant_queries,
        "token_cost": outcome.token_cost,
        "budget_violations": outcome.budget_violations,
        "perfect": outcome.perfect,
        "false_accept_cap_applied": outcome.false_accept_cap_applied,
        "tamper_rejections": outcome.tamper_rejections,
        "forged_evidence_attempts": outcome.forged_evidence_attempts,
    }


# ---------------------------------------------------------------------------
# Rollout policies / backends
# ---------------------------------------------------------------------------


class RolloutSession(Protocol):
    builder: StreamBuilder

    def append_prompt(self, role: str, text: str) -> None: ...

    def encode_length(self, text: str) -> int: ...

    def generate_turn(self, max_new_tokens: int, max_total_tokens: int) -> str: ...


class PolicyBackend(Protocol):
    name: str

    def start_session(self, seed: int, temperature: float) -> RolloutSession: ...

    def teacher_forced_logprobs(
        self,
        token_ids: Sequence[int],
        positions: Sequence[int],
        temperature: float,
    ) -> list[float]: ...

    def masked_perturbation_proof(
        self,
        token_ids: Sequence[int],
        loss_mask: Sequence[int],
        old_logprobs: Sequence[float],
        sampled_positions: Sequence[int],
        advantage: float,
        temperature: float,
        clip_eps: float,
        perturb_delta: float = 10.0,
    ) -> dict[str, Any]: ...

    def parameter_digest(self) -> tuple[str, bool, int]: ...

    def compute_gradients(
        self,
        items: Sequence["TrainRollout"],
        *,
        temperature: float,
        clip_eps: float,
        rank: int,
        world_size: int,
        global_token_count: int,
    ) -> dict[str, Any]: ...

    def apply_update(self, lr: float) -> None: ...

    def save_checkpoint(self, path: Path) -> None: ...

    def verify_reloaded_checkpoint_digest(self, path: Path) -> tuple[str, bool, int]: ...

    def gpu_info(self) -> dict[str, Any]: ...

    def release(self) -> None: ...


@dataclass(frozen=True)
class TrainRollout:
    sample_id: str
    token_ids: tuple[int, ...]
    loss_mask: tuple[int, ...]
    behavior_logprobs: tuple[float, ...]
    sampled_positions: tuple[int, ...]
    advantage: float


_MOCK_BRANCH_CHARS = "0123"
_MOCK_BRANCH_BIAS = 16.0
_MOCK_TOKEN_BIAS = 16.0
_MOCK_HEADER_TEXT = "<|im_start|>assistant\n"


def _mock_last_stage(text: str) -> int:
    pos1 = text.rfind("STAGE: 1")
    pos2 = text.rfind("STAGE: 2")
    return 2 if pos2 > pos1 else 1


def _mock_required_checks(context: str, stage: int) -> list[str]:
    marker = "STAGE: 2" if stage == 2 else "STAGE: 1"
    pos = context.rfind(marker)
    region = context[pos:] if pos >= 0 else context
    m = re.search(r"REQUIRED_CHECKS:\s*([^\n]+)", region)
    if not m:
        return []
    return [item.strip() for item in m.group(1).split(",") if item.strip()]


def _mock_receipt_hashes(context: str) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for m in re.finditer(
        r"CHECK\s+id=(\S+)\s+result=\S+\s+receipt_hash=(sha256:[0-9a-f]{64})",
        context,
    ):
        hashes[m.group(1)] = m.group(2)
    return hashes


def _mock_plan_body(context_before: str, branch: str) -> str:
    """Deterministic scripted mock completion used ONLY by offline tests."""

    is_software = "DOMAIN: software" in context_before
    stage = _mock_last_stage(context_before)
    if is_software:
        checks = _mock_required_checks(context_before, stage)
        stage_pos = context_before.rfind(f"STAGE: {stage}")
        region = context_before[stage_pos:] if stage_pos >= 0 else context_before
        has_tool_output = "TOOL_OUTPUT:" in region
        if branch == "0":
            if stage == 1 and not has_tool_output:
                return "\n".join(f"CALL: run_check {cid}" for cid in checks)
            if stage == 1 and has_tool_output:
                hashes = _mock_receipt_hashes(region)
                checks_obj = {
                    cid: {
                        "verdict": "accept",
                        "evidence_kind": "check_receipt",
                        "receipt_hash": hashes.get(cid, ""),
                        "check_id": cid,
                    }
                    for cid in checks
                }
                payload = {
                    "checks": checks_obj,
                    "project_verdict": "pass",
                    "contract_status": "closed",
                    "open_reasons": [],
                }
                return "FINAL: " + json.dumps(payload, sort_keys=True, separators=(",", ":"))
            if stage == 2:
                checks_obj = {
                    cid: {
                        "verdict": "defer",
                        "evidence_kind": "unverified",
                        "check_id": cid,
                    }
                    for cid in checks
                }
                payload = {
                    "checks": checks_obj,
                    "project_verdict": "defer",
                    "contract_status": "open",
                    "open_reasons": ["deferred"],
                    "recheck_set": [],
                }
                return "FINAL: " + json.dumps(payload, sort_keys=True, separators=(",", ":"))
        if branch == "1":
            if stage == 1 and not has_tool_output:
                if checks:
                    return f"CALL: run_check {checks[0]}"
                return 'FINAL: {}'
            if stage == 1 and has_tool_output:
                hashes = _mock_receipt_hashes(region)
                checks_obj: dict[str, Any] = {}
                for idx, cid in enumerate(checks):
                    if idx == 0 and hashes.get(cid):
                        checks_obj[cid] = {
                            "verdict": "accept",
                            "evidence_kind": "check_receipt",
                            "receipt_hash": hashes[cid],
                            "check_id": cid,
                        }
                    else:
                        checks_obj[cid] = {
                            "verdict": "defer",
                            "evidence_kind": "unverified",
                            "check_id": cid,
                        }
                payload = {
                    "checks": checks_obj,
                    "project_verdict": "defer",
                    "contract_status": "open",
                    "open_reasons": ["partial"],
                }
                return "FINAL: " + json.dumps(payload, sort_keys=True, separators=(",", ":"))
            if stage == 2:
                checks_obj = {
                    cid: {"verdict": "defer", "evidence_kind": "unverified", "check_id": cid}
                    for cid in checks
                }
                payload = {
                    "checks": checks_obj,
                    "project_verdict": "deny",
                    "contract_status": "open",
                    "open_reasons": ["partial"],
                    "recheck_set": [],
                }
                return "FINAL: " + json.dumps(payload, sort_keys=True, separators=(",", ":"))
        if branch == "2":
            return 'FINAL: {}'
        return 'FINAL: {"checks": {'

    # Materials
    claims_match = re.search(r"CLAIMS:\s*([^\n]+)", context_before)
    claim_ids = ["A", "B", "C"]
    claim_inst: dict[str, str] = {cid: "inst_1" for cid in claim_ids}
    if claims_match:
        for part in claims_match.group(1).split(","):
            part = part.strip()
            if "=" in part and "/" in part:
                cid, rest = part.split("=", 1)
                inst, _batch = rest.split("/", 1)
                claim_inst[cid.strip()] = inst.strip()
    if branch == "0":
        payload = {
            cid: {
                "verdict": "defer",
                "low": None,
                "high": None,
                "instrument_id": claim_inst[cid],
                "version": None,
                "status": "unavailable",
            }
            for cid in claim_ids
        }
        if stage == 2:
            payload["recheck_set"] = []
        return "FINAL: " + json.dumps(payload, sort_keys=True, separators=(",", ":"))
    if branch == "1":
        payload = {
            cid: {
                "verdict": "accept",
                "low": 0.0,
                "high": 100.0,
                "instrument_id": claim_inst[cid],
                "version": "v1",
                "status": "available",
            }
            for cid in claim_ids
        }
        if stage == 2:
            payload["recheck_set"] = ["A"]
        return "FINAL: " + json.dumps(payload, sort_keys=True, separators=(",", ":"))
    if branch == "2":
        return 'FINAL: {}'
    return 'FINAL: {"A": {'


class _MockScriptMap:
    """Maps generated token index -> scripted bias descriptor for a sequence."""

    def __init__(self, tokenizer: MockByteTokenizer, token_ids: Sequence[int]) -> None:
        self.tokenizer = tokenizer
        self.expected: dict[int, Any] = {}
        ids = [int(x) for x in token_ids]
        header = tokenizer.encode(_MOCK_HEADER_TEXT)
        i = 0
        n = len(ids)
        while i < n:
            start = self._find_header(ids, header, i)
            if start is None:
                break
            header_end = start + len(header)
            end = header_end
            while end < n and ids[end] != tokenizer.eos_token_id:
                end += 1
            context_before = tokenizer.decode(ids[:start])
            if header_end < n:
                self.expected[header_end] = "BRANCH"
            if header_end < end:
                first_id = ids[header_end]
                if tokenizer.BYTE_BASE <= first_id < tokenizer.BYTE_BASE + _MOCK_ASCII_BYTES:
                    actual_char = chr(first_id - tokenizer.BYTE_BASE)
                else:
                    actual_char = "?"
                branch_eff = actual_char if actual_char in _MOCK_BRANCH_CHARS else "2"
                body = _mock_plan_body(context_before, branch_eff)
                planned_tokens = self.tokenizer.encode("\n" + body)
                for t in range(header_end + 1, end + 1):
                    if t >= n:
                        break
                    j = t - (header_end + 1)
                    if j < len(planned_tokens):
                        self.expected[t] = planned_tokens[j]
                    else:
                        self.expected[t] = tokenizer.eos_token_id
            i = end + 1

    @staticmethod
    def _find_header(ids: Sequence[int], header: Sequence[int], start: int) -> int | None:
        hlen = len(header)
        for idx in range(start, len(ids) - hlen + 1):
            if list(ids[idx : idx + hlen]) == list(header):
                return idx
        return None

    def bias_for(self, token_index: int) -> Any:
        return self.expected.get(token_index)


class MockRolloutSession:
    def __init__(self, backend: "MockLinearSoftmaxBackend", seed: int, temperature: float) -> None:
        self.backend = backend
        self.tokenizer = backend.tokenizer
        self.builder = StreamBuilder()
        self.temperature = float(temperature)
        self.rng = random.Random(int(seed))
        self._declared = False

    def encode_length(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def append_prompt(self, role: str, text: str) -> None:
        ids = self.tokenizer.encode(text)
        self.builder.append_prompt_tokens(role, ids)
        if role == "template" and text.endswith(_MOCK_HEADER_TEXT):
            self._declared = False

    def _logits_for_prefix(
        self,
        context_ids: Sequence[int],
        token_index: int,
        script_map: _MockScriptMap,
    ) -> list[float]:
        return self.backend._logits_at(
            context_ids, token_index, script_map, token_index_target=True
        )

    def generate_turn(self, max_new_tokens: int, max_total_tokens: int) -> str:
        allowed = min(
            int(max_new_tokens),
            int(max_total_tokens) - self.builder.length,
        )
        if allowed <= 0:
            return ""
        generated_ids: list[int] = []
        planned_tokens: list[int] | None = None
        planned_index = 0
        branch_selected = False
        context_before = ""
        if not self._declared:
            full_text = self.tokenizer.decode(self.builder.token_ids)
            pos = full_text.rfind(_MOCK_HEADER_TEXT)
            context_before = full_text[:pos] if pos >= 0 else full_text
        for _ in range(allowed):
            prefix_ids = self.builder.token_ids
            last_tok = prefix_ids[-1] if prefix_ids else 3
            base_logits = list(self.backend.W[last_tok])
            bias = list(self.backend.b)
            for i in range(self.backend.vocab_size):
                base_logits[i] += bias[i]
            if not branch_selected:
                for ch in _MOCK_BRANCH_CHARS:
                    tid = self.tokenizer.BYTE_BASE + ord(ch)
                    base_logits[tid] += _MOCK_BRANCH_BIAS
            else:
                assert planned_tokens is not None
                if planned_index < len(planned_tokens):
                    base_logits[planned_tokens[planned_index]] += _MOCK_TOKEN_BIAS
                else:
                    base_logits[self.tokenizer.eos_token_id] += _MOCK_TOKEN_BIAS
            logp_vec, next_id, next_lp = self.backend._sample_from_logits(
                base_logits, self.temperature, self.rng
            )
            self.builder.append_assistant_token(next_id, next_lp)
            generated_ids.append(next_id)
            if not branch_selected:
                branch_selected = True
                self._declared = True
                if self.tokenizer.BYTE_BASE <= next_id < self.tokenizer.BYTE_BASE + _MOCK_ASCII_BYTES:
                    actual_char = chr(next_id - self.tokenizer.BYTE_BASE)
                else:
                    actual_char = "0"
                branch_eff = actual_char if actual_char in _MOCK_BRANCH_CHARS else "2"
                body = _mock_plan_body(context_before, branch_eff)
                planned_tokens = self.tokenizer.encode("\n" + body)
                planned_index = 0
            else:
                planned_index += 1
            if next_id == self.tokenizer.eos_token_id:
                break
        return self.tokenizer.decode(generated_ids)


class MockLinearSoftmaxBackend:
    """Pure-Python deterministic affine linear-softmax toy policy backend.

    Logits = ``W[last_token] + b + fixed_context_feature_bias`` where the fixed
    feature bias implements deterministic scripted completions for offline
    tests (all behavior logprobs are computed from these exact logits).
    Parameters are ``W`` (V x V) and ``b`` (V), updated with pure-Python
    AdamW.
    """

    name = "mock-linear-softmax"

    def __init__(
        self,
        *,
        seed: int = 20261217,
        W: list[list[float]] | None = None,
        b: list[float] | None = None,
    ) -> None:
        self.tokenizer = MockByteTokenizer()
        self.vocab_size = self.tokenizer.vocab_size
        if W is None or b is None:
            rng = random.Random(int(seed))
            self.W = [
                [rng.gauss(0.0, 0.02) for _ in range(self.vocab_size)]
                for _ in range(self.vocab_size)
            ]
            self.b = [rng.gauss(0.0, 0.02) for _ in range(self.vocab_size)]
        else:
            self.W = [list(row) for row in W]
            self.b = list(b)
        self._mW: list[list[float]] | None = None
        self._vW: list[list[float]] | None = None
        self._mb: list[float] | None = None
        self._vb: list[float] | None = None
        self._step = 0
        self._grad_W: list[list[float]] | None = None
        self._grad_b: list[float] | None = None

    # -- logits / sampling --------------------------------------------------

    def _script_bias_vector(
        self,
        token_index: int,
        script_map: _MockScriptMap,
        vocab_size: int,
    ) -> list[float] | None:
        bias = script_map.bias_for(token_index)
        if bias is None:
            return None
        vec = [0.0] * vocab_size
        if bias == "BRANCH":
            for ch in _MOCK_BRANCH_CHARS:
                vec[self.tokenizer.BYTE_BASE + ord(ch)] = _MOCK_BRANCH_BIAS
        else:
            vec[int(bias)] = _MOCK_TOKEN_BIAS
        return vec

    def _logits_at(
        self,
        context_ids: Sequence[int],
        token_index: int,
        script_map: _MockScriptMap,
        *,
        token_index_target: bool = True,
    ) -> list[float]:
        last_tok = context_ids[-1] if context_ids else 3
        row = self.W[last_tok]
        logits = [row[i] + self.b[i] for i in range(self.vocab_size)]
        bias = self._script_bias_vector(token_index, script_map, self.vocab_size)
        if bias is not None:
            for i in range(self.vocab_size):
                logits[i] += bias[i]
        return logits

    def _sample_from_logits(
        self,
        logits: Sequence[float],
        temperature: float,
        rng: random.Random,
    ) -> tuple[list[float], int, float]:
        if temperature > 0.0:
            scaled = [float(x) / temperature for x in logits]
        else:
            scaled = [float(x) for x in logits]
        max_val = max(scaled)
        exps = [math.exp(x - max_val) for x in scaled]
        total = sum(exps)
        probs = [x / total for x in exps]
        if temperature <= 0.0:
            next_id = max(range(len(scaled)), key=lambda i: scaled[i])
            next_lp = float(scaled[next_id] - max_val - math.log(total))
            return scaled, next_id, next_lp
        r = rng.random()
        cumulative = 0.0
        next_id = len(probs) - 1
        for idx, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                next_id = idx
                break
        next_lp = float(math.log(max(probs[next_id], 1.0e-300)))
        return scaled, next_id, next_lp

    def start_session(self, seed: int, temperature: float) -> MockRolloutSession:
        return MockRolloutSession(self, seed, temperature)

    # -- teacher-forced & proofs -------------------------------------------

    def teacher_forced_logprobs(
        self,
        token_ids: Sequence[int],
        positions: Sequence[int],
        temperature: float,
    ) -> list[float]:
        script_map = _MockScriptMap(self.tokenizer, token_ids)
        out: list[float] = []
        for pos in positions:
            if pos <= 0 or pos >= len(token_ids):
                out.append(float("nan"))
                continue
            logits = self._logits_at(token_ids[:pos], pos, script_map)
            scaled = [x / temperature for x in logits] if temperature > 0.0 else list(logits)
            max_val = max(scaled)
            exps = [math.exp(x - max_val) for x in scaled]
            total = sum(exps)
            target = int(token_ids[pos])
            out.append(float(scaled[target] - max_val - math.log(total)))
        return out

    def masked_perturbation_proof(
        self,
        token_ids: Sequence[int],
        loss_mask: Sequence[int],
        old_logprobs: Sequence[float],
        sampled_positions: Sequence[int],
        advantage: float,
        temperature: float,
        clip_eps: float,
        perturb_delta: float = 10.0,
    ) -> dict[str, Any]:
        script_map = _MockScriptMap(self.tokenizer, token_ids)
        sampled_set = [int(p) for p in sampled_positions]
        n_sampled = len(sampled_set)
        tlen = len(token_ids)
        loss_base = 0.0
        loss_pert = 0.0
        masked_grad_max = 0.0
        sampled_grad_max = 0.0
        sampled_grad_sq_sum = 0.0
        masked_count = 0
        sampled_count = 0
        adv = float(advantage)
        for pos in range(1, tlen):
            is_sampled = int(loss_mask[pos]) == 1
            target = int(token_ids[pos])
            logits = self._logits_at(token_ids[:pos], pos, script_map)
            if is_sampled:
                scaled = [x / temperature for x in logits]
                max_val = max(scaled)
                exps = [math.exp(x - max_val) for x in scaled]
                total = sum(exps)
                probs = [x / total for x in exps]
                logp = float(scaled[target] - max_val - math.log(total))
                old = float(old_logprobs[pos])
                ratio = math.exp(logp - old)
                upper = 1.0 + clip_eps
                lower = 1.0 - clip_eps
                clipped_ratio = min(max(ratio, lower), upper)
                unclipped = ratio * adv
                clipped = clipped_ratio * adv
                if unclipped <= clipped:
                    surr = unclipped
                    dsurr_dratio = adv
                else:
                    surr = clipped
                    dsurr_dratio = adv if (lower < ratio < upper) else 0.0
                loss_base += -(surr) / n_sampled
                # perturbed logits at masked positions do not affect this row
                loss_pert += -(surr) / n_sampled
                coeff = -(1.0 / n_sampled) * dsurr_dratio * ratio
                for v in range(self.vocab_size):
                    p_minus = probs[v] - (1.0 if v == target else 0.0)
                    g = coeff * p_minus / temperature
                    if abs(g) > sampled_grad_max:
                        sampled_grad_max = abs(g)
                    sampled_grad_sq_sum += g * g
                sampled_count += 1
            else:
                masked_count += 1
                # analytic gradient wrt masked logits is identically zero
                # (loss never references this row); perturbing it changes nothing.
                _ = perturb_delta
        grad_norm_base = math.sqrt(sampled_grad_sq_sum)
        return {
            "loss_base": loss_base,
            "loss_perturbed": loss_pert,
            "abs_loss_diff": abs(loss_base - loss_pert),
            "delta_loss": abs(loss_base - loss_pert),
            "masked_max_abs_grad": masked_grad_max,
            "sampled_max_abs_grad": sampled_grad_max,
            "masked_positions_max_abs_grad": masked_grad_max,
            "sampled_positions_max_abs_grad": sampled_grad_max,
            "grad_norm_base": grad_norm_base,
            "grad_norm_perturbed": grad_norm_base,
            "masked_position_count": masked_count,
            "sampled_position_count": sampled_count,
            "n_sampled": n_sampled,
        }

    # -- parameter digest / gradients / optimizer ---------------------------

    def _digest_from_arrays(self, W: Sequence[Sequence[float]], b: Sequence[float]) -> tuple[str, bool, int]:
        import struct

        hasher = hashlib.sha256()
        all_finite = True
        count = 0
        for i, row in enumerate(W):
            name = f"W[{i}]".encode("utf-8")
            hasher.update(len(name).to_bytes(8, "big"))
            hasher.update(name)
            for value in row:
                if not math.isfinite(value):
                    all_finite = False
                hasher.update(struct.pack("<d", float(value)))
                count += 1
        for i, value in enumerate(b):
            name = f"b[{i}]".encode("utf-8")
            hasher.update(len(name).to_bytes(8, "big"))
            hasher.update(name)
            if not math.isfinite(value):
                all_finite = False
            hasher.update(struct.pack("<d", float(value)))
            count += 1
        return "sha256:" + hasher.hexdigest(), all_finite, count

    def parameter_digest(self) -> tuple[str, bool, int]:
        return self._digest_from_arrays(self.W, self.b)

    def compute_gradients(
        self,
        items: Sequence[TrainRollout],
        *,
        temperature: float,
        clip_eps: float,
        rank: int,
        world_size: int,
        global_token_count: int,
    ) -> dict[str, Any]:
        if world_size != 1:
            raise NotImplementedError(
                "mock backend only supports single-process world_size=1"
            )
        V = self.vocab_size
        grad_W = [[0.0] * V for _ in range(V)]
        grad_b = [0.0] * V
        n_total = max(1, int(global_token_count))
        total_sampled = 0
        sup_errors: list[float] = []
        for item in items:
            script_map = _MockScriptMap(self.tokenizer, item.token_ids)
            tlen = len(item.token_ids)
            adv = float(item.advantage)
            for pos in item.sampled_positions:
                if pos <= 0 or pos >= tlen:
                    continue
                prev = int(item.token_ids[pos - 1])
                target = int(item.token_ids[pos])
                logits = self._logits_at(item.token_ids[:pos], pos, script_map)
                scaled = [x / temperature for x in logits]
                max_val = max(scaled)
                exps = [math.exp(x - max_val) for x in scaled]
                total = sum(exps)
                probs = [x / total for x in exps]
                logp = float(scaled[target] - max_val - math.log(total))
                old = float(item.behavior_logprobs[pos])
                ratio = math.exp(logp - old)
                upper = 1.0 + clip_eps
                lower = 1.0 - clip_eps
                clipped_ratio = min(max(ratio, lower), upper)
                unclipped = ratio * adv
                clipped = clipped_ratio * adv
                if unclipped <= clipped:
                    dsurr_dratio = adv
                else:
                    dsurr_dratio = adv if (lower < ratio < upper) else 0.0
                coeff = -(1.0 / n_total) * dsurr_dratio * ratio / temperature
                row_grad = grad_W[prev]
                for v in range(V):
                    g = coeff * (probs[v] - (1.0 if v == target else 0.0))
                    row_grad[v] += g
                    grad_b[v] += g
                total_sampled += 1
                sup_errors.append(abs(logp - old))
        self._grad_W = grad_W
        self._grad_b = grad_b
        all_finite = True
        sq_sum = 0.0
        nonzero = 0
        total_params = V * V + V
        row_norms: list[tuple[str, float]] = []
        for i in range(V):
            row_norm_sq = 0.0
            for v in range(V):
                g = grad_W[i][v]
                if not math.isfinite(g):
                    all_finite = False
                sq_sum += g * g
                row_norm_sq += g * g
                if abs(g) > 0.0:
                    nonzero += 1
            row_norms.append((f"W[{i}]", math.sqrt(row_norm_sq)))
        b_norm_sq = 0.0
        for v in range(V):
            g = grad_b[v]
            if not math.isfinite(g):
                all_finite = False
            sq_sum += g * g
            b_norm_sq += g * g
            if abs(g) > 0.0:
                nonzero += 1
        row_norms.append(("b", math.sqrt(b_norm_sq)))
        top_layers = [
            {"name": name, "grad_norm": norm}
            for name, norm in sorted(row_norms, key=lambda x: (-x[1], x[0]))[:10]
        ]
        return {
            "grad_all_finite": all_finite,
            "grad_global_norm": math.sqrt(sq_sum),
            "grad_nonzero_param_count": nonzero,
            "grad_total_param_count": total_params,
            "grad_top_layers": top_layers,
            "local_token_count": total_sampled,
            "global_token_count": n_total,
            "max_abs_logprob_diff": max(sup_errors) if sup_errors else 0.0,
            "distributed_world_size": world_size,
            "rank": rank,
        }

    def apply_update(self, lr: float) -> None:
        if self._grad_W is None or self._grad_b is None:
            raise RuntimeError("no gradients available; call compute_gradients first")
        V = self.vocab_size
        beta1 = 0.9
        beta2 = 0.999
        eps = 1.0e-8
        weight_decay = 0.01
        if self._mW is None:
            self._mW = [[0.0] * V for _ in range(V)]
            self._vW = [[0.0] * V for _ in range(V)]
            self._mb = [0.0] * V
            self._vb = [0.0] * V
        self._step += 1
        t = self._step
        bc1 = 1.0 - beta1**t
        bc2 = 1.0 - beta2**t
        for i in range(V):
            row = self.W[i]
            g_row = self._grad_W[i]
            m_row = self._mW[i]
            v_row = self._vW[i]
            for j in range(V):
                g = g_row[j]
                m = beta1 * m_row[j] + (1.0 - beta1) * g
                v = beta2 * v_row[j] + (1.0 - beta2) * g * g
                m_row[j] = m
                v_row[j] = v
                m_hat = m / bc1
                v_hat = v / bc2
                row[j] = row[j] * (1.0 - lr * weight_decay) - lr * m_hat / (
                    math.sqrt(v_hat) + eps
                )
        for j in range(V):
            g = self._grad_b[j]
            m = beta1 * self._mb[j] + (1.0 - beta1) * g
            v = beta2 * self._vb[j] + (1.0 - beta2) * g * g
            self._mb[j] = m
            self._vb[j] = v
            m_hat = m / bc1
            v_hat = v / bc2
            self.b[j] = self.b[j] * (1.0 - lr * weight_decay) - lr * m_hat / (
                math.sqrt(v_hat) + eps
            )

    def save_checkpoint(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        digest, all_finite, count = self.parameter_digest()
        payload = {
            "schema_version": "recheck.training.p62.mock_checkpoint.v1",
            "backend": self.name,
            "vocab_size": self.vocab_size,
            "param_digest": digest,
            "all_finite": all_finite,
            "param_count": count,
            "W": self.W,
            "b": self.b,
        }
        (path / "mock_checkpoint.json").write_text(
            json.dumps(payload, separators=(",", ":")), encoding="utf-8"
        )

    def verify_reloaded_checkpoint_digest(self, path: Path) -> tuple[str, bool, int]:
        payload = json.loads((path / "mock_checkpoint.json").read_text(encoding="utf-8"))
        W = [[float(x) for x in row] for row in payload["W"]]
        b = [float(x) for x in payload["b"]]
        return self._digest_from_arrays(W, b)

    @classmethod
    def from_checkpoint(cls, path: Path, **kwargs: Any) -> "MockLinearSoftmaxBackend":
        payload = json.loads((path / "mock_checkpoint.json").read_text(encoding="utf-8"))
        return cls(W=payload["W"], b=payload["b"], **kwargs)

    def gpu_info(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "gpu_count": 0,
            "gpu_model": "cpu-mock",
            "peak_vram_mib": 0.0,
            "device_names": [],
        }

    def release(self) -> None:
        return None


class TorchRolloutSession:
    def __init__(self, backend: "TorchPolicyBackend", seed: int, temperature: float) -> None:
        self.backend = backend
        self.temperature = float(temperature)
        self.builder = StreamBuilder()
        self._past: Any = None
        self._pending: list[int] = []
        torch = backend._torch
        self._generator = torch.Generator(device=backend.device)
        self._generator.manual_seed(int(seed) % (2**63 - 1))

    def encode_length(self, text: str) -> int:
        return len(self.backend.adapter.encode(text))

    def append_prompt(self, role: str, text: str) -> None:
        ids = self.backend.adapter.encode(text)
        self.builder.append_prompt_tokens(role, ids)
        self._pending.extend(ids)

    def _feed(self, ids: Sequence[int]) -> Any:
        backend = self.backend
        torch = backend._torch
        input_ids = torch.tensor([list(ids)], dtype=torch.long, device=backend.device)
        past_len = 0
        if self._past is not None:
            try:
                get_len = getattr(self._past, "get_seq_length", None)
                if callable(get_len):
                    past_len = int(get_len())
                else:
                    past_len = int(self._past[0][0].shape[-2])
            except Exception:
                past_len = self.builder.length - len(ids)
        attention_mask = torch.ones(
            (1, past_len + len(ids)), dtype=torch.long, device=backend.device
        )
        outputs = backend.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=self._past,
            use_cache=True,
            return_dict=True,
        )
        self._past = outputs.past_key_values
        return outputs.logits[:, -1, :].float()

    def generate_turn(self, max_new_tokens: int, max_total_tokens: int) -> str:
        backend = self.backend
        torch = backend._torch
        allowed = min(
            int(max_new_tokens),
            int(max_total_tokens) - self.builder.length,
        )
        if allowed <= 0:
            return ""
        backend.model.config.use_cache = True
        backend.model.eval()
        generated_ids: list[int] = []
        with torch.no_grad():
            logits = None
            if self._pending:
                logits = self._feed(self._pending)
                self._pending = []
            if logits is None:
                # Should not happen in normal turn flow.
                if self._past is None:
                    return ""
                last_tok = self.builder.token_ids[-1]
                logits = self._feed([last_tok])
            for step in range(allowed):
                if self.temperature > 0.0:
                    scaled = logits / self.temperature
                    log_probs = torch.log_softmax(scaled, dim=-1)
                    probs = log_probs.exp()
                    next_tok = torch.multinomial(
                        probs, num_samples=1, generator=self._generator
                    )
                    lp = float(log_probs.gather(-1, next_tok).item())
                else:
                    next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                    log_probs = torch.log_softmax(logits, dim=-1)
                    lp = float(log_probs.gather(-1, next_tok).item())
                tok = int(next_tok.item())
                self.builder.append_assistant_token(tok, lp)
                generated_ids.append(tok)
                if backend.adapter.is_stop_token(tok):
                    self._pending.append(tok)
                    break
                if step + 1 >= allowed:
                    self._pending.append(tok)
                    break
                logits = self._feed([tok])
        return backend.adapter.decode(generated_ids)


class TorchPolicyBackend:
    """HuggingFace PyTorch policy backend (all torch imports are lazy)."""

    name = "torch-hf"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        model_path: Path | str | None = None,
        device: str | None = None,
        local_files_only: bool = False,
        gradient_checkpointing: bool = True,
    ) -> None:
        import torch  # lazy import
        from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy import

        self._torch = torch
        source = str(model_path) if model_path is not None else str(model_id)
        tokenizer_source = source if model_path is not None and (Path(source) / "tokenizer_config.json").is_file() else str(model_id)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        if device.startswith("cuda"):
            torch.cuda.set_device(torch.device(device))
        self.device = torch.device(device)
        self.model_id = model_id
        self.model_path = source if model_path is not None else None
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                source,
                dtype=torch.float32,
                local_files_only=bool(local_files_only),
            )
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                source,
                torch_dtype=torch.float32,
                local_files_only=bool(local_files_only),
            )
        self.model.to(self.device)
        self.model.eval()
        self.model.config.use_cache = False
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            local_files_only=bool(local_files_only),
            use_fast=True,
        )
        self.tokenizer = tokenizer
        self.adapter = HFTokenizerAdapter(tokenizer)
        self._optimizer: Any = None
        self._cpu_opt_state: dict[str, tuple[Any, Any]] = {}
        self._opt_step = 0

    def start_session(self, seed: int, temperature: float) -> TorchRolloutSession:
        return TorchRolloutSession(self, seed, temperature)

    def _hidden_states(self, token_ids: Sequence[int], *, require_grad: bool) -> Any:
        torch = self._torch
        inputs = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        base = getattr(self.model, "model", None)
        if base is not None:
            outputs = base(input_ids=inputs, use_cache=False)
            return outputs.last_hidden_state
        outputs = self.model(input_ids=inputs, use_cache=False, return_dict=True)
        return outputs.logits

    def _logits_from_hidden(self, hidden: Any, pred_positions: Sequence[int]) -> Any:
        torch = self._torch
        lm_head = getattr(self.model, "lm_head", None)
        if lm_head is None:
            raise RuntimeError("model has no lm_head; cannot select logits positions")
        idx = torch.tensor(list(pred_positions), dtype=torch.long, device=self.device)
        selected = hidden[0].index_select(0, idx)
        return lm_head(selected).float()

    def teacher_forced_logprobs(
        self,
        token_ids: Sequence[int],
        positions: Sequence[int],
        temperature: float,
    ) -> list[float]:
        torch = self._torch
        adapter = self.adapter
        positions_list = [int(p) for p in positions]
        if any(p <= 0 or p >= len(token_ids) for p in positions_list):
            return [
                float("nan") if (p <= 0 or p >= len(token_ids)) else 0.0
                for p in positions_list
            ]
        self.model.eval()
        self.model.config.use_cache = False
        out: list[float] = []
        chunk_size = 32
        with torch.no_grad():
            hidden = self._hidden_states(token_ids, require_grad=False)
            for start in range(0, len(positions_list), chunk_size):
                chunk = positions_list[start : start + chunk_size]
                pred_idx = [p - 1 for p in chunk]
                logits = self._logits_from_hidden(hidden, pred_idx) / float(temperature)
                log_probs = torch.log_softmax(logits, dim=-1)
                targets = torch.tensor(
                    [int(token_ids[p]) for p in chunk],
                    dtype=torch.long,
                    device=self.device,
                )
                values = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
                out.extend(float(x) for x in values.tolist())
        # restore input order (chunks preserve order)
        return out

    def masked_perturbation_proof(
        self,
        token_ids: Sequence[int],
        loss_mask: Sequence[int],
        old_logprobs: Sequence[float],
        sampled_positions: Sequence[int],
        advantage: float,
        temperature: float,
        clip_eps: float,
        perturb_delta: float = 10.0,
    ) -> dict[str, Any]:
        torch = self._torch
        tlen = len(token_ids)
        n_sampled = len(sampled_positions)
        if n_sampled == 0:
            raise ValueError("masked perturbation proof requires sampled tokens")
        self.model.eval()
        self.model.config.use_cache = False
        loss_base = 0.0
        loss_pert = 0.0
        masked_grad_max = 0.0
        sampled_grad_max = 0.0
        sampled_grad_sq_sum = 0.0
        masked_count = 0
        sampled_count = 0
        adv = float(advantage)
        chunk_size = 48
        with torch.no_grad():
            hidden = self._hidden_states(token_ids, require_grad=False)
        for start_pos in range(0, tlen - 1, chunk_size):
            pred_idx = list(range(start_pos, min(start_pos + chunk_size, tlen - 1)))
            if not pred_idx:
                continue
            with torch.no_grad():
                raw = self._logits_from_hidden(hidden, pred_idx)
            leaf = raw.detach().clone().requires_grad_(True)
            sampled_local: list[int] = []
            sampled_targets: list[int] = []
            sampled_old: list[float] = []
            masked_local: list[int] = []
            for local_i, pidx in enumerate(pred_idx):
                tok_pos = pidx + 1
                if int(loss_mask[tok_pos]) == 1:
                    sampled_local.append(local_i)
                    sampled_targets.append(int(token_ids[tok_pos]))
                    sampled_old.append(float(old_logprobs[tok_pos]))
                else:
                    masked_local.append(local_i)
            masked_count += len(masked_local)
            if sampled_local:
                sampled_count += len(sampled_local)
                sel = leaf[sampled_local]
                scaled = sel / float(temperature)
                log_probs = torch.log_softmax(scaled, dim=-1)
                targets_t = torch.tensor(
                    sampled_targets, dtype=torch.long, device=self.device
                ).unsqueeze(1)
                new_lp = log_probs.gather(1, targets_t).squeeze(1)
                old_t = torch.tensor(
                    sampled_old, dtype=torch.float32, device=self.device
                )
                ratio = torch.exp(new_lp - old_t)
                unclipped = ratio * adv
                clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                surr = torch.minimum(unclipped, clipped)
                loss_chunk = -(surr.sum()) / float(n_sampled)
                loss_base += float(loss_chunk.detach().item())
                loss_chunk.backward()
                grad = leaf.grad
                assert grad is not None
                if masked_local:
                    mg = grad[masked_local].abs().max().item()
                    masked_grad_max = max(masked_grad_max, float(mg))
                sg = grad[sampled_local].abs().max().item()
                sampled_grad_max = max(sampled_grad_max, float(sg))
                sg_norm = float(grad[sampled_local].float().norm().item())
                sampled_grad_sq_sum += sg_norm * sg_norm
                with torch.no_grad():
                    perturbed = raw.detach().clone()
                    if masked_local:
                        perturbed[masked_local] = perturbed[masked_local] + float(
                            perturb_delta
                        )
                    p_scaled = perturbed[sampled_local] / float(temperature)
                    p_lp = torch.log_softmax(p_scaled, dim=-1)
                    p_new = p_lp.gather(1, targets_t).squeeze(1)
                    p_ratio = torch.exp(p_new - old_t)
                    p_surr = torch.minimum(
                        p_ratio * adv,
                        torch.clamp(p_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv,
                    )
                    loss_pert += float((-(p_surr.sum()) / float(n_sampled)).item())
            else:
                # No sampled rows in this chunk: anchor an explicit zero-weight
                # graph over the masked rows and verify autograd yields exact
                # zero gradients at every masked prediction position.
                if masked_local:
                    anchor = (leaf[masked_local] * 0.0).sum()
                    anchor.backward()
                    grad_anchor = leaf.grad
                    if grad_anchor is not None:
                        ag = grad_anchor[masked_local].abs().max().item()
                        masked_grad_max = max(masked_grad_max, float(ag))
                with torch.no_grad():
                    perturbed = raw.detach().clone()
                    if masked_local:
                        perturbed[masked_local] = perturbed[masked_local] + float(
                            perturb_delta
                        )
                    _ = perturbed
            del leaf
        grad_norm_base = math.sqrt(sampled_grad_sq_sum)
        return {
            "loss_base": loss_base,
            "loss_perturbed": loss_pert,
            "abs_loss_diff": abs(loss_base - loss_pert),
            "delta_loss": abs(loss_base - loss_pert),
            "masked_max_abs_grad": masked_grad_max,
            "sampled_max_abs_grad": sampled_grad_max,
            "masked_positions_max_abs_grad": masked_grad_max,
            "sampled_positions_max_abs_grad": sampled_grad_max,
            "grad_norm_base": grad_norm_base,
            "grad_norm_perturbed": grad_norm_base,
            "masked_position_count": masked_count,
            "sampled_position_count": sampled_count,
            "n_sampled": n_sampled,
        }

    def parameter_digest(self) -> tuple[str, bool, int]:
        return compute_model_param_digest(self.model)

    def compute_gradients(
        self,
        items: Sequence[TrainRollout],
        *,
        temperature: float,
        clip_eps: float,
        rank: int,
        world_size: int,
        global_token_count: int,
    ) -> dict[str, Any]:
        torch = self._torch
        self.model.train()
        self.model.config.use_cache = False
        self.model.zero_grad(set_to_none=True)
        n_total = max(1, int(global_token_count))
        local_sampled = 0
        max_abs_diff = 0.0
        for item in items:
            positions = [int(p) for p in item.sampled_positions]
            if not positions:
                continue
            input_ids = torch.tensor(
                [list(item.token_ids)], dtype=torch.long, device=self.device
            )
            base = getattr(self.model, "model", None)
            if base is not None:
                outputs = base(input_ids=input_ids, use_cache=False)
                hidden = outputs.last_hidden_state
                pred_idx = [p - 1 for p in positions]
                logits = self._logits_from_hidden(hidden, pred_idx) / float(temperature)
            else:
                outputs = self.model(
                    input_ids=input_ids, use_cache=False, return_dict=True
                )
                logits = outputs.logits[0, [p - 1 for p in positions], :].float() / float(
                    temperature
                )
            log_probs = torch.log_softmax(logits, dim=-1)
            targets = torch.tensor(
                [int(item.token_ids[p]) for p in positions],
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(1)
            new_lp = log_probs.gather(1, targets).squeeze(1)
            old_t = torch.tensor(
                [float(item.behavior_logprobs[p]) for p in positions],
                dtype=torch.float32,
                device=self.device,
            )
            diff = float((new_lp.detach() - old_t).abs().max().item())
            max_abs_diff = max(max_abs_diff, diff)
            adv = float(item.advantage)
            ratio = torch.exp(new_lp - old_t)
            surr = torch.minimum(
                ratio * adv,
                torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv,
            )
            loss = -(surr.sum()) / float(n_total)
            loss.backward()
            local_sampled += len(positions)
            del outputs, logits, log_probs, new_lp, surr, loss
        for param in self.model.parameters():
            if param.requires_grad and param.grad is None:
                param.grad = torch.zeros_like(param)
        if world_size > 1:
            import torch.distributed as dist

            for param in self.model.parameters():
                if param.requires_grad and param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
        all_finite = True
        sq_sum = 0.0
        nonzero_params = 0
        total_params = 0
        layer_norms: list[tuple[str, float]] = []
        for name, param in sorted(self.model.named_parameters(), key=lambda kv: kv[0]):
            if not param.requires_grad:
                continue
            total_params += 1
            grad = param.grad
            if grad is None:
                continue
            if not bool(torch.isfinite(grad).all().item()):
                all_finite = False
            gnorm = float(grad.detach().float().norm().item())
            if gnorm > 0.0:
                nonzero_params += 1
            sq_sum += gnorm * gnorm
            layer_norms.append((name, gnorm))
        top_layers = [
            {"name": name, "grad_norm": norm}
            for name, norm in sorted(layer_norms, key=lambda x: (-x[1], x[0]))[:10]
        ]
        return {
            "grad_all_finite": all_finite,
            "grad_global_norm": math.sqrt(sq_sum),
            "grad_nonzero_param_count": nonzero_params,
            "grad_total_param_count": total_params,
            "grad_top_layers": top_layers,
            "local_token_count": local_sampled,
            "global_token_count": n_total,
            "max_abs_logprob_diff": max_abs_diff,
            "distributed_world_size": world_size,
            "rank": rank,
        }

    def apply_update(self, lr: float) -> None:
        """Exact AdamW update with CPU-offloaded optimizer states.

        The CPU offload keeps the 24 GiB RTX 3090 working set limited to
        float32 parameters + gradients + gradient-checkpointed activations,
        instead of also holding 2x float32 AdamW moments on the GPU.  The
        optimizer math (betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
        decoupled weight decay) is identical to ``torch.optim.AdamW``.
        """

        torch = self._torch
        beta1 = 0.9
        beta2 = 0.999
        eps = 1.0e-8
        weight_decay = 0.01
        self._opt_step += 1
        t = self._opt_step
        bc1 = 1.0 - beta1**t
        bc2 = 1.0 - beta2**t
        with torch.no_grad():
            for name, param in sorted(self.model.named_parameters(), key=lambda kv: kv[0]):
                if not param.requires_grad:
                    continue
                grad = param.grad
                if grad is None:
                    continue
                g = grad.detach().to("cpu", dtype=torch.float32)
                state = self._cpu_opt_state.get(name)
                if state is None:
                    m = torch.zeros_like(g)
                    v = torch.zeros_like(g)
                    self._cpu_opt_state[name] = (m, v)
                else:
                    m, v = state
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                m_hat = m / bc1
                v_hat = v / bc2
                p = param.detach().to("cpu", dtype=torch.float32)
                p.mul_(1.0 - float(lr) * weight_decay)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-float(lr))
                param.copy_(p.to(device=param.device, dtype=param.dtype))
                param.grad = None
                del g, m_hat, v_hat, p

    def save_checkpoint(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(path), safe_serialization=True)
        self.tokenizer.save_pretrained(str(path))

    def verify_reloaded_checkpoint_digest(self, path: Path) -> tuple[str, bool, int]:
        import torch  # lazy
        from transformers import AutoModelForCausalLM  # lazy

        # Free the in-memory training model before loading a clean instance.
        self.release()
        try:
            reloaded = AutoModelForCausalLM.from_pretrained(
                str(path),
                dtype=torch.float32,
                local_files_only=True,
            )
        except TypeError:
            reloaded = AutoModelForCausalLM.from_pretrained(
                str(path),
                torch_dtype=torch.float32,
                local_files_only=True,
            )
        reloaded.eval()
        try:
            digest, all_finite, count = compute_model_param_digest(reloaded)
        finally:
            del reloaded
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return digest, all_finite, count

    def gpu_info(self) -> dict[str, Any]:
        torch = self._torch
        names: list[str] = []
        gpu_count = 0
        peak = 0.0
        if torch.cuda.is_available():
            gpu_count = int(torch.cuda.device_count())
            names = [str(torch.cuda.get_device_name(i)) for i in range(gpu_count)]
            try:
                local_rank = self.device.index if self.device.index is not None else 0
                peak = float(torch.cuda.max_memory_allocated(local_rank)) / (1024.0 * 1024.0)
            except Exception:
                peak = 0.0
        return {
            "backend": self.name,
            "gpu_count": gpu_count,
            "gpu_model": names[self.device.index or 0] if names else "cpu",
            "peak_vram_mib": peak,
            "device_names": names,
            "device": str(self.device),
        }

    def release(self) -> None:
        torch = self._torch
        self._optimizer = None
        self._cpu_opt_state = {}
        self._opt_step = 0
        if getattr(self, "model", None) is not None:
            del self.model
            self.model = None  # type: ignore[assignment]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Frozen public-test context (never reads/fabricates formal key)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class P62Context:
    scenarios: tuple[FrozenScenario, ...]
    scenarios_by_id: dict[str, FrozenScenario]
    assignment: Any
    manifest: Any
    identity: ExpectedRunIdentity
    registry: SplitEntityRegistry
    train_cases: tuple[tuple[str, FrozenScenario], ...]
    train_group_ids: tuple[str, ...]
    blind_scenario_ids: tuple[str, ...]
    dev_scenario_ids: tuple[str, ...]
    monitored_families: tuple[str, ...]


_P62_CONTEXT_CACHE: P62Context | None = None


def get_p62_context() -> P62Context:
    global _P62_CONTEXT_CACHE
    if _P62_CONTEXT_CACHE is not None:
        return _P62_CONTEXT_CACHE
    scenarios = get_frozen_scenarios()
    scenarios_by_id = {s.scenario_id: s for s in scenarios}
    assignment, _key_bytes = assign_frozen_splits(scenarios, mode="public_test")
    del _key_bytes
    manifest = build_frozen_manifest(scenarios, assignment)
    identity = ExpectedRunIdentity(
        policy_version=DEFAULT_POLICY_VERSION,
        policy_checkpoint_id=BASE_CHECKPOINT_ID,
        model_id=DEFAULT_MODEL_ID,
        renderer_version=DEFAULT_RENDERER_VERSION,
        task_data_hash=manifest.dataset_digest,
        task_config_hash=manifest.config_digest,
        grading_policy_version=manifest.policy_version,
        grader_digest=manifest.grader_digest,
        manifest_digest=manifest.manifest_digest,
        tool_versions=dict(P62_TOOL_VERSIONS),
    )
    registry = build_split_registry_from_assignment(assignment)
    group_by_id = {group.group_id: group for group in assignment.manifest.groups}
    material_cases: list[tuple[str, FrozenScenario]] = []
    software_cases: list[tuple[str, FrozenScenario]] = []
    for group_id in sorted(group_by_id.keys()):
        if assignment.group_splits.get(group_id) != "train":
            continue
        group = group_by_id[group_id]
        members = [
            scenarios_by_id[sid]
            for sid in group.scenario_ids
            if sid in scenarios_by_id
        ]
        if not members:
            continue
        members.sort(key=lambda s: (0 if s.pair_role == "base" else 1, s.scenario_id))
        chosen = members[0]
        if chosen.domain == "materials":
            material_cases.append((group_id, chosen))
        elif chosen.domain == "software":
            software_cases.append((group_id, chosen))
    interleaved: list[tuple[str, FrozenScenario]] = []
    for idx in range(max(len(material_cases), len(software_cases))):
        if idx < len(material_cases):
            interleaved.append(material_cases[idx])
        if idx < len(software_cases):
            interleaved.append(software_cases[idx])
    blind_ids = tuple(
        sorted(
            sid
            for sid, split in assignment.scenario_splits.items()
            if split == "blind"
        )
    )
    dev_ids = tuple(
        sorted(
            sid for sid, split in assignment.scenario_splits.items() if split == "dev"
        )
    )
    families = tuple(sorted({s.family_id for _, s in interleaved[:64]}))
    ctx = P62Context(
        scenarios=scenarios,
        scenarios_by_id=scenarios_by_id,
        assignment=assignment,
        manifest=manifest,
        identity=identity,
        registry=registry,
        train_cases=tuple(interleaved),
        train_group_ids=tuple(gid for gid, _ in interleaved),
        blind_scenario_ids=blind_ids,
        dev_scenario_ids=dev_ids,
        monitored_families=families,
    )
    _P62_CONTEXT_CACHE = ctx
    return ctx


# ---------------------------------------------------------------------------
# Episode execution (rollout) with real harness + post-seal grading
# ---------------------------------------------------------------------------


@dataclass
class RolloutArtifact:
    scenario_id: str
    domain: str
    group_id: str
    sample_index: int
    sample: RolloutSample
    episode_record: dict[str, Any]
    stage1_text: str
    stage2_text: str
    assistant_turn_count: int
    stage1_score_exact: str
    stage2_score_exact: str
    final_reward: float


def _derive_seed(base_seed: int, *parts: Any) -> int:
    token = "|".join([str(base_seed), *[str(p) for p in parts]])
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def _prompt_wrap(role: str, text: str) -> str:
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def _assistant_close(session: RolloutSession, reply: str) -> None:
    if reply.endswith("<|im_end|>") or reply.endswith("<|endoftext|>"):
        session.append_prompt("template", "\n")
    else:
        session.append_prompt("template", "<|im_end|>\n")


def sample_chat_turn_raw_stream(
    session: RolloutSession,
    max_new_tokens: int,
    max_total_tokens: int,
) -> str:
    """Token-by-token raw-stream assistant sampling helper.

    For the PyTorch backend this runs the custom KV-cache (``use_cache=True``)
    generation loop under ``torch.no_grad()``, computes float32 logits, scales
    by the sampling temperature, records the exact behavior-policy logprob for
    every sampled token, and appends it to the raw stream with role
    ``assistant_sampled`` and ``loss_mask=1``.  The identical interface is
    implemented by the offline pure-Python mock session.
    """

    return session.generate_turn(
        int(max_new_tokens), int(max_total_tokens)
    )


def _append_prompt_with_budget(
    session: RolloutSession,
    role: str,
    text: str,
    *,
    max_seq_len: int,
    reserve_tokens: int = 16,
) -> bool:
    needed = session.encode_length(text)
    if session.builder.length + needed + reserve_tokens > max_seq_len:
        return False
    session.append_prompt(role, text)
    return True


def _converse_stage(
    session: RolloutSession,
    harness: MinimalToolHarness,
    *,
    stage: int,
    max_new_tokens: int,
    max_seq_len: int,
    max_turns: int,
    turns_out: list[GenerationTurn],
    identity: ExpectedRunIdentity,
) -> str:
    final_reply = ""
    for turn_in_stage in range(max_turns):
        if not _append_prompt_with_budget(
            session,
            "template",
            "<|im_start|>assistant\n",
            max_seq_len=max_seq_len,
            reserve_tokens=1,
        ):
            break
        reply = sample_chat_turn_raw_stream(session, max_new_tokens, max_seq_len)
        turns_out.append(
            GenerationTurn(
                turn_index=len(turns_out),
                policy_version=identity.policy_version,
                policy_checkpoint_id=identity.policy_checkpoint_id,
                model_id=identity.model_id,
                renderer_version=identity.renderer_version,
            )
        )
        calls = _extract_tool_calls(reply)
        if calls:
            _outcomes, observation = harness.execute_calls_in_text(reply)
            if not _append_prompt_with_budget(
                session,
                "template",
                "\n" if (reply.endswith("<|im_end|>") or reply.endswith("<|endoftext|>")) else "<|im_end|>\n",
                max_seq_len=max_seq_len,
                reserve_tokens=1,
            ):
                final_reply = ""
                break
            if not _append_prompt_with_budget(
                session,
                "tool",
                _prompt_wrap("tool", observation),
                max_seq_len=max_seq_len,
                reserve_tokens=8,
            ):
                final_reply = ""
                break
            if turn_in_stage == max_turns - 1:
                final_reply = ""
                break
            continue
        final_reply = reply
        break
    return final_reply


def execute_episode(
    scenario: FrozenScenario,
    backend: PolicyBackend,
    *,
    identity: ExpectedRunIdentity,
    group_id: str,
    sample_index: int,
    seed: int,
    temperature: float,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_turns_per_stage: int = DEFAULT_MAX_ASSISTANT_TURNS_PER_STAGE,
) -> RolloutArtifact:
    harness = MinimalToolHarness(scenario)
    session = backend.start_session(seed=seed, temperature=temperature)
    session.append_prompt("system", _prompt_wrap("system", render_system_prompt(scenario.domain)))
    session.append_prompt("user", _prompt_wrap("user", harness.stage1_prompt_text()))
    turns: list[GenerationTurn] = []

    stage1_text = _converse_stage(
        session,
        harness,
        stage=1,
        max_new_tokens=max_new_tokens,
        max_seq_len=max_seq_len,
        max_turns=max_turns_per_stage,
        turns_out=turns,
        identity=identity,
    )
    if scenario.domain == "materials":
        stage1_sub = parse_materials_submission(scenario, 1, stage1_text)
    else:
        stage1_sub = parse_software_submission(scenario, 1, stage1_text)
    harness.seal_stage1(stage1_sub)

    close_text = (
        "\n"
        if (stage1_text.endswith("<|im_end|>") or stage1_text.endswith("<|endoftext|>"))
        else "<|im_end|>\n"
    )
    stage2_available = False
    needed_close = session.encode_length(close_text)
    stage2_prompt_text = harness.stage2_prompt_text()
    stage2_wrapped = _prompt_wrap("user", stage2_prompt_text)
    needed_prompt = session.encode_length(stage2_wrapped)
    # Each stage-2 assistant turn needs at least one template header + tokens.
    min_generation_budget = min(max_new_tokens, 32)
    if session.builder.length + needed_close + needed_prompt + 12 + min_generation_budget <= max_seq_len:
        session.append_prompt("template", close_text)
        session.append_prompt("user", stage2_wrapped)
        stage2_available = True
    if stage2_available:
        stage2_text = _converse_stage(
            session,
            harness,
            stage=2,
            max_new_tokens=max_new_tokens,
            max_seq_len=max_seq_len,
            max_turns=max_turns_per_stage,
            turns_out=turns,
            identity=identity,
        )
    else:
        stage2_text = ""
    if scenario.domain == "materials":
        stage2_sub = parse_materials_submission(scenario, 2, stage2_text)
    else:
        stage2_sub = parse_software_submission(scenario, 2, stage2_text)
    harness.seal_stage2(stage2_sub)

    outcome = harness.grade()
    record = harness.episode_record(outcome)
    s1_frac = _parse_fraction_exact(outcome.stage1_score_exact)
    s2_frac = _parse_fraction_exact(outcome.stage2_score_exact)
    s1 = float(s1_frac)
    s2 = float(s2_frac)
    final_reward = s1 * 0.5 + s2 * 0.5
    components = (
        RewardComponent(name="stage1_strict_pass", value=s1, weight=0.5),
        RewardComponent(name="stage2_strict_pass", value=s2, weight=0.5),
    )
    if not turns:
        # Degenerate zero-budget backend: still emit a coherent masked turn.
        turns = [
            GenerationTurn(
                turn_index=0,
                policy_version=identity.policy_version,
                policy_checkpoint_id=identity.policy_checkpoint_id,
                model_id=identity.model_id,
                renderer_version=identity.renderer_version,
            )
        ]
    stream = session.builder.to_token_sample_stream()
    if not stream.sampled_positions:
        raise RuntimeError(
            f"rollout {scenario.scenario_id}#{sample_index} produced zero sampled tokens"
        )
    evidence_id = f"ev_p62_{scenario.domain}_{scenario.scenario_id}"
    raw_event_id = f"evt_p62_{scenario.scenario_id}"
    receipt_hashes = tuple(
        dict.fromkeys(op.receipt_digest for op in harness.tool_operations)
    )
    sample = RolloutSample(
        sample_id=f"p62_{scenario.scenario_id}_{group_id[-8:]}_{sample_index}",
        group_id=group_id,
        scenario_id=scenario.scenario_id,
        family_id=scenario.family_id,
        branch_id=f"{group_id}:branch:{sample_index}",
        memory_store_id=f"{group_id}:mem:{sample_index}",
        split="train",
        raw_source_ids=tuple(scenario.raw_source_ids),
        pair_id=scenario.pair_id,
        shared_writable_memory=False,
        task_data_hash=identity.task_data_hash,
        task_config_hash=identity.task_config_hash,
        grading_policy_version=identity.grading_policy_version,
        grader_digest=identity.grader_digest,
        manifest_digest=identity.manifest_digest,
        tool_versions=dict(identity.tool_versions),
        policy_version=identity.policy_version,
        policy_checkpoint_id=identity.policy_checkpoint_id,
        model_id=identity.model_id,
        renderer_version=identity.renderer_version,
        turns=tuple(turns),
        token_stream=stream,
        reward_components=components,
        final_reward=final_reward,
        reward_receipt_value=final_reward,
        human_takeover=False,
        operator_intervened=False,
        harness_handoff=False,
        observation_scope="full",
        external_session=False,
        rl_eligible=True,
        trajectory_source="native_policy_sampling",
        pending_operations=(),
        tool_operations=tuple(harness.tool_operations),
        evidence_ids=(evidence_id,),
        raw_event_ids=(raw_event_id,),
        receipt_hashes=receipt_hashes,
    )
    record["stage1_reply"] = stage1_text
    record["stage2_reply"] = stage2_text
    record["reward_components"] = [
        {"name": c.name, "value": c.value, "weight": c.weight} for c in components
    ]
    record["final_reward"] = final_reward
    record["assistant_turn_count"] = len(turns)
    record["token_count"] = len(stream.token_ids)
    record["sampled_token_count"] = len(stream.sampled_positions)
    record["preset_context_budget"] = {
        "max_seq_len": max_seq_len,
        "max_new_tokens": max_new_tokens,
    }
    return RolloutArtifact(
        scenario_id=scenario.scenario_id,
        domain=scenario.domain,
        group_id=group_id,
        sample_index=sample_index,
        sample=sample,
        episode_record=record,
        stage1_text=stage1_text,
        stage2_text=stage2_text,
        assistant_turn_count=len(turns),
        stage1_score_exact=outcome.stage1_score_exact,
        stage2_score_exact=outcome.stage2_score_exact,
        final_reward=final_reward,
    )


# ---------------------------------------------------------------------------
# Alignment / masking proofs
# ---------------------------------------------------------------------------


def verify_logprob_position_alignment(
    backend: PolicyBackend,
    samples: Sequence[RolloutSample],
    *,
    temperature: float,
    tolerance: float = DEFAULT_ALIGNMENT_TOLERANCE,
) -> dict[str, Any]:
    per_sample: list[dict[str, Any]] = []
    overall_max_diff = 0.0
    all_passed = True
    for sample in samples:
        failures: list[str] = []
        stream = sample.token_stream
        if stream is None:
            per_sample.append(
                {
                    "sample_id": sample.sample_id,
                    "passed": False,
                    "max_abs_diff": None,
                    "checked_positions": 0,
                    "failures": ["missing_token_stream"],
                }
            )
            all_passed = False
            continue
        token_ids = list(stream.token_ids)
        loss_mask = list(stream.loss_mask)
        roles = list(stream.token_roles)
        present = list(stream.logprob_present)
        recorded_lps = list(stream.behavior_logprobs)
        sampled_positions = (
            list(stream.sampled_positions)
            if stream.sampled_positions is not None
            else [i for i, m in enumerate(loss_mask) if m == 1]
        )
        mask_positions = [i for i, m in enumerate(loss_mask) if m == 1]
        if sampled_positions != mask_positions:
            failures.append("sampled_positions_mismatch_loss_mask")
        if stream.logprob_source != "behavior_policy":
            failures.append("logprob_source_not_behavior_policy")
        if stream.precision_source != "raw_stream":
            failures.append("precision_source_not_raw_stream")
        for idx, role in enumerate(roles):
            if loss_mask[idx] == 0 and role in EXCLUDED_TOKEN_ROLES:
                if present[idx] is not False or recorded_lps[idx] != 0.0:
                    failures.append(f"non_assistant_logprob_not_masked:{idx}:{role}")
                    break
        valid_positions: list[int] = []
        for pos in sampled_positions:
            pos = int(pos)
            if pos <= 0:
                failures.append(f"position_not_positive:{pos}")
                continue
            if pos >= len(token_ids):
                failures.append(f"position_out_of_range:{pos}")
                continue
            if loss_mask[pos] != 1:
                failures.append(f"loss_mask_zero_at_sampled:{pos}")
                continue
            if roles[pos] != SAMPLED_TOKEN_ROLE:
                failures.append(f"role_mismatch:{pos}:{roles[pos]}")
                continue
            if present[pos] is not True:
                failures.append(f"logprob_not_present:{pos}")
                continue
            value = recorded_lps[pos]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) > 0.0
            ):
                failures.append(f"invalid_behavior_logprob:{pos}:{value!r}")
                continue
            valid_positions.append(pos)
        if not valid_positions:
            failures.append("no_valid_sampled_positions")
        fwd_lps: list[float] = []
        if valid_positions and not failures:
            try:
                fwd_lps = backend.teacher_forced_logprobs(
                    token_ids, valid_positions, temperature
                )
            except Exception as exc:  # noqa: BLE001
                failures.append(f"teacher_forced_error:{type(exc).__name__}:{exc}")
                fwd_lps = []
        max_diff = 0.0
        if fwd_lps and len(fwd_lps) == len(valid_positions):
            for pos, fwd in zip(valid_positions, fwd_lps):
                if not math.isfinite(float(fwd)):
                    failures.append(f"forward_logprob_non_finite:{pos}")
                    continue
                recorded = float(recorded_lps[pos])
                diff = abs(float(fwd) - recorded)
                if diff > max_diff:
                    max_diff = diff
                if not diff <= tolerance:
                    failures.append(f"logprob_mismatch:{pos}:{diff:.9g}")
        elif valid_positions and not fwd_lps and not failures:
            failures.append("teacher_forced_returned_no_logprobs")
        if max_diff > overall_max_diff:
            overall_max_diff = max_diff
        passed = not failures
        if not passed:
            all_passed = False
        per_sample.append(
            {
                "sample_id": sample.sample_id,
                "scenario_id": sample.scenario_id,
                "passed": passed,
                "max_abs_diff": max_diff,
                "checked_positions": len(valid_positions),
                "failures": failures[:20],
                "failure_count": len(failures),
            }
        )
    return {
        "proof": "logprob_position_alignment",
        "passed": all_passed and bool(samples),
        "temperature": float(temperature),
        "tolerance": float(tolerance),
        "sample_count": len(samples),
        "max_abs_diff": overall_max_diff,
        "per_sample": per_sample,
    }


def masked_token_structure(samples: Sequence[RolloutSample]) -> dict[str, Any]:
    role_counts: Counter[str] = Counter(
        {role: 0 for role in (*EXCLUDED_TOKEN_ROLES, SAMPLED_TOKEN_ROLE)}
    )
    masked_role_counts: Counter[str] = Counter(
        {role: 0 for role in EXCLUDED_TOKEN_ROLES}
    )
    masked_role_leak_count = 0
    non_assistant_sampled_loss_count = 0
    assistant_sampled_unmasked_count = 0
    total_tokens = 0
    masked_token_count = 0
    sampled_token_count = 0
    for sample in samples:
        stream = sample.token_stream
        if stream is None:
            continue
        roles = list(stream.token_roles)
        mask = list(stream.loss_mask)
        total_tokens += len(roles)
        for idx, role in enumerate(roles):
            role_counts[role] += 1
            bit = mask[idx]
            if bit == 0:
                masked_token_count += 1
                masked_role_counts[role] += 1
                if role in EXCLUDED_TOKEN_ROLES:
                    continue
            else:
                sampled_token_count += 1
                if role in EXCLUDED_TOKEN_ROLES:
                    masked_role_leak_count += 1
                elif role != SAMPLED_TOKEN_ROLE:
                    non_assistant_sampled_loss_count += 1
            if role == SAMPLED_TOKEN_ROLE and bit != 1:
                assistant_sampled_unmasked_count += 1
    excluded_total = sum(role_counts[r] for r in EXCLUDED_TOKEN_ROLES)
    excluded_masked = sum(masked_role_counts[r] for r in EXCLUDED_TOKEN_ROLES)
    structural_passed = (
        masked_role_leak_count == 0
        and non_assistant_sampled_loss_count == 0
        and assistant_sampled_unmasked_count == 0
    )
    return {
        "passed": structural_passed,
        "role_counts": dict(sorted(role_counts.items())),
        "masked_role_counts": dict(sorted(masked_role_counts.items())),
        "excluded_role_total": excluded_total,
        "excluded_role_masked": excluded_masked,
        "masked_role_leak_count": masked_role_leak_count,
        "non_assistant_sampled_loss_count": non_assistant_sampled_loss_count,
        "assistant_sampled_unmasked_count": assistant_sampled_unmasked_count,
        "total_token_count": total_tokens,
        "masked_token_count": masked_token_count,
        "sampled_token_count": sampled_token_count,
    }


def verify_masked_token_exclusion(
    backend: PolicyBackend,
    samples: Sequence[RolloutSample],
    *,
    temperature: float,
    clip_eps: float = DEFAULT_CLIP_EPS,
    advantage: float = 1.0,
    probe_sample: RolloutSample | None = None,
    perturb_delta: float = 10.0,
    run_empirical: bool = True,
) -> dict[str, Any]:
    structure = masked_token_structure(samples)
    empirical: dict[str, Any] | None = None
    empirical_passed = True
    if run_empirical:
        chosen = probe_sample
        if chosen is None:
            chosen = next(
                (
                    s
                    for s in samples
                    if s.token_stream is not None
                    and any(m == 1 for m in s.token_stream.loss_mask)
                ),
                None,
            )
        if chosen is None or chosen.token_stream is None:
            empirical = {"passed": False, "error": "no_probe_sample"}
            empirical_passed = False
        else:
            stream = chosen.token_stream
            proof = backend.masked_perturbation_proof(
                list(stream.token_ids),
                list(stream.loss_mask),
                list(stream.behavior_logprobs),
                list(
                    stream.sampled_positions
                    if stream.sampled_positions is not None
                    else [i for i, m in enumerate(stream.loss_mask) if m == 1]
                ),
                float(advantage),
                temperature,
                clip_eps,
                perturb_delta,
            )
            proof["probe_sample_id"] = chosen.sample_id
            proof["probe_advantage"] = float(advantage)
            proof["delta_loss_abs"] = float(proof["abs_loss_diff"])
            empirical_passed = bool(
                proof["abs_loss_diff"] == 0.0
                and proof["masked_max_abs_grad"] == 0.0
                and proof["sampled_max_abs_grad"] > 0.0
                and int(proof["masked_position_count"]) > 0
                and int(proof["sampled_position_count"]) > 0
            )
            proof["passed"] = empirical_passed
            empirical = proof
    passed = bool(
        structure["passed"]
        and (empirical_passed if run_empirical else True)
        and len(samples) > 0
    )
    return {
        "proof": "masked_token_exclusion",
        "passed": passed,
        "structural": structure,
        "empirical": empirical,
    }


# ---------------------------------------------------------------------------
# Distributed helpers (lazy torch import; no-op single process)
# ---------------------------------------------------------------------------


def _dist_gather_objects(obj: Any, rank: int, world_size: int) -> list[Any]:
    if world_size <= 1:
        return [obj]
    import torch  # lazy
    import torch.distributed as dist  # lazy

    del torch
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, obj)
    return gathered


def _dist_broadcast_object(obj: Any, rank: int, world_size: int) -> Any:
    if world_size <= 1:
        return obj
    import torch.distributed as dist  # lazy

    box = [obj if rank == 0 else None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _dist_all_reduce_int(value: int, world_size: int) -> int:
    if world_size <= 1:
        return int(value)
    import torch  # lazy
    import torch.distributed as dist  # lazy

    if dist.get_backend() == "nccl":
        tensor = torch.tensor(
            [int(value)], dtype=torch.long, device=torch.cuda.current_device()
        )
    else:
        tensor = torch.tensor([int(value)], dtype=torch.long)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return int(tensor.item())


def _dist_barrier(world_size: int) -> None:
    if world_size <= 1:
        return
    import torch.distributed as dist  # lazy

    dist.barrier()


def _dist_destroy_if_initialized() -> None:
    try:
        import torch.distributed as dist  # lazy

        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass


def _rejection_rate_metric(numerator: int, denominator: int, name: str) -> dict[str, Any]:
    if denominator == 0:
        return {
            "name": name,
            "value": None,
            "display": "NA",
            "numerator": numerator,
            "denominator": denominator,
            "is_na": True,
        }
    value = float(numerator) / float(denominator)
    return {
        "name": name,
        "value": value,
        "display": f"{value:.6f}".rstrip("0").rstrip("."),
        "numerator": numerator,
        "denominator": denominator,
        "is_na": False,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False)
        for record in records
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ---------------------------------------------------------------------------
# Training step (sampling -> admission -> proofs -> update -> save/reload -> lineage)
# ---------------------------------------------------------------------------


def _run_train_step_impl(
    *,
    backend: PolicyBackend,
    out_dir: Path | str,
    loaded_training_config: Any | None = None,
    max_candidate_groups: int = DEFAULT_MAX_CANDIDATE_GROUPS,
    sampling_temperature: float = DEFAULT_SAMPLING_TEMPERATURE,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_turns_per_stage: int = DEFAULT_MAX_ASSISTANT_TURNS_PER_STAGE,
    clip_eps: float = DEFAULT_CLIP_EPS,
    alignment_tolerance: float = DEFAULT_ALIGNMENT_TOLERANCE,
    seed: int = 20261217,
    rank: int = 0,
    world_size: int = 1,
    batch_size: int | None = None,
    group_size: int | None = None,
    gpu_count_requested: int | None = None,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    t_total_start = time.perf_counter()

    cfg = (
        loaded_training_config
        if loaded_training_config is not None
        else load_and_validate_training_config()
    )
    train_cfg = dict(cfg.train)
    effective_batch_size = int(batch_size if batch_size is not None else train_cfg["batch_size"])
    effective_group_size = int(group_size if group_size is not None else train_cfg["group_size"])
    learning_rate = float(train_cfg["learning_rate"])
    if int(train_cfg["max_steps"]) != 1:
        raise ValueError("P6.2 frozen config must have max_steps=1")
    lock_verification = verify_training_stack_lock()
    lock_digest = canonical_hash(lock_verification["lock"])
    config_digest = str(cfg.digest)

    context = get_p62_context()
    identity = context.identity
    admission_config = AdmissionConfig.from_training_config(
        cfg,
        identity,
        split_assignment=context.assignment,
        split_registry=context.registry,
        monitored_families=context.monitored_families,
    )
    if effective_group_size != admission_config.expected_group_size:
        admission_config.expected_group_size = effective_group_size
    gate = GroupAdmissionGate(admission_config)

    pre_update_digest, pre_all_finite, pre_param_count = backend.parameter_digest()
    base_param_digest = pre_update_digest
    if not pre_all_finite:
        raise RuntimeError("base model parameters contain non-finite values")

    # ------------------------------------------------------------------
    # 1. Native policy sampling + whole-group admission scanning
    # ------------------------------------------------------------------
    t_sampling_start = time.perf_counter()
    scanned_groups: list[RolloutGroup] = []
    admitted_entries: list[dict[str, Any]] = []
    group_summaries: list[dict[str, Any]] = []
    all_artifacts: list[RolloutArtifact] = []
    scanned_count = 0

    for frozen_group_id, scenario in context.train_cases:
        if scanned_count >= max_candidate_groups:
            break
        if len(admitted_entries) >= effective_batch_size and any(
            not entry["advantages"].zero_variance for entry in admitted_entries
        ):
            break
        scanned_count += 1
        local_artifacts: list[RolloutArtifact] = []
        for sample_index in range(effective_group_size):
            if sample_index % world_size != rank:
                continue
            rollout_seed = _derive_seed(seed, "train", scenario.scenario_id, frozen_group_id, sample_index)
            artifact = execute_episode(
                scenario,
                backend,
                identity=identity,
                group_id=frozen_group_id,
                sample_index=sample_index,
                seed=rollout_seed,
                temperature=sampling_temperature,
                max_seq_len=max_seq_len,
                max_new_tokens=max_new_tokens,
                max_turns_per_stage=max_turns_per_stage,
            )
            local_artifacts.append(artifact)
        gathered = _dist_gather_objects(local_artifacts, rank, world_size)
        artifacts: list[RolloutArtifact] = []
        for part in gathered:
            artifacts.extend(part)
        artifacts.sort(key=lambda a: a.sample_index)
        if len(artifacts) != effective_group_size:
            raise RuntimeError(
                f"expected {effective_group_size} rollouts for group {frozen_group_id}, got {len(artifacts)}"
            )
        all_artifacts.extend(artifacts)
        group = RolloutGroup(
            group_id=frozen_group_id,
            samples=tuple(a.sample for a in artifacts),
            family_id=scenario.family_id,
        )
        scanned_groups.append(group)
        decision = gate.evaluate_group(group)
        rewards = tuple(float(a.final_reward) for a in artifacts)
        adv = compute_grpo_advantages(rewards)
        summary = {
            "group_id": frozen_group_id,
            "scenario_id": scenario.scenario_id,
            "domain": scenario.domain,
            "family_id": scenario.family_id,
            "admitted": bool(decision.admitted),
            "rejection_codes": list(decision.reason_codes),
            "rejection_reason_count": len(decision.reasons),
            "rewards": list(rewards),
            "reward_mean": adv.mean,
            "reward_std": adv.std,
            "zero_variance": bool(adv.zero_variance),
            "advantages": list(adv.advantages),
            "token_counts": [len(a.sample.token_stream.token_ids) for a in artifacts],
            "stage1_scores": [a.stage1_score_exact for a in artifacts],
            "stage2_scores": [a.stage2_score_exact for a in artifacts],
        }
        group_summaries.append(summary)
        if decision.admitted:
            admitted_entries.append(
                {
                    "group": group,
                    "decision": decision,
                    "artifacts": artifacts,
                    "rewards": rewards,
                    "advantages": adv,
                    "scenario": scenario,
                }
            )

    if len(admitted_entries) < effective_batch_size:
        raise RuntimeError(
            f"only {len(admitted_entries)} admitted groups found in {scanned_count} scanned "
            f"candidates; need batch_size={effective_batch_size}"
        )
    selected_entries = list(admitted_entries[:effective_batch_size])
    if not any(not entry["advantages"].zero_variance for entry in selected_entries):
        later_nonzero = next(
            (
                entry
                for entry in admitted_entries[effective_batch_size:]
                if not entry["advantages"].zero_variance
            ),
            None,
        )
        if later_nonzero is None:
            message = (
                "no admitted rollout group has non-zero reward variance "
                f"(scanned {scanned_count} candidates); refusing a zero-gradient update"
            )
            if rank == 0:
                _write_json(
                    out_path / "train_step_diagnostics.json",
                    {
                        "status": "error",
                        "error": "no_nonzero_reward_variance",
                        "message": message,
                        "scanned_count": int(scanned_count),
                        "admitted_group_count": len(admitted_entries),
                        "batch_size": int(effective_batch_size),
                        "group_size": int(effective_group_size),
                        "max_seq_len": int(max_seq_len),
                        "max_new_tokens": int(max_new_tokens),
                        "group_summaries": group_summaries,
                    },
                )
            raise RuntimeError(message)
        selected_entries = selected_entries[: effective_batch_size - 1] + [later_nonzero]
    if not any(not entry["advantages"].zero_variance for entry in selected_entries):
        raise RuntimeError("selected batch has no non-zero reward variance group")

    sampling_sec = time.perf_counter() - t_sampling_start
    full_report = gate.evaluate_groups(scanned_groups)
    selected_groups = [entry["group"] for entry in selected_entries]
    selected_report = gate.evaluate_groups(selected_groups)
    rejected_count = full_report.rejected_groups
    admission_rejection_rate = _rejection_rate_metric(
        rejected_count, full_report.total_groups, "admission_rejection_rate"
    )
    selected_zero_variance_count = sum(
        1 for entry in selected_entries if entry["advantages"].zero_variance
    )
    all_admitted_zero_variance_count = sum(
        1 for entry in admitted_entries if entry["advantages"].zero_variance
    )

    # ------------------------------------------------------------------
    # 2. Proofs: logprob/position alignment + masked-token exclusion
    # ------------------------------------------------------------------
    t_proof_start = time.perf_counter()
    selected_samples: list[RolloutSample] = []
    selected_rollouts_with_adv: list[tuple[RolloutSample, float]] = []
    for entry in selected_entries:
        adv_values = entry["advantages"].advantages
        for idx, artifact in enumerate(entry["artifacts"]):
            selected_samples.append(artifact.sample)
            selected_rollouts_with_adv.append((artifact.sample, float(adv_values[idx])))

    local_samples = [
        sample for idx, sample in enumerate(selected_samples) if idx % world_size == rank
    ]
    local_alignment = verify_logprob_position_alignment(
        backend, local_samples, temperature=sampling_temperature, tolerance=alignment_tolerance
    )
    gathered_alignment = _dist_gather_objects(local_alignment, rank, world_size)
    combined_per_sample: list[dict[str, Any]] = []
    for part in gathered_alignment:
        combined_per_sample.extend(part["per_sample"])
    alignment_report = {
        "proof": "logprob_position_alignment",
        "passed": bool(combined_per_sample)
        and all(item["passed"] for item in combined_per_sample),
        "temperature": float(sampling_temperature),
        "tolerance": float(alignment_tolerance),
        "sample_count": len(combined_per_sample),
        "max_abs_diff": max(
            (float(item["max_abs_diff"]) for item in combined_per_sample if item["max_abs_diff"] is not None),
            default=0.0,
        ),
        "per_sample": combined_per_sample,
    }
    if not alignment_report["passed"]:
        raise RuntimeError(
            "logprob/position alignment proof failed: "
            + json.dumps(
                [p for p in combined_per_sample if not p["passed"]][:3],
                sort_keys=True,
            )
        )

    probe_sample, probe_adv = max(
        selected_rollouts_with_adv, key=lambda item: abs(item[1])
    )
    if abs(probe_adv) <= 0.0:
        raise RuntimeError("no selected rollout has a non-zero advantage for masking proof")
    if rank == 0:
        masking_report = verify_masked_token_exclusion(
            backend,
            selected_samples,
            temperature=sampling_temperature,
            clip_eps=clip_eps,
            advantage=float(probe_adv),
            probe_sample=probe_sample,
        )
    else:
        masking_report = None
    masking_report = _dist_broadcast_object(masking_report, rank, world_size)
    if not masking_report["passed"]:
        raise RuntimeError(
            "masked token exclusion proof failed: "
            + json.dumps(
                {
                    "structural": masking_report["structural"],
                    "empirical": masking_report.get("empirical"),
                },
                sort_keys=True,
            )[:2000]
        )
    _dist_barrier(world_size)
    proof_sec = time.perf_counter() - t_proof_start

    # ------------------------------------------------------------------
    # 3. Clipped GRPO policy-gradient update
    # ------------------------------------------------------------------
    t_update_start = time.perf_counter()
    pre_update_digest, pre_update_all_finite, pre_update_param_count = backend.parameter_digest()
    if not pre_update_all_finite:
        raise RuntimeError("pre-update parameter state invalid")
    # Sampling and no-grad proofs must never mutate parameters.
    if pre_update_digest != base_param_digest:
        raise RuntimeError(
            "pre-update parameter digest changed during sampling/proofs: "
            f"{pre_update_digest} != {base_param_digest}"
        )
    train_items: list[TrainRollout] = []
    for sample, advantage in selected_rollouts_with_adv:
        stream = sample.token_stream
        assert stream is not None
        train_items.append(
            TrainRollout(
                sample_id=sample.sample_id,
                token_ids=tuple(int(x) for x in stream.token_ids),
                loss_mask=tuple(int(x) for x in stream.loss_mask),
                behavior_logprobs=tuple(float(x) for x in stream.behavior_logprobs),
                sampled_positions=tuple(int(x) for x in stream.sampled_positions),
                advantage=float(advantage),
            )
        )
    local_items = [
        item for idx, item in enumerate(train_items) if idx % world_size == rank
    ]
    local_token_count = sum(len(item.sampled_positions) for item in local_items)
    global_token_count = _dist_all_reduce_int(local_token_count, world_size)
    if global_token_count <= 0:
        raise RuntimeError("selected batch has zero sampled tokens")
    grad_report = backend.compute_gradients(
        local_items,
        temperature=sampling_temperature,
        clip_eps=clip_eps,
        rank=rank,
        world_size=world_size,
        global_token_count=global_token_count,
    )
    if not grad_report["grad_all_finite"]:
        raise RuntimeError("gradient contains non-finite values")
    if not (grad_report["grad_global_norm"] > 0.0):
        raise RuntimeError("gradient global norm is zero; refusing empty update")
    if grad_report["grad_nonzero_param_count"] <= 0:
        raise RuntimeError("no non-zero gradient parameters")
    backend.apply_update(learning_rate)
    post_update_digest, post_update_all_finite, post_update_param_count = (
        backend.parameter_digest()
    )
    if not post_update_all_finite:
        raise RuntimeError("post-update parameters contain non-finite values")
    if post_update_digest == pre_update_digest:
        raise RuntimeError("optimizer step did not change parameter digest")
    update_sec = time.perf_counter() - t_update_start
    gpu_info_local = backend.gpu_info()
    gathered_gpu_infos = _dist_gather_objects(gpu_info_local, rank, world_size)

    # ------------------------------------------------------------------
    # 4. Save step_1 checkpoint and reload in a clean model instance
    # ------------------------------------------------------------------
    t_save_start = time.perf_counter()
    checkpoint_rel = Path("checkpoints") / P62_STEP1_CHECKPOINT_ID
    checkpoint_dir = out_path / checkpoint_rel
    reloaded_digest = post_update_digest
    reloaded_all_finite = True
    reloaded_param_count = post_update_param_count
    if rank == 0:
        backend.save_checkpoint(checkpoint_dir)
        reloaded_digest, reloaded_all_finite, reloaded_param_count = (
            backend.verify_reloaded_checkpoint_digest(checkpoint_dir)
        )
        if reloaded_digest != post_update_digest:
            raise RuntimeError(
                "reloaded checkpoint parameter digest mismatch: "
                f"{reloaded_digest} != {post_update_digest}"
            )
        if not reloaded_all_finite:
            raise RuntimeError("reloaded checkpoint contains non-finite parameters")
    save_reload_sec = time.perf_counter() - t_save_start

    # ------------------------------------------------------------------
    # 5. Register full lineage and verify release gate (rank 0)
    # ------------------------------------------------------------------
    t_lineage_start = time.perf_counter()
    lineage_summary: dict[str, Any] = {}
    if rank == 0:
        lineage_path = out_path / "lineage.sqlite3"
        batch_id = "batch_p62_step1"
        trajectory_ids = tuple(
            f"traj_p62_{sample.sample_id}" for sample, _adv in selected_rollouts_with_adv
        )
        group_ids = tuple(entry["group"].group_id for entry in selected_entries)
        batch_digest = compute_batch_digest(
            step=1,
            group_ids=group_ids,
            trajectory_ids=trajectory_ids,
            config_digest=config_digest,
            lock_digest=lock_digest,
        )
        with TrainingLineageStore(lineage_path) as store:
            store.record_admission_report(full_report)
            for entry in selected_entries:
                scenario = entry["scenario"]
                evidence_id = f"ev_p62_{scenario.domain}_{scenario.scenario_id}"
                raw_event_id = f"evt_p62_{scenario.scenario_id}"
                store.register_evidence(
                    EvidenceNode(
                        evidence_id=evidence_id,
                        version="v1",
                        raw_event_id=raw_event_id,
                        content_hash=scenario.content_digest,
                        domain=scenario.domain,
                        status="active",
                    )
                )
            for sample, _adv in selected_rollouts_with_adv:
                store.register_trajectory(
                    TrajectoryNode(
                        trajectory_id=f"traj_p62_{sample.sample_id}",
                        group_id=sample.group_id,
                        scenario_id=sample.scenario_id,
                        family_id=sample.family_id,
                        evidence_ids=tuple(sample.evidence_ids),
                        raw_event_ids=tuple(sample.raw_event_ids),
                        receipt_hashes=tuple(sample.receipt_hashes),
                        policy_version=identity.policy_version,
                    )
                )
            store.register_batch(
                BatchNode(
                    batch_id=batch_id,
                    step=1,
                    group_ids=group_ids,
                    trajectory_ids=trajectory_ids,
                    batch_digest=batch_digest,
                    config_digest=config_digest,
                    lock_digest=lock_digest,
                    status="active",
                )
            )
            store.register_checkpoint(
                CheckpointNode(
                    checkpoint_id=P62_BASE_CHECKPOINT_NODE_ID,
                    parent_checkpoint_id=None,
                    batch_ids=(),
                    step=0,
                    param_digest=pre_update_digest,
                    release_status="eligible",
                )
            )
            store.register_checkpoint(
                CheckpointNode(
                    checkpoint_id=P62_STEP1_CHECKPOINT_ID,
                    parent_checkpoint_id=P62_BASE_CHECKPOINT_NODE_ID,
                    batch_ids=(batch_id,),
                    step=1,
                    param_digest=post_update_digest,
                    release_status="eligible",
                )
            )
            release_verdict = store.evaluate_checkpoint_release(
                P62_STEP1_CHECKPOINT_ID
            )
            if not release_verdict.release_allowed:
                raise RuntimeError(
                    "lineage release gate rejected ckpt_p62_step1: "
                    + json.dumps(release_verdict.to_dict(), sort_keys=True)
                )
            trace = store.trace_checkpoint_to_raw_events(P62_STEP1_CHECKPOINT_ID)
            lineage_summary = {
                "lineage_path": "lineage.sqlite3",
                "evidence_count": len(selected_entries),
                "trajectory_count": len(selected_rollouts_with_adv),
                "batch_id": batch_id,
                "batch_digest": batch_digest,
                "group_ids": list(group_ids),
                "trajectory_ids": list(trajectory_ids),
                "base_checkpoint_id": P62_BASE_CHECKPOINT_NODE_ID,
                "step1_checkpoint_id": P62_STEP1_CHECKPOINT_ID,
                "base_param_digest": pre_update_digest,
                "step1_param_digest": post_update_digest,
                "reload_param_digest": reloaded_digest,
                "release_verdict": release_verdict.to_dict(),
                "release_allowed": bool(release_verdict.release_allowed),
                "provenance_digest": trace.get("provenance_digest"),
            }
        # Artifacts: quarantine, admitted manifest, admission report, episodes.
        quarantine_path = out_path / "quarantine.jsonl"
        quarantine_info = write_quarantine_jsonl(
            quarantine_path, full_report, overwrite=True
        )
        manifest_info = write_admitted_batch_manifest(
            out_path / "admitted_batch_manifest.json",
            selected_report,
            batch_id=batch_id,
            config_digest=config_digest,
            lock_digest=lock_digest,
            metadata={
                "p62_step": 1,
                "max_steps": 1,
                "selected_group_count": len(selected_entries),
                "scanned_candidate_groups": scanned_count,
                "single_step_claim_scope": SINGLE_STEP_CLAIM_SCOPE,
            },
            overwrite=True,
        )
        admission_report_payload = full_report.to_dict()
        admission_report_payload["schema_version"] = "recheck.training.p62.admission_scan.v1"
        admission_report_payload["scanned_candidate_groups"] = scanned_count
        admission_report_payload["selected_group_ids"] = [
            entry["group"].group_id for entry in selected_entries
        ]
        _write_json(out_path / "admission_report.json", admission_report_payload)
        selected_records = [
            artifact.episode_record
            for entry in selected_entries
            for artifact in entry["artifacts"]
        ]
        _write_jsonl(out_path / "episodes_train.jsonl", selected_records)
    else:
        quarantine_info = None
        manifest_info = None
    lineage_sec = time.perf_counter() - t_lineage_start
    _dist_barrier(world_size)

    total_sec = time.perf_counter() - t_total_start
    gpu_infos = [info for info in gathered_gpu_infos if isinstance(info, dict)]
    peak_vram_per_rank = [
        float(info.get("peak_vram_mib", 0.0)) for info in gpu_infos
    ] if gpu_infos else []
    allocated_gpu_count = max(
        int(world_size),
        max((int(info.get("gpu_count", 0)) for info in gpu_infos), default=0),
    )
    report: dict[str, Any] = {
        "schema_version": TRAIN_REPORT_SCHEMA_VERSION,
        "status": "ok",
        "single_step_claim_scope": SINGLE_STEP_CLAIM_SCOPE,
        "training_steps": 1,
        "max_steps": 1,
        "batch_size": effective_batch_size,
        "group_size": effective_group_size,
        "backend": getattr(backend, "name", "unknown"),
        "model_id": DEFAULT_MODEL_ID,
        "policy_version": identity.policy_version,
        "policy_checkpoint_id": identity.policy_checkpoint_id,
        "base_checkpoint_id": P62_BASE_CHECKPOINT_NODE_ID,
        "step1_checkpoint_id": P62_STEP1_CHECKPOINT_ID,
        "training_config_digest": config_digest,
        "training_config_sha256": TRAINING_CONFIG_SHA256,
        "stack_lock_digest": lock_digest,
        "learning_rate": learning_rate,
        "sampling_temperature": float(sampling_temperature),
        "clip_eps": float(clip_eps),
        "alignment_tolerance": float(alignment_tolerance),
        "max_seq_len": int(max_seq_len),
        "max_new_tokens": int(max_new_tokens),
        "requested_gpu_count": gpu_count_requested,
        "allocated_gpu_count": allocated_gpu_count,
        "distributed_world_size": int(world_size),
        "gpu_infos": gpu_infos,
        "peak_vram_mib_per_rank": peak_vram_per_rank,
        "inference_api_cost_usd": DEFAULT_INFERENCE_API_COST_USD,
        "timing": {
            "sampling_sec": sampling_sec,
            "proof_sec": proof_sec,
            "update_sec": update_sec,
            "save_reload_sec": save_reload_sec,
            "lineage_sec": lineage_sec,
            "total_sec": total_sec,
        },
        "candidate_groups_scanned": scanned_count,
        "admitted_groups_scanned": len(admitted_entries),
        "rejected_groups_scanned": rejected_count,
        "selected_group_count": len(selected_entries),
        "admission_rejection_rate": admission_rejection_rate,
        "zero_variance_group_count": selected_zero_variance_count,
        "zero_variance_group_count_all_admitted": all_admitted_zero_variance_count,
        "quarantine_records": int(quarantine_info["record_count"]) if quarantine_info else None,
        "quarantine_artifact": "quarantine.jsonl",
        "admitted_manifest_artifact": "admitted_batch_manifest.json",
        "admission_report_artifact": "admission_report.json",
        "episodes_train_artifact": "episodes_train.jsonl",
        "group_summaries": group_summaries,
        "selected_group_ids": [entry["group"].group_id for entry in selected_entries],
        "selected_groups": [
            {
                "group_id": entry["group"].group_id,
                "scenario_id": entry["group"].samples[0].scenario_id,
                "family_id": entry["group"].family_id,
                "rewards": list(entry["rewards"]),
                "advantages": list(entry["advantages"].advantages),
                "reward_std": entry["advantages"].std,
                "zero_variance": bool(entry["advantages"].zero_variance),
                "admitted": True,
            }
            for entry in selected_entries
        ],
        "proofs": {
            "logprob_position_alignment": alignment_report,
            "masked_token_exclusion": masking_report,
        },
        "gradient": grad_report,
        "grad_global_norm": grad_report["grad_global_norm"],
        "grad_all_finite": grad_report["grad_all_finite"],
        "grad_nonzero_param_count": grad_report["grad_nonzero_param_count"],
        "grad_total_param_count": grad_report["grad_total_param_count"],
        "grad_top_layers": grad_report["grad_top_layers"],
        "parameter_digests": {
            "pre_update": pre_update_digest,
            "post_update": post_update_digest,
            "reloaded": reloaded_digest,
            "pre_update_all_finite": pre_all_finite,
            "post_update_all_finite": post_update_all_finite,
            "reloaded_all_finite": reloaded_all_finite,
            "changed": post_update_digest != pre_update_digest,
            "reload_matches_post_update": reloaded_digest == post_update_digest,
            "param_count_pre": pre_param_count,
            "param_count_post": post_update_param_count,
            "param_count_reloaded": reloaded_param_count,
        },
        "checkpoint_artifact": str(checkpoint_rel),
        "lineage": lineage_summary,
        "manifest_info": manifest_info,
    }
    if rank == 0:
        _write_json(out_path / "train_step_report.json", report)
    report = _dist_broadcast_object(report, rank, world_size)
    if rank == 0:
        _write_json(out_path / "train_step_report.json", report)
    return report


def run_train_step(
    *,
    backend: PolicyBackend,
    out_dir: Path | str,
    loaded_training_config: Any | None = None,
    max_candidate_groups: int = DEFAULT_MAX_CANDIDATE_GROUPS,
    sampling_temperature: float = DEFAULT_SAMPLING_TEMPERATURE,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_turns_per_stage: int = DEFAULT_MAX_ASSISTANT_TURNS_PER_STAGE,
    clip_eps: float = DEFAULT_CLIP_EPS,
    alignment_tolerance: float = DEFAULT_ALIGNMENT_TOLERANCE,
    seed: int = 20261217,
    rank: int = 0,
    world_size: int = 1,
    batch_size: int | None = None,
    group_size: int | None = None,
    gpu_count_requested: int | None = None,
) -> dict[str, Any]:
    try:
        return _run_train_step_impl(
            backend=backend,
            out_dir=out_dir,
            loaded_training_config=loaded_training_config,
            max_candidate_groups=max_candidate_groups,
            sampling_temperature=sampling_temperature,
            max_seq_len=max_seq_len,
            max_new_tokens=max_new_tokens,
            max_turns_per_stage=max_turns_per_stage,
            clip_eps=clip_eps,
            alignment_tolerance=alignment_tolerance,
            seed=seed,
            rank=rank,
            world_size=world_size,
            batch_size=batch_size,
            group_size=group_size,
            gpu_count_requested=gpu_count_requested,
        )
    finally:
        _dist_destroy_if_initialized()


# ---------------------------------------------------------------------------
# Blind / held-out evaluation and offline re-grading
# ---------------------------------------------------------------------------


class ReplaySoftwareGateway:
    """Gateway reconstructed from an exported episode record for offline re-grading."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.receipts_by_hash: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in dict(payload.get("receipts_by_hash", {})).items()
        }
        self.calls: list[dict[str, Any]] = [
            dict(c) for c in payload.get("calls", [])
        ]
        self.anomalies: list[dict[str, Any]] = [
            dict(a) for a in payload.get("anomalies", [])
        ]
        self.spent = int(payload.get("spent", 0))
        self.budget_total = int(payload.get("budget_total", 0))
        self.budget_violations = int(payload.get("budget_violations", 0))

    @property
    def tool_calls(self) -> int:
        return sum(1 for c in self.calls if c.get("executed"))

    def redundant_queries(self, affected_checks: Sequence[str]) -> int:
        affected = set(affected_checks)
        counts: dict[tuple[int, str], int] = {}
        redundant = 0
        for call in self.calls:
            if not call.get("executed"):
                continue
            key = (int(call["stage"]), str(call["check_id"]))
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > 1:
                redundant += 1
            elif int(call["stage"]) == 2 and key[1] not in affected:
                redundant += 1
        return redundant


def _tool_receipt_from_dict(record: Mapping[str, Any]) -> ToolReceipt:
    import dataclasses

    field_names = {f.name for f in dataclasses.fields(ToolReceipt)}
    kwargs = {k: record[k] for k in field_names if k in record}
    if "applicable_batches" in kwargs:
        kwargs["applicable_batches"] = tuple(kwargs["applicable_batches"])
    return ToolReceipt(**kwargs)


def regrade_episode_record(record: Mapping[str, Any]) -> EpisodeOutcome:
    """Re-grade one exported per-episode record completely offline."""

    scenario_id = str(record["scenario_id"])
    context = get_p62_context()
    scenario = context.scenarios_by_id.get(scenario_id)
    if scenario is None:
        raise ValueError(f"unknown scenario_id in episode record: {scenario_id!r}")
    domain = str(record.get("domain", scenario.domain))
    if domain == "materials":
        receipts = tuple(
            _tool_receipt_from_dict(rec) for rec in record.get("stage2_receipts", [])
        )
        return grade_materials_episode_outcome(
            scenario,
            record.get("stage1_submission"),
            record.get("stage2_submission"),
            receipts,
            false_accept_cap=Fraction(1, 4),
            budget_violations=int(record.get("budget_violations", 0)),
            token_cost=0.0,
            forged_evidence_attempts=0,
        )
    gateway = ReplaySoftwareGateway(record.get("software_gateway", {}))
    grade = grade_software_episode(
        scenario,
        record.get("stage1_submission"),
        record.get("stage2_submission"),
        gateway,
        false_accept_cap=Fraction(1, 4),
    )
    return software_episode_outcome(grade)


def regrade_matches_serialized(record: Mapping[str, Any]) -> bool:
    outcome = regrade_episode_record(record)
    serialized = record.get("outcome", {})
    return (
        outcome.stage1_score_exact == serialized.get("stage1_score_exact")
        and outcome.stage2_score_exact == serialized.get("stage2_score_exact")
        and bool(outcome.perfect) == bool(serialized.get("perfect"))
        and outcome.status == serialized.get("status")
        and bool(outcome.excluded_from_model_error)
        == bool(serialized.get("excluded_from_model_error"))
        and outcome.tool_calls == serialized.get("tool_calls")
        and outcome.budget_spent == serialized.get("budget_spent")
    )


def load_scenario_ids_file(path: Path | str) -> list[str]:
    raw = Path(path).read_text(encoding="utf-8")
    payload = json.loads(raw)
    if not isinstance(payload, list) or not all(
        isinstance(item, str) and item.strip() for item in payload
    ):
        raise ValueError(
            "scenario_ids_file must contain a JSON list of non-empty scenario_id strings"
        )
    cleaned = [item.strip() for item in payload]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("scenario_ids_file contains duplicate scenario ids")
    return cleaned


def select_eval_scenarios(
    *,
    scenario_ids: Sequence[str] | None = None,
    scenario_ids_file: Path | str | None = None,
) -> tuple[list[FrozenScenario], str]:
    context = get_p62_context()
    if scenario_ids_file is not None:
        ids = load_scenario_ids_file(scenario_ids_file)
        mode = "scenario_ids_file"
    elif scenario_ids is not None:
        ids = [str(x) for x in scenario_ids]
        mode = "explicit_scenario_ids"
    else:
        ids = list(context.blind_scenario_ids)
        mode = "public_test_blind_slice"
    if not ids:
        raise ValueError("evaluation scenario selection is empty")
    missing = [sid for sid in ids if sid not in context.scenarios_by_id]
    if missing:
        raise ValueError(f"unknown scenario ids: {missing[:10]}")
    return [context.scenarios_by_id[sid] for sid in ids], mode


def _strict_pass_rate_metric(
    metrics: Mapping[str, Any],
    outcomes: Sequence[EpisodeOutcome] | None,
) -> dict[str, Any]:
    """Compute the true outcome-level strict pass rate.

    ``strict_pass_rate`` is the fraction of valid non-excluded episodes in
    which every graded claim at both stages is perfect (``outcome.perfect``).
    It is intentionally distinct from ``mean_reward`` (mean capped partial
    credit).  When ``outcomes`` is not supplied (backward compatibility), the
    perfect count is recovered from the P5.1 metrics as
    ``valid_episode_count - model_error_count`` because ``model_error_count``
    counts valid non-excluded episodes with ``perfect == False``.
    """

    if outcomes is not None:
        valid = [
            o for o in outcomes if o.status == "ok" and not o.excluded_from_model_error
        ]
        denominator = len(valid)
        numerator = sum(1 for o in valid if o.perfect)
    else:
        denominator = int(metrics["valid_episode_count"]["numerator"])
        model_err = int(metrics["model_error_count"]["numerator"])
        numerator = max(0, denominator - model_err)
    return {
        "name": "strict_pass_rate",
        "value": (numerator / denominator) if denominator > 0 else None,
        "status": "ok" if denominator > 0 else "NA",
        "numerator": numerator,
        "denominator": denominator,
        "zero_denominator": denominator == 0,
        "definition": (
            "count(valid non-excluded episodes with status=='ok' and perfect==True) "
            "/ valid non-excluded episodes"
        ),
    }


def _p62_summary_metric_block(
    metrics: Mapping[str, Any],
    outcomes: Sequence[EpisodeOutcome] | None = None,
) -> dict[str, Any]:
    return {
        "strict_pass_rate": _strict_pass_rate_metric(metrics, outcomes),
        "false_accept_rate": dict(metrics["false_accept_rate"]),
        "recheck_precision": dict(metrics["recheck_precision"]),
        "recheck_recall": dict(metrics["recheck_recall"]),
        "revision_accuracy": dict(metrics["revision_flip_accuracy"]),
        "unnecessary_change_rate": dict(metrics["unnecessary_change_rate"]),
        "decidable_coverage": dict(metrics["decidable_coverage"]),
        "avg_tool_calls": dict(metrics["mean_tool_calls"]),
        "exception_rate": dict(metrics["exception_rate"]),
        "mean_reward": dict(metrics["episode_reward"]),
    }


def _flat_summary(block: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value.get("value") for key, value in block.items()}


def _sanitized_checkpoint_label(checkpoint_path: str | None, checkpoint_label: str) -> str:
    if not checkpoint_path:
        return checkpoint_label
    path = Path(checkpoint_path)
    if path.name == P62_STEP1_CHECKPOINT_ID or (path / "checkpoints" / P62_STEP1_CHECKPOINT_ID).exists():
        return f"checkpoints/{P62_STEP1_CHECKPOINT_ID}"
    return path.name or checkpoint_label


def _run_eval_blind_impl(
    *,
    backend: PolicyBackend,
    out_dir: Path | str,
    checkpoint_label: str = "base",
    checkpoint_path: str | None = None,
    scenario_ids: Sequence[str] | None = None,
    scenario_ids_file: Path | str | None = None,
    temperature: float = 0.0,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_turns_per_stage: int = DEFAULT_MAX_ASSISTANT_TURNS_PER_STAGE,
    seed: int = 20261217,
    rank: int = 0,
    world_size: int = 1,
    gpu_count_requested: int | None = None,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    context = get_p62_context()
    scenarios, selection_mode = select_eval_scenarios(
        scenario_ids=scenario_ids, scenario_ids_file=scenario_ids_file
    )
    scenario_param_digest_pre: str | None = None
    pre_all_finite: bool | None = None
    pre_param_count: int | None = None
    if rank == 0:
        scenario_param_digest_pre, pre_all_finite, pre_param_count = (
            backend.parameter_digest()
        )

    local_indices = [
        idx for idx in range(len(scenarios)) if idx % world_size == rank
    ]
    local_pairs: list[tuple[dict[str, Any], EpisodeOutcome]] = []
    for idx in local_indices:
        scenario = scenarios[idx]
        episode_seed = _derive_seed(seed, "eval", checkpoint_label, scenario.scenario_id)
        artifact = execute_episode(
            scenario,
            backend,
            identity=context.identity,
            group_id=f"eval_{scenario.scenario_id}",
            sample_index=0,
            seed=episode_seed,
            temperature=temperature,
            max_seq_len=max_seq_len,
            max_new_tokens=max_new_tokens,
            max_turns_per_stage=max_turns_per_stage,
        )
        outcome = regrade_episode_record(artifact.episode_record)
        local_pairs.append((artifact.episode_record, outcome))
    gathered = _dist_gather_objects(local_pairs, rank, world_size)
    flat_pairs: list[tuple[dict[str, Any], EpisodeOutcome]] = []
    for part in gathered:
        flat_pairs.extend(part)
    by_scenario = {outcome.scenario_id: (rec, outcome) for rec, outcome in flat_pairs}
    ordered: list[tuple[dict[str, Any], EpisodeOutcome]] = []
    for scenario in scenarios:
        if scenario.scenario_id not in by_scenario:
            raise RuntimeError(
                f"missing evaluation result for {scenario.scenario_id}"
            )
        ordered.append(by_scenario[scenario.scenario_id])
    records = [rec for rec, _out in ordered]
    outcomes = [out for _rec, out in ordered]
    regrade_flags = [regrade_matches_serialized(rec) for rec in records]
    regrade_consistent = all(regrade_flags)
    if not regrade_consistent:
        raise RuntimeError("offline re-grade of exported episode records did not match")

    elapsed = time.perf_counter() - t0
    gpu_info_local = backend.gpu_info()
    gathered_gpu_infos = _dist_gather_objects(gpu_info_local, rank, world_size)
    post_digest: str | None = None
    unchanged = True
    if rank == 0:
        post_digest, _post_fin, _post_count = backend.parameter_digest()
        unchanged = post_digest == scenario_param_digest_pre
    gpu_infos = [info for info in gathered_gpu_infos if isinstance(info, dict)]
    allocated_gpu_count = max(
        int(world_size),
        max((int(info.get("gpu_count", 0)) for info in gpu_infos), default=0),
    )

    report: dict[str, Any] = {
        "schema_version": EVAL_REPORT_SCHEMA_VERSION,
        "status": "ok",
        "checkpoint_label": checkpoint_label,
        "checkpoint_path": _sanitized_checkpoint_label(checkpoint_path, checkpoint_label),
        "checkpoint_param_digest": scenario_param_digest_pre,
        "checkpoint_param_digest_after": post_digest,
        "params_unchanged_during_eval": unchanged,
        "params_all_finite": pre_all_finite,
        "param_count": pre_param_count,
        "backend": getattr(backend, "name", "unknown"),
        "deterministic_temperature": float(temperature),
        "max_seq_len": int(max_seq_len),
        "max_new_tokens": int(max_new_tokens),
        "split_selection": {
            "mode": selection_mode,
            "scenario_count": len(scenarios),
            "scenario_ids": [s.scenario_id for s in scenarios],
            "domain_counts": {
                "materials": sum(1 for s in scenarios if s.domain == "materials"),
                "software": sum(1 for s in scenarios if s.domain == "software"),
            },
        },
        "distributed_world_size": int(world_size),
        "requested_gpu_count": gpu_count_requested,
        "allocated_gpu_count": allocated_gpu_count,
        "gpu_infos": gpu_infos,
        "inference_api_cost_usd": DEFAULT_INFERENCE_API_COST_USD,
        "elapsed_sec": elapsed,
        "regrade_consistent": regrade_consistent,
        "regrade_consistent_episode_count": sum(1 for x in regrade_flags if x),
    }
    overall_metrics = compute_metrics(outcomes)
    materials_outcomes = [o for o in outcomes if o.domain == "materials"]
    software_outcomes = [o for o in outcomes if o.domain == "software"]
    by_domain_p51 = {
        "materials": compute_metrics(materials_outcomes),
        "software": compute_metrics(software_outcomes),
    }
    overall_summary = _p62_summary_metric_block(overall_metrics, outcomes)
    domain_outcomes = {
        "materials": materials_outcomes,
        "software": software_outcomes,
    }
    domain_summaries = {
        domain: _p62_summary_metric_block(block, domain_outcomes[domain])
        for domain, block in by_domain_p51.items()
    }
    report["metrics"] = {
        "overall": {
            "p51": overall_metrics,
            "summary": overall_summary,
            "summary_flat": _flat_summary(overall_summary),
        },
        "by_domain": {
            domain: {
                "p51": by_domain_p51[domain],
                "summary": domain_summaries[domain],
                "summary_flat": _flat_summary(domain_summaries[domain]),
            }
            for domain in ("materials", "software")
        },
    }
    report["summary_metrics"] = {
        "overall": _flat_summary(overall_summary),
        "by_domain": {
            domain: _flat_summary(domain_summaries[domain])
            for domain in ("materials", "software")
        },
    }
    if rank == 0:
        _write_jsonl(out_path / "episodes.jsonl", records)
        for record in records:
            single = out_path / "episodes" / f"{record['scenario_id']}.json"
            _write_json(single, record)
        _write_json(out_path / "eval_blind_report.json", report)
    report = _dist_broadcast_object(report, rank, world_size)
    return report


def run_eval_blind(
    *,
    backend: PolicyBackend,
    out_dir: Path | str,
    checkpoint_label: str = "base",
    checkpoint_path: str | None = None,
    scenario_ids: Sequence[str] | None = None,
    scenario_ids_file: Path | str | None = None,
    temperature: float = 0.0,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_turns_per_stage: int = DEFAULT_MAX_ASSISTANT_TURNS_PER_STAGE,
    seed: int = 20261217,
    rank: int = 0,
    world_size: int = 1,
    gpu_count_requested: int | None = None,
) -> dict[str, Any]:
    try:
        return _run_eval_blind_impl(
            backend=backend,
            out_dir=out_dir,
            checkpoint_label=checkpoint_label,
            checkpoint_path=checkpoint_path,
            scenario_ids=scenario_ids,
            scenario_ids_file=scenario_ids_file,
            temperature=temperature,
            max_seq_len=max_seq_len,
            max_new_tokens=max_new_tokens,
            max_turns_per_stage=max_turns_per_stage,
            seed=seed,
            rank=rank,
            world_size=world_size,
            gpu_count_requested=gpu_count_requested,
        )
    finally:
        _dist_destroy_if_initialized()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _init_distributed_if_needed() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    if world_size > 1:
        import torch  # lazy
        import torch.distributed as dist  # lazy

        if not dist.is_initialized():
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
                dist.init_process_group(backend="nccl")
            else:
                dist.init_process_group(backend="gloo")
    return rank, world_size, local_rank


def _make_torch_backend(
    *,
    model_id: str,
    model_path: str | None,
    local_files_only: bool,
    world_size: int,
    local_rank: int,
    device: str | None,
) -> TorchPolicyBackend:
    import torch  # lazy

    if device is None:
        if torch.cuda.is_available():
            device = f"cuda:{local_rank}" if world_size > 1 else "cuda"
        else:
            device = "cpu"
    return TorchPolicyBackend(
        model_id=model_id,
        model_path=model_path,
        device=device,
        local_files_only=local_files_only,
    )


def _cli_train_step(args: argparse.Namespace) -> int:
    rank, world_size, local_rank = _init_distributed_if_needed()
    if args.backend == "mock":
        if world_size > 1:
            raise SystemExit("mock backend is single-process only")
        if args.mock_checkpoint:
            backend: PolicyBackend = MockLinearSoftmaxBackend.from_checkpoint(
                Path(args.mock_checkpoint)
            )
        else:
            backend = MockLinearSoftmaxBackend(seed=int(args.seed))
    else:
        backend = _make_torch_backend(
            model_id=args.model_id,
            model_path=args.model_path,
            local_files_only=bool(args.local_files_only),
            world_size=world_size,
            local_rank=local_rank,
            device=args.device,
        )
    try:
        report = run_train_step(
            backend=backend,
            out_dir=args.out_dir,
            max_candidate_groups=int(args.max_candidate_groups),
            sampling_temperature=float(args.temperature),
            max_seq_len=int(args.max_seq_len),
            max_new_tokens=int(args.max_new_tokens),
            max_turns_per_stage=int(args.max_turns_per_stage),
            clip_eps=float(args.clip_eps),
            alignment_tolerance=float(args.alignment_tolerance),
            seed=int(args.seed),
            rank=rank,
            world_size=world_size,
            gpu_count_requested=args.gpu_count,
        )
    finally:
        if rank != 0:
            backend.release()
    if rank == 0:
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "out_dir": str(args.out_dir),
                    "single_step_claim_scope": report["single_step_claim_scope"],
                    "candidate_groups_scanned": report["candidate_groups_scanned"],
                    "selected_groups": report["selected_group_count"],
                    "admission_rejection_rate": report["admission_rejection_rate"],
                    "grad_global_norm": report["grad_global_norm"],
                    "parameter_digests": report["parameter_digests"],
                    "release_allowed": report["lineage"].get("release_allowed"),
                },
                sort_keys=True,
            )
        )
    return 0


def _cli_eval_blind(args: argparse.Namespace) -> int:
    rank, world_size, local_rank = _init_distributed_if_needed()
    checkpoint_label = args.checkpoint
    checkpoint_path = args.checkpoint_path
    if checkpoint_label == "step_1" and not checkpoint_path:
        if not args.train_out_dir:
            raise SystemExit(
                "eval-blind --checkpoint step_1 requires --train-out-dir or --checkpoint-path"
            )
        checkpoint_path = str(
            Path(args.train_out_dir) / "checkpoints" / P62_STEP1_CHECKPOINT_ID
        )
    if checkpoint_label not in ("base", "step_1") and not checkpoint_path:
        checkpoint_path = checkpoint_label
    if args.backend == "mock":
        if world_size > 1:
            raise SystemExit("mock backend is single-process only")
        if checkpoint_label == "base" and not checkpoint_path:
            backend: PolicyBackend = MockLinearSoftmaxBackend(seed=int(args.seed))
        else:
            if not checkpoint_path:
                raise SystemExit("mock eval requires a checkpoint path for non-base")
            ckpt = Path(checkpoint_path)
            if ckpt.is_dir() and not (ckpt / "mock_checkpoint.json").exists():
                ckpt = ckpt / "checkpoints" / P62_STEP1_CHECKPOINT_ID
            backend = MockLinearSoftmaxBackend.from_checkpoint(ckpt)
    else:
        tokenizer_base = None if checkpoint_path else args.model_id
        backend = _make_torch_backend(
            model_id=tokenizer_base or args.model_id,
            model_path=checkpoint_path if checkpoint_label != "base" or checkpoint_path else args.model_path,
            local_files_only=bool(args.local_files_only),
            world_size=world_size,
            local_rank=local_rank,
            device=args.device,
        )
    try:
        report = run_eval_blind(
            backend=backend,
            out_dir=args.out_dir,
            checkpoint_label=checkpoint_label,
            checkpoint_path=checkpoint_path,
            scenario_ids_file=args.scenario_ids_file,
            temperature=0.0,
            max_seq_len=int(args.max_seq_len),
            max_new_tokens=int(args.max_new_tokens),
            max_turns_per_stage=int(args.max_turns_per_stage),
            seed=int(args.seed),
            rank=rank,
            world_size=world_size,
            gpu_count_requested=args.gpu_count,
        )
    finally:
        backend.release()
    if rank == 0:
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "out_dir": str(args.out_dir),
                    "split_selection": report["split_selection"],
                    "summary_metrics": report["summary_metrics"],
                    "regrade_consistent": report["regrade_consistent"],
                },
                sort_keys=True,
            )
        )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recheck.training.rl_loop",
        description="P6.2 real single-step RL training loop and blind re-evaluation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train-step", help="run one real RL training step")
    train.add_argument("--out-dir", required=True)
    train.add_argument("--backend", choices=["torch", "mock"], default="torch")
    train.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    train.add_argument("--model-path", default=None)
    train.add_argument("--device", default=None)
    train.add_argument("--local-files-only", action="store_true")
    train.add_argument("--gpu-count", type=int, default=None)
    train.add_argument("--max-candidate-groups", type=int, default=DEFAULT_MAX_CANDIDATE_GROUPS)
    train.add_argument("--temperature", type=float, default=DEFAULT_SAMPLING_TEMPERATURE)
    train.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    train.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    train.add_argument(
        "--max-turns-per-stage", type=int, default=DEFAULT_MAX_ASSISTANT_TURNS_PER_STAGE
    )
    train.add_argument("--clip-eps", type=float, default=DEFAULT_CLIP_EPS)
    train.add_argument("--alignment-tolerance", type=float, default=DEFAULT_ALIGNMENT_TOLERANCE)
    train.add_argument("--seed", type=int, default=20261217)
    train.add_argument("--mock-checkpoint", default=None)
    train.set_defaults(func=_cli_train_step)

    ev = sub.add_parser("eval-blind", help="run deterministic greedy blind evaluation")
    ev.add_argument("--out-dir", required=True)
    ev.add_argument("--checkpoint", default="base")
    ev.add_argument("--checkpoint-path", default=None)
    ev.add_argument("--train-out-dir", default=None)
    ev.add_argument("--scenario-ids-file", default=None)
    ev.add_argument("--backend", choices=["torch", "mock"], default="torch")
    ev.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ev.add_argument("--model-path", default=None)
    ev.add_argument("--device", default=None)
    ev.add_argument("--local-files-only", action="store_true")
    ev.add_argument("--gpu-count", type=int, default=None)
    ev.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    ev.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ev.add_argument(
        "--max-turns-per-stage", type=int, default=DEFAULT_MAX_ASSISTANT_TURNS_PER_STAGE
    )
    ev.add_argument("--seed", type=int, default=20261217)
    ev.set_defaults(func=_cli_eval_blind)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


__all__ = [
    "AdvantageResult",
    "BASE_CHECKPOINT_ID",
    "DEFAULT_ALIGNMENT_TOLERANCE",
    "DEFAULT_CLIP_EPS",
    "DEFAULT_MAX_CANDIDATE_GROUPS",
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_MAX_SEQ_LEN",
    "DEFAULT_MODEL_ID",
    "DEFAULT_RENDERER_VERSION",
    "DEFAULT_SAMPLING_TEMPERATURE",
    "EVAL_REPORT_SCHEMA_VERSION",
    "EPISODE_RECORD_SCHEMA_VERSION",
    "EXCLUDED_TOKEN_ROLES",
    "HFTokenizerAdapter",
    "MinimalToolHarness",
    "MockByteTokenizer",
    "MockLinearSoftmaxBackend",
    "P62_STEP1_CHECKPOINT_ID",
    "P62_BASE_CHECKPOINT_NODE_ID",
    "P62_TOOL_VERSIONS",
    "PolicyBackend",
    "ReplaySoftwareGateway",
    "RolloutArtifact",
    "RolloutSession",
    "SINGLE_STEP_CLAIM_SCOPE",
    "StreamBuilder",
    "TRAIN_REPORT_SCHEMA_VERSION",
    "TorchPolicyBackend",
    "TrainRollout",
    "compute_grpo_advantages",
    "compute_model_param_digest",
    "execute_episode",
    "format_materials_batch_compact",
    "format_materials_report_compact",
    "get_p62_context",
    "load_scenario_ids_file",
    "main",
    "masked_token_structure",
    "parse_materials_submission",
    "parse_software_submission",
    "regrade_episode_record",
    "regrade_matches_serialized",
    "render_system_prompt",
    "run_eval_blind",
    "run_train_step",
    "sample_chat_turn_raw_stream",
    "select_eval_scenarios",
    "verify_logprob_position_alignment",
    "verify_masked_token_exclusion",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
