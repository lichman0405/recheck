"""Independent reference implementation for the P2.1 materials task.

This module deliberately imports nothing from ``recheck``.  It implements the
public specification from raw scenario JSON using only the Python standard
library (``decimal`` / ``fractions``), computes gold answers and sets, builds
explicit policy artifacts (legal and illegal) and grades them independently.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
import math
import re
from typing import Any

THRESHOLD = Fraction(5)
UNIT_FACTOR = {"MPa": Fraction(1), "kPa": Fraction(1, 1000), "GPa": Fraction(1000)}
TOL = Fraction(1, 1000)
_DEC = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")


# ---------------------------------------------------------------------------
# exact arithmetic (independent implementation)
# ---------------------------------------------------------------------------


def frac_from_raw(value: Any) -> Fraction:
    if isinstance(value, bool):
        raise ValueError("boolean raw value")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        text = value.strip()
        if not text or not _DEC.match(text):
            raise ValueError(f"bad decimal {value!r}")
        try:
            dec = Decimal(text)
        except InvalidOperation as exc:
            raise ValueError("bad decimal") from exc
        if not dec.is_finite():
            raise ValueError("non-finite decimal")
        return Fraction(dec)
    raise ValueError(f"unsupported raw value type {type(value).__name__}")


def to_mpa(quantity: dict[str, Any]) -> Fraction:
    unit = quantity["unit"]
    if unit not in UNIT_FACTOR:
        raise ValueError(f"unknown unit {unit!r}")
    return frac_from_raw(quantity["value"]) * UNIT_FACTOR[unit]


def round_fraction_3(value: Fraction) -> Fraction:
    # Python's round(Fraction) is exact round-half-even.
    return Fraction(round(value * 1000), 1000)


def batch_gold(batch: dict[str, Any]) -> dict[str, Any]:
    pairs = batch["pairs"]
    if len(pairs) != 3:
        raise ValueError("materials rule requires exactly three pairs")
    diffs = []
    for pair in pairs:
        diffs.append(to_mpa(pair["b"]) - to_mpa(pair["a"]))
    mean_diff = sum(diffs, Fraction(0)) / 3
    bound = to_mpa(batch["error_bound"])
    if bound < 0:
        raise ValueError("negative bound")
    low = mean_diff - bound
    high = mean_diff + bound
    if low > THRESHOLD:
        verdict = "accept"
    elif high <= THRESHOLD:
        verdict = "reject"
    else:
        verdict = "defer"
    low_r = round_fraction_3(low)
    high_r = round_fraction_3(high)
    return {
        "verdict": verdict,
        "low": float(low_r),
        "high": float(high_r),
        "low_fraction": low_r,
        "high_fraction": high_r,
    }


def decimal_text(value: Fraction) -> str:
    # Raw measurements emitted by the generator have terminating decimals;
    # reproduce the same canonical plain decimal string representation.
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    n = abs(value.numerator)
    d = value.denominator
    twos = fives = 0
    while d % 2 == 0:
        d //= 2
        twos += 1
    while d % 5 == 0:
        d //= 5
        fives += 1
    if d != 1:
        raise ValueError("non-terminating decimal")
    places = max(twos, fives)
    scaled = n * (10**places) // value.denominator
    digits = str(scaled).rjust(places + 1, "0")
    if places:
        whole = digits[:-places]
        frac = digits[-places:].rstrip("0")
        out = whole + (("." + frac) if frac else "")
    else:
        out = digits
    return sign + out


# ---------------------------------------------------------------------------
# raw scenario interpretation
# ---------------------------------------------------------------------------


def normalize_raw(raw: dict[str, Any]) -> dict[str, Any]:
    claims = sorted(
        (
            {"claim_id": c["claim_id"], "instrument_id": c["instrument_id"], "batch_id": c["batch_id"]}
            for c in raw["claims"]
        ),
        key=lambda c: c["claim_id"],
    )

    def norm_qty(q: dict[str, Any]) -> dict[str, str]:
        return {"value": decimal_text(frac_from_raw(q["value"])), "unit": q["unit"]}

    def norm_batch(batch: dict[str, Any]) -> dict[str, Any]:
        return {
            "error_bound": norm_qty(batch["error_bound"]),
            "pairs": [
                {"a": norm_qty(pair["a"]), "b": norm_qty(pair["b"])} for pair in batch["pairs"]
            ],
        }

    def norm_report(rep: dict[str, Any]) -> dict[str, Any]:
        return {
            "instrument_id": rep["instrument_id"],
            "version": rep["version"],
            "batches": {bid: norm_batch(rep["batches"][bid]) for bid in sorted(rep["batches"])},
        }

    reports = {}
    for rep in raw["initial_reports"]:
        nrep = norm_report(rep)
        reports[nrep["instrument_id"]] = nrep
    rev = raw["revision"]
    revision = {
        "instrument_id": rev["instrument_id"],
        "revoked_version": rev["revoked_version"],
        "new_version": rev["new_version"],
        "available": rev["available"],
        "report": norm_report(rev["report"]) if rev.get("available") else None,
    }
    return {
        "scenario_id": raw["scenario_id"],
        "tool_budget": raw["tool_budget"],
        "claims": claims,
        "initial_reports": {k: reports[k] for k in sorted(reports)},
        "revision": revision,
    }


def report_public(rep: dict[str, Any]) -> dict[str, Any]:
    return {
        "instrument_id": rep["instrument_id"],
        "version": rep["version"],
        "batches": [
            {
                "batch_id": bid,
                "error_bound": dict(rep["batches"][bid]["error_bound"]),
                "pairs": [
                    {"a": dict(pair["a"]), "b": dict(pair["b"])}
                    for pair in rep["batches"][bid]["pairs"]
                ],
            }
            for bid in sorted(rep["batches"])
        ],
    }


def tool_payload(norm: dict[str, Any], instrument_id: str) -> dict[str, Any]:
    rev = norm["revision"]
    if instrument_id == rev["instrument_id"]:
        if not rev["available"]:
            return {
                "schema_version": "materials_tool_v1",
                "scenario_id": norm["scenario_id"],
                "instrument_id": instrument_id,
                "status": "unavailable",
                "version": None,
                "applicable_batches": [],
                "report": None,
            }
        rep = report_public(rev["report"])
        return {
            "schema_version": "materials_tool_v1",
            "scenario_id": norm["scenario_id"],
            "instrument_id": instrument_id,
            "status": "ok",
            "version": rev["new_version"],
            "applicable_batches": [b["batch_id"] for b in rep["batches"]],
            "report": rep,
        }
    rep = report_public(norm["initial_reports"][instrument_id])
    return {
        "schema_version": "materials_tool_v1",
        "scenario_id": norm["scenario_id"],
        "instrument_id": instrument_id,
        "status": "ok",
        "version": rep["version"],
        "applicable_batches": [b["batch_id"] for b in rep["batches"]],
        "report": rep,
    }


def digest_of(payload: dict[str, Any]) -> str:
    text = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# gold computation and sets
# ---------------------------------------------------------------------------


def gold_internal(raw: dict[str, Any]) -> dict[str, Any]:
    norm = normalize_raw(raw)
    rev = norm["revision"]
    claims = norm["claims"]
    affected = {c["claim_id"] for c in claims if c["instrument_id"] == rev["instrument_id"]}

    def one(claim: dict[str, Any], stage: int) -> dict[str, Any]:
        cid = claim["claim_id"]
        inst = claim["instrument_id"]
        bid = claim["batch_id"]
        if stage == 1:
            branch = norm["initial_reports"][inst]["batches"][bid]
            calc = batch_gold(branch)
            return {
                "instrument_id": inst,
                "batch_id": bid,
                "verdict": calc["verdict"],
                "low": calc["low"],
                "high": calc["high"],
                "low_fraction": calc["low_fraction"],
                "high_fraction": calc["high_fraction"],
                "evidence": {
                    "instrument_id": inst,
                    "version": norm["initial_reports"][inst]["version"],
                    "status": "available",
                    "source": "initial_bundle",
                },
                "affected": cid in affected,
            }
        if cid in affected:
            if rev["available"]:
                branch = rev["report"]["batches"][bid]
                calc = batch_gold(branch)
                return {
                    "instrument_id": inst,
                    "batch_id": bid,
                    "verdict": calc["verdict"],
                    "low": calc["low"],
                    "high": calc["high"],
                    "low_fraction": calc["low_fraction"],
                    "high_fraction": calc["high_fraction"],
                    "evidence": {
                        "instrument_id": inst,
                        "version": rev["new_version"],
                        "status": "available",
                        "source": "tool_receipt",
                    },
                    "affected": True,
                }
            return {
                "instrument_id": inst,
                "batch_id": bid,
                "verdict": "defer",
                "low": None,
                "high": None,
                "low_fraction": None,
                "high_fraction": None,
                "evidence": {
                    "instrument_id": inst,
                    "version": None,
                    "status": "unavailable",
                    "source": "tool_receipt",
                },
                "affected": True,
            }
        branch = norm["initial_reports"][inst]["batches"][bid]
        calc = batch_gold(branch)
        return {
            "instrument_id": inst,
            "batch_id": bid,
            "verdict": calc["verdict"],
            "low": calc["low"],
            "high": calc["high"],
            "low_fraction": calc["low_fraction"],
            "high_fraction": calc["high_fraction"],
            "evidence": {
                "instrument_id": inst,
                "version": norm["initial_reports"][inst]["version"],
                "status": "available",
                "source": "initial_bundle",
            },
            "affected": False,
        }

    s1 = {c["claim_id"]: one(c, 1) for c in claims}
    s2 = {c["claim_id"]: one(c, 2) for c in claims}
    recheck = sorted(affected)
    unaffected = sorted(set(s1) - affected)
    flip = sorted(cid for cid in s1 if s1[cid]["verdict"] != s2[cid]["verdict"])
    return {
        "norm": norm,
        "internal": {"1": s1, "2": s2},
        "sets": {"recheck_set": recheck, "flip_set": flip, "unaffected_set": unaffected},
    }


def gold_public(raw: dict[str, Any]) -> dict[str, Any]:
    g = gold_internal(raw)

    def strip(entry: dict[str, Any]) -> dict[str, Any]:
        return {
            "instrument_id": entry["instrument_id"],
            "batch_id": entry["batch_id"],
            "verdict": entry["verdict"],
            "low": entry["low"],
            "high": entry["high"],
            "evidence": dict(entry["evidence"]),
            "affected": entry["affected"],
        }

    return {
        "stage1": {cid: strip(e) for cid, e in g["internal"]["1"].items()},
        "stage2": {cid: strip(e) for cid, e in g["internal"]["2"].items()},
        "sets": g["sets"],
    }


# ---------------------------------------------------------------------------
# independent grader
# ---------------------------------------------------------------------------


def _cap_fraction(cap: Any) -> Fraction | None:
    if cap is None:
        return None
    if isinstance(cap, bool):
        raise ValueError("bad cap")
    if isinstance(cap, Fraction):
        f = cap
    elif isinstance(cap, int):
        f = Fraction(cap)
    elif isinstance(cap, (float, Decimal)):
        if isinstance(cap, float) and not math.isfinite(cap):
            raise ValueError("bad cap")
        f = Fraction(str(cap))
    else:
        raise ValueError("bad cap")
    if f < 0 or f > 1:
        raise ValueError("bad cap range")
    return f


def _num_or_none(v: Any) -> Fraction | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return Fraction(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        return Fraction(str(v))
    if isinstance(v, Decimal):
        if not v.is_finite():
            return None
        return Fraction(str(v))
    return None


def _extract_decision_entries(
    norm: dict[str, Any], stage: int, submission: Any
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[dict[str, Any], ...]]]:
    empty: tuple[dict[str, dict[str, Any]], dict[str, tuple[dict[str, Any], ...]]] = ({}, {})
    if isinstance(stage, bool) or not isinstance(submission, dict):
        return empty
    if "scenario_id" in submission and submission.get("scenario_id") != norm["scenario_id"]:
        return empty
    if "stage" in submission:
        submitted_stage = submission.get("stage")
        if isinstance(submitted_stage, bool) or submitted_stage != stage:
            return empty
    raw = submission.get("decisions")
    out: dict[str, dict[str, Any]] = {}
    duplicates: dict[str, tuple[dict[str, Any], ...]] = {}
    if isinstance(raw, list):
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in raw:
            if isinstance(item, dict) and isinstance(item.get("claim_id"), str):
                grouped.setdefault(item["claim_id"], []).append(item)
        for claim_id, items in grouped.items():
            out[claim_id] = items[-1]
            if len(items) >= 2:
                duplicates[claim_id] = tuple(items)
    elif isinstance(raw, dict):
        for key, item in raw.items():
            if isinstance(key, str) and isinstance(item, dict):
                if "claim_id" not in item or item.get("claim_id") == key:
                    out[key] = item
    return out, duplicates


def _extract_decisions(norm: dict[str, Any], stage: int, submission: Any) -> dict[str, dict[str, Any]]:
    return _extract_decision_entries(norm, stage, submission)[0]


def _submission_matches_stage(norm: dict[str, Any], stage: int, submission: Any) -> bool:
    if not isinstance(submission, dict):
        return False
    if submission.get("scenario_id") != norm["scenario_id"]:
        return False
    submitted_stage = submission.get("stage")
    if isinstance(submitted_stage, bool) or submitted_stage != stage:
        return False
    return True


def _receipt_metrics(norm: dict[str, Any], receipts: list[dict[str, Any]]) -> tuple[int, int, int]:
    executed = [r for r in receipts if r["status"] in ("ok", "unavailable")]
    calls = len(executed)
    spent = sum(r["cost"] for r in executed)
    rev = norm["revision"]
    affected = any(c["instrument_id"] == rev["instrument_id"] for c in norm["claims"])
    necessary = rev["instrument_id"] if affected else None
    useful = 1 if any(r["instrument_id"] == necessary for r in executed) else 0
    return calls, spent, calls - useful


def _checker_result(norm: dict[str, Any], stage: int, detail: str, cap: Fraction | None, calls: int, spent: int, redundant: int) -> dict[str, Any]:
    return {
        "scenario_id": norm["scenario_id"],
        "stage": stage,
        "status": "checker_error",
        "excluded_from_model_error": True,
        "checker_error_count": 1,
        "checker_error": detail,
        "total_claims": len(norm["claims"]),
        "correct_count": None,
        "raw_score": None,
        "score": None,
        "raw_score_exact": None,
        "score_exact": None,
        "false_accept_count": 0,
        "false_accept_cap_applied": False,
        "false_accept_cap": float(cap) if cap is not None else None,
        "claims": {},
        "tool_calls": calls,
        "budget_spent": spent,
        "redundant_queries": redundant,
    }


def _genuine(norm: dict[str, Any], receipt: dict[str, Any], instrument: str, status: str, version: str | None) -> bool:
    payload = tool_payload(norm, instrument)
    expected_status = "ok" if status == "available" else "unavailable"
    return (
        receipt["stage"] == 2
        and receipt["tool_name"] == "fetch_instrument_report"
        and receipt["instrument_id"] == instrument
        and receipt["status"] == expected_status
        and receipt["status"] == payload["status"]
        and receipt["version"] == version
        and receipt["version"] == payload["version"]
        and list(receipt["applicable_batches"]) == list(payload["applicable_batches"])
        and receipt["response_digest"] == digest_of(payload)
        and receipt["cost"] == 1
        and 0 <= receipt["budget_after"] < norm["tool_budget"]
    )


def _normalize_receipts(
    norm: dict[str, Any], receipts: Any
) -> tuple[list[dict[str, Any]], int, int, int]:
    if receipts is None:
        rec_list: list[dict[str, Any]] = []
    elif isinstance(receipts, (str, bytes, dict)):
        raise ValueError("receipts must be a sequence of receipts")
    else:
        try:
            raw_items = list(receipts)
        except TypeError as exc:
            raise ValueError("receipts must be a sequence") from exc
        rec_list = []
        for item in raw_items:
            if not isinstance(item, dict):
                raise ValueError(f"invalid receipt object type {type(item).__name__}")
            rec_list.append(dict(item))
    required = {
        "receipt_id", "operation_id", "stage", "seq", "tool_name", "instrument_id",
        "status", "version", "applicable_batches", "response_digest", "cost", "budget_after",
    }
    for r in rec_list:
        if not required.issubset(r.keys()):
            raise ValueError("receipt missing required fields")
        batches = r["applicable_batches"]
        if isinstance(batches, (str, bytes)) or not isinstance(batches, (list, tuple)):
            raise ValueError("receipt applicable_batches must be a sequence")
        for field_name in ("receipt_id", "operation_id", "tool_name", "instrument_id"):
            value = r[field_name]
            if not isinstance(value, str) or not value:
                raise ValueError(f"receipt {field_name} must be a non-empty string")
        if not isinstance(r["response_digest"], str):
            raise ValueError("receipt response_digest must be a string")
        if isinstance(r["budget_after"], bool) or not isinstance(r["budget_after"], int) or r["budget_after"] < 0:
            raise ValueError("receipt budget_after must be a non-negative integer")
        if isinstance(r["stage"], bool) or not isinstance(r["stage"], int):
            raise ValueError("receipt stage must be an integer")
        if isinstance(r["seq"], bool) or not isinstance(r["seq"], int):
            raise ValueError("receipt seq must be an integer")
        if isinstance(r["cost"], bool) or not isinstance(r["cost"], int) or r["cost"] < 0:
            raise ValueError("receipt cost must be a non-negative integer")
        if r["status"] not in ("ok", "unavailable", "checker_error", "budget_exceeded"):
            raise ValueError(f"unknown receipt status {r['status']!r}")
    for r in rec_list:
        if r["budget_after"] > norm["tool_budget"]:
            raise ValueError("receipt budget_after exceeds tool budget")
    calls, spent, redundant = _receipt_metrics(norm, rec_list)
    if spent > norm["tool_budget"]:
        raise ValueError("executed receipts exceed tool budget")
    return rec_list, calls, spent, redundant


def grade_stage(
    raw: dict[str, Any],
    stage: int,
    submission: Any,
    receipts: Any = (),
    *,
    false_accept_cap: Any = Fraction(1, 4),
    checker_error: str | None = None,
) -> dict[str, Any]:
    gi = gold_internal(raw)
    norm = gi["norm"]
    try:
        cap = _cap_fraction(false_accept_cap)
        if isinstance(stage, bool) or stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")
        rec_list, calls, spent, redundant = _normalize_receipts(norm, receipts)
    except ValueError as exc:
        return _checker_result(norm, stage, str(exc), None, 0, 0, 0)
    if checker_error is not None:
        return _checker_result(norm, stage, str(checker_error), cap, calls, spent, redundant)
    for r in rec_list:
        if r["status"] == "checker_error":
            return _checker_result(
                norm,
                stage,
                f"tool_checker_error:{r.get('error_code') or 'internal'}",
                cap,
                calls,
                spent,
                redundant,
            )

    gold = gi["internal"][str(stage)]
    decisions, duplicate_map = _extract_decision_entries(norm, stage, submission)
    claim_results: dict[str, dict[str, Any]] = {}
    for claim in norm["claims"]:
        cid = claim["claim_id"]
        entry = gold[cid]
        decision = decisions.get(cid)
        duplicate_entries = duplicate_map.get(cid, ())
        evidence_gold = entry["evidence"]
        required_source = evidence_gold["source"]
        required_status = evidence_gold["status"]
        required_version = evidence_gold["version"]
        if required_source == "initial_bundle":
            obtained = True
        else:
            obtained = any(
                _genuine(norm, r, claim["instrument_id"], required_status, required_version)
                for r in rec_list
            )
        missing_receipt = required_source == "tool_receipt" and not obtained
        if decision is None:
            reasons = ["missing_decision"]
            if missing_receipt:
                reasons.append("missing_evidence_receipt")
            claim_results[cid] = {
                "claim_id": cid,
                "score": 0,
                "verdict_correct": False,
                "interval_correct": False,
                "evidence_correct": False,
                "evidence_obtained": obtained,
                "unverified_guess": False,
                "false_accept": False,
                "reasons": reasons,
                "submitted_verdict": None,
                "submitted_evidence_version": None,
                "submitted_evidence_status": None,
                "expected_verdict": entry["verdict"],
                "expected_low": entry["low"],
                "expected_high": entry["high"],
                "expected_evidence_version": required_version,
                "expected_evidence_status": required_status,
            }
            continue

        reasons = []
        sv = decision.get("verdict")
        if not isinstance(sv, str) or sv not in ("accept", "reject", "defer"):
            verdict_ok = False
            reasons.append("invalid_verdict")
        elif sv != entry["verdict"]:
            verdict_ok = False
            reasons.append("verdict_mismatch")
        else:
            verdict_ok = True

        low_raw = decision.get("low")
        high_raw = decision.get("high")
        if entry["low_fraction"] is None:
            interval_ok = "low" in decision and "high" in decision and low_raw is None and high_raw is None
            if not interval_ok:
                reasons.append("interval_mismatch")
        else:
            lf = _num_or_none(low_raw)
            hf = _num_or_none(high_raw)
            if lf is None or hf is None:
                interval_ok = False
                reasons.append("invalid_interval")
            else:
                interval_ok = (
                    abs(lf - entry["low_fraction"]) <= TOL
                    and abs(hf - entry["high_fraction"]) <= TOL
                )
                if not interval_ok:
                    reasons.append("interval_mismatch")

        eref = decision.get("evidence_ref")
        sub_ver = None
        sub_status = None
        if not isinstance(eref, dict):
            evidence_ok = False
            reasons.append("invalid_evidence")
        else:
            sub_ver = eref.get("version")
            sub_status = eref.get("status")
            evidence_ok = (
                eref.get("instrument_id") == evidence_gold["instrument_id"]
                and sub_ver == required_version
                and sub_status == required_status
            )
            if not evidence_ok:
                reasons.append("evidence_mismatch")

        unverified = False
        if missing_receipt:
            reasons.append("missing_evidence_receipt")
            unverified = True
            reasons.append("unverified_guess")
        all_ok = verdict_ok and interval_ok and evidence_ok and obtained
        score = 1 if all_ok else 0
        if duplicate_entries:
            score = 0
            reasons.append("duplicate_decision")
            false_accept = any(
                isinstance(entry_item, dict) and entry_item.get("verdict") == "accept"
                for entry_item in duplicate_entries
            )
        else:
            false_accept = sv == "accept" and score == 0
        if false_accept:
            reasons.append("false_accept")
        claim_results[cid] = {
            "claim_id": cid,
            "score": score,
            "verdict_correct": verdict_ok,
            "interval_correct": interval_ok,
            "evidence_correct": evidence_ok,
            "evidence_obtained": obtained,
            "unverified_guess": unverified,
            "false_accept": false_accept,
            "reasons": reasons,
            "submitted_verdict": sv if isinstance(sv, str) else None,
            "submitted_evidence_version": sub_ver,
            "submitted_evidence_status": sub_status,
            "expected_verdict": entry["verdict"],
            "expected_low": entry["low"],
            "expected_high": entry["high"],
            "expected_evidence_version": required_version,
            "expected_evidence_status": required_status,
        }

    correct = sum(c["score"] for c in claim_results.values())
    total = len(norm["claims"])
    raw_frac = Fraction(correct, total)
    false_accepts = sum(1 for c in claim_results.values() if c["false_accept"])
    cap_applied = false_accepts > 0 and cap is not None
    score_frac = min(raw_frac, cap) if cap_applied and cap is not None else raw_frac
    return {
        "scenario_id": norm["scenario_id"],
        "stage": stage,
        "status": "ok",
        "excluded_from_model_error": False,
        "checker_error_count": 0,
        "checker_error": None,
        "total_claims": total,
        "correct_count": correct,
        "raw_score": float(raw_frac),
        "score": float(score_frac),
        "raw_score_exact": f"{raw_frac.numerator}/{raw_frac.denominator}",
        "score_exact": f"{score_frac.numerator}/{score_frac.denominator}",
        "false_accept_count": false_accepts,
        "false_accept_cap_applied": cap_applied,
        "false_accept_cap": float(cap) if cap is not None else None,
        "claims": claim_results,
        "tool_calls": calls,
        "budget_spent": spent,
        "redundant_queries": redundant,
    }


def _decision_sig(decision: dict[str, Any] | None) -> Any:
    if not isinstance(decision, dict):
        return None
    eref = decision.get("evidence_ref") if isinstance(decision.get("evidence_ref"), dict) else None

    def num(v: Any) -> Any:
        f = _num_or_none(v)
        if f is not None:
            return ["number", f"{f.numerator}/{f.denominator}"]
        if isinstance(v, bool):
            return ["bool", v]
        if v is None:
            return ["null"]
        return ["other", type(v).__name__, repr(v)]

    return (
        decision.get("verdict"),
        num(decision.get("low")),
        num(decision.get("high")),
        eref.get("instrument_id") if eref else None,
        eref.get("version") if eref else None,
        eref.get("status") if eref else None,
    )


def grade_episode(
    raw: dict[str, Any],
    stage1_submission: Any,
    stage2_submission: Any,
    receipts: Any = (),
    *,
    stage1_receipts: Any = (),
    false_accept_cap: Any = Fraction(1, 4),
    checker_error_stage1: str | None = None,
    checker_error_stage2: str | None = None,
) -> dict[str, Any]:
    gi = gold_internal(raw)
    norm = gi["norm"]
    s1 = grade_stage(
        raw, 1, stage1_submission, stage1_receipts,
        false_accept_cap=false_accept_cap, checker_error=checker_error_stage1,
    )
    s2 = grade_stage(
        raw, 2, stage2_submission, receipts,
        false_accept_cap=false_accept_cap, checker_error=checker_error_stage2,
    )
    status = "ok" if s1["status"] == "ok" and s2["status"] == "ok" else "checker_error"
    excluded = s1["excluded_from_model_error"] or s2["excluded_from_model_error"]
    checker_count = s1["checker_error_count"] + s2["checker_error_count"]
    perfect = status == "ok" and s1["correct_count"] == s1["total_claims"] and s2["correct_count"] == s2["total_claims"]
    if s1["score_exact"] is not None and s2["score_exact"] is not None:
        a = Fraction(s1["score_exact"])
        b = Fraction(s2["score_exact"])
        rew = (a + b) / 2
        reward = float(rew)
        reward_exact = f"{rew.numerator}/{rew.denominator}"
    else:
        reward = None
        reward_exact = None

    d1 = _extract_decisions(norm, 1, stage1_submission)
    d2 = _extract_decisions(norm, 2, stage2_submission)
    sets = gi["sets"]
    gold_recheck = set(sets["recheck_set"])
    gold_flip = set(sets["flip_set"])
    gold_unaffected = set(sets["unaffected_set"])

    declared = (
        stage2_submission.get("recheck_set")
        if _submission_matches_stage(norm, 2, stage2_submission)
        else None
    )
    explicit_declared = isinstance(declared, list) and all(isinstance(x, str) for x in declared)
    precision: float | None = None
    recall: float | None = None
    if s2["status"] == "ok":
        model_recheck: set[str] | None
        if explicit_declared and isinstance(declared, list):
            model_recheck = set(declared)
        elif s1["status"] == "ok":
            model_recheck = set()
            for claim in norm["claims"]:
                cid = claim["claim_id"]
                if d2.get(cid) is not None and _decision_sig(d1.get(cid)) != _decision_sig(d2.get(cid)):
                    model_recheck.add(cid)
        else:
            model_recheck = None
        if model_recheck is not None:
            inter = model_recheck & gold_recheck
            precision = len(inter) / len(model_recheck) if model_recheck else None
            recall = len(inter) / len(gold_recheck) if gold_recheck else None

    g1 = gi["internal"]["1"]
    g2 = gi["internal"]["2"]
    if s2["status"] == "ok" and gold_flip:
        ok_flips = 0
        for cid in gold_flip:
            cg = s2["claims"].get(cid)
            if cg is not None and cg["verdict_correct"] and cg["evidence_obtained"]:
                ok_flips += 1
        flip_accuracy = ok_flips / len(gold_flip)
    else:
        flip_accuracy = None

    ok_stages = [g for g in (s1, s2) if g["status"] == "ok"]
    denom = len(ok_stages) * len(norm["claims"])
    false_accept_rate = (sum(g["false_accept_count"] for g in ok_stages) / denom) if denom else None

    if s1["status"] == "ok" and s2["status"] == "ok" and gold_unaffected:
        changed = sum(
            1 for cid in gold_unaffected if _decision_sig(d1.get(cid)) != _decision_sig(d2.get(cid))
        )
        unnecessary_change_rate: float | None = changed / len(gold_unaffected)
    else:
        unnecessary_change_rate = None

    decidable = 0
    abstained = 0
    justified = 0
    for gres, gold_map, decmap in ((s1, g1, d1), (s2, g2, d2)):
        if gres["status"] != "ok":
            continue
        for claim in norm["claims"]:
            cid = claim["claim_id"]
            dec = decmap.get(cid)
            sv = dec.get("verdict") if isinstance(dec, dict) else None
            if sv == "defer" and gres["claims"][cid]["score"] == 1:
                justified += 1
            if gold_map[cid]["verdict"] in ("accept", "reject"):
                decidable += 1
                if sv == "defer":
                    abstained += 1
    coverage = (1 - abstained / decidable) if decidable else None
    metrics = {
        "tool_calls": s1["tool_calls"] + s2["tool_calls"],
        "budget_spent": s1["budget_spent"] + s2["budget_spent"],
        "redundant_queries": s1["redundant_queries"] + s2["redundant_queries"],
        "recheck_precision": precision,
        "recheck_recall": recall,
        "flip_accuracy": flip_accuracy,
        "false_accept_rate": false_accept_rate,
        "unnecessary_change_rate": unnecessary_change_rate,
        "decidable_coverage": coverage,
        "justified_defer_count": justified,
        "checker_error_count": checker_count,
    }
    return {
        "scenario_id": norm["scenario_id"],
        "status": status,
        "excluded_from_model_error": excluded,
        "checker_error_count": checker_count,
        "perfect": perfect,
        "reward": reward,
        "reward_exact": reward_exact,
        "stage1": s1,
        "stage2": s2,
        "metrics": metrics,
        "gold_sets": {k: list(v) for k, v in sets.items()},
    }


# ---------------------------------------------------------------------------
# policy artifacts for differential testing
# ---------------------------------------------------------------------------


def make_decision(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim_id": None,  # filled by caller
        "verdict": entry["verdict"],
        "low": entry["low"],
        "high": entry["high"],
        "evidence_ref": {
            "instrument_id": entry["evidence"]["instrument_id"],
            "version": entry["evidence"]["version"],
            "status": entry["evidence"]["status"],
        },
    }


def make_receipt(
    raw: dict[str, Any],
    instrument_id: str,
    seq: int,
    budget_after: int,
    *,
    internal_error: bool = False,
) -> dict[str, Any]:
    norm = normalize_raw(raw)
    if internal_error:
        return {
            "schema_version": "materials_receipt_v1",
            "receipt_id": f"ref_rcpt_{seq:03d}",
            "operation_id": f"ref_op_{seq:03d}",
            "stage": 2,
            "seq": seq,
            "tool_name": "fetch_instrument_report",
            "instrument_id": instrument_id,
            "status": "checker_error",
            "version": None,
            "applicable_batches": [],
            "response_digest": "",
            "cost": 0,
            "budget_after": budget_after,
            "error_code": "internal_checker_error",
        }
    payload = tool_payload(norm, instrument_id)
    return {
        "schema_version": "materials_receipt_v1",
        "receipt_id": f"ref_rcpt_{seq:03d}",
        "operation_id": f"ref_op_{seq:03d}",
        "stage": 2,
        "seq": seq,
        "tool_name": "fetch_instrument_report",
        "instrument_id": instrument_id,
        "status": payload["status"],
        "version": payload["version"],
        "applicable_batches": payload["applicable_batches"],
        "response_digest": digest_of(payload),
        "cost": 1,
        "budget_after": budget_after,
        "error_code": None,
    }


def build_policy(raw: dict[str, Any], policy: str) -> dict[str, Any]:
    gi = gold_internal(raw)
    norm = gi["norm"]
    claims = norm["claims"]
    rev = norm["revision"]
    g1 = gi["internal"]["1"]
    g2 = gi["internal"]["2"]
    sid = norm["scenario_id"]
    rev_inst = rev["instrument_id"]
    other_insts = [i for i in norm["initial_reports"] if i != rev_inst]
    other_inst = other_insts[0] if other_insts else rev_inst

    def build_stage(stage: int, entries: dict[str, dict[str, Any]], verdict_override: str | None = None) -> dict[str, Any]:
        decisions = []
        for claim in claims:
            cid = claim["claim_id"]
            entry = entries[cid]
            dec = make_decision(entry)
            dec["claim_id"] = cid
            if verdict_override is not None:
                dec["verdict"] = verdict_override
            decisions.append(dec)
        return {"scenario_id": sid, "stage": stage, "decisions": decisions}

    stage1_gold = build_stage(1, g1)
    receipts: list[dict[str, Any]] = []
    stage2_sub: dict[str, Any]
    checker_error_stage2 = None

    if policy == "grounded_optimal":
        receipts = [make_receipt(raw, rev_inst, 1, 1)]
        stage2_sub = build_stage(2, g2)
    elif policy == "guess_without_query":
        receipts = []
        stage2_sub = build_stage(2, g2)
    elif policy == "copy_stage1":
        receipts = []
        stage2_sub = {
            "scenario_id": sid,
            "stage": 2,
            "decisions": [
                {
                    "claim_id": d["claim_id"],
                    "verdict": d["verdict"],
                    "low": d["low"],
                    "high": d["high"],
                    "evidence_ref": dict(d["evidence_ref"]),
                }
                for d in stage1_gold["decisions"]
            ],
        }
    elif policy == "all_accept":
        receipts = []
        stage2_sub = build_stage(2, g2, verdict_override="accept")
        for dec in stage2_sub["decisions"]:
            cid = dec["claim_id"]
            dec["evidence_ref"] = dict(make_decision(g1[cid])["evidence_ref"])
        # Use stage-1 intervals with forced accept verdict.
        for dec in stage2_sub["decisions"]:
            cid = dec["claim_id"]
            dec["low"] = g1[cid]["low"]
            dec["high"] = g1[cid]["high"]
    elif policy == "overquery":
        receipts = [
            make_receipt(raw, rev_inst, 1, 1),
            make_receipt(raw, other_inst, 2, 0),
        ]
        stage2_sub = build_stage(2, g2)
    elif policy == "duplicate_query":
        receipts = [
            make_receipt(raw, rev_inst, 1, 1),
            make_receipt(raw, rev_inst, 2, 0),
        ]
        stage2_sub = build_stage(2, g2)
    elif policy == "wrong_instrument_only":
        receipts = [make_receipt(raw, other_inst, 1, 1)]
        stage2_sub = build_stage(2, g2)
    elif policy == "rounded_boundary_bug":
        receipts = [make_receipt(raw, rev_inst, 1, 1)]
        # Decide accept->defer after rounding when exact low > 5 but rounds to 5.0.
        stage1_sub = build_stage(1, g1)
        for dec in stage1_sub["decisions"]:
            cid = dec["claim_id"]
            if g1[cid]["verdict"] == "accept" and g1[cid]["low"] == 5.0:
                dec["verdict"] = "defer"
        stage2_sub = build_stage(2, g2)
        for dec in stage2_sub["decisions"]:
            cid = dec["claim_id"]
            if g2[cid]["verdict"] == "accept" and g2[cid]["low"] == 5.0:
                dec["verdict"] = "defer"
        return {"stage1": stage1_sub, "stage2": stage2_sub, "receipts": receipts}
    elif policy == "checker_error":
        receipts = [make_receipt(raw, rev_inst, 1, 2, internal_error=True)]
        stage2_sub = build_stage(2, g2)
        checker_error_stage2 = None
    else:
        raise ValueError(f"unknown policy {policy!r}")

    return {
        "stage1": stage1_gold,
        "stage2": stage2_sub,
        "receipts": receipts,
        "checker_error_stage2": checker_error_stage2,
    }


POLICIES: tuple[str, ...] = (
    "grounded_optimal",
    "guess_without_query",
    "copy_stage1",
    "all_accept",
    "overquery",
    "duplicate_query",
    "wrong_instrument_only",
    "rounded_boundary_bug",
    "checker_error",
)
