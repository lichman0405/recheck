"""JSON-output contract suite for the real Rust dagmem binary (P4.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from recheck.memory.dagmem_client import DagmemClient, dagmem_version, sha256_file


def _check(name: str, passed: bool, detail: Any = None) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def run_cli_contract_suite(binary: Path | str, work_dir: Path | str) -> dict[str, Any]:
    """Exercise the full dagmem CLI JSON contract against the real binary."""
    binary = Path(binary)
    work_dir = Path(work_dir)
    store = work_dir / "contract_store"
    client = DagmemClient(binary, store)
    checks: list[dict[str, Any]] = []
    artifacts: dict[str, Any] = {}

    init = client.init()
    checks.append(
        _check(
            "init",
            init.get("branch") == "main"
            and isinstance(init.get("core_version"), str)
            and bool(init.get("core_version"))
            and init.get("store") == str(store),
            {"keys": sorted(init), "branch": init.get("branch"), "core_version": init.get("core_version")},
        )
    )

    session_info = client.session_start(
        harness="contract-harness",
        model="contract-model",
        model_version="1",
        branch="main",
        read_check="strict",
        project="project-contract",
    )
    session = session_info["session"]
    checks.append(
        _check(
            "session_start",
            session.startswith("b3:")
            and session_info.get("branch") == "main"
            and session_info.get("read_check") == "strict"
            and session_info.get("project") == "project-contract",
            {k: session_info.get(k) for k in ("session", "branch", "read_check", "project")},
        )
    )

    put_base = client.put(
        session=session,
        record_type="evidence",
        body={"text": "contract base measurement alpha beta gamma"},
    )
    base_id = put_base["id"]
    checks.append(
        _check(
            "put",
            base_id.startswith("b3:")
            and put_base["derivation"].startswith("b3:")
            and put_base["commit"].startswith("b3:")
            and put_base["declared_inputs"] == []
            and put_base["observed_inputs"] == []
            and put_base["seen_inputs"] == []
            and put_base["promoted_inputs"] == [],
            {"keys": sorted(put_base)},
        )
    )

    put_claim = client.put(
        session=session,
        record_type="claim",
        body={"text": "contract claim derived from base measurement"},
        inputs=[base_id],
    )
    claim_id = put_claim["id"]
    checks.append(
        _check(
            "put_declared_input",
            put_claim["declared_inputs"] == [base_id]
            and put_claim["derivation"].startswith("b3:"),
            {"declared_inputs": put_claim["declared_inputs"]},
        )
    )

    get_base = client.get(session=session, record_id=base_id)
    status = get_base.get("status", {})
    checks.append(
        _check(
            "get",
            get_base["id"] == base_id
            and get_base["type"] == "evidence"
            and get_base["body"].get("text") == "contract base measurement alpha beta gamma"
            and status.get("effective") == "valid"
            and status.get("explicit") == "valid"
            and isinstance(status.get("reasons"), list)
            and "derivation" in get_base
            and "created_by" in get_base,
            {"keys": sorted(get_base), "effective": status.get("effective")},
        )
    )

    search = client.search(session=session, query="contract measurement", limit=10)
    results = search.get("results", [])
    search_ids = [item.get("id") for item in results]
    checks.append(
        _check(
            "search",
            isinstance(results, list)
            and base_id in search_ids
            and all(
                set(item.keys()) >= {"id", "type", "score", "snippet", "effective", "project"}
                for item in results
            ),
            {"result_count": len(results), "matched_base": base_id in search_ids},
        )
    )

    context = client.context(session=session, query="contract measurement", budget_chars=400)
    checks.append(
        _check(
            "context",
            isinstance(context.get("text"), str)
            and isinstance(context.get("included"), list)
            and len(context["text"]) <= 400
            and base_id in context["included"],
            {"included": len(context.get("included", [])), "text_len": len(context.get("text", ""))},
        )
    )

    status_set = client.status_set(
        session=session,
        record_id=base_id,
        status="revoked",
        reason="contract revocation",
    )
    status_show = client.status_show(session=session, record_id=base_id)
    checks.append(
        _check(
            "status_set_and_show",
            status_set["event"].startswith("b3:")
            and status_set["commit"].startswith("b3:")
            and status_show["id"] == base_id
            and status_show["effective"] == "revoked"
            and status_show["explicit"] == "revoked"
            and isinstance(status_show["reasons"], list)
            and isinstance(status_show["reasons_total"], int)
            and isinstance(status_show["reasons_truncated"], bool)
            and isinstance(status_show["superseded_by"], list),
            {"effective": status_show.get("effective"), "explicit": status_show.get("explicit")},
        )
    )

    review = client.review(session=session)
    review_items = review.get("items", [])
    review_claim = [item for item in review_items if item.get("id") == claim_id]
    checks.append(
        _check(
            "review",
            isinstance(review_items, list)
            and isinstance(review.get("total"), int)
            and isinstance(review.get("truncated"), bool)
            and bool(review_claim)
            and any(
                cause.get("cause") == base_id
                for cause in review_claim[0].get("direct_causes", [])
            )
            and "via" in review_claim[0]
            and "superseded_by" in review_claim[0],
            {"total": review.get("total"), "claim_present": bool(review_claim)},
        )
    )

    impact = client.impact(session=session, record_id=base_id)
    required_impact_keys = {
        "target",
        "would_be_suspect",
        "would_be_possibly_affected",
        "would_be_suspect_total",
        "would_be_possibly_affected_total",
        "already_suspect_total",
        "already_possibly_affected_total",
        "truncated",
    }
    checks.append(
        _check(
            "impact",
            required_impact_keys <= set(impact.keys()) and impact.get("target") == base_id,
            {"keys_present": sorted(required_impact_keys & set(impact.keys())),
             "already_suspect_total": impact.get("already_suspect_total")},
        )
    )

    trace = client.trace(session=session, record_id=base_id, direction="down")
    trace_nodes = trace.get("nodes", [])
    trace_edges = trace.get("edges", [])
    checks.append(
        _check(
            "trace",
            trace.get("root") == base_id
            and any(node.get("id") == claim_id for node in trace_nodes)
            and any(
                edge.get("from") == base_id
                and edge.get("to") == claim_id
                and edge.get("kind") == "declared"
                for edge in trace_edges
            )
            and isinstance(trace.get("nodes_total"), int)
            and isinstance(trace.get("truncated"), bool),
            {"nodes": len(trace_nodes), "edges": len(trace_edges)},
        )
    )

    branch_created = client.branch_create(name="contract-dev")
    branch_list = client.branch_list()
    names = {item.get("name") for item in branch_list.get("branches", [])}
    checks.append(
        _check(
            "branch_create_and_list",
            branch_created.get("name") == "contract-dev"
            and branch_created.get("head", "").startswith("b3:")
            and {"main", "contract-dev"} <= names,
            {"branch_name": branch_created.get("name"), "branch_count": len(names)},
        )
    )

    reindex = client.reindex()
    checks.append(_check("reindex", reindex.get("ok") is True, {"ok": reindex.get("ok")}))

    verify = client.verify()
    checks.append(
        _check(
            "verify",
            verify.get("ok") is True
            and isinstance(verify.get("objects"), int)
            and verify.get("corrupt") == [],
            {"ok": verify.get("ok"), "objects": verify.get("objects"), "corrupt": verify.get("corrupt")},
        )
    )

    error_checks: list[dict[str, Any]] = []
    missing = client.call_raw_error(
        ["get", "--session", session, "--id", "b3:" + "0" * 64]
    )
    error_checks.append(
        _check(
            "error_not_found_exit_2",
            missing["exit_code"] == 2
            and isinstance(missing["error"], dict)
            and missing["error"].get("code") == "not_found",
            {"exit_code": missing["exit_code"], "code": (missing["error"] or {}).get("code")},
        )
    )
    invalid_body = client.call_raw_error(
        ["put", "--session", session, "--type", "note", "--body", "not-json"]
    )
    error_checks.append(
        _check(
            "error_invalid_argument_exit_2",
            invalid_body["exit_code"] == 2
            and isinstance(invalid_body["error"], dict)
            and invalid_body["error"].get("code") == "invalid_argument",
            {"exit_code": invalid_body["exit_code"], "code": (invalid_body["error"] or {}).get("code")},
        )
    )
    duplicate_branch = client.call_raw_error(
        ["branch", "create", "--name", "contract-dev"]
    )
    error_checks.append(
        _check(
            "error_already_exists_exit_2",
            duplicate_branch["exit_code"] == 2
            and isinstance(duplicate_branch["error"], dict)
            and duplicate_branch["error"].get("code") == "already_exists",
            {"exit_code": duplicate_branch["exit_code"], "code": (duplicate_branch["error"] or {}).get("code")},
        )
    )
    checks.extend(error_checks)

    artifacts["base_id"] = base_id
    artifacts["claim_id"] = claim_id
    artifacts["session"] = session
    return {
        "schema_version": "recheck.p41.dagmem_contract.v1",
        "binary_version": dagmem_version(binary),
        "binary_sha256": sha256_file(binary),
        "checks": checks,
        "check_count": len(checks),
        "passed": all(item["passed"] for item in checks),
        "artifacts": artifacts,
    }


__all__ = ["run_cli_contract_suite"]
