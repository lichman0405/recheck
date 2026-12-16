"""In-process stub dagmem backend for offline core unit tests only.

This is NOT a dagmem implementation used in evidence or integration tests:
tests marked ``@pytest.mark.dagmem`` always invoke the real Rust binary. The
stub exists solely to exercise the projector's outbox/crash-replay state
machine, visibility table, watermark guard and unified arm interface in an
environment without the Rust toolchain.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

_STORES: dict[str, dict[str, Any]] = {}


def reset_stub_stores() -> None:
    _STORES.clear()


def _oid(prefix: str, payload: Any) -> str:
    digest = hashlib.sha256(f"{prefix}:{json.dumps(payload, sort_keys=True, default=str)}".encode()).hexdigest()
    return f"b3:{digest}"


class _State:
    def __init__(self, store: Path) -> None:
        key = str(store.resolve())
        if key not in _STORES:
            _STORES[key] = {
                "counter": 3,
                "sessions": 0,
                "nodes": {},
                "edges": [],
                "commits": [],
                "explicit": {},
                "status_events": [],
                "superseded_by": {},
                "seq": 3,
            }
        self.data = _STORES[key]

    def _next_seq(self) -> int:
        self.data["seq"] += 1
        return self.data["seq"]


class StubDagmemBackend:
    def __init__(self, store: Path | str) -> None:
        self.store = Path(store)
        self._state = _State(self.store)
        self.data = self._state.data

    def init(self) -> dict[str, Any]:
        commit = _oid("init", {"store": str(self.store), "seq": self._state._next_seq()})
        self.data["commits"].append(
            {
                "id": commit,
                "parents": [],
                "added": [],
                "records": [],
                "op": "init",
                "session": None,
                "created_at": "2026-01-01T00:00:00Z",
            }
        )
        self.data["init_commit"] = commit
        return {
            "store": str(self.store),
            "branch": "main",
            "core_version": "stub-0.0.0",
        }

    def session_start(
        self,
        *,
        harness: str,
        model: str,
        branch: str = "main",
        read_check: str = "strict",
        project: str | None = None,
        model_version: str | None = None,
        harness_version: str | None = None,
    ) -> dict[str, Any]:
        self.data["sessions"] += 1
        session = _oid("session", {"n": self.data["sessions"], "model": model})
        self.data.setdefault("session_info", {})[session] = {
            "harness": harness,
            "model": model,
            "branch": branch,
            "read_check": read_check,
            "project": project,
        }
        return {
            "session": session,
            "branch": branch,
            "read_check": read_check,
            "project": project,
        }

    def put(
        self,
        *,
        session: str,
        record_type: str,
        body: dict[str, Any],
        inputs: list[str] | tuple[str, ...] = (),
        about: list[str] | tuple[str, ...] = (),
        seen: list[str] | tuple[str, ...] = (),
        supersedes: str | None = None,
        completeness: str | None = None,
        writer: str | None = None,
    ) -> dict[str, Any]:
        seq = self._state._next_seq()
        record_id = _oid("record", {"n": len(self.data["nodes"]), "seq": seq, "body": body})
        derivation_id = _oid("derivation", {"record": record_id, "seq": seq})
        self.data["nodes"][record_id] = {
            "id": record_id,
            "type": record_type,
            "body": json.loads(json.dumps(body)),
            "seq": seq,
            "session": session,
        }
        declared = list(dict.fromkeys([*inputs, *about]))
        for dep in declared:
            self.data["edges"].append(
                {"from": dep, "to": record_id, "rel": "declared", "kind": "edge"}
            )
        for dep in about:
            self.data["edges"].append({"from": dep, "to": record_id, "rel": "about", "kind": "edge"})
        if supersedes is not None:
            self.data["edges"].append(
                {"from": record_id, "to": supersedes, "rel": "supersedes", "kind": "edge"}
            )
            self.data["superseded_by"].setdefault(supersedes, []).append(record_id)
        commit = _oid("commit", {"op": "put", "record": record_id, "seq": seq})
        self.data["commits"].append(
            {
                "id": commit,
                "parents": [],
                "added": [record_id, derivation_id],
                "records": [record_id],
                "op": "put",
                "session": session,
                "created_at": "2026-01-01T00:00:00Z",
            }
        )
        return {
            "id": record_id,
            "derivation": derivation_id,
            "commit": commit,
            "declared_inputs": declared,
            "observed_inputs": [],
            "seen_inputs": [],
            "promoted_inputs": [],
        }

    def _effective(self, record_id: str) -> str:
        node = self.data["nodes"][record_id]
        explicit = self.data["explicit"].get(record_id, "valid")
        if explicit == "revoked":
            return "revoked"
        if explicit == "disputed":
            return "disputed"
        if self.data["superseded_by"].get(record_id):
            return "stale" if self.data.get("_superseded_marks_stale") else "valid"
        # simple transitive revoked propagation through declared edges
        revoked = {
            rid for rid, st in self.data["explicit"].items() if st == "revoked"
        }
        if not revoked:
            return "valid"
        # BFS upstream from record via declared edges
        upstream_map: dict[str, list[str]] = {}
        for edge in self.data["edges"]:
            if edge["rel"] == "declared":
                upstream_map.setdefault(edge["to"], []).append(edge["from"])
        stack = [record_id]
        seen = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur != record_id and cur in revoked:
                return "suspect"
            for pred in upstream_map.get(cur, []):
                stack.append(pred)
        # direct superseded input marks stale
        for edge in self.data["edges"]:
            if edge["rel"] == "declared" and edge["to"] == record_id:
                if self.data["superseded_by"].get(edge["from"]):
                    return "stale"
        return "valid"

    def status_set(
        self,
        *,
        session: str,
        record_id: str,
        status: str,
        reason: str,
        evidence: list[str] | tuple[str, ...] = (),
    ) -> dict[str, Any]:
        seq = self._state._next_seq()
        event_id = _oid("status", {"record": record_id, "status": status, "seq": seq, "reason": reason})
        self.data["explicit"][record_id] = status
        self.data["status_events"].append(
            {"id": event_id, "target": record_id, "status": status, "reason": reason, "seq": seq}
        )
        commit = _oid("commit", {"op": "status set", "event": event_id, "seq": seq})
        self.data["commits"].append(
            {
                "id": commit,
                "parents": [],
                "added": [event_id],
                "records": [],
                "op": "status set",
                "session": session,
                "created_at": "2026-01-01T00:00:00Z",
            }
        )
        return {"event": event_id, "commit": commit}

    def get(
        self,
        *,
        session: str,
        record_id: str,
        max_reasons: int | None = None,
        max_path: int | None = None,
        writer: str | None = None,
    ) -> dict[str, Any]:
        node = self.data["nodes"][record_id]
        return {
            "id": record_id,
            "type": node["type"],
            "body": node["body"],
            "blobs": [],
            "seq": node["seq"],
            "created_at": "2026-01-01T00:00:00Z",
            "supersedes": None,
            "superseded_by": list(self.data["superseded_by"].get(record_id, [])),
            "about": [],
            "created_by": {},
            "derivation": {"id": "b3:stub", "declared_inputs": [], "observed_inputs": [],
                           "seen_inputs": [], "promoted_inputs": [], "completeness": "unknown"},
            "status": {
                "effective": self._effective(record_id),
                "explicit": self.data["explicit"].get(record_id, "valid"),
                "reasons": [],
                "reasons_total": 0,
                "reasons_truncated": False,
            },
        }

    def status_show(
        self,
        *,
        session: str,
        record_id: str,
        max_reasons: int | None = None,
        max_path: int | None = None,
    ) -> dict[str, Any]:
        return {
            "id": record_id,
            "effective": self._effective(record_id),
            "explicit": self.data["explicit"].get(record_id, "valid"),
            "reasons": [],
            "reasons_total": 0,
            "reasons_truncated": False,
            "superseded_by": list(self.data["superseded_by"].get(record_id, [])),
        }

    def _text(self, record_id: str) -> str:
        body = self.data["nodes"][record_id]["body"]
        return str(body.get("text", "")) if isinstance(body, dict) else ""

    def search(
        self,
        *,
        session: str,
        query: str,
        type: str | None = None,
        include_revoked: bool = False,
        limit: int | None = None,
        scope: str | None = None,
        writer: str | None = None,
    ) -> dict[str, Any]:
        terms = [t for t in re.findall(r"[a-z0-9_]+", query.lower())]
        scored = []
        for rid, node in self.data["nodes"].items():
            if type is not None and node["type"] != type:
                continue
            effective = self._effective(rid)
            if effective == "revoked" and not include_revoked:
                continue
            text = f"{node['type']} {self._text(rid)}".lower()
            score = sum(1 for t in terms if t in text)
            if score > 0:
                scored.append((score, node["seq"], rid, node, effective))
        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        if limit is not None:
            scored = scored[:limit]
        results = [
            {
                "id": rid,
                "type": node["type"],
                "score": float(score),
                "snippet": self._text(rid)[:240],
                "effective": effective,
                "project": None,
            }
            for score, _seq, rid, node, effective in scored
        ]
        return {"results": results}

    def context(
        self,
        *,
        session: str,
        query: str,
        budget_chars: int | None = None,
        scope: str | None = None,
        writer: str | None = None,
    ) -> dict[str, Any]:
        limit = 20 if budget_chars is None else 20
        search = self.search(session=session, query=query, limit=limit)
        chunks: list[str] = []
        included: list[str] = []
        total = 0
        for item in search["results"]:
            chunk = f"{item['id']}\n{item['type']}\n{item['effective']}\n{self._text(item['id'])}"
            if budget_chars is not None and total + len(chunk) > budget_chars:
                continue
            chunks.append(chunk)
            included.append(item["id"])
            total += len(chunk)
        return {"text": "\n".join(chunks), "included": included}

    def review(
        self,
        *,
        session: str,
        type: str | None = None,
        scope: str | None = None,
        include_superseded: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        items = []
        for rid, node in sorted(self.data["nodes"].items(), key=lambda kv: kv[1]["seq"]):
            if type is not None and node["type"] != type:
                continue
            if self._effective(rid) != "suspect":
                continue
            items.append(
                {
                    "id": rid,
                    "type": node["type"],
                    "seq": node["seq"],
                    "project": None,
                    "direct_causes": [],
                    "via": [],
                    "superseded_by": [],
                }
            )
        if limit is not None:
            items = items[:limit]
        return {"items": items, "total": len(items), "truncated": False}

    def impact(self, *, session: str, record_id: str, limit: int | None = None) -> dict[str, Any]:
        return {
            "target": record_id,
            "would_be_suspect": [],
            "would_be_possibly_affected": [],
            "would_be_suspect_total": 0,
            "would_be_possibly_affected_total": 0,
            "already_suspect_total": 0,
            "already_possibly_affected_total": 0,
            "truncated": False,
        }

    def trace(
        self,
        *,
        session: str,
        record_id: str,
        direction: str,
        deps: str | None = None,
        depth: int | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        if direction == "down":
            for edge in self.data["edges"]:
                if edge["rel"] == "declared" and edge["from"] == record_id:
                    target = edge["to"]
                    if target in self.data["nodes"]:
                        edges.append({"from": record_id, "to": target, "kind": "declared"})
                        if not any(n["id"] == target for n in nodes):
                            nodes.append(
                                {
                                    "id": target,
                                    "type": self.data["nodes"][target]["type"],
                                    "effective": self._effective(target),
                                }
                            )
        else:
            for edge in self.data["edges"]:
                if edge["rel"] == "declared" and edge["to"] == record_id:
                    source = edge["from"]
                    if source in self.data["nodes"]:
                        edges.append({"from": source, "to": record_id, "kind": "declared"})
                        if not any(n["id"] == source for n in nodes):
                            nodes.append(
                                {
                                    "id": source,
                                    "type": self.data["nodes"][source]["type"],
                                    "effective": self._effective(source),
                                }
                            )
        return {
            "root": record_id,
            "nodes": nodes,
            "edges": edges,
            "nodes_total": len(nodes),
            "truncated": False,
        }

    def branch_create(self, *, name: str, from_branch: str | None = None) -> dict[str, Any]:
        return {"name": name, "head": self.data.get("init_commit", "b3:stub")}

    def branch_list(self) -> dict[str, Any]:
        return {"branches": [{"name": "main", "head": self.data.get("init_commit", "b3:stub")}]}

    def log(self, *, branch: str | None = None, limit: int | None = None) -> dict[str, Any]:
        commits = list(reversed(self.data["commits"]))
        if limit is not None:
            commits = commits[:limit]
        return {"commits": commits}

    def reindex(self) -> dict[str, Any]:
        return {"ok": True}

    def verify(self) -> dict[str, Any]:
        return {"ok": True, "objects": len(self.data["nodes"]), "corrupt": []}

    def export(self, *, branch: str | None = None) -> dict[str, Any]:
        nodes = []
        for rid, node in sorted(self.data["nodes"].items(), key=lambda kv: kv[1]["seq"]):
            nodes.append(
                {
                    "kind": "node",
                    "id": rid,
                    "type": node["type"],
                    "seq": node["seq"],
                    "created_at": "2026-01-01T00:00:00Z",
                    "body": node["body"],
                    "effective": self._effective(rid),
                    "created_by": {},
                }
            )
        return {
            "counts": {"nodes": len(nodes), "edges": len(self.data["edges"])},
            "nodes": nodes,
            "edges": list(self.data["edges"]),
        }

    def stats(self, *, by: str, branch: str | None = None) -> dict[str, Any]:
        return {"groups": []}


def stub_backend_factory(store: Path) -> StubDagmemBackend:
    return StubDagmemBackend(store)


__all__ = ["StubDagmemBackend", "reset_stub_stores", "stub_backend_factory"]
