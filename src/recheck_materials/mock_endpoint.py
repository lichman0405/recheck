"""Deterministic local OpenAI-compatible mock inference endpoint.

Runs an HTTP server on 127.0.0.1 with ``/v1/chat/completions`` and records every
request body it receives so tests can prove that Stage 1 and the Stage 2 notice
never receive private future revision data or canary markers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
from typing import Any


def _extract_message_text(body: Mapping[str, Any]) -> str:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
    return "\n".join(parts)


def classify_request_body(body: Mapping[str, Any]) -> str:
    """Coarse public classification of one mock-endpoint request body."""

    tools = body.get("tools")
    has_tools = isinstance(tools, list) and len(tools) > 0
    messages = body.get("messages")
    has_tool_message = isinstance(messages, list) and any(
        isinstance(message, Mapping) and message.get("role") == "tool"
        for message in messages
    )
    text = _extract_message_text(body)
    if has_tools and has_tool_message:
        return "stage2_tool_loop"
    if has_tools and '"stage":2' in text:
        return "stage2_notification"
    if not has_tools and '"stage":1' in text:
        return "stage1"
    if has_tools:
        return "stage2_notification"
    return "other"


def make_chat_completion(
    model: str,
    *,
    content: str | None = None,
    tool_calls: Sequence[Mapping[str, Any]] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant"}
    if content is not None:
        message["content"] = content
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": str(call.get("id") or f"call_{index + 1}"),
                "type": "function",
                "function": {
                    "name": str(call["name"]),
                    "arguments": (
                        call["arguments"]
                        if isinstance(call.get("arguments"), str)
                        else json.dumps(call.get("arguments") or {}, sort_keys=True)
                    ),
                },
            }
            for index, call in enumerate(tool_calls)
        ]
    reason = finish_reason or ("tool_calls" if tool_calls else "stop")
    return {
        "id": "chatcmpl-recheck-mock",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": reason,
            }
        ],
        "usage": {
            "prompt_tokens": 16,
            "completion_tokens": 8,
            "total_tokens": 24,
        },
    }


def chat_stream_events(raw: Mapping[str, Any]) -> list[bytes]:
    """Encode one completion as OpenAI chat-completions SSE events."""

    choice = (raw.get("choices") or [{}])[0]
    message = dict(choice.get("message") or {"role": "assistant", "content": ""})
    if message.get("tool_calls"):
        message["tool_calls"] = [
            {**call, "index": index}
            for index, call in enumerate(message["tool_calls"])
        ]
    chunk = {
        **{key: value for key, value in raw.items() if key != "choices"},
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": message,
                "finish_reason": choice.get("finish_reason"),
            }
        ],
    }
    return [
        f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n".encode("utf-8"),
        b"data: [DONE]\n\n",
    ]


Responder = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]


class MockInferenceEndpoint:
    """Threaded local OpenAI chat-completions endpoint recording all requests."""

    def __init__(self, responder: Responder) -> None:
        self._responder = responder
        self._lock = threading.Lock()
        self._requests: list[dict[str, Any]] = []
        self._state: dict[str, Any] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._requests)

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("mock endpoint is not started")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> "MockInferenceEndpoint":
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
                body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.endswith("/models"):
                    self._send_json(
                        200,
                        {"object": "list", "data": [{"id": "recheck-mock-model", "object": "model"}]},
                    )
                    return
                self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"error": {"message": "invalid JSON"}})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"error": {"message": "body must be object"}})
                    return
                with endpoint._lock:
                    index = len(endpoint._requests)
                    endpoint._requests.append(
                        {
                            "index": index,
                            "path": self.path,
                            "body": body,
                            "classification": classify_request_body(body),
                        }
                    )
                try:
                    spec = endpoint._responder(body, endpoint._state)
                except Exception as exc:  # noqa: BLE001 - surface handler bug as provider error
                    self._send_json(
                        500,
                        {"error": {"message": f"mock responder error: {type(exc).__name__}: {exc}"}},
                    )
                    return
                if spec.get("disconnect"):
                    self.close_connection = True
                    try:
                        self.connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    self.connection.close()
                    return
                if "error" in spec:
                    err = spec["error"]
                    status = int(err.get("status", 400)) if isinstance(err, Mapping) else 400
                    message = str(err.get("message", "provider error")) if isinstance(err, Mapping) else str(err)
                    self._send_json(
                        status,
                        {
                            "error": {
                                "message": message,
                                "type": "server_error" if status >= 500 else "invalid_request_error",
                                "code": status,
                            }
                        },
                    )
                    return
                model = str(body.get("model") or "recheck-mock-model")
                raw_completion = make_chat_completion(
                    model,
                    content=spec.get("content"),
                    tool_calls=spec.get("tool_calls"),
                    finish_reason=spec.get("finish_reason"),
                )
                if body.get("stream"):
                    events = chat_stream_events(raw_completion)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for event in events:
                        self.wfile.write(event)
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self._send_json(200, raw_completion)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        self._server = server
        self._thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> "MockInferenceEndpoint":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


__all__ = [
    "MockInferenceEndpoint",
    "chat_stream_events",
    "classify_request_body",
    "make_chat_completion",
]
