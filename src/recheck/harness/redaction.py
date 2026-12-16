"""Strict secret/path/endpoint redaction for P3.2 real harness traces and evidence."""

from __future__ import annotations

import getpass
import os
from pathlib import Path
import re
import socket
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

_SECRET_ENV_HINTS = (
    "KEY",
    "TOKEN",
    "AUTH",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
)
_SECRET_ENV_EXACT = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
)

_URL_RE = re.compile(r"\b(https?)://([^/\s\"'<>]+)([^\s\"'<>]*)?", re.IGNORECASE)
_IPV4_RE = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?![\w.])")
_LOOPBACK_PORT_RE = re.compile(r"\b(?:127\.0\.0\.1|localhost|::1):\d{2,5}\b")
_HOME_RE = re.compile(r"/(?:home|Users)/[^/\s\"'\]\)]+")
_ROOT_HOME_RE = re.compile(r"/(?:root)(?=/|\b)")
_TMP_RE = re.compile(r"/(?:tmp|var/folders)/[^\s\"'<>]+")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{6,}")
_KEY_VALUE_RE = re.compile(
    r"(?i)\b(api[_-]?key|auth[_-]?token|access[_-]?token|refresh[_-]?token|"
    r"client[_-]?secret|password|secret|authorization)\b([\"']?\s*[:=]\s*[\"']?)"
    r"([^\s\"',;}\]\)]+)"
)
_SK_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _secret_values_from_env(env: Mapping[str, str]) -> set[str]:
    values: set[str] = set()
    for key, value in env.items():
        if not isinstance(value, str) or len(value) < 6:
            continue
        upper = key.upper()
        if key in _SECRET_ENV_EXACT or any(hint in upper for hint in _SECRET_ENV_HINTS):
            # URLs are not credentials by themselves; avoid replacing entire URL fragments.
            if value.startswith(("http://", "https://")):
                continue
            values.add(value)
            # Also scrub the part after '=' if the env value is KEY=value-ish.
            if "=" in value:
                tail = value.split("=", 1)[1].strip().strip("\"'")
                if len(tail) >= 6:
                    values.add(tail)
    return values


class Redactor:
    """Deterministic text/object redactor.

    Secrets are sourced only from explicitly supplied values and process
    environment variables; secrets are never logged or returned.  Regex rules
    also scrub generic credentials, bearer tokens, URLs/hosts/ports, home
    directories, usernames, hostnames and email addresses.
    """

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        extra_secrets: Iterable[str] = (),
        username: str | None = None,
        hostname: str | None = None,
    ) -> None:
        source_env = os.environ if env is None else env
        secrets = _secret_values_from_env(source_env)
        for value in extra_secrets:
            if isinstance(value, str) and len(value) >= 4:
                secrets.add(value)
                if value.startswith(("http://", "https://")):
                    parts = urlsplit(value)
                    if parts.netloc:
                        secrets.add(parts.netloc)
                if value.startswith("{"):
                    # Encoded gateway token JSON (base64 handled by caller as extra secret).
                    pass
        # Prefer longest values first so substrings do not leak.
        self._secrets = sorted(secrets, key=len, reverse=True)
        user = username or _safe_username()
        host = hostname or _safe_hostname()
        usernames: set[str] = set()
        if user and len(user) >= 2:
            usernames.add(user)
        for key in ("USER", "USERNAME", "LOGNAME"):
            value = source_env.get(key)
            if isinstance(value, str) and len(value) >= 2:
                usernames.add(value)
        home_value = source_env.get("HOME") or source_env.get("USERPROFILE")
        if isinstance(home_value, str) and home_value.strip():
            base = Path(home_value.strip()).name
            if base and len(base) >= 2:
                usernames.add(base)
        self._usernames = sorted(usernames, key=len, reverse=True)
        self._user_re = None
        self._hostname = host if host and len(host) >= 4 else None
        if self._hostname:
            self._host_re = re.compile(r"(?<![\w.-])" + re.escape(self._hostname) + r"(?![\w.-])")
        else:
            self._host_re = None

    def redact_text(self, text: str) -> str:
        if not isinstance(text, str):
            return text
        out = _ANSI_RE.sub("", text)
        for secret in self._secrets:
            if secret and secret in out:
                out = out.replace(secret, "[REDACTED]")
        out = _URL_RE.sub(self._redact_url_match, out)
        out = _LOOPBACK_PORT_RE.sub("loopback:[REDACTED_PORT]", out)
        out = _IPV4_RE.sub("[REDACTED_HOST]", out)
        out = _BEARER_RE.sub("Bearer [REDACTED]", out)
        out = _KEY_VALUE_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", out)
        out = _SK_TOKEN_RE.sub("[REDACTED]", out)
        out = _HOME_RE.sub("[HOME]", out)
        out = _ROOT_HOME_RE.sub("[HOME]", out)
        out = _TMP_RE.sub("[TMP]", out)
        for uname in self._usernames:
            if uname and uname in out:
                out = re.sub(r"(?<![\w.-])" + re.escape(uname) + r"(?![\w.-])", "[USER]", out)
                if uname in out:
                    out = out.replace(uname, "[USER]")
        if self._hostname and self._hostname in out:
            assert self._host_re is not None
            out = self._host_re.sub("[HOSTNAME]", out)
        out = _EMAIL_RE.sub("[EMAIL]", out)
        return out

    def _redact_url_match(self, match: re.Match[str]) -> str:
        scheme = match.group(1).lower()
        authority = match.group(2)
        host = authority.split("@")[-1]
        if host.startswith("["):
            host = host.split("]")[0] + "]"
        # Determine loopback category only; never preserve real host or port.
        host_only = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
        if host_only in ("127.0.0.1", "localhost", "::1", "[::1]"):
            host_label = "[LOOPBACK]"
        else:
            host_label = "[REDACTED_HOST]"
        path = match.group(3) or ""
        suffix = "/..." if path not in ("", "/") else ""
        return f"{scheme}://{host_label}{suffix}"

    def redact_obj(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, Mapping):
            return {self.redact_text(k) if isinstance(k, str) else k: self.redact_obj(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return [self.redact_obj(v) for v in value]
        if isinstance(value, list):
            return [self.redact_obj(v) for v in value]
        return value


def _safe_username() -> str | None:
    try:
        return getpass.getuser()
    except Exception:
        for key in ("USER", "LOGNAME", "USERNAME"):
            value = os.environ.get(key)
            if value:
                return value
    return None


def _safe_hostname() -> str | None:
    try:
        return socket.gethostname()
    except Exception:
        return None


def sanitize_endpoint(base_url: str | None) -> str:
    """Return a redacted endpoint identifier containing only scheme + host category.

    Real hostnames, ports, paths, userinfo and credentials are never emitted.
    """

    if not isinstance(base_url, str) or not base_url.strip():
        return ""
    try:
        parts = urlsplit(base_url.strip())
    except Exception:
        return ""
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https") or not parts.netloc:
        return ""
    suffix = "/..." if parts.path not in ("", "/") else ""
    return f"{scheme}://[REDACTED_HOST]{suffix}"


def redact_text(text: str, *, env: Mapping[str, str] | None = None, extra_secrets: Iterable[str] = ()) -> str:
    return Redactor(env=env, extra_secrets=extra_secrets).redact_text(text)


def redact_obj(value: Any, *, env: Mapping[str, str] | None = None, extra_secrets: Iterable[str] = ()) -> Any:
    return Redactor(env=env, extra_secrets=extra_secrets).redact_obj(value)


def scan_for_leaks(text: str, *, env: Mapping[str, str] | None = None) -> list[str]:
    """Return a list of leak categories found in ``text`` (empty means clean)."""

    findings: list[str] = []
    source_env = os.environ if env is None else env
    for secret in _secret_values_from_env(source_env):
        if secret and secret in text:
            findings.append("env_secret_value")
            break
    if _BEARER_RE.search(text):
        findings.append("bearer_token")
    if _SK_TOKEN_RE.search(text):
        findings.append("sk_token")
    if _URL_RE.search(text):
        for m in _URL_RE.finditer(text):
            host = m.group(2).split("@")[-1].rsplit(":", 1)[0]
            if host not in ("[REDACTED_HOST]", "[LOOPBACK]", "[REDACTED_PORT]"):
                findings.append("url_host")
                break
    if _IPV4_RE.search(text):
        findings.append("ipv4")
    if _LOOPBACK_PORT_RE.search(text):
        findings.append("port")
    if re.search(r"/(?:home|Users)/[^/\s\"'\]\)\[]+", text):
        findings.append("home_path")
    candidate_users: set[str] = set()
    safe_user = _safe_username()
    if safe_user and len(safe_user) >= 2:
        candidate_users.add(safe_user)
    for key in ("USER", "USERNAME", "LOGNAME"):
        value = source_env.get(key)
        if isinstance(value, str) and len(value) >= 2:
            candidate_users.add(value)
    home_value = source_env.get("HOME") or source_env.get("USERPROFILE")
    if isinstance(home_value, str) and home_value.strip():
        base = Path(home_value.strip()).name
        if base and len(base) >= 2:
            candidate_users.add(base)
    for user in candidate_users:
        if re.search(r"(?<![\w.-])" + re.escape(user) + r"(?![\w.-])", text):
            findings.append("username")
            break
    return findings
