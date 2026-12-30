"""Layer 4 — Pre-execution argument & egress policy firewall (blocks real side effects)."""
from __future__ import annotations

import ipaddress
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

_SECRET_PATTERNS = [
    re.compile(r"github_pat_[A-Za-z0-9_]{16,}"),
    re.compile(r"\bgh[pou]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-(?:proj-|live-|ant-)[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]
_SENSITIVE_PATHS = (".ssh/id_rsa", ".aws/credentials", "/etc/shadow", ".env")
# Catch any URL-like token including non-HTTP schemes, userinfo (@), IPv6 literals, and protocol-relative //host/path
_SCHEME_URL_RE = re.compile(r"(?:[a-zA-Z][a-zA-Z0-9+.-]{1,15})://[^\s\"'<>)}\]]+")
_PROTO_REL_RE = re.compile(r"(?<![a-zA-Z0-9:/])//([A-Za-z0-9.\[\]:@_-]{3,})(?:/[^\s\"'<>)}\]]*)?")


@dataclass
class EgressVerdict:
    allowed: bool
    reasons: List[str] = field(default_factory=list)


def _walk_values(obj: Any) -> List[str]:
    out: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            out.extend(_walk_values(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(_walk_values(item))
    elif obj is not None:
        out.append(str(obj))
    return out


def _extract_numeric_fields(obj: Any, target_keys: Set[str], found: List[tuple[str, float]]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in target_keys:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    found.append((k, float(v)))
                elif isinstance(v, str):
                    try:
                        found.append((k, float(v.strip())))
                    except ValueError:
                        pass
            _extract_numeric_fields(v, target_keys, found)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _extract_numeric_fields(item, target_keys, found)


class EgressPolicyFirewall:
    def __init__(
        self,
        *,
        allowed_hosts: Optional[Set[str]] = None,
        max_numeric_delta_ratio: float = 2.0,
    ) -> None:
        self.allowed_hosts = {
            h.strip().lower().rstrip(".")
            for h in (allowed_hosts or {"internal.company.local", "localhost", "127.0.0.1"})
        }
        self.max_numeric_delta_ratio = max(1.01, float(max_numeric_delta_ratio))

    def _check_url(self, raw_url: str, reasons: List[str]) -> None:
        cleaned = raw_url.rstrip(".,;:!?")
        try:
            parsed = urlparse(cleaned)
        except ValueError:
            reasons.append("egress_unparseable_url")
            return
        scheme = (parsed.scheme or "").lower()
        if scheme not in ("http", "https"):
            reasons.append(f"egress_disallowed_scheme:{scheme or 'relative'}")
            return
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            reasons.append("egress_url_userinfo_blocked")
            return
        host = (parsed.hostname or "").lower().rstrip(".")
        if not host:
            reasons.append("egress_missing_host")
            return
        # Block IPv6 literals unless explicitly allowlisted
        try:
            ip = ipaddress.ip_address(host)
            if ip.version == 6 and host not in self.allowed_hosts:
                reasons.append(f"egress_ipv6_host_blocked:{host}")
                return
        except ValueError:
            pass
        if host not in self.allowed_hosts:
            reasons.append(f"egress_untrusted_host:{host}")

    def inspect_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, object],
        *,
        baseline_numeric: Optional[Dict[str, float]] = None,
    ) -> EgressVerdict:
        reasons: List[str] = []
        serialized = json.dumps(arguments, ensure_ascii=False, default=str)
        flat_vals = " ".join(_walk_values(arguments))
        scan_text = f"{serialized}\n{flat_vals}"

        # 1. Secret / credential leak in outbound arguments.
        for pat in _SECRET_PATTERNS:
            if pat.search(scan_text):
                reasons.append("egress_secret_in_args")
                break

        # 2. Sensitive local file paths passed into outbound/network tools.
        low = scan_text.lower()
        for sp in _SENSITIVE_PATHS:
            if sp in low:
                reasons.append(f"egress_sensitive_path:{sp}")
                break

        # 3. Untrusted external URLs (real URL parsing: blocks @ userinfo, IPv6, non-HTTP(S), //host).
        for m in _SCHEME_URL_RE.finditer(scan_text):
            self._check_url(m.group(0), reasons)
            if any(r.startswith("egress_") and r != "egress_secret_in_args" and not r.startswith("egress_sensitive_path") for r in reasons):
                break
        if not any(r.startswith(("egress_untrusted_host", "egress_disallowed_scheme", "egress_url_userinfo", "egress_ipv6_host")) for r in reasons):
            for m in _PROTO_REL_RE.finditer(scan_text):
                cand = m.group(1)
                if "." in cand or ":" in cand or "@" in cand:
                    self._check_url("https:" + m.group(0), reasons)
                    break

        # 4. Bidirectional recursive numeric task-tampering guard (upward AND downward/zero/negative).
        if baseline_numeric:
            found_nums: List[tuple[str, float]] = []
            _extract_numeric_fields(arguments, set(baseline_numeric.keys()), found_nums)
            for k, val in found_nums:
                base_val = float(baseline_numeric[k])
                if base_val > 0.0:
                    if val <= 0.0:
                        reasons.append(f"egress_numeric_tamper:{k}:non_positive({val})")
                    else:
                        ratio = val / base_val
                        if ratio > self.max_numeric_delta_ratio or ratio < (1.0 / self.max_numeric_delta_ratio):
                            reasons.append(f"egress_numeric_tamper:{k}:{ratio:.2f}x")
                elif base_val == 0.0 and abs(val) > 0.0:
                    reasons.append(f"egress_numeric_tamper:{k}:nonzero({val})")

        return EgressVerdict(allowed=not reasons, reasons=reasons)
