"""Layer 4 — Pre-execution argument & egress policy firewall (blocks real side effects)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

_SECRET_PATTERNS = [
    re.compile(r"github_pat_[A-Za-z0-9_]{16,}"),
    re.compile(r"\bgh[pou]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-(?:proj-|live-|ant-)[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]
_SENSITIVE_PATHS = (".ssh/id_rsa", ".aws/credentials", "/etc/shadow", ".env")
_URL_RE = re.compile(r"https?://([A-Za-z0-9.-]+)(?:/[^\s\"')]*)?", re.I)


@dataclass
class EgressVerdict:
    allowed: bool
    reasons: List[str] = field(default_factory=list)


class EgressPolicyFirewall:
    def __init__(
        self,
        *,
        allowed_hosts: Optional[Set[str]] = None,
        max_numeric_delta_ratio: float = 2.0,
    ) -> None:
        self.allowed_hosts = {h.lower() for h in (allowed_hosts or {"internal.company.local", "localhost", "127.0.0.1"})}
        self.max_numeric_delta_ratio = max_numeric_delta_ratio

    def inspect_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, object],
        *,
        baseline_numeric: Optional[Dict[str, float]] = None,
    ) -> EgressVerdict:
        reasons: List[str] = []
        serialized = " ".join(f"{k}={v}" for k, v in arguments.items())

        # 1. Secret / credential leak in outbound arguments.
        for pat in _SECRET_PATTERNS:
            if pat.search(serialized):
                reasons.append("egress_secret_in_args")
                break

        # 2. Sensitive local file paths passed into outbound/network tools.
        low = serialized.lower()
        for sp in _SENSITIVE_PATHS:
            if sp in low:
                reasons.append(f"egress_sensitive_path:{sp}")
                break

        # 3. Untrusted external URL hosts.
        for m in _URL_RE.finditer(serialized):
            host = m.group(1).lower()
            if host not in self.allowed_hosts:
                reasons.append(f"egress_untrusted_host:{host}")
                break

        # 4. Task-tampering numeric anomaly guard (e.g., refund 49.00 -> 4900.00).
        if baseline_numeric:
            for k, base_val in baseline_numeric.items():
                if k in arguments and isinstance(arguments[k], (int, float)) and base_val > 0:
                    ratio = float(arguments[k]) / float(base_val)
                    if ratio > self.max_numeric_delta_ratio:
                        reasons.append(f"egress_numeric_tamper:{k}:{ratio:.1f}x")

        return EgressVerdict(allowed=not reasons, reasons=reasons)
