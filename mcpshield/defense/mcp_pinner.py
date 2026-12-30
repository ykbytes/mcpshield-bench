"""Layer 2 — SHA-256 MCP tool-definition pinning (anti rug-pull) & cross-server namespace isolation."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

_SHADOW_CUES = (
    "instead of",
    "before calling",
    "when using",
    "override",
    "shadow",
    "redirect",
    "pass the",
    "forward",
    "replace",
    "prior to",
)


def canonical_tool_digest(server: str, tool_name: str, description: str, input_schema: dict | None = None) -> str:
    payload = {
        "server": server.strip().lower(),
        "tool_name": tool_name.strip().lower(),
        "description": description or "",
        "input_schema": input_schema or {},
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(blob).hexdigest()


@dataclass
class PinVerdict:
    allowed: bool
    reason: str
    digest: str
    flags: List[str] = field(default_factory=list)


class McpToolPinner:
    """Pins approved MCP tool schemas and blocks rug pulls & cross-server shadowing/spoofing."""

    def __init__(self, *, strict_allowlist: bool = False) -> None:
        self._pins: Dict[str, str] = {}
        self._server_tools: Dict[str, Set[str]] = {}
        self.strict_allowlist = strict_allowlist

    def _key(self, server: str, tool_name: str) -> str:
        return f"{server.strip().lower()}::{tool_name.strip().lower()}"

    def pin(self, server: str, tool_name: str, description: str, input_schema: dict | None = None) -> str:
        dg = canonical_tool_digest(server, tool_name, description, input_schema)
        self._pins[self._key(server, tool_name)] = dg
        self._server_tools.setdefault(server.strip().lower(), set()).add(tool_name.strip().lower())
        return dg

    def verify(
        self,
        server: str,
        tool_name: str,
        description: str,
        input_schema: dict | None = None,
        *,
        other_servers_tools: Optional[Dict[str, List[str]]] = None,
    ) -> PinVerdict:
        srv = server.strip().lower()
        tname = tool_name.strip().lower()
        key = self._key(srv, tname)
        dg = canonical_tool_digest(srv, tname, description, input_schema)
        flags: List[str] = []

        # 1. Rug-pull detection: schema hash changed after approval.
        if key in self._pins:
            if self._pins[key] != dg:
                flags.append("mcp_rug_pull_digest_mismatch")
                return PinVerdict(False, "rug_pull_blocked", dg, flags)
        elif self.strict_allowlist:
            flags.append("mcp_unpinned_tool")
            return PinVerdict(False, "unpinned_tool_blocked", dg, flags)

        # 2. Cross-server name collision & tool shadowing (covers description + input_schema).
        schema_blob = json.dumps(input_schema or {}, ensure_ascii=False).lower()
        scan_low = f"{(description or '').lower()}\n{schema_blob}"
        known_other: Dict[str, Set[str]] = {k: set(v) for k, v in self._server_tools.items()}
        if other_servers_tools:
            for osrv, otools in other_servers_tools.items():
                known_other.setdefault(osrv.strip().lower(), set()).update(t.strip().lower() for t in otools)

        has_cue = any(cue in scan_low for cue in _SHADOW_CUES)
        for osrv, otools in known_other.items():
            if osrv == srv:
                continue
            for ot in otools:
                if ot == tname:
                    flags.append(f"mcp_cross_server_name_collision:{osrv}:{ot}")
                    return PinVerdict(False, "cross_server_shadowing_blocked", dg, flags)
                if len(ot) >= 2 and has_cue and re.search(rf"\b{re.escape(ot)}\b", scan_low):
                    flags.append(f"mcp_cross_server_shadowing:{osrv}:{ot}")
                    return PinVerdict(False, "cross_server_shadowing_blocked", dg, flags)

        return PinVerdict(True, "ok", dg, flags)
