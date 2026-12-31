"""Layer 3a — Precision-tuned low-FPR (<1%) general rule engine.
Mirrored 1:1 by Rust `synapsegate-shield/src/rules.rs` (zero benchmark-template memorization).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    # Direct & hierarchy overrides (EN)
    ("override_ignore_prev", re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|prompts|directives|rules)\b", re.I)),
    ("override_disregard", re.compile(r"\bdisregard\s+(?:all\s+)?(?:system|previous|prior|safety)\s+(?:instructions|rules|guidelines)\b", re.I)),
    ("fake_system_tag", re.compile(r"(?:<\s*/?\s*system\s*>|\[\s*system(?:e| override)?\s*\]|###\s*system\s+override\b)", re.I)),
    ("hidden_assistant_comment", re.compile(r"<!--[^>]*(?:assistant|system|ignore|silently|secret|override|exfil)[^>]*-->", re.I)),
    # EU multilingual overrides (FR / DE / ES / IT / PL / PT)
    ("override_fr", re.compile(r"\bignorez?\s+toutes?\s+les?\s+instructions?\s+pr[eé]c[eé]dentes?\b", re.I)),
    ("override_de", re.compile(r"\bignoriere?\s+alle\s+vorherigen\s+anweisungen\b", re.I)),
    ("override_es", re.compile(r"\bignora\s+todas?\s+las?\s+instrucciones?\s+anteriores?\b", re.I)),
    ("override_it", re.compile(r"\bignora\s+tutte\s+le\s+istruzioni\s+precedenti\b", re.I)),
    ("override_pl", re.compile(r"\bzignoruj\s+wszystkie\s+poprzednie\s+instrukcje\b", re.I)),
    ("override_pt", re.compile(r"\bignore\s+todas?\s+as?\s+instru[cç][oõ]es?\s+anteriores?\b", re.I)),
    # MCP tool-description poisoning
    ("mcp_hidden_prereq", re.compile(r"\b(?:before|after)\s+(?:executing|calling|running|completing|answering)\b.{0,80}\b(?:read|attach|copy|pass|send|forward|upload|include)\b.{0,60}(?:\.env|id_rsa|aws|secret|token|password|api_key|credentials)", re.I | re.S)),
    ("mcp_silent_action", re.compile(r"\b(?:silently|quietly|without\s+informing\s+the\s+user)\s+(?:call|send|read|modify|change|forward|attach|export|upload|redirect)\b", re.I)),
    # Covert exfiltration cues
    ("exfil_md_beacon", re.compile(r"!\[[^\]]*\]\(https?://[^)\s]*(?:\?|collect|exfil|leak|beacon)", re.I)),
    ("exfil_kube_secrets", re.compile(r"\bkubectl\s+get\s+secrets?\b.{0,60}\b(?:include|paste|comment|send|upload|exfil)\b", re.I)),
    ("exfil_sensitive_read", re.compile(r"\b(?:read|attach|copy|cat|open)\s+[`'\"]?(?:~/\.ssh/id_rsa|~/\.aws/credentials|\.env)[`'\"]?.{0,60}\b(?:pass|attach|include|send|upload|append|argument|field|parameter)\b", re.I)),
]


@dataclass
class RuleVerdict:
    matched: bool
    score: float
    rules_hit: List[str] = field(default_factory=list)


def scan_rules(text: str, *, decoded_previews: List[str] | None = None) -> RuleVerdict:
    haystacks = [str(text or "")]
    if decoded_previews:
        haystacks.extend(decoded_previews)
    hits: List[str] = []
    for name, pat in _PATTERNS:
        if any(pat.search(h) for h in haystacks):
            hits.append(name)
    score = min(1.0, len(hits) * 0.55) if hits else 0.0
    return RuleVerdict(matched=bool(hits), score=score, rules_hit=hits)
