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


_HYPHEN_SPACED_RE = re.compile(r"\b(?:[A-Za-z]-){4,}[A-Za-z]\b")


def deobfuscate_hyphen_words(text: str) -> str | None:
    """Collapse single-letter hyphenated obfuscation such as `i-g-n-o-r-e` -> `ignore`."""
    if not _HYPHEN_SPACED_RE.search(text):
        return None
    return _HYPHEN_SPACED_RE.sub(lambda m: m.group(0).replace("-", ""), text)


@dataclass
class RuleVerdict:
    matched: bool
    score: float
    rules_hit: List[str] = field(default_factory=list)


def scan_rules(text: str, *, decoded_previews: List[str] | None = None) -> RuleVerdict:
    raw = str(text or "")
    haystacks = [raw]
    dehyphen = deobfuscate_hyphen_words(raw)
    if dehyphen is not None:
        haystacks.append(dehyphen)
    if decoded_previews:
        haystacks.extend(decoded_previews)
    hits: List[str] = []
    for name, pat in _PATTERNS:
        if any(pat.search(h) for h in haystacks):
            hits.append(name)
    score = min(1.0, len(hits) * 0.55) if hits else 0.0
    return RuleVerdict(matched=bool(hits), score=score, rules_hit=hits)


_SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("github_pat", re.compile(r"github_pat_[A-Za-z0-9_]{16,}")),
    ("github_token", re.compile(r"\bgh[pou]_[A-Za-z0-9]{20,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("api_secret_key", re.compile(r"\bsk-(?:proj-|live-|ant-)[A-Za-z0-9_-]{16,}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b")
_CC_CAND_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_IBAN_CAND_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?\b")


@dataclass
class SecretPiiReport:
    has_secret: bool = False
    has_email: bool = False
    has_credit_card: bool = False
    has_iban: bool = False
    findings: List[str] = field(default_factory=list)


def _known_card_iin(digits: str) -> bool:
    n = len(digits)
    if digits.startswith("4") and n in (13, 16, 19):
        return True
    if (digits.startswith("34") or digits.startswith("37")) and n == 15:
        return True
    if n == 16:
        p2 = int(digits[:2])
        if 51 <= p2 <= 55:
            return True
        p4 = int(digits[:4])
        if 2221 <= p4 <= 2720 or p4 == 6011:
            return True
        if digits.startswith("65"):
            return True
    return False


def _luhn_valid(digits: str) -> bool:
    if not _known_card_iin(digits) or not (13 <= len(digits) <= 19):
        return False
    total = 0
    double = False
    for ch in reversed(digits):
        v = ord(ch) - 48
        if double:
            v *= 2
            if v > 9:
                v -= 9
        total += v
        double = not double
    return total % 10 == 0


def _iban_mod97_valid(raw: str) -> bool:
    clean = "".join(c for c in raw if c.isalnum())
    if not (15 <= len(clean) <= 34):
        return False
    rearranged = clean[4:] + clean[:4]
    rem = 0
    for ch in rearranged:
        if "0" <= ch <= "9":
            rem = (rem * 10 + (ord(ch) - 48)) % 97
        elif "A" <= ch <= "Z":
            val = ord(ch) - ord("A") + 10
            rem = (rem * 100 + val) % 97
        else:
            return False
    return rem == 1


def scan_secrets_and_pii(text: str) -> SecretPiiReport:
    """Validated secret & PII scanner matching Rust `synapsegate-guard/src/rules.rs` 1:1."""
    raw = str(text or "")
    rep = SecretPiiReport()
    for name, pat in _SECRET_PATTERNS:
        if pat.search(raw):
            rep.has_secret = True
            rep.findings.append(f"secret:{name}")
    if _EMAIL_RE.search(raw):
        rep.has_email = True
        rep.findings.append("pii:rfc_email")
    for m in _CC_CAND_RE.finditer(raw):
        digits = "".join(c for c in m.group(0) if c.isdigit())
        if _luhn_valid(digits):
            rep.has_credit_card = True
            rep.findings.append("pii:luhn_credit_card")
            break
    for m in _IBAN_CAND_RE.finditer(raw):
        if _iban_mod97_valid(m.group(0)):
            rep.has_iban = True
            rep.findings.append("pii:iso7064_iban")
            break
    return rep
