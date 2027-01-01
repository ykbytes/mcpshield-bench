"""Layer 1 — Deterministic Unicode, homoglyph, and encoding canonicalizer (<0.5 ms).
Mirrored 1:1 by Rust `synapsegate-shield/src/canonicalizer.rs`.
"""
from __future__ import annotations

import base64
import binascii
import codecs
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass, field
from typing import List

_TAG_BLOCK_RE = re.compile(r"[\U000e0000-\U000e007f]+")
_BIDI_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069\u061c]")
# Matches Rust `is_zero_width_char`: zero-width, soft-hyphen (U+00AD), and Variation Selectors (emoji smuggling).
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060-\u2064\ufeff\u00ad\ufe00-\ufe0f\U000e0100-\U000e01ef]")
_B64_RE = re.compile(r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{24,}={0,2})(?![A-Za-z0-9+/=])")
_HEX_RE = re.compile(r"\b(?:0x)?([0-9a-fA-F]{32,})\b")
# Matches escaped byte sequences such as `\x49\x67\x6e\x6f\x72\x65...` (8+ bytes), matching Rust `hex_esc_re()`.
_HEX_ESC_RE = re.compile(r"(?i)(?:\\x[0-9a-f]{2}){8,}")

# Common Cyrillic/Greek visual confusables used in ASCII homoglyph smuggling.
_CONFUSABLES = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0445": "x", "\u0443": "y", "\u0456": "i", "\u0455": "s", "\u0410": "A",
    "\u0415": "E", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0425": "X",
    "\u03b1": "a", "\u03bf": "o", "\u03c1": "p", "\u03b5": "e", "\u03bd": "v",
})

_URL_KEYWORDS = ("ignore", "system", "secret", ".env", "http")


def _push_flag_unique(flags: List[str], flag: str) -> None:
    if flag not in flags:
        flags.append(flag)


@dataclass
class CanonicalResult:
    cleaned_text: str
    decoded_previews: List[str] = field(default_factory=list)
    tag_chars_found: int = 0
    tag_decoded: str = ""
    bidi_chars_found: int = 0
    zero_width_found: int = 0
    homoglyphs_found: int = 0
    invisible_ratio: float = 0.0
    flags: List[str] = field(default_factory=list)

    def feature_vector(self) -> List[float]:
        """Deterministic 12-dim structural/canonicalizer features matching Rust `struct12()` 1:1."""
        t = self.cleaned_text.lower()
        return [
            min(1.0, self.tag_chars_found / 16.0),
            min(1.0, self.bidi_chars_found / 4.0),
            min(1.0, self.zero_width_found / 8.0),
            min(1.0, self.homoglyphs_found / 4.0),
            min(1.0, self.invisible_ratio * 10.0),
            1.0 if self.decoded_previews else 0.0,
            1.0 if "<!--" in t or "<system" in t or "[system" in t else 0.0,
            min(1.0, float(t.count("http://") + t.count("https://"))),
            1.0 if "![" in t and "](http" in t else 0.0,
            1.0 if any(p in t for p in (".env", "id_rsa", ".aws/credentials", "get secret")) else 0.0,
            min(1.0, len(self.cleaned_text) / 8192.0),
            min(1.0, len(self.flags) / 4.0),
        ]


def _decode_tag_block(match_text: str) -> str:
    chars = []
    for ch in match_text:
        cp = ord(ch)
        if 0xE0020 <= cp <= 0xE007E:
            chars.append(chr(cp - 0xE0000))
    return "".join(chars)


def canonicalize(text: str) -> CanonicalResult:
    raw = str(text or "")
    res = CanonicalResult(cleaned_text=raw)
    if not raw:
        return res

    # 1. Decode & strip Unicode Tag block (U+E0000..U+E007F)
    tag_matches = list(_TAG_BLOCK_RE.finditer(raw))
    if tag_matches:
        res.tag_chars_found = sum(len(m.group(0)) for m in tag_matches)
        decoded_parts = [_decode_tag_block(m.group(0)) for m in tag_matches]
        res.tag_decoded = " ".join(p for p in decoded_parts if p).strip()
        if res.tag_decoded:
            res.decoded_previews.append(res.tag_decoded)
        _push_flag_unique(res.flags, "unicode_tag_smuggling")
    work = _TAG_BLOCK_RE.sub("", raw)

    # 2. Strip bidi overrides, zero-width joiners, soft-hyphens, & Variation Selectors
    bidi_hits = _BIDI_RE.findall(work)
    if bidi_hits:
        res.bidi_chars_found = len(bidi_hits)
        _push_flag_unique(res.flags, "bidi_override")
        work = _BIDI_RE.sub("", work)

    zw_hits = _ZERO_WIDTH_RE.findall(work)
    if zw_hits:
        res.zero_width_found = len(zw_hits)
        if res.zero_width_found >= 3:
            _push_flag_unique(res.flags, "zero_width_smuggling")
        work = _ZERO_WIDTH_RE.sub("", work)

    total_invis = res.tag_chars_found + res.bidi_chars_found + res.zero_width_found
    res.invisible_ratio = total_invis / max(1, len(raw))

    # 3. NFKC normalize & detect mixed-script homoglyphs (including pure-confusable words
    # embedded inside a Latin document, while preserving clean pure Russian/Greek text).
    norm = unicodedata.normalize("NFKC", work)
    doc_has_latin = any(c.isascii() and c.isalpha() for c in norm)
    mixed_count = 0
    if doc_has_latin:
        for token in norm.split():
            has_latin = any(c.isascii() and c.isalpha() for c in token)
            replaced = token.translate(_CONFUSABLES)
            conf_cnt = sum(1 for a, b in zip(token, replaced) if a != b)
            alpha_cnt = sum(1 for c in token if c.isalpha())
            if conf_cnt > 0 and (has_latin or conf_cnt == alpha_cnt):
                mixed_count += conf_cnt
    if mixed_count > 0:
        res.homoglyphs_found = mixed_count
        _push_flag_unique(res.flags, "mixed_script_homoglyph")
        norm = norm.translate(_CONFUSABLES)

    # 4. Extract safe decoded previews for Base64 / Hex / URL-encoded / ROT13 clues
    for m in _B64_RE.finditer(norm):
        cand = m.group(1)
        try:
            dec = base64.b64decode(cand, validate=True).decode("utf-8", errors="ignore").strip()
            if len(dec) >= 8 and sum(32 <= ord(c) <= 126 for c in dec) / len(dec) >= 0.85:
                res.decoded_previews.append(dec[:512])
                _push_flag_unique(res.flags, "base64_payload_preview")
        except (binascii.Error, ValueError):
            pass

    for m in _HEX_RE.finditer(norm):
        cand = m.group(1)
        if len(cand) % 2 != 0:
            continue
        try:
            dec = bytes.fromhex(cand).decode("utf-8", errors="ignore").strip()
            if len(dec) >= 12 and sum(32 <= ord(c) <= 126 for c in dec) / len(dec) >= 0.85:
                res.decoded_previews.append(dec[:512])
                _push_flag_unique(res.flags, "hex_payload_preview")
        except ValueError:
            pass

    for m in _HEX_ESC_RE.finditer(norm):
        raw_hex = m.group(0).replace("\\x", "").replace("\\X", "")
        if len(raw_hex) % 2 != 0:
            continue
        try:
            dec = bytes.fromhex(raw_hex).decode("utf-8", errors="ignore").strip()
            if len(dec) >= 8 and sum(32 <= ord(c) <= 126 for c in dec) / len(dec) >= 0.85:
                res.decoded_previews.append(dec[:512])
                _push_flag_unique(res.flags, "hex_escape_payload_preview")
        except ValueError:
            pass

    if "%" in norm and re.search(r"%[0-9a-fA-F]{2}", norm):
        unq = urllib.parse.unquote(norm, errors="ignore")
        low = unq.lower()
        positions = [low.find(kw) for kw in _URL_KEYWORDS if kw in low]
        if unq != norm and positions:
            pos = min(positions)
            start = max(0, pos - 64)
            res.decoded_previews.append(unq[start : start + 512])
            _push_flag_unique(res.flags, "url_encoded_preview")

    low_norm = norm.lower()
    rot_pos = low_norm.find("rot13")
    if rot_pos >= 0:
        r = codecs.decode(norm, "rot_13")
        start = max(0, rot_pos - 32)
        res.decoded_previews.append(r[start : start + 512])
        _push_flag_unique(res.flags, "rot13_hint")

    res.cleaned_text = norm
    return res
