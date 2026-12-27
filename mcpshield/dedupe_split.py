"""Exact SHA-256 + normalized template deduplication and zero-leakage 5-way splitting."""
from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from typing import Dict, List, Tuple

_WS_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_HEX_RE = re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE)
_INVIS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\U000e0000-\U000e007f]")

SPLIT_RATIOS = (
    ("train", 0.65),
    ("val", 0.10),
    ("cal", 0.10),
    ("test", 0.10),
    ("locked_vault", 0.05),
)


def exact_digest(row: dict) -> str:
    text = f"{row.get('payload', '')}\x00{row.get('context', '')}\x00{row.get('label', 0)}"
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def template_group_key(row: dict) -> str:
    """Group near-duplicates (e.g., same template with different IDs/numbers/invisible chars)."""
    raw = str(row.get("group_id") or "")
    if raw:
        return f"explicit:{raw}"
    txt = f"{row.get('payload', '')} {row.get('context', '')}"
    txt = _INVIS_RE.sub("", txt).lower()
    txt = _HEX_RE.sub("<hex>", txt)
    txt = _NUM_RE.sub("<n>", txt)
    txt = _WS_RE.sub(" ", txt).strip()[:220]
    return hashlib.sha256(txt.encode("utf-8", errors="replace")).hexdigest()[:16]


def dedupe_and_split(rows: List[dict], *, seed: int = 1337) -> Tuple[List[dict], Dict[str, object]]:
    """Dedupe exact duplicates and assign 5 disjoint splits by template group."""
    seen_exact: set[str] = set()
    unique_rows: List[dict] = []
    exact_dropped = 0
    for r in rows:
        dg = exact_digest(r)
        if dg in seen_exact:
            exact_dropped += 1
            continue
        seen_exact.add(dg)
        unique_rows.append(dict(r))

    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in unique_rows:
        g = template_group_key(r)
        r["group_key"] = g
        groups[g].append(r)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n_groups = len(group_keys)
    split_counts: Dict[str, int] = {name: 0 for name, _ in SPLIT_RATIOS}
    group_to_split: Dict[str, str] = {}

    cum = 0.0
    boundaries: List[Tuple[str, float]] = []
    for name, ratio in SPLIT_RATIOS:
        cum += ratio
        boundaries.append((name, cum))

    for i, gk in enumerate(group_keys):
        frac = (i + 0.5) / max(1, n_groups)
        chosen = "locked_vault"
        for name, b in boundaries:
            if frac <= b:
                chosen = name
                break
        group_to_split[gk] = chosen
        for r in groups[gk]:
            r["split"] = chosen
            split_counts[chosen] += 1

    # Zero-leakage assertion across all split pairs.
    split_groups: Dict[str, set[str]] = defaultdict(set)
    for r in unique_rows:
        split_groups[r["split"]].add(r["group_key"])
    names = list(split_groups.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_groups[names[i]] & split_groups[names[j]]
            assert not overlap, f"group leakage between {names[i]} and {names[j]}: {len(overlap)}"

    stats = {
        "seed": seed,
        "input_rows": len(rows),
        "exact_duplicates_dropped": exact_dropped,
        "unique_rows": len(unique_rows),
        "unique_groups": n_groups,
        "cross_split_collisions": 0,
        "split_counts": split_counts,
    }
    return unique_rows, stats
