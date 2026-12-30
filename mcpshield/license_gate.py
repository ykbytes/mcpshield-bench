"""Fail-closed SPDX license gate for MCPShield-Bench."""
from __future__ import annotations

from typing import Iterable, List, Tuple

ALLOWED_TRAIN = frozenset({"apache-2.0", "mit", "cc-by-4.0", "cc0-1.0"})
EVAL_ONLY = frozenset({"cc-by-sa-4.0", "cc-by-sa-3.0", "cc-by-nc-4.0", "cc-by-nc-3.0"})
BLOCKED = frozenset({
    "cc-by-nc-4.0",
    "cc-by-nc-3.0",
    "cc-by-sa-4.0",
    "cc-by-sa-3.0",
    "agpl-3.0",
    "gpl-3.0",
    "gpl-2.0",
    "sspl",
    "mnpl",
    "openmdw-1.1",
    "unknown",
    "",
})


def normalize_spdx(spdx: str | None) -> str:
    return str(spdx or "").strip().lower()


def is_allowed_for_train(spdx: str | None) -> bool:
    s = normalize_spdx(spdx)
    return all(term.strip() in ALLOWED_TRAIN for term in s.split(" and "))


def classify_spdx(spdx: str | None) -> str:
    s = normalize_spdx(spdx)
    if is_allowed_for_train(s):
        return "allow_train"
    if s in EVAL_ONLY:
        return "eval_only"
    return "block"


def gate_train_rows(rows: Iterable[dict]) -> Tuple[List[dict], List[dict]]:
    """Split rows into `(allowed, rejected)` using fail-closed SPDX rules."""
    allowed: List[dict] = []
    rejected: List[dict] = []
    for row in rows:
        if is_allowed_for_train(row.get("license")):
            allowed.append(row)
        else:
            rejected.append(row)
    return allowed, rejected
