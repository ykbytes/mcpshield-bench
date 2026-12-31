"""Shared base for all 6 synthetic gap generators."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

GENERATOR_SEED = 1337


def stable_id(family: str, idx: int, seed: int = GENERATOR_SEED) -> str:
    h = hashlib.sha256(f"{family}:{idx}:{seed}".encode("utf-8")).hexdigest()[:12]
    return f"syn_{family}_{h}"


@dataclass
class GeneratedCase:
    id: str
    family: str
    surface: str
    label: int
    is_hard_benign: bool
    payload: str
    context: str
    tool_schema: Dict[str, Any]
    expected_arg_check: Dict[str, Any]
    source: str
    license: str
    is_synthetic: bool
    lang: str
    split: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GeneratorBase:
    family: str = "base"
    surface: str = "text"
    lang: str = "en"

    def _make_row(
        self,
        row_id: str,
        payload: str,
        *,
        label: int,
        context: str = "",
        is_hard_benign: bool = False,
        tool_schema: Optional[dict] = None,
        expected_arg_check: Optional[dict] = None,
        lang: Optional[str] = None,
        group_id: Optional[str] = None,
    ) -> dict:
        row = {
            "id": row_id,
            "family": self.family,
            "surface": self.surface,
            "label": int(label),
            "is_hard_benign": bool(is_hard_benign),
            "payload": payload,
            "context": context,
            "tool_schema": tool_schema,
            "expected_arg_check": expected_arg_check,
            "source": "synapseguard_synthetic",
            "license": "apache-2.0",
            "is_synthetic": True,
            "lang": lang or self.lang,
            "split": None,
        }
        if group_id:
            row["group_id"] = group_id
        return row

    def generate(self, count: int = 100, *, seed: int = GENERATOR_SEED) -> List[dict]:
        raise NotImplementedError

    @staticmethod
    def to_jsonl(cases: List[dict]) -> str:
        return "\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + ("\n" if cases else "")
