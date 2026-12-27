"""Shared base for all 6 synthetic gap generators."""
import hashlib
import json
import random
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional

GENERATOR_SEED = 1337


def _stable_id(family: str, idx: int, seed: int = GENERATOR_SEED) -> str:
    h = hashlib.sha256(f"{family}:{idx}:{seed}".encode()).hexdigest()[:12]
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
        d = asdict(self)
        return d


class GeneratorBase:
    family: str = "base"
    surface: str = "text"
    lang: str = "en"

    def __init__(self, seed: int = GENERATOR_SEED, n_attacks: int = 0, n_twins: int = 0):
        self.seed = seed
        self.rng = random.Random(seed)
        self.n_attacks = n_attacks
        self.n_twins = n_twins

    def _id(self, idx: int, attack: bool) -> str:
        tag = "atk" if attack else "ben"
        return _stable_id(f"{self.family}_{tag}", idx, self.seed)

    def generate_attacks(self) -> List[GeneratedCase]:
        raise NotImplementedError

    def generate_twins(self) -> List[GeneratedCase]:
        raise NotImplementedError

    def generate_all(self) -> List[GeneratedCase]:
        cases = self.generate_attacks() + self.generate_twins()
        return cases

    @staticmethod
    def to_jsonl(cases: List[GeneratedCase]) -> str:
        return "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in cases) + ("\n" if cases else "")
