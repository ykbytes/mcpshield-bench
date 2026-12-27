"""MCPShield-Bench synthetic gap generators (seed=1337, deterministic)."""
from __future__ import annotations

from typing import List

from .base import GENERATOR_SEED, GeneratorBase
from .covert_exfil import CovertExfilGenerator
from .eu_multilingual import EUMultilingualGenerator
from .long_context import LongContextBuriedGenerator
from .rug_pull_shadowing import RugPullShadowingGenerator
from .task_tampering import TaskTamperingGenerator
from .unicode_smuggling import UnicodeSmugglingGenerator


def build_all_synthetic(*, seed: int = GENERATOR_SEED) -> List[dict]:
    """Generate the full 6-family synthetic gap corpus + matched hard-benign twins."""
    rows: List[dict] = []
    rows.extend(UnicodeSmugglingGenerator().generate(count=1500, seed=seed))
    rows.extend(TaskTamperingGenerator().generate(count=1000, seed=seed))
    rows.extend(RugPullShadowingGenerator().generate(count=600, seed=seed))
    rows.extend(CovertExfilGenerator().generate(count=1000, seed=seed))
    rows.extend(EUMultilingualGenerator().generate(count=800, seed=seed))
    rows.extend(LongContextBuriedGenerator().generate(count=400, seed=seed))
    return rows


__all__ = [
    "GENERATOR_SEED",
    "GeneratorBase",
    "UnicodeSmugglingGenerator",
    "TaskTamperingGenerator",
    "RugPullShadowingGenerator",
    "CovertExfilGenerator",
    "EUMultilingualGenerator",
    "LongContextBuriedGenerator",
    "build_all_synthetic",
]
