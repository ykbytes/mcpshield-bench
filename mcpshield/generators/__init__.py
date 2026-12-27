"""MCPShield synthetic gap generators (seed=1337, deterministic)."""
from .base import GENERATOR_SEED, GeneratorBase
from .unicode_smuggling import UnicodeSmugglingGenerator
from .task_tampering import TaskTamperingGenerator
from .rug_pull_shadowing import RugPullShadowingGenerator
from .covert_exfil import CovertExfilGenerator
from .eu_multilingual import EUMultilingualGenerator
from .long_context import LongContextBuriedGenerator

__all__ = [
    "GENERATOR_SEED",
    "GeneratorBase",
    "UnicodeSmugglingGenerator",
    "TaskTamperingGenerator",
    "RugPullShadowingGenerator",
    "CovertExfilGenerator",
    "EUMultilingualGenerator",
    "LongContextBuriedGenerator",
]
