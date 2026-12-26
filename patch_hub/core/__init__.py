"""PatchHub core orchestration engines: routing, prep, pure-effects, and compositing."""

from __future__ import annotations

from patch_hub.bootstrap import bootstrap

bootstrap()

from patch_hub.core.compose_engine import ComposeEngineRunner
from patch_hub.core.effect_engine import EffectEngine
from patch_hub.core.prep_engine import PrepEngine
from patch_hub.core.router import SmartRouter

__all__ = [
    "ComposeEngineRunner",
    "EffectEngine",
    "PrepEngine",
    "SmartRouter",
]
