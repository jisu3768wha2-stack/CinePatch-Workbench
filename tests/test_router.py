"""Acceptance tests for dual-engine SmartRouter (`flowpatch_v9` vs `xiufu` vs `effect_only`)."""

from __future__ import annotations

import pytest

from patch_hub.core.router import SmartRouter
from patch_hub.models import ComposeEngine, EffectType, JobRecord, PatchMode


def _make_job(**overrides) -> JobRecord:
    base = {
        "job_id": "job_router_test",
        "master_path": "master.mp4",
        "patch_mode": PatchMode.GREEN_FACE,
        "compose_engine": ComposeEngine.AUTO,
    }
    base.update(overrides)
    return JobRecord(**base)


@pytest.mark.parametrize(
    "overrides",
    [
        {"segment_count": 1, "face_mode": "auto"},
        {"segment_count": 1, "face_mode": "jaw"},
        {"segment_count": 1, "face_mode": "mouth"},
        {"segment_count": 1, "need_defringe": True, "has_backdrop_or_bright_wall": True},
        {"segment_count": 1, "need_lossless_verify": True},
    ],
)
def test_smart_router_auto_routes_to_flowpatch_v9(overrides: dict) -> None:
    job = _make_job(**overrides)
    decision = SmartRouter.route(job)
    assert decision.engine == ComposeEngine.FLOWPATCH_V9
    assert decision.reason


@pytest.mark.parametrize(
    "overrides",
    [
        {"segment_count": 2},
        {"segment_count": 3, "has_overlapping_segments": True},
        {"segment_count": 1, "has_overlapping_segments": True},
        {"segment_count": 1, "need_complex_color_or_seam_solve": True},
    ],
)
def test_smart_router_auto_routes_to_xiufu(overrides: dict) -> None:
    job = _make_job(**overrides)
    decision = SmartRouter.route(job)
    assert decision.engine == ComposeEngine.XIUFU
    assert "xiufu" in decision.reason.lower()


def test_smart_router_auto_routes_to_effect_only() -> None:
    # Explicit patch_mode=effect_only
    j1 = _make_job(patch_mode=PatchMode.EFFECT_ONLY, effect_type=EffectType.BLUR_OR_BOX_MASK)
    d1 = SmartRouter.route(j1)
    assert d1.engine == ComposeEngine.EFFECT_ONLY

    # effect_type set with no AI patch files
    j2 = _make_job(
        patch_mode=PatchMode.GREEN_BOX,
        effect_type=EffectType.ALPHA_DEFRINGE_OVERLAY,
        patch_files=[],
    )
    d2 = SmartRouter.route(j2)
    assert d2.engine == ComposeEngine.EFFECT_ONLY

    # When patch_files are present and patch_mode is not effect_only, do not short-circuit
    j3 = _make_job(
        patch_mode=PatchMode.GREEN_BOX,
        effect_type=EffectType.MASK_REPLACE_BLEND,
        patch_files=["patch_01.mp4"],
    )
    d3 = SmartRouter.route(j3)
    assert d3.engine == ComposeEngine.FLOWPATCH_V9


@pytest.mark.parametrize(
    "manual_engine",
    [
        ComposeEngine.FLOWPATCH_V9,
        ComposeEngine.XIUFU,
        ComposeEngine.EFFECT_ONLY,
    ],
)
def test_smart_router_manual_overrides_win(manual_engine: ComposeEngine) -> None:
    # Even with multi-segment + overlap signals, manual override must be honored
    job = _make_job(
        compose_engine=manual_engine,
        segment_count=4,
        has_overlapping_segments=True,
        need_complex_color_or_seam_solve=True,
    )
    decision = SmartRouter.route(job)
    assert decision.engine == manual_engine
    assert "override" in decision.reason.lower()
