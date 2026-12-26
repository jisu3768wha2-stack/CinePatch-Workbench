"""Unified single-engine smart router (`flowpatch_v9` vs `xiufu` vs `effect_only` inside `UnifiedComposeEngine`)."""

from __future__ import annotations

from typing import Any

from patch_hub.models import ComposeEngine, JobRecord, PatchMode, RouteDecision


class SmartRouter:
    """Deterministic sub-strategy router for `UnifiedComposeEngine`."""

    @staticmethod
    def route(job: JobRecord) -> RouteDecision:
        factors: dict[str, Any] = {
            "compose_engine": job.compose_engine.value,
            "patch_mode": job.patch_mode.value,
            "effect_type": job.effect_type.value if job.effect_type else None,
            "patch_files_count": len(job.patch_files),
            "face_mode": job.face_mode,
            "segment_count": job.segment_count,
            "has_overlapping_segments": job.has_overlapping_segments,
            "need_lossless_verify": job.need_lossless_verify,
            "need_defringe": job.need_defringe,
            "need_complex_color_or_seam_solve": job.need_complex_color_or_seam_solve,
            "has_backdrop_or_bright_wall": job.has_backdrop_or_bright_wall,
        }

        # 1. Manual override
        if job.compose_engine != ComposeEngine.AUTO:
            return RouteDecision(
                engine=job.compose_engine,
                reason=f"Manual override selected engine '{job.compose_engine.value}'",
                factors=factors,
            )

        # 2. Effect-only short-circuit
        if job.patch_mode == PatchMode.EFFECT_ONLY or (
            job.effect_type is not None and not job.patch_files
        ):
            return RouteDecision(
                engine=ComposeEngine.EFFECT_ONLY,
                reason=(
                    "Pure-effect mode (patch_mode='effect_only' or effect_type without AI patches)"
                ),
                factors=factors,
            )

        # 3. xiufu route for multi-segment / overlapping / complex color or seam solve
        xiufu_triggers: list[str] = []
        if job.segment_count > 1:
            xiufu_triggers.append(f"segment_count={job.segment_count} > 1")
        if job.has_overlapping_segments:
            xiufu_triggers.append("has_overlapping_segments=True")
        if job.need_complex_color_or_seam_solve:
            xiufu_triggers.append("need_complex_color_or_seam_solve=True")

        if xiufu_triggers:
            return RouteDecision(
                engine=ComposeEngine.XIUFU,
                reason=(
                    "UnifiedComposeEngine -> xiufu multi-segment/seam solver ("
                    + ", ".join(xiufu_triggers)
                    + ")"
                ),
                factors=factors,
            )

        # 4. FlowPatch V9.1 default
        fp_reasons: list[str] = ["single-segment"]
        if job.face_mode in ("jaw", "mouth"):
            fp_reasons.append(f"face_mode={job.face_mode}")
        if job.need_defringe or job.has_backdrop_or_bright_wall:
            fp_reasons.append("defringe/bright-wall protection")
        if job.need_lossless_verify:
            fp_reasons.append("lossless FFV1 + verify-v9")

        return RouteDecision(
            engine=ComposeEngine.FLOWPATCH_V9,
            reason="UnifiedComposeEngine -> FlowPatch V9.1 (" + ", ".join(fp_reasons) + ")",
            factors=factors,
        )
