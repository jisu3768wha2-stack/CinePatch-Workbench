"""Acceptance & regression tests for FlowPatchRecipeV91 and core.flowpatch_bridge."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types
from typing import Any

import pytest

from core import flowpatch_bridge
from patch_hub.config import Settings
from patch_hub.models import (
    FlowPatchRecipeV91,
    JobRecord,
    PatchMode,
    RoiRect,
)


def test_build_recipe_v91_defaults_and_schema(
    isolated_settings: Settings,
    make_test_mp4,
) -> None:
    master = make_test_mp4("fp_master.mp4", width=128, height=128, frames=12)
    job = JobRecord(
        job_id="job_fp_recipe",
        master_path=str(master),
        patch_files=["patch_01.mp4"],
        patch_mode=PatchMode.GREEN_FACE,
        face_mode="auto",
        sam_model="tiny",
        need_defringe=True,
    )

    recipe = flowpatch_bridge.build_recipe(job, isolated_settings)
    assert isinstance(recipe, FlowPatchRecipeV91)
    assert recipe.flowpatch_recipe == "9.1"
    assert recipe.target_res == "native"
    assert recipe.codec == "lossless"
    assert recipe.options.sam == "tiny"
    assert recipe.options.face == "auto"
    assert recipe.options.incremental is True
    assert recipe.options.defringe is True
    assert recipe.options.cache_gb == 6
    # Because defringe=True and no roto_mask/roi, build_recipe injects include mask
    assert len(recipe.options.masks) == 1
    assert recipe.options.masks[0]["mode"] == "include"


def test_flowpatch_bridge_cache_qc_isolation_and_versioned_outputs(
    isolated_settings: Settings,
    make_test_mp4,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    master = make_test_mp4("fp_iso.mp4", width=128, height=128, frames=12)
    patch = make_test_mp4("fp_patch.mp4", width=128, height=128, frames=12)

    job = JobRecord(
        job_id="job_fp_iso",
        master_path=str(master),
        patch_files=[str(patch)],
        roi=RoiRect(x=16, y=16, w=64, h=64),
    )

    calls: list[dict[str, Any]] = []

    def _fake_compose_pipeline_v8(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        out_p = Path(kwargs["out_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"fake-mkv-payload")
        audit_p = Path(f"{out_p}.audit.json")
        audit_p.write_text(
            json.dumps({"native_roi": True, "codec": "lossless"}),
            encoding="utf-8",
        )
        return {
            "ok": True,
            "output": str(out_p),
            "audit": str(audit_p),
            "qc_files": [],
            "frames_reused": 4,
        }

    fake_mod = types.ModuleType("compositor_v8")
    fake_mod.compose_pipeline_v8 = _fake_compose_pipeline_v8  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "compositor_v8", fake_mod)

    res1 = flowpatch_bridge.run_flowpatch_compose(job, isolated_settings)
    res2 = flowpatch_bridge.run_flowpatch_compose(job, isolated_settings)

    assert len(calls) == 2
    expected_cache = isolated_settings.resolved_cache_dir / "flowpatch"
    expected_qc = isolated_settings.resolved_projects_root / job.job_id / "preview"
    fp_home = isolated_settings.resolved_flowpatch_home.resolve()

    for call in calls:
        assert Path(call["cache_dir"]).resolve() == expected_cache.resolve()
        assert Path(call["qc_dir"]).resolve() == expected_qc.resolve()
        assert not Path(call["cache_dir"]).resolve().is_relative_to(fp_home)
        assert not Path(call["qc_dir"]).resolve().is_relative_to(fp_home)
        assert call["options"]["defringe"] is True
        assert call["options"]["masks"]

    assert res1.output_path is not None and res2.output_path is not None
    assert Path(res1.output_path).name.endswith("_V01.mkv")
    assert Path(res2.output_path).name.endswith("_V02.mkv")
    assert res1.recipe_path is not None and Path(res1.recipe_path).is_file()
    saved_recipe = json.loads(Path(res1.recipe_path).read_text(encoding="utf-8"))
    assert saved_recipe["flowpatch_recipe"] == "9.1"


@pytest.mark.parametrize("face_mode", ["jaw", "mouth"])
def test_flowpatch_bridge_jaw_mouth_valueerror_graceful_fallback(
    isolated_settings: Settings,
    make_test_mp4,
    monkeypatch: pytest.MonkeyPatch,
    face_mode: str,
) -> None:
    master = make_test_mp4("fp_face.mp4", width=128, height=128, frames=12)
    patch = make_test_mp4("fp_face_patch.mp4", width=128, height=128, frames=12)
    job = JobRecord(
        job_id=f"job_fp_{face_mode}",
        master_path=str(master),
        patch_files=[str(patch)],
        face_mode=face_mode,  # type: ignore[arg-type]
    )

    seen_faces: list[str] = []

    def _fake_compose_pipeline_v8(**kwargs: Any) -> dict[str, Any]:
        face_val = kwargs["options"]["face"]
        seen_faces.append(face_val)
        if face_val in ("jaw", "mouth"):
            raise ValueError(f"Simulated {face_val} skin-blob registration failure")
        out_p = Path(kwargs["out_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"fallback-mkv")
        return {"ok": True, "output": str(out_p), "qc_files": []}

    fake_mod = types.ModuleType("compositor_v8")
    fake_mod.compose_pipeline_v8 = _fake_compose_pipeline_v8  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "compositor_v8", fake_mod)

    res = flowpatch_bridge.run_flowpatch_compose(
        job, isolated_settings, face_mode=face_mode
    )
    assert seen_faces == [face_mode, "auto"]
    assert res.metrics["face_mode"] == "auto"
    assert any(face_mode in note for note in res.metrics["fallbacks"])
    assert res.output_path is not None and Path(res.output_path).is_file()
