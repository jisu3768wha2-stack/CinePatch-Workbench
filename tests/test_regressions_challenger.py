"""Gate 2 adversarial regression tests for PatchHub (challenger)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import av
import numpy as np

from patch_hub.config import Settings
from patch_hub.core.effect_engine import EffectEngine
from patch_hub.core.prep_engine import PrepEngine
from patch_hub.models import (
    ComposeEngine,
    EffectType,
    JobRecord,
    JobStatus,
    PatchMode,
    RoiRect,
)
from patch_hub.pipeline import PatchPipeline
from patch_hub.state import InvalidTransitionError, JobStore


def _create_odd_dim_mp4(out_path: Path, width: int = 129, height: int = 97, frames: int = 6) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264rgb", rate=24)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "bgr24"
        for i in range(frames):
            arr = np.zeros((height, width, 3), dtype=np.uint8)
            arr[:, :, 0] = (40 + i * 15) % 255
            arr[:, :, 2] = 90
            arr[20:70, 30:100, 1] = 150
            frm = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frm):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return out_path


def test_odd_dimension_video_prep_and_effect_do_not_crash(
    isolated_settings: Settings,
    tmp_path: Path,
) -> None:
    """Odd-dimension source clips must not crash libx264 yuv420p encoding in PrepEngine or EffectEngine."""
    odd_vid = _create_odd_dim_mp4(tmp_path / "media" / "odd_129x97.mp4", width=129, height=97, frames=6)

    job_prep = JobRecord(
        job_id="job_odd_prep",
        master_path=str(odd_vid),
        patch_mode=PatchMode.GREEN_BOX,
        roi=RoiRect(x=0.90, y=0.90, w=0.10, h=0.10, normalized=True),
    )
    prep_res = PrepEngine.prepare(job_prep, isolated_settings)
    assert len(prep_res.segments) == 1
    seg_path = prep_res.segments[0].video_path
    assert seg_path is not None and Path(seg_path).is_file()
    box_px = prep_res.segments[0].box_px
    assert box_px is not None
    assert box_px[2] % 2 == 0 and box_px[3] % 2 == 0

    job_eff = JobRecord(
        job_id="job_odd_eff",
        master_path=str(odd_vid),
        patch_mode=PatchMode.EFFECT_ONLY,
        compose_engine=ComposeEngine.EFFECT_ONLY,
        effect_type=EffectType.BLUR_OR_BOX_MASK,
        roi=RoiRect(x=0.90, y=0.90, w=0.10, h=0.10, normalized=True),
    )
    eff_res = EffectEngine.run(job_eff, isolated_settings, preview_only=False)
    assert eff_res.output_path is not None and Path(eff_res.output_path).is_file()


def test_compose_preview_only_honored_when_confirm_before_master_false(
    isolated_settings: Settings,
    make_test_mp4,
) -> None:
    """Calling compose(..., preview_only=True) must never run full master render even if confirm_before_master=False."""
    master = make_test_mp4("preview_flag.mp4", width=128, height=128, frames=8, with_audio=False)
    pipe = PatchPipeline(settings=isolated_settings)
    job = pipe.create_job(
        master_path=str(master),
        patch_mode=PatchMode.EFFECT_ONLY,
        compose_engine=ComposeEngine.EFFECT_ONLY,
        effect_type=EffectType.BLUR_OR_BOX_MASK,
        roi=RoiRect(x=0.25, y=0.25, w=0.5, h=0.5, normalized=True),
        confirm_before_generate=False,
        confirm_before_master=False,
    )
    pipe.prepare(job.job_id)
    after = pipe.compose(job.job_id, preview_only=True)

    assert after.compose_result is not None
    assert after.compose_result.output_path is None
    assert after.compose_result.metrics.get("preview_only") is True
    assert after.status != JobStatus.DONE
    assert len(after.compose_result.preview_files) >= 3
    out_dir = isolated_settings.resolved_projects_root / job.job_id / "output"
    assert not list(out_dir.glob("*.mp4"))


def test_job_store_concurrent_rw_and_confirm_race(isolated_settings: Settings) -> None:
    """Concurrent readers/updaters and competing confirm calls preserve atomic job.json integrity."""
    store = JobStore(settings=isolated_settings)
    job = store.create_job(master_path="dummy.mp4", patch_mode=PatchMode.GREEN_FACE)
    jid = job.job_id
    errors: list[str] = []

    def _reader() -> None:
        for _ in range(40):
            try:
                raw = store.job_json_path(jid).read_text(encoding="utf-8")
                assert json.loads(raw)["job_id"] == jid
                assert store.get_job(jid).job_id == jid
            except Exception as exc:
                errors.append(f"read: {exc}")

    def _writer(wid: int) -> None:
        for idx in range(25):
            try:
                def _upd(rec: JobRecord, w: int = wid, i: int = idx) -> JobRecord:
                    rec.notes.append(f"w{w}_{i}")
                    return rec

                store.update_job(jid, updater=_upd)
            except Exception as exc:
                errors.append(f"write: {exc}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_reader) for _ in range(4)] + [pool.submit(_writer, w) for w in range(4)]
        for f in futs:
            f.result()

    assert not errors
    assert len(store.get_job(jid).notes) == 100

    j_conf = store.create_job(
        master_path="dummy.mp4",
        patch_mode=PatchMode.GREEN_FACE,
        confirm_before_generate=True,
    )
    store.transition(j_conf.job_id, JobStatus.PREPARED)
    cleared, _ = store.enforce_confirmation_gate(j_conf.job_id, "generate", auto_confirm=False)
    assert not cleared

    wins: list[str] = []
    rejects: list[str] = []

    def _confirm() -> None:
        try:
            res = store.confirm_stage(j_conf.job_id, "generate", approved=True)
            wins.append(res.status.value)
        except InvalidTransitionError as exc:
            rejects.append(str(exc))

    threads = [threading.Thread(target=_confirm) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert wins == ["generating"]
    assert len(rejects) == 7
