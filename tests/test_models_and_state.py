"""Acceptance & regression tests for JobStore state machine, locking, and KDBX redaction."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pytest

from patch_hub.integrations.kdbx_vault import (
    inspect_kdbx,
    mask_username,
    reconcile_kdbx_accounts,
)
from patch_hub.models import ComposeEngine, EffectType, JobStatus, PatchMode
from patch_hub.state import InvalidTransitionError, JobStore
from tests.conftest import create_temp_kdbx


def test_jobstore_full_lifecycle_transitions(job_store: JobStore, tmp_path: Path) -> None:
    master = tmp_path / "clip.mp4"
    master.write_bytes(b"placeholder")

    job = job_store.create_job(master_path=str(master), job_id="job_lifecycle_01")
    assert job.status == JobStatus.CREATED
    assert job_store.job_json_path(job.job_id).is_file()

    # Cannot jump straight from created -> generating
    with pytest.raises(InvalidTransitionError):
        job_store.transition(job.job_id, JobStatus.GENERATING)

    job = job_store.transition(job.job_id, JobStatus.PREPARED, note="prep ok")
    assert job.status == JobStatus.PREPARED

    # confirm_before_generate=True blocks at awaiting_generate_confirm
    cleared, job = job_store.enforce_confirmation_gate(job.job_id, "generate")
    assert cleared is False
    assert job.status == JobStatus.AWAITING_GENERATE_CONFIRM

    # Approve generate gate
    job = job_store.confirm_stage(job.job_id, "generate", approved=True, note="go")
    assert job.status == JobStatus.GENERATING
    assert job.generate_confirmed is True

    job = job_store.transition(job.job_id, JobStatus.DOWNLOADED)
    assert job.status == JobStatus.DOWNLOADED

    job = job_store.transition(job.job_id, JobStatus.COMPOSING)
    assert job.status == JobStatus.COMPOSING

    # confirm_before_master=True blocks at awaiting_preview_confirm
    cleared_m, job = job_store.enforce_confirmation_gate(job.job_id, "master")
    assert cleared_m is False
    assert job.status == JobStatus.AWAITING_PREVIEW_CONFIRM

    # Approve master gate
    job = job_store.confirm_stage(job.job_id, "master", approved=True, note="looks good")
    assert job.status == JobStatus.MASTERING
    assert job.master_confirmed is True

    job = job_store.transition(job.job_id, JobStatus.DONE)
    assert job.status == JobStatus.DONE
    assert [h["to"] for h in job.history] == [
        "created",
        "prepared",
        "awaiting_generate_confirm",
        "generating",
        "downloaded",
        "composing",
        "awaiting_preview_confirm",
        "mastering",
        "done",
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patch_mode": PatchMode.EFFECT_ONLY, "effect_type": EffectType.BLUR_OR_BOX_MASK},
        {"patch_mode": PatchMode.GREEN_BOX, "compose_engine": ComposeEngine.EFFECT_ONLY},
    ],
)
def test_effect_only_cannot_enter_generation_states(
    job_store: JobStore,
    tmp_path: Path,
    kwargs: dict,
) -> None:
    job = job_store.create_job(master_path=str(tmp_path / "m.mp4"), **kwargs)
    job = job_store.transition(job.job_id, JobStatus.PREPARED)

    for forbidden in (JobStatus.AWAITING_GENERATE_CONFIRM, JobStatus.GENERATING):
        with pytest.raises(InvalidTransitionError):
            job_store.transition(job.job_id, forbidden)

    with pytest.raises(InvalidTransitionError):
        job_store.enforce_confirmation_gate(job.job_id, "generate")

    # Effect-only flows directly prepared -> composing -> awaiting_preview_confirm -> mastering -> done
    job = job_store.transition(job.job_id, JobStatus.COMPOSING)
    cleared, job = job_store.enforce_confirmation_gate(job.job_id, "master")
    assert cleared is False
    assert job.status == JobStatus.AWAITING_PREVIEW_CONFIRM
    job = job_store.confirm_stage(job.job_id, "master", approved=True)
    assert job.status == JobStatus.MASTERING
    job = job_store.transition(job.job_id, JobStatus.DONE)
    assert job.status == JobStatus.DONE


def test_confirmation_rejection_and_bypass_flags(job_store: JobStore, tmp_path: Path) -> None:
    # Rejection at generate gate moves job to failed
    j1 = job_store.create_job(master_path=str(tmp_path / "a.mp4"))
    job_store.transition(j1.job_id, JobStatus.PREPARED)
    cleared, j1 = job_store.enforce_confirmation_gate(j1.job_id, "generate")
    assert cleared is False
    j1 = job_store.confirm_stage(j1.job_id, "generate", approved=False, note="abort cost")
    assert j1.status == JobStatus.FAILED
    assert j1.generate_confirmed is False
    assert "abort cost" in (j1.error_message or "")

    # Rejection at master gate moves job to failed
    j2 = job_store.create_job(
        master_path=str(tmp_path / "b.mp4"),
        confirm_before_generate=False,
        confirm_before_master=True,
    )
    job_store.transition(j2.job_id, JobStatus.PREPARED)
    cleared_g, j2 = job_store.enforce_confirmation_gate(j2.job_id, "generate")
    assert cleared_g is True
    assert j2.status == JobStatus.GENERATING
    job_store.transition(j2.job_id, JobStatus.DOWNLOADED)
    job_store.transition(j2.job_id, JobStatus.COMPOSING)
    cleared_m, j2 = job_store.enforce_confirmation_gate(j2.job_id, "master")
    assert cleared_m is False
    j2 = job_store.confirm_stage(j2.job_id, "master", approved=False, note="seam bad")
    assert j2.status == JobStatus.FAILED
    assert "seam bad" in (j2.error_message or "")


def test_paused_human_action_trigger_and_resume(job_store: JobStore, tmp_path: Path) -> None:
    job = job_store.create_job(
        master_path=str(tmp_path / "c.mp4"),
        confirm_before_generate=False,
    )
    job = job_store.transition(job.job_id, JobStatus.PREPARED)
    cleared, job = job_store.enforce_confirmation_gate(job.job_id, "generate")
    assert cleared is True
    assert job.status == JobStatus.GENERATING

    paused = job_store.pause_for_human_action(
        job.job_id,
        reason="Google 2FA verification required",
        instructions="Complete 2FA in visible browser",
    )
    assert paused.status == JobStatus.PAUSED_HUMAN_ACTION
    assert paused.pre_pause_status == JobStatus.GENERATING
    assert paused.human_action_reason == "Google 2FA verification required"
    assert paused.human_action_instructions == "Complete 2FA in visible browser"

    resumed = job_store.resume_from_human_action(job.job_id, note="2FA completed")
    assert resumed.status == JobStatus.GENERATING
    assert resumed.human_action_reason is None
    assert resumed.human_action_instructions is None
    assert resumed.pre_pause_status is None

    reloaded = job_store.get_job(job.job_id)
    assert reloaded.human_action_reason is None
    assert reloaded.human_action_instructions is None
    assert reloaded.pre_pause_status is None

    # Direct transition out of PAUSED_HUMAN_ACTION also clears human_action fields
    paused2 = job_store.pause_for_human_action(
        job.job_id,
        reason="Captcha challenge",
        instructions="Solve captcha in browser",
    )
    assert paused2.human_action_reason == "Captcha challenge"
    assert paused2.human_action_instructions == "Solve captcha in browser"
    transitioned = job_store.transition(job.job_id, JobStatus.GENERATING, note="manual override")
    assert transitioned.status == JobStatus.GENERATING
    assert transitioned.human_action_reason is None
    assert transitioned.human_action_instructions is None
    assert transitioned.pre_pause_status is None

    # Cannot resume when not paused
    with pytest.raises(InvalidTransitionError):
        job_store.resume_from_human_action(job.job_id)


def test_concurrent_job_updates_atomic_and_consistent(job_store: JobStore, tmp_path: Path) -> None:
    job = job_store.create_job(master_path=str(tmp_path / "concurrent.mp4"), job_id="job_conc_01")
    workers = 16

    def _bump(idx: int) -> None:
        job_store.update_job(
            job.job_id,
            updater=lambda rec: rec.model_copy(
                update={"notes": [*rec.notes, f"worker-{idx:02d}"]}
            ),
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_bump, i) for i in range(workers)]
        for f in futures:
            f.result()

    final = job_store.get_job(job.job_id)
    assert len(final.notes) == workers
    assert {f"worker-{i:02d}" for i in range(workers)} == set(final.notes)

    # Verify atomic os.replace left no stray .tmp files and valid JSON on disk
    job_dir = job_store.job_dir(job.job_id)
    leftover_tmps = list(job_dir.glob("*.tmp"))
    assert leftover_tmps == []
    disk_data = json.loads(job_store.job_json_path(job.job_id).read_text(encoding="utf-8"))
    assert len(disk_data["notes"]) == workers


def test_kdbx_vault_in_memory_redaction_zero_plaintext_leak(tmp_path: Path) -> None:
    dummy_master_pw = "dummy-test-pass-123"
    entry_pw_1 = "SuperSecretEntryPw_One!"
    entry_pw_2 = "AnotherSecretPw_Two!"
    totp_seed = "JBSWY3DPEHPK3PXP_SECRET_SEED"

    kdbx_file = create_temp_kdbx(
        tmp_path / "vault_test.kdbx",
        password=dummy_master_pw,
        entries=[
            {
                "title": "Google Alpha",
                "username": "alice.tester@gmail.com",
                "password": entry_pw_1,
                "url": "https://accounts.google.com",
                "notes": f"backup-secret-{entry_pw_1}",
                "totp": totp_seed,
            },
            {
                "title": "Google Beta",
                "username": "bob@gmail.com",
                "password": entry_pw_2,
                "url": "https://labs.google",
            },
        ],
    )

    assert mask_username("alice.tester@gmail.com") == "al***@gmail.com"
    assert mask_username("ab@gmail.com") == "a***@gmail.com"

    inspected = inspect_kdbx(kdbx_file, dummy_master_pw)
    assert inspected.account_count == 2
    by_title = {a.title: a for a in inspected.accounts}
    assert by_title["Google Alpha"].username_masked == "al***@gmail.com"
    assert by_title["Google Alpha"].has_totp is True
    assert by_title["Google Beta"].username_masked == "bo***@gmail.com"
    assert by_title["Google Beta"].has_totp is False

    serialized_inspect = json.dumps(inspected.model_dump(mode="json"), ensure_ascii=False)
    for forbidden_secret in (
        dummy_master_pw,
        entry_pw_1,
        entry_pw_2,
        totp_seed,
        "alice.tester@gmail.com",
        "bob@gmail.com",
    ):
        assert forbidden_secret not in serialized_inspect

    # Reconciliation against mock containers
    containers = [
        {"id": "c-1", "name": "alpha-box", "email": "alice.tester@gmail.com", "status": "ready"},
        {"id": "c-2", "name": "beta-box", "username": "bob@gmail.com", "needsLogin": True},
    ]
    reconciled = reconcile_kdbx_accounts(kdbx_file, dummy_master_pw, containers)
    rec_by_title = {r.kdbx_title: r for r in reconciled}
    assert rec_by_title["Google Alpha"].status == "ready"
    assert rec_by_title["Google Alpha"].matched_container_id == "c-1"
    assert rec_by_title["Google Beta"].status == "needs_login"
    assert rec_by_title["Google Beta"].matched_container_id == "c-2"

    serialized_rec = json.dumps([r.model_dump(mode="json") for r in reconciled], ensure_ascii=False)
    for forbidden_secret in (
        dummy_master_pw,
        entry_pw_1,
        entry_pw_2,
        totp_seed,
        "alice.tester@gmail.com",
        "bob@gmail.com",
    ):
        assert forbidden_secret not in serialized_rec
