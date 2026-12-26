"""Thread-safe atomic JobStore and workflow state machine for PatchHub."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

from patch_hub.config import Settings, load_settings
from patch_hub.models import (
    ComposeEngine,
    JobRecord,
    JobStatus,
    PatchMode,
    utc_now_iso,
)

ALLOWED_TRANSITIONS: dict[JobStatus, set[JobStatus]] = {
    JobStatus.CREATED: {
        JobStatus.PREPARED,
        JobStatus.PAUSED_HUMAN_ACTION,
        JobStatus.FAILED,
    },
    JobStatus.PREPARED: {
        JobStatus.AWAITING_GENERATE_CONFIRM,
        JobStatus.GENERATING,
        JobStatus.COMPOSING,
        JobStatus.PAUSED_HUMAN_ACTION,
        JobStatus.FAILED,
    },
    JobStatus.AWAITING_GENERATE_CONFIRM: {
        JobStatus.GENERATING,
        JobStatus.PAUSED_HUMAN_ACTION,
        JobStatus.FAILED,
    },
    JobStatus.GENERATING: {
        JobStatus.DOWNLOADED,
        JobStatus.COMPOSING,
        JobStatus.PAUSED_HUMAN_ACTION,
        JobStatus.FAILED,
    },
    JobStatus.DOWNLOADED: {
        JobStatus.COMPOSING,
        JobStatus.PAUSED_HUMAN_ACTION,
        JobStatus.FAILED,
    },
    JobStatus.COMPOSING: {
        JobStatus.AWAITING_PREVIEW_CONFIRM,
        JobStatus.MASTERING,
        JobStatus.DONE,
        JobStatus.PAUSED_HUMAN_ACTION,
        JobStatus.FAILED,
    },
    JobStatus.AWAITING_PREVIEW_CONFIRM: {
        JobStatus.MASTERING,
        JobStatus.PAUSED_HUMAN_ACTION,
        JobStatus.FAILED,
    },
    JobStatus.MASTERING: {
        JobStatus.DONE,
        JobStatus.PAUSED_HUMAN_ACTION,
        JobStatus.FAILED,
    },
    JobStatus.DONE: {
        JobStatus.PREPARED,
        JobStatus.COMPOSING,
        JobStatus.MASTERING,
    },
    JobStatus.PAUSED_HUMAN_ACTION: {
        JobStatus.PREPARED,
        JobStatus.AWAITING_GENERATE_CONFIRM,
        JobStatus.GENERATING,
        JobStatus.DOWNLOADED,
        JobStatus.COMPOSING,
        JobStatus.AWAITING_PREVIEW_CONFIRM,
        JobStatus.MASTERING,
        JobStatus.FAILED,
    },
    JobStatus.FAILED: {
        JobStatus.PREPARED,
        JobStatus.AWAITING_GENERATE_CONFIRM,
        JobStatus.GENERATING,
        JobStatus.COMPOSING,
        JobStatus.MASTERING,
    },
}

JOB_SUBDIRS = (
    "prep",
    "prep/keyframes",
    "prep/segments",
    "generated",
    "preview",
    "output",
    "logs",
)


class InvalidTransitionError(ValueError):
    """Raised when a job state transition violates the workflow invariants."""


class JobStore:
    """Manages per-job directories, per-job locking, and atomic `job.json` persistence."""

    def __init__(self, projects_root: Path | str | None = None, settings: Settings | None = None) -> None:
        if projects_root is not None:
            self.projects_root = Path(projects_root).resolve()
        else:
            cfg = settings or load_settings()
            self.projects_root = cfg.resolved_projects_root
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self._locks_guard = threading.Lock()
        self._job_locks: dict[str, threading.Lock] = {}

    def _lock_for(self, job_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._job_locks.get(job_id)
            if lock is None:
                lock = threading.Lock()
                self._job_locks[job_id] = lock
            return lock

    _JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    _WIN_RESERVED = frozenset(
        {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10)),
        }
    )

    def job_dir(self, job_id: str) -> Path:
        if (
            not isinstance(job_id, str)
            or not self._JOB_ID_RE.match(job_id)
            or ".." in job_id
            or job_id.split(".", 1)[0].upper() in self._WIN_RESERVED
        ):
            raise ValueError(f"Invalid job_id: {job_id!r}")
        cand = self.projects_root / job_id
        resolved = cand.resolve()
        if resolved == self.projects_root or not resolved.is_relative_to(self.projects_root):
            raise ValueError(f"Invalid job_id (path escape): {job_id!r}")
        return cand

    def job_json_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"

    def job_dirs(self, job_id: str) -> dict[str, Path]:
        root = self.job_dir(job_id)
        return {
            "root": root,
            "prep": root / "prep",
            "keyframes": root / "prep" / "keyframes",
            "segments": root / "prep" / "segments",
            "generated": root / "generated",
            "preview": root / "preview",
            "output": root / "output",
            "logs": root / "logs",
        }

    def ensure_job_dirs(self, job_id: str) -> dict[str, Path]:
        root = self.job_dir(job_id)
        root.mkdir(parents=True, exist_ok=True)
        for sub in JOB_SUBDIRS:
            (root / sub).mkdir(parents=True, exist_ok=True)
        return self.job_dirs(job_id)

    def _atomic_write_job(self, job: JobRecord) -> JobRecord:
        self.ensure_job_dirs(job.job_id)
        target = self.job_json_path(job.job_id)
        payload = json.dumps(job.model_dump(mode="json"), ensure_ascii=False, indent=2)

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{job.job_id}.",
            suffix=".job.json.tmp",
            dir=str(target.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return job

    def _read_job_unlocked(self, job_id: str) -> JobRecord:
        path = self.job_json_path(job_id)
        if not path.exists():
            raise FileNotFoundError(f"Job not found: {job_id}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        return JobRecord.model_validate(raw)

    @staticmethod
    def _validate_transition(job: JobRecord, target_status: JobStatus) -> None:
        if job.status == target_status:
            return
        if (
            job.patch_mode == PatchMode.EFFECT_ONLY
            or job.compose_engine == ComposeEngine.EFFECT_ONLY
        ) and target_status in {
            JobStatus.AWAITING_GENERATE_CONFIRM,
            JobStatus.GENERATING,
        }:
            raise InvalidTransitionError(
                f"effect_only job {job.job_id} cannot enter {target_status.value}"
            )
        allowed = ALLOWED_TRANSITIONS.get(job.status, set())
        if target_status not in allowed:
            raise InvalidTransitionError(
                f"Invalid transition for {job.job_id}: {job.status.value} -> {target_status.value}"
            )

    def create_job(
        self,
        *,
        master_path: str,
        job_id: str | None = None,
        **kwargs: Any,
    ) -> JobRecord:
        jid = job_id or f"job_{uuid.uuid4().hex[:12]}"
        lock = self._lock_for(jid)
        with lock:
            if self.job_json_path(jid).exists():
                raise FileExistsError(f"Job already exists: {jid}")
            now = utc_now_iso()
            job = JobRecord(
                job_id=jid,
                created_at=now,
                updated_at=now,
                status=JobStatus.CREATED,
                master_path=master_path,
                history=[{"ts": now, "from": None, "to": JobStatus.CREATED.value}],
                **kwargs,
            )
            return self._atomic_write_job(job)

    def get_job(self, job_id: str) -> JobRecord:
        lock = self._lock_for(job_id)
        with lock:
            return self._read_job_unlocked(job_id)

    def list_jobs(self) -> list[JobRecord]:
        jobs: list[JobRecord] = []
        if not self.projects_root.exists():
            return jobs
        for entry in sorted(self.projects_root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            job_file = entry / "job.json"
            if not job_file.exists():
                continue
            try:
                jobs.append(self.get_job(entry.name))
            except Exception:
                continue
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    def save_job(self, job: JobRecord) -> JobRecord:
        lock = self._lock_for(job.job_id)
        with lock:
            job.updated_at = utc_now_iso()
            return self._atomic_write_job(job)

    def update_job(
        self,
        job_id: str,
        updater: Callable[[JobRecord], JobRecord | None] | None = None,
        **fields: Any,
    ) -> JobRecord:
        lock = self._lock_for(job_id)
        with lock:
            job = self._read_job_unlocked(job_id)
            if fields:
                data = job.model_dump()
                data.update(fields)
                data["updated_at"] = utc_now_iso()
                job = JobRecord.model_validate(data)
            if updater is not None:
                res = updater(job)
                if res is not None:
                    job = res
            job.updated_at = utc_now_iso()
            return self._atomic_write_job(job)

    def transition(
        self,
        job_id: str,
        target_status: JobStatus,
        *,
        note: str | None = None,
        **fields: Any,
    ) -> JobRecord:
        lock = self._lock_for(job_id)
        with lock:
            job = self._read_job_unlocked(job_id)
            self._validate_transition(job, target_status)
            prev = job.status
            now = utc_now_iso()

            data = job.model_dump()
            if (
                prev == JobStatus.PAUSED_HUMAN_ACTION
                and target_status != JobStatus.PAUSED_HUMAN_ACTION
            ):
                data["human_action_reason"] = None
                data["human_action_instructions"] = None
                data["pre_pause_status"] = None
            data.update(fields)
            data["status"] = target_status
            data["updated_at"] = now
            if prev != target_status:
                hist = list(data.get("history") or [])
                entry: dict[str, Any] = {
                    "ts": now,
                    "from": prev.value,
                    "to": target_status.value,
                }
                if note:
                    entry["note"] = note
                hist.append(entry)
                data["history"] = hist
            if note:
                notes = list(data.get("notes") or [])
                notes.append(f"[{now}] {note}")
                data["notes"] = notes

            updated = JobRecord.model_validate(data)
            return self._atomic_write_job(updated)

    def enforce_confirmation_gate(
        self,
        job_id: str,
        stage: Literal["generate", "master"],
        *,
        auto_confirm: bool = False,
    ) -> tuple[bool, JobRecord]:
        """Check and apply confirmation gates atomically.

        Returns `(True, job)` if cleared to proceed (job is transitioned to
        `generating` or `mastering`), or `(False, job)` if paused at the
        corresponding confirmation gate (`awaiting_generate_confirm` or
        `awaiting_preview_confirm`).
        """
        lock = self._lock_for(job_id)
        with lock:
            job = self._read_job_unlocked(job_id)
            now = utc_now_iso()

            if stage == "generate":
                if (
                    job.patch_mode == PatchMode.EFFECT_ONLY
                    or job.compose_engine == ComposeEngine.EFFECT_ONLY
                ):
                    raise InvalidTransitionError(
                        f"effect_only job {job_id} must skip generation confirmation gate"
                    )
                if job.confirm_before_generate and not job.generate_confirmed and not auto_confirm:
                    self._validate_transition(job, JobStatus.AWAITING_GENERATE_CONFIRM)
                    prev = job.status
                    job.status = JobStatus.AWAITING_GENERATE_CONFIRM
                    job.updated_at = now
                    if prev != job.status:
                        job.history.append(
                            {
                                "ts": now,
                                "from": prev.value,
                                "to": job.status.value,
                                "note": "Paused at confirm_before_generate gate",
                            }
                        )
                    return False, self._atomic_write_job(job)

                self._validate_transition(job, JobStatus.GENERATING)
                prev = job.status
                job.generate_confirmed = True
                job.status = JobStatus.GENERATING
                job.updated_at = now
                if prev != job.status:
                    job.history.append(
                        {
                            "ts": now,
                            "from": prev.value,
                            "to": job.status.value,
                            "note": "Generation confirmed" if not auto_confirm else "Auto-confirmed generation",
                        }
                    )
                return True, self._atomic_write_job(job)

            if stage == "master":
                if job.confirm_before_master and not job.master_confirmed and not auto_confirm:
                    self._validate_transition(job, JobStatus.AWAITING_PREVIEW_CONFIRM)
                    prev = job.status
                    job.status = JobStatus.AWAITING_PREVIEW_CONFIRM
                    job.updated_at = now
                    if prev != job.status:
                        job.history.append(
                            {
                                "ts": now,
                                "from": prev.value,
                                "to": job.status.value,
                                "note": "Paused at confirm_before_master gate",
                            }
                        )
                    return False, self._atomic_write_job(job)

                self._validate_transition(job, JobStatus.MASTERING)
                prev = job.status
                job.master_confirmed = True
                job.status = JobStatus.MASTERING
                job.updated_at = now
                if prev != job.status:
                    job.history.append(
                        {
                            "ts": now,
                            "from": prev.value,
                            "to": job.status.value,
                            "note": "Master export confirmed" if not auto_confirm else "Auto-confirmed master",
                        }
                    )
                return True, self._atomic_write_job(job)

            raise ValueError(f"Unsupported confirmation stage: {stage!r}")

    def confirm_stage(
        self,
        job_id: str,
        stage: Literal["generate", "master"],
        *,
        approved: bool = True,
        note: str = "",
    ) -> JobRecord:
        lock = self._lock_for(job_id)
        with lock:
            job = self._read_job_unlocked(job_id)
            now = utc_now_iso()
            prev = job.status

            if stage == "generate":
                if job.status != JobStatus.AWAITING_GENERATE_CONFIRM:
                    raise InvalidTransitionError(
                        f"Job {job_id} is in {job.status.value}, expected awaiting_generate_confirm"
                    )
                if approved:
                    job.generate_confirmed = True
                    target = JobStatus.GENERATING
                else:
                    job.generate_confirmed = False
                    job.error_message = note or "Generation rejected by human confirmation gate"
                    target = JobStatus.FAILED
            elif stage == "master":
                if job.status != JobStatus.AWAITING_PREVIEW_CONFIRM:
                    raise InvalidTransitionError(
                        f"Job {job_id} is in {job.status.value}, expected awaiting_preview_confirm"
                    )
                if approved:
                    job.master_confirmed = True
                    target = JobStatus.MASTERING
                else:
                    job.master_confirmed = False
                    job.error_message = note or "Master export rejected by human confirmation gate"
                    target = JobStatus.FAILED
            else:
                raise ValueError(f"Unsupported confirmation stage: {stage!r}")

            self._validate_transition(job, target)
            job.status = target
            job.updated_at = now
            job.history.append(
                {
                    "ts": now,
                    "from": prev.value,
                    "to": target.value,
                    "note": note or f"confirm {stage}: approved={approved}",
                }
            )
            if note:
                job.notes.append(f"[{now}] {note}")
            return self._atomic_write_job(job)

    def pause_for_human_action(
        self,
        job_id: str,
        reason: str,
        instructions: str = (
            "请在可见火狐浏览器窗口中完成登录、2FA 或人机验证，完成后点击继续/调用 resume。"
        ),
    ) -> JobRecord:
        lock = self._lock_for(job_id)
        with lock:
            job = self._read_job_unlocked(job_id)
            self._validate_transition(job, JobStatus.PAUSED_HUMAN_ACTION)
            prev = job.status
            now = utc_now_iso()
            if prev != JobStatus.PAUSED_HUMAN_ACTION:
                job.pre_pause_status = prev
            job.status = JobStatus.PAUSED_HUMAN_ACTION
            job.human_action_reason = reason
            job.human_action_instructions = instructions
            job.updated_at = now
            job.history.append(
                {
                    "ts": now,
                    "from": prev.value,
                    "to": JobStatus.PAUSED_HUMAN_ACTION.value,
                    "note": reason,
                }
            )
            job.notes.append(f"[{now}] paused_human_action: {reason}")
            return self._atomic_write_job(job)

    def resume_from_human_action(
        self,
        job_id: str,
        target_status: JobStatus | None = None,
        note: str = "",
    ) -> JobRecord:
        lock = self._lock_for(job_id)
        with lock:
            job = self._read_job_unlocked(job_id)
            if job.status != JobStatus.PAUSED_HUMAN_ACTION:
                raise InvalidTransitionError(
                    f"Job {job_id} is not paused_human_action (current={job.status.value})"
                )

            if target_status is not None:
                dest = target_status
            elif job.pre_pause_status in {
                JobStatus.PREPARED,
                JobStatus.AWAITING_GENERATE_CONFIRM,
                JobStatus.GENERATING,
                JobStatus.DOWNLOADED,
                JobStatus.COMPOSING,
                JobStatus.AWAITING_PREVIEW_CONFIRM,
                JobStatus.MASTERING,
            }:
                dest = job.pre_pause_status
            else:
                dest = JobStatus.GENERATING

            self._validate_transition(job, dest)
            now = utc_now_iso()
            job.status = dest
            job.human_action_reason = None
            job.human_action_instructions = None
            job.pre_pause_status = None
            job.updated_at = now
            job.history.append(
                {
                    "ts": now,
                    "from": JobStatus.PAUSED_HUMAN_ACTION.value,
                    "to": dest.value,
                    "note": note or "Resumed after manual human action",
                }
            )
            if note:
                job.notes.append(f"[{now}] resumed: {note}")
            return self._atomic_write_job(job)

    def append_log(self, job_id: str, line: str) -> Path:
        from patch_hub.security import redact_secrets

        dirs = self.ensure_job_dirs(job_id)
        log_path = dirs["logs"] / "job.log"
        lock = self._lock_for(job_id)
        safe_line = redact_secrets(line)
        with lock:
            with open(log_path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(f"[{utc_now_iso()}] {safe_line}\n")
        return log_path
