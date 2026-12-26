"""Strictly in-memory KeePass (.kdbx) vault reader with mandatory secret redaction.

Security invariants:
- Master password is accepted ONLY in-memory (caller reads from env or interactive prompt
  or HTTP request body) and is NEVER persisted, returned, or logged.
- Entry passwords, TOTP seeds, and raw notes are NEVER returned, persisted, or logged.
- Only redacted `KdbxAccountSummary` records (`title`, `username_masked`, `url`, `group`,
  `has_totp`) and redacted reconciliation summaries are ever emitted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field

from patch_hub.bootstrap import bootstrap
from patch_hub.integrations.kdbx_pure import read_kdbx_entries
from patch_hub.security import validate_safe_kdbx_path

bootstrap()


class KdbxAccountSummary(BaseModel):
    """Redacted KeePass account metadata safe for HTTP/MCP/log output."""

    model_config = ConfigDict(extra="forbid")

    title: str = ""
    username_masked: str = ""
    url: str = ""
    group: str = ""
    has_totp: bool = False


class KdbxReconcileItem(BaseModel):
    """Redacted reconciliation result between a KDBX entry and a Huohu container."""

    model_config = ConfigDict(extra="forbid")

    kdbx_title: str = ""
    kdbx_masked: str = ""
    matched_container_id: str | None = None
    matched_container_name: str | None = None
    status: Literal["ready", "needs_login", "unmatched"]


class KdbxInspectResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kdbx_path: str
    account_count: int
    accounts: list[KdbxAccountSummary] = Field(default_factory=list)


def mask_username(username: str | None) -> str:
    """Mask a username or email address (e.g. `alice@gmail.com` -> `al***@gmail.com`)."""
    raw = (username or "").strip()
    if not raw:
        return ""
    if "@" in raw:
        local, domain = raw.split("@", 1)
        if len(local) <= 1:
            masked_local = "***"
        elif len(local) == 2:
            masked_local = f"{local[0]}***"
        else:
            masked_local = f"{local[:2]}***"
        return f"{masked_local}@{domain}"
    if len(raw) <= 2:
        return f"{raw[0]}***"
    return f"{raw[:2]}***{raw[-1]}" if len(raw) >= 5 else f"{raw[:2]}***"


def _entry_has_totp(entry: Any) -> bool:
    if getattr(entry, "otp", None):
        return True
    custom = getattr(entry, "custom_properties", None) or {}
    if isinstance(custom, dict):
        for k, v in custom.items():
            kl = str(k).lower()
            if ("totp" in kl or "otp" in kl or "2fa" in kl) and str(v or "").strip():
                return True
    return False


def _entry_group_name(entry: Any) -> str:
    grp = getattr(entry, "group", None)
    if grp is None:
        return ""
    return str(getattr(grp, "name", "") or "")


def inspect_kdbx(kdbx_path: str | Path, master_password: str) -> KdbxInspectResult:
    """Decrypt `.kdbx` strictly in-memory and return redacted account summaries."""
    path = validate_safe_kdbx_path(str(kdbx_path))
    if not path.exists():
        raise FileNotFoundError(f"KDBX file not found: {path}")
    if not master_password:
        raise ValueError("Master password must not be empty")

    entries = read_kdbx_entries(path, master_password)
    summaries: list[KdbxAccountSummary] = [
        KdbxAccountSummary(
            title=str(item.get("title") or ""),
            username_masked=mask_username(item.get("username")),
            url=str(item.get("url") or ""),
            group=str(item.get("group") or ""),
            has_totp=bool(item.get("has_totp", False)),
        )
        for item in entries
    ]

    return KdbxInspectResult(
        kdbx_path=str(path),
        account_count=len(summaries),
        accounts=summaries,
    )


def _container_is_ready(container: dict[str, Any]) -> bool:
    status_val = str(
        container.get("status")
        or container.get("loginStatus")
        or container.get("state")
        or ""
    ).lower()
    if container.get("ready") is True or container.get("loggedIn") is True:
        return True
    if container.get("needsLogin") is True or container.get("loginExpired") is True:
        return False
    if status_val in {"ready", "logged_in", "online", "active", "ok"}:
        return True
    if status_val in {"needs_login", "login_expired", "logged_out", "offline", "2fa", "captcha"}:
        return False
    # If container explicitly reports an auth issue flag/category, mark not ready
    if container.get("errorCategory") == "account_auth":
        return False
    return False


def reconcile_kdbx_accounts(
    kdbx_path: str | Path,
    master_password: str,
    containers: Iterable[dict[str, Any]],
) -> list[KdbxReconcileItem]:
    """Reconcile KDBX accounts against Huohu containers strictly in-memory.

    Unmasked usernames are compared only inside local variables and never leave
    this function. Returned items contain only `kdbx_masked` and container IDs.
    """
    path = validate_safe_kdbx_path(str(kdbx_path))
    if not path.exists():
        raise FileNotFoundError(f"KDBX file not found: {path}")
    if not master_password:
        raise ValueError("Master password must not be empty")

    entries = read_kdbx_entries(path, master_password)
    container_list = [dict(c) for c in containers]
    results: list[KdbxReconcileItem] = []

    for item in entries:
        raw_user = str(item.get("username") or "").strip().lower()
        raw_title = str(item.get("title") or "").strip()
        masked = mask_username(raw_user)

        matched: dict[str, Any] | None = None
        for cont in container_list:
            candidates = [
                str(cont.get("email") or "").strip().lower(),
                str(cont.get("username") or "").strip().lower(),
                str(cont.get("account") or "").strip().lower(),
                str(cont.get("name") or "").strip().lower(),
                str(cont.get("label") or "").strip().lower(),
            ]
            if raw_user and any(raw_user == c or (c and raw_user.split("@")[0] == c) for c in candidates if c):
                matched = cont
                break
            if raw_title and raw_title.lower() in {c for c in candidates if c}:
                matched = cont
                break

        if matched is None:
            results.append(
                KdbxReconcileItem(
                    kdbx_title=raw_title,
                    kdbx_masked=masked,
                    matched_container_id=None,
                    matched_container_name=None,
                    status="unmatched",
                )
            )
        else:
            cid = matched.get("id") or matched.get("containerId") or matched.get("profileId")
            cname = matched.get("name") or matched.get("label") or matched.get("title")
            ready = _container_is_ready(matched)
            results.append(
                KdbxReconcileItem(
                    kdbx_title=raw_title,
                    kdbx_masked=masked,
                    matched_container_id=str(cid) if cid is not None else None,
                    matched_container_name=str(cname) if cname is not None else None,
                    status="ready" if ready else "needs_login",
                )
            )

    return results
