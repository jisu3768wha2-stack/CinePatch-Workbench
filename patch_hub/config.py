"""Cross-platform configuration schema and loader for PatchHub."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Literal

from pydantic import BaseModel, Field

from patch_hub.bootstrap import PATCHHUB_ROOT, bootstrap, default_flowpatch_home

bootstrap()

DEFAULT_CONFIG_PATH = PATCHHUB_ROOT / "config" / "settings.json"
DEFAULT_EXAMPLE_CONFIG_PATH = PATCHHUB_ROOT / "config" / "settings.example.json"


def default_huohu_mcp_entry() -> str:
    """Prefer bundled `./browser/tools/bam-mcp-server.cjs` when matching OS browser exists."""
    bundled_entry = PATCHHUB_ROOT / "browser" / "tools" / "bam-mcp-server.cjs"
    if bundled_entry.is_file():
        if (
            (sys.platform == "win32" and (PATCHHUB_ROOT / "browser" / "firefox" / "firefox.exe").is_file())
            or (sys.platform == "darwin" and (PATCHHUB_ROOT / "browser" / "Firefox.app").is_dir())
            or (sys.platform not in {"win32", "darwin"} and (PATCHHUB_ROOT / "browser" / "firefox" / "firefox").is_file())
        ):
            return "./browser/tools/bam-mcp-server.cjs"
    if sys.platform == "win32":
        local_app = Path(
            os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")
        )
        return (
            local_app / "Programs" / "火狐多账号管理器" / "tools" / "bam-mcp-server.cjs"
        ).as_posix()
    if sys.platform == "darwin":
        candidates = [
            Path.home()
            / "Library"
            / "Application Support"
            / "火狐多账号管理器"
            / "tools"
            / "bam-mcp-server.cjs",
            Path("/Applications/火狐多账号管理器.app/Contents/Resources/tools/bam-mcp-server.cjs"),
            Path("/Applications/火狐多账号管理器.app/Contents/Resources/app/tools/bam-mcp-server.cjs"),
        ]
        for cand in candidates:
            if cand.exists():
                return cand.as_posix()
        return candidates[0].as_posix()
    return (
        Path.home()
        / ".local"
        / "share"
        / "火狐多账号管理器"
        / "tools"
        / "bam-mcp-server.cjs"
    ).as_posix()


def _default_flowpatch_home_str() -> str:
    return default_flowpatch_home().as_posix()


class Settings(BaseModel):
    """Runtime configuration loaded from `config/settings.json` with env overrides."""

    runtime_root: str = ""
    flowpatch_home: str = Field(default_factory=_default_flowpatch_home_str)
    huohu_mcp_entry: str = Field(default_factory=default_huohu_mcp_entry)
    browser_root: str = "./browser"
    xiufu_zip_fallback: str = ""
    projects_root: str = "./projects"
    cache_dir: str = "./.cache/flowpatch"
    models_dir: str = "./models"
    default_composer: Literal["auto", "flowpatch_v9", "xiufu", "effect_only"] = "auto"
    default_platform: str = "flow"
    delivery_mode: Literal["local", "cloud", "both"] = "both"
    confirm_before_generate: bool = True
    confirm_before_master: bool = True
    cache_limit_gb: int = Field(default=6, ge=0, le=256)
    web_host: str = "127.0.0.1"
    web_port: int = Field(default=19880, ge=1, le=65535)
    enable_depth_default: bool = False
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    depth_model_revision: str = "5426e4f0f36572d16453bbda7a8389317b1bef99"
    depth_model_sha256: str = (
        "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"
    )
    update_repo: str = "jisu3768wha2-stack/CinePatch-Workbench"
    update_manifest_url: str = ""
    update_check_enabled: bool = True

    project_root: Path = Field(default=PATCHHUB_ROOT, exclude=True)

    def _resolve_path(self, raw: str) -> Path:
        if not raw:
            return self.project_root
        p = Path(raw).expanduser()
        return p if p.is_absolute() else (self.project_root / p).resolve()

    @property
    def resolved_runtime_root(self) -> Path:
        if self.runtime_root:
            resolved = self._resolve_path(self.runtime_root)
            if resolved.exists():
                return resolved
        single_sp = self.project_root / "engine" / "runtime" / "Lib" / "site-packages"
        if single_sp.is_dir():
            return single_sp
        venv_dir = self.project_root / ".venv"
        if venv_dir.is_dir():
            return venv_dir
        return Path(sys.prefix)

    @property
    def resolved_flowpatch_home(self) -> Path:
        return self._resolve_path(self.flowpatch_home)

    @property
    def resolved_huohu_mcp_entry(self) -> Path:
        return self._resolve_path(self.huohu_mcp_entry)

    @property
    def resolved_browser_root(self) -> Path:
        return self._resolve_path(self.browser_root)

    @property
    def resolved_xiufu_zip_fallback(self) -> Path | None:
        if not self.xiufu_zip_fallback:
            return None
        return self._resolve_path(self.xiufu_zip_fallback)

    @property
    def resolved_projects_root(self) -> Path:
        return self._resolve_path(self.projects_root)

    @property
    def resolved_cache_dir(self) -> Path:
        return self._resolve_path(self.cache_dir)

    @property
    def resolved_models_dir(self) -> Path:
        return self._resolve_path(self.models_dir)

    @property
    def depth_model_dir(self) -> Path:
        return self.resolved_models_dir / "depth-anything-v2-small"


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"}


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load Settings from JSON file and apply `PATCHHUB_*` environment overrides."""
    data: dict[str, object] = {}

    candidate: Path | None = None
    if config_path is not None:
        candidate = Path(config_path)
    elif os.environ.get("PATCHHUB_CONFIG"):
        candidate = Path(os.environ["PATCHHUB_CONFIG"])
    elif DEFAULT_CONFIG_PATH.exists():
        candidate = DEFAULT_CONFIG_PATH
    elif DEFAULT_EXAMPLE_CONFIG_PATH.exists():
        candidate = DEFAULT_EXAMPLE_CONFIG_PATH

    if candidate is not None and candidate.exists():
        raw = json.loads(candidate.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            # Ignore blank string overrides so OS auto-discovery fills empty example values
            for k, v in raw.items():
                if v != "" or k == "xiufu_zip_fallback":
                    data[k] = v

    str_env_map = {
        "PATCHHUB_RUNTIME_ROOT": "runtime_root",
        "PATCHHUB_FLOWPATCH_HOME": "flowpatch_home",
        "PATCHHUB_HUOHU_MCP_ENTRY": "huohu_mcp_entry",
        "PATCHHUB_BROWSER_ROOT": "browser_root",
        "PATCHHUB_XIUFU_ZIP_FALLBACK": "xiufu_zip_fallback",
        "PATCHHUB_PROJECTS_ROOT": "projects_root",
        "PATCHHUB_CACHE_DIR": "cache_dir",
        "PATCHHUB_MODELS_DIR": "models_dir",
        "PATCHHUB_DEFAULT_COMPOSER": "default_composer",
        "PATCHHUB_DEFAULT_PLATFORM": "default_platform",
        "PATCHHUB_DELIVERY_MODE": "delivery_mode",
        "PATCHHUB_WEB_HOST": "web_host",
        "PATCHHUB_UPDATE_REPO": "update_repo",
        "PATCHHUB_UPDATE_MANIFEST_URL": "update_manifest_url",
    }
    for env_key, field_name in str_env_map.items():
        if env_key in os.environ and os.environ[env_key] != "":
            data[field_name] = os.environ[env_key]

    bool_env_map = {
        "PATCHHUB_CONFIRM_BEFORE_GENERATE": "confirm_before_generate",
        "PATCHHUB_CONFIRM_BEFORE_MASTER": "confirm_before_master",
        "PATCHHUB_ENABLE_DEPTH_DEFAULT": "enable_depth_default",
        "PATCHHUB_UPDATE_CHECK_ENABLED": "update_check_enabled",
    }
    for env_key, field_name in bool_env_map.items():
        if env_key in os.environ and os.environ[env_key] != "":
            data[field_name] = _parse_bool(os.environ[env_key])

    int_env_map = {
        "PATCHHUB_CACHE_LIMIT_GB": "cache_limit_gb",
        "PATCHHUB_WEB_PORT": "web_port",
    }
    for env_key, field_name in int_env_map.items():
        if env_key in os.environ and os.environ[env_key] != "":
            data[field_name] = int(os.environ[env_key])

    settings = Settings(**data)
    settings.resolved_projects_root.mkdir(parents=True, exist_ok=True)
    settings.resolved_cache_dir.mkdir(parents=True, exist_ok=True)
    settings.resolved_models_dir.mkdir(parents=True, exist_ok=True)
    return settings
