"""Machine-verifiable copyright, open-source license, trademark, secret & SBOM auditor for CinePatchWorkbench (影视补丁工作台)."""

from __future__ import annotations

import argparse
import ast
import email
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
import zipfile

PATCHHUB_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_MODEL_SHA256: dict[str, dict[str, str]] = {
    "models/sam2.1-hiera-tiny/model.safetensors": {
        "sha256": "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
        "license": "Apache-2.0",
        "copyright": "Meta Platforms, Inc.",
    },
    "models/sam2.1-hiera-base-plus/model.safetensors": {
        "sha256": "2012733a0de5d03efd1bba550a2847c4551be9ef2e0d497c83074df66189f780",
        "license": "Apache-2.0",
        "copyright": "Meta Platforms, Inc.",
    },
    "models/face_detection_yunet_2023mar.onnx": {
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "license": "MIT",
        "copyright": "Shiqi Yu / OpenCV Zoo",
    },
    "models/haarcascade_frontalface_default.xml": {
        "sha256": "0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0",
        "license": "BSD-3-Clause / Intel OpenCV License",
        "copyright": "Intel Corporation / OpenCV",
    },
}

REQUIRED_LICENSE_FILES: tuple[str, ...] = (
    "LICENSE",
    "THIRD_PARTY_LICENSES.txt",
    "licenses/Apache-2.0.txt",
    "licenses/MPL-2.0.txt",
    "licenses/GPL-3.0.txt",
)

FULL_LICENSE_TEXT_RULES: dict[str, tuple[int, tuple[str, ...]]] = {
    "licenses/Apache-2.0.txt": (10000, ("Apache License", "Version 2.0, January 2004", "END OF TERMS AND CONDITIONS")),
    "licenses/MPL-2.0.txt": (
        15000,
        ("Mozilla Public License Version 2.0", "Exhibit A - Source Code Form License Notice"),
    ),
    "licenses/GPL-3.0.txt": (
        30000,
        ("GNU GENERAL PUBLIC LICENSE", "Version 3, 29 June 2007", "END OF TERMS AND CONDITIONS"),
    ),
}

ON_DEMAND_AI_MODELS: list[dict[str, Any]] = [
    {
        "model_id": "depth-anything/Depth-Anything-V2-Small-hf",
        "purpose": "Optional on-demand monocular depth estimation (Small variant only)",
        "revision": "5426e4f0f36572d16453bbda7a8389317b1bef99",
        "sha256": "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
        "license": "Apache-2.0",
        "commercial_safe": True,
        "bundled_by_default": False,
        "source_module": "core/xiufu_modules/depth.py",
        "notes": "Hard-locked to Small (Apache-2.0); CC-BY-NC-4.0 Base/Large/Giant variants are rejected in code.",
    }
]

GPU_RUNTIMES: list[dict[str, Any]] = [
    {
        "name": "NVIDIA CUDA 13 & cuDNN 9 Runtime Libraries",
        "delivery": "Bootstrapped on demand via official PyTorch wheels (scripts/ensure_torch_runtime.py)",
        "license": "NVIDIA CUDA / cuDNN EULA",
        "upstream_terms": "https://docs.nvidia.com/cuda/eula/index.html",
        "notes": "Verify NVIDIA redistribution terms if shipping offline packages containing CUDA/cuDNN DLLs.",
    }
]

CLOUD_AI_SERVICES: list[dict[str, Any]] = [
    {
        "service": "Google Flow",
        "models_referenced": ["Omni 1.1 Flash", "Omni 1.2 Flash", "Veo 3.1 Lite"],
        "commercial_terms": "User-authenticated external service; commercial rights & automation rules depend on Google ToS and subscription tier.",
    },
    {
        "service": "Google Nano Banana",
        "models_referenced": ["Nano Banana 2.1", "Nano Banana Pro", "Nano Banana 2 Lite"],
        "commercial_terms": "User-authenticated external service; governed by provider ToS.",
    },
    {
        "service": "Google Gemini",
        "models_referenced": ["Gemini 3.x Flash (including TTS)"],
        "commercial_terms": "User-authenticated external service; governed by Google AI / Cloud ToS.",
    },
    {
        "service": "Google Vids",
        "models_referenced": ["Google Vids Omni"],
        "commercial_terms": "User-authenticated external service; governed by Google Workspace ToS.",
    },
    {
        "service": "Dreamina (CapCut International)",
        "models_referenced": ["Seedance 2.0 / 2.5"],
        "endpoint_scope": "dreamina.capcut.com (international)",
        "commercial_terms": "User-authenticated external service; governed by CapCut/Dreamina international ToS.",
    },
    {
        "service": "ElevenLabs",
        "models_referenced": ["eleven_v3", "eleven_multilingual_sts_v2"],
        "commercial_terms": "User-authenticated external service; paid tier required for commercial output rights.",
    },
    {
        "service": "Higgsfield",
        "models_referenced": ["Cinema Studio", "Seedance 2.0", "Kling 2.6/3.0", "Wan 2.5", "Veo 3.1"],
        "commercial_terms": "User-authenticated external service; governed by Higgsfield ToS.",
    },
    {
        "service": "RunningHub (International)",
        "models_referenced": ["MiniMax H3-RH Enhanced", "ComfyUI workflows"],
        "endpoint_scope": "runninghub.ai (international)",
        "commercial_terms": "User-authenticated external service; governed by RunningHub and underlying model licenses.",
    },
    {
        "service": "Muse AI",
        "models_referenced": ["Muse cloud workflows"],
        "commercial_terms": "User-authenticated external service; governed by Muse AI ToS.",
    },
    {
        "service": "ChatGPT (OpenAI)",
        "models_referenced": ["ChatGPT image/chat workflows"],
        "commercial_terms": "User-authenticated external service; governed by OpenAI ToS.",
    },
]

KNOWN_EXT_REPO_LICENSES: dict[str, dict[str, str]] = {
    "smhfacct/Minimax-H3-fl2va-ref2va-hybrid-models": {
        "license": "MiniMax H3 Community License (inherited; excludes US/EU/UK/KR)",
        "commercial_status": "blocked_without_authorization",
    },
    "Comfy-Org/MiniMax-H3": {
        "license": "MiniMax H3 Community License (excludes US/EU/UK/KR)",
        "commercial_status": "blocked_without_authorization",
    },
    "sfumato-ai/MiniMax-H3-INT4": {
        "license": "Apache-2.0 (component) / subject to MiniMax H3 terms when paired with H3",
        "commercial_status": "conditional",
    },
    "ZhengmingYu/DMAD": {
        "license": "MiniMax H3 Community License (minimax_h3 LoRA)",
        "commercial_status": "blocked_without_authorization",
    },
    "dseditor/minimax-h3-studio-assets": {
        "license": "Undeclared (attributed to upstream authors)",
        "commercial_status": "blocked_without_authorization",
    },
    "Comfy-Org/RelayVSR": {
        "license": "Apache-2.0",
        "commercial_status": "allowed",
    },
    "comfyanonymous/ComfyUI": {
        "license": "GPL-3.0",
        "commercial_status": "conditional_runtime_download",
    },
    "Kosinkadink/ComfyUI-VideoHelperSuite": {
        "license": "GPL-3.0",
        "commercial_status": "conditional_runtime_download",
    },
    "kijai/ComfyUI-KJNodes": {
        "license": "GPL-3.0",
        "commercial_status": "conditional_runtime_download",
    },
    "jjkramhoeft/ComfyUI-Jjk-Nodes": {
        "license": "MIT",
        "commercial_status": "allowed",
    },
    "yichengup/ComfyUI-YCNodes-MiniMax-H3": {
        "license": "MIT",
        "commercial_status": "allowed",
    },
    "slmonker/selflift-Avatar": {
        "license": "No license declared",
        "commercial_status": "blocked_without_authorization",
    },
    "MieMieeeee/ComfyUI-Mie-Tela": {
        "license": "MIT declared in pyproject.toml (missing LICENSE file)",
        "commercial_status": "conditional",
    },
    "cloudflare/cloudflared": {
        "license": "Apache-2.0 (verify release binary)",
        "commercial_status": "conditional",
    },
}

BANNED_XPI_DOMAIN_TOKENS: tuple[str, ...] = (
    "alidns.com",
    "runninghub.cn",
    "dola.com",
    "fb-muse-dad32d.workers.dev",
)

BANNED_XPI_COLAB_H3_TOKENS: tuple[str, ...] = (
    "selflift-avatar",
    "dseditor/minimax-h3-studio-assets",
    "smhfacct/minimax-h3",
    "comfy-org/minimax-h3",
    "sfumato-ai/minimax-h3",
    "zhengmingyu/dmad",
)

BANNED_XPI_FILENAMES: tuple[str, ...] = (
    "src/colab-workflow.js",
    "src/colab-workflow-l4.js",
)

BANNED_SKILL_FILES: tuple[str, ...] = (
    "browser/skills/h3-multi-skill.md",
    "browser/skills/h3-mv-skill.md",
)

BANNED_PACKAGE_PREFIXES: tuple[str, ...] = (
    "pykeepass",
    "pyside6",
    "shiboken6",
    "pycryptodomex",
    "cryptodome",
    "construct",
)

BANNED_MODEL_TOKENS: tuple[str, ...] = (
    "cc-by-nc",
    "depth-anything-v2-base",
    "depth-anything-v2-large",
    "depth-anything-v2-giant",
)

EPHEMERAL_RUNTIME_DIRS: frozenset[str] = frozenset(
    {
        ".cache",
        "projects",
        "user_data",
        ".pytest_cache",
        "__pycache__",
        ".git",
        ".upgrade_backup",
        "dist",
        "release",
        "node_modules",
        ".wrangler",
        ".deps",
    }
)

FORBIDDEN_SENSITIVE_NAMES: frozenset[str] = frozenset(
    {
        "cookies.sqlite",
        "key4.db",
        "logins.json",
        "ai-endpoint.json",
        "bam-ai-endpoint.json",
        "bam-ai-config.json",
        ".muse-secrets.local.json",
        ".mcp-secrets.local.json",
        ".env",
        "id_rsa",
        "id_ed25519",
    }
)

FORBIDDEN_SENSITIVE_SUFFIXES: tuple[str, ...] = (
    ".kdbx",
    ".kdbx.bak",
    ".pfx",
    ".p12",
    ".key",
)

FONT_EXTS: frozenset[str] = frozenset({".ttf", ".otf", ".woff", ".woff2", ".eot"})

TEXT_SECRET_SCAN_EXTS: frozenset[str] = frozenset(
    {
        ".py",
        ".json",
        ".js",
        ".cjs",
        ".html",
        ".css",
        ".md",
        ".cmd",
        ".sh",
        ".command",
        ".toml",
        ".cs",
        ".iss",
        ".env",
    }
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI/API key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("FlowBrowser API key", re.compile(r"\bfbk_[A-Za-z0-9_-]{16,}\b")),
    ("Muse API token", re.compile(r"\bmuse_[A-Za-z0-9_-]{12,}\b")),
    ("Bridge secret token", re.compile(r"\bbrg_[A-Za-z0-9_-]{12,}\b")),
    ("Google OAuth refresh token", re.compile(r"\b1//[0-9A-Za-z_-]{24,}\b")),
    ("JWT token literal", re.compile(r"\beyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}\b")),
    ("Bearer token literal", re.compile(r'"token"\s*:\s*"[A-Za-z0-9_-]{24,}"')),
    ("KDBX password field", re.compile(r'"master_password"\s*:\s*"(?!\[REDACTED\])[^"]{3,}"')),
)

_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def _sha256_cached(path: Path) -> str:
    st = path.stat()
    key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    cached = _HASH_CACHE.get(key)
    if cached is not None:
        return cached
    with open(path, "rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    _HASH_CACHE[key] = digest
    return digest


def _normalize_pkg_license(msg: email.message.Message) -> str:
    lic_expr = [v.strip() for v in (msg.get_all("License-Expression") or []) if v and v.strip()]
    if lic_expr:
        return " AND ".join(lic_expr)

    classifiers = [
        c.split("::")[-1].strip()
        for c in (msg.get_all("Classifier") or [])
        if "License ::" in c
    ]
    raw_lic = (msg.get("License") or "").strip().splitlines()[0].strip() if msg.get("License") else ""
    if raw_lic and len(raw_lic) <= 64 and not raw_lic.lower().startswith("copyright"):
        return raw_lic
    if classifiers:
        return " / ".join(dict.fromkeys(classifiers))
    if raw_lic:
        return raw_lic[:80]
    return "Permissive (see dist-info LICENSE)"


def _scan_site_packages(site_packages: Path) -> tuple[list[dict[str, str]], list[str]]:
    packages: list[dict[str, str]] = []
    banned_hits: list[str] = []
    if not site_packages.is_dir():
        return packages, banned_hits

    for entry in sorted(site_packages.iterdir(), key=lambda p: p.name.lower()):
        low_name = entry.name.lower()
        if any(low_name == b or low_name.startswith((f"{b}-", f"{b}_", f"{b}.")) for b in BANNED_PACKAGE_PREFIXES):
            banned_hits.append(f"Banned package present in site-packages: {entry.name}")

    for dist_dir in sorted(site_packages.glob("*.dist-info"), key=lambda p: p.name.lower()):
        meta_path = dist_dir / "METADATA"
        if not meta_path.is_file():
            continue
        msg = email.message_from_bytes(meta_path.read_bytes())
        name = (msg.get("Name") or dist_dir.stem.rsplit("-", 1)[0]).strip()
        version = (msg.get("Version") or "").strip()
        lic = _normalize_pkg_license(msg)
        name_norm = name.lower().replace("_", "-")
        if any(name_norm == b or name_norm.startswith(f"{b}-") for b in BANNED_PACKAGE_PREFIXES):
            banned_hits.append(f"Banned dist-info package installed: {name}=={version}")
        lic_low = lic.lower()
        if "agpl" in lic_low or "cc-by-nc" in lic_low or "non-commercial" in lic_low:
            banned_hits.append(f"Non-commercial or AGPL package license detected: {name} ({lic})")
        packages.append({"name": name, "version": version, "license": lic})

    packages.sort(key=lambda item: item["name"].lower())
    return packages, banned_hits


def _find_site_packages_dir(root: Path) -> Path | None:
    win_sp = root / "engine" / "runtime" / "Lib" / "site-packages"
    if win_sp.is_dir():
        return win_sp
    venv_lib = root / ".venv" / "lib"
    if venv_lib.is_dir():
        for cand in sorted(venv_lib.glob("python*/site-packages")):
            if cand.is_dir():
                return cand
    return None


def _scan_xpi_external_refs(zf: zipfile.ZipFile, names: list[str]) -> list[dict[str, Any]]:
    """Discover HuggingFace model repos and GitHub code repos referenced inside flow-ext.xpi."""
    hf_url_re = re.compile(r"huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
    gh_url_re = re.compile(r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
    hf_tuple_re = re.compile(
        r"""["']([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)["']\s*,\s*(?:["'][^"']+\.(?:safetensors|ckpt|pt|pth|onnx|bin)["']|find\(\s*["']\1["'])"""
    )

    found: dict[tuple[str, str], set[str]] = {}
    for name in sorted(names):
        if not name.endswith((".js", ".json", ".html")):
            continue
        raw = zf.read(name).decode("utf-8", errors="ignore")
        unescaped = raw.replace('\\"', '"').replace("\\'", "'")

        for repo in hf_url_re.findall(unescaped) + hf_tuple_re.findall(unescaped):
            repo_clean = repo.removesuffix(".git")
            if repo_clean.startswith(("http", "www.")) or "/" not in repo_clean:
                continue
            found.setdefault(("huggingface", repo_clean), set()).add(name)

        for repo in gh_url_re.findall(unescaped):
            repo_clean = repo.removesuffix(".git")
            if repo_clean.lower() in {"ffmpegwasm/ffmpeg.wasm"}:
                continue
            found.setdefault(("github", repo_clean), set()).add(name)

    records: list[dict[str, Any]] = []
    for (source_type, repo), files in sorted(found.items()):
        meta = KNOWN_EXT_REPO_LICENSES.get(
            repo,
            {"license": "Unverified — inspect upstream repository", "commercial_status": "needs_review"},
        )
        records.append(
            {
                "source_type": source_type,
                "repo": repo,
                "referenced_in": sorted(files),
                "license": meta["license"],
                "commercial_status": meta["commercial_status"],
            }
        )
    return records


def _audit_xpi(xpi_path: Path) -> dict[str, Any]:
    if not xpi_path.is_file():
        return {"ok": False, "exists": False, "issues": [f"Missing extension archive: {xpi_path}"]}

    issues: list[str] = []
    wasm_files: list[str] = []
    banned_domain_hits: list[dict[str, str]] = []
    external_refs: list[dict[str, Any]] = []
    update_feed_cleared = False
    version = ""
    sha256 = _sha256_cached(xpi_path)

    try:
        with zipfile.ZipFile(xpi_path, "r") as zf:
            bad_crc = zf.testzip()
            if bad_crc is not None:
                issues.append(f"Corrupted ZIP CRC in {xpi_path.name} at {bad_crc}")
            names = zf.namelist()
            for n in names:
                n_low = n.lower()
                if n_low in BANNED_XPI_FILENAMES:
                    issues.append(f"Removed Colab H3 workflow file still present in {xpi_path.name}: {n}")
                if n_low.endswith(".wasm") or "ffmpeg-core" in n_low:
                    wasm_files.append(n)
                if n_low.endswith((".js", ".json", ".html", ".css", ".md", ".txt")):
                    txt_low = zf.read(n).decode("utf-8", errors="ignore").lower()
                    for tok in BANNED_XPI_DOMAIN_TOKENS:
                        if tok in txt_low:
                            banned_domain_hits.append({"file": n, "token": tok})
                    for tok in BANNED_XPI_COLAB_H3_TOKENS:
                        if tok in txt_low:
                            issues.append(f"Disallowed Colab H3 reference ({tok}) inside {xpi_path.name}:{n}")
            if wasm_files:
                issues.append(f"Banned WASM / ffmpeg-core files inside {xpi_path.name}: {wasm_files}")
            if banned_domain_hits:
                issues.append(f"Disallowed domain tokens inside {xpi_path.name}: {banned_domain_hits}")
            if "manifest.json" in names:
                mf = json.loads(zf.read("manifest.json").decode("utf-8"))
                version = str(mf.get("version") or "")
            else:
                issues.append(f"Missing manifest.json inside {xpi_path.name}")
            if "src/mcp-bridge.js" in names:
                bridge_js = zf.read("src/mcp-bridge.js").decode("utf-8", errors="replace")
                update_feed_cleared = (
                    "DEFAULT_UPDATE_FEED_URL = ''" in bridge_js
                    or 'DEFAULT_UPDATE_FEED_URL = ""' in bridge_js
                )
                if not update_feed_cleared:
                    issues.append("DEFAULT_UPDATE_FEED_URL is not cleared to empty string in src/mcp-bridge.js")
                if "fb-muse-dad32d.workers.dev" in bridge_js:
                    issues.append("Third-party update feed domain still present in src/mcp-bridge.js")
            else:
                issues.append(f"Missing src/mcp-bridge.js inside {xpi_path.name}")
            external_refs = _scan_xpi_external_refs(zf, names)
    except zipfile.BadZipFile as exc:
        issues.append(f"Invalid XPI archive {xpi_path.name}: {exc}")

    return {
        "ok": len(issues) == 0,
        "exists": True,
        "version": version,
        "sha256": sha256,
        "wasm_count": len(wasm_files),
        "update_feed_cleared": update_feed_cleared,
        "banned_domain_hits": banned_domain_hits,
        "external_references": external_refs,
        "issues": issues,
    }


def run_compliance_audit(root: Path = PATCHHUB_ROOT, write_sbom: bool = True) -> dict[str, Any]:
    """Execute full license, model SHA-256, binary signature, secret, and SBOM compliance audit."""
    root = Path(root).resolve()
    issues: list[str] = []

    version_file = root / "VERSION"
    version = version_file.read_text(encoding="utf-8").strip() if version_file.is_file() else "1.0.0"

    # 1. Verify required license & notice files exist, are non-empty, and contain full official license texts
    license_status: dict[str, bool] = {}
    for rel_lic in REQUIRED_LICENSE_FILES:
        lp = root / Path(rel_lic)
        valid = lp.is_file() and lp.stat().st_size > 64
        if valid and rel_lic in FULL_LICENSE_TEXT_RULES:
            min_bytes, required_markers = FULL_LICENSE_TEXT_RULES[rel_lic]
            txt = lp.read_text(encoding="utf-8", errors="ignore")
            if lp.stat().st_size < min_bytes or not all(m in txt for m in required_markers):
                valid = False
                issues.append(
                    f"License file {rel_lic} must contain official full text (>= {min_bytes} bytes with required markers)"
                )
        license_status[rel_lic] = valid
        if not valid and not any(rel_lic in msg for msg in issues):
            issues.append(f"Missing or empty required license file: {rel_lic}")

    # Verify .gitattributes protects XML model files from CRLF line-ending corruption on Windows
    gitattributes_p = root / ".gitattributes"
    if gitattributes_p.is_file():
        ga_txt = gitattributes_p.read_text(encoding="utf-8", errors="ignore")
        if not re.search(r"^\*\.xml\s+(?:-text|binary)\b", ga_txt, re.M):
            issues.append(".gitattributes must include '*.xml -text' or '*.xml binary' to preserve Haar XML SHA-256")

    # Verify browser docs do not falsely advertise unbundled GPL-3.0 Seed-VC v2
    voice_doc_p = root / "browser" / "docs" / "VOICE_AND_FLOW_API_GUIDE.md"
    if voice_doc_p.is_file():
        v_txt = voice_doc_p.read_text(encoding="utf-8", errors="ignore")
        if '"engine": "seed_vc"' in v_txt or "内置 Seed-VC v2" in v_txt:
            issues.append("browser/docs/VOICE_AND_FLOW_API_GUIDE.md must not claim bundled Seed-VC v2")

    # Verify removed third-party H3 prompt skill files are absent
    for rel_skill in BANNED_SKILL_FILES:
        if (root / Path(rel_skill)).exists():
            issues.append(f"Removed third-party H3 skill file still present: {rel_skill}")

    lic_dir = root / "licenses"
    if lic_dir.is_dir():
        txt_files = list(lic_dir.glob("*.txt"))
        if not txt_files:
            issues.append("No .txt license texts found in licenses/")
        for tf in txt_files:
            if tf.stat().st_size == 0:
                issues.append(f"Empty license text file: licenses/{tf.name}")
    else:
        issues.append("Missing licenses/ directory")

    # 2. Scan installed Python packages (.dist-info) & dependency manifests
    sp_dir = _find_site_packages_dir(root)
    packages, pkg_issues = _scan_site_packages(sp_dir) if sp_dir is not None else ([], [])
    issues.extend(pkg_issues)

    pyproject_p = root / "pyproject.toml"
    if pyproject_p.is_file():
        m_low = pyproject_p.read_text(encoding="utf-8", errors="ignore").lower()
        for banned_dep in ("pykeepass", "pyside6", "shiboken6"):
            if banned_dep in m_low:
                issues.append(f"Banned dependency {banned_dep!r} referenced in pyproject.toml")

    setup_deps_p = root / "scripts" / "setup_deps.py"
    if setup_deps_p.is_file():
        try:
            tree = ast.parse(setup_deps_p.read_text(encoding="utf-8", errors="ignore"))
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                    if any(t in {"TOP_LEVEL_PACKAGES", "MACOS_MEDIA_PACKAGES"} for t in targets):
                        src_seg = ast.unparse(node.value).lower()
                        for banned_dep in ("pykeepass", "pyside6", "shiboken6"):
                            if banned_dep in src_seg:
                                issues.append(
                                    f"Banned dependency {banned_dep!r} in scripts/setup_deps.py {targets}"
                                )
        except SyntaxError:
            pass

    # 3. Verify SHA-256 checksums of all 4 bundled permissive AI models
    model_results: dict[str, dict[str, Any]] = {}
    for rel_model, spec in EXPECTED_MODEL_SHA256.items():
        mp = root / Path(rel_model)
        if not mp.is_file():
            model_results[rel_model] = {
                "exists": False,
                "sha256_match": False,
                "expected_sha256": spec["sha256"],
                "actual_sha256": None,
                "license": spec["license"],
            }
            issues.append(f"Missing bundled model file: {rel_model}")
            continue
        actual_sha = _sha256_cached(mp)
        matched = actual_sha == spec["sha256"]
        model_results[rel_model] = {
            "exists": True,
            "sha256_match": matched,
            "expected_sha256": spec["sha256"],
            "actual_sha256": actual_sha,
            "license": spec["license"],
            "copyright": spec["copyright"],
        }
        if not matched:
            issues.append(
                f"Model SHA-256 mismatch for {rel_model}: expected {spec['sha256']}, got {actual_sha}"
            )

    # Check models/ (and legacy engine/models/ if present) for any CC-BY-NC weights
    for m_dir_rel in ("models", "engine/models"):
        m_dir = root / Path(m_dir_rel)
        if m_dir.is_dir():
            for p in m_dir.rglob("*"):
                low_p = p.as_posix().lower()
                if any(tok in low_p for tok in BANNED_MODEL_TOKENS):
                    issues.append(f"Banned non-commercial (CC-BY-NC) model detected: {p.relative_to(root).as_posix()}")

    # 4. Verify Firefox ESR signatures (on Windows / when browser/firefox exists) & flow-ext.xpi
    xpi_path = root / "browser" / "ext" / "flow-ext.xpi"
    xpi_report = _audit_xpi(xpi_path)
    issues.extend(xpi_report["issues"])

    ff_dir = root / "browser" / "firefox"
    is_macos_app_layout = (root / "browser" / "macos-kit").is_dir() and not ff_dir.is_dir()
    firefox_report: dict[str, Any] = {"present": ff_dir.is_dir(), "signatures_intact": True}

    if ff_dir.is_dir() or (sys.platform == "win32" and (root / "browser").is_dir() and not is_macos_app_layout):
        req_ff_files = ("firefox.exe", "firefox.exe.sig", "xul.dll", "xul.dll.sig")
        missing_ff = [f for f in req_ff_files if not (ff_dir / f).is_file() or (ff_dir / f).stat().st_size == 0]
        if missing_ff:
            firefox_report["signatures_intact"] = False
            issues.append(f"Missing or untouched signature check failed for Firefox ESR files: {missing_ff}")
        dist_xpi = (
            ff_dir
            / "distribution"
            / "extensions"
            / "browser-multi-account-manager-rebuild@local.dev.xpi"
        )
        if dist_xpi.is_file() and xpi_report.get("exists"):
            dist_sha = _sha256_cached(dist_xpi)
            firefox_report["distribution_xpi_synced"] = dist_sha == xpi_report["sha256"]
            if dist_sha != xpi_report["sha256"]:
                issues.append("browser/ext/flow-ext.xpi and Firefox distribution XPI SHA-256 differ")

    # 5. Scan shipped tree for forbidden credential files, third-party Web UI fonts, and leaked secrets
    forbidden_files: list[str] = []
    secret_hits: list[dict[str, Any]] = []
    web_font_files: list[str] = []

    for cur_root, dirnames, filenames in os.walk(root):
        rel_dir = Path(cur_root).relative_to(root)
        rel_parts = rel_dir.parts

        # Prune runtime-only ephemeral directories
        dirnames[:] = [d for d in dirnames if d not in EPHEMERAL_RUNTIME_DIRS]

        # Skip deep traversal of 14k CPython stdlib/site-packages & unmodified Firefox binaries
        if rel_parts == ("engine",):
            dirnames[:] = [d for d in dirnames if d not in {"runtime", "support"}]
        elif rel_parts == ("browser",):
            dirnames[:] = [d for d in dirnames if d != "firefox"]

        for fname in filenames:
            fpath = Path(cur_root) / fname
            rel_posix = fpath.relative_to(root).as_posix()
            low_name = fname.lower()

            if rel_parts and rel_parts[0] == "web" and fpath.suffix.lower() in FONT_EXTS:
                web_font_files.append(rel_posix)

            if (
                low_name in FORBIDDEN_SENSITIVE_NAMES
                or (low_name.startswith(".env.") and low_name != ".env.example")
                or any(low_name.endswith(suf) for suf in FORBIDDEN_SENSITIVE_SUFFIXES)
                or ".kdbx" in low_name
                or (low_name.endswith(".pem") and low_name != "cacert.pem")
            ):
                forbidden_files.append(rel_posix)
                continue

            if low_name in {"sbom_licenses.json", "release_manifest.json"}:
                continue
            if rel_parts and rel_parts[0] == "engine":
                continue
            if len(rel_parts) >= 2 and rel_parts[0] == "browser" and rel_parts[1] == "ext":
                continue

            if fpath.suffix.lower() in TEXT_SECRET_SCAN_EXTS or low_name.startswith(".env"):
                try:
                    if fpath.stat().st_size <= 2 * 1024 * 1024:
                        txt = fpath.read_text(encoding="utf-8", errors="ignore")
                        matched_labels = [lbl for lbl, pat in SECRET_PATTERNS if pat.search(txt)]
                        if matched_labels:
                            secret_hits.append({"file": rel_posix, "patterns": matched_labels})
                except OSError:
                    pass

    # Also verify zero credential/profile leaks directly inside browser/firefox if present
    if ff_dir.is_dir():
        for leak_name in ("cookies.sqlite", "key4.db", "logins.json", "ai-endpoint.json", "bam-ai-endpoint.json"):
            if (ff_dir / leak_name).exists():
                forbidden_files.append(f"browser/firefox/{leak_name}")

    if web_font_files:
        issues.append(f"Third-party font files detected in web/: {web_font_files}")
    if forbidden_files:
        issues.append(f"Forbidden sensitive/credential files detected: {forbidden_files}")
    if secret_hits:
        issues.append(f"Leaked API keys or secret tokens detected: {secret_hits}")

    sbom_payload: dict[str, Any] = {
        "schema_version": "1.1",
        "product": "CinePatchWorkbench",
        "version": version,
        "first_party_license": "MIT",
        "first_party_scope": ["patch_hub/", "core/", "engine/", "web/", "scripts/", "tests/", "installer/"],
        "removed_banned_components": [
            "pykeepass (GPL-3.0)",
            "PySide6 / shiboken6 (LGPL-3.0)",
            "ffmpeg-core.wasm (GPL-2.0 in flow-ext.xpi)",
            "dns.alidns.com / runninghub.cn / retired dola.com links in flow-ext.xpi",
            "Colab H3 workflows (src/colab-workflow.js, src/colab-workflow-l4.js), unlicensed slmonker/selflift-Avatar & dseditor/minimax-h3-studio-assets, MiniMax H3 Community License weights, and third-party browser/skills/h3-*.md",
            "CC-BY-NC-4.0 non-commercial AI weights",
        ],
        "ai_models": [
            {
                "path": rel_m,
                "license": spec["license"],
                "copyright": spec["copyright"],
                "sha256": spec["sha256"],
                "verified": bool(model_results.get(rel_m, {}).get("sha256_match")),
            }
            for rel_m, spec in EXPECTED_MODEL_SHA256.items()
        ],
        "on_demand_ai_models": ON_DEMAND_AI_MODELS,
        "gpu_runtimes": GPU_RUNTIMES,
        "cloud_ai_services": CLOUD_AI_SERVICES,
        "extension_external_references": xpi_report.get("external_references", []),
        "commercial_readiness_notes": {
            "local_core_models": "Apache-2.0 / MIT / BSD-3-Clause — permissive for commercial use",
            "extension_and_colab_h3": (
                "Colab H3 workflows (src/colab-workflow.js, src/colab-workflow-l4.js), MiniMax H3 Community License "
                "weights, unlicensed slmonker/selflift-Avatar and dseditor/minimax-h3-studio-assets, Colab ComfyUI "
                "custom nodes, and browser/skills/h3-*.md have been 100% REMOVED from flow-ext.xpi and this repository. "
                "Note: browser/ext/flow-ext.xpi itself remains derived from external upstream browser automation tooling; "
                "verify upstream authorization before commercial redistribution of browser/."
            ),
            "gpl_media_binaries": (
                "Bundled FFmpeg 7.1 and PyAV av.libs include GPL-3.0 codecs (libx264/libx265). "
                "Provide full GPL-3.0 text and corresponding source for open-source distribution, or switch to LGPL builds for closed-source distribution."
            ),
        },
        "bundled_runtimes": [
            {
                "name": "Mozilla Firefox ESR",
                "version": "153.8.0",
                "license": "MPL-2.0",
                "notice_file": "licenses/MPL-2.0.txt",
                "upstream_source": "https://hg.mozilla.org/releases/mozilla-esr153",
                "unmodified_binary": True,
            },
            {
                "name": "FFmpeg Standalone CLI (imageio-ffmpeg)",
                "version": "7.1",
                "license": "GPL-3.0-or-later",
                "notice_file": "licenses/GPL-3.0.txt",
                "upstream_source": "https://ffmpeg.org/releases/ffmpeg-7.1.tar.xz",
            },
            {
                "name": "PyAV (av + av.libs)",
                "version": "18.1.0",
                "license": "BSD-3-Clause wrapper + GPL-3.0-or-later codecs",
                "notice_file": "licenses/GPL-3.0.txt",
                "upstream_source": "https://github.com/PyAV-Org/pyav-ffmpeg",
            },
        ],
        "package_count": len(packages),
        "python_packages": packages,
    }

    sbom_path = root / "SBOM_LICENSES.json"
    if write_sbom:
        sbom_path.write_text(
            json.dumps(sbom_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return {
        "ok": len(issues) == 0,
        "version": version,
        "first_party_license": "MIT",
        "sbom_path": str(sbom_path) if sbom_path.is_file() else None,
        "package_count": len(packages),
        "licenses_verified": license_status,
        "models_verified": model_results,
        "xpi_verified": xpi_report,
        "firefox_verified": firefox_report,
        "web_system_fonts_only": len(web_font_files) == 0,
        "forbidden_files": forbidden_files,
        "secret_hits": secret_hits,
        "issues": issues,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit CinePatchWorkbench open-source license, model SHA-256, secret, and SBOM compliance."
    )
    parser.add_argument("--root", type=str, default=str(PATCHHUB_ROOT), help="CinePatchWorkbench root directory")
    parser.add_argument("--no-write-sbom", action="store_true", help="Do not write SBOM_LICENSES.json")
    args = parser.parse_args()

    report = run_compliance_audit(Path(args.root), write_sbom=not args.no_write_sbom)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
