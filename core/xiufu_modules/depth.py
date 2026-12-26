"""Depth estimation (Depth-Anything-V2-Small locked Apache-2.0, on-demand).

Locked model:
  - Repo: `depth-anything/Depth-Anything-V2-Small-hf`
  - Revision: `5426e4f0f36572d16453bbda7a8389317b1bef99`
  - `model.safetensors` SHA-256: `3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70`
Base/Large/Giant (CC-BY-NC-4.0) are strictly forbidden.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import plat
from ._shim import subprocess

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
WEIGHT_SHA256 = "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"
LICENSE = "Apache-2.0"
PYTHON = "3.12.10"
ENV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "depth_env.txt")
_REQUIRED_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


class DepthError(Exception):
    pass


def _default_models_base() -> Path:
    try:
        from patch_hub.config import load_settings

        return load_settings().depth_model_dir
    except Exception:
        from patch_hub.bootstrap import PATCHHUB_ROOT

        return PATCHHUB_ROOT / "models" / "depth-anything-v2-small"


def home():
    if os.environ.get("XIUFU_DEPTH"):
        return os.environ["XIUFU_DEPTH"]
    if plat.IS_WIN:
        return os.path.join(plat.state_dir(), "gpu")
    return os.path.expanduser("~/.cache/xiufu_depth")


def hf_home():
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    if os.environ.get("HF_HOME"):
        return os.path.join(os.environ["HF_HOME"], "hub")
    return str(_default_models_base())


def model_dir():
    base = _default_models_base()
    # 1. Direct snapshot layout under PatchHub/models/depth-anything-v2-small/
    if all((base / f).is_file() for f in _REQUIRED_FILES):
        return str(base)
    # 2. HF snapshots/<REVISION> inside PatchHub/models/depth-anything-v2-small/
    snap = base / "snapshots" / REVISION
    if all((snap / f).is_file() for f in _REQUIRED_FILES):
        return str(snap)
    # 3. Explicit HF_HUB_CACHE layout
    hf_snap = Path(hf_home()) / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots" / REVISION
    if all((hf_snap / f).is_file() for f in _REQUIRED_FILES):
        return str(hf_snap)
    return str(base)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_weights_sha256(md: str | Path) -> bool:
    weights = Path(md) / "model.safetensors"
    if not weights.is_file():
        return False
    return _sha256_file(weights) == WEIGHT_SHA256


def _resident_python_ready() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


def status():
    if os.environ.get("XIUFU_DEPTH_RUNNER"):
        return {
            "可用": True,
            "status": "ready",
            "python": sys.executable,
            "模型": MODEL_ID,
            "快照": REVISION,
            "许可": LICENSE,
            "模型目录": model_dir(),
            "问题": None,
            "说明": f"测试：用 {os.environ['XIUFU_DEPTH_RUNNER']}",
        }

    if _resident_python_ready():
        py = sys.executable
    else:
        py = plat.venv_python(os.path.join(home(), "venv"))

    md = model_dir()
    have_files = all(os.path.exists(os.path.join(md, f)) for f in _REQUIRED_FILES)
    sha_ok = verify_weights_sha256(md) if have_files else False

    probs = []
    if not os.path.exists(py):
        probs.append(f"没有深度环境（{py}）")
    if not have_files:
        probs.append(
            f"未下载 {MODEL_ID} 快照 {REVISION[:8]}（按需下载，enable_depth=False 时不影响离线运行）"
        )
    elif not sha_ok:
        probs.append(f"{MODEL_ID} model.safetensors SHA-256 校验未通过")

    state = "ready" if not probs else ("not_downloaded" if not have_files else "invalid")
    return {
        "可用": not probs,
        "status": state,
        "python": py,
        "模型": MODEL_ID,
        "快照": REVISION,
        "sha256": WEIGHT_SHA256,
        "sha256_ok": sha_ok,
        "许可": LICENSE,
        "模型目录": md,
        "问题": "；".join(probs) or None,
        "说明": "只认 Depth-Anything-V2-Small（Apache-2.0）；Base/Large/Giant 是 CC-BY-NC，软件里锁死不用",
    }


def ensure_model(allow_download: bool = False, say=print) -> dict:
    """Verify locked Depth-Anything-V2-Small snapshot, optionally fetching via huggingface_hub."""
    st = status()
    if st["可用"]:
        return st
    md = Path(model_dir())
    have_files = all((md / f).is_file() for f in _REQUIRED_FILES)
    if have_files and not st.get("sha256_ok"):
        raise DepthError(
            f"Depth-Anything-V2-Small SHA-256 mismatch at {md}; expected {WEIGHT_SHA256}"
        )
    if not allow_download:
        raise DepthError(
            f"Depth-Anything-V2-Small not cached at {md}. Enable download or cache locked revision {REVISION}."
        )
    target_dir = _default_models_base()
    target_dir.mkdir(parents=True, exist_ok=True)
    say(f"Downloading locked {MODEL_ID}@{REVISION[:8]} into {target_dir}")
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            MODEL_ID,
            revision=REVISION,
            local_dir=str(target_dir),
            allow_patterns=list(_REQUIRED_FILES),
        )
    except Exception as exc:
        raise DepthError(
            f"Failed to download {MODEL_ID}@{REVISION[:8]}: {exc}"
        ) from exc
    st = status()
    if not st["可用"]:
        raise DepthError(st["问题"] or "Depth-Anything-V2-Small verification failed")
    return st


def setup(say=print, allow_download: bool = True):
    return ensure_model(allow_download=allow_download, say=say)


def cache_key(orig, a, b, matrix):
    st = os.stat(orig)
    s = json.dumps(
        [os.path.abspath(orig), st.st_size, int(st.st_mtime), a, b, matrix, REVISION, "v1"]
    )
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def infer(
    frames_u8,
    W,
    H,
    N,
    out,
    jdir,
    progress=None,
    say=print,
    batch=8,
    haar=None,
    haar_out=None,
    do_depth=True,
    allow_download=False,
):
    st = status()
    if do_depth and not st["可用"]:
        if allow_download:
            st = ensure_model(allow_download=True, say=say)
        else:
            raise DepthError(st["问题"])
    if not os.path.exists(st["python"]):
        raise DepthError(st["问题"])

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    os.makedirs(jdir, exist_ok=True)
    jf = os.path.join(jdir, "depth_job.json")
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(
            {
                "深度": do_depth,
                "模型目录": st["模型目录"],
                "权重sha256": WEIGHT_SHA256,
                "宽": W,
                "高": H,
                "帧数": N,
                "批": batch,
                "输出": out,
                "haar": haar,
                "haar输出": haar_out,
            },
            f,
            ensure_ascii=False,
        )
    runner = os.environ.get("XIUFU_DEPTH_RUNNER") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "depth_runner.py"
    )
    say(
        (f"深度：{MODEL_ID}（{LICENSE}），" if do_depth else "")
        + ("Haar 人头，" if haar else "")
        + f"{N} 帧 {W}×{H}"
    )
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    py_flags = ["-B", "-X", "utf8"] if st["python"] == sys.executable else ["-I"]
    p = subprocess.Popen(
        [st["python"], *py_flags, runner, jf],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=False,
        bufsize=0,
        env=env,
    )
    import threading

    tail, shape = [], [None]

    def reader():
        for raw in p.stdout:
            line = raw.decode("utf-8", "replace").rstrip()
            if line.startswith("@progress "):
                q = json.loads(line[10:])
                if progress:
                    progress(q["done"], q["total"])
            elif line.startswith("@shape "):
                shape[0] = json.loads(line[7:])
            elif line.strip():
                tail.append(line)
                del tail[:-30]

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    k = 0
    try:
        for im in frames_u8:
            if k >= N:
                break
            p.stdin.write(np.ascontiguousarray(im, np.uint8).tobytes())
            k += 1
        p.stdin.close()
    except BrokenPipeError:
        pass
    p.wait()
    t.join()
    if p.returncode or (do_depth and shape[0] is None):
        raise DepthError("深度推理出错：\n" + "\n".join(tail[-15:]))
    if k != N:
        raise DepthError(f"只送了 {k} 帧，要 {N} 帧")
    return out


def _cubic_matrix(n_in, n_out):
    f = np.float32
    A, one = f(-0.75), f(1)
    scale = np.float64(f(n_in / n_out))
    M = np.zeros((n_out, n_in), np.float64)
    for i in range(n_out):
        real = f(scale * (i + 0.5) - 0.5)
        i0 = int(np.floor(real))
        t = f(real - f(i0))
        x1, x2, x3 = t + one, one - t, f(2) - t
        w = (
            ((A * x1 - f(5) * A) * x1 + f(8) * A) * x1 - f(4) * A,
            ((A + f(2)) * t - (A + f(3))) * t * t + one,
            ((A + f(2)) * x2 - (A + f(3))) * x2 * x2 + one,
            ((A * x3 - f(5) * A) * x3 + f(8) * A) * x3 - f(4) * A,
        )
        for k in range(4):
            M[i, min(max(i0 - 1 + k, 0), n_in - 1)] += w[k]
    return M


class Upsampler:
    def __init__(self, h, w, H, W):
        self.Wy = _cubic_matrix(h, H).astype(np.float32)
        self.WxT = _cubic_matrix(w, W).T.astype(np.float32).copy()

    def __call__(self, d):
        return (self.Wy @ np.asarray(d, np.float32)) @ self.WxT
