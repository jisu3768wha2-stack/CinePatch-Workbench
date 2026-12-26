"""Cross-platform PatchHub CLI launcher.

Invokes `patch_hub.bootstrap.bootstrap()` first so embeddable Python runtimes
(such as FlowPatch's Windows Python 3.13 without `import site`) resolve
`PatchHub`, `.deps`, and `FlowPatch` modules deterministically.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys

# Ensure PatchHub root is on sys.path before importing patch_hub.bootstrap
_ROOT = Path(__file__).resolve().parent.parent
_ROOT_STR = str(_ROOT)
if _ROOT_STR not in sys.path:
    sys.path.insert(0, _ROOT_STR)

from patch_hub.bootstrap import bootstrap  # noqa: E402


def main() -> int:
    # Under Windows pythonw.exe (windowless GUI launch via PatchHub.exe), sys.stdout/sys.stderr are None.
    # Redirect them safely so uvicorn/logging never crash on .isatty().
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        try:
            cache_dir = _ROOT / ".cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            sys.stderr = open(cache_dir / "workbench.log", "a", encoding="utf-8")
        except OSError:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")
    # Keep stdout untouched for `mcp` stdio JSON-RPC framing.
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    os.environ.setdefault("PYTHONUTF8", "1")
    bootstrap()
    from patch_hub.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
