# 影视补丁工作台 v1.0.0 (CinePatch Workbench) — AI Agent Integration & Operations Guide

> **Audience**: Autonomous AI coding/media agents running on Windows or macOS alongside **影视补丁工作台 v1.0.0** (Python package `patch_hub`). Read this file completely before calling `patch-hub` REST/MCP tools or `huohu-account-ai`.

---

## 1. Unified v1.0.0 System Topology

```text
[AI Agent / Desktop App Window (--app)]
     │
     ├──► CinePatch Workbench v1.0.0 Single Engine (patch_hub/pipeline.py + REST :19880 + MCP stdio)
     │         ├── Single Python runtime (engine/runtime; auto-bootstraps PyTorch CUDA/CPU on fresh install)
     │         ├── Unified models/ (SAM 2.1 tiny/base-plus + MIT YuNet ONNX + Haar)
     │         ├── patch_hub/core/face_tracker.py   (in-process YuNet 5-pt & multi-singer tracking)
     │         ├── patch_hub/core/patch_advisor.py  (diagnose_shot + Tier 1→3 anti-rejection ladder)
     │         ├── patch_hub/core/beat_lock.py      (spectral-flux onset lock + 24→30fps pan-compensated)
     │         ├── patch_hub/core/compose_engine.py (UnifiedComposeEngine: V9 defringe + xiufu seam + mv_reface)
     │         ├── patch_hub/updater.py             (GitHub Releases / HTTPS manifest checker + SHA-256 verified upgrade)
     │         └── kdbx_pure.py                     (MIT/Apache-2.0 read-only in-memory KDBX 3.1/4.x)
     │
     └──► Huohu Multi-Account Browser (unmodified Firefox ESR + flow-ext.xpi v2.1.2)
               ├── Platforms: Flow, NanoBanana, Dreamina, Higgsfield, Colab H3, RunningHub, Muses, GPT
               ├── Primary Fast Path: Direct Keep-Alive HTTP 127.0.0.1:19774/api/v1/* (<5ms)
               ├── Native Helper Route: mozilla.cfg POST /transcode-h264 (zero WASM FFmpeg)
               └── Fallback / Remote: bam-mcp-server.cjs / Cloudflare Worker /mcp (with toggle & key rotation)
```

---

## 2. Launching & Mounting

### Zero-Bloat Desktop App Window
```bash
# Windows
影视补丁工作台.exe
# or CLI
启动工作台_Windows.cmd
# macOS
./启动工作台_macOS.command
# Direct CLI
python -B -X utf8 scripts/run_cli.py app --port 19880 --width 1460 --height 940
```

### MCP Server Configuration
```json
{
  "mcpServers": {
    "patch-hub": {
      "command": "<install_dir>\\启动工作台_Windows.cmd",
      "args": ["mcp"]
    },
    "huohu-account-ai": {
      "command": "node",
      "args": ["<install_dir>\\browser\\tools\\bam-mcp-server.cjs"]
    }
  }
}
```
> Security: Never hardcode, print, or pass secrets/tokens/passwords via CLI args. Local HTTP write APIs enforce `Host` validation and `X-PatchHub-Token` CSRF protection.

---

## 3. REST & MCP Endpoints (v1.0.0)

- `GET /api/health` — Fast readiness probe (`{"ok": true, "version": "1.0.0", "architecture": "unified-single-engine"}`).
- `GET /api/doctor` — Full environment check + safe `engine_summary` (never exposes tokens or passwords).
- `GET /api/compliance` — Read-only machine-verifiable license/SBOM/model-hash audit.
- `GET /api/update/check` / `GET /api/update/status` / `POST /api/update/{config,skip,download,apply}` — User-controlled remote update checker & SHA-256 verified in-place upgrader.
- `POST /api/jobs/diagnose` — Smart pre-flight diagnosis (`ShotDiagnosis`).
- `POST /api/jobs/{job_id}/check-patches` — Pre-compose patch frame integrity guard (`PatchFrameAuditReport`).

### 7 Core `patch-hub` MCP Tools
1. `hub_doctor`
2. `hub_create_and_prepare`
3. `hub_generate` (`copies=1` default, credit pre-check, Tier 1→3 escalation)
4. `hub_compose` (`UnifiedComposeEngine`: `auto` | `flowpatch_v9` | `xiufu` | `effect_only`)
5. `hub_confirm` (`generate` | `master` human gates)
6. `hub_verify` (`verify_v9` / `xiufu_qc` / `effect_qc`)
7. `hub_jobs`

---

## 4. Non-Negotiable Production Rules

1. **Co-located Directory Layout & Single 10-bit Deliverable**:
   - Final composited output: `<source_master_dir>/ZB_YYYYMMDD_<shot_label>_V01.mp4` (`V02`, `V03`...).
   - Generated & repaired patches: `<source_master_dir>/补丁/ZB_YYYYMMDD_<shot_label>_补丁01_V01.mp4`.
   - Mandatory pre-compose frame guard (`auto_interpolate_patches=true`) with anti-noodle reliability-gated DIS optical flow.
   - Single `10-bit Main10 MP4` (`p010le`, `hvc1`, `bt709 tv`, `+faststart`, `aac 320k 48kHz stereo`, never `-shortest`). Minimum 4K; preserve native dimensions when `>= 4K`.
2. **Default Single Copy (`copies = 1`) & Anti-Rejection Ladder**:
   - Start with `copies = 1` + `Tier 1` (`clean_lead_blur` + clarity prompt + original audio lock); escalate to `Tier 2`/`Tier 3` only on failure or explicit need.
3. **Human-in-the-Loop Safety Boundary**:
   - On `paused_human_action` (browser offline, `loginFailed`, 2FA, CAPTCHA), stop immediately and ask the user to resolve it in the visible Firefox window. Never bypass anti-bot or auth gates.
