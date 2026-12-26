# PatchHub v2.0.0 — AI Agent Integration & Operations Guide

> **Audience**: Autonomous AI coding/media agents running on Windows or macOS alongside PatchHub v2.0.0. Read this file completely before calling `patch-hub` REST/MCP tools or `huohu-account-ai`.

---

## 1. Unified v2.0.0 System Topology

```text
[AI Agent / Desktop App Window (--app)]
     │
     ├──► PatchHub v2.0.0 Single Engine (patch_hub/pipeline.py + REST :19880 + MCP stdio)
     │         ├── Single Python runtime (engine/runtime, no .deps overlay)
     │         ├── Unified models/ (SAM 2.1 tiny/base-plus + MIT YuNet ONNX)
     │         ├── patch_hub/core/face_tracker.py   (in-process YuNet 5-pt & multi-singer tracking)
     │         ├── patch_hub/core/patch_advisor.py  (diagnose_shot + Tier 1→3 anti-rejection ladder)
     │         ├── patch_hub/core/beat_lock.py      (spectral-flux onset lock + 24→30fps pan-compensated)
     │         ├── patch_hub/core/compose_engine.py (UnifiedComposeEngine: V9 defringe + xiufu seam + mv_reface)
     │         └── kdbx_pure.py                     (MIT/Apache-2.0 read-only in-memory KDBX 3.1/4.x)
     │
     └──► Huohu Multi-Account Browser v2.0.0 (slimmed Firefox ESR + flow-ext.xpi v2.0.0)
               ├── Primary Fast Path: Direct Keep-Alive HTTP 127.0.0.1:19774/api/v1/* (<5ms)
               ├── Native Helper Route: mozilla.cfg POST /transcode-h264 (zero WASM FFmpeg)
               ├── Fallback / Remote: bam-mcp-server.cjs (Keep-Alive Agent) / Cloudflare Worker /mcp
```

---

## 2. Launching & Mounting

### Zero-Bloat Desktop App Window
```bash
# Windows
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
      "command": "F:\\一件套工具\\PatchHub\\启动工作台_Windows.cmd",
      "args": ["mcp"]
    },
    "huohu-account-ai": {
      "command": "node",
      "args": ["F:\\一件套工具\\PatchHub\\browser\\tools\\bam-mcp-server.cjs"]
    }
  }
}
```
> Security: Never hardcode, print, or pass secrets/tokens/passwords via CLI args. Local HTTP write APIs enforce `X-PatchHub-Token` when `PATCHHUB_REQUIRE_TOKEN=1` (automatically set by `app` and `serve`).

---

## 3. REST & MCP Endpoints (v2.0.0 Additions)

- `GET /api/health` — Fast non-blocking readiness probe (`{"ok": true, "version": "2.0.0", "architecture": "unified-single-engine"}`).
- `GET /api/doctor` — Full environment check + safe `engine_summary` (`single_runtime`, `models_unified`, `yunet_ready`, `sam2_ready`, `huohu_online`, `huohu_transport`, `extension_version`). Never exposes tokens or passwords.
- `POST /api/jobs/{job_id}/check-patches` — Run pre-compose patch frame integrity guard (`check_and_repair_patches`) returning `PatchFrameAuditReport` JSON (`total_patches`, `total_missing_frames`, `total_pts_gaps`, `total_frozen_jumps`, `total_interpolated_frames`, `repaired_any`, `warnings`, `items`).
- `POST /api/jobs/diagnose` — Smart pre-flight diagnosis returning `ShotDiagnosis` JSON:
  ```json
  {
    "master_path": "/path/to/shot.mp4",
    "roi": {"x": 0.25, "y": 0.15, "w": 0.5, "h": 0.6, "normalized": true},
    "prompt": "",
    "audio_source_path": null,
    "reference_image_path": null
  }
  ```
  Response includes: `fps_24_decimate`, `target_width/height/res_label`, `face_count`, `face_boxes`, `multi_singer_align`, `face_detector_backend`, `beat_lock_recommended`, `beat_strength`, `estimated_bpm`, `recommended_patch_mode`, `recommended_compose_engine`, `recommended_copies` (default `1`), `recommended_prompt`, `risk_flags`, and `escalation_ladder` (`Tier 1..3`).

### 7 Core `patch-hub` MCP Tools
1. `hub_doctor`
2. `hub_create_and_prepare`
3. `hub_generate` (`copies=1` default, credit pre-check, Tier 1→3 escalation on rejection)
4. `hub_compose` (`UnifiedComposeEngine`: `auto` | `flowpatch_v9` | `xiufu` | `effect_only`)
5. `hub_confirm` (`generate` | `master` human gates)
6. `hub_verify` (`verify_v9` / `xiufu_qc` / `effect_qc`)
7. `hub_jobs`

---

## 4. Non-Negotiable Production Rules

1. **Co-located Directory Layout & Single 10-bit Deliverable**:
   - Store **final composited output** directly in `<source_master_dir>/ZB_YYYYMMDD_<shot_label>_V01.mp4` (increment `V02`, `V03`).
   - Store **generated patches (and repaired interpolated patches)** inside `<source_master_dir>/补丁/ZB_YYYYMMDD_<shot_label>_补丁01_V01.mp4` (never scatter loose patch files in the source root). Default flags: `colocate_output=true`, `auto_interpolate_patches=true`, `patch_subdir_name="补丁"`.
   - **Mandatory Pre-Compose Patch Frame Guard**: Before compositing, inspect every patch via PyAV for missing/truncated frames, `PTS` gaps, and frozen jumps (`POST /api/jobs/{job_id}/check-patches` or automatic inside `ComposeEngineRunner.compose()`), repairing defects with bidirectional DIS optical-flow interpolation while keeping healthy patches untouched.
   - Emit **1 single high-bitrate 10-bit Main10 MP4**: `hevc_nvenc -preset p7 -tune hq -rc constqp -qp 11 -pix_fmt p010le -tag:v hvc1 -movflags +faststart` (fallback `hevc_videotoolbox` / `libx265`), `aac 320k 48kHz stereo`. Never use `-shortest`.
   - Resolution: **minimum 4K** when source `< 4K`; **preserve native dimensions** when source `>= 4K`.
2. **Default Single Copy (`copies = 1`) & Anti-Rejection Ladder**:
   - Always start with `copies = 1` and `Tier 1` (`clean_lead_blur` + clarity prompt + original audio lock).
   - Escalate to `Tier 2` (`keepAgent=True` + moderate box expand + `10–13s` random backoff) or `Tier 3` (`#00FF00` green / `#000000` black mask redraw) only after rejection or explicit need.
3. **Human-in-the-Loop Safety Boundary**:
   - On `paused_human_action` (browser offline, `loginFailed`, 2FA, CAPTCHA), **stop immediately** and ask the user to resolve it in the visible Firefox window. Never attempt to bypass anti-bot or auth gates.
4. **Release Staging (No Heavy Archives Unless Requested)**:
   - Windows Inno Setup: `installer/windows/PatchHub.iss`
   - macOS bundle/DMG: `installer/macos/build_macos_app.sh`
   - Privacy audit only: `python scripts/pack_release.py --verify-only`
