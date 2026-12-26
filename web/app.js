/* PatchHub v2.0.0 Unified Single-Engine Web Workbench (zero-build vanilla JS, XSS-safe) */
(() => {
  const state = {
    jobs: [],
    selectedJobId: null,
    roi: null, // { x, y, w, h, normalized: true }
    detectedFaces: [],
    diagnosis: null,
    frameImg: null,
    mediaInfo: null,
    confirmContext: null,
    pollTimer: null,
  };

  const $ = (id) => document.getElementById(id);
  const SESSION_TOKEN = document.querySelector('meta[name="patchhub-token"]')?.getAttribute("content") || "";

  const SMILE_PROMPTS = {
    0: "不微笑：嘴角自然平放，面部放松，目光专注。",
    1: "一分微笑：嘴角极轻微上扬，主要从眼神看出温度。",
    2: "二分微笑：嘴角轻扬，面颊略抬，眼尾柔和，笑意清楚而克制。",
    3: "三分微笑：笑意更明显，双颊自然提起，眼睛明亮，嘴形自然柔和。",
  };

  function toast(msg, kind = "ok") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    $("toastContainer").appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  async function api(path, options = {}) {
    const tokenHdr = SESSION_TOKEN ? { "X-PatchHub-Token": SESSION_TOKEN } : {};
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...tokenHdr, ...(options.headers || {}) },
      ...options,
    });
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch (_) { data = { raw: text }; }
    if (!res.ok) {
      throw new Error(data.detail || data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  function esc(str) {
    return String(str ?? "").replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[c]));
  }

  function safeExternalHref(raw) {
    if (!raw) return "";
    try {
      const parsed = new URL(String(raw).trim(), window.location.origin);
      const isHttps = parsed.protocol === "https:";
      const isLocalHttp = parsed.protocol === "http:" && (parsed.hostname === "127.0.0.1" || parsed.hostname === "localhost");
      return (isHttps || isLocalHttp) ? esc(parsed.href) : "";
    } catch (_) {
      return "";
    }
  }

  function setTag(id, text, cls = "") {
    const el = $(id);
    if (!el) return;
    el.textContent = text;
    el.className = cls ? `diag-tag ${cls}` : "diag-tag";
  }

  // ---- Top Doctor Status (v2.0 Single Engine + Huohu Direct HTTP) ----
  async function loadDoctor() {
    try {
      const d = await api("/api/doctor");
      const plat = d.platform || {};
      const comp = d.compute || {};
      const summary = d.engine_summary || {};

      const pOs = $("pillOs");
      pOs.textContent = `OS: ${plat.os || "?"} | 设备: ${comp.device || "cpu"}`;
      pOs.className = `pill ${comp.device && comp.device !== "cpu" ? "ok" : "warn"}`;

      const samTiny = d.flowpatch?.sam2_1?.tiny?.status || (summary.sam2_ready ? "ok" : "missing");
      const pSam = $("pillSam");
      pSam.textContent = `SAM 2.1: ${samTiny}`;
      pSam.className = `pill ${samTiny === "ok" ? "ok" : "err"}`;

      const pYunet = $("pillYunet");
      if (pYunet) {
        const ynOk = Boolean(summary.yunet_ready);
        pYunet.textContent = `YuNet: ${ynOk ? "就绪" : "缺失"}`;
        pYunet.className = `pill ${ynOk ? "ok" : "warn"}`;
      }

      const huo = d.huohu || {};
      const transport = summary.huohu_transport || (huo.browser_online ? "direct_http" : "offline");
      const huoLabel = huo.browser_online
        ? (transport === "direct_http" ? "HTTP 直连" : "MCP 在线")
        : (huo.mcp_entry_ok ? "离线(待启动)" : "未找到");
      const pHuo = $("pillHuohu");
      pHuo.textContent = `火狐直连: ${huoLabel}`;
      pHuo.className = `pill ${huo.browser_online ? "ok" : "warn"}`;

      setTag("tagHuohu", `火狐 v${summary.extension_version || "2.0.0"}: ${huoLabel}`, huo.browser_online ? "ok" : "warn");

      const cld = d.cloud || {};
      const pCloud = $("pillCloud");
      pCloud.textContent = `云端/Drive: ${cld.cloud_ready ? "就绪" : "本机模式"}`;
      pCloud.className = `pill ${cld.cloud_ready ? "ok" : ""}`;

      const pCred = $("pillCredits");
      if (pCred) {
        const flowEst = d.huohu?.status?.platforms?.flow?.estimatedCredits;
        if (typeof flowEst === "number") {
          pCred.textContent = `Flow 积分: ${flowEst}`;
          pCred.className = `pill ${flowEst >= 30 ? "ok" : "warn"}`;
        } else {
          pCred.textContent = "Flow 积分: 离线";
          pCred.className = "pill warn";
        }
      }
    } catch (err) {
      toast(`自检失败: ${err.message}`, "err");
    }
  }

  // ---- Smart Shot Diagnosis (POST /api/jobs/diagnose) ----
  function setStepState(stepId, mode) {
    const el = $(stepId);
    if (!el) return;
    el.className = mode ? `hero-step ${mode}` : "hero-step";
  }

  function renderDiagnosis(diag) {
    state.diagnosis = diag;
    state.detectedFaces = Array.isArray(diag.face_boxes) ? diag.face_boxes : [];
    drawCanvas();

    setStepState("stepDiagnose", "done");
    setStepState("stepPlan", "active");

    // Live diagnostic tag bar
    if (diag.fps_24_decimate) {
      setTag("tagFps", `帧率: ${Number(diag.fps || 0).toFixed(2)}→24fps 无损抽帧`, "info");
    } else {
      setTag("tagFps", `帧率: ${Number(diag.fps || 0).toFixed(2)}fps 原生直通`, "ok");
    }

    const fc = Number(diag.face_count || 0);
    if (diag.multi_singer_align || fc >= 2) {
      setTag("tagFaces", `YuNet: 多人独立对齐 (${fc} 人)`, "info");
    } else if (fc === 1) {
      setTag("tagFaces", `YuNet: 单人主唱锁脸 (${diag.face_detector_backend || "yunet"})`, "ok");
    } else {
      setTag("tagFaces", `YuNet: ${fc} 人 (全帧/ROI 区域模式)`, "warn");
    }

    if (diag.beat_lock_recommended) {
      const bpm = diag.estimated_bpm ? ` ${Math.round(diag.estimated_bpm)}BPM` : "";
      setTag("tagBeat", `鼓点 Beat-Lock: 开启${bpm} (${diag.beat_count || 0} 拍)`, "ok");
    } else {
      setTag("tagBeat", "鼓点 Beat-Lock: 常规节奏", "");
    }

    const ladder = Array.isArray(diag.escalation_ladder) ? diag.escalation_ladder : [];
    setTag("tagTier", `防拒审梯队: ${ladder.length || 3} 级递增 · copies=${diag.recommended_copies || 1}`, "info");

    const resLbl = diag.target_res_label === "native_gt_4k"
      ? `输出: 超4K保原生 ${diag.target_width}×${diag.target_height}`
      : (diag.target_res_label === "8k"
        ? `输出: 8K ${diag.target_width}×${diag.target_height}`
        : `输出: ≥4K ${diag.target_width || 3840}×${diag.target_height || 2160}`);
    setTag("tagOutRes", `${resLbl} (10-bit)`, "ok");

    // Populate detail card safely with textContent / DOM nodes
    const card = $("diagnosisCard");
    if (card) card.classList.remove("hidden");
    const titleEl = $("diagSummaryTitle");
    if (titleEl) titleEl.textContent = diag.summary || "已完成智能诊片，已生成最佳三级补丁策略";
    const metaEl = $("diagSummaryMeta");
    if (metaEl) {
      metaEl.textContent = ` · ${diag.width}×${diag.height} @ ${Number(diag.fps || 0).toFixed(2)}fps · ${Number(diag.duration_sec || 0).toFixed(2)}s · ${diag.frames || 0}帧 · 推荐模式: ${diag.recommended_patch_mode} / ${diag.recommended_compose_engine}`;
    }

    const riskRow = $("diagRiskRow");
    if (riskRow) {
      riskRow.textContent = "";
      const risks = Array.isArray(diag.risk_flags) ? diag.risk_flags : [];
      if (risks.length) {
        riskRow.classList.remove("hidden");
        risks.forEach((flag) => {
          const chip = document.createElement("span");
          chip.className = "risk-chip";
          chip.textContent = `⚠ ${String(flag)}`;
          riskRow.appendChild(chip);
        });
      } else {
        riskRow.classList.add("hidden");
      }
    }

    const ladderEl = $("diagLadder");
    if (ladderEl) {
      ladderEl.textContent = "";
      ladder.forEach((tier) => {
        const div = document.createElement("div");
        div.className = `tier-card tier-${Number(tier.tier || 1)}`;

        const top = document.createElement("div");
        top.className = "tier-card-top";
        const nameSpan = document.createElement("span");
        nameSpan.textContent = `Tier ${tier.tier}: ${tier.name || ""}`;
        const copySpan = document.createElement("span");
        copySpan.className = "muted";
        copySpan.textContent = `copies=${tier.copies ?? 1}`;
        top.appendChild(nameSpan);
        top.appendChild(copySpan);

        const desc = document.createElement("div");
        desc.className = "tier-desc";
        desc.textContent = tier.description || tier.trigger_condition || "";

        const meta = document.createElement("div");
        meta.className = "tier-meta";
        const parts = [`mode=${tier.patch_mode || "clean_lead_blur"}`];
        if (tier.keep_agent) parts.push("keepAgent=true");
        if (tier.mask_color_hex) parts.push(`mask=${tier.mask_color_hex}`);
        if (Array.isArray(tier.backoff_range_sec) && tier.backoff_range_sec.length === 2) {
          parts.push(`backoff=${tier.backoff_range_sec[0]}-${tier.backoff_range_sec[1]}s`);
        }
        meta.textContent = parts.join(" · ");

        div.appendChild(top);
        div.appendChild(desc);
        div.appendChild(meta);
        ladderEl.appendChild(div);
      });
    }
  }

  function applyDiagnosisToForm(diag) {
    if (!diag) return;
    if (diag.recommended_patch_mode && $("patchMode")) $("patchMode").value = diag.recommended_patch_mode;
    if (diag.recommended_compose_engine && $("composeEngine")) $("composeEngine").value = diag.recommended_compose_engine;
    if ($("fps24Decimate")) $("fps24Decimate").checked = Boolean(diag.fps_24_decimate);
    if ($("keepAgent")) $("keepAgent").checked = Boolean((diag.face_count || 0) >= 2 || diag.escalation_ladder?.[0]?.keep_agent);
    if ($("targetRes")) {
      if (diag.target_res_label === "8k") $("targetRes").value = "8k";
      else if (diag.target_res_label === "native_gt_4k") $("targetRes").value = "native";
      else $("targetRes").value = "4k";
    }
    if (diag.recommended_prompt && $("promptText")) {
      $("promptText").value = diag.recommended_prompt;
    }
    if (diag.recommended_reference_image && $("referenceImagePath") && !$("referenceImagePath").value.trim()) {
      $("referenceImagePath").value = diag.recommended_reference_image;
    }
    setStepState("stepPlan", "done");
    setStepState("stepRender", "active");
    toast("已自动应用推荐补丁方案（可直接点击「一键全自动出片」）");
  }

  async function runDiagnose() {
    const p = $("masterPath").value.trim();
    if (!p) { toast("请先选择或输入母版视频路径", "err"); return; }
    const btn = $("btnDiagnose");
    if (btn) btn.disabled = true;
    setStepState("stepDiagnose", "active");
    try {
      const diag = await api("/api/jobs/diagnose", {
        method: "POST",
        body: JSON.stringify({
          master_path: p,
          roi: state.roi,
          prompt: $("promptText")?.value.trim() || "",
          audio_source_path: $("audioSourcePath")?.value.trim() || null,
          reference_image_path: $("referenceImagePath")?.value.trim() || null,
        }),
      });
      renderDiagnosis(diag);
      applyDiagnosisToForm(diag);
      if (!state.frameImg) {
        await probeMasterFrame().catch(() => {});
      }
      toast("智能诊片完成，已匹配最佳补丁方案");
    } catch (err) {
      setStepState("stepDiagnose", "");
      toast(`智能诊片失败: ${err.message}`, "err");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  // ---- ROI Canvas ----
  const canvas = $("roiCanvas");
  const ctx = canvas.getContext("2d");
  let dragStart = null;

  function drawCanvas() {
    ctx.fillStyle = "#070a0f";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (state.frameImg) {
      ctx.drawImage(state.frameImg, 0, 0, canvas.width, canvas.height);
    } else {
      ctx.fillStyle = "#64748b";
      ctx.font = "14px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("选择视频后点击「载入首帧」或「智能诊片」", canvas.width / 2, canvas.height / 2);
    }

    // Draw detected YuNet face overlays when available
    if (state.detectedFaces.length && state.mediaInfo?.width && state.mediaInfo?.height) {
      const sx = canvas.width / state.mediaInfo.width;
      const sy = canvas.height / state.mediaInfo.height;
      state.detectedFaces.forEach((fb, idx) => {
        const bx = Number(fb.x ?? fb.box?.[0] ?? 0) * sx;
        const by = Number(fb.y ?? fb.box?.[1] ?? 0) * sy;
        const bw = Number(fb.w ?? fb.box?.[2] ?? 0) * sx;
        const bh = Number(fb.h ?? fb.box?.[3] ?? 0) * sy;
        if (bw > 1 && bh > 1) {
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.8;
          ctx.setLineDash([4, 3]);
          ctx.strokeRect(bx, by, bw, bh);
          ctx.setLineDash([]);
          ctx.fillStyle = "rgba(56, 189, 248, 0.9)";
          ctx.font = "11px sans-serif";
          ctx.textAlign = "left";
          ctx.fillText(`F${idx + 1}`, bx + 2, Math.max(12, by - 3));
        }
      });
    }

    if (state.roi) {
      const rx = state.roi.x * canvas.width;
      const ry = state.roi.y * canvas.height;
      const rw = state.roi.w * canvas.width;
      const rh = state.roi.h * canvas.height;
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 2;
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.fillStyle = "rgba(34, 197, 94, 0.16)";
      ctx.fillRect(rx, ry, rw, rh);
    }
  }

  function updateRoiReadout() {
    if (!state.roi) {
      $("roiReadout").textContent = "ROI: 自动/全帧";
      return;
    }
    const { x, y, w, h } = state.roi;
    const mi = state.mediaInfo;
    if (mi && mi.width && mi.height) {
      const px = `${Math.round(x * mi.width)},${Math.round(y * mi.height)} ${Math.round(w * mi.width)}×${Math.round(h * mi.height)}`;
      $("roiReadout").textContent = `ROI: ${px} (${x.toFixed(2)},${y.toFixed(2)},${w.toFixed(2)},${h.toFixed(2)})`;
    } else {
      $("roiReadout").textContent = `ROI norm: (${x.toFixed(2)}, ${y.toFixed(2)}, ${w.toFixed(2)}, ${h.toFixed(2)})`;
    }
  }

  function canvasCoords(evt) {
    const rect = canvas.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (evt.clientY - rect.top) / rect.height));
    return { nx, ny };
  }

  canvas.addEventListener("mousedown", (e) => {
    dragStart = canvasCoords(e);
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragStart) return;
    const cur = canvasCoords(e);
    const x = Math.min(dragStart.nx, cur.nx);
    const y = Math.min(dragStart.ny, cur.ny);
    const w = Math.abs(cur.nx - dragStart.nx);
    const h = Math.abs(cur.ny - dragStart.ny);
    if (w > 0.01 && h > 0.01) {
      state.roi = { x, y, w, h, normalized: true };
      updateRoiReadout();
      drawCanvas();
    }
  });
  window.addEventListener("mouseup", () => { dragStart = null; });

  $("btnClearRoi").addEventListener("click", () => {
    state.roi = null;
    updateRoiReadout();
    drawCanvas();
  });

  async function probeMasterFrame() {
    const p = $("masterPath").value.trim();
    if (!p) { toast("请先输入视频路径", "err"); return; }
    try {
      const data = await api("/api/probe-frame", {
        method: "POST",
        body: JSON.stringify({ path: p }),
      });
      state.mediaInfo = data.media_info;
      $("probeInfo").textContent = `${data.media_info.width}×${data.media_info.height} @ ${Number(data.media_info.fps || 0).toFixed(2)}fps · ${data.media_info.frames || "?"}帧`;
      const img = new Image();
      img.onload = () => {
        state.frameImg = img;
        const ratio = img.height / Math.max(1, img.width);
        canvas.width = 640;
        canvas.height = Math.max(180, Math.round(640 * ratio));
        drawCanvas();
      };
      img.src = data.image_data_url;
      toast("首帧已载入");
    } catch (err) {
      toast(`读取首帧失败: ${err.message}`, "err");
    }
  }

  $("btnProbeFrame").addEventListener("click", probeMasterFrame);

  // ---- Native File Picker Helpers ----
  async function pickFileInto(inputId, kind) {
    try {
      const res = await api("/api/pick-file", { method: "POST", body: JSON.stringify({ kind }) });
      if (res.ok && res.path) {
        $(inputId).value = res.path;
        toast(`已选择: ${res.path.split(/[\\/]/).pop()}`);
        if (inputId === "masterPath") {
          await probeMasterFrame();
        }
      }
    } catch (err) {
      toast(`打开文件选择框失败: ${err.message}`, "err");
    }
  }
  const bindOpt = (id, ev, fn) => { const n = $(id); if (n) n.addEventListener(ev, fn); };
  bindOpt("btnPickMaster", "click", () => pickFileInto("masterPath", "video"));
  bindOpt("btnPickDonor", "click", () => pickFileInto("donorPath", "video"));
  bindOpt("btnPickRef", "click", () => pickFileInto("referenceImagePath", "image"));
  bindOpt("btnPickKdbx", "click", () => pickFileInto("kdbxPath", "kdbx"));
  bindOpt("btnDiagnose", "click", runDiagnose);
  bindOpt("btnApplyDiagnosis", "click", () => applyDiagnosisToForm(state.diagnosis));
  bindOpt("btnHideDiagnosis", "click", () => $("diagnosisCard")?.classList.add("hidden"));

  // ---- Quick Presets & Smile Prompt Generator ----
  bindOpt("presetCleanBlur", "click", () => {
    $("patchMode").value = "clean_lead_blur";
    $("composeEngine").value = "auto";
    $("targetPlatform").value = "flow";
    if ($("targetRes")) $("targetRes").value = "4k";
    if ($("codecMode")) $("codecMode").value = "main10-hq";
    if ($("colocateOutput")) $("colocateOutput").checked = true;
    $("promptText").value = "让画面变清晰，恢复自然清晰的五官与细节纹理，消除模糊虚焦；平滑修复中间遮罩区域的动作，保持原视频原音频、节奏与口型同步不变。";
    toast("已套用：Tier 1 首尾清晰 + 光学模糊（高过审）");
  });
  bindOpt("presetMv4k", "click", () => {
    $("patchMode").value = "mv_reface";
    $("composeEngine").value = "auto";
    $("targetPlatform").value = "flow";
    if ($("targetRes")) $("targetRes").value = "4k";
    if ($("codecMode")) $("codecMode").value = "main10-hq";
    $("deliveryMode").value = "local";
    if ($("smileLevel")) $("smileLevel").value = "2";
    applySmilePrompt();
    toast("已套用：MV 高清修脸 (4K 10-bit 极速)");
  });
  bindOpt("presetGreen", "click", () => {
    $("patchMode").value = "green_box";
    $("composeEngine").value = "auto";
    $("targetPlatform").value = "flow";
    if ($("targetRes")) $("targetRes").value = "4k";
    if ($("codecMode")) $("codecMode").value = "main10-hq";
    if ($("advancedParams")) $("advancedParams").open = true;
    toast("已套用：Tier 3 纯绿框局部重绘（可展开调整黑框/绿框）");
  });
  bindOpt("presetEffect", "click", () => {
    $("patchMode").value = "effect_only";
    $("composeEngine").value = "effect_only";
    $("effectType").value = "blur_or_box_mask";
    if ($("advancedParams")) $("advancedParams").open = true;
    toast("已套用：纯本地打码/特效（不耗积分）");
  });

  function applySmilePrompt() {
    const lv = Number($("smileLevel")?.value ?? 2);
    const smileDesc = SMILE_PROMPTS[lv] || SMILE_PROMPTS[2];
    $("promptText").value =
      `以上传的参考视频（@视频1）为画面修复底片，参考上传的高清人像图（@图片1）的面部细节清晰度与五官质感。让画面变清晰，仅提升画面中央持麦克风人物面部的画质清晰度，消除原有模糊与低清涂抹感，恢复自然皮肤纹理、清晰眉眼、眼神光、自然唇缘与下颌轮廓；连续帧中五官比例、肤色与光影保持稳定一致，避免闪烁和过度磨皮。\n\n` +
      `人物整体情绪平和中性、温和克制，带${smileDesc}保持面部松弛自然，视线优先沿用原片。\n\n` +
      `任务仅涉及画面画质修复并保持原视频原音频不变：完全沿用 @视频1 原有的口型动作、头部轻微律动与自然遮挡，保留服装与舞台背景及光影。原音轨与时长不变，固定机位不推拉、不裁切，不添加文字或水印。`;
  }
  bindOpt("btnApplySmilePrompt", "click", () => {
    applySmilePrompt();
    toast("已生成含清晰度与原音频锁定指令的标准提示词");
  });

  // ---- Create & Prepare Job ----
  function buildCreatePayload() {
    const patchModeVal = $("patchMode").value;
    const effectTypeVal = $("effectType").value || null;
    const rawBoxColor = $("boxColor").value.trim();
    const rgbRaw = rawBoxColor
      ? rawBoxColor.split(",").map((s) => Number(s.trim())).filter((n) => Number.isFinite(n) && n >= 0 && n <= 255)
      : [];
    const allowBoxColor =
      patchModeVal === "custom_box" ||
      (rawBoxColor.length > 0 && effectTypeVal === "blur_or_box_mask" && patchModeVal !== "black_box");
    return {
      master_path: $("masterPath").value.trim(),
      donor_path: $("donorPath").value.trim() || null,
      reference_image_path: $("referenceImagePath") ? ($("referenceImagePath").value.trim() || null) : null,
      audio_source_path: $("audioSourcePath") ? ($("audioSourcePath").value.trim() || null) : null,
      shot_label: $("shotLabel") ? ($("shotLabel").value.trim() || null) : null,
      colocate_output: $("colocateOutput") ? $("colocateOutput").checked : true,
      auto_interpolate_patches: $("autoInterpolatePatches") ? $("autoInterpolatePatches").checked : true,
      patch_subdir_name: ($("patchSubdirName")?.value.trim() || "补丁"),
      fps_24_decimate: $("fps24Decimate") ? $("fps24Decimate").checked : false,
      keep_agent: $("keepAgent") ? $("keepAgent").checked : false,
      patch_mode: patchModeVal,
      compose_engine: $("composeEngine").value,
      effect_type: effectTypeVal,
      roi: state.roi,
      box_color: allowBoxColor && rgbRaw.length === 3 ? rgbRaw : null,
      blur_sigma: Number($("blurSigma").value || 7.0),
      enable_depth: $("enableDepth").checked,
      face_mode: $("faceMode").value,
      sam_model: $("samModel").value,
      target_platform: $("targetPlatform").value,
      delivery_mode: $("deliveryMode").value,
      prompt: $("promptText").value.trim(),
      confirm_before_generate: $("confirmGenerate").checked,
      confirm_before_master: $("confirmMaster").checked,
    };
  }

  $("createJobForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("btnCreateAndPrepare");
    btn.disabled = true;
    try {
      const created = await api("/api/jobs", { method: "POST", body: JSON.stringify(buildCreatePayload()) });
      toast(`任务已创建: ${created.job_id}，正在备料...`);
      const prepared = await api(`/api/jobs/${created.job_id}/prepare`, { method: "POST" });
      state.selectedJobId = prepared.job_id;
      await refreshJobs();
      toast(`备料完成 (${prepared.resolved_engine || "auto"})`);
    } catch (err) {
      toast(`创建/备料失败: ${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  bindOpt("btnCreateAndRunAll", "click", async () => {
    if (!$("masterPath").value.trim()) { toast("请先选择或输入母版视频路径", "err"); return; }
    const btn = $("btnCreateAndRunAll");
    btn.disabled = true;
    try {
      const payload = buildCreatePayload();
      const created = await api("/api/jobs", { method: "POST", body: JSON.stringify(payload) });
      state.selectedJobId = created.job_id;
      await api(`/api/jobs/${created.job_id}/run-all`, {
        method: "POST",
        body: JSON.stringify({
          target_res: $("targetRes")?.value || "4k",
          codec: $("codecMode")?.value || "main10-hq",
          auto_confirm: !payload.confirm_before_generate && !payload.confirm_before_master,
        }),
      });
      await refreshJobs();
      setStepState("stepRender", "active");
      toast(`已启动一键全自动流水线：${created.job_id}`);
      ensureAutoPoll();
    } catch (err) {
      toast(`一键运行启动失败: ${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  function ensureAutoPoll() {
    if (state.pollTimer) return;
    state.pollTimer = setInterval(async () => {
      const active = state.jobs.some((j) => ["created", "generating", "composing", "mastering"].includes(j.status));
      if (!active) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        return;
      }
      await refreshJobs(true);
    }, 2500);
  }

  // ---- Job List & Detail ----
  async function refreshJobs(silent = false) {
    try {
      const data = await api("/api/jobs");
      state.jobs = data.jobs || [];
      renderJobList();
      if (state.selectedJobId) {
        const cur = state.jobs.find((j) => j.job_id === state.selectedJobId);
        if (cur) renderJobDetail(cur);
      } else if (state.jobs.length > 0) {
        state.selectedJobId = state.jobs[0].job_id;
        renderJobList();
        renderJobDetail(state.jobs[0]);
      }
      if (state.jobs.some((j) => ["generating", "composing", "mastering"].includes(j.status))) {
        ensureAutoPoll();
      }
    } catch (err) {
      if (!silent) toast(`获取任务列表失败: ${err.message}`, "err");
    }
  }

  function renderJobList() {
    const listEl = $("jobList");
    if (!state.jobs.length) {
      listEl.innerHTML = `<div class="empty-state">暂无任务</div>`;
      return;
    }
    listEl.innerHTML = state.jobs.map((j) => `
      <div class="job-card ${j.job_id === state.selectedJobId ? "active" : ""}" data-job-id="${esc(j.job_id)}">
        <div class="job-card-top">
          <span class="job-id">${esc(j.job_id)}</span>
          <span class="badge badge-${esc(j.status)}">${esc(j.status)}</span>
        </div>
        <div class="job-meta">${esc(j.patch_mode)} · ${esc(j.resolved_engine || j.compose_engine)} · ${esc(j.target_platform)}</div>
        <div class="job-meta">${esc(j.master_path)}</div>
      </div>
    `).join("");

    listEl.querySelectorAll(".job-card").forEach((card) => {
      card.addEventListener("click", () => {
        state.selectedJobId = card.getAttribute("data-job-id");
        renderJobList();
        const found = state.jobs.find((j) => j.job_id === state.selectedJobId);
        if (found) renderJobDetail(found);
      });
    });
  }

  function mediaUrlFor(jobId, fullPath) {
    if (!fullPath) return "";
    const normalized = String(fullPath).replace(/\\/g, "/");
    const parts = normalized.split("/");
    const filename = parts[parts.length - 1];
    let kind = "preview";
    if (normalized.includes("/prep/keyframes/")) kind = "keyframes";
    else if (normalized.includes("/prep/segments/")) kind = "segments";
    else if (normalized.includes("/prep/")) kind = "prep";
    else if (normalized.includes("/generated/")) kind = "generated";
    else if (normalized.includes("/output/")) kind = "output";
    return `/api/jobs/${encodeURIComponent(jobId)}/media/${kind}/${encodeURIComponent(filename)}`;
  }

  function renderJobDetail(job) {
    const el = $("jobDetail");
    const isEffectOnly = job.patch_mode === "effect_only" || job.compose_engine === "effect_only";

    let bannerHtml = "";
    if (job.status === "paused_human_action") {
      bannerHtml = `
        <div class="alert-banner">
          <strong>需要人工处理 (paused_human_action)</strong>
          <div>原因：${esc(job.human_action_reason || "需要登录/2FA/CAPTCHA")}</div>
          <div class="muted">${esc(job.human_action_instructions || "请在可见火狐浏览器窗口中处理完成后继续。")}</div>
          <div class="action-bar">
            <button type="button" class="btn btn-primary btn-xs" id="btnResumeRetry">我已完成，重试提交 (Resume)</button>
            <button type="button" class="btn btn-secondary btn-xs" id="btnResumePoll">继续轮询现有批次 (Poll)</button>
          </div>
        </div>`;
    } else if (job.status === "awaiting_generate_confirm") {
      bannerHtml = `
        <div class="alert-banner warn">
          <strong>等待扣费生成前确认 (awaiting_generate_confirm)</strong>
          <div class="muted">目标平台：${esc(job.target_platform)} | 提示词：${esc(job.prompt)}</div>
          <div class="action-bar">
            <button type="button" class="btn btn-warn btn-xs" id="btnOpenGenConfirm">审批生成确认</button>
          </div>
        </div>`;
    } else if (job.status === "awaiting_preview_confirm") {
      bannerHtml = `
        <div class="alert-banner warn">
          <strong>等待成片导出前预览确认 (awaiting_preview_confirm)</strong>
          <div class="muted">请核对下方样张与 A/B 对比图，确认无误后放行 10-bit 终版导出。</div>
          <div class="action-bar">
            <button type="button" class="btn btn-ok btn-xs" id="btnOpenMasterConfirm">审批母版导出</button>
          </div>
        </div>`;
    }

    const keyframes = job.prep_result?.keyframes || [];
    const cleanKeyframes = job.prep_result?.clean_keyframes || [];
    const previewFiles = (job.compose_result?.preview_files || []).filter((p) => /\.(png|jpg|jpeg|webp)$/i.test(p));

    const beforeSrc = cleanKeyframes[0] ? mediaUrlFor(job.job_id, cleanKeyframes[0]) : (keyframes[0] ? mediaUrlFor(job.job_id, keyframes[0]) : "");
    const afterSrc = previewFiles[0] ? mediaUrlFor(job.job_id, previewFiles[0]) : "";

    let abHtml = "";
    if (beforeSrc && afterSrc) {
      abHtml = `
        <div>
          <h3>样张 A/B 对比滑块 (左：原画 · 右：合成样张)</h3>
          <div class="ab-container">
            <img src="${esc(beforeSrc)}" alt="Before" />
            <div class="ab-after-wrap" id="abAfterWrap" style="clip-path: inset(0 0 0 50%);">
              <img src="${esc(afterSrc)}" alt="After" />
            </div>
          </div>
          <input id="abSlider" class="ab-slider" type="range" min="0" max="100" value="50" />
        </div>`;
    }

    const galleryItems = [...keyframes, ...previewFiles];
    const galleryHtml = galleryItems.length
      ? `<div class="gallery">${galleryItems.map((fp) => {
          const url = mediaUrlFor(job.job_id, fp);
          const name = fp.replace(/\\/g, "/").split("/").pop();
          return `<div class="thumb-card"><a href="${esc(url)}" target="_blank" rel="noopener noreferrer"><img src="${esc(url)}" alt="${esc(name)}" /></a><span>${esc(name)}</span></div>`;
        }).join("")}</div>`
      : `<div class="muted">暂无关键帧或预览图片</div>`;

    const driveViewHref = safeExternalHref(job.drive_view_url);
    const driveDlHref = safeExternalHref(job.drive_download_url);
    const cloudVideoHref = safeExternalHref(job.cloud_video_url);
    const cloudLinks = [
      driveViewHref ? `<a href="${driveViewHref}" target="_blank" rel="noopener noreferrer" class="btn btn-xs btn-secondary">Drive 预览</a>` : "",
      driveDlHref ? `<a href="${driveDlHref}" target="_blank" rel="noopener noreferrer" class="btn btn-xs btn-secondary">Drive 下载</a>` : "",
      cloudVideoHref ? `<a href="${cloudVideoHref}" target="_blank" rel="noopener noreferrer" class="btn btn-xs btn-secondary">Cloudflare 直链</a>` : "",
    ].filter(Boolean).join(" ");

    const mp4Candidate = job.compose_result?.metrics?.output_mp4 || (/\.(mp4|mov|webm)$/i.test(job.compose_result?.output_path || "") ? job.compose_result.output_path : "");
    const patchAudit = job.compose_result?.metrics?.patch_frame_audit || null;
    let auditBannerHtml = "";
    if (patchAudit && typeof patchAudit === "object") {
      const items = Array.isArray(patchAudit.items) ? patchAudit.items : [];
      const totalPatches = Number(patchAudit.total_patches ?? items.length);
      const totalMissing = Number(
        patchAudit.total_missing_frames ?? items.reduce((s, it) => s + Number(it?.missing_frames || 0), 0)
      );
      const totalGaps = Number(
        patchAudit.total_pts_gaps ?? items.reduce((s, it) => s + (Array.isArray(it?.pts_gaps) ? it.pts_gaps.length : 0), 0)
      );
      const totalFrozen = Number(
        patchAudit.total_frozen_jumps ?? items.reduce((s, it) => s + (Array.isArray(it?.frozen_jumps) ? it.frozen_jumps.length : 0), 0)
      );
      const totalInterp = Number(
        patchAudit.total_interpolated_frames ?? items.reduce((s, it) => s + Number(it?.interpolated_frames || 0), 0)
      );
      const repairedCount = items.filter((it) => Boolean(it?.repaired || it?.repaired_path)).length;
      const repairedAny = Boolean(patchAudit.repaired_any || repairedCount > 0 || totalInterp > 0);
      const warnings = Array.isArray(patchAudit.warnings) ? patchAudit.warnings : [];
      const stripCls = warnings.length ? "warn" : (repairedAny ? "repaired" : "ok");
      const statusTxt = repairedAny
        ? `已 DIS 光流补帧 ${repairedCount || 1}/${totalPatches || 1} 段 (+${totalInterp} 帧)`
        : (totalPatches ? `全部 ${totalPatches} 段补丁帧率完整直通` : (patchAudit.ok === false ? "检测到异常帧" : "补丁帧完整性正常"));
      auditBannerHtml = `
        <div class="audit-strip ${stripCls}">
          <strong>🎞 补丁帧预检：</strong>
          <span class="badge ${repairedAny ? "badge-prepared" : (warnings.length ? "badge-awaiting_preview_confirm" : "badge-done")}">${esc(statusTxt)}</span>
          <span class="diag-tag">少帧: ${esc(totalMissing)}</span>
          <span class="diag-tag">PTS 漏帧洞: ${esc(totalGaps)}</span>
          <span class="diag-tag">冻帧突跳: ${esc(totalFrozen)}</span>
          ${totalInterp > 0 ? `<span class="diag-tag info">补帧: +${esc(totalInterp)}</span>` : ""}
          ${warnings.map((w) => `<span class="risk-chip">⚠ ${esc(w)}</span>`).join("")}
        </div>`;
    }

    const videoPlayerHtml = mp4Candidate
      ? `<div><h3>成片在线预览</h3><video class="video-preview" controls preload="metadata" src="${esc(mediaUrlFor(job.job_id, mp4Candidate))}"></video></div>`
      : "";

    el.innerHTML = `
      <div class="panel-header">
        <div>
          <strong>${esc(job.job_id)}</strong>
          <span class="badge badge-${esc(job.status)}">${esc(job.status)}</span>
        </div>
        <div class="muted">${esc(job.updated_at)}</div>
      </div>

      ${bannerHtml}

      <div class="action-bar">
        <button type="button" class="btn btn-secondary btn-xs" id="actPrepare">1. 备料 (Prepare)</button>
        ${isEffectOnly ? "" : `
          <button type="button" class="btn btn-secondary btn-xs" id="actDryRun">2a. Dry-Run 校验</button>
          <button type="button" class="btn btn-primary btn-xs" id="actGenerate">2b. 提交生成 (Generate)</button>
        `}
        <button type="button" class="btn btn-secondary btn-xs" id="actCheckPatches">🔎 检测/补帧补丁</button>
        <button type="button" class="btn btn-secondary btn-xs" id="actComposePreview">3a. 合成预览 (Preview)</button>
        <button type="button" class="btn btn-primary btn-xs" id="actComposeFinal">3b. 合成成片 (Compose)</button>
        <button type="button" class="btn btn-ok btn-xs" id="actVerify">4. 核验 (Verify / QC)</button>
        <button type="button" class="btn btn-secondary btn-xs" id="actOpenFolder">📂 打开输出目录</button>
        <button type="button" class="btn btn-secondary btn-xs" id="actShowLogs">📜 查看日志</button>
        ${job.huohu_batch_id ? `<button type="button" class="btn btn-secondary btn-xs" id="actUploadDrive">☁️ Drive 重传</button>` : ""}
        ${mp4Candidate ? `<button type="button" class="btn btn-secondary btn-xs" id="actTransferR2">⚡ R2 云直链</button>` : ""}
        ${cloudLinks}
      </div>

      <div class="detail-grid">
        <div><div class="kv-label">补丁 / 纯效果模式</div><div class="kv-val">${esc(job.patch_mode)} ${job.effect_type ? `/ ${esc(job.effect_type)}` : ""}</div></div>
        <div><div class="kv-label">单引擎调度策略</div><div class="kv-val">${esc(job.resolved_engine || job.compose_engine)}</div></div>
        <div><div class="kv-label">路由原因</div><div class="kv-val">${esc(job.route_reason || "-")}</div></div>
        <div><div class="kv-label">分段 / 平台</div><div class="kv-val">${esc(job.segment_count)} 段 · ${esc(job.target_platform)} (${esc(job.delivery_mode)})</div></div>
        <div><div class="kv-label">输出文件</div><div class="kv-val">${esc(job.compose_result?.output_path || "-")}</div></div>
        <div><div class="kv-label">归档布局</div><div class="kv-val">${job.colocate_output === false ? "仅工程目录" : `成片在根 / 补丁→${esc(job.patch_subdir_name || "补丁")}/`}</div></div>
        <div><div class="kv-label">核验状态</div><div class="kv-val">${job.verify_result ? `${esc(job.verify_result.verifier)}: ok=${job.verify_result.ok}` : "-"}</div></div>
      </div>

      ${auditBannerHtml}
      ${videoPlayerHtml}
      ${abHtml}

      <div>
        <h3>备料关键帧 &amp; 合成样张</h3>
        ${galleryHtml}
      </div>

      <div id="jobLogsContainer"></div>
      ${job.verify_result ? `<div><h3>Verify / QC 报告</h3><pre class="json-box">${esc(JSON.stringify(job.verify_result, null, 2))}</pre></div>` : ""}
      ${job.error_message ? `<div class="alert-banner"><strong>错误信息</strong><div>${esc(job.error_message)}</div></div>` : ""}
    `;

    const bind = (id, fn) => { const node = $(id); if (node) node.addEventListener("click", fn); };
    const safeJobId = encodeURIComponent(job.job_id);
    bind("actPrepare", () => runJobAction(`/api/jobs/${safeJobId}/prepare`, {}));
    bind("actDryRun", () => runJobAction(`/api/jobs/${safeJobId}/generate`, { dry_run: true }));
    bind("actGenerate", () => runJobAction(`/api/jobs/${safeJobId}/generate`, {}));
    bind("actCheckPatches", async () => {
      try {
        toast("正在检测补丁少帧/漏帧/冻帧并按需 DIS 光流补帧...");
        const rep = await api(`/api/jobs/${safeJobId}/check-patches`, { method: "POST" });
        const box = $("jobLogsContainer");
        if (box) {
          box.innerHTML = `<h3>补丁帧完整性预检报告 (patch_frame_audit)</h3><pre class="json-box">${esc(JSON.stringify(rep, null, 2))}</pre>`;
        }
        const interpCnt = Number(rep?.total_interpolated_frames ?? 0);
        const repAny = Boolean(rep?.repaired_any || interpCnt > 0);
        toast(repAny ? `补丁预检完成：已自动 DIS 光流补帧 +${interpCnt} 帧` : "补丁预检完成：帧完整性正常");
      } catch (err) { toast(`补丁预检失败: ${err.message}`, "err"); }
    });
    bind("actComposePreview", () => runJobAction(`/api/jobs/${safeJobId}/compose`, { preview_only: true, target_res: $("targetRes")?.value || "4k", codec: $("codecMode")?.value || "main10-hq" }));
    bind("actComposeFinal", () => runJobAction(`/api/jobs/${safeJobId}/compose`, { preview_only: false, target_res: $("targetRes")?.value || "4k", codec: $("codecMode")?.value || "main10-hq" }));
    bind("actVerify", () => runJobAction(`/api/jobs/${safeJobId}/verify`, {}));
    bind("actOpenFolder", async () => {
      try {
        const res = await api(`/api/jobs/${safeJobId}/open-folder`, { method: "POST" });
        toast(`已打开目录: ${res.opened}`);
      } catch (err) { toast(`打开目录失败: ${err.message}`, "err"); }
    });
    bind("actShowLogs", async () => {
      try {
        const res = await api(`/api/jobs/${safeJobId}/logs?lines=120`);
        const box = $("jobLogsContainer");
        if (box) {
          box.innerHTML = `<h3>运行日志 (已自动脱敏)</h3><pre class="json-box">${esc((res.lines || []).join("\n") || "(暂无日志)")}</pre>`;
        }
      } catch (err) { toast(`读取日志失败: ${err.message}`, "err"); }
    });
    bind("actUploadDrive", async () => {
      try {
        await api(`/api/jobs/${safeJobId}/cloud/upload-drive`, { method: "POST", body: JSON.stringify({}) });
        toast("已触发 Google Drive 上传，请在浏览器云服务查看进度");
      } catch (err) { toast(`Drive 上传失败: ${err.message}`, "err"); }
    });
    bind("actTransferR2", async () => {
      try {
        const res = await api(`/api/jobs/${safeJobId}/cloud/transfer-r2`, { method: "POST" });
        toast("已申请 R2 云直链传输出口");
        const box = $("jobLogsContainer");
        if (box) box.innerHTML = `<h3>R2 传输结果</h3><pre class="json-box">${esc(JSON.stringify(res.result, null, 2))}</pre>`;
      } catch (err) { toast(`R2 传输失败: ${err.message}`, "err"); }
    });
    bind("btnResumeRetry", () => runJobAction(`/api/jobs/${safeJobId}/resume`, { action: "retry" }));
    bind("btnResumePoll", () => runJobAction(`/api/jobs/${safeJobId}/resume`, { action: "poll" }));
    bind("btnOpenGenConfirm", () => openConfirmModal(job.job_id, "generate"));
    bind("btnOpenMasterConfirm", () => openConfirmModal(job.job_id, "master"));

    const slider = $("abSlider");
    if (slider) {
      slider.addEventListener("input", () => {
        const v = Number(slider.value);
        const wrap = $("abAfterWrap");
        if (wrap) wrap.style.clipPath = `inset(0 0 0 ${v}%)`;
      });
    }
  }

  async function runJobAction(url, bodyObj) {
    try {
      toast("执行中，请稍候...");
      const updated = await api(url, { method: "POST", body: JSON.stringify(bodyObj) });
      await refreshJobs();
      renderJobDetail(updated);
      toast(`操作完成 · 当前状态: ${updated.status}`);
    } catch (err) {
      toast(`操作失败: ${err.message}`, "err");
      await refreshJobs();
    }
  }

  // ---- Confirm Gate Modal ----
  function openConfirmModal(jobId, stage) {
    state.confirmContext = { jobId, stage };
    $("confirmModalTitle").textContent = stage === "generate" ? "确认提交生成任务" : "确认导出最终母版";
    $("confirmModalDesc").textContent = stage === "generate"
      ? "放行后将通过火狐多账号管理器提交 AI 生成任务（默认 copies=1 省额度）。"
      : "放行后将渲染并输出唯一 10-bit Main10 MP4 成片并执行 Verify / QC 校验。";
    $("confirmNote").value = "";
    $("confirmModal").classList.remove("hidden");
  }
  $("btnCloseConfirm").addEventListener("click", () => $("confirmModal").classList.add("hidden"));
  $("btnApproveGate").addEventListener("click", async () => {
    if (!state.confirmContext) return;
    const { jobId, stage } = state.confirmContext;
    $("confirmModal").classList.add("hidden");
    await runJobAction(`/api/jobs/${jobId}/confirm`, {
      stage,
      approved: true,
      note: $("confirmNote").value.trim(),
    });
  });
  $("btnRejectGate").addEventListener("click", async () => {
    if (!state.confirmContext) return;
    const { jobId, stage } = state.confirmContext;
    $("confirmModal").classList.add("hidden");
    await runJobAction(`/api/jobs/${jobId}/confirm`, {
      stage,
      approved: false,
      note: $("confirmNote").value.trim(),
    });
  });

  // ---- KDBX Inspector Modal ----
  $("btnOpenKdbx").addEventListener("click", () => $("kdbxModal").classList.remove("hidden"));
  $("btnCloseKdbx").addEventListener("click", () => {
    $("kdbxPassword").value = "";
    $("kdbxModal").classList.add("hidden");
  });
  $("kdbxForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const resEl = $("kdbxResult");
    resEl.innerHTML = `<div class="muted">解密核验中...</div>`;
    try {
      const data = await api("/api/kdbx/inspect", {
        method: "POST",
        body: JSON.stringify({
          kdbx_path: $("kdbxPath").value.trim() || null,
          master_password: $("kdbxPassword").value,
          reconcile_platform: $("kdbxPlatform").value || null,
        }),
      });
      $("kdbxPassword").value = "";
      resEl.innerHTML = `<pre class="json-box">${esc(JSON.stringify(data, null, 2))}</pre>`;
      toast(`已脱敏读取 ${data.account_count} 个账号`);
    } catch (err) {
      resEl.innerHTML = `<div class="alert-banner">${esc(err.message)}</div>`;
    }
  });

  // ---- Cloud & Accounts Center Modal ----
  async function loadCloudModal() {
    const accEl = $("cloudAccountsBox");
    const stEl = $("cloudStatusBox");
    if (accEl) accEl.innerHTML = `<div class="muted">正在读取账号与积分...</div>`;
    if (stEl) stEl.innerHTML = `<div class="muted">正在读取云端状态...</div>`;
    try {
      const [acc, cld] = await Promise.all([api("/api/accounts?platform=flow"), api("/api/cloud/status")]);
      if (accEl) {
        if (acc.online && (acc.accounts || []).length) {
          const rows = acc.accounts.map((a) => {
            const bad = a.ready === false || /loginfailed|expired|error/i.test(String(a.status || ""));
            const lowCred = typeof a.credits === "number" && a.credits < 30;
            const stStyle = bad ? ' style="color:#f87171;font-weight:600;"' : (lowCred ? ' style="color:#fbbf24;"' : ' style="color:#4ade80;"');
            const stLabel = bad ? `${esc(a.status || "需重新登录")} (⚠)` : esc(a.status || "ok");
            return `<tr><td>${esc(a.name)}</td><td>${esc(a.email_masked || "-")}</td><td${stStyle}>${stLabel}</td><td${lowCred ? ' style="color:#fbbf24;"' : ""}><strong>${esc(a.credits ?? "-")}</strong></td><td>${a.busy ? "运行中" : "空闲"}</td></tr>`;
          }).join("");
          accEl.innerHTML = `<h4>在线 Flow 账号（总积分：${esc(acc.total_credits)}）</h4><table class="acct-table"><thead><tr><th>账号</th><th>脱敏邮箱</th><th>状态</th><th>积分</th><th>忙碌</th></tr></thead><tbody>${rows}</tbody></table>`;
        } else {
          accEl.innerHTML = `<h4>Flow 账号状态</h4><div class="muted">${esc(acc.error || "浏览器尚未启动或无可用账号，请点击右上角「打开账号浏览器」。")}</div>`;
        }
      }
      if (stEl) {
        const gdOk = cld.google_drive_configured ? "已配置" : "未配置";
        const cfOk = cld.bridge_configured ? `已配置 (${esc(cld.bridge_worker_url)})` : "未部署";
        const qtOk = cld.quick_tunnel_active ? `在线 (${esc(cld.quick_tunnel_public_url)})` : "未开启";
        stEl.innerHTML = `
          <h4>云端服务就绪状态</h4>
          <div class="detail-grid">
            <div><div class="kv-label">Google Drive 网盘</div><div class="kv-val">${gdOk}</div></div>
            <div><div class="kv-label">Cloudflare 私人云网关</div><div class="kv-val">${cfOk}</div></div>
            <div><div class="kv-label">Quick Tunnel 临时公网</div><div class="kv-val">${qtOk}</div></div>
          </div>`;
      }
    } catch (err) {
      toast(`读取云端状态失败: ${err.message}`, "err");
    }
  }
  bindOpt("btnOpenCloud", "click", () => {
    $("cloudModal")?.classList.remove("hidden");
    loadCloudModal();
  });
  bindOpt("btnCloseCloud", "click", () => $("cloudModal")?.classList.add("hidden"));
  bindOpt("btnRefreshCloud", "click", loadCloudModal);

  // ---- Remote Version Check & User-Controlled Updater ----
  let updatePollTimer = null;
  let lastUpdateCheck = null;

  function fmtBytes(n) {
    const v = Number(n || 0);
    if (v <= 0) return "未知大小";
    if (v >= 1024 ** 3) return `${(v / 1024 ** 3).toFixed(2)} GB`;
    if (v >= 1024 ** 2) return `${(v / 1024 ** 2).toFixed(1)} MB`;
    return `${(v / 1024).toFixed(0)} KB`;
  }

  function renderUpdateModal(checkData, downloadData, cfgData) {
    const box = $("updateSummaryBox");
    if (!box) return;
    if (cfgData) {
      if ($("updateRepoInput")) $("updateRepoInput").value = cfgData.update_repo || "";
      if ($("updateManifestInput")) $("updateManifestInput").value = cfgData.update_manifest_url || "";
      if ($("updateAutoCheck")) $("updateAutoCheck").checked = cfgData.update_check_enabled !== false;
    }

    const btnSkip = $("btnSkipUpdate");
    const btnRel = $("btnOpenReleasePage");
    const btnDl = $("btnDownloadUpdate");
    const btnApply = $("btnApplyUpdate");
    const progBox = $("updateProgressBox");
    const progTitle = $("updateProgressTitle");
    const progMeta = $("updateProgressMeta");
    const progBar = $("updateProgressBar");

    [btnSkip, btnRel, btnDl, btnApply].forEach((b) => b && b.classList.add("hidden"));

    if (!checkData) {
      box.innerHTML = `<div class="muted">点击右上角「立即检查」查询远端最新版本。</div>`;
    } else if (checkData.ok === false) {
      box.innerHTML = `<div class="alert-banner"><strong>检查更新失败</strong><div>${esc(checkData.error || "网络连接失败")}</div></div>`;
    } else if (!checkData.configured) {
      box.innerHTML = `
        <div class="detail-grid">
          <div><div class="kv-label">当前版本</div><div class="kv-val">v${esc(checkData.current_version)}</div></div>
          <div><div class="kv-label">远端更新源</div><div class="kv-val">尚未配置</div></div>
        </div>
        <div class="muted" style="margin-top:8px;">${esc(checkData.message || "请在下方填写 GitHub 仓库（如 owner/repo）或自定义 HTTPS 更新清单地址。")}</div>`;
      if ($("updateConfigPanel")) $("updateConfigPanel").open = true;
    } else {
      const hasUpd = Boolean(checkData.has_update);
      const asset = checkData.asset || null;
      const statusBadge = hasUpd
        ? `<span class="badge badge-prepared">发现新版本 v${esc(checkData.latest_version)}</span>`
        : `<span class="badge badge-done">已是最新版本</span>`;
      const assetLine = asset
        ? `${esc(asset.name)} (${esc(fmtBytes(asset.size))}) · ${checkData.sha256_available ? "含 SHA-256 校验" : "未附带 SHA256SUMS.txt"}`
        : "当前发布页暂无匹配本系统的安装包";
      const notesHtml = checkData.release_notes
        ? `<div style="margin-top:10px;"><div class="kv-label">更新说明</div><div class="update-notes-box">${esc(checkData.release_notes)}</div></div>`
        : "";
      box.innerHTML = `
        <div class="detail-grid">
          <div><div class="kv-label">当前版本</div><div class="kv-val">v${esc(checkData.current_version)}</div></div>
          <div><div class="kv-label">远端最新版本</div><div class="kv-val">v${esc(checkData.latest_version)} ${statusBadge}</div></div>
          <div><div class="kv-label">更新源</div><div class="kv-val">${esc(checkData.repo || checkData.manifest_url || "-")}</div></div>
          <div><div class="kv-label">匹配安装包</div><div class="kv-val">${assetLine}</div></div>
        </div>
        ${checkData.message ? `<div class="muted" style="margin-top:8px;">${esc(checkData.message)}</div>` : ""}
        ${notesHtml}`;

      const relHref = safeExternalHref(checkData.release_url);
      if (btnRel && relHref) {
        btnRel.setAttribute("href", relHref);
        btnRel.classList.remove("hidden");
      }
      if (hasUpd) {
        if (btnSkip) btnSkip.classList.remove("hidden");
        if (btnDl && asset && checkData.sha256_available && (!downloadData || !["downloading", "verifying", "ready", "applying"].includes(downloadData.status))) {
          btnDl.classList.remove("hidden");
        }
      }
    }

    if (downloadData && downloadData.status && downloadData.status !== "idle") {
      if (progBox) progBox.classList.remove("hidden");
      const pct = Math.max(0, Math.min(100, Number(downloadData.percent || 0)));
      if (progBar) progBar.style.width = `${pct}%`;
      if (downloadData.status === "downloading") {
        if (progTitle) progTitle.textContent = `正在下载 ${downloadData.filename || ""}...`;
        if (progMeta) progMeta.textContent = `${fmtBytes(downloadData.downloaded_bytes)} / ${fmtBytes(downloadData.total_bytes)} (${pct.toFixed(1)}%)`;
      } else if (downloadData.status === "verifying") {
        if (progTitle) progTitle.textContent = "下载完成，正在核验 SHA-256 完整性...";
        if (progMeta) progMeta.textContent = "100%";
      } else if (downloadData.status === "ready") {
        if (progTitle) progTitle.textContent = `✅ 已通过 SHA-256 校验，可随时安装：${downloadData.filename || ""}`;
        if (progMeta) progMeta.textContent = `SHA-256: ${String(downloadData.sha256 || "").slice(0, 16)}...`;
        if (btnApply) btnApply.classList.remove("hidden");
      } else if (downloadData.status === "applying") {
        if (progTitle) progTitle.textContent = "正在执行无损更新...";
        if (progMeta) progMeta.textContent = "请稍候";
      } else if (downloadData.status === "applied") {
        if (progTitle) progTitle.textContent = "✅ 更新已应用，请重新打开工作台以启用新版本";
        if (progMeta) progMeta.textContent = "完成";
      } else if (downloadData.status === "error") {
        if (progTitle) progTitle.textContent = `❌ 更新中止：${downloadData.error || "未知错误"}`;
        if (progMeta) progMeta.textContent = "已拦截";
        if (btnDl && checkData?.has_update && checkData?.asset) btnDl.classList.remove("hidden");
      }
    } else if (progBox) {
      progBox.classList.add("hidden");
    }
  }

  async function refreshUpdateCheck(force = false, silent = false) {
    try {
      const [chk, st] = await Promise.all([
        api(`/api/update/check?force=${force ? "true" : "false"}`),
        api("/api/update/status"),
      ]);
      lastUpdateCheck = chk;
      const btn = $("btnOpenUpdate");
      if (btn && chk.ok && chk.has_update && !chk.skipped) {
        btn.textContent = `⬆ 发现新版本 v${chk.latest_version}`;
        btn.className = "btn btn-update-ready";
        if (silent) {
          toast(`发现新版本 v${chk.latest_version}，点击顶部「发现新版本」可查看说明并选择是否下载更新`);
        }
      } else if (btn) {
        btn.textContent = "🔄 检查更新";
        btn.className = "btn btn-secondary";
      }
      renderUpdateModal(chk, st.download, st.config);
      return chk;
    } catch (err) {
      if (!silent) toast(`检查更新失败: ${err.message}`, "err");
      return null;
    }
  }

  function startUpdatePoll() {
    if (updatePollTimer) return;
    updatePollTimer = setInterval(async () => {
      try {
        const st = await api("/api/update/status");
        renderUpdateModal(lastUpdateCheck || st.last_check, st.download, st.config);
        if (!["downloading", "verifying", "applying"].includes(st.download?.status)) {
          clearInterval(updatePollTimer);
          updatePollTimer = null;
          if (st.download?.status === "ready") {
            toast("更新包已下载并通过 SHA-256 校验，可点击「立即无损安装更新」");
          } else if (st.download?.status === "error") {
            toast(`下载校验失败: ${st.download.error}`, "err");
          }
        }
      } catch (_) {}
    }, 600);
  }

  bindOpt("btnOpenUpdate", "click", async () => {
    $("updateModal")?.classList.remove("hidden");
    await refreshUpdateCheck(true, false);
  });
  bindOpt("btnCloseUpdate", "click", () => $("updateModal")?.classList.add("hidden"));
  bindOpt("btnCheckUpdateNow", "click", () => refreshUpdateCheck(true, false));
  bindOpt("btnSkipUpdate", "click", async () => {
    const ver = lastUpdateCheck?.latest_version;
    if (!ver) return;
    try {
      await api("/api/update/skip", { method: "POST", body: JSON.stringify({ version: ver }) });
      toast(`已忽略 v${ver} 更新提示`);
      await refreshUpdateCheck(false, false);
    } catch (err) { toast(`操作失败: ${err.message}`, "err"); }
  });
  bindOpt("btnDownloadUpdate", "click", async () => {
    try {
      const res = await api("/api/update/download", { method: "POST" });
      renderUpdateModal(lastUpdateCheck, res.download, null);
      startUpdatePoll();
      toast("已开始下载更新包（完成后自动核验 SHA-256）");
    } catch (err) { toast(`启动下载失败: ${err.message}`, "err"); }
  });
  bindOpt("btnApplyUpdate", "click", async () => {
    try {
      toast("正在应用已校验的更新包...");
      const res = await api("/api/update/apply", { method: "POST" });
      toast(res.message || "更新已应用，请重启工作台");
      const st = await api("/api/update/status");
      renderUpdateModal(lastUpdateCheck, st.download, st.config);
    } catch (err) { toast(`安装更新失败: ${err.message}`, "err"); }
  });
  if ($("updateConfigForm")) {
    $("updateConfigForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await api("/api/update/config", {
          method: "POST",
          body: JSON.stringify({
            update_repo: $("updateRepoInput")?.value.trim() || "",
            update_manifest_url: $("updateManifestInput")?.value.trim() || "",
            update_check_enabled: Boolean($("updateAutoCheck")?.checked),
          }),
        });
        toast("更新源配置已保存");
        await refreshUpdateCheck(true, false);
      } catch (err) {
        toast(`保存更新源失败: ${err.message}`, "err");
      }
    });
  }

  $("btnRefreshDoctor").addEventListener("click", loadDoctor);
  if ($("btnOpenBrowser")) {
    $("btnOpenBrowser").addEventListener("click", async () => {
      try {
        const res = await api("/api/browser/open", { method: "POST" });
        toast(`已启动内置账号浏览器 (PID: ${res.pid})`);
      } catch (err) {
        toast(`启动浏览器失败：${err.message}`, "err");
      }
    });
  }
  $("btnRefreshJobs").addEventListener("click", refreshJobs);

  drawCanvas();
  loadDoctor();
  refreshJobs();
  setTimeout(() => { refreshUpdateCheck(false, true); }, 2000);
})();
