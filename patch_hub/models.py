"""Pydantic v2 data contracts, enums, FlowPatch V9.1 recipe, and strict Huohu schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import re
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# 4.1 Core Enums & Typed Prep Coordinates
# ---------------------------------------------------------------------------


class PatchMode(str, Enum):
    GREEN_FACE = "green_face"
    GREEN_BOX = "green_box"
    BLACK_BOX = "black_box"
    CUSTOM_BOX = "custom_box"
    HEAD_BLUR_DEPTH = "head_blur_depth"
    SMART_SEG = "smart_seg"
    EFFECT_ONLY = "effect_only"
    MV_REFACE = "mv_reface"
    CLEAN_LEAD_BLUR = "clean_lead_blur"


class ComposeEngine(str, Enum):
    AUTO = "auto"
    FLOWPATCH_V9 = "flowpatch_v9"
    XIUFU = "xiufu"
    EFFECT_ONLY = "effect_only"


class EffectType(str, Enum):
    ALPHA_DEFRINGE_OVERLAY = "alpha_defringe_overlay"
    MASK_REPLACE_BLEND = "mask_replace_blend"
    BLUR_OR_BOX_MASK = "blur_or_box_mask"


class DeliveryMode(str, Enum):
    LOCAL = "local"
    CLOUD = "cloud"
    BOTH = "both"


class JobStatus(str, Enum):
    CREATED = "created"
    PREPARED = "prepared"
    AWAITING_GENERATE_CONFIRM = "awaiting_generate_confirm"
    GENERATING = "generating"
    DOWNLOADED = "downloaded"
    COMPOSING = "composing"
    AWAITING_PREVIEW_CONFIRM = "awaiting_preview_confirm"
    MASTERING = "mastering"
    DONE = "done"
    PAUSED_HUMAN_ACTION = "paused_human_action"
    FAILED = "failed"


class RoiRect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float = Field(ge=0.0)
    y: float = Field(ge=0.0)
    w: float = Field(gt=0.0)
    h: float = Field(gt=0.0)
    normalized: bool = False

    @model_validator(mode="after")
    def _validate_bounds(self) -> "RoiRect":
        if self.normalized:
            if self.x > 1.0 or self.y > 1.0 or self.w > 1.0 or self.h > 1.0:
                raise ValueError("Normalized ROI coordinates must be within [0.0, 1.0]")
            if self.x + self.w > 1.0 + 1e-6 or self.y + self.h > 1.0 + 1e-6:
                raise ValueError("Normalized ROI x+w and y+h must not exceed 1.0")
        return self


class RoiKeyframe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame: int = Field(ge=0)
    x: float = Field(ge=0.0)
    y: float = Field(ge=0.0)
    w: float = Field(gt=0.0)
    h: float = Field(gt=0.0)
    normalized: bool = False

    @model_validator(mode="after")
    def _validate_bounds(self) -> "RoiKeyframe":
        if self.normalized:
            if self.x > 1.0 or self.y > 1.0 or self.w > 1.0 or self.h > 1.0:
                raise ValueError("Normalized keyframe ROI coordinates must be within [0.0, 1.0]")
            if self.x + self.w > 1.0 + 1e-6 or self.y + self.h > 1.0 + 1e-6:
                raise ValueError("Normalized keyframe ROI x+w and y+h must not exceed 1.0")
        return self


class SmartSegOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seg_platform: str | None = None
    max_sec: float | None = Field(default=None, gt=0.0)
    overlap_sec: float | None = Field(default=None, ge=0.0)
    cuts: list[int | float] | None = None


class PrepSegment(BaseModel):
    index: int = Field(default=0, ge=0)
    start_frame: int = Field(default=0, ge=0)
    end_frame: int = Field(default=0, ge=0)
    start_sec: float = Field(default=0.0, ge=0.0)
    end_sec: float = Field(default=0.0, ge=0.0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    overlap_prev_sec: float = Field(default=0.0, ge=0.0)
    video_path: str | None = None
    keyframes: list[str] = Field(default_factory=list)
    clean_keyframes: list[str] = Field(default_factory=list)
    box_norm: list[float] | None = None
    box_px: list[int] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RouteDecision(BaseModel):
    engine: ComposeEngine
    reason: str
    factors: dict[str, Any] = Field(default_factory=dict)


class PatchStrategyTier(BaseModel):
    tier: int = Field(ge=1, le=3)
    name: str
    description: str
    patch_mode: PatchMode
    keep_agent: bool = False
    roi_expand_ratio: float = Field(default=1.0, ge=1.0, le=2.0)
    backoff_range_sec: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    mask_color_hex: str | None = None
    copies: int = Field(default=1, ge=1, le=4)
    prompt_hint: str = ""
    trigger_condition: str = ""


class ShotDiagnosis(BaseModel):
    master_path: str
    width: int
    height: int
    fps: float
    fps_str: str
    frames: int
    duration_sec: float
    has_audio: bool
    audio_source_path: str | None = None

    # Resolution & frame rate recommendations
    target_width: int
    target_height: int
    target_res_label: str = "4k"
    fps_24_decimate: bool = False
    decimate_reason: str = ""

    # Face tracking & alignment
    face_count: int = 0
    face_boxes: list[dict[str, Any]] = Field(default_factory=list)
    multi_singer_align: bool = False
    face_detector_backend: str = "yunet_inprocess"

    # Beat-lock audio transient analysis
    beat_lock_recommended: bool = False
    beat_strength: float = 0.0
    beat_count: int = 0
    estimated_bpm: float | None = None
    beat_times_sec: list[float] = Field(default_factory=list)

    # Recommended config & 3-tier escalation ladder
    recommended_patch_mode: PatchMode = PatchMode.CLEAN_LEAD_BLUR
    recommended_compose_engine: ComposeEngine = ComposeEngine.FLOWPATCH_V9
    recommended_aspect: str = "16:9"
    recommended_duration_sec: int = 6
    recommended_copies: int = 1
    recommended_prompt: str = ""
    recommended_reference_frame: int = 0
    recommended_reference_image: str | None = None
    clean_lead_in_sec: float = 0.35
    clean_lead_out_sec: float = 0.25
    large_motion_detected: bool = False
    risk_flags: list[str] = Field(default_factory=list)
    summary: str = ""
    escalation_ladder: list[PatchStrategyTier] = Field(default_factory=list)


class PrepResult(BaseModel):
    media_info: dict[str, Any] = Field(default_factory=dict)
    keyframes: list[str] = Field(default_factory=list)
    clean_keyframes: list[str] = Field(default_factory=list)
    segments: list[PrepSegment] = Field(default_factory=list)
    face_tracks_path: str | None = None
    depth_paths: list[str] = Field(default_factory=list)
    prep_manifest_path: str


class ComposeResult(BaseModel):
    engine_used: str
    output_path: str | None = None
    preview_files: list[str] = Field(default_factory=list)
    recipe_path: str | None = None
    audit_path: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class VerifyResult(BaseModel):
    ok: bool
    verifier: Literal["verify_v9", "xiufu_qc", "effect_qc"]
    report_path: str
    summary: dict[str, Any] = Field(default_factory=dict)
    preview_files: list[str] = Field(default_factory=list)


class PatchFrameAuditItem(BaseModel):
    patch_path: str
    effective_path: str
    repaired: bool = False
    repaired_path: str | None = None
    actual_frames: int = 0
    expected_frames: int = 0
    actual_fps: float = 0.0
    expected_fps: float = 0.0
    has_audio: bool = False
    missing_frames: int = 0
    pts_gaps: list[dict[str, Any]] = Field(default_factory=list)
    frozen_jumps: list[int] = Field(default_factory=list)
    interpolated_frames: int = 0
    status: Literal["ok", "repaired", "warning", "error"] = "ok"
    warnings: list[str] = Field(default_factory=list)
    elapsed_ms: float = 0.0


class PatchFrameAuditReport(BaseModel):
    job_id: str
    auto_interpolate: bool = True
    ok: bool = True
    repaired_any: bool = False
    total_patches: int = 0
    total_missing_frames: int = 0
    total_pts_gaps: int = 0
    total_frozen_jumps: int = 0
    total_interpolated_frames: int = 0
    warnings: list[str] = Field(default_factory=list)
    items: list[PatchFrameAuditItem] = Field(default_factory=list)


class JobRecord(BaseModel):
    job_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    status: JobStatus = JobStatus.CREATED

    master_path: str
    donor_path: str | None = None
    backdrop_ref: str | None = None
    reference_image_path: str | None = None
    audio_source_path: str | None = None
    shot_label: str | None = None
    colocate_output: bool = False
    auto_interpolate_patches: bool = True
    patch_subdir_name: str = "补丁"
    prep_subdir_name: str = "备料"
    fps_24_decimate: bool = False
    keep_agent: bool = False

    patch_mode: PatchMode = PatchMode.GREEN_FACE
    compose_engine: ComposeEngine = ComposeEngine.AUTO
    resolved_engine: ComposeEngine | None = None
    route_reason: str | None = None
    effect_type: EffectType | None = None

    roi: RoiRect | None = None
    roi_keyframes: list[RoiKeyframe] = Field(default_factory=list)
    smart_seg: SmartSegOptions | None = None
    box_color: list[int] | None = None
    blur_sigma: float = Field(default=7.0, ge=0.0)
    feather_px: float = Field(default=18.0, ge=0.0)
    enable_depth: bool = False

    face_mode: Literal["auto", "jaw", "mouth"] = "auto"
    sam_model: Literal["tiny", "base-plus"] = "tiny"
    target_platform: str = "flow"
    delivery_mode: DeliveryMode = DeliveryMode.BOTH
    upload_to_drive: bool | None = None
    drive_folder: str | None = None
    prompt: str = ""

    confirm_before_generate: bool = True
    confirm_before_master: bool = True
    generate_confirmed: bool = False
    master_confirmed: bool = False

    human_action_reason: str | None = None
    human_action_instructions: str | None = None
    pre_pause_status: JobStatus | None = None
    error_message: str | None = None

    # SmartRouter signals
    segment_count: int = Field(default=1, ge=0)
    has_overlapping_segments: bool = False
    need_lossless_verify: bool = True
    need_defringe: bool = True
    need_complex_color_or_seam_solve: bool = False
    has_backdrop_or_bright_wall: bool = False

    # Stage artifacts & results
    media_info: dict[str, Any] = Field(default_factory=dict)
    prep_result: PrepResult | None = None
    patch_files: list[str] = Field(default_factory=list)
    huohu_batch_id: str | None = None
    huohu_task_ids: list[str] = Field(default_factory=list)
    huohu_payload: dict[str, Any] | None = None
    cloud_sync: dict[str, Any] = Field(default_factory=dict)
    drive_status: str | None = None
    drive_view_url: str | None = None
    drive_download_url: str | None = None
    drive_folder_url: str | None = None
    cloud_video_url: str | None = None
    compose_result: ComposeResult | None = None
    verify_result: VerifyResult | None = None

    history: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @field_validator("box_color")
    @classmethod
    def _validate_box_color(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        if len(v) != 3 or any(c < 0 or c > 255 for c in v):
            raise ValueError("box_color must be a 3-element RGB list with values in 0..255")
        return list(v)


# ---------------------------------------------------------------------------
# 4.2 FlowPatch V9.1 Recipe Contract
# ---------------------------------------------------------------------------


class FlowPatchV91Options(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sam: Literal["tiny", "base-plus"] = "tiny"
    face: Literal["auto", "jaw", "mouth"] = "auto"
    incremental: bool = True
    defringe: bool = True
    no_extrapolate: bool = True
    cache_gb: int = Field(default=6, ge=0, le=256)
    preview_frames: list[int] | None = Field(default=None, max_length=12)
    masks: list[dict[str, Any]] = Field(default_factory=list)
    registration: list[dict[str, Any]] = Field(default_factory=list)


class FlowPatchRecipeV91(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flowpatch_recipe: Literal["9.1"] = "9.1"
    master: str
    patches: list[str] = Field(default_factory=list)
    backdrop_ref: str | None = None
    enable_patch: bool = True
    enable_backdrop: bool = False
    backdrop_mode: Literal["optical-screen", "screen-quad"] = "optical-screen"
    skin_harmonize: bool = True
    target_res: Literal["4k", "native", "1080p", "8k"] = "native"
    codec: Literal["auto", "main10-hq", "main10-cq", "prores-hq", "lossless"] = "lossless"
    feather: float = 18.0
    upper_ratio: float = 0.72
    prompt: str = ""
    roto_mask: str | None = None
    screen_color: Literal["auto", "blue", "green"] = "auto"
    out: str | None = None
    options: FlowPatchV91Options = Field(default_factory=FlowPatchV91Options)


# ---------------------------------------------------------------------------
# 4.3 bam_submit_tasks Strict Per-Platform Schemas
# ---------------------------------------------------------------------------

_FLOW_DURATION_RE = re.compile(r"^(\d+)\s*秒?$")


def _parse_flow_duration_seconds(val: int | str) -> int:
    if isinstance(val, bool):
        raise ValueError("duration cannot be boolean")
    if isinstance(val, int):
        sec = val
    elif isinstance(val, str):
        m = _FLOW_DURATION_RE.match(val.strip())
        if not m:
            raise ValueError(f"Invalid Flow duration format: {val!r}")
        sec = int(m.group(1))
    else:
        raise ValueError("Invalid Flow duration type")
    if not (3 <= sec <= 15):
        raise ValueError(f"Flow duration must be between 3 and 15 seconds, got {sec}")
    return sec


def _parse_colab_duration_seconds(val: int | float | str) -> float:
    if isinstance(val, bool):
        raise ValueError("duration cannot be boolean")
    sec = float(val)
    if not (1.0 <= sec <= 30.0):
        raise ValueError(f"Colab/RunningHub duration must be between 1 and 30 seconds, got {sec}")
    return sec


FlowAspect = Literal["9:16", "16:9", "竖版", "横版", "竖屏", "横屏"]
NanoBananaAspect = Literal["16:9", "4:3", "1:1", "3:4", "9:16"]
DreaminaAspect = Literal["9:16", "16:9", "1:1", "4:3", "3:4", "21:9"]
HiggsfieldAspect = Literal["16:9", "9:16", "21:9", "1:1", "4:3", "3:4", "auto"]
HiggsfieldModel = Literal["cinema_studio", "seedance_20", "kling_26", "wan_25", "veo_31", "happy_wan"]
ColabAspect = Literal["9:16", "16:9", "1:1", "2:3", "3:2", "3:4", "4:3", "21:9"]
MusesAspect = Literal["9:16", "16:9"]
GptAspect = Literal["自动", "1:1", "2:3", "3:2", "9:16", "16:9"]


class HuohuFlowSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    prompt: str
    image: str | None = None
    endImage: str | None = None
    images: list[str] | None = Field(default=None, max_length=4)
    videos: list[str] | None = Field(default=None, max_length=2)
    duration: int | str | None = None
    aspect: FlowAspect | None = None
    resolution: Literal["720p", "360p"] | None = None
    footage: Literal["帧", "素材"] | None = None
    copies: int | None = Field(default=None, ge=1, le=4)
    keepAgent: bool | None = None

    @field_validator("duration")
    @classmethod
    def _val_duration(cls, v: int | str | None) -> int | str | None:
        if v is not None:
            _parse_flow_duration_seconds(v)
        return v


class HuohuFlowSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: Literal["flow"] = "flow"
    batchName: str | None = None
    deliveryMode: DeliveryMode | None = None
    uploadToDrive: bool | None = None
    autoSendToReview: bool | None = None
    driveFolder: str | None = None
    model: Literal["Omni 1.2 Flash", "Veo 3.1 - Lite"] | None = None
    aspect: FlowAspect | None = None
    resolution: Literal["720p", "360p"] | None = None
    duration: int | str | None = None
    footage: Literal["帧", "素材"] | None = None
    copies: int | None = Field(default=None, ge=1, le=4)
    keepAgent: bool | None = None
    prompt: str | None = None
    image: str | None = None
    images: list[str] | None = Field(default=None, max_length=4)
    segments: list[HuohuFlowSegment] | None = None

    @field_validator("duration")
    @classmethod
    def _val_duration(cls, v: int | str | None) -> int | str | None:
        if v is not None:
            _parse_flow_duration_seconds(v)
        return v

    @model_validator(mode="after")
    def _validate_veo_image_limits(self) -> "HuohuFlowSubmission":
        if self.model == "Veo 3.1 - Lite":
            if self.images is not None and len(self.images) > 3:
                raise ValueError("Veo 3.1 - Lite supports at most 3 images")
            for seg in self.segments or []:
                if seg.images is not None and len(seg.images) > 3:
                    raise ValueError("Veo 3.1 - Lite segment supports at most 3 images")
        return self


class HuohuNanoBananaSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    prompt: str
    image: str | None = None
    images: list[str] | None = Field(default=None, max_length=4)
    aspect: NanoBananaAspect | None = None
    resolution: Literal["720", "2k"] | None = None
    copies: int | None = Field(default=None, ge=1, le=4)


class HuohuNanoBananaSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: Literal["nanobanana"] = "nanobanana"
    batchName: str | None = None
    deliveryMode: DeliveryMode | None = None
    uploadToDrive: bool | None = None
    autoSendToReview: bool | None = None
    driveFolder: str | None = None
    model: Literal[
        "Nano Banana 3",
        "Nano Banana 2.1",
        "Nano Banana 2 Lite",
        "Nano Banana Pro",
    ] | None = None
    resolution: Literal["720", "2k"] | None = None
    aspect: NanoBananaAspect | None = None
    copies: int | None = Field(default=None, ge=1, le=4)
    prompt: str | None = None
    image: str | None = None
    images: list[str] | None = Field(default=None, max_length=4)
    segments: list[HuohuNanoBananaSegment] | None = None


class HuohuDreaminaSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    prompt: str
    image: str | None = None
    images: list[str] | None = Field(default=None, max_length=10)
    unlimited: bool | None = None
    duration: int | None = Field(default=None, ge=4, le=30)
    aspect: DreaminaAspect | None = None
    resolution: Literal["480p", "720p", "1080p", "2k", "4k"] | None = None
    copies: int | None = Field(default=None, ge=1, le=5)
    audio: str | None = None
    tts: dict[str, Any] | None = None


class HuohuDreaminaSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: Literal["dreamina"] = "dreamina"
    batchName: str | None = None
    deliveryMode: DeliveryMode | None = None
    uploadToDrive: bool | None = None
    autoSendToReview: bool | None = None
    driveFolder: str | None = None
    model: Literal["seedance_26_flash", "seedance_20_fast"] | None = None
    unlimited: bool = False
    aspect: DreaminaAspect | None = None
    resolution: Literal["480p", "720p", "1080p", "2k", "4k"] | None = None
    duration: int | None = Field(default=None, ge=4, le=30)
    copies: int | None = Field(default=None, ge=1, le=5)
    prompt: str | None = None
    image: str | None = None
    images: list[str] | None = Field(default=None, max_length=10)
    audio: str | None = None
    tts: dict[str, Any] | None = None
    segments: list[HuohuDreaminaSegment] | None = None

    @model_validator(mode="after")
    def _validate_model_bounds(self) -> "HuohuDreaminaSubmission":
        active_model = self.model or "seedance_26_flash"
        if active_model == "seedance_26_flash":
            if self.resolution is not None and self.resolution not in {"720p", "1080p"}:
                raise ValueError("seedance_26_flash resolution must be 720p or 1080p")
            for seg in self.segments or []:
                if seg.resolution is not None and seg.resolution not in {"720p", "1080p"}:
                    raise ValueError("seedance_26_flash segment resolution must be 720p or 1080p")
        else:  # seedance_20_fast
            if self.duration is not None and self.duration > 15:
                raise ValueError("seedance_20_fast duration must be 4..15 seconds")
            if self.images is not None and len(self.images) > 9:
                raise ValueError("seedance_20_fast supports at most 9 images")
            for seg in self.segments or []:
                if seg.duration is not None and seg.duration > 15:
                    raise ValueError("seedance_20_fast segment duration must be 4..15 seconds")
                if seg.images is not None and len(seg.images) > 9:
                    raise ValueError("seedance_20_fast segment supports at most 9 images")
        return self


class HuohuColabSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    prompt: str
    image: str | None = None
    images: list[str] | None = Field(default=None, min_length=1, max_length=9)
    duration: int | float | str | None = None
    aspect: ColabAspect | None = None
    start: float | None = None
    end: float | None = None
    audio: str | None = None
    tts: dict[str, Any] | None = None
    opt: bool | None = None

    @field_validator("duration")
    @classmethod
    def _val_duration(cls, v: int | float | str | None) -> int | float | str | None:
        if v is not None:
            _parse_colab_duration_seconds(v)
        return v


class HuohuColabSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: Literal["colab"] = "colab"
    batchName: str | None = None
    deliveryMode: DeliveryMode | None = None
    uploadToDrive: bool | None = None
    autoSendToReview: bool | None = None
    driveFolder: str | None = None
    module: Literal["multi", "mv"] = "multi"
    res: float | None = Field(default=None, ge=0.6, le=2.0)
    duration: int | float | str | None = None
    aspect: ColabAspect | None = None
    opt: bool = True
    prompt: str | None = None
    image: str | None = None
    images: list[str] | None = Field(default=None, min_length=1, max_length=9)
    audio: str | None = None
    tts: dict[str, Any] | None = None
    items: list[dict[str, Any]] | None = None
    segments: list[HuohuColabSegment] | None = None

    @field_validator("duration")
    @classmethod
    def _val_duration(cls, v: int | float | str | None) -> int | float | str | None:
        if v is not None:
            _parse_colab_duration_seconds(v)
        return v

    @model_validator(mode="after")
    def _validate_module_rules(self) -> "HuohuColabSubmission":
        if self.module == "multi":
            if self.audio is not None or self.tts is not None:
                raise ValueError("audio/tts are only allowed when module='mv' on colab")
            for seg in self.segments or []:
                if seg.audio is not None or seg.tts is not None:
                    raise ValueError("segment audio/tts are only allowed when module='mv' on colab")
        elif self.module == "mv":
            for seg in self.segments or []:
                if seg.images is not None and len(seg.images) > 6:
                    raise ValueError("colab mv supports 1..6 images per segment")
        return self


class HuohuRunningHubSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: Literal["runninghub"] = "runninghub"
    batchName: str | None = None
    deliveryMode: DeliveryMode | None = None
    uploadToDrive: bool | None = None
    autoSendToReview: bool | None = None
    driveFolder: str | None = None
    module: Literal["multi", "mv", "inf"] = "multi"
    res: float | None = Field(default=None, ge=0.6, le=2.0)
    duration: int | float | str | None = None
    aspect: ColabAspect | None = None
    opt: bool = True
    plus: bool = False
    prompt: str | None = None
    image: str | None = None
    images: list[str] | None = Field(default=None, min_length=1, max_length=9)
    audio: str | None = None
    tts: dict[str, Any] | None = None
    items: list[dict[str, Any]] | None = None
    segments: list[HuohuColabSegment] | None = None

    @field_validator("duration")
    @classmethod
    def _val_duration(cls, v: int | float | str | None) -> int | float | str | None:
        if v is not None:
            _parse_colab_duration_seconds(v)
        return v

    @model_validator(mode="after")
    def _validate_module_rules(self) -> "HuohuRunningHubSubmission":
        if self.module == "multi":
            if self.audio is not None or self.tts is not None:
                raise ValueError("audio/tts are only allowed when module is 'mv' or 'inf'")
            for seg in self.segments or []:
                if seg.audio is not None or seg.tts is not None:
                    raise ValueError("segment audio/tts are not allowed for module='multi'")
        elif self.module == "mv":
            for seg in self.segments or []:
                if seg.images is not None and len(seg.images) > 6:
                    raise ValueError("runninghub mv supports 1..6 images per segment")
        return self


class HuohuMusesSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    prompt: str
    image: str | None = None
    images: list[str] | None = Field(default=None, max_length=8)
    duration: int | None = Field(default=None, ge=4, le=30)
    aspect: MusesAspect | None = None


class HuohuMusesSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: Literal["muses"] = "muses"
    batchName: str | None = None
    deliveryMode: DeliveryMode | None = None
    uploadToDrive: bool | None = None
    autoSendToReview: bool | None = None
    driveFolder: str | None = None
    duration: int | None = Field(default=None, ge=4, le=30)
    aspect: MusesAspect | None = None
    images: list[str] | None = Field(default=None, max_length=8)
    image: str | None = None
    prompt: str | None = None
    segments: list[HuohuMusesSegment] | None = None


class HuohuGptSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    prompt: str
    image: str | None = None
    images: list[str] | None = Field(default=None, max_length=10)
    aspect: GptAspect | None = None
    copies: Literal[1] | None = None


class HuohuGptSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: Literal["gpt"] = "gpt"
    batchName: str | None = None
    deliveryMode: DeliveryMode | None = None
    uploadToDrive: bool | None = None
    autoSendToReview: bool | None = None
    driveFolder: str | None = None
    aspect: GptAspect | None = None
    images: list[str] | None = Field(default=None, max_length=10)
    image: str | None = None
    copies: Literal[1] = 1
    prompt: str | None = None
    segments: list[HuohuGptSegment] | None = None


class HuohuHiggsfieldSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    model: HiggsfieldModel | None = None
    mode: Literal["references", "keyframes"] | None = None
    prompt: str
    image: str | None = None
    startImage: str | None = None
    endImage: str | None = None
    images: list[str] | None = Field(default=None, max_length=10)
    video: str | None = None
    videos: list[str] | None = Field(default=None, max_length=2)
    audio: str | None = None
    tts: dict[str, Any] | None = None
    duration: int | None = Field(default=None, ge=2, le=45)
    aspect: HiggsfieldAspect | None = None
    resolution: Literal["480p", "720p", "1080p"] | None = None
    copies: int | None = Field(default=None, ge=1, le=4)
    generateAudio: bool | None = None


class HuohuHiggsfieldSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: Literal["higgsfield"] = "higgsfield"
    batchName: str | None = None
    deliveryMode: DeliveryMode | None = None
    uploadToDrive: bool | None = None
    autoSendToReview: bool | None = None
    driveFolder: str | None = None
    model: HiggsfieldModel | None = None
    mode: Literal["references", "keyframes"] | None = None
    aspect: HiggsfieldAspect | None = None
    resolution: Literal["480p", "720p", "1080p"] | None = None
    duration: int | None = Field(default=None, ge=2, le=45)
    copies: int | None = Field(default=None, ge=1, le=4)
    generateAudio: bool | None = None
    prompt: str | None = None
    image: str | None = None
    startImage: str | None = None
    endImage: str | None = None
    images: list[str] | None = Field(default=None, max_length=10)
    video: str | None = None
    videos: list[str] | None = Field(default=None, max_length=2)
    audio: str | None = None
    tts: dict[str, Any] | None = None
    segments: list[HuohuHiggsfieldSegment] | None = None


HuohuSubmission = Annotated[
    Union[
        HuohuFlowSubmission,
        HuohuNanoBananaSubmission,
        HuohuDreaminaSubmission,
        HuohuHiggsfieldSubmission,
        HuohuColabSubmission,
        HuohuRunningHubSubmission,
        HuohuMusesSubmission,
        HuohuGptSubmission,
    ],
    Field(discriminator="platform"),
]

_HUOHU_ADAPTER = TypeAdapter(HuohuSubmission)


def validate_huohu_payload(payload: dict[str, Any]) -> BaseModel:
    """Strictly validate a `bam_submit_tasks` payload against its platform schema."""
    return _HUOHU_ADAPTER.validate_python(payload)
