"""MV shot repair & performance prompt builder adhering to `需求规范.md`.

Maps smile level (0–3), role rules, lip-sync & sustained long-note directives,
and explicit `@视频1` / `@图片1` asset responsibilities into a paste-ready
Chinese prompt for Google Flow (`Omni 1.2 Flash · 720p · 素材`) and other
video-to-video restoration platforms.
"""

from __future__ import annotations

from dataclasses import dataclass

SMILE_SPECS: dict[int, str] = {
    0: "不微笑：嘴角自然平放，面部放松，目光专注。",
    1: "一分微笑：嘴角极轻微上扬，主要从眼神看出温度。",
    2: "二分微笑：嘴角轻扬，面颊略抬，眼尾柔和，笑意清楚而克制。",
    3: "三分微笑：笑意更明显，双颊自然提起，眼睛明亮，嘴形随吐字灵活变化。",
}


@dataclass(slots=True)
class MvPromptParams:
    video_label: str = "@视频1"
    image_label: str = "@图片1"
    video_filename: str = ""
    image_filename: str = ""
    target_subject: str = "画面中的目标人物"
    repair_area: str = "人脸五官、眉眼、肤质、唇缘与下颌轮廓"
    smile_level: int = 2
    emotion_note: str = "情绪平和中性、温暖克制"
    lyrics: str = ""
    timing_note: str = ""
    has_long_note: bool = False
    is_outro_relaxed: bool = False
    visual_only_preserve_mouth: bool = False
    keep_context: str = (
        "原片景别、构图、固定机位（不推拉、不变焦、不裁切）、人物朝向与轻微身体律动、"
        "手持麦克风或乐器的手势与自然遮挡、原有服装领口细节、舞台与环境背景及光影"
    )
    extra_notes: str = ""


_FLOW_TRIGGER_REPLACEMENTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        (
            "纯黑色方框",
            "黑色方框",
            "纯黑方框",
            "纯黑框",
            "黑方框",
            "黑框",
            "纯绿色方框",
            "绿色方框",
            "纯绿方框",
            "纯绿框",
            "绿方框",
            "绿框",
        ),
        "画面局部遮挡区域",
    ),
    (
        (
            "双唇爆破音",
            "唇部爆破音",
            "唇部爆破",
            "爆破音",
            "爆破",
        ),
        "双唇轻合蓄力后自然张开",
    ),
)


def sanitize_flow_prompt(prompt: str) -> tuple[str, list[str]]:
    """Replace Flow `as29s [5]` cloud-retraction trigger words and append mandatory clarity & audio locks."""
    text = (prompt or "").strip()
    warnings: list[str] = []
    for triggers, replacement in _FLOW_TRIGGER_REPLACEMENTS:
        for term in triggers:
            if term in text:
                text = text.replace(term, replacement)
                warnings.append(f"已脱敏替换 Flow 易撤回触发词 {term!r} -> {replacement!r}")
    # Prevent awkward double suffix like "画面局部遮挡区域区域" when source wrote "黑框区域"
    text = text.replace("画面局部遮挡区域区域", "画面局部遮挡区域")

    if not text:
        return (
            "让画面变清晰，恢复自然清晰的五官与细节纹理，消除模糊虚焦；保持原视频原音频、节奏与口型同步不变。",
            warnings,
        )

    additions: list[str] = []
    if not any(k in text for k in ("变清晰", "清晰度", "高清", "sharp", "clarity", "detail enhancement")):
        additions.append("让画面变清晰，恢复自然清晰的五官与肤质纹理，消除模糊虚焦")
    if not any(k in text for k in ("原音频", "原音轨", "原音", "original audio", "audio unchanged")):
        additions.append("保持原视频原音频、节奏与口型同步不变")
    if additions:
        text = text + "\n" + "；".join(additions) + "。"
    return text, warnings


def ensure_clarity_and_audio_prompt(prompt: str) -> str:
    """Guarantee every video-patch prompt is sanitized and includes clarity enhancement & original-audio lock."""
    cleaned, _warnings = sanitize_flow_prompt(prompt)
    return cleaned


def build_reference_image_prompt(
    *,
    smile_level: int = 2,
    emotion_note: str = "情绪平和中性、温暖克制",
    keep_context: str = (
        "完全保持同一位人物的原本脸型、五官比例、发际线、发型、肤色、原有服装领口、"
        "手持物品或麦克风位置与手势、以及原有环境背景和光影不变"
    ),
) -> str:
    """Prompt for 0-credit Nano Banana HD clarity reference (`@图片1`)."""
    smile_desc = SMILE_SPECS.get(int(smile_level), SMILE_SPECS[2])
    return (
        f"高清人像画质修复参考图。{keep_context}。"
        "仅提升人脸区域细节清晰度：恢复自然真实的皮肤纹理、清晰眉眼、眼神光、自然唇缘与下颌轮廓，"
        "避免过度磨皮、塑胶感或改变人物身份与头身角度。"
        f"人物{emotion_note}，{smile_desc}保留真实暗部与麦克风对嘴角下颌的自然遮挡，无新增元素、无文字、无水印。"
    )


def build_mv_patch_prompt(params: MvPromptParams) -> str:
    """Build a compliant Chinese MV restoration prompt per `需求规范.md`."""
    smile_desc = SMILE_SPECS.get(int(params.smile_level), SMILE_SPECS[2])
    v_tag = f"{params.video_label}（《{params.video_filename}》）" if params.video_filename else params.video_label
    i_tag = f"{params.image_label}（《{params.image_filename}》）" if params.image_filename else params.image_label

    lines: list[str] = [
        (
            f"以 {v_tag} 为修复底片，{i_tag} 作为人物长相和清晰度参考。"
            f"仅修复{params.target_subject}的{params.repair_area}，清除原有模糊与低清涂抹感，"
            "恢复自然肤质、清晰眉眼、自然唇缘与下颌轮廓；连续帧中五官比例、肤色、光影和清晰度保持稳定，避免脸型漂移、闪烁和过度磨皮。"
        ),
        (
            f"人物整体{params.emotion_note}，始终带{smile_desc}"
            "保持面部松弛自然，避免全程僵硬固定笑脸、瞪眼、皱眉或夸张摇头；视线优先沿用原片。"
        ),
    ]

    mouth_parts: list[str] = [
        "严格跟随 @视频1 的原音节奏与原有头部动作，按字头、重音、停顿和收尾呈现自然准确的唇形与下颌动作，保留需要闭唇的字，不增加音节，不擅自更改演唱内容。"
    ]
    if params.has_long_note:
        mouth_parts.append(
            "句尾长拖音进入时一次自然打开，保持同一个元音形态，随气息仅有细微变化；原音未结束时不提前闭嘴，不反复开合。"
        )
    if params.is_outro_relaxed:
        mouth_parts.append(
            "演唱收尾进入尾奏后唇部自然收合放松，保持平和柔和的二分微笑望向前方。"
        )
    if params.timing_note.strip():
        mouth_parts.append(params.timing_note.strip())
    lines.append("".join(mouth_parts))

    if params.visual_only_preserve_mouth:
        lines = [
            (
                f"以上传的参考视频（{v_tag}）为画面修复底片，参考上传的高清人像图（{i_tag}）的面部细节清晰度与五官质感。"
                "仅提升画面中央持麦克风男士面部的画质清晰度，消除原有模糊与低清涂抹感，"
                "恢复自然皮肤纹理、清晰眉眼、眼神光、自然唇缘与下颌轮廓；连续帧中五官比例、肤色与光影保持稳定一致，避免闪烁和过度磨皮。"
            ),
            (
                f"人物整体{params.emotion_note}，带{smile_desc}"
                "保持面部松弛自然，视线优先沿用原片。"
            ),
            (
                "任务仅涉及画面画质修复并保留原音：完全沿用原视频原有的演唱口型节奏、头部微动与自然视线，不改动语音与演唱内容。"
                "保留手持麦克风或乐器的手势与自然遮挡，保留原有服装领口、环境背景与光影。"
                "原音轨与时长不变，固定机位不推拉、不裁切，不添加文字或水印。"
            ),
        ]
        if params.extra_notes.strip():
            lines.append(params.extra_notes.strip())
        return "\n\n".join(lines)

    lines.append(
        f"保留真实暗部、麦克风和手部的自然遮挡。保留{params.keep_context}。"
        "原音轨、音量、节奏与时长完全不变。禁止擅自裁切放大或补镜头，不添加字幕或水印。"
    )

    if params.extra_notes.strip():
        lines.append(params.extra_notes.strip())

    if params.lyrics.strip():
        lines.append(f"对齐参考歌词（以原音实际时机为准）：{params.lyrics.strip()}")

    return "\n\n".join(lines)
