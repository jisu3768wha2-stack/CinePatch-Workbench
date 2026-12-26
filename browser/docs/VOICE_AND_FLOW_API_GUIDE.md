# 「火狐多账户管理」MCP 接口使用说明（Flow 视频 vs 生图 & 语音模块）

> 本文档面向通过 **MCP** 调用「火狐多账户管理」的 AI 客户端：只描述 MCP 工具名称、入参结构与接口边界，不涉及本机命令行操作，也不干涉调用方的具体业务用法。

---

## 一、Google Flow 双模块 MCP 接口（严格区分，禁止混用）

Google Flow 的**视频**与**生图**共用同一套 Google 账号池，但在 `bam_submit_tasks` 中属于**两个完全独立的 `platform`**（后台已做强校验，传错 `platform` 与 `model` 会直接报错提示）：

| 维度 | Flow 视频（仅视频） | Flow 生图 / Nano Banana（仅图片） |
| :--- | :--- | :--- |
| **MCP 工具** | `bam_submit_tasks` | `bam_submit_tasks` |
| **`platform`** | **`"flow"`** | **`"nanobanana"`** |
| **模型 (`model`)** | `Omni 1.2 Flash` / `Omni 1.1 Flash` / `Veo 3.1 - Lite` | `Nano Banana 2.1` / `Nano Banana Pro` / `Nano Banana 2 Lite` |
| **参考图 (`images`)** | 必填 **1～4 张**（Veo 最多 3 张） | 可选 **0～4 张**（0 张=文生图，1～4 张=图生图） |
| **比例 (`aspect`)** | `9:16` / `16:9`（默认 `9:16`） | `16:9` / `4:3` / `1:1` / `3:4` / `9:16`（默认 `16:9`） |
| **分辨率 (`resolution`)** | `720p` / `360p`（默认 `720p`） | `720`（0 点原图直下，默认） / `2k`（高清重塑） |
| **专有字段** | `footage`（`"帧"` / `"素材"`）、`duration`（`"3秒"`～`"15秒"`） | `copies`（`1`～`4` 张），**不使用 `footage` 与 `duration`** |

### MCP 调用示例 1：Flow 视频 (`platform: "flow"`)
```json
{
  "platform": "flow",
  "batchName": "flow_video_demo",
  "model": "Omni 1.2 Flash",
  "aspect": "9:16",
  "resolution": "720p",
  "duration": "8秒",
  "footage": "帧",
  "segments": [
    { "prompt": "...", "images": ["https://.../frame1.png"] }
  ]
}
```

### MCP 调用示例 2：Flow 生图 (`platform: "nanobanana"`)
```json
{
  "platform": "nanobanana",
  "batchName": "flow_image_demo",
  "model": "Nano Banana 2.1",
  "resolution": "720",
  "aspect": "9:16",
  "copies": 1,
  "segments": [
    { "prompt": "...", "images": ["https://.../ref1.jpg"] }
  ]
}
```

---

## 二、语音模块 MCP 接口（ElevenLabs Key 池 + 内置 Seed-VC v2）

语音模块通过以下 4 个 MCP 工具对外暴露（纯接口透传，音色与推理参数均由调用方自由决定）：

### 1. 查询状态与可用音色
- `bam_list_voices()`：返回 ElevenLabs 账号池剩余字符额度、常用音色列表，以及内置 `seed_vc` 模块是否就绪（`ready` / `gpuAvailable`）。
- `bam_list_accounts({ "platform": "elevenlabs" })`：查看 ElevenLabs Key 池逐条状态与剩余字符（返回内容自动脱敏，不暴露明文 Key）。

### 2. 管理 ElevenLabs 账号池
- `bam_manage_accounts({ "platform": "elevenlabs", "action": "import" | "check" | "enable" | "disable" | "remove", ... })`
  - 导入 Key：`action: "import"` + `text`（换行或 JSON）或 `keys` 数组
  - 检测额度：`action: "check"`
  - 启停/删除：`action: "enable" | "disable" | "remove"` + `ids: [...]`

### 3. 本地 ElevenLabs 配音 + 自动生成 `.srt` 字幕 (`bam_elevenlabs_tts`)
全程在本机后台进行 Key 池轮询、错误自动切号与 `/with-timestamps` 字符级时间戳对齐，自动落盘 `.mp3` 与 `.srt`（支持单条 `text` 或批量 `items`）：
```json
{
  "text": "Xin chào mọi người, hôm nay chúng ta cùng cầu nguyện bình an.",
  "voice": "Brian",
  "model_id": "eleven_v3",
  "stability": 0.5,
  "generateSrt": true,
  "seamlessSrt": false,
  "saveLocal": true,
  "batchFolder": "ElevenLabs配音/demo"
}
```

### 4. 执行语音转换 (`bam_voice_lock`)
- **ElevenLabs 引擎（`engine: "elevenlabs"`）**：自动从账号池轮询健康 Key 并控制单 Key 防并发
  ```json
  {
    "engine": "elevenlabs",
    "inputPath": "D:/video/seg1.mp4",
    "voice": "Brian",
    "model_id": "eleven_multilingual_sts_v2",
    "seed": 1001,
    "stability": 0.25,
    "similarity_boost": 0.68,
    "style": 0.0,
    "apply_eq": true,
    "outputPath": "D:/video/seg1_out.mp4"
  }
  ```
  > 支持单文件 `inputPath` 或多段 `segments: [...]`（多段可设 `concat: true/false`）；`voice` 可填常用名或任意 `voice_id`；`apply_eq` 可设 `false` 关闭后置滤波，或用 `eq_filter` 自定义滤波链。

- **Seed-VC v2 引擎（`engine: "seed_vc"`）**：直接调用软件内置集成的 Seed-VC v2 模块
  ```json
  {
    "engine": "seed_vc",
    "segments": ["D:/video/seg1.mp4", "D:/video/seg2.mp4"],
    "referencePath": "D:/video/ref_voice.wav",
    "diffusion_steps": 25,
    "intelligibility_cfg_rate": 0.7,
    "similarity_cfg_rate": 0.7,
    "convert_style": false,
    "keepFirstUntouched": false,
    "concat": true,
    "outputPath": "D:/video/merged_out.mp4"
  }
  ```
  > 省略 `referencePath` 时默认以 `segments[0]` 作为参考音色，可通过 `keepFirstUntouched: true/false` 自由控制第 1 段是否参与转换。
