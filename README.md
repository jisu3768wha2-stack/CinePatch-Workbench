# 影视补丁工作台 v1.0.0 (CinePatchWorkbench) — 视频局部精修与多账号 AI 协同工作台

> **快速查阅**：
> - 人类快速上手、双平台一键安装、远端自动更新、火狐直连与云端指南 → [使用说明书_快速上手与云端指南.md](./使用说明书_快速上手与云端指南.md)
> - AI 智能体 MCP 接入与诊片/合成规范 → [AI_AGENT_GUIDE.md](./AI_AGENT_GUIDE.md)
> - 本项目开源许可证（MIT License）→ [LICENSE](./LICENSE)
> - 第三方开源组件、AI 模型权重与商标合规清单 → [THIRD_PARTY_LICENSES.txt](./THIRD_PARTY_LICENSES.txt)

**影视补丁工作台 v1.0.0 (`CinePatchWorkbench`)** 将局部备料、多平台 AI 生成协同（Google Flow / Nano Banana / Dreamina 国际版 Seedance / Higgsfield / Colab H3 / RunningHub 国际版 / Muses / ChatGPT）与影视级 10-bit 4K/超 4K 无痕合成彻底融合为一个精炼、零冗余的**统一单引擎桌面工作台**，提供 **Windows x64 单文件原生图形安装包 (`.exe`)**、**macOS Apple Silicon 原生应用包 (`.app`)** 与**内置远端版本检测与用户可控热更新**。

---

## v1.0.0 核心亮点

### 1. 影视级第一代母片零色偏 `p010le` 直通与多分区色彩/遮罩精修
- **零 `swscale` 原生 `p010le` 10-bit 直通编码 (`engine/io_v4.py`)**：彻底根除 FFmpeg 7.1 `yuv420p10le -> p010le` 转换导致的洋红色偏，硬件编码器（`hevc_nvenc` / `hevc_videotoolbox` / `hevc_qsv` / `hevc_amf`）直接以 `p010le` 零色度重采样直通喂帧，配合显式 `bt709 tv` 元数据锁死第一代母片色彩（全通道 `|Δ| < 1.5/255`）。
- **SAM 2.1 前景保护 + 多分区 `3×4` 岭回归色彩匹配 (`patch_hub/core/mv_compositor.py`)**：结合形态学闭开运算、扫描线内部实心填充与引导滤波软边，彻底杜绝高光衣袖折痕空洞与边缘残影；同时内置 YuNet 进程内五官追踪与多人独立对齐。
- **防面条可靠性门控光流补帧 (`patch_hub/core/patch_frame_guard.py`)**：合成前自动检测补丁少帧、PTS 漏帧洞与冻帧突跳，对鼓槌/手指等高速非刚性挥动自动启用前后向一致性门控保护，消除 S 形弯曲伪影。
- **Flow 敏感词自动脱敏与拟人化节奏退避 (`mv_prompt_spec.py` & `huohu_client.py`)**：自动注入「让画面变清晰」与「保持原音频不变」，多批次提交内置拟人随机间隔与默认 `copies=1` 单抽省额度。

### 2. 远端版本检测与用户可控热更新 (`patch_hub/updater.py`)
- **自动提示、绝不强制静默更新**：工作台启动后静默检测 GitHub Releases 最新版本；有新版本时顶部高亮提示 **「⬆ 发现新版本 vX.Y.Z」**，由用户查看更新说明后自主选择「忽略此版本」或「下载更新」。
- **全程安全校验与秒级无损升级**：仅允许 HTTPS 白名单域名（防 SSRF 重定向校验）→ 流式下载并**强制核对 `SHA256SUMS.txt`** → 校验通过后由用户点击「立即无损安装更新」，几 MB 增量包数秒原地升级，**100% 保留用户 `projects/`、`user_data/`、PyTorch 运行库与 `config/settings.json`**。

### 3. 双平台单文件一键安装（无分卷）、无损升级与安全卸载
- **Windows 10 / 11 x64 单文件原生安装向导 (`CinePatchWorkbench_v1.0.0_Setup_Windows_x64.exe`，约 760 MB 单文件)**：
  - 内置完整 Python 3.13.12、OpenCV 5.0、FFmpeg 7.1、PyAV、FastAPI、SAM 2.1 Tiny/Base-Plus 与 YuNet 权重、以及官方原版 Mozilla Firefox ESR + `flow-ext.xpi v2.1.2`（含 **方案 A 局补帧格** 全套图标）。
  - 首次安装自动探测 NVIDIA GPU / CPU 并通过纯 Python 校验官方 SHA-256 装配 PyTorch 运行库（无损升级时自动复用已有 PyTorch，零重复下载）；默认安装至 `%LOCALAPPDATA%\Programs\CinePatchWorkbench`（免 UAC 管理员提权）。
  - 安装后提供原生无黑框启动器 **`CinePatchWorkbench.exe`** 与安全保护用户数据的 **`Uninstall_CinePatchWorkbench.exe`**。
- **macOS 14 / 15 / 26 Apple Silicon 原生应用包 (`CinePatchWorkbench_v1.0.0_macOS_AppleSilicon.zip`，约 432 MB 单文件)**：
  - 内含完整 **`CinePatchWorkbench.app`**（高清 Apple `.icns` 图标、ARM64 `Info.plist`、零 Windows 二进制污染）、**`Install_CinePatchWorkbench.command`**（自动清隔离属性、装配 ARM64 MPS `.venv` 与官方 Firefox ESR）以及 **`Uninstall_CinePatchWorkbench.command`**。

### 4. 全栈安全加固与 100% 开源版权/商标合规体系
- **纵深安全防护**：全套 159 项自动化回归与安全测试通过；KDBX 纯内存只读解析器（MIT，替代 GPL `pykeepass`）内置 Argon2/AES-KDF 算力上限、64 MiB 流式 GZip 防炸弹与 XML 实体注入拦截；本地 API 强制校验 `Host`、`X-PatchHub-Token` CSRF 令牌与 `Cache-Control: no-store`；云端审片台强制 MIME 白名单 + `CSP sandbox` 杜绝存储型 XSS；Windows 卸载器使用环境变量 + `-LiteralPath` 消除命令注入风险。
- **机器可核验开源合规 (`scripts/audit_compliance.py` & `GET /api/compliance`)**：自研代码全部采用 **MIT License**；随包模型（SAM 2.1 `Apache-2.0`、YuNet `MIT`、Haar `BSD-3-Clause`）均附精确 SHA-256 校验；自动生成 [SBOM_LICENSES.json](./SBOM_LICENSES.json) 与 `licenses/` 许可证全文。

---

## 快速安装与启动

### Windows 10 / 11 (x64 · CUDA / NVENC)
1. 从 [GitHub Releases](https://github.com/jisu3768wha2-stack/CinePatch-Workbench/releases/latest) 下载单文件安装包 **`CinePatchWorkbench_v1.0.0_Setup_Windows_x64.exe`**。
2. 双击按向导一键完成安装（已安装旧版时自动进入无损升级模式）。
3. 从桌面或开始菜单点击 **`影视补丁工作台`**（根目录 **`CinePatchWorkbench.exe`**）启动（无黑框，独立桌面窗口）；后续有新版本时直接在软件顶部点击 **「检查更新」** 即可在线无损迭代。
- **常用命令行 / 企业静默部署**：
  ```cmd
  CinePatchWorkbench.exe                               # 启动独立桌面应用窗口 (默认端口 19880)
  启动工作台_Windows.cmd doctor                        # 检查引擎、GPU/CUDA、SAM 2.1、YuNet 与火狐直连
  启动工作台_Windows.cmd serve                         # 仅启动本地 HTTP 服务 (127.0.0.1:19880)
  启动工作台_Windows.cmd test                          # 运行 pytest 全量回归与安全合规测试
  CinePatchWorkbench_v1.0.0_Setup_Windows_x64.exe /VERIFY
  CinePatchWorkbench_v1.0.0_Setup_Windows_x64.exe /S /D=D:\Tools\CinePatch
  ```

### macOS 14 / 15 / 26 (Apple Silicon M1–M4 · MPS / VideoToolbox)
1. 从 [GitHub Releases](https://github.com/jisu3768wha2-stack/CinePatch-Workbench/releases/latest) 下载 **`CinePatchWorkbench_v1.0.0_macOS_AppleSilicon.zip`** 并解压。
2. 双击 **`Install_CinePatchWorkbench.command`**，自动安装应用至 `/Applications/CinePatchWorkbench.app`、装配 ARM64 MPS 运行环境与官方 Mozilla Firefox ESR 并启动工作台。
3. 日常直接从 **「应用程序 / 启动台」** 点击图标启动；后续版本同样支持软件内一键远端更新。

---

## 目录结构

```text
CinePatch-Workbench/
├── CinePatchWorkbench.exe             # Windows x64 原生无窗口桌面启动器
├── 启动工作台_Windows.cmd             # Windows 命令行与桌面工作台入口
├── 启动工作台_macOS.command           # macOS 桌面窗口一键入口 (LF)
├── 安装与启动_macOS.command           # macOS Apple Silicon 环境装配脚本
├── 打包发布版.cmd                     # 双平台正式安装包一键构建入口
├── VERSION                            # 1.0.0
├── LICENSE                            # 自研代码 MIT 许可证
├── THIRD_PARTY_LICENSES.txt           # 第三方开源软件、模型与商标合规声明
├── SBOM_LICENSES.json                 # 自动生成的软件物料与许可证清单
├── assets/brand/                      # 原创「方案 A 局补帧格」全尺寸透明图标 (.png / .ico / .icns)
├── config/                            # settings.example.json (纯相对路径可移植配置，含默认更新仓库)
├── core/ & engine/                    # 底层媒体探测、p010le 零色偏合成核心与模型推理管线
├── models/                            # 统一模型目录 (SAM 2.1 + MIT YuNet ONNX + Haar)
├── patch_hub/                         # desktop.py, server.py, updater.py, security.py, pipeline.py, core/*
├── web/                               # 影视补丁工作台极简界面（100% 系统字体，含检查更新弹窗）
├── browser/                           # 官方原版火狐 ESR 集成配置 + flow-ext.xpi v2.1.2 + MCP/Cloudflare 工具
├── installer/                         # Windows C# 安装/启动/卸载源码与 macOS .app/.icns 构建套件
├── scripts/                           # build_installers.py, ensure_torch_runtime.py, audit_compliance.py, upgrade_app.py
└── tests/                             # 159 项 pytest 自动化回归、安全加固、远端更新与合规测试
```
