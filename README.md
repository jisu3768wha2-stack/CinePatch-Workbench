# PatchHub v2.1.0 — 单引擎智能视频精修与多账号工作台（Windows & macOS 双平台原生安装包版）

> **快速查阅**：
> - 人类快速上手、一键安装向导、火狐直连与 Cloudflare 私人云指南 → [使用说明书_快速上手与云端指南.md](./使用说明书_快速上手与云端指南.md)
> - AI 智能体 MCP 接入与诊片/合成规范 → [AI_AGENT_GUIDE.md](./AI_AGENT_GUIDE.md)
> - 本项目开源许可证（MIT License）→ [LICENSE](./LICENSE)
> - 第三方开源组件、AI 模型权重与商标合规清单 → [THIRD_PARTY_LICENSES.txt](./THIRD_PARTY_LICENSES.txt)

**PatchHub v2.1.0** 将原 **FlowPatch V9.1**、**xiufu** 与 **PatchHub 编排层** 彻底融合为一个精炼、零冗余、100% 开源版权合规的**统一单引擎桌面工作台**，并提供 **Windows x64 原生图形安装/无损升级程序 (`.exe`)** 与 **macOS Apple Silicon 原生应用包 (`PatchHub.app` + 一键安装脚本)**。

---

## v2.1.0 核心升级亮点

### 1. 影视级第一代母片零色偏 `p010le` 直通与多分区色彩/遮罩精修
- **零 `swscale` 原生 `p010le` 10-bit 直通编码 (`engine/io_v4.py`)**：彻底根除 FFmpeg 7.1 `yuv420p10le -> p010le` 转换导致的 `-14 G` 洋红色偏，硬件编码器（`hevc_nvenc` / `hevc_videotoolbox` / `hevc_qsv` / `hevc_amf`）直接以 `p010le` 零色度重采样直通喂帧，配合显式 `bt709 tv` VUI 元数据锁死第一代母片色彩（全通道 `|Δ| < 1.5/255`）。
- **多分区 `3×4` 岭回归色彩匹配与扫描线实心前景保护 (`mv_compositor.py`)**：内置 `fit_ridge_color_matrix` / `apply_color_matrix_bgr` 多采样区色彩矩阵对齐，以及 `build_solid_foreground_matte` 形态学闭开运算 + 扫描线内部实心填充 + 引导滤波软边 + 背景色度否决，彻底杜绝高光衣袖折痕空洞与边缘残影。
- **防面条可靠性门控光流补帧 (`patch_frame_guard.py`)**：升级 `interpolate_frame_dis`，联合前后向光流一致性误差、位移幅值与空间剪切梯度自动识别高速非刚性挥动（如鼓槌、手指残影），在不可靠区域平滑回退至邻近完整帧，彻底消除高速细长物体 S 形弯曲伪影，并具备跨平台 LGPL 安全编码回退链。
- **Flow 敏感词自动脱敏与拟人化节奏退避 (`mv_prompt_spec.py` & `huohu_client.py`)**：自动将易触发 `as29s [5]` 云端撤回的字眼脱敏为自然视觉描述，同时强制注入「让画面变清晰」与「保持原音频不变」，多批次提交内置 `3–7s` 拟人随机间隔与默认 `copies=1` 单抽省额度。

### 2. 原生双平台一键安装、无损升级与安全卸载
- **Windows 10 / 11 x64 原生安装向导 (`dist/PatchHub_v2.1.0_Setup_Windows_x64.exe`)**：
  - 零临时拷贝 `SliceStream` ZIP64 流式解压，默认安装至 `%LOCALAPPDATA%\Programs\PatchHub`（免 UAC 管理员提权）。
  - 自动识别**全新安装**与**无损升级**（升级时自动保留 `projects/`、`user_data/` 与 `config/settings.json`）。
  - 支持高分屏图形向导、静默部署（`/S /D=<目录>`）与离线完整性自检（`/VERIFY`）。
  - 安装后提供原生无黑框启动器 **`PatchHub.exe`** 与保护用户数据的 **`Uninstall_PatchHub.exe`**。
- **macOS 14 / 15 / 26 Apple Silicon 原生应用包 (`dist/PatchHub_v2.1.0_macOS_AppleSilicon_Installer.zip`)**：
  - 内含完整 **`PatchHub.app`**（原生 `.icns` 高清图标、ARM64 `Info.plist`、零 Windows `.exe/.dll/.pyd` 污染）、**`双击安装_Install_PatchHub.command`**（自动清隔离属性、拷入 `/Applications`、执行本地 ad-hoc 签名并装配 MPS `.venv` 与官方 Firefox ESR）以及 **`卸载_Uninstall_PatchHub.command`**。

### 3. 全栈安全加固与 100% 开源版权/商标合规体系
- **纵深安全防护**：KDBX 纯内存解析器新增 Argon2/AES-KDF 算力上限、64 MiB 流式 GZip 防炸弹与 XML 实体注入拦截；路径校验全面拦截 NTFS 备用数据流（ADS）与 Windows 保留设备名；本地 API 默认强制校验 `X-PatchHub-Token` CSRF 令牌与 `Cache-Control: no-store`。
- **机器可核验开源合规 (`scripts/audit_compliance.py` & `GET /api/compliance`)**：自研代码全部采用宽松 **MIT License**；随包模型（SAM 2.1 `Apache-2.0`、YuNet `MIT`、Haar `BSD-3-Clause`）均附精确 SHA-256 校验；彻底清零 `pykeepass`、`PySide6`、`ffmpeg-core.wasm` 与一切 `CC-BY-NC` 非商用权重；随包生成 `SBOM_LICENSES.json` 与 `licenses/` 法定许可证全文。

---

## 快速安装与启动

### Windows 10 / 11 (x64 · CUDA / NVENC)
- **标准图形安装 / 无损升级**：双击 `dist\PatchHub_v2.1.0_Setup_Windows_x64.exe`，按向导一键完成并从桌面或开始菜单启动 **`PatchHub v2.1.0`**。
- **免安装开发目录直接启动**：双击 **`PatchHub.exe`**（无控制台黑框）或 `启动工作台_Windows.cmd`。
- **常用 CLI 命令**：
  ```cmd
  PatchHub.exe                        # 启动独立桌面应用窗口 (默认端口 19880)
  启动工作台_Windows.cmd doctor       # 检查单引擎、GPU/CUDA、SAM 2.1、YuNet 与火狐直连
  启动工作台_Windows.cmd serve        # 仅启动本地 HTTP 服务 (127.0.0.1:19880)
  启动工作台_Windows.cmd test         # 运行 pytest 全量回归与安全合规测试
  启动工作台_Windows.cmd mcp          # 启动 patch-hub stdio MCP 服务
  ```
- **安装包企业静默部署与自检**：
  ```cmd
  PatchHub_v2.1.0_Setup_Windows_x64.exe /VERIFY
  PatchHub_v2.1.0_Setup_Windows_x64.exe /S /D=D:\Tools\PatchHub
  D:\Tools\PatchHub\Uninstall_PatchHub.exe /S
  ```

### macOS 14 / 15 / 26 (Apple Silicon M1–M4 · MPS / VideoToolbox)
1. 解压 `PatchHub_v2.1.0_macOS_AppleSilicon_Installer.zip`。
2. 双击 **`双击安装_Install_PatchHub.command`**，自动安装 `PatchHub.app` 到 `/Applications`、配置 ARM64 MPS 运行环境与官方 Mozilla Firefox ESR 并启动工作台。
3. 日常直接从 macOS **「应用程序 / 启动台」** 点击 **`PatchHub`** 图标即可启动。

---

## 发布包自动化构建与合规审计

- **一键构建双平台安装包与 SHA-256 清单**：双击 `打包发布版.cmd` 或运行：
  ```cmd
  engine\runtime\python.exe scripts\build_installers.py
  ```
  构建器在打包前会强制执行 `scripts/audit_compliance.py`（版权/许可证/SBOM/模型哈希审计）与 `scripts/pack_release.py`（密钥/Cookie/`.kdbx`/相对路径隐私扫描），生成 Windows `.exe` 安装包后立即执行 `/VERIFY` 自检，生成 macOS `.zip` 安装包后立即执行全条目 CRC-32、Unix `0755` 权限与零 Windows 二进制纯净度核验，并输出 `dist/SHA256SUMS.txt`。

---

## 目录结构

```text
PatchHub/
├── PatchHub.exe                       # Windows x64 原生无窗口桌面启动器
├── 启动工作台_Windows.cmd             # Windows 命令行与桌面工作台入口
├── 启动工作台_macOS.command           # macOS 桌面窗口一键入口 (LF)
├── 安装与启动_macOS.command           # macOS Apple Silicon 环境装配脚本
├── 打包发布版.cmd                     # 双平台正式安装包一键构建入口
├── VERSION                            # 2.1.0
├── LICENSE                            # PatchHub 自研代码 MIT 许可证
├── THIRD_PARTY_LICENSES.txt           # 第三方开源软件、模型与商标合规声明
├── licenses/                          # Apache-2.0 / MPL-2.0 / GPL-3.0 许可证全文
├── config/                            # settings.example.json (纯相对路径可移植配置)
├── core/                              # 底层媒体探测与兼容模块
├── engine/                            # 精简单一 Python 运行时与 p010le 零色偏合成核心
├── models/                            # 统一模型目录 (SAM 2.1 + MIT YuNet ONNX + Haar)
├── patch_hub/                         # desktop.py, server.py, security.py, pipeline.py, core/*
├── web/                               # v2.1 极简统一工作台界面 (100% 系统字体与自研矢量图标)
├── browser/                           # 官方原版火狐 ESR + v2.0+ 去 WASM 轻量扩展 + MCP 工具
├── installer/                         # Windows C# 安装/启动/卸载源码与 macOS .app/.icns 构建套件
├── scripts/                           # build_installers.py, audit_compliance.py, pack_release.py, upgrade_app.py
└── tests/                             # pytest 自动化回归、安全防护与许可证合规测试套件
```
