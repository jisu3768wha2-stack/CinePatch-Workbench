; CinePatchWorkbench (影视补丁工作台 v1.0.0) — Windows x64 Inno Setup Alternative Installer Script
; Primary automated executable builder: scripts\build_installers.py -> dist\CinePatchWorkbench_v1.0.0_Setup_Windows_x64.exe
; Excludes all private/runtime user data: projects/, .cache/, dist/, *.kdbx, cookies, tokens.

#define MyAppName "CinePatchWorkbench"
#define MyAppDisplayName "影视补丁工作台"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "CinePatchWorkbench Open Source"
#define MyAppExeName "CinePatchWorkbench.exe"
#define MySourceRoot "..\.."

[Setup]
AppId={{7D9E4A1B-2C3D-4F5A-8B6C-9D0E1F2A3B4C}
AppName={#MyAppDisplayName} ({#MyAppName})
AppVersion={#MyAppVersion}
AppVerName={#MyAppDisplayName} v{#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppDisplayName}
AllowNoIcons=yes
LicenseFile={#MySourceRoot}\LICENSE
InfoBeforeFile={#MySourceRoot}\THIRD_PARTY_LICENSES.txt
OutputDir={#MySourceRoot}\dist
OutputBaseFilename=CinePatchWorkbench_v{#MyAppVersion}_InnoSetup_Windows_x64
SetupIconFile={#MySourceRoot}\browser\app.ico
UninstallDisplayIcon={app}\CinePatchWorkbench.exe
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
DisableProgramGroupPage=yes
CloseApplications=yes

[Languages]
Name: "chinesesimplified"; MessagesFile: "compiler:Default.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式 (Create a desktop shortcut)"; GroupDescription: "快捷方式 (Shortcuts):"
Name: "startmenu"; Description: "创建开始菜单快捷方式 (Create Start Menu entry)"; GroupDescription: "快捷方式 (Shortcuts):"

[Dirs]
Name: "{app}\projects"; Flags: uninsneveruninstall
Name: "{app}\config"
Name: "{app}\.cache"

[Files]
; Native x64 launcher, uninstaller, licenses, SBOM & docs
Source: "{#MySourceRoot}\CinePatchWorkbench.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#MySourceRoot}\installer\windows\bin\Uninstall_CinePatchWorkbench.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#MySourceRoot}\VERSION"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#MySourceRoot}\pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#MySourceRoot}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#MySourceRoot}\THIRD_PARTY_LICENSES.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#MySourceRoot}\SBOM_LICENSES.json"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#MySourceRoot}\RELEASE_MANIFEST.json"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#MySourceRoot}\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#MySourceRoot}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#MySourceRoot}\使用说明书_快速上手与云端指南.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#MySourceRoot}\AI_AGENT_GUIDE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#MySourceRoot}\启动工作台_Windows.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#MySourceRoot}\.env.example"; DestDir: "{app}"; Flags: ignoreversion

; Config template only (never overwrite existing user config/settings.json on upgrade)
Source: "{#MySourceRoot}\config\settings.example.json"; DestDir: "{app}\config"; Flags: ignoreversion
Source: "{#MySourceRoot}\config\settings.example.json"; DestDir: "{app}\config"; DestName: "settings.json"; Flags: onlyifdoesntexist

; Core application code & unified single engine
Source: "{#MySourceRoot}\patch_hub\*"; DestDir: "{app}\patch_hub"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc,*.pyo,*.bak,*.log,*.tmp"
Source: "{#MySourceRoot}\core\*"; DestDir: "{app}\core"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc,*.pyo,*.bak,*.log,*.tmp"
Source: "{#MySourceRoot}\web\*"; DestDir: "{app}\web"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "*.bak,*.tmp"
Source: "{#MySourceRoot}\scripts\*"; DestDir: "{app}\scripts"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc,*.pyo,*.bak,*.tmp"

; Slimmed single Python runtime & engine (no .deps, no PySide6, no engine\models duplicate)
Source: "{#MySourceRoot}\engine\*"; DestDir: "{app}\engine"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc,*.pyo,*.bak,*.log,*.tmp,models,models\*"

; Unified models (SAM 2.1 tiny/base-plus + YuNet ONNX + Haar cascade)
Source: "{#MySourceRoot}\models\*"; DestDir: "{app}\models"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "*.tmp,*.bak"

; Slimmed Huohu Firefox ESR multi-account browser (strictly excluding user profiles/cookies/secrets)
Source: "{#MySourceRoot}\browser\*"; DestDir: "{app}\browser"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc,*.pyo,*.bak,*.bak_*,*.log,*.tmp,*.kdbx,*.kdbx.*,cookies.sqlite,key4.db,logins.json,ai-endpoint.json,bam-ai-endpoint.json,bam-ai-config.json,.muse-secrets.local.json,.mcp-secrets.local.json,.env,user_data,user_data\*,profile,profile\*,node_modules,node_modules\*,.wrangler,.wrangler\*"

[Icons]
Name: "{group}\{#MyAppDisplayName} v{#MyAppVersion}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\CinePatchWorkbench.exe"; Tasks: startmenu
Name: "{group}\卸载 {#MyAppDisplayName}"; Filename: "{uninstallexe}"; Tasks: startmenu
Name: "{autodesktop}\{#MyAppDisplayName} v{#MyAppVersion}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\CinePatchWorkbench.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "启动 {#MyAppDisplayName} v{#MyAppVersion} 桌面工作台"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\.cache"
Type: filesandordirs; Name: "{app}\patch_hub\__pycache__"
Type: filesandordirs; Name: "{app}\core\__pycache__"
Type: filesandordirs; Name: "{app}\engine\__pycache__"
