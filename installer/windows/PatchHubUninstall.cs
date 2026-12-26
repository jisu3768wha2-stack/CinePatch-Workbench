// SPDX-License-Identifier: MIT
// PatchHub v2.1.0 — Native Windows x64 Uninstaller (Uninstall_PatchHub.exe)
// Supports interactive confirmation AND headless `/S` silent mode while safeguarding user data.

using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("影视补丁工作台 卸载程序")]
[assembly: AssemblyDescription("影视补丁工作台 v1.0.0 Native x64 Uninstaller")]
[assembly: AssemblyCompany("影视补丁工作台")]
[assembly: AssemblyProduct("影视补丁工作台")]
[assembly: AssemblyCopyright("Copyright (c) 2026 影视补丁工作台 (MIT License)")]
[assembly: ComVisible(false)]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

namespace PatchHub.Uninstaller
{
    internal static class Program
    {
        private const string UninstallRegSubKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\CinePatchWorkbench";
        private const string LegacyUninstallRegSubKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\PatchHub";

        private static readonly string[] ProgramDirectories = new string[]
        {
            "patch_hub",
            "core",
            "engine",
            "models",
            "browser",
            "web",
            "assets",
            "scripts",
            "installer",
            "licenses",
            ".cache",
            ".pytest_cache",
            "__pycache__",
            ".upgrade_backup"
        };

        private static readonly string[] RootProgramFiles = new string[]
        {
            "CinePatchWorkbench.exe",
            "PatchHub.exe",
            "影视补丁工作台.exe",
            "VERSION",
            "LICENSE",
            "THIRD_PARTY_LICENSES.txt",
            "SBOM_LICENSES.json",
            "RELEASE_MANIFEST.json",
            "README.md",
            "AI_AGENT_GUIDE.md",
            "使用说明书_快速上手与云端指南.md",
            "pyproject.toml",
            ".env.example",
            ".gitignore",
            "启动工作台_Windows.cmd",
            "启动工作台_macOS.command",
            "安装与启动_macOS.command",
            "打包发布版.cmd",
            "打开账号浏览器.lnk"
        };

        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        [STAThread]
        private static int Main(string[] args)
        {
            TryEnableDpiAndStyles();

            bool silent = false;
            string explicitDir = null;

            if (args != null)
            {
                for (int i = 0; i < args.Length; i++)
                {
                    string a = args[i] ?? string.Empty;
                    if (string.Equals(a, "/S", StringComparison.OrdinalIgnoreCase) ||
                        string.Equals(a, "-S", StringComparison.OrdinalIgnoreCase) ||
                        string.Equals(a, "--silent", StringComparison.OrdinalIgnoreCase) ||
                        string.Equals(a, "/SILENT", StringComparison.OrdinalIgnoreCase) ||
                        string.Equals(a, "/VERYSILENT", StringComparison.OrdinalIgnoreCase))
                    {
                        silent = true;
                    }
                    else if (a.StartsWith("/D=", StringComparison.OrdinalIgnoreCase))
                    {
                        explicitDir = a.Substring(3).Trim('\"').Trim();
                    }
                }
            }

            string selfExe = Assembly.GetExecutingAssembly().Location;
            string baseDir = !string.IsNullOrEmpty(explicitDir)
                ? explicitDir
                : AppDomain.CurrentDomain.BaseDirectory;

            if (string.IsNullOrEmpty(baseDir))
            {
                return 2;
            }

            string appRoot = Path.GetFullPath(baseDir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            if (!IsSafePatchHubInstallDir(appRoot))
            {
                if (!silent)
                {
                    MessageBox.Show(
                        string.Format("安全保护已拦截：目录不像是有效的 影视补丁工作台 安装目录：\r\n{0}", appRoot),
                        "影视补丁工作台 卸载保护",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Warning
                    );
                }
                return 3;
            }

            if (!silent)
            {
                DialogResult confirm = MessageBox.Show(
                    string.Format(
                        "确定要卸载 影视补丁工作台 v1.0.0 吗？\r\n\r\n安装位置：\r\n{0}\r\n\r\n用户数据保护：\r\n您的工程目录 (projects/)、用户数据 (user_data/) 与个人配置文件 (config/settings.json) 将被安全保留。",
                        appRoot
                    ),
                    "卸载 影视补丁工作台 v1.0.0",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Question,
                    MessageBoxDefaultButton.Button2
                );
                if (confirm != DialogResult.Yes)
                {
                    return 0;
                }
            }

            StopProcessesUnderRoot(appRoot);
            RemoveShortcuts(appRoot);
            RemoveRegistryKeyIfMatching(appRoot);
            RemoveProgramPayload(appRoot);

            if (!silent)
            {
                MessageBox.Show(
                    "影视补丁工作台 v1.0.0 程序文件已卸载完成。\r\n您的工程目录 (projects/) 与配置文件 (config/settings.json) 已安全保留。",
                    "影视补丁工作台 卸载完成",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Information
                );
            }

            ScheduleSelfCleanup(selfExe, appRoot);
            return 0;
        }

        private static bool IsSafePatchHubInstallDir(string appRoot)
        {
            if (string.IsNullOrEmpty(appRoot) || !Directory.Exists(appRoot))
            {
                return false;
            }
            string rootDrive = Path.GetPathRoot(appRoot);
            if (!string.IsNullOrEmpty(rootDrive))
            {
                string trimmedDrive = rootDrive.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
                if (string.Equals(appRoot, trimmedDrive, StringComparison.OrdinalIgnoreCase))
                {
                    return false;
                }
            }

            string winDir = Environment.GetFolderPath(Environment.SpecialFolder.Windows);
            string userDir = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string desktopDir = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            if (PathEquals(appRoot, winDir) || PathEquals(appRoot, userDir) || PathEquals(appRoot, desktopDir))
            {
                return false;
            }

            bool hasMarker =
                File.Exists(Path.Combine(appRoot, "CinePatchWorkbench.exe")) ||
                File.Exists(Path.Combine(appRoot, "Uninstall_CinePatchWorkbench.exe")) ||
                File.Exists(Path.Combine(appRoot, "PatchHub.exe")) ||
                File.Exists(Path.Combine(appRoot, "Uninstall_PatchHub.exe")) ||
                File.Exists(Path.Combine(appRoot, "VERSION")) ||
                Directory.Exists(Path.Combine(appRoot, "patch_hub"));

            return hasMarker;
        }

        private static bool PathEquals(string a, string b)
        {
            if (string.IsNullOrEmpty(a) || string.IsNullOrEmpty(b))
            {
                return false;
            }
            try
            {
                string fa = Path.GetFullPath(a).TrimEnd('\\', '/');
                string fb = Path.GetFullPath(b).TrimEnd('\\', '/');
                return string.Equals(fa, fb, StringComparison.OrdinalIgnoreCase);
            }
            catch
            {
                return false;
            }
        }

        private static void StopProcessesUnderRoot(string appRoot)
        {
            string prefix = appRoot + Path.DirectorySeparatorChar;
            int selfPid = Process.GetCurrentProcess().Id;
            Process[] procs = Process.GetProcesses();
            for (int i = 0; i < procs.Length; i++)
            {
                Process p = procs[i];
                try
                {
                    if (p.Id == selfPid)
                    {
                        continue;
                    }
                    string exe = p.MainModule != null ? p.MainModule.FileName : null;
                    if (!string.IsNullOrEmpty(exe) &&
                        exe.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                    {
                        p.Kill();
                        p.WaitForExit(3000);
                    }
                }
                catch
                {
                }
                finally
                {
                    p.Dispose();
                }
            }
        }

        private static void RemoveShortcuts(string appRoot)
        {
            string[] shortcutNames = new string[]
            {
                "影视补丁工作台.lnk",
                "影视补丁工作台 v1.0.lnk",
                "卸载 影视补丁工作台.lnk",
                "PatchHub v2.1.0.lnk",
                "PatchHub v2.0.0.lnk",
                "PatchHub.lnk",
                "卸载 PatchHub.lnk",
                "Uninstall PatchHub.lnk"
            };

            try
            {
                string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
                if (!string.IsNullOrEmpty(desktop) && Directory.Exists(desktop))
                {
                    for (int i = 0; i < shortcutNames.Length; i++)
                    {
                        TryDeleteFile(Path.Combine(desktop, shortcutNames[i]));
                    }
                }
            }
            catch
            {
            }

            try
            {
                string programs = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
                if (!string.IsNullOrEmpty(programs) && Directory.Exists(programs))
                {
                    for (int i = 0; i < shortcutNames.Length; i++)
                    {
                        TryDeleteFile(Path.Combine(programs, shortcutNames[i]));
                    }

                    string[] groupNames = new string[] { "PatchHub", "影视补丁工作台" };
                    for (int g = 0; g < groupNames.Length; g++)
                    {
                        string groupDir = Path.Combine(programs, groupNames[g]);
                        if (Directory.Exists(groupDir))
                        {
                            for (int i = 0; i < shortcutNames.Length; i++)
                            {
                                TryDeleteFile(Path.Combine(groupDir, shortcutNames[i]));
                            }
                            if (Directory.GetFileSystemEntries(groupDir).Length == 0)
                            {
                                Directory.Delete(groupDir, false);
                            }
                        }
                    }
                }
            }
            catch
            {
            }
        }

        private static void RemoveRegistryKeyIfMatching(string appRoot)
        {
            try
            {
                Registry.CurrentUser.DeleteSubKeyTree(UninstallRegSubKey, false);
                Registry.CurrentUser.DeleteSubKeyTree(LegacyUninstallRegSubKey, false);
            }
            catch
            {
            }
        }

        private static void RemoveProgramPayload(string appRoot)
        {
            // 1. Remove program directories while strictly preserving projects/, user_data/, and config/settings.json
            for (int i = 0; i < ProgramDirectories.Length; i++)
            {
                string dirPath = Path.Combine(appRoot, ProgramDirectories[i]);
                TryDeleteDirectoryRecursive(dirPath);
            }

            // 2. Clean config template without EVER touching config/settings.json
            string configDir = Path.Combine(appRoot, "config");
            if (Directory.Exists(configDir))
            {
                TryDeleteFile(Path.Combine(configDir, "settings.example.json"));
                try
                {
                    if (Directory.GetFileSystemEntries(configDir).Length == 0)
                    {
                        Directory.Delete(configDir, false);
                    }
                }
                catch
                {
                }
            }

            // 3. Remove root program files (leaving projects/, user_data/, config/settings.json untouched)
            for (int i = 0; i < RootProgramFiles.Length; i++)
            {
                TryDeleteFile(Path.Combine(appRoot, RootProgramFiles[i]));
            }
        }

        private static void TryDeleteDirectoryRecursive(string dirPath)
        {
            if (!Directory.Exists(dirPath))
            {
                return;
            }
            try
            {
                DirectoryInfo di = new DirectoryInfo(dirPath);
                if ((di.Attributes & FileAttributes.ReparsePoint) != 0)
                {
                    // Remove only the junction/symlink itself; never traverse into its target.
                    Directory.Delete(dirPath, false);
                    return;
                }
                ClearReadOnlyAttributes(dirPath);
                Directory.Delete(dirPath, true);
            }
            catch
            {
            }
        }

        private static void ClearReadOnlyAttributes(string dirPath)
        {
            try
            {
                DirectoryInfo di = new DirectoryInfo(dirPath);
                if ((di.Attributes & FileAttributes.ReparsePoint) != 0)
                {
                    return;
                }
                di.Attributes = FileAttributes.Normal;

                FileInfo[] files = di.GetFiles("*", SearchOption.AllDirectories);
                for (int i = 0; i < files.Length; i++)
                {
                    try
                    {
                        files[i].Attributes = FileAttributes.Normal;
                    }
                    catch
                    {
                    }
                }
            }
            catch
            {
            }
        }

        private static void TryDeleteFile(string filePath)
        {
            if (!File.Exists(filePath))
            {
                return;
            }
            try
            {
                File.SetAttributes(filePath, FileAttributes.Normal);
                File.Delete(filePath);
            }
            catch
            {
            }
        }

        private static void ScheduleSelfCleanup(string selfExe, string appRoot)
        {
            try
            {
                string targetUninstallInRoot = Path.Combine(appRoot, "Uninstall_CinePatchWorkbench.exe");
                if (!File.Exists(targetUninstallInRoot))
                {
                    targetUninstallInRoot = Path.Combine(appRoot, "Uninstall_PatchHub.exe");
                }
                bool selfInRoot = !string.IsNullOrEmpty(selfExe) &&
                    selfExe.StartsWith(appRoot + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);

                if (!selfInRoot && File.Exists(targetUninstallInRoot))
                {
                    TryDeleteFile(targetUninstallInRoot);
                }

                string exeToDelete = selfInRoot ? selfExe : targetUninstallInRoot;
                // Pass paths strictly via environment variables + -LiteralPath (eliminates cmd.exe metacharacter injection).
                // Removes appRoot ONLY if completely empty (never touches preserved projects/ or config/settings.json).
                string psCmd =
                    "Start-Sleep -Seconds 2; " +
                    "if ($env:PATCHHUB_DEL_EXE -and (Test-Path -LiteralPath $env:PATCHHUB_DEL_EXE)) { " +
                    "Remove-Item -LiteralPath $env:PATCHHUB_DEL_EXE -Force -ErrorAction SilentlyContinue }; " +
                    "if ($env:PATCHHUB_DEL_DIR -and (Test-Path -LiteralPath $env:PATCHHUB_DEL_DIR)) { " +
                    "if (@(Get-ChildItem -LiteralPath $env:PATCHHUB_DEL_DIR -Force -ErrorAction SilentlyContinue).Count -eq 0) { " +
                    "Remove-Item -LiteralPath $env:PATCHHUB_DEL_DIR -Force -ErrorAction SilentlyContinue } }";

                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = "powershell.exe";
                psi.Arguments = "-NoProfile -NonInteractive -WindowStyle Hidden -Command \"" + psCmd + "\"";
                psi.WorkingDirectory = Path.GetTempPath();
                psi.CreateNoWindow = true;
                psi.UseShellExecute = false;
                psi.WindowStyle = ProcessWindowStyle.Hidden;
                psi.EnvironmentVariables["PATCHHUB_DEL_EXE"] = exeToDelete ?? string.Empty;
                psi.EnvironmentVariables["PATCHHUB_DEL_DIR"] = appRoot ?? string.Empty;
                Process.Start(psi);
            }
            catch
            {
            }
        }

        private static void TryEnableDpiAndStyles()
        {
            try
            {
                SetProcessDPIAware();
            }
            catch
            {
            }
            try
            {
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
            }
            catch
            {
            }
        }
    }
}
