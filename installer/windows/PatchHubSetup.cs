// SPDX-License-Identifier: MIT
// PatchHub v2.1.0 — Native Windows x64 Standalone Setup & Lossless Upgrade Wizard
// Zero-copy SliceStream ZIP64 extractor supporting GUI mode, `/S` silent mode, and `/VERIFY` self-test.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("影视补丁工作台 v1.0.0 安装向导")]
[assembly: AssemblyDescription("影视补丁工作台 v1.0.0 Native x64 Setup & Lossless Upgrade Wizard")]
[assembly: AssemblyCompany("影视补丁工作台")]
[assembly: AssemblyProduct("影视补丁工作台")]
[assembly: AssemblyCopyright("Copyright (c) 2026 影视补丁工作台 (MIT License)")]
[assembly: ComVisible(false)]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

namespace PatchHub.Setup
{
    internal sealed class PayloadFooter
    {
        public const int FooterSize = 32;
        public const string MagicHead = "PHUB2100";
        public const string MagicTail = "ENDPH210";

        public long ZipOffset;
        public long ZipLength;

        public static PayloadFooter TryRead(Stream exeStream)
        {
            if (exeStream == null || exeStream.Length < FooterSize)
            {
                return null;
            }
            exeStream.Seek(exeStream.Length - FooterSize, SeekOrigin.Begin);
            byte[] buf = new byte[FooterSize];
            int totalRead = 0;
            while (totalRead < FooterSize)
            {
                int n = exeStream.Read(buf, totalRead, FooterSize - totalRead);
                if (n <= 0)
                {
                    return null;
                }
                totalRead += n;
            }

            string head = Encoding.ASCII.GetString(buf, 0, 8);
            string tail = Encoding.ASCII.GetString(buf, 24, 8);
            if (!string.Equals(head, MagicHead, StringComparison.Ordinal) ||
                !string.Equals(tail, MagicTail, StringComparison.Ordinal))
            {
                return null;
            }

            long offset = BitConverter.ToInt64(buf, 8);
            long length = BitConverter.ToInt64(buf, 16);
            if (offset < 0 || length <= 0 || offset + length > exeStream.Length - FooterSize)
            {
                return null;
            }

            PayloadFooter f = new PayloadFooter();
            f.ZipOffset = offset;
            f.ZipLength = length;
            return f;
        }
    }

    internal sealed class SliceStream : Stream
    {
        private readonly Stream _baseStream;
        private readonly long _offset;
        private readonly long _length;
        private readonly bool _leaveOpen;
        private long _position;
        private bool _disposed;

        public SliceStream(Stream baseStream, long offset, long length, bool leaveOpen)
        {
            if (baseStream == null)
            {
                throw new ArgumentNullException("baseStream");
            }
            if (!baseStream.CanRead || !baseStream.CanSeek)
            {
                throw new ArgumentException("Underlying stream must support Read and Seek.");
            }
            if (offset < 0 || length < 0 || offset + length > baseStream.Length)
            {
                throw new ArgumentOutOfRangeException("offset");
            }

            _baseStream = baseStream;
            _offset = offset;
            _length = length;
            _leaveOpen = leaveOpen;
            _position = 0;
            _baseStream.Seek(_offset, SeekOrigin.Begin);
        }

        public override bool CanRead
        {
            get { return !_disposed; }
        }

        public override bool CanSeek
        {
            get { return !_disposed; }
        }

        public override bool CanWrite
        {
            get { return false; }
        }

        public override long Length
        {
            get
            {
                EnsureNotDisposed();
                return _length;
            }
        }

        public override long Position
        {
            get
            {
                EnsureNotDisposed();
                return _position;
            }
            set
            {
                Seek(value, SeekOrigin.Begin);
            }
        }

        public override void Flush()
        {
        }

        public override int Read(byte[] buffer, int offset, int count)
        {
            EnsureNotDisposed();
            if (buffer == null)
            {
                throw new ArgumentNullException("buffer");
            }
            if (offset < 0 || count < 0 || offset + count > buffer.Length)
            {
                throw new ArgumentOutOfRangeException("count");
            }
            if (count == 0 || _position >= _length)
            {
                return 0;
            }

            long remaining = _length - _position;
            int toRead = (int)Math.Min((long)count, remaining);
            long expectedPos = _offset + _position;
            if (_baseStream.Position != expectedPos)
            {
                _baseStream.Seek(expectedPos, SeekOrigin.Begin);
            }
            int read = _baseStream.Read(buffer, offset, toRead);
            if (read > 0)
            {
                _position += read;
            }
            return read;
        }

        public override long Seek(long offset, SeekOrigin origin)
        {
            EnsureNotDisposed();
            long target;
            if (origin == SeekOrigin.Begin)
            {
                target = offset;
            }
            else if (origin == SeekOrigin.Current)
            {
                target = _position + offset;
            }
            else if (origin == SeekOrigin.End)
            {
                target = _length + offset;
            }
            else
            {
                throw new ArgumentOutOfRangeException("origin");
            }

            if (target < 0 || target > _length)
            {
                throw new IOException("Attempted to seek outside SliceStream bounds.");
            }

            _position = target;
            _baseStream.Seek(_offset + _position, SeekOrigin.Begin);
            return _position;
        }

        public override void SetLength(long value)
        {
            throw new NotSupportedException();
        }

        public override void Write(byte[] buffer, int offset, int count)
        {
            throw new NotSupportedException();
        }

        protected override void Dispose(bool disposing)
        {
            if (!_disposed)
            {
                _disposed = true;
                if (disposing && !_leaveOpen)
                {
                    _baseStream.Dispose();
                }
            }
            base.Dispose(disposing);
        }

        private void EnsureNotDisposed()
        {
            if (_disposed)
            {
                throw new ObjectDisposedException("SliceStream");
            }
        }
    }

    internal sealed class InstallOptions
    {
        public string ExePath;
        public string InstallDir;
        public bool CreateDesktopShortcut;
        public bool CreateStartMenuShortcut;
        public bool LaunchAfterInstall;
    }

    internal delegate void InstallProgressCallback(int current, int total, string currentRelPath);

    internal static class InstallerEngine
    {
        public const string ExpectedVersion = "1.0.0";
        public const string UninstallRegSubKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\CinePatchWorkbench";
        private const string LegacyUninstallRegSubKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\PatchHub";
        private const long MaxSingleEntryBytes = 2L * 1024L * 1024L * 1024L;
        private const long MaxTotalExtractBytes = 14L * 1024L * 1024L * 1024L;

        public static string GetDefaultInstallDirectory()
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(UninstallRegSubKey, false))
                {
                    if (key != null)
                    {
                        string existing = key.GetValue("InstallLocation") as string;
                        if (!string.IsNullOrEmpty(existing))
                        {
                            return existing.TrimEnd('\\', '/');
                        }
                    }
                }
            }
            catch
            {
            }

            string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            return Path.Combine(localAppData, @"Programs\CinePatchWorkbench");
        }

        public static bool IsExistingInstallation(string dir)
        {
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir))
            {
                return false;
            }
            return File.Exists(Path.Combine(dir, "VERSION")) ||
                   File.Exists(Path.Combine(dir, "CinePatchWorkbench.exe")) ||
                   File.Exists(Path.Combine(dir, "PatchHub.exe")) ||
                   Directory.Exists(Path.Combine(dir, "patch_hub"));
        }

        public static int VerifyEmbeddedPayload(string exePath, out string message)
        {
            try
            {
                using (FileStream fs = new FileStream(exePath, FileMode.Open, FileAccess.Read, FileShare.Read))
                {
                    PayloadFooter footer = PayloadFooter.TryRead(fs);
                    if (footer == null)
                    {
                        message = "VERIFY_FAIL: Missing or invalid 32-byte PHUB2100 footer";
                        return 1;
                    }

                    using (SliceStream slice = new SliceStream(fs, footer.ZipOffset, footer.ZipLength, true))
                    using (ZipArchive archive = new ZipArchive(slice, ZipArchiveMode.Read, true))
                    {
                        int entryCount = archive.Entries.Count;
                        if (entryCount <= 100)
                        {
                            message = string.Format("VERIFY_FAIL: Entry count too small ({0} <= 100)", entryCount);
                            return 1;
                        }

                        ZipArchiveEntry verEntry = archive.GetEntry("CinePatchWorkbench/VERSION") ?? archive.GetEntry("PatchHub/VERSION");
                        if (verEntry == null)
                        {
                            message = "VERIFY_FAIL: Missing CinePatchWorkbench/VERSION";
                            return 1;
                        }
                        string verText;
                        using (StreamReader sr = new StreamReader(verEntry.Open(), Encoding.UTF8))
                        {
                            verText = sr.ReadToEnd().Trim();
                        }
                        if (!string.Equals(verText, ExpectedVersion, StringComparison.Ordinal))
                        {
                            message = string.Format("VERIFY_FAIL: VERSION mismatch ({0} != {1})", verText, ExpectedVersion);
                            return 1;
                        }

                        ZipArchiveEntry licEntry = archive.GetEntry("CinePatchWorkbench/LICENSE") ?? archive.GetEntry("PatchHub/LICENSE");
                        if (licEntry == null || licEntry.Length < 50)
                        {
                            message = "VERIFY_FAIL: Missing or empty LICENSE";
                            return 1;
                        }

                        ZipArchiveEntry tplEntry = archive.GetEntry("CinePatchWorkbench/THIRD_PARTY_LICENSES.txt") ?? archive.GetEntry("PatchHub/THIRD_PARTY_LICENSES.txt");
                        if (tplEntry == null || tplEntry.Length < 50)
                        {
                            message = "VERIFY_FAIL: Missing or empty THIRD_PARTY_LICENSES.txt";
                            return 1;
                        }

                        ZipArchiveEntry launcherEntry = archive.GetEntry("CinePatchWorkbench/CinePatchWorkbench.exe") ?? archive.GetEntry("PatchHub/PatchHub.exe");
                        ZipArchiveEntry uninstEntry = archive.GetEntry("CinePatchWorkbench/Uninstall_CinePatchWorkbench.exe") ?? archive.GetEntry("PatchHub/Uninstall_PatchHub.exe");
                        if (launcherEntry == null || uninstEntry == null)
                        {
                            message = "VERIFY_FAIL: Missing CinePatchWorkbench.exe or Uninstall_CinePatchWorkbench.exe in payload";
                            return 1;
                        }

                        for (int i = 0; i < entryCount; i++)
                        {
                            string fn = archive.Entries[i].FullName;
                            if (fn.IndexOf("..", StringComparison.Ordinal) >= 0 || fn.IndexOf(':') >= 0 || fn.IndexOf('\0') >= 0)
                            {
                                message = "VERIFY_FAIL: Unsafe entry name detected: " + fn;
                                return 1;
                            }
                        }

                        message = string.Format("VERIFY_OK entries={0}", entryCount);
                        return 0;
                    }
                }
            }
            catch (Exception ex)
            {
                message = "VERIFY_FAIL: " + ex.Message;
                return 1;
            }
        }

        public static string ReadEmbeddedLicenseText(string exePath)
        {
            StringBuilder sb = new StringBuilder();
            try
            {
                using (FileStream fs = new FileStream(exePath, FileMode.Open, FileAccess.Read, FileShare.Read))
                {
                    PayloadFooter footer = PayloadFooter.TryRead(fs);
                    if (footer != null)
                    {
                        using (SliceStream slice = new SliceStream(fs, footer.ZipOffset, footer.ZipLength, true))
                        using (ZipArchive archive = new ZipArchive(slice, ZipArchiveMode.Read, true))
                        {
                            ZipArchiveEntry lic = archive.GetEntry("CinePatchWorkbench/LICENSE") ?? archive.GetEntry("PatchHub/LICENSE");
                            if (lic != null)
                            {
                                using (StreamReader sr = new StreamReader(lic.Open(), Encoding.UTF8))
                                {
                                    sb.AppendLine(sr.ReadToEnd().Trim());
                                }
                            }

                            ZipArchiveEntry tpl = archive.GetEntry("CinePatchWorkbench/THIRD_PARTY_LICENSES.txt") ?? archive.GetEntry("PatchHub/THIRD_PARTY_LICENSES.txt");
                            if (tpl != null)
                            {
                                if (sb.Length > 0)
                                {
                                    sb.AppendLine();
                                    sb.AppendLine(new string('=', 72));
                                    sb.AppendLine();
                                }
                                using (StreamReader sr = new StreamReader(tpl.Open(), Encoding.UTF8))
                                {
                                    sb.AppendLine(sr.ReadToEnd().Trim());
                                }
                            }
                        }
                    }
                }
            }
            catch
            {
            }

            if (sb.Length == 0)
            {
                sb.AppendLine("影视补丁工作台 v1.0.0 — MIT Open Source License & Third-Party Component Notices");
                sb.AppendLine("Copyright (c) 2026 CinePatchWorkbench Open Source Contributors");
                sb.AppendLine();
                sb.AppendLine("1. CinePatchWorkbench First-Party Code (patch_hub/, web/, scripts/, installer/): MIT License.");
                sb.AppendLine("2. AI Models: SAM 2.1 Tiny & Base+ (Apache-2.0), OpenCV YuNet ONNX (MIT), Haar Cascade (BSD-3-Clause).");
                sb.AppendLine("3. Standalone Browser Engine: Unmodified Mozilla Firefox ESR (MPL-2.0).");
                sb.AppendLine("4. Standalone Media Transcoding Tools: FFmpeg / PyAV standalone binaries (BSD-3-Clause / GPLv3).");
            }
            return sb.ToString().Replace("\r\n", "\n").Replace("\n", "\r\n");
        }

        public static void ExecuteInstall(
            InstallOptions opts,
            Func<bool> isCancelled,
            InstallProgressCallback onProgress)
        {
            if (opts == null || string.IsNullOrEmpty(opts.InstallDir))
            {
                throw new ArgumentException("安装路径不能为空。");
            }

            string installRoot = Path.GetFullPath(opts.InstallDir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            string rootDrive = Path.GetPathRoot(installRoot);
            if (!string.IsNullOrEmpty(rootDrive) &&
                string.Equals(installRoot, rootDrive.TrimEnd('\\', '/'), StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException("不能直接安装到磁盘根目录，请选择子文件夹（例如 Programs\\CinePatchWorkbench）。");
            }

            StopProcessesUnderRoot(installRoot);
            Directory.CreateDirectory(installRoot);
            EnsureNotReparsePoint(installRoot);

            string installRootWithSep = installRoot + Path.DirectorySeparatorChar;
            long totalExtractedBytes = 0;

            using (FileStream fs = new FileStream(opts.ExePath, FileMode.Open, FileAccess.Read, FileShare.Read))
            {
                PayloadFooter footer = PayloadFooter.TryRead(fs);
                if (footer == null)
                {
                    throw new InvalidDataException("安装包尾部校验失败（未找到有效的 PHUB2100 ZIP64 数据段）。");
                }

                using (SliceStream slice = new SliceStream(fs, footer.ZipOffset, footer.ZipLength, true))
                using (ZipArchive archive = new ZipArchive(slice, ZipArchiveMode.Read, true))
                {
                    int totalEntries = archive.Entries.Count;
                    byte[] copyBuf = new byte[262144];

                    // Pre-validate all entry paths before touching disk
                    List<KeyValuePair<ZipArchiveEntry, string>> plan = new List<KeyValuePair<ZipArchiveEntry, string>>(totalEntries);
                    for (int i = 0; i < totalEntries; i++)
                    {
                        ZipArchiveEntry entry = archive.Entries[i];
                        string relPosix = ValidateAndNormalizeRelPath(entry.FullName);
                        if (string.IsNullOrEmpty(relPosix))
                        {
                            continue;
                        }
                        if (entry.Length < 0 || entry.Length > MaxSingleEntryBytes)
                        {
                            throw new InvalidDataException("压缩包条目大小异常: " + entry.FullName);
                        }
                        plan.Add(new KeyValuePair<ZipArchiveEntry, string>(entry, relPosix));
                    }

                    int planCount = plan.Count;
                    for (int i = 0; i < planCount; i++)
                    {
                        if (isCancelled != null && isCancelled())
                        {
                            throw new OperationCanceledException("用户已取消安装。");
                        }

                        ZipArchiveEntry entry = plan[i].Key;
                        string relPosix = plan[i].Value;

                        if (onProgress != null)
                        {
                            onProgress(i + 1, planCount, relPosix);
                        }

                        string relWin = relPosix.Replace('/', Path.DirectorySeparatorChar);
                        string destFull = Path.GetFullPath(Path.Combine(installRoot, relWin));
                        if (!destFull.StartsWith(installRootWithSep, StringComparison.OrdinalIgnoreCase))
                        {
                            throw new InvalidDataException("安全拦截：检测到非法路径越界条目 " + entry.FullName);
                        }

                        // Lossless upgrade safeguard: preserve user projects, user_data, .cache, and existing config/settings.json
                        if (ShouldPreserveUserFile(relPosix) && (File.Exists(destFull) || Directory.Exists(destFull)))
                        {
                            continue;
                        }

                        string parentDir = Path.GetDirectoryName(destFull);
                        if (!string.IsNullOrEmpty(parentDir))
                        {
                            Directory.CreateDirectory(parentDir);
                            EnsureAncestorsNotReparsePoint(parentDir, installRoot);
                        }

                        if (File.Exists(destFull))
                        {
                            EnsureNotReparsePoint(destFull);
                            File.SetAttributes(destFull, FileAttributes.Normal);
                        }

                        long entryWritten = 0;
                        using (Stream srcStream = entry.Open())
                        using (FileStream dstStream = new FileStream(destFull, FileMode.Create, FileAccess.Write, FileShare.None))
                        {
                            while (true)
                            {
                                if (isCancelled != null && isCancelled())
                                {
                                    throw new OperationCanceledException("用户已取消安装。");
                                }
                                int n = srcStream.Read(copyBuf, 0, copyBuf.Length);
                                if (n <= 0)
                                {
                                    break;
                                }
                                entryWritten += n;
                                totalExtractedBytes += n;
                                if (entryWritten > MaxSingleEntryBytes || totalExtractedBytes > MaxTotalExtractBytes)
                                {
                                    throw new InvalidDataException("解压数据体积超出安全上限。");
                                }
                                dstStream.Write(copyBuf, 0, n);
                            }
                        }

                        try
                        {
                            DateTime dt = entry.LastWriteTime.DateTime;
                            if (dt.Year >= 1980 && dt.Year <= 2100)
                            {
                                File.SetLastWriteTime(destFull, dt);
                            }
                        }
                        catch
                        {
                        }
                    }
                }
            }

            // Ensure user workspace directories & default portable config/settings.json
            Directory.CreateDirectory(Path.Combine(installRoot, "projects"));
            Directory.CreateDirectory(Path.Combine(installRoot, "config"));

            string settingsJson = Path.Combine(installRoot, @"config\settings.json");
            string settingsExample = Path.Combine(installRoot, @"config\settings.example.json");
            if (!File.Exists(settingsJson) && File.Exists(settingsExample))
            {
                File.Copy(settingsExample, settingsJson, false);
            }

            RegisterUninstaller(installRoot, totalExtractedBytes);

            // Auto-bootstrap official PyTorch CUDA/CPU wheels on fresh installs (skipped if already installed)
            string torchInit = Path.Combine(installRoot, @"engine\runtime\Lib\site-packages\torch\__init__.py");
            string pyExe = Path.Combine(installRoot, @"engine\runtime\python.exe");
            string torchScript = Path.Combine(installRoot, @"scripts\ensure_torch_runtime.py");
            if (!File.Exists(torchInit) && File.Exists(pyExe) && File.Exists(torchScript))
            {
                if (onProgress != null)
                {
                    onProgress(100, 100, "正在按本机显卡自动下载并校验官方 PyTorch 加速库 (仅首次安装)...");
                }
                try
                {
                    ProcessStartInfo tpsi = new ProcessStartInfo();
                    tpsi.FileName = pyExe;
                    tpsi.Arguments = "-B -X utf8 \"" + torchScript + "\"";
                    tpsi.WorkingDirectory = installRoot;
                    tpsi.UseShellExecute = false;
                    tpsi.CreateNoWindow = true;
                    using (Process tproc = Process.Start(tpsi))
                    {
                        if (tproc != null)
                        {
                            tproc.WaitForExit();
                        }
                    }
                }
                catch
                {
                }
            }

            string launcherExe = Path.Combine(installRoot, "CinePatchWorkbench.exe");
            string uninstallExe = Path.Combine(installRoot, "Uninstall_CinePatchWorkbench.exe");
            string iconPath = File.Exists(launcherExe)
                ? (launcherExe + ",0")
                : Path.Combine(installRoot, @"browser\app.ico");

            if (opts.CreateStartMenuShortcut)
            {
                string programsDir = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
                if (!string.IsNullOrEmpty(programsDir))
                {
                    string groupDir = Path.Combine(programsDir, "影视补丁工作台");
                    Directory.CreateDirectory(groupDir);
                    TryCreateShortcut(
                        Path.Combine(groupDir, "影视补丁工作台 v1.0.lnk"),
                        launcherExe,
                        installRoot,
                        iconPath,
                        "影视补丁工作台 v1.0.0 — 视频局部补丁无痕合成与多账号协同工作台"
                    );
                    if (File.Exists(uninstallExe))
                    {
                        TryCreateShortcut(
                            Path.Combine(groupDir, "卸载 影视补丁工作台.lnk"),
                            uninstallExe,
                            installRoot,
                            uninstallExe + ",0",
                            "卸载 影视补丁工作台 v1.0.0"
                        );
                    }
                }
            }

            if (opts.CreateDesktopShortcut)
            {
                string desktopDir = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
                if (!string.IsNullOrEmpty(desktopDir) && Directory.Exists(desktopDir))
                {
                    TryCreateShortcut(
                        Path.Combine(desktopDir, "影视补丁工作台.lnk"),
                        launcherExe,
                        installRoot,
                        iconPath,
                        "影视补丁工作台 v1.0.0 — 视频局部补丁无痕合成与多账号协同工作台"
                    );
                }
            }

            if (opts.LaunchAfterInstall && File.Exists(launcherExe))
            {
                try
                {
                    ProcessStartInfo psi = new ProcessStartInfo();
                    psi.FileName = launcherExe;
                    psi.WorkingDirectory = installRoot;
                    psi.UseShellExecute = false;
                    Process.Start(psi);
                }
                catch
                {
                }
            }
        }

        private static string ValidateAndNormalizeRelPath(string rawName)
        {
            if (string.IsNullOrEmpty(rawName))
            {
                return null;
            }
            if (rawName.IndexOf('\0') >= 0 || rawName.IndexOf('\\') >= 0 || rawName.IndexOf(':') >= 0)
            {
                throw new InvalidDataException("非法压缩包路径条目: " + rawName);
            }

            string rel = rawName;
            if (rel.StartsWith("CinePatchWorkbench/", StringComparison.Ordinal))
            {
                rel = rel.Substring("CinePatchWorkbench/".Length);
            }
            else if (rel.StartsWith("PatchHub/", StringComparison.Ordinal))
            {
                rel = rel.Substring("PatchHub/".Length);
            }

            if (string.IsNullOrEmpty(rel) || rel.EndsWith("/", StringComparison.Ordinal))
            {
                return null;
            }
            if (rel.StartsWith("/", StringComparison.Ordinal))
            {
                throw new InvalidDataException("禁止绝对路径压缩包条目: " + rawName);
            }

            string[] parts = rel.Split('/');
            for (int i = 0; i < parts.Length; i++)
            {
                string seg = parts[i];
                if (string.IsNullOrEmpty(seg) || seg == "." || seg == "..")
                {
                    throw new InvalidDataException("禁止路径穿越压缩包条目: " + rawName);
                }
            }
            return rel;
        }

        private static bool ShouldPreserveUserFile(string relPosix)
        {
            if (string.Equals(relPosix, "config/settings.json", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
            if (relPosix.StartsWith("projects/", StringComparison.OrdinalIgnoreCase) ||
                relPosix.StartsWith("user_data/", StringComparison.OrdinalIgnoreCase) ||
                relPosix.StartsWith(".cache/", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
            return false;
        }

        private static void EnsureAncestorsNotReparsePoint(string dirPath, string stopAtRoot)
        {
            string cur = Path.GetFullPath(dirPath).TrimEnd('\\', '/');
            string root = Path.GetFullPath(stopAtRoot).TrimEnd('\\', '/');
            while (!string.IsNullOrEmpty(cur) && cur.Length >= root.Length)
            {
                EnsureNotReparsePoint(cur);
                if (string.Equals(cur, root, StringComparison.OrdinalIgnoreCase))
                {
                    break;
                }
                string parent = Path.GetDirectoryName(cur);
                if (string.IsNullOrEmpty(parent) || string.Equals(parent, cur, StringComparison.OrdinalIgnoreCase))
                {
                    break;
                }
                cur = parent;
            }
        }

        private static void EnsureNotReparsePoint(string path)
        {
            if (!File.Exists(path) && !Directory.Exists(path))
            {
                return;
            }
            FileAttributes attr = File.GetAttributes(path);
            if ((attr & FileAttributes.ReparsePoint) != 0)
            {
                throw new InvalidDataException("安全拦截：目标路径包含符号链接或挂载点: " + path);
            }
        }

        private static void StopProcessesUnderRoot(string installRoot)
        {
            if (!Directory.Exists(installRoot))
            {
                return;
            }
            string prefix = installRoot + Path.DirectorySeparatorChar;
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
                    if (!string.IsNullOrEmpty(exe) && exe.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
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

        private static void RegisterUninstaller(string installRoot, long extractedBytes)
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.CreateSubKey(UninstallRegSubKey))
                {
                    if (key == null)
                    {
                        return;
                    }
                    string launcherPath = Path.Combine(installRoot, "CinePatchWorkbench.exe");
                    string uninstPath = Path.Combine(installRoot, "Uninstall_CinePatchWorkbench.exe");

                    key.SetValue("DisplayName", "影视补丁工作台 v1.0.0", RegistryValueKind.String);
                    key.SetValue("DisplayVersion", ExpectedVersion, RegistryValueKind.String);
                    key.SetValue("Publisher", "影视补丁工作台", RegistryValueKind.String);
                    key.SetValue("DisplayIcon", launcherPath + ",0", RegistryValueKind.String);
                    key.SetValue("UninstallString", "\"" + uninstPath + "\"", RegistryValueKind.String);
                    key.SetValue("QuietUninstallString", "\"" + uninstPath + "\" /S", RegistryValueKind.String);
                    key.SetValue("InstallLocation", installRoot, RegistryValueKind.String);
                    key.SetValue("InstallDate", DateTime.Now.ToString("yyyyMMdd"), RegistryValueKind.String);
                    key.SetValue("NoModify", 1, RegistryValueKind.DWord);
                    key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
                    int sizeKb = (int)Math.Min((long)int.MaxValue, Math.Max(1024L, extractedBytes / 1024L));
                    key.SetValue("EstimatedSize", sizeKb, RegistryValueKind.DWord);
                }
            }
            catch
            {
            }
        }

        private static void TryCreateShortcut(
            string lnkPath,
            string targetPath,
            string workingDir,
            string iconLocation,
            string description)
        {
            object shell = null;
            object shortcut = null;
            try
            {
                Type shellType = Type.GetTypeFromProgID("WScript.Shell");
                if (shellType == null)
                {
                    return;
                }
                shell = Activator.CreateInstance(shellType);
                shortcut = shellType.InvokeMember(
                    "CreateShortcut",
                    BindingFlags.InvokeMethod,
                    null,
                    shell,
                    new object[] { lnkPath }
                );
                if (shortcut == null)
                {
                    return;
                }
                Type scType = shortcut.GetType();
                scType.InvokeMember("TargetPath", BindingFlags.SetProperty, null, shortcut, new object[] { targetPath });
                scType.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, shortcut, new object[] { workingDir });
                if (!string.IsNullOrEmpty(iconLocation))
                {
                    scType.InvokeMember("IconLocation", BindingFlags.SetProperty, null, shortcut, new object[] { iconLocation });
                }
                if (!string.IsNullOrEmpty(description))
                {
                    scType.InvokeMember("Description", BindingFlags.SetProperty, null, shortcut, new object[] { description });
                }
                scType.InvokeMember("Save", BindingFlags.InvokeMethod, null, shortcut, null);
            }
            catch
            {
            }
            finally
            {
                if (shortcut != null && Marshal.IsComObject(shortcut))
                {
                    Marshal.FinalReleaseComObject(shortcut);
                }
                if (shell != null && Marshal.IsComObject(shell))
                {
                    Marshal.FinalReleaseComObject(shell);
                }
            }
        }
    }

    internal sealed class SetupWizardForm : Form
    {
        private readonly string _exePath;
        private Panel _headerPanel;
        private Label _lblTitle;
        private Label _lblModeBadge;
        private TextBox _txtLicense;
        private CheckBox _chkAgree;
        private Label _lblPathTitle;
        private TextBox _txtInstallPath;
        private Button _btnBrowse;
        private CheckBox _chkDesktop;
        private CheckBox _chkStartMenu;
        private CheckBox _chkLaunchNow;
        private ProgressBar _progressBar;
        private Label _lblStatus;
        private Button _btnInstall;
        private Button _btnCancel;

        private Thread _workerThread;
        private volatile bool _isInstalling;
        private volatile bool _cancelRequested;

        public SetupWizardForm(string exePath)
        {
            _exePath = exePath;
            InitializeWizardUi();
            UpdateInstallModeBadge();
        }

        private void InitializeWizardUi()
        {
            SuspendLayout();

            AutoScaleDimensions = new SizeF(96F, 96F);
            AutoScaleMode = AutoScaleMode.Dpi;
            ClientSize = new Size(720, 500);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.FromArgb(248, 250, 252);
            Font = new Font("Microsoft YaHei UI", 9F, FontStyle.Regular, GraphicsUnit.Point);
            Text = "影视补丁工作台 v1.0.0 安装与无损升级向导";

            try
            {
                Icon appIcon = Icon.ExtractAssociatedIcon(_exePath);
                if (appIcon != null)
                {
                    Icon = appIcon;
                }
            }
            catch
            {
            }

            // Header Banner
            _headerPanel = new Panel();
            _headerPanel.BackColor = Color.FromArgb(15, 23, 42);
            _headerPanel.Location = new Point(0, 0);
            _headerPanel.Size = new Size(720, 78);

            _lblTitle = new Label();
            _lblTitle.AutoSize = false;
            _lblTitle.Location = new Point(22, 14);
            _lblTitle.Size = new Size(676, 28);
            _lblTitle.ForeColor = Color.White;
            _lblTitle.Font = new Font("Microsoft YaHei UI", 12.5F, FontStyle.Bold, GraphicsUnit.Point);
            _lblTitle.Text = "影视补丁工作台 v1.0.0 — 视频局部补丁无痕合成与多账号协同工作台";

            _lblModeBadge = new Label();
            _lblModeBadge.AutoSize = false;
            _lblModeBadge.Location = new Point(24, 46);
            _lblModeBadge.Size = new Size(674, 22);
            _lblModeBadge.ForeColor = Color.FromArgb(125, 211, 252);
            _lblModeBadge.Font = new Font("Microsoft YaHei UI", 9F, FontStyle.Regular, GraphicsUnit.Point);

            _headerPanel.Controls.Add(_lblTitle);
            _headerPanel.Controls.Add(_lblModeBadge);

            // License Box
            Label lblLicHeader = new Label();
            lblLicHeader.AutoSize = true;
            lblLicHeader.Location = new Point(22, 90);
            lblLicHeader.ForeColor = Color.FromArgb(30, 41, 59);
            lblLicHeader.Font = new Font("Microsoft YaHei UI", 9F, FontStyle.Bold, GraphicsUnit.Point);
            lblLicHeader.Text = "开源许可协议与第三方组件合规声明：";

            _txtLicense = new TextBox();
            _txtLicense.Location = new Point(22, 112);
            _txtLicense.Size = new Size(676, 138);
            _txtLicense.Multiline = true;
            _txtLicense.ReadOnly = true;
            _txtLicense.ScrollBars = ScrollBars.Vertical;
            _txtLicense.BackColor = Color.White;
            _txtLicense.ForeColor = Color.FromArgb(51, 65, 85);
            _txtLicense.Font = new Font("Consolas", 8.5F, FontStyle.Regular, GraphicsUnit.Point);
            _txtLicense.Text = InstallerEngine.ReadEmbeddedLicenseText(_exePath);
            _txtLicense.SelectionStart = 0;
            _txtLicense.SelectionLength = 0;

            _chkAgree = new CheckBox();
            _chkAgree.AutoSize = true;
            _chkAgree.Location = new Point(22, 258);
            _chkAgree.ForeColor = Color.FromArgb(15, 23, 42);
            _chkAgree.Text = "我已阅读并同意开源许可协议与第三方组件声明 (MIT / Apache-2.0 / MPL-2.0 / GPLv3)";
            _chkAgree.CheckedChanged += delegate(object s, EventArgs e)
            {
                if (!_isInstalling)
                {
                    _btnInstall.Enabled = _chkAgree.Checked;
                }
            };

            // Target Path
            _lblPathTitle = new Label();
            _lblPathTitle.AutoSize = true;
            _lblPathTitle.Location = new Point(22, 288);
            _lblPathTitle.ForeColor = Color.FromArgb(30, 41, 59);
            _lblPathTitle.Font = new Font("Microsoft YaHei UI", 9F, FontStyle.Bold, GraphicsUnit.Point);
            _lblPathTitle.Text = "安装目标路径（默认当前用户目录，免 UAC 管理员提权）：";

            _txtInstallPath = new TextBox();
            _txtInstallPath.Location = new Point(22, 310);
            _txtInstallPath.Size = new Size(578, 26);
            _txtInstallPath.Text = InstallerEngine.GetDefaultInstallDirectory();
            _txtInstallPath.TextChanged += delegate(object s, EventArgs e)
            {
                UpdateInstallModeBadge();
            };

            _btnBrowse = new Button();
            _btnBrowse.Location = new Point(608, 308);
            _btnBrowse.Size = new Size(90, 28);
            _btnBrowse.Text = "浏览...";
            _btnBrowse.UseVisualStyleBackColor = true;
            _btnBrowse.Click += OnBrowseClicked;

            // Options Checkboxes
            _chkDesktop = new CheckBox();
            _chkDesktop.AutoSize = true;
            _chkDesktop.Location = new Point(22, 348);
            _chkDesktop.Checked = true;
            _chkDesktop.Text = "创建桌面快捷方式";

            _chkStartMenu = new CheckBox();
            _chkStartMenu.AutoSize = true;
            _chkStartMenu.Location = new Point(188, 348);
            _chkStartMenu.Checked = true;
            _chkStartMenu.Text = "创建开始菜单快捷方式";

            _chkLaunchNow = new CheckBox();
            _chkLaunchNow.AutoSize = true;
            _chkLaunchNow.Location = new Point(382, 348);
            _chkLaunchNow.Checked = true;
            _chkLaunchNow.Text = "安装完成后立即启动 影视补丁工作台";

            // Progress Bar & Status Label
            _progressBar = new ProgressBar();
            _progressBar.Location = new Point(22, 384);
            _progressBar.Size = new Size(676, 22);
            _progressBar.Minimum = 0;
            _progressBar.Maximum = 1000;
            _progressBar.Value = 0;

            _lblStatus = new Label();
            _lblStatus.AutoSize = false;
            _lblStatus.Location = new Point(22, 412);
            _lblStatus.Size = new Size(676, 22);
            _lblStatus.ForeColor = Color.FromArgb(71, 85, 105);
            _lblStatus.Text = "准备就绪。勾选上方许可协议后即可开始安装。";

            // Bottom Action Buttons
            _btnInstall = new Button();
            _btnInstall.Location = new Point(464, 448);
            _btnInstall.Size = new Size(124, 36);
            _btnInstall.FlatStyle = FlatStyle.Flat;
            _btnInstall.BackColor = Color.FromArgb(37, 99, 235);
            _btnInstall.ForeColor = Color.White;
            _btnInstall.Font = new Font("Microsoft YaHei UI", 9.5F, FontStyle.Bold, GraphicsUnit.Point);
            _btnInstall.Text = "立即安装";
            _btnInstall.Enabled = false;
            _btnInstall.Click += OnInstallClicked;

            _btnCancel = new Button();
            _btnCancel.Location = new Point(598, 448);
            _btnCancel.Size = new Size(100, 36);
            _btnCancel.Text = "取消";
            _btnCancel.UseVisualStyleBackColor = true;
            _btnCancel.Click += OnCancelClicked;

            Controls.Add(_headerPanel);
            Controls.Add(lblLicHeader);
            Controls.Add(_txtLicense);
            Controls.Add(_chkAgree);
            Controls.Add(_lblPathTitle);
            Controls.Add(_txtInstallPath);
            Controls.Add(_btnBrowse);
            Controls.Add(_chkDesktop);
            Controls.Add(_chkStartMenu);
            Controls.Add(_chkLaunchNow);
            Controls.Add(_progressBar);
            Controls.Add(_lblStatus);
            Controls.Add(_btnInstall);
            Controls.Add(_btnCancel);

            FormClosing += OnFormClosing;
            ResumeLayout(false);
            PerformLayout();
        }

        private void UpdateInstallModeBadge()
        {
            string target = (_txtInstallPath != null ? _txtInstallPath.Text : string.Empty).Trim();
            bool isUpgrade = InstallerEngine.IsExistingInstallation(target);
            if (isUpgrade)
            {
                _lblModeBadge.ForeColor = Color.FromArgb(110, 231, 183);
                _lblModeBadge.Text = "检测到已安装版本，将执行无损升级并保留工程与配置";
                if (_btnInstall != null && !_isInstalling)
                {
                    _btnInstall.Text = "无损升级";
                }
            }
            else
            {
                _lblModeBadge.ForeColor = Color.FromArgb(125, 211, 252);
                _lblModeBadge.Text = "全新安装 · Windows 10/11 x64 独立单引擎 (内置 Python 3.13 + SAM 2.1 + YuNet + Firefox ESR)";
                if (_btnInstall != null && !_isInstalling)
                {
                    _btnInstall.Text = "立即安装";
                }
            }
        }

        private void OnBrowseClicked(object sender, EventArgs e)
        {
            using (FolderBrowserDialog dlg = new FolderBrowserDialog())
            {
                dlg.Description = "选择 影视补丁工作台 v1.0.0 安装目录：";
                dlg.ShowNewFolderButton = true;
                if (!string.IsNullOrEmpty(_txtInstallPath.Text) && Directory.Exists(_txtInstallPath.Text))
                {
                    dlg.SelectedPath = _txtInstallPath.Text;
                }
                if (dlg.ShowDialog(this) == DialogResult.OK && !string.IsNullOrEmpty(dlg.SelectedPath))
                {
                    string selected = dlg.SelectedPath;
                    if (!selected.EndsWith("CinePatchWorkbench", StringComparison.OrdinalIgnoreCase) &&
                        !InstallerEngine.IsExistingInstallation(selected))
                    {
                        selected = Path.Combine(selected, "CinePatchWorkbench");
                    }
                    _txtInstallPath.Text = selected;
                }
            }
        }

        private void OnInstallClicked(object sender, EventArgs e)
        {
            if (_isInstalling)
            {
                return;
            }
            string targetDir = _txtInstallPath.Text.Trim();
            if (string.IsNullOrEmpty(targetDir))
            {
                MessageBox.Show(this, "请输入有效的安装目录。", "提示", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }

            InstallOptions opts = new InstallOptions();
            opts.ExePath = _exePath;
            opts.InstallDir = targetDir;
            opts.CreateDesktopShortcut = _chkDesktop.Checked;
            opts.CreateStartMenuShortcut = _chkStartMenu.Checked;
            opts.LaunchAfterInstall = _chkLaunchNow.Checked;

            _isInstalling = true;
            _cancelRequested = false;
            SetInputsEnabled(false);
            _progressBar.Value = 0;
            _lblStatus.Text = "正在校验安装包并准备解压文件...";

            _workerThread = new Thread(delegate()
            {
                RunInstallWorker(opts);
            });
            _workerThread.IsBackground = true;
            _workerThread.Start();
        }

        private void RunInstallWorker(InstallOptions opts)
        {
            int lastTick = 0;
            try
            {
                InstallerEngine.ExecuteInstall(
                    opts,
                    delegate() { return _cancelRequested; },
                    delegate(int current, int total, string relPath)
                    {
                        int now = Environment.TickCount;
                        if (current == total || unchecked(now - lastTick) >= 40)
                        {
                            lastTick = now;
                            int permille = total > 0 ? (int)((long)current * 1000L / (long)total) : 0;
                            if (permille > 1000) permille = 1000;
                            SafeInvokeUi(delegate()
                            {
                                _progressBar.Value = permille;
                                _lblStatus.Text = string.Format("[{0}/{1}] 正在写入: {2}", current, total, relPath);
                            });
                        }
                    }
                );

                SafeInvokeUi(delegate()
                {
                    _isInstalling = false;
                    _progressBar.Value = 1000;
                    _lblStatus.Text = "影视补丁工作台 v1.0.0 安装完成！";
                    if (!opts.LaunchAfterInstall)
                    {
                        MessageBox.Show(
                            this,
                            string.Format("影视补丁工作台 v1.0.0 已成功安装至：\r\n{0}", opts.InstallDir),
                            "安装完成",
                            MessageBoxButtons.OK,
                            MessageBoxIcon.Information
                        );
                    }
                    Close();
                });
            }
            catch (OperationCanceledException)
            {
                SafeInvokeUi(delegate()
                {
                    _isInstalling = false;
                    SetInputsEnabled(true);
                    _lblStatus.Text = "安装已取消（已有工程与配置文件未被破坏）。";
                });
            }
            catch (Exception ex)
            {
                SafeInvokeUi(delegate()
                {
                    _isInstalling = false;
                    SetInputsEnabled(true);
                    _lblStatus.Text = "安装失败: " + ex.Message;
                    MessageBox.Show(
                        this,
                        string.Format("安装过程中发生错误：\r\n{0}", ex.Message),
                        "影视补丁工作台 安装错误",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                });
            }
        }

        private void SafeInvokeUi(MethodInvoker action)
        {
            try
            {
                if (!IsDisposed && IsHandleCreated)
                {
                    BeginInvoke(action);
                }
            }
            catch
            {
            }
        }

        private void SetInputsEnabled(bool enabled)
        {
            _chkAgree.Enabled = enabled;
            _txtInstallPath.Enabled = enabled;
            _btnBrowse.Enabled = enabled;
            _chkDesktop.Enabled = enabled;
            _chkStartMenu.Enabled = enabled;
            _chkLaunchNow.Enabled = enabled;
            _btnInstall.Enabled = enabled && _chkAgree.Checked;
        }

        private void OnCancelClicked(object sender, EventArgs e)
        {
            if (_isInstalling)
            {
                DialogResult res = MessageBox.Show(
                    this,
                    "正在解压程序文件，确定要中止安装吗？",
                    "确认取消",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Question,
                    MessageBoxDefaultButton.Button2
                );
                if (res == DialogResult.Yes)
                {
                    _cancelRequested = true;
                    _lblStatus.Text = "正在安全停止写入...";
                }
                return;
            }
            Close();
        }

        private void OnFormClosing(object sender, FormClosingEventArgs e)
        {
            if (_isInstalling && !_cancelRequested)
            {
                e.Cancel = true;
                OnCancelClicked(sender, EventArgs.Empty);
            }
        }
    }

    internal static class Program
    {
        private const int ATTACH_PARENT_PROCESS = -1;
        private const int STD_OUTPUT_HANDLE = -11;
        private const int STD_ERROR_HANDLE = -12;

        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AttachConsole(int dwProcessId);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern IntPtr GetStdHandle(int nStdHandle);

        [DllImport("kernel32.dll")]
        private static extern uint GetFileType(IntPtr hFile);

        [STAThread]
        private static int Main(string[] args)
        {
            string exePath = Assembly.GetExecutingAssembly().Location;
            if (string.IsNullOrEmpty(exePath))
            {
                exePath = Process.GetCurrentProcess().MainModule.FileName;
            }

            bool modeVerify = false;
            bool modeSilent = false;
            bool noIcons = false;
            bool noDesktop = false;
            string explicitInstallDir = null;

            if (args != null)
            {
                for (int i = 0; i < args.Length; i++)
                {
                    string a = args[i] ?? string.Empty;
                    if (string.Equals(a, "/VERIFY", StringComparison.OrdinalIgnoreCase) ||
                        string.Equals(a, "--verify", StringComparison.OrdinalIgnoreCase))
                    {
                        modeVerify = true;
                    }
                    else if (string.Equals(a, "/S", StringComparison.OrdinalIgnoreCase) ||
                             string.Equals(a, "-S", StringComparison.OrdinalIgnoreCase) ||
                             string.Equals(a, "--silent", StringComparison.OrdinalIgnoreCase) ||
                             string.Equals(a, "/SILENT", StringComparison.OrdinalIgnoreCase) ||
                             string.Equals(a, "/VERYSILENT", StringComparison.OrdinalIgnoreCase))
                    {
                        modeSilent = true;
                    }
                    else if (string.Equals(a, "/NOICONS", StringComparison.OrdinalIgnoreCase) ||
                             string.Equals(a, "--no-icons", StringComparison.OrdinalIgnoreCase))
                    {
                        noIcons = true;
                    }
                    else if (string.Equals(a, "/NODESKTOP", StringComparison.OrdinalIgnoreCase) ||
                             string.Equals(a, "--no-desktop", StringComparison.OrdinalIgnoreCase))
                    {
                        noDesktop = true;
                    }
                    else if (a.StartsWith("/D=", StringComparison.OrdinalIgnoreCase))
                    {
                        explicitInstallDir = a.Substring(3).Trim('\"').Trim();
                    }
                }
            }

            // Support NSIS-style unquoted tail `/D=C:\Path With Spaces\PatchHub`
            if (string.IsNullOrEmpty(explicitInstallDir))
            {
                string rawCmd = Environment.CommandLine ?? string.Empty;
                int dIdx = rawCmd.IndexOf(" /D=", StringComparison.OrdinalIgnoreCase);
                if (dIdx >= 0)
                {
                    explicitInstallDir = rawCmd.Substring(dIdx + 4).Trim().Trim('\"');
                }
            }

            if (modeVerify)
            {
                string verifyMsg;
                int rc = InstallerEngine.VerifyEmbeddedPayload(exePath, out verifyMsg);
                WriteCliLine(exePath, verifyMsg, rc != 0);
                return rc;
            }

            if (modeSilent)
            {
                try
                {
                    InstallOptions opts = new InstallOptions();
                    opts.ExePath = exePath;
                    opts.InstallDir = !string.IsNullOrEmpty(explicitInstallDir)
                        ? explicitInstallDir
                        : InstallerEngine.GetDefaultInstallDirectory();
                    opts.CreateStartMenuShortcut = !noIcons;
                    opts.CreateDesktopShortcut = false && !noDesktop;
                    opts.LaunchAfterInstall = false;

                    InstallerEngine.ExecuteInstall(opts, null, null);
                    return 0;
                }
                catch (Exception ex)
                {
                    WriteCliLine(exePath, "INSTALL_FAIL: " + ex.Message, true);
                    return 1;
                }
            }

            try
            {
                SetProcessDPIAware();
            }
            catch
            {
            }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new SetupWizardForm(exePath));
            return 0;
        }

        private static void WriteCliLine(string exePath, string line, bool isError)
        {
            byte[] payload = Encoding.UTF8.GetBytes(line + Environment.NewLine);
            int stdId = isError ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE;
            bool wrote = false;

            try
            {
                IntPtr h = GetStdHandle(stdId);
                if (h != IntPtr.Zero && h != new IntPtr(-1) && GetFileType(h) != 0)
                {
                    Stream s = isError ? Console.OpenStandardError() : Console.OpenStandardOutput();
                    if (s != null && s.CanWrite)
                    {
                        s.Write(payload, 0, payload.Length);
                        s.Flush();
                        wrote = true;
                    }
                }
            }
            catch
            {
            }

            if (!wrote)
            {
                try
                {
                    if (AttachConsole(ATTACH_PARENT_PROCESS))
                    {
                        Stream s = isError ? Console.OpenStandardError() : Console.OpenStandardOutput();
                        if (s != null && s.CanWrite)
                        {
                            s.Write(payload, 0, payload.Length);
                            s.Flush();
                            wrote = true;
                        }
                    }
                }
                catch
                {
                }
            }

            if (!wrote)
            {
                try
                {
                    File.WriteAllText(exePath + ".verify.txt", line + Environment.NewLine, new UTF8Encoding(false));
                }
                catch
                {
                }
            }
        }
    }
}
