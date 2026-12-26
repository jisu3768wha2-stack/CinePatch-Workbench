// SPDX-License-Identifier: MIT
// CinePatchWorkbench (影视补丁工作台 v1.0.0) — Native Windows x64 Windowless Launcher (CinePatchWorkbench.exe)
// Compiled with .NET Framework 4.x x64 csc.exe (C# 5 compatible).

using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("CinePatchWorkbench")]
[assembly: AssemblyDescription("影视补丁工作台 (CinePatchWorkbench) v1.0.0 Native x64 Windowless Launcher")]
[assembly: AssemblyConfiguration("")]
[assembly: AssemblyCompany("CinePatchWorkbench")]
[assembly: AssemblyProduct("CinePatchWorkbench (影视补丁工作台)")]
[assembly: AssemblyCopyright("Copyright (c) 2026 CinePatchWorkbench Contributors (MIT License)")]
[assembly: AssemblyTrademark("")]
[assembly: AssemblyCulture("")]
[assembly: ComVisible(false)]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

namespace PatchHub.Launcher
{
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
            TryEnableDpiAndStyles();

            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            if (string.IsNullOrEmpty(baseDir))
            {
                baseDir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
            }
            string appRoot = TrimTrailingSeparators(baseDir);

            string cliScript = Path.Combine(appRoot, @"scripts\run_cli.py");
            if (!File.Exists(cliScript))
            {
                ShowFatalError(
                    string.Format(
                        "未找到影视补丁工作台核心启动脚本：\r\n{0}\r\n\r\n请确认安装目录完整，或重新运行影视补丁工作台 v1.0.0 安装程序进行无损修复。",
                        cliScript
                    )
                );
                return 2;
            }

            bool isGuiApp = (args == null || args.Length == 0 ||
                string.Equals(args[0], "app", StringComparison.OrdinalIgnoreCase));

            string pyBin = ResolvePythonExecutable(appRoot, isGuiApp);
            if (string.IsNullOrEmpty(pyBin))
            {
                ShowFatalError(
                    string.Format(
                        "未找到内置 Python 运行时：\r\n{0}\r\n\r\n请重新运行影视补丁工作台 v1.0.0 安装向导恢复运行环境。",
                        Path.Combine(appRoot, @"engine\runtime\pythonw.exe")
                    )
                );
                return 3;
            }

            StringBuilder argBuilder = new StringBuilder();
            argBuilder.Append("-B -X utf8 ");
            argBuilder.Append(QuoteArgument(cliScript));

            if (args == null || args.Length == 0)
            {
                argBuilder.Append(" app --port 19880");
            }
            else
            {
                for (int i = 0; i < args.Length; i++)
                {
                    argBuilder.Append(' ');
                    argBuilder.Append(QuoteArgument(args[i]));
                }
            }

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = pyBin;
            psi.Arguments = argBuilder.ToString();
            psi.WorkingDirectory = appRoot;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            psi.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";

            try
            {
                if (isGuiApp)
                {
                    Process proc = Process.Start(psi);
                    if (proc == null)
                    {
                        ShowFatalError("无法启动影视补丁工作台后台进程。");
                        return 4;
                    }
                    return 0;
                }
                else
                {
                    return RunCliAndForwardStreams(psi);
                }
            }
            catch (Exception ex)
            {
                ShowFatalError(
                    string.Format("启动影视补丁工作台 v1.0.0 时发生异常：\r\n{0}", ex.Message)
                );
                return 1;
            }
        }

        private static int RunCliAndForwardStreams(ProcessStartInfo psi)
        {
            bool hasOut = HasValidStdHandle(STD_OUTPUT_HANDLE);
            bool hasErr = HasValidStdHandle(STD_ERROR_HANDLE);
            if (!hasOut && !hasErr)
            {
                try
                {
                    AttachConsole(ATTACH_PARENT_PROCESS);
                }
                catch
                {
                }
            }

            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;

            using (Process proc = new Process())
            {
                proc.StartInfo = psi;
                Stream parentOut = TryOpenStdStream(true);
                Stream parentErr = TryOpenStdStream(false);
                object syncLock = new object();

                proc.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e)
                {
                    if (e.Data != null && parentOut != null)
                    {
                        byte[] bytes = Encoding.UTF8.GetBytes(e.Data + Environment.NewLine);
                        lock (syncLock)
                        {
                            try
                            {
                                parentOut.Write(bytes, 0, bytes.Length);
                                parentOut.Flush();
                            }
                            catch
                            {
                            }
                        }
                    }
                };

                proc.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e)
                {
                    if (e.Data != null && parentErr != null)
                    {
                        byte[] bytes = Encoding.UTF8.GetBytes(e.Data + Environment.NewLine);
                        lock (syncLock)
                        {
                            try
                            {
                                parentErr.Write(bytes, 0, bytes.Length);
                                parentErr.Flush();
                            }
                            catch
                            {
                            }
                        }
                    }
                };

                proc.Start();
                proc.BeginOutputReadLine();
                proc.BeginErrorReadLine();
                proc.WaitForExit();
                return proc.ExitCode;
            }
        }

        private static bool HasValidStdHandle(int handleId)
        {
            try
            {
                IntPtr h = GetStdHandle(handleId);
                if (h == IntPtr.Zero || h == new IntPtr(-1))
                {
                    return false;
                }
                return GetFileType(h) != 0;
            }
            catch
            {
                return false;
            }
        }

        private static Stream TryOpenStdStream(bool isStdout)
        {
            try
            {
                Stream s = isStdout ? Console.OpenStandardOutput() : Console.OpenStandardError();
                if (s != null && s.CanWrite)
                {
                    return s;
                }
            }
            catch
            {
            }
            return null;
        }

        private static string ResolvePythonExecutable(string appRoot, bool preferWindowless)
        {
            string envOverride = Environment.GetEnvironmentVariable("PATCHHUB_PYTHON");
            if (!string.IsNullOrEmpty(envOverride) && File.Exists(envOverride))
            {
                return envOverride;
            }

            string[] candidates;
            if (preferWindowless)
            {
                candidates = new string[]
                {
                    Path.Combine(appRoot, @"engine\runtime\pythonw.exe"),
                    Path.Combine(appRoot, @"engine\runtime\python.exe"),
                    Path.Combine(appRoot, @".venv\Scripts\pythonw.exe"),
                    Path.Combine(appRoot, @".venv\Scripts\python.exe")
                };
            }
            else
            {
                candidates = new string[]
                {
                    Path.Combine(appRoot, @"engine\runtime\python.exe"),
                    Path.Combine(appRoot, @".venv\Scripts\python.exe"),
                    Path.Combine(appRoot, @"engine\runtime\pythonw.exe"),
                    Path.Combine(appRoot, @".venv\Scripts\pythonw.exe")
                };
            }

            for (int i = 0; i < candidates.Length; i++)
            {
                if (File.Exists(candidates[i]))
                {
                    return candidates[i];
                }
            }
            return null;
        }

        private static string TrimTrailingSeparators(string path)
        {
            if (string.IsNullOrEmpty(path))
            {
                return Directory.GetCurrentDirectory();
            }
            string root = Path.GetPathRoot(path);
            string trimmed = path.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            if (!string.IsNullOrEmpty(root) && trimmed.Length < root.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar).Length)
            {
                return root;
            }
            if (trimmed.Length == 2 && trimmed[1] == ':')
            {
                return trimmed + "\\";
            }
            return trimmed;
        }

        private static string QuoteArgument(string arg)
        {
            if (arg == null)
            {
                return "\"\"";
            }
            if (arg.Length > 0 && arg.IndexOfAny(new char[] { ' ', '\t', '\n', '\v', '\"' }) == -1)
            {
                return arg;
            }

            StringBuilder sb = new StringBuilder();
            sb.Append('\"');
            for (int i = 0; i < arg.Length; i++)
            {
                int backslashes = 0;
                while (i < arg.Length && arg[i] == '\\')
                {
                    backslashes++;
                    i++;
                }

                if (i == arg.Length)
                {
                    sb.Append('\\', backslashes * 2);
                    break;
                }
                else if (arg[i] == '\"')
                {
                    sb.Append('\\', backslashes * 2 + 1);
                    sb.Append('\"');
                }
                else
                {
                    sb.Append('\\', backslashes);
                    sb.Append(arg[i]);
                }
            }
            sb.Append('\"');
            return sb.ToString();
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

        private static void ShowFatalError(string message)
        {
            if (string.Equals(Environment.GetEnvironmentVariable("PATCHHUB_HEADLESS_TEST"), "1", StringComparison.Ordinal))
            {
                try
                {
                    Stream err = TryOpenStdStream(false);
                    if (err != null)
                    {
                        byte[] data = Encoding.UTF8.GetBytes(message + Environment.NewLine);
                        err.Write(data, 0, data.Length);
                        err.Flush();
                    }
                }
                catch
                {
                }
                return;
            }

            MessageBox.Show(
                message,
                "影视补丁工作台 v1.0.0 启动错误",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
        }
    }
}
