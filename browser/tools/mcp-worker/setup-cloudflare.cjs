#!/usr/bin/env node
'use strict';

/**
 * 火狐多账户管理 · 云端远程 MCP 网关一键自动配置器 (Node.js 原生交互版)
 * 彻底解决 Windows CMD/PowerShell 编码乱码、whoami 假阳性退出码、以及管道导致 Wrangler 非交互报错问题
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const crypto = require('node:crypto');
const { spawnSync } = require('node:child_process');

const WORKER_DIR = __dirname;
const TOOLS_DIR = path.dirname(WORKER_DIR);
const SECRET_FILE = path.join(WORKER_DIR, '.muse-secrets.local.json');
const MCP_SERVER_JS = path.join(TOOLS_DIR, 'bam-mcp-server.cjs');

const C = {
  cyan: s => `\x1b[36m${s}\x1b[0m`,
  green: s => `\x1b[32m${s}\x1b[0m`,
  yellow: s => `\x1b[33m${s}\x1b[0m`,
  red: s => `\x1b[31m${s}\x1b[0m`,
  gray: s => `\x1b[90m${s}\x1b[0m`,
  bold: s => `\x1b[1m${s}\x1b[0m`
};

function ensureSecrets() {
  if (fs.existsSync(SECRET_FILE)) {
    try {
      const raw = fs.readFileSync(SECRET_FILE, 'utf8').replace(/^\uFEFF/, '');
      const parsed = JSON.parse(raw);
      if (parsed.BRIDGE_SECRET && parsed.MUSE_API_TOKEN) return parsed;
    } catch (_) {}
  }
  const unifiedKey = 'fbk_' + crypto.randomBytes(24).toString('hex');
  const sec = {
    BRIDGE_SECRET: unifiedKey,
    MUSE_API_TOKEN: unifiedKey
  };
  fs.writeFileSync(SECRET_FILE, JSON.stringify(sec, null, 2), { encoding: 'utf8', mode: 0o600 });
  try { fs.chmodSync(SECRET_FILE, 0o600); } catch (_) {}
  return sec;
}

function ensureWranglerJs() {
  const wjs = path.join(WORKER_DIR, 'node_modules', 'wrangler', 'bin', 'wrangler.js');
  if (fs.existsSync(wjs)) return wjs;
  console.log(C.yellow('首次准备本机 Wrangler 组件，请稍候...'));
  const npmCmd = process.platform === 'win32' ? 'npm.cmd' : 'npm';
  const res = spawnSync(npmCmd, ['install', 'wrangler', '--no-fund'], {
    cwd: WORKER_DIR,
    stdio: 'inherit',
    shell: process.platform === 'win32'
  });
  if (res.status !== 0 || !fs.existsSync(wjs)) {
    throw new Error('安装 wrangler 失败，请检查网络连接后重试');
  }
  return wjs;
}

function runWranglerCapture(wranglerJs, args, inputStr) {
  const res = spawnSync(process.execPath, [wranglerJs, ...args], {
    cwd: WORKER_DIR,
    encoding: 'utf8',
    input: inputStr,
    env: { ...process.env, FORCE_COLOR: '0' }
  });
  return {
    status: res.status ?? 1,
    stdout: res.stdout || '',
    stderr: res.stderr || '',
    combined: `${res.stdout || ''}\n${res.stderr || ''}`
  };
}

function runWranglerInteractive(wranglerJs, args) {
  const res = spawnSync(process.execPath, [wranglerJs, ...args], {
    cwd: WORKER_DIR,
    stdio: 'inherit'
  });
  return res.status ?? 1;
}

function parseWhoami(text) {
  const clean = String(text || '').replace(/\x1b\[[0-9;]*m/g, '');
  if (/not authenticated|Please run [`']?wrangler login/i.test(clean)) {
    return { loggedIn: false, accountIds: [] };
  }
  const ids = [];
  const re = /\b([0-9a-f]{32})\b/gi;
  let m;
  while ((m = re.exec(clean)) !== null) {
    const id = m[1].toLowerCase();
    if (!ids.includes(id)) ids.push(id);
  }
  const loggedIn = /You are logged in|Account ID/i.test(clean) && ids.length > 0;
  return { loggedIn, accountIds: ids };
}

function readWranglerOAuthToken() {
  const candidates = [
    path.join(process.env.APPDATA || '', 'xdg.config', '.wrangler', 'config', 'default.toml'),
    path.join(os.homedir(), '.wrangler', 'config', 'default.toml'),
    path.join(os.homedir(), '.config', '.wrangler', 'config', 'default.toml'),
    path.join(os.homedir(), 'Library', 'Preferences', '.wrangler', 'config', 'default.toml')
  ];
  for (const p of candidates) {
    try {
      if (!p || !fs.existsSync(p)) continue;
      const txt = fs.readFileSync(p, 'utf8');
      const m = /oauth_token\s*=\s*"([^"]+)"/.exec(txt);
      if (m && m[1]) return m[1].trim();
    } catch (_) {}
  }
  return '';
}

async function cfApi(token, method, apiPath, bodyObj) {
  const res = await fetch(`https://api.cloudflare.com/client/v4${apiPath}`, {
    method,
    headers: {
      Authorization: `Bearer ${token}`,
      'Content-Type': 'application/json'
    },
    body: bodyObj ? JSON.stringify(bodyObj) : undefined
  });
  const json = await res.json().catch(() => ({}));
  return { status: res.status, json };
}

async function ensureWorkersSubdomain(oauthToken, accountId) {
  if (!oauthToken || !accountId) return '';
  const getRes = await cfApi(oauthToken, 'GET', `/accounts/${accountId}/workers/subdomain`);
  if (getRes.json?.result?.subdomain) {
    return getRes.json.result.subdomain;
  }
  // Auto-register a clean unique workers.dev subdomain for brand-new accounts!
  for (let i = 0; i < 3; i++) {
    const candidate = `fb-muse-${crypto.randomBytes(3).toString('hex')}`;
    const putRes = await cfApi(oauthToken, 'PUT', `/accounts/${accountId}/workers/subdomain`, { subdomain: candidate });
    if (putRes.json?.result?.subdomain) {
      console.log(C.green(`[✓] 已为新账号自动开通免费子域名: ${putRes.json.result.subdomain}.workers.dev`));
      return putRes.json.result.subdomain;
    }
  }
  return '';
}

function readWranglerWorkerName() {
  const tomlPath = path.join(WORKER_DIR, 'wrangler.toml');
  try {
    if (fs.existsSync(tomlPath)) {
      const txt = fs.readFileSync(tomlPath, 'utf8');
      const m = /^\s*name\s*=\s*["']([^"']+)["']/m.exec(txt);
      if (m && m[1]) return m[1].trim();
    }
  } catch (_) {}
  return 'huohu-mcp';
}

function copyToClipboard(text) {
  try {
    if (process.platform === 'win32') {
      spawnSync('clip.exe', [], { input: Buffer.from(text, 'utf16le') });
      return true;
    }
    if (process.platform === 'darwin') {
      spawnSync('pbcopy', [], { input: Buffer.from(text, 'utf8') });
      return true;
    }
  } catch (_) {}
  return false;
}

function startBackgroundCloudBridge() {
  if (!fs.existsSync(MCP_SERVER_JS)) return false;
  try {
    const { spawn } = require('node:child_process');
    if (process.platform === 'win32') {
      const psStop = `
        $procs = Get-CimInstance Win32_Process -Filter "Name='node.exe'" -ErrorAction SilentlyContinue
        foreach ($p in $procs) {
          if ($p.CommandLine -like '*bam-mcp-server.cjs*cloud-bridge*') {
            Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
          }
        }
      `;
      spawnSync('powershell.exe', ['-NoProfile', '-WindowStyle', 'Hidden', '-Command', psStop], { encoding: 'utf8' });
    } else {
      spawnSync('pkill', ['-f', 'bam-mcp-server.cjs.*cloud-bridge'], { stdio: 'ignore' });
    }
    // Secrets are read strictly from ~/.flowbrowser/mcp-bridge.json (mode 0600), NEVER exposed on CLI args.
    const child = spawn(process.execPath, [MCP_SERVER_JS, 'cloud-bridge'], {
      detached: true,
      stdio: 'ignore',
      windowsHide: true
    });
    child.unref();
    return true;
  } catch (_) {
    return false;
  }
}

async function main() {
  console.log(C.cyan('======================================================='));
  console.log(C.cyan('  火狐多账户管理 · 云端远程 MCP 网关自动配置向导'));
  console.log(C.cyan('======================================================='));

  const sec = ensureSecrets();
  console.log(C.green('[✓] 本机 192 位专属双加密密钥已就绪'));

  const wranglerJs = ensureWranglerJs();

  // Step 1: Check real login status (inspect output text, NOT just exit code!)
  console.log(C.yellow('\n[1/4] 检查 Cloudflare 账号授权状态...'));
  let who = parseWhoami(runWranglerCapture(wranglerJs, ['whoami']).combined);

  if (!who.loggedIn) {
    console.log(C.cyan('当前尚未登录 Cloudflare，正在自动打开浏览器授权页面...'));
    console.log(C.gray('提示：如果没有账号，在弹出的网页直接点「Continue with Google」即可 10 秒免费注册，随后点击「Allow」允许即可！\n'));
    const loginCode = runWranglerInteractive(wranglerJs, ['login']);
    if (loginCode !== 0) {
      throw new Error('浏览器登录授权未完成，请重新双击运行本脚本。');
    }
    who = parseWhoami(runWranglerCapture(wranglerJs, ['whoami']).combined);
    if (!who.loggedIn) {
      throw new Error('未能检测到有效的 Cloudflare 登录状态，请重试并点击网页上的 Allow 按钮。');
    }
  }

  const accountId = who.accountIds[0] || '';
  console.log(C.green(`[✓] Cloudflare 账号已授权 (Account ID: ${accountId.slice(0, 8)}...)`));

  // Ensure workers.dev subdomain exists BEFORE deploy so brand-new accounts don't get stuck on interactive prompt
  const oauthToken = readWranglerOAuthToken();
  let subdomain = await ensureWorkersSubdomain(oauthToken, accountId);

  // Step 2: Deploy Worker with full interactive TTY!
  console.log(C.yellow('\n[2/4] 正在部署云端 Worker 网关与免费版 SQLite 离线队列...'));
  const deployEnv = { ...process.env };
  if (accountId) deployEnv.CLOUDFLARE_ACCOUNT_ID = accountId;
  const deployRes = spawnSync(process.execPath, [wranglerJs, 'deploy'], {
    cwd: WORKER_DIR,
    stdio: 'inherit',
    env: deployEnv
  });
  if (deployRes.status !== 0) {
    throw new Error('Worker 部署未成功，请根据上方提示检查（如首次注册提示验证邮箱请先点一下邮件里的确认链接再重跑）。');
  }

  if (!subdomain && oauthToken && accountId) {
    subdomain = await ensureWorkersSubdomain(oauthToken, accountId);
  }
  // Ensure workers.dev subdomain route is enabled for the worker defined in wrangler.toml
  const workerName = readWranglerWorkerName();
  if (oauthToken && accountId) {
    await cfApi(oauthToken, 'POST', `/accounts/${accountId}/workers/scripts/${encodeURIComponent(workerName)}/subdomain`, { enabled: true }).catch(() => {});
  }

  const workerUrl = subdomain ? `https://${workerName}.${subdomain}.workers.dev` : '';
  if (!workerUrl) {
    throw new Error('已部署成功，但未能自动读取 workers.dev 子域名，请检查 Cloudflare 控制台 Workers 页面。');
  }

  // Step 3: Upload BRIDGE_SECRET and MUSE_API_TOKEN
  console.log(C.yellow('\n[3/4] 正在同步云端加密密钥 BRIDGE_SECRET 与 MUSE_API_TOKEN...'));
  const s1 = spawnSync(process.execPath, [wranglerJs, 'secret', 'put', 'BRIDGE_SECRET'], {
    cwd: WORKER_DIR,
    input: sec.BRIDGE_SECRET,
    encoding: 'utf8',
    env: deployEnv
  });
  const s2 = spawnSync(process.execPath, [wranglerJs, 'secret', 'put', 'MUSE_API_TOKEN'], {
    cwd: WORKER_DIR,
    input: sec.MUSE_API_TOKEN,
    encoding: 'utf8',
    env: deployEnv
  });
  if (s1.status !== 0 || s2.status !== 0) {
    throw new Error(`同步加密密钥失败: ${s1.stderr || ''} ${s2.stderr || ''}`);
  }
  console.log(C.green('[✓] 云端加密密钥已写入完成'));

  // Step 4: Auto-configure local FlowBrowser & start background cloud-bridge immediately
  console.log(C.yellow('\n[4/4] 正在自动绑定本机「浏览器多账号管理」并激活长轮询桥接...'));
  let browserSynced = false;
  if (fs.existsSync(MCP_SERVER_JS)) {
    const cfgRun = spawnSync(process.execPath, [
      MCP_SERVER_JS,
      'muse-config',
      '--worker', workerUrl,
      '--delivery', 'cloud'
    ], {
      encoding: 'utf8',
      env: {
        ...process.env,
        BAM_MUSE_BRIDGE_SECRET: sec.BRIDGE_SECRET,
        BAM_MUSE_API_TOKEN: sec.MUSE_API_TOKEN
      }
    });
    try {
      const parsedCfg = JSON.parse(cfgRun.stdout || '{}');
      browserSynced = !!parsedCfg.browserSynced;
    } catch (_) {}
  }

  if (!browserSynced) {
    startBackgroundCloudBridge();
    console.log(C.green('[✓] 已在后台启动本机云桥接守护进程（无需重启当前正在跑任务的浏览器即可立即连上！）'));
  } else {
    console.log(C.green('[✓] 已直接同步至浏览器内置远程 MCP 云桥接模块（开机自动常驻连接）'));
  }

  const connectorPrompt = [
    'Create a Custom Connector for a remote MCP server:',
    'Name: FlowBrowser',
    'Transport: streamable HTTP',
    `URL: ${workerUrl}/mcp`,
    `Authorization Bearer Token: ${sec.MUSE_API_TOKEN}`
  ].join('\n');

  copyToClipboard(connectorPrompt);

  console.log('\n' + C.green('======================================================='));
  console.log(C.green('  全部自动配置完成！（下方连接指令已自动复制到剪贴板）'));
  console.log(C.green('======================================================='));
  console.log(`  固定 MCP 地址  : ${C.bold(`${workerUrl}/mcp`)}`);
  console.log(`  MUSE_API_TOKEN : ${C.bold(sec.MUSE_API_TOKEN)}`);
  console.log('-------------------------------------------------------');
  console.log(C.cyan('现在打开远程 AI / MCP 客户端，直接 Ctrl+V 粘贴以下内容发送即可：\n'));
  console.log(connectorPrompt);
  console.log(C.green('=======================================================\n'));
}

main().catch(err => {
  console.error('\n' + C.red('[×] 配置未完成：' + String(err && err.message || err)));
  process.exit(1);
});
