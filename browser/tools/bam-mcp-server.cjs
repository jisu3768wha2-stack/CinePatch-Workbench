#!/usr/bin/env node
'use strict';

/**
 * 火狐多账户管理 · 本地 MCP Server + 长任务常驻看护 + 私人云远程桥接 CLI (零外部依赖)
 *
 * 1. MCP Server 模式（默认无参数启动，供 Antigravity / Claude Desktop / Claude Code / Cursor 挂载）：
 *    node tools/bam-mcp-server.cjs
 *
 * 2. 命令行 CLI 模式（供本地脚本、Skill、常驻长任务与 Muse 桥接直接调用）：
 *    node tools/bam-mcp-server.cjs status
 *    node tools/bam-mcp-server.cjs schema [flow|nanobanana|gpt|colab|runninghub|dreamina|all]
 *    node tools/bam-mcp-server.cjs accounts [flow|nanobanana|gpt|colab|runninghub|dreamina|all]
 *    node tools/bam-mcp-server.cjs submit @job.json
 *    node tools/bam-mcp-server.cjs tasks [--batch <batchId>] [--wait 15]
 *    node tools/bam-mcp-server.cjs watch [--batch <batchId>] [--long-task <id>] [--all] [--auto-retry 2] [--interval 15] [--upload-drive]
 *    node tools/bam-mcp-server.cjs long-tasks
 *    node tools/bam-mcp-server.cjs long-task-create @mission.json
 *    node tools/bam-mcp-server.cjs long-task-action @action.json
 *    node tools/bam-mcp-server.cjs cloud-bridge [--worker <https://...>] [--secret <brg_...>] [--delivery cloud]
 *    node tools/bam-mcp-server.cjs muse-config [--worker <https://...>] [--secret <brg_...>] [--token <muse_...>] [--delivery cloud]
 *    node tools/bam-mcp-server.cjs upload-drive --batch <batchId>
 *    node tools/bam-mcp-server.cjs logs [60]
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const https = require('node:https');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');
const { AsyncLocalStorage } = require('node:async_hooks');

const HTTP_KEEPALIVE_AGENT = new http.Agent({ keepAlive: true, maxSockets: 8 });
const HTTPS_KEEPALIVE_AGENT = new https.Agent({ keepAlive: true, maxSockets: 8 });

const HIGGSFIELD_ENABLED = true;
const DREAMINA_ENABLED = true;
const RUNNINGHUB_FREE_ENABLED = false;

const POLICY_ERR_RE = /违反.{0,20}政策|内容政策|知名人士|肖像保护|真实人脸|policy|public figure|celebrit|violat|unsafe|nsfw|sensitive|违规|敏感|审核|不合规|色情|暴力|政治|版权|copyright|blocked by|content filter|prohibited|被 Flow 拒绝|缺少提示词|图片.{0,6}已丢失|音频已丢失|主密码|gemini_quota_exhausted|Gemini\s*优化失败|优化提示词失败|Gemini.{0,24}(?:429|配额耗尽|RESOURCE_EXHAUSTED)|已手动取消/i;
const FLOWBROWSER_HOME = path.join(os.homedir(), '.flowbrowser');
const LOCAL_LONG_TASKS_FILE = path.join(FLOWBROWSER_HOME, 'local-long-tasks.json');
const MUSE_CLI_CONFIG_FILE = path.join(FLOWBROWSER_HOME, 'mcp-bridge.json');
const MUSE_QUICK_TUNNEL_FILE = path.join(FLOWBROWSER_HOME, 'muse-quick-tunnel.json');

function ensureFlowHome() {
  try { fs.mkdirSync(FLOWBROWSER_HOME, { recursive: true }); } catch (_) {}
}

function readLocalJson(filePath, fallback) {
  try {
    if (!fs.existsSync(filePath)) return fallback;
    return JSON.parse(fs.readFileSync(filePath, 'utf8'));
  } catch (_) {
    return fallback;
  }
}

function writeLocalJson(filePath, data) {
  ensureFlowHome();
  const tmp = `${filePath}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2), { encoding: 'utf8', mode: 0o600 });
  try { fs.chmodSync(tmp, 0o600); } catch (_) {}
  fs.renameSync(tmp, filePath);
  try { fs.chmodSync(filePath, 0o600); } catch (_) {}
}

function getEndpointCandidates(env = process.env) {
  if (env && env.BAM_INSTANCE === 'test') {
    return [
      path.join(FLOWBROWSER_HOME, 'ai-endpoint-test.json'),
      path.join(os.homedir(), 'Documents', 'FlowBrowser-Test', 'profile', 'bam-ai-config.json')
    ];
  }
  return [
    path.join(FLOWBROWSER_HOME, 'ai-endpoint.json'),
    path.resolve(__dirname, '..', 'bam-ai-endpoint.json'),
    env && env.LOCALAPPDATA ? path.join(env.LOCALAPPDATA, 'Programs', '火狐多账户管理', 'bam-ai-endpoint.json') : '',
    env && env.LOCALAPPDATA ? path.join(env.LOCALAPPDATA, 'Programs', '火狐多账号管理器', 'bam-ai-endpoint.json') : '',
    env && env.LOCALAPPDATA ? path.join(env.LOCALAPPDATA, 'Programs', '浏览器多账号管理', 'bam-ai-endpoint.json') : '',
    path.join(os.homedir(), 'Documents', 'FlowBrowser', 'bam-ai-endpoint.json'),
    env && env.APPDATA ? path.join(env.APPDATA, '火狐多账户管理', 'profile', 'bam-ai-config.json') : '',
    env && env.APPDATA ? path.join(env.APPDATA, '火狐多账号管理器', 'profile', 'bam-ai-config.json') : '',
    env && env.APPDATA ? path.join(env.APPDATA, '浏览器多账号管理', 'profile', 'bam-ai-config.json') : ''
  ].filter(Boolean);
}

function loadEndpointConfig(customCandidates = null) {
  const envUrl = process.env.BAM_API_URL || '';
  const envToken = process.env.BAM_API_TOKEN || '';
  if (envUrl && envToken) {
    return { url: envUrl.replace(/\/+$/, ''), token: envToken };
  }
  const candidates = Array.isArray(customCandidates) ? customCandidates : getEndpointCandidates(process.env);
  for (const p of candidates) {
    try {
      if (!p || !fs.existsSync(p)) continue;
      const parsed = JSON.parse(fs.readFileSync(p, 'utf8'));
      if (parsed && parsed.token) {
        return {
          url: String(envUrl || parsed.url || `http://127.0.0.1:${parsed.port || 19774}`).replace(/\/+$/, ''),
          token: envToken || parsed.token
        };
      }
    } catch (_) {}
  }
  return { url: envUrl || 'http://127.0.0.1:19774', token: envToken || '' };
}

let remoteContextDepth = 0;
async function withRemoteContext(fn) {
  remoteContextDepth++;
  try { return await fn(); } finally { remoteContextDepth = Math.max(0, remoteContextDepth - 1); }
}

const callerAgentStore = new AsyncLocalStorage();
function getActiveCallerAgent() {
  return callerAgentStore.getStore() || String(process.env.BAM_AGENT || '').trim();
}
function withCallerAgent(agent, fn) {
  const clean = String(agent || '').trim();
  return clean ? callerAgentStore.run(clean, fn) : fn();
}

function requestJsonUrl(fullUrl, token, method, bodyObj, timeoutMs = 45000, extraHeaders = null) {
  return new Promise((resolve, reject) => {
    const u = new URL(fullUrl);
    const isHttps = u.protocol === 'https:';
    const transport = isHttps ? https : http;
    const payload = bodyObj !== undefined && bodyObj !== null ? Buffer.from(JSON.stringify(bodyObj), 'utf8') : null;
    const activeAgent = getActiveCallerAgent();
    const safeAgentHeader = activeAgent
      ? (/^[\x20-\x7e]+$/.test(activeAgent) ? activeAgent : encodeURIComponent(activeAgent))
      : '';
    const headers = {
      Accept: 'application/json',
      ...(remoteContextDepth > 0 && !isHttps ? { 'X-BAM-Remote': '1' } : {}),
      ...(safeAgentHeader && !isHttps ? { 'X-BAM-Agent': safeAgentHeader } : {}),
      ...(extraHeaders || {})
    };
    if (token) headers.Authorization = `Bearer ${token}`;
    if (payload) {
      headers['Content-Type'] = 'application/json; charset=utf-8';
      headers['Content-Length'] = String(payload.length);
    }
    const req = transport.request({
      hostname: u.hostname,
      port: u.port ? Number(u.port) : (isHttps ? 443 : 80),
      path: u.pathname + u.search,
      method,
      headers,
      agent: isHttps ? HTTPS_KEEPALIVE_AGENT : HTTP_KEEPALIVE_AGENT,
      timeout: timeoutMs
    }, res => {
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => {
        const raw = Buffer.concat(chunks).toString('utf8');
        let json;
        try { json = raw ? JSON.parse(raw) : {}; } catch (_) { json = { ok: false, error: raw }; }
        resolve({ status: res.statusCode || 0, data: json });
      });
    });
    req.on('timeout', () => {
      req.destroy(new Error(`请求超时: ${u.origin}${u.pathname}`));
    });
    req.on('error', err => {
      if (err && err.code === 'ECONNREFUSED' && !isHttps) {
        reject(new Error('无法连接 127.0.0.1:19774，请先启动「火狐多账户管理」浏览器'));
      } else {
        reject(err);
      }
    });
    if (payload) req.write(payload);
    req.end();
  });
}

function httpJson(baseUrl, token, method, routePath, bodyObj, timeoutMs = 45000) {
  const u = new URL(routePath, baseUrl.replace(/\/+$/, '') + '/');
  return requestJsonUrl(u.toString(), token, method, bodyObj, timeoutMs);
}

async function callApiRaw(method, routePath, bodyObj, timeoutMs = 45000) {
  let cfg = loadEndpointConfig();
  if (!cfg.token) {
    throw new Error('未找到本地 AI 控制密钥（~/.flowbrowser/ai-endpoint.json），请先打开一次「火狐多账户管理」');
  }
  let res = await httpJson(cfg.url, cfg.token, method, routePath, bodyObj, timeoutMs);
  if (res.status === 401 && !process.env.BAM_API_TOKEN) {
    cfg = loadEndpointConfig();
    res = await httpJson(cfg.url, cfg.token, method, routePath, bodyObj, timeoutMs);
  }
  return res;
}

async function callApi(method, routePath, bodyObj, timeoutMs = 45000) {
  const res = await callApiRaw(method, routePath, bodyObj, timeoutMs);
  if (res.status >= 400 || (res.data && res.data.ok === false)) {
    const err = new Error((res.data && res.data.error) || `API HTTP ${res.status}`);
    err.httpStatus = res.status;
    throw err;
  }
  return res.data;
}

function isPolicyFailure(task) {
  if (!task) return false;
  if (task.policy || task.uncertain || task.retryableByAi === false) return true;
  if (['policy_violation', 'gemini_quota_exhausted'].includes(task.errorCategory)) return true;
  if (['policy_violation', 'content_refusal', 'portrait_refusal', 'unsupported_param', 'gemini_quota_exhausted'].includes(task.failureCode)) return true;
  const msg = `${task.error || ''} ${task.note || ''} ${task.failReason || ''} ${task.statusText || ''}`;
  return POLICY_ERR_RE.test(msg);
}

function isPureDownloadFailure(task) {
  if (!task) return false;
  const tid = String(task.id || '');
  if (tid.startsWith('hf_') && (task.videoUrl || task.hasVideoUrl) && /没能保存到电脑|下载失败|下载中断|download/i.test(task.error || task.stage || '')) {
    return true;
  }
  return Boolean(
    !tid.startsWith('cb-') && !tid.startsWith('dola_')
    && task.clicked && (task.mediaId || (task.genIds || []).length) && /没能保存到电脑|下载失败|下载中断/.test(task.error || '')
  );
}

function summarizeDeliverables(tasks) {
  return (tasks || []).filter(t => t && (t.status === 'done' || t.status === 'completed')).map(t => ({
    id: t.id,
    name: t.name || t.productName || '',
    platform: t.platform,
    batchId: t.batchId || t.productId || '',
    localFile: t.localFile || t.file || '',
    cloudOnly: !!t.cloudOnly,
    directCloud: !!t.directCloud,
    driveStatus: t.driveStatus || '',
    driveViewUrl: t.driveViewUrl || '',
    driveDownloadUrl: t.driveDownloadUrl || '',
    driveFolderUrl: t.driveFolderUrl || '',
    cloudVideoUrl: t.cloudVideoUrl || ''
  }));
}

// ---- v1.4.1 无缝兼容：本地 CLI 长任务后备存储与后台看护守护进程 ----
function loadFallbackMissions() {
  const data = readLocalJson(LOCAL_LONG_TASKS_FILE, { items: [] });
  return Array.isArray(data.items) ? data.items : [];
}

function saveFallbackMissions(items) {
  writeLocalJson(LOCAL_LONG_TASKS_FILE, { updatedAt: new Date().toISOString(), items });
}

function updateFallbackMission(id, mutator) {
  const items = loadFallbackMissions();
  const idx = items.findIndex(x => x.id === id);
  if (idx < 0) return null;
  const updated = mutator({ ...items[idx] }) || items[idx];
  items[idx] = updated;
  saveFallbackMissions(items);
  return updated;
}

function spawnDetachedWatcher(missionId, maxRetries, uploadToDrive) {
  const cliArgs = [
    __filename,
    'watch',
    '--long-task', missionId,
    '--auto-retry', String(maxRetries ?? 2),
    '--interval', '15',
    '--quiet'
  ];
  if (uploadToDrive) cliArgs.push('--upload-drive');
  const child = spawn(process.execPath, cliArgs, {
    detached: true,
    stdio: 'ignore',
    windowsHide: true
  });
  child.unref();
  return child.pid;
}

async function createFallbackLongTask(args = {}) {
  const mode = args.mode || 'mission';
  if (mode === 'schedule') {
    throw new Error('常驻定时任务 (mode="schedule") 需要浏览器扩展运行 v1.4.2+（当前队列跑完后重启一次「火狐多账户管理」即可生效）');
  }
  const batchIds = Array.isArray(args.watchBatchIds) ? [...args.watchBatchIds] : [];
  const taskIds = Array.isArray(args.watchTaskIds) ? [...args.watchTaskIds] : [];
  const batches = Array.isArray(args.batches) ? args.batches : [];
  const deliveryMode = args.deliveryMode || 'local';
  const uploadToDrive = args.uploadToDrive !== undefined ? !!args.uploadToDrive : (deliveryMode === 'cloud' || deliveryMode === 'both');

  for (const b of batches) {
    const subRes = await callApi('POST', '/api/v1/batches', {
      ...b,
      deliveryMode: b.deliveryMode || deliveryMode,
      uploadToDrive: b.uploadToDrive !== undefined ? b.uploadToDrive : uploadToDrive,
      driveFolder: b.driveFolder || args.driveFolder || undefined
    }, 90000);
    if (subRes.batchId) batchIds.push(subRes.batchId);
    if (Array.isArray(subRes.taskIds)) taskIds.push(...subRes.taskIds);
  }

  const id = `lt_cli_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  const maxRetries = args.maxRetries !== undefined ? Number(args.maxRetries) : 2;
  const item = {
    id,
    source: 'cli-guardian',
    mode: 'mission',
    name: args.name || `本地长任务 ${new Date().toLocaleTimeString('zh-CN', { hour12: false })}`,
    status: 'running',
    deliveryMode,
    uploadToDrive,
    driveFolder: args.driveFolder || '',
    maxRetries,
    retriedCount: 0,
    watchBatchIds: [...new Set(batchIds)],
    watchTaskIds: [...new Set(taskIds)],
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    deliverables: []
  };
  const items = loadFallbackMissions();
  items.unshift(item);
  saveFallbackMissions(items.slice(0, 100));

  const watcherPid = spawnDetachedWatcher(id, maxRetries, uploadToDrive);
  updateFallbackMission(id, m => ({ ...m, watcherPid }));
  return {
    ok: true,
    fallbackGuardian: true,
    watcherPid,
    longTask: { ...item, watcherPid }
  };
}

const TOOLS = [
  {
    name: 'bam_get_status',
    description: `查询「火狐多账户管理」在线状态、下载目录、Google网盘/远程MCP云网关配置，以及 Flow / Nano Banana / ChatGPT / Colab / RunningHub${DREAMINA_ENABLED ? ' / Dreamina(Seedance 2.0 Fast)' : ''}${HIGGSFIELD_ENABLED ? ' / Higgsfield(Happy Wan)' : ''} / Muses(网页批量视频池) 各平台可用账号数、预估剩余额度与当前任务统计。`,
    inputSchema: {
      type: 'object',
      properties: {}
    }
  },
  {
    name: 'bam_list_accounts',
    description: `列出指定平台或全部平台（flow=Flow视频 / nanobanana=Flow生图 / gpt=ChatGPT / colab=Colab G4+L4 / runninghub${DREAMINA_ENABLED ? ' / dreamina=Dreamina Seedance 2.0 Fast' : ''}${HIGGSFIELD_ENABLED ? ' / higgsfield=Higgsfield Happy Wan(每号1次免费)' : ''} / muses=Muses网页批量视频池(按「Muses」分组容器正常轮询，共用全局同时运行数，含 3 级周配额与冷却字段 cooldownUntil/quotaReason/quotaResetAt/quotaRecoverEstimatedAt/quotaResetConfidence/recent7dVideoCount) / elevenlabs=ElevenLabs Key池 / containers）的账号池详情、启用状态、剩余积分/字符额度、Colab GPU 模式(colabGpuMode)及会话档位(gpuTier/engine/downgradedFromG4)。Nano Banana、ChatGPT 与 Flow 共用 Google 账号池，但任务队列与提交接口独立。`,
    inputSchema: {
      type: 'object',
      properties: {
        platform: {
          type: 'string',
          enum: ['all', 'flow', 'nanobanana', 'gpt', 'colab', 'runninghub', ...(DREAMINA_ENABLED ? ['dreamina'] : []), ...(HIGGSFIELD_ENABLED ? ['higgsfield'] : []), 'muses', 'elevenlabs', 'containers'],
          description: '要查询的平台，默认 all'
        },
        includeDisabled: {
          type: 'boolean',
          description: '是否包含未开启/未勾选账号（默认 false 仅返回已启用账号；远程通道恒强制忽略此项）'
        }
      }
    }
  },
  {
    name: 'bam_manage_accounts',
    description: `管理平台账号、ElevenLabs Key 池或 Colab 双显卡运行时：检测账号/刷新积分 (check/points)、启动/安全停止 Colab 会话 (startSession/stopSession)；本机 127.0.0.1 直连还支持启用/停用、触发/停止自动登录、重置账号状态、设置 ChatGPT 每日额度 (setQuota)${DREAMINA_ENABLED ? '、设置 Dreamina 单号并发上限 (setConcurrency)' : ''}、Muses 账号打开/关闭/清冷却 (open/close/clearCooldown)、导入/删除 ElevenLabs Key 或切换 Colab G4/L4 GPU 调度模式 (setGpuMode)。注意：远程网络 MCP 下仅放行已启用账号的只读 check/points 与 startSession/stopSession，所有变更/登录/解冷却/改并发/改档位/删除操作均已安全锁定。`,
    inputSchema: {
      type: 'object',
      required: ['platform', 'action'],
      properties: {
        platform: {
          type: 'string',
          enum: ['flow', 'nanobanana', 'gpt', 'colab', 'runninghub', ...(DREAMINA_ENABLED ? ['dreamina'] : []), ...(HIGGSFIELD_ENABLED ? ['higgsfield'] : []), 'muses', 'elevenlabs'],
          description: '目标平台'
        },
        action: {
          type: 'string',
          enum: ['enable', 'disable', 'login', 'stopLogin', 'markLoggedIn', 'reset', 'setQuota', 'check', 'points', 'import', 'add', 'remove', 'rename', 'open', 'close', 'startSession', 'stopSession', 'stopAllSessions', 'setGpuMode', 'setConcurrency', 'clearCooldown', 'resetCooldown'],
          description: `操作类型（gpt 支持 enable/disable/login/stopLogin/reset/setQuota/check；colab 支持 enable/disable/startSession/stopSession/stopAllSessions/setGpuMode${DREAMINA_ENABLED ? '；dreamina 支持 check/markLoggedIn/enable/disable/setConcurrency（传 concurrency: 1~5）/reset' : ''}${HIGGSFIELD_ENABLED ? '；higgsfield 支持 enable/disable/check/markLoggedIn/reset/open/setConcurrency/probePage' : ''}；muses 支持 enable/disable/open/close/check/clearCooldown）`
        },
        ids: {
          type: 'array',
          items: { type: 'string' },
          description: '账号容器 ID 或 ElevenLabs Key ID 列表'
        },
        gpuMode: {
          type: 'string',
          enum: ['g4_auto_l4', 'g4_only', 'l4_only'],
          description: '仅 Colab action="setGpuMode" 使用：g4_auto_l4=G4 10点/h 优先缺卡自动降级 L4 Tela DMAD (~2点/h) | g4_only=仅 G4 | l4_only=仅 L4 Tela DMAD'
        },
        gpuTier: {
          type: 'string',
          enum: ['G4', 'L4'],
          description: '仅 Colab action="startSession" 可选：指定开机目标 GPU 档位（G4 或 L4），不传则按当前 gpuMode 调度'
        },
        dailyQuota: {
          type: 'integer',
          description: '仅 ChatGPT action="setQuota" 使用：设置单个账号的每日生成额度上限（默认 10）'
        },
        concurrency: {
          type: 'integer',
          minimum: 1,
          maximum: 5,
          description: '仅 Dreamina action="setConcurrency" 使用：设置单号并发队列上限（1~5）'
        },
        force: {
          type: 'boolean',
          description: '仅 Colab stopSession / stopAllSessions 可选：是否跳过忙碌等待强制停止'
        },
        text: {
          type: 'string',
          description: '批量导入 ElevenLabs Key 的文本或 JSON 内容（action=import/add 时使用）'
        },
        keys: {
          type: 'array',
          description: '批量导入 ElevenLabs Key 数组（action=import/add 时使用）'
        }
      }
    }
  },
  {
    name: 'bam_get_schema',
    description: `动态获取当前所有可用平台的最新提交参数结构、支持模型、字段校验规则与状态定义。注意区分 flow（仅 Flow 视频）、nanobanana（仅 Flow 生图 / Nano Banana）、gpt（ChatGPT）、muses（Muses 网页批量视频池），以及 colab / runninghub${DREAMINA_ENABLED ? ' / dreamina（Seedance 2.0 Fast）' : ''}${HIGGSFIELD_ENABLED ? ' / higgsfield（仅开放 Happy Wan）' : ''}。`,
    inputSchema: {
      type: 'object',
      properties: {
        platform: {
          type: 'string',
          enum: ['all', 'flow', 'nanobanana', 'gpt', 'colab', 'runninghub', ...(DREAMINA_ENABLED ? ['dreamina'] : []), ...(HIGGSFIELD_ENABLED ? ['higgsfield'] : []), 'muses'],
          description: `可选指定平台标识符（flow=Flow视频, nanobanana=Flow生图, gpt=ChatGPT, colab, runninghub${DREAMINA_ENABLED ? ', dreamina=Dreamina Seedance 2.0 Fast' : ''}${HIGGSFIELD_ENABLED ? ', higgsfield=Higgsfield Happy Wan' : ''}, muses=Muses 网页批量视频池），留空或传 all 则返回全部可用平台`
        }
      }
    }
  },
  {
    name: 'bam_submit_tasks',
    description: `提交单条或整批视频/图片生成任务。提交前可用 bam_get_schema 查询平台参数和限制。【重要：Flow 视频与生图接口严格分离】1) platform="flow" 仅用于 Google Flow 视频生成（模型：Omni 1.2 Flash / Veo 3.1 - Lite；参数：footage="帧"|"素材"、duration="3秒"~"15秒"、aspect="9:16"|"16:9"、resolution="720p"|"360p"；支持 0~4 张图：0 图纯文生视频，1~2 图首尾帧，1~4 图素材参考）。2) platform="nanobanana" 仅用于 Google Flow 生图 / Nano Banana（模型：Nano Banana 3（默认，兼容 Pro） / Nano Banana 2.1 / Nano Banana 2 Lite；参数：copies=1~4、resolution="720"|"2k"、aspect="16:9"|"4:3"|"1:1"|"3:4"|"9:16"；支持 0~4 张参考图，不使用 footage/duration）。3) platform="gpt" 用于 ChatGPT（单次 1 张、自动新开对话、支持 0~10 张参考图与 6 种比例 自动/1:1/2:3/3:2/9:16/16:9）。4) 其他平台：colab（H3 multi/mv，支持 8 种比例 9:16/16:9/1:1/2:3/3:2/3:4/4:3/21:9，G4 10点/h 优先缺卡自动降级 L4 ~2点/h Tela DMAD）、runninghub（${RUNNINGHUB_FREE_ENABLED ? 'H3 原生视频默认 qc_h3 固定 1080p，' : 'H3 积分通道默认 multi，可选 multi / mv / inf，'}支持可选 audio/tts）${DREAMINA_ENABLED ? '、dreamina（Dreamina Seedance 2.0 Fast，模型固定 "seedance_20_fast"，默认 unlimited: true 开启 Unlimited 720p 0积分防误扣保护，传 false 使用账号积分并支持 480p/720p/1080p/2k/4k；支持 9:16/16:9/1:1/4:3/3:4/21:9 默认 9:16、duration 4~15 整数秒默认 5 秒（挂音频/TTS 自动匹配至 4~15s）、copies 1~5 批量、0~9 张参考图、0~1 个参考音频或内置 Gemini TTS）' : ''}${HIGGSFIELD_ENABLED ? '、higgsfield（当前仅开放 model="happy_wan"，每号 1 次免费 720p/480p 2~45s 用完自动标已用完不再轮询，支持 references 最多 10 张参考图 ≤30MB + 1 个音频 MP3/WAV 2~45s ≤15MB 或内置 tts，以及 keyframes 1~2 张首尾帧，opt: true 默认开启）' : ''}、muses（Muses 网页批量视频池：读取「Muses」分组容器按序正常轮询，共用全局同时运行数，无生成词优化，duration 4~30 整数秒默认 10 秒，aspect="9:16"|"16:9" 默认 "9:16"，0~8 张参考图，自动审批「Muse 存储的批准请求」直出 48h 免 Cookie https://muse.ai/files/... 下载直链，支持 deliveryMode="local"|"cloud"|"both"）。H3（Colab / RunningHub）${HIGGSFIELD_ENABLED ? '与 Higgsfield ' : ''}生成词优化 opt 默认 true（Muses 无生成词优化）。图片与音频支持本机绝对路径、HTTPS 直链、gdrive://<id> 或 data: Base64；支持 deliveryMode="cloud" 云端直达。`,
    inputSchema: {
      type: 'object',
      required: ['platform'],
      properties: {
        platform: {
          type: 'string',
          enum: ['flow', 'nanobanana', 'gpt', 'colab', 'runninghub', ...(DREAMINA_ENABLED ? ['dreamina'] : []), ...(HIGGSFIELD_ENABLED ? ['higgsfield'] : []), 'muses'],
          description: `目标平台（严格区分）：flow=仅Flow视频 | nanobanana=仅Flow生图(Nano Banana) | gpt=ChatGPT(0~10参考图) | colab=Colab H3(G4+L4) | runninghub=RunningHub${DREAMINA_ENABLED ? ' | dreamina=Dreamina Seedance 2.0 Fast' : ''}${HIGGSFIELD_ENABLED ? ' | higgsfield=Higgsfield Happy Wan(每号1次免费)' : ''} | muses=Muses 网页批量视频池`
        },
        module: {
          type: 'string',
          enum: RUNNINGHUB_FREE_ENABLED ? ['qc_h3', 'multi', 'mv', 'inf'] : ['multi', 'mv', 'inf'],
          description: RUNNINGHUB_FREE_ENABLED
            ? '模式选择（仅 Colab / RunningHub 使用，flow 与 nanobanana 无需传此字段）：RunningHub 默认 qc_h3（每号每日免费 1 条、固定 1080p），也支持积分通道 multi=H3多参考 / mv=H3数字人 / inf=Inf数字人；Colab 使用 multi / mv。'
            : '模式选择（仅 Colab / RunningHub 使用，flow / nanobanana / dreamina 无需传此字段）：RunningHub 免费 qc_h3 已下架，默认 multi（积分通道可选 multi=H3多参考 / mv=H3数字人 / inf=Inf数字人）；Colab 使用 multi / mv。'
        },
        ...(HIGGSFIELD_ENABLED ? {
          mode: {
            type: 'string',
            enum: ['references', 'keyframes'],
            description: '仅 Higgsfield 使用：references=全能参考（默认，0~10图 + 0~1音频） | keyframes=首尾帧（1~2图）'
          }
        } : {}),
        batchName: {
          type: 'string',
          description: '批次或任务名称（用于本地文件夹命名与网盘子目录命名）'
        },
        model: {
          type: 'string',
          description: `模型名称（按 platform 严格对应：flow 支持 "Omni 1.2 Flash" | "Veo 3.1 - Lite"；nanobanana 支持 "Nano Banana 3"（默认，兼容 Pro） | "Nano Banana 2.1" | "Nano Banana 2 Lite"${DREAMINA_ENABLED ? '；dreamina 支持 "seedance_26_flash"（Seedance 2.6 Flash，默认，4~30s, 720p/1080p, 最多 10 图）| "seedance_20_fast"（Seedance 2.0 Fast，4~15s, 480p~4k, 最多 9 图），纯积分模式' : ''}${HIGGSFIELD_ENABLED ? '；higgsfield 支持 "cinema_studio"（默认）| "seedance_20" | "kling_26" | "wan_25"（兼容 "happy_wan"）| "veo_31"' : ''}）`
        },
        ...(DREAMINA_ENABLED ? {
          unlimited: {
            type: 'boolean',
            default: false,
            description: '仅 Dreamina 历史兼容字段（当前均为纯积分模式）'
          }
        } : {}),
        resolution: {
          type: 'string',
          description: `分辨率（nanobanana 生图用 "720"|"2k"，默认 "720"；flow 视频用 "720p"|"360p"，默认 "720p"${DREAMINA_ENABLED ? '；dreamina seedance_26_flash 支持 "720p"|"1080p"（默认 "720p"），seedance_20_fast 支持 "480p"|"720p"|"1080p"|"2k"|"4k"' : ''}${HIGGSFIELD_ENABLED ? '；higgsfield 支持 "480p"|"720p"|"1080p"，默认 "720p"' : ''}）`
        },
        aspect: {
          type: 'string',
          default: '9:16',
          description: `画面比例（flow 视频支持 "9:16"|"16:9"|"竖版"|"横版"|"竖屏"|"横屏"，默认 "9:16"；nanobanana 支持 "16:9"|"4:3"|"1:1"|"3:4"|"9:16"；gpt 支持 "自动"|"1:1"|"2:3"|"3:2"|"9:16"|"16:9"；colab H3 支持 8 种比例 "9:16"|"16:9"|"1:1"|"2:3"|"3:2"|"3:4"|"4:3"|"21:9"${DREAMINA_ENABLED ? '；dreamina 支持 "9:16"|"16:9"|"1:1"|"4:3"|"3:4"|"21:9"（默认 "9:16"）' : ''}${HIGGSFIELD_ENABLED ? '；higgsfield 支持 "9:16"|"16:9"|"1:1"|"4:3"|"3:4"|"21:9"|"auto"' : ''}；muses 支持 "9:16"|"16:9"（默认 "9:16"））`
        },
        duration: {
          type: ['string', 'number'],
          description: `仅视频平台使用的单段时长（如 flow "8秒"，colab 1~30 或 "5"${DREAMINA_ENABLED ? '，dreamina 4~15 整数秒（默认 5 秒；挂音频/TTS 时自动匹配至 4~15 秒）' : ''}${HIGGSFIELD_ENABLED ? '，higgsfield 2~45 整数秒（挂音频未显式传则自动取音频时长）' : ''}，muses 4~30 整数秒（默认 10 秒）；nanobanana 与 gpt 忽略此字段）`
        },
        ...(HIGGSFIELD_ENABLED ? {
          generateAudio: {
            type: 'boolean',
            default: true,
            description: '仅 Higgsfield Happy Wan 可选：是否生成原生有声音频（默认 true）'
          }
        } : {}),
        footage: {
          type: 'string',
          enum: ['帧', '素材'],
          description: '仅 Flow 使用："帧"（图1/图2两帧过渡模式）或 "素材"（图1~图4多参考图模式，传入3~4张图时自动切换为"素材"）'
        },
        res: {
          type: 'number',
          description: 'Colab/RunningHub H3 分辨率 MP (0.6 - 2.0)'
        },
        plus: {
          type: 'boolean',
          default: false,
          description: '仅 RunningHub 可选：VIP 加速节点（默认 false，未经用户明确要求严禁设为 true）'
        },
        copies: {
          type: 'integer',
          minimum: 1,
          maximum: 5,
          default: 1,
          description: `单条出图/出片抽卡份数（nanobanana 1~4；flow 1~4${DREAMINA_ENABLED ? '；dreamina 1~5' : ''}；gpt 固定 1；默认 1）`
        },
        prompt: {
          type: 'string',
          description: '单条任务生成提示词（亦可放在 segments[] 中）'
        },
        image: {
          type: 'string',
          description: '单张参考图路径、HTTPS URL 或 gdrive://<id>（亦可放在 images/segments[]）'
        },
        images: {
          type: 'array',
          items: { type: 'string' },
          description: `顶层参考图数组（0~10 张${DREAMINA_ENABLED ? '，Dreamina 0~9 张' : ''}，Muses 0~8 张，亦可放在 segments[] 中）`
        },
        opt: {
          type: 'boolean',
          default: true,
          description: `Colab / RunningHub H3 模型（multi / mv）${HIGGSFIELD_ENABLED ? '及 Higgsfield Happy Wan ' : ''}专属生成词优化开关，远程与本机控制默认全开 (opt: true)，AI 无需询问用户是否开启优化。Flow、ChatGPT${DREAMINA_ENABLED ? '、Dreamina' : ''}、Muses 与 Inf数字人无此项。`
        },
        audio: {
          type: 'string',
          description: `Colab/RunningHub 数字人 (module="mv"/"inf")${DREAMINA_ENABLED ? ' 或 Dreamina (0~1 个参考音频)' : ''}${HIGGSFIELD_ENABLED ? ' 或 Higgsfield Happy Wan (mode="references")' : ''} 使用：本机音频绝对路径、HTTPS 链接或 Google Drive 文件链接${HIGGSFIELD_ENABLED ? '（Higgsfield 限 0~1 个 MP3/WAV、2~45秒、≤15MB）' : ''}`
        },
        tts: {
          type: 'object',
          description: `Colab/RunningHub 数字人${DREAMINA_ENABLED ? '或 Dreamina' : ''}${HIGGSFIELD_ENABLED ? '或 Higgsfield Happy Wan' : ''} 可选：若未传 audio，可直接用内置 Gemini TTS 合成音频 { text, language, voice, style }`,
          properties: {
            text: { type: 'string' },
            language: { type: 'string' },
            voice: { type: 'string' },
            style: { type: 'string' }
          }
        },
        deliveryMode: {
          type: 'string',
          enum: ['local', 'cloud', 'both'],
          description: '成片交付方式："local"=仅存本机；"cloud"=云端零往返直传网盘/Muse服务器（不占用本机上下行带宽）；"both"=本机保存同时云端直拉进网盘'
        },
        uploadToDrive: {
          type: 'boolean',
          description: '生成完成后是否自动上传至 Google 网盘并返回分享链接'
        },
        autoSendToReview: {
          type: 'boolean',
          description: '可选：生成完成后是否自动送入审片台（标记为 raw 未剪辑生片）'
        },
        driveFolder: {
          type: 'string',
          description: '可选自定义 Google 网盘目标目录路径（如 "FlowBrowserVideos/第12期_口播"）'
        },
        segments: {
          type: 'array',
          description: '分镜任务列表',
          items: {
            type: 'object',
            required: ['prompt'],
            properties: {
              name: { type: 'string', description: '片段名称（选填）' },
              prompt: { type: 'string', description: '视频/图片生成提示词' },
              image: { type: 'string', description: '单张/图1 路径或 URL' },
              ...(HIGGSFIELD_ENABLED ? {
                startImage: { type: 'string', description: 'Higgsfield 首尾帧模式首帧图路径或 URL' }
              } : {}),
              endImage: { type: 'string', description: `Flow${HIGGSFIELD_ENABLED ? ' / Higgsfield' : ''} 尾帧图2（footage="帧"${HIGGSFIELD_ENABLED ? ' 或 mode="keyframes"' : ''} 时可用）` },
              images: {
                type: 'array',
                items: { type: 'string' },
                description: `参考图片路径、HTTPS URL 或 Google Drive 分享链接数组（Flow 视频 0~4 张；Nano Banana 生图 0~4 张；ChatGPT 0~10 张；Colab/RunningHub multi 1~9 张；mv 每段 1~6 张${DREAMINA_ENABLED ? '；Dreamina 0~9 张' : ''}${HIGGSFIELD_ENABLED ? '；Higgsfield Happy Wan 0~10 张 ≤30MB' : ''}；Muses 0~8 张）`
              },
              ...(DREAMINA_ENABLED ? {
                unlimited: {
                  type: 'boolean',
                  default: false,
                  description: '仅 Dreamina 历史兼容字段（当前均为纯积分模式）'
                }
              } : {}),
              duration: { type: ['string', 'number'], description: `该段时长（如 flow "8秒"${DREAMINA_ENABLED ? '，dreamina 4~15 整数秒（默认 5 秒；挂音频/TTS 时自动匹配至 4~15 秒）' : ''}，muses 4~30 整数秒（默认 10 秒））` },
              aspect: { type: 'string', description: `该段比例（Flow 支持 "9:16"|"16:9"|"竖版"|"横版"|"竖屏"|"横屏"；Nano Banana 支持 "16:9"|"4:3"|"1:1"|"3:4"|"9:16"；ChatGPT 支持 "自动"|"1:1"|"2:3"|"3:2"|"9:16"|"16:9"；Colab 支持 8 种比例 "9:16"|"16:9"|"1:1"|"2:3"|"3:2"|"3:4"|"4:3"|"21:9"${DREAMINA_ENABLED ? '；Dreamina 支持 "9:16"|"16:9"|"1:1"|"4:3"|"3:4"|"21:9"（默认 "9:16"）' : ''}；Muses 支持 "9:16"|"16:9"（默认 "9:16"））` },
              resolution: { type: 'string', description: `该段分辨率（Flow 视频支持 "720p"|"360p"，Nano Banana 生图支持 "720"|"2k"${DREAMINA_ENABLED ? '，Dreamina unlimited=true 固定 "720p"、unlimited=false 支持 "480p"|"720p"|"1080p"|"2k"|"4k"' : ''}，可覆盖批次顶层 resolution）` },
              footage: { type: 'string', enum: ['帧', '素材'] },
              start: { type: 'number', description: '仅 Colab/RunningHub mv 数字人：该段音频起点秒数' },
              end: { type: 'number', description: '仅 Colab/RunningHub mv 数字人：该段音频结束秒数' },
              copies: { type: 'integer', minimum: 1, maximum: 5, default: 1, description: `同段并发抽卡份数（Flow/Nano Banana 1~4${DREAMINA_ENABLED ? '；Dreamina 1~5' : ''}）` },
              ...(HIGGSFIELD_ENABLED ? {
                mode: { type: 'string', enum: ['references', 'keyframes'], description: '仅 Higgsfield：references=全能参考 | keyframes=首尾帧' },
                generateAudio: { type: 'boolean', description: '仅 Higgsfield：是否生成原生有声音频（默认 true）' }
              } : {}),
              audio: { type: 'string', description: `${DREAMINA_ENABLED ? 'Dreamina (0~1 个参考音频)' : ''}${DREAMINA_ENABLED && HIGGSFIELD_ENABLED ? ' 或 ' : ''}${HIGGSFIELD_ENABLED ? 'Higgsfield references (0~1 个音频 MP3/WAV，2~45s，≤15MB)' : ''}：本机音频路径或 URL` },
              tts: { type: 'object', description: `${DREAMINA_ENABLED ? 'Dreamina' : ''}${DREAMINA_ENABLED && HIGGSFIELD_ENABLED ? ' / ' : ''}${HIGGSFIELD_ENABLED ? 'Higgsfield references' : ''}：内置 Gemini TTS 合成音频 { text, language, voice, style }` },
              opt: { type: 'boolean', description: '生成词优化开关（默认 true）' }
            }
          }
        }
      }
    }
  },
  {
    name: 'bam_get_tasks',
    description: '查询批次或任务的实时进度、耗时与完成时间 (startedAt / doneAt / durationMs / formattedDoneAt)、自动送审标记 (autoSendToReview)、本地文件 (localFile)、ChatGPT 非图文本回执 (assistantText / errorCode)、Google 网盘预览链接 (driveViewUrl / driveDownloadUrl) 以及云端网关直链 (cloudVideoUrl)。',
    inputSchema: {
      type: 'object',
      properties: {
        batchId: { type: 'string', description: '按批次 ID 过滤' },
        taskIds: { type: 'string', description: '按任务 ID 过滤（多个用英文逗号分隔）' },
        platform: { type: 'string', enum: ['all', 'flow', 'nanobanana', 'gpt', 'colab', 'runninghub', ...(DREAMINA_ENABLED ? ['dreamina'] : []), ...(HIGGSFIELD_ENABLED ? ['higgsfield'] : []), 'muses'] },
        status: { type: 'string', enum: ['all', 'queued', 'running', 'downloading', 'done', 'failed'] },
        limit: { type: 'integer', description: '返回条数上限，默认 50' },
        waitSeconds: { type: 'number', description: '可选短轮询等待秒数（0~25秒），若全部任务与网盘上传提前完成则立即返回' }
      }
    }
  },
  {
    name: 'bam_manage_tasks',
    description: '控制任务或队列：暂停/恢复全局队列 (setRunning)、设置全局最大同时运行数 (setConcurrency，1~20)、开关生成后默认自动送审 (setAutoSendToReview)、重试失败任务 (retry / retryBatch)、一键重新生成 (regenerate)、暂停/继续/取消单条或整批任务 (cancel / cancelBatch)、修改提示词 (setPrompt)、或手动触发/重传 Google 网盘 (uploadDrive)。',
    inputSchema: {
      type: 'object',
      required: ['action'],
      properties: {
        action: {
          type: 'string',
          enum: ['setRunning', 'setConcurrency', 'setAutoSendToReview', 'start', 'stop', 'retry', 'retryBatch', 'regenerate', 'cancel', 'cancelBatch', 'pause', 'unpause', 'resume', 'remove', 'setPrompt', 'uploadDrive', 'clearDone'],
          description: '控制动作'
        },
        platform: { type: 'string', enum: ['flow', 'nanobanana', 'gpt', 'colab', 'runninghub', ...(DREAMINA_ENABLED ? ['dreamina'] : []), ...(HIGGSFIELD_ENABLED ? ['higgsfield'] : []), 'muses'], description: `可选：限定操作单个平台队列（如 gpt${DREAMINA_ENABLED ? ' / dreamina' : ''} / muses）` },
        id: { type: 'string', description: '单条任务 ID' },
        batchId: { type: 'string', description: '批次 ID（用于 retryBatch 或 uploadDrive）' },
        running: { type: 'boolean', description: '仅 setRunning 使用：true 启动队列，false 暂停队列' },
        concurrency: { type: 'integer', minimum: 1, maximum: 20, description: '仅 setConcurrency 使用：设置全局最大同时运行数（1~20）' },
        value: { type: 'integer', minimum: 1, maximum: 20, description: '仅 setConcurrency 使用：concurrency 的别名（1~20）' },
        enabled: { type: 'boolean', description: '仅 setAutoSendToReview 使用：true 开启生成后默认自动送审，false 关闭' },
        prompt: { type: 'string', description: '仅 setPrompt 使用：新的生成提示词' },
        opt: { type: 'boolean', description: '仅 setPrompt 可选：重设 H3 生成词优化开关（本地 Gemini 429 耗尽时，AI 可自行按 H3 规范扩写优化后设 opt=false 重提）' },
        retry: { type: 'boolean', description: '仅 setPrompt 使用：改完词后是否立即重新排队' },
        force: { type: 'boolean', description: '重试已点击生成的任务时需显式传 true 确认再次扣点' },
        driveFolder: { type: 'string', description: '仅 uploadDrive 可选：指定上传到的 Google 网盘目录' }
      }
    }
  },
  {
    name: 'bam_create_long_task',
    description: '创建本地无人值守长任务 (mode="mission"：多批次自动投递或挂载现有批次、偶发失败自动重跑并跳过违规词、可选自动拉起 Colab、完工自动汇总成片清单) 或常驻定时任务 (mode="schedule"：按 everyMinutes 或 dailyAt 循环执行)。',
    inputSchema: {
      type: 'object',
      properties: {
        mode: { type: 'string', enum: ['mission', 'schedule'], description: 'mission=无人值守长任务；schedule=常驻循环/定时任务' },
        name: { type: 'string', description: '长任务名称' },
        batches: {
          type: 'array',
          items: { type: 'object' },
          description: `要投递并全程看护的批次列表（每项结构与 bam_submit_tasks 参数一致，支持 flow/nanobanana/gpt/colab/runninghub${DREAMINA_ENABLED ? '/dreamina' : ''}${HIGGSFIELD_ENABLED ? '/higgsfield' : ''}/muses）`
        },
        watchBatchIds: {
          type: 'array',
          items: { type: 'string' },
          description: '挂载看护已存在的批次 ID 列表'
        },
        watchTaskIds: {
          type: 'array',
          items: { type: 'string' },
          description: '挂载看护已存在的任务 ID 列表'
        },
        sequential: { type: 'boolean', description: '多批次是否顺序逐批投递，默认 false' },
        deliveryMode: { type: 'string', enum: ['local', 'cloud', 'both'] },
        uploadToDrive: { type: 'boolean' },
        autoSendToReview: { type: 'boolean', description: '可选：生成完成后是否自动送入审片台（标记为 raw 未剪辑生片）' },
        driveFolder: { type: 'string' },
        maxRetries: { type: 'integer', description: '单条偶发失败最大自动重试次数，默认 2' },
        autoStartColab: { type: 'boolean', description: 'Colab 无活跃会话时是否自动启动 GPU 运行时' },
        everyMinutes: { type: 'number', description: '仅 schedule：每隔多少分钟运行一次' },
        dailyAt: { type: 'string', description: '仅 schedule：每天固定时刻运行（如 "08:30"）' },
        routineOp: { type: 'string', enum: ['batches', 'loginCheck'], description: '仅 schedule：定时投递批次或定时巡检账号登录状态' },
        batchTemplate: { type: 'object', description: '仅 schedule：每次触发投递的批次模板' }
      }
    }
  },
  {
    name: 'bam_get_long_tasks',
    description: '查询本地长任务与常驻定时任务的实时状态、自动重试统计及完工成片交付清单 (deliverables)。',
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: '指定长任务 ID' },
        mode: { type: 'string', enum: ['mission', 'schedule'] },
        status: { type: 'string', enum: ['all', 'running', 'paused', 'completed', 'failed', 'cancelled'] }
      }
    }
  },
  {
    name: 'bam_manage_long_task',
    description: '控制长任务或常驻看护开关：暂停 (pause)、恢复 (resume)、立即执行一次 (runNow)、取消 (cancel)、移除 (remove) 或开启全局偶发失败自动重跑看护 (setAutoHeal)。',
    inputSchema: {
      type: 'object',
      required: ['action'],
      properties: {
        action: {
          type: 'string',
          enum: ['pause', 'resume', 'runNow', 'cancel', 'remove', 'setAutoHeal'],
          description: '管理动作'
        },
        id: { type: 'string', description: '长任务 ID' },
        cancelSubtasks: { type: 'boolean', description: '取消长任务时是否同时取消底层排队子任务' },
        autoHealGlobal: { type: 'boolean', description: '仅 setAutoHeal 使用：是否开启全局手动任务偶发失败自动重跑' }
      }
    }
  },
  {
    name: 'bam_get_logs',
    description: '读取最近的软件运行诊断日志（已自动脱敏），用于排查账号异常或生成失败原因。',
    inputSchema: {
      type: 'object',
      properties: {
        limit: { type: 'integer', description: '返回最新日志条数，默认 60' }
      }
    }
  },
  {
    name: 'bam_synthesize_tts',
    description: '合成口播配音：默认走本机内置 Gemini TTS（provider="gemini"）；传 provider="elevenlabs" 时直接走本机 ElevenLabs 账号池轮询生成 V3 语音（默认 eleven_v3）并自动生成 .srt 字幕与逐词/字符级时间戳，免新增工具白名单即可使用。',
    inputSchema: {
      type: 'object',
      required: ['text'],
      properties: {
        text: { type: 'string', description: '需要配音的口播文案（支持长文案自动按句分段合成与无损拼接，最长 30000 字）' },
        language: { type: 'string', default: 'vi', description: '语言代码（如 vi / zh / en / km / ja，默认 vi）' },
        provider: { type: 'string', enum: ['gemini', 'elevenlabs'], default: 'gemini', description: '配音引擎：gemini（默认）或 elevenlabs（本机 Key 池轮询 + 自动 SRT 字幕）' },
        voice: { type: 'string', default: 'Kore', description: '配音音色名称（Gemini 默认 Kore；ElevenLabs 可传 Brian / Lily 等或任意 voice_id）' },
        model_id: { type: 'string', description: 'ElevenLabs 模型 ID（provider="elevenlabs" 时默认 eleven_v3，支持 v3 / v2 / eleven_multilingual_v2）' },
        subtitleMode: { type: 'string', enum: ['word', 'char', 'sentence'], default: 'word', description: 'ElevenLabs 自动 SRT 字幕粒度（默认 word 逐词，可选 char / sentence）' },
        generateSrt: { type: 'boolean', default: true, description: 'ElevenLabs 是否同步生成 .srt 与逐词/字符时间戳' },
        style: { type: 'string', description: '可选情绪/语速风格要求（Gemini 模式）' },
        outputPath: { type: 'string', description: '可选：本机保存音频文件的路径（不传则自动保存到 Downloads/FlowBrowser/GeminiTTS 并返回 outputPath）' },
        includeAudioBase64: { type: 'boolean', default: false, description: '是否在 MCP 返回 JSON 中附带完整音频 Base64（默认 false，防止长文案大音频撑爆 AI 上下文）' }
      }
    }
  },
  {
    name: 'bam_elevenlabs_tts',
    description: '调用本机 ElevenLabs 账号池轮询生成语音并自动生成对应 .srt 字幕文件（模仿 VideoKit-Y 本地配音工作流：全程在本机后台执行 Key 池轮询、错误分类自动切号、原生 /with-timestamps 字符级时间戳直出 .srt 字幕，并自动落盘 .mp3 + .srt 到本机下载目录，支持单条 text 或批量 items）。',
    inputSchema: {
      type: 'object',
      properties: {
        text: { type: 'string', description: '单条配音文案（与 items 二选一）' },
        items: {
          type: 'array',
          description: '批量配音列表（字符串数组或对象数组 { text, voice?, model_id?, filenamePrefix? }）；与 text 二选一',
          items: {}
        },
        voice: { type: 'string', default: 'Brian', description: '目标音色名或任意 ElevenLabs voice_id' },
        model_id: { type: 'string', default: 'eleven_v3', description: 'ElevenLabs TTS 模型 ID（如 eleven_v3 / eleven_multilingual_v2 / eleven_flash_v2_5 / eleven_turbo_v2_5）' },
        stability: { type: 'number', default: 0.5, description: 'voice_settings.stability（0.0~1.0）' },
        similarity_boost: { type: 'number', default: 0.75, description: 'voice_settings.similarity_boost（0.0~1.0）' },
        style: { type: 'number', default: 0.0, description: 'voice_settings.style（0.0~1.0）' },
        output_format: { type: 'string', default: 'mp3_44100_128', description: '输出音频格式（默认 mp3_44100_128）' },
        generateSrt: { type: 'boolean', default: true, description: '是否同步自动生成 .srt 字幕文件（默认 true）' },
        subtitleMode: { type: 'string', enum: ['word', 'char', 'sentence'], default: 'word', description: 'SRT 粒度：word（逐词时间码，默认） / char（逐字符时间码） / sentence（竖屏短句）' },
        saveTimestampsJson: { type: 'boolean', default: true, description: '是否同时保存逐词+字符级时间戳 JSON（*_timestamps.json，默认 true）' },
        seamlessSrt: { type: 'boolean', default: false, description: '是否启用无缝字幕衔接（默认 false）' },
        maxCharsPerCue: { type: 'number', description: '每条字幕最大字符数（仅 sentence 模式生效，默认拉丁/越语 18，中文 10）' },
        saveLocal: { type: 'boolean', default: true, description: '是否自动落盘保存 .mp3 和 .srt 到本机下载目录（默认 true）' },
        batchFolder: { type: 'string', description: '本机下载子目录名（可选，默认 ElevenLabs配音/YYYY-MM-DD_HHMM）' },
        filenamePrefix: { type: 'string', description: '输出文件名前缀（可选，默认自动取文案首句）' },
        includeAudioBase64: { type: 'boolean', default: false, description: '是否在返回 JSON 中附带 audioBase64（默认 false 以减少上下文体积）' }
      }
    }
  },
  {
    name: 'bam_list_voices',
    description: '查询 ElevenLabs 语音模块状态：返回 ElevenLabs 账号池剩余字符额度、官方常用 Premade 音色及自定义音色列表。',
    inputSchema: {
      type: 'object',
      properties: {}
    }
  },
  {
    name: 'bam_voice_lock',
    description: 'ElevenLabs STS 语音转换接口（支持单文件 inputPath/audio、多段音视频 segments 或直接传 text 走 ElevenLabs V3 文字转语音，全程通过本机 ElevenLabs 账号池轮询）。',
    inputSchema: {
      type: 'object',
      properties: {
        engine: {
          type: 'string',
          enum: ['elevenlabs'],
          default: 'elevenlabs',
          description: '转换引擎（仅支持 elevenlabs：调用 ElevenLabs 账号池 STS 接口）'
        },
        segments: {
          type: 'array',
          items: { type: 'string' },
          description: '多段视频或音频的本机绝对路径或音频链接列表；与 inputPath/audio 二选一'
        },
        inputPath: {
          type: 'string',
          description: '单个视频或音频的本机绝对路径；与 segments/audio 二选一'
        },
        outputPath: {
          type: 'string',
          description: '输出文件绝对路径（可选）'
        },
        outputDir: {
          type: 'string',
          description: '输出目录（可选）'
        },
        audio: { type: 'string', description: 'STS 模式下的音频 URL、gdrive://<id> 或 dataURL' },
        text: { type: 'string', description: '可选：若直接传 text 且未传音频，则自动转为 ElevenLabs 文字转语音（TTS V3）' },
        items: { type: 'array', items: {}, description: '可选：批量 ElevenLabs TTS 项' },
        voice: {
          type: 'string',
          default: 'Brian',
          description: 'ElevenLabs 目标音色名或任意 voice_id（自由传入，不限制）'
        },
        model_id: {
          type: 'string',
          default: 'eleven_multilingual_sts_v2',
          description: 'ElevenLabs 模型 ID（默认 eleven_multilingual_sts_v2，可按需覆盖）'
        },
        seed: {
          type: 'number',
          default: 1001,
          description: 'ElevenLabs 随机种子（可选，默认 1001）'
        },
        stability: { type: 'number', default: 0.25, description: 'ElevenLabs stability 参数（0.0~1.0，可自由调整）' },
        similarity_boost: { type: 'number', default: 0.68, description: 'ElevenLabs similarity_boost 参数（0.0~1.0，可自由调整）' },
        style: { type: 'number', default: 0.0, description: 'ElevenLabs style 参数（0.0~1.0，可自由调整）' },
        use_speaker_boost: { type: 'boolean', default: true },
        remove_background_noise: { type: 'boolean', default: true },
        apply_eq: { type: 'boolean', default: true, description: '是否启用音频滤波参数透传（默认 true，可传 false 关闭）' },
        eq_filter: { type: 'string', description: '自定义音频滤波参数（可选）' }
      }
    }
  },
  {
    name: 'bam_get_review_upload_url',
    description: '生成一次性签名直传 URL，将交付物上传至审片台（72小时自动清理），支持单条或传 items 批量一次签发整批直传 URL 并支持客户端并发 PUT，支持 stageType（raw/final）与 slotKey（batch::slot::stageType）双地址同体，自动叠放版本并绑定原制作账号血缘。必填 batch、originAccountId 及 slot（或 items 数组）。',
    inputSchema: {
      type: 'object',
      required: ['batch', 'originAccountId'],
      properties: {
        batch: { type: 'string', description: '必填：批次名（如 2026-04-12）' },
        slot: { type: 'string', description: '单条上传必填：条目/槽位编号（如 S01 / #01）' },
        stageType: { type: 'string', enum: ['raw', 'final'], default: 'final', description: '可选：审片阶段（raw=未剪辑生片 | final=终版成片，默认 final）' },
        originAccountId: { type: 'string', description: '必填：原制作容器 ID 或账号称呼，用于审片台血缘自动绑定' },
        consoleTaskId: { type: 'string', description: '可选：关联的控制台生片任务 ID' },
        localPath: { type: 'string', description: '可选：本机成品文件绝对路径（审片台本地 0ms 优先播放，云端自动兜底）' },
        platform: { type: 'string', description: `可选：制作平台标识（如 flow / nanobanana / gpt / colab / runninghub${DREAMINA_ENABLED ? ' / dreamina' : ''} / muses）` },
        title: { type: 'string', description: '可选：交付物标题' },
        account: { type: 'string', description: '可选：兼容旧版账号标识' },
        prompt: { type: 'string', description: '可选：生成提示词摘要' },
        items: {
          type: 'array',
          minItems: 1,
          maxItems: 50,
          description: '可选：批量签发数组，传 items 时 1 次调用并发签发整批直传 URL（客户端可并发 PUT 上传）',
          items: {
            type: 'object',
            required: ['slot'],
            properties: {
              slot: { type: 'string', description: '必填：条目/槽位编号（如 S01 / #01）' },
              title: { type: 'string', description: '可选：交付物标题' },
              stageType: { type: 'string', enum: ['raw', 'final'], description: '可选：审片阶段（raw | final）' },
              consoleTaskId: { type: 'string', description: '可选：关联的控制台生片任务 ID' },
              localPath: { type: 'string', description: '可选：本机成品文件绝对路径' },
              platform: { type: 'string', description: '可选：制作平台标识' },
              prompt: { type: 'string', description: '可选：生成提示词摘要' }
            }
          }
        }
      }
    }
  },
  {
    name: 'bam_get_review_revisions',
    description: '读取审片台上传的结构化返修单（精确帧码/时间区间、①②③批注、四维归一化坐标 annotations、路由模式 routeMode/originAccountId、返修表格与双联标注图链接，72小时有效）。可按 revisionId 精确读取或按 batch 列出最新返修单。',
    inputSchema: {
      type: 'object',
      properties: {
        revisionId: { type: 'string', description: '可选：返修单号（如 REV-XXXX）' },
        batch: { type: 'string', description: '可选：按批次名筛选' },
        limit: { type: 'integer', minimum: 1, maximum: 50, default: 10, description: '可选：返回条数上限（默认 10）' }
      }
    }
  },
  {
    name: 'bam_list_team_groups',
    description: '默认仅返回已配置的团队工作组（自动剔除 00/Dreamina/Muses/Colab/未分组等非团队账号池防超长截断）：仅当顶层返回了 myIdentity / _self（及 myGroup）时才代表本容器与本组身份；若无 myIdentity / _self 则说明该连接尚未绑定容器身份（严禁拿 groups[0] 冒充本组），跨组借调时查看 otherTeamGroups（含各组 leader/memberCount/idleCount/members 脱敏代号，如 "1组 组长"、"3组 1号"）。仅需全量容器池时传 includeAllGroups: true。',
    inputSchema: {
      type: 'object',
      properties: {
        includeAllGroups: { type: 'boolean', description: '可选：默认 false 仅返回团队工作组；传 true 返回包含非团队池的全部分组' }
      }
    }
  },
  {
    name: 'bam_set_group_rules',
    description: '编写或更新指定侧边栏分组的职责与规则文档（Markdown），新加入该分组的容器成员将零配置自动继承最新规则。',
    inputSchema: {
      type: 'object',
      required: ['rulesMarkdown'],
      properties: {
        groupId: { type: 'string', description: '可选：侧边栏分组 ID（与 groupName 二选一）' },
        groupName: { type: 'string', description: '可选：侧边栏分组名称（与 groupId 二选一）' },
        roleTitle: { type: 'string', description: '可选：该分组角色定位/职责标题' },
        rulesMarkdown: { type: 'string', description: '该分组最新规则与协作说明（Markdown 文本）' },
        updatedBy: { type: 'string', description: '可选：更新人标识（如组长称呼）' }
      }
    }
  },
  {
    name: 'bam_get_group_rules',
    description: '按分组（groupId/groupName）或按成员代号/容器 ID（accountId）反查所属侧边栏分组的最新规则文档（本机离线时自动读取云端缓存兜底）。',
    inputSchema: {
      type: 'object',
      properties: {
        groupId: { type: 'string', description: '可选：侧边栏分组 ID' },
        groupName: { type: 'string', description: '可选：侧边栏分组名称' },
        accountId: { type: 'string', description: '可选：成员代号/别名（如 "1组 1号"）或本机容器 ID，自动反查所属分组最新规则' }
      }
    }
  },
  {
    name: 'bam_dispatch_to_group',
    description: '组长 ↔ 组员实时并行派单总线（0ms 零错峰全并发，<1.5s 秒返 dispatchId / dispatches）：不填 targetGroup（且未显式点名跨组成员）时默认严格派给本组，绝不串派他组；跨组直派（方式 A）显式传 targetGroup="Muse 3组" 或跨组 targets/items 即可 0ms 全并发直派给目标组成员，回执自动汇总回原发起组长。同时派多名组员优先单次调用传 targets（string[]）或 items（object[]）实现 0ms 全并发同时投递；指定 targetAccountId（如 "1组 1号"）时严格锁定只发给该成员且不故障转移（组长严禁传入自己的代号）。',
    inputSchema: {
      type: 'object',
      properties: {
        targetGroup: { type: 'string', description: '可选：目标工作分组名称（如 "Muse 3组"）；不填且未点名跨组成员时默认严格派给调用方本组；跨组直派（方式 A）显式传目标组名即可 0ms 并发直派且回执汇总回原发起组长' },
        targetAccountId: { type: 'string', description: '可选：指定单个目标成员代号/别名（如 "1组 1号"）或容器 ID；传入时严格锁定该成员且不会转移给其他人，组长严禁传入自己的代号' },
        targets: {
          type: 'array',
          items: { type: 'string' },
          description: '可选：1 次调用同时并发派发多名目标成员代号数组（如 ["1组 1号", "1组 2号", "1组 3号", "1组 4号"]），0ms 零错峰全并发投递同一任务并一次返回 dispatches'
        },
        items: {
          type: 'array',
          description: '可选：个性化批量并发派单数组（1 次调用 0ms 全并发投递多个不同任务，与顶层 payload/targets 二选一或互补）',
          items: {
            type: 'object',
            properties: {
              targetGroup: { type: 'string', description: '可选：该条目标工作分组' },
              targetAccountId: { type: 'string', description: '可选：该条目标成员代号/别名或容器 ID' },
              taskId: { type: 'string', description: '可选：该条关联任务或槽位 ID' },
              title: { type: 'string', description: '可选：该条派单标题摘要' },
              payload: { type: 'string', description: '该条派单正文/指令内容' },
              fileUrls: { type: 'array', items: { type: 'string' }, description: '可选：该条附带的高速文件直链 URL 列表' },
              priority: { type: 'string', enum: ['low', 'normal', 'high', 'urgent'], description: '可选：优先级' },
              requireReceipt: { type: 'boolean', description: '可选：是否要求返回结构化回执参数' }
            }
          }
        },
        taskId: { type: 'string', description: '可选：关联任务或槽位 ID' },
        title: { type: 'string', description: '可选：派单标题摘要' },
        payload: { type: 'string', description: '派单正文/指令内容（使用 targets 或单人派单时必填；使用 items[] 时可由各 item 自带 payload）' },
        fileUrls: {
          type: 'array',
          items: { type: 'string' },
          description: '可选：附带的高速文件直链 URL 列表（由 bam_transfer_files 签发，随派单直推目标成员）'
        },
        mode: { type: 'string', enum: ['async_task', 'sync_chat'], default: 'async_task', description: '可选：默认 async_task 快速送出秒返 dispatchId / dispatches' },
        priority: { type: 'string', enum: ['low', 'normal', 'high', 'urgent'], default: 'normal', description: '可选：优先级' },
        requireReceipt: { type: 'boolean', default: true, description: '可选：是否要求返回结构化回执参数' }
      }
    }
  },
  {
    name: 'bam_talk_to_agent',
    description: '组长 ↔ 组员 / 组员 ↔ 组员 实时双向对话 RPC（0 轮询同步拿回复）：将 message 与可选 fileUrls 一步直推对方聊天框，默认 mode="sync_chat" 实时等待并原路同步返回对方完整回答（3~6s 秒级响应）；也可传 mode="async_task" 异步投递并立即返回 dispatchId。组员遇到疑问或需主动汇报时可直接传 target="组长"（或 "1组 组长"）实时对话。',
    inputSchema: {
      type: 'object',
      required: ['target', 'message'],
      properties: {
        target: { type: 'string', description: '必填：对话目标称呼/代号或分组（如 "组长"、"★组长"、"1组 组长"、"1组 1号" 或容器 ID）' },
        message: { type: 'string', description: '必填：发送给对方的完整消息内容或实时问题' },
        fileUrls: {
          type: 'array',
          items: { type: 'string' },
          description: '可选：附带的高速文件直链 URL 列表（由 bam_transfer_files 生成的图片/音频/视频直链）'
        },
        mode: {
          type: 'string',
          enum: ['sync_chat', 'async_task'],
          default: 'sync_chat',
          description: '可选：sync_chat=实时双向对话并同步原路返回对方回答（默认，0轮询）；async_task=后台异步投递并立即返回 dispatchId'
        },
        dispatchId: { type: 'string', description: '可选：关联的派单编号（如 dp_xxx / DSP-XXXX），便于上下文追踪' }
      }
    }
  },
  {
    name: 'bam_transfer_files',
    description: '跨账户极速传图片/音频/视频（免绕道慢速 Google 网盘）：基于火云 R2 10Gbps 云对云直传，一次批量传入 1~50 个文件信息签发 uploadUrl、curlCommand 与共享高速 downloadUrl；若传入 sha256 命中去重或传入 consoleTaskId 命中已有成品，则 0ms 返回 alreadyExists: true 与直读链接，无需重复上传。',
    inputSchema: {
      type: 'object',
      required: ['files'],
      properties: {
        files: {
          type: 'array',
          minItems: 1,
          maxItems: 50,
          description: '必填：待传输文件列表（1~50 个）',
          items: {
            type: 'object',
            required: ['name'],
            properties: {
              name: { type: 'string', description: '必填：文件名（如 ref_01.png / voice.mp3 / clip.mp4）' },
              mimeType: { type: 'string', description: '可选：MIME 类型（如 image/png / audio/mpeg / video/mp4）' },
              sha256: { type: 'string', description: '可选：文件 SHA-256 十六进制摘要（命中云端缓存时 0ms 秒传）' },
              consoleTaskId: { type: 'string', description: '可选：控制台生片任务 ID（命中时 0ms 零拷贝共享直链）' }
            }
          }
        }
      }
    }
  },
  {
    name: 'bam_get_dispatch_status',
    description: '查询多分组派单总线记录与执行状态（含路由目标、故障转移记录 failoverFrom 与回执状态）。',
    inputSchema: {
      type: 'object',
      properties: {
        dispatchId: { type: 'string', description: '可选：派单编号（如 DSP-XXXX）' },
        batch: { type: 'string', description: '可选：按批次筛选' },
        limit: { type: 'integer', minimum: 1, maximum: 50, default: 20, description: '可选：返回条数上限（默认 20）' }
      }
    }
  },
  {
    name: 'bam_report_revision_result',
    description: '修改或派单任务完成后提交真实结构化回执（必填 revisionId、status；包含交付物参数 delivery、逐条 items 状态、metrics 与 summary，72小时云端留存）：<10ms 异步秒返零超时（不阻塞等待组长网页），同时同步签收并完结审片台返修单与组长派单队列回执，并在组长空闲第 0ms 自动合并直推回组长实时对话流，严禁只回口头文字。',
    inputSchema: {
      type: 'object',
      required: ['revisionId', 'status'],
      properties: {
        revisionId: { type: 'string', description: '必填：关联的修改单号或派单编号（如 REV-XXXX / dp_xxx / DSP-XXXX）' },
        status: { type: 'string', enum: ['done', 'partial', 'blocked', 'failed'], description: '必填：整体执行状态' },
        executor: { type: 'string', description: '可选：执行者账号或名称' },
        delivery: { type: 'object', description: '必填推荐：实际交付物参数（如 { newVersion, artifactUrl, durationSec, resolution }）' },
        items: { type: 'array', description: '必填推荐：逐条批注处理结果 [{ commentId?, index?, status, note?, result? }]' },
        metrics: { type: 'object', description: '可选：真实耗时/参数指标' },
        summary: { type: 'string', description: '可选：修改结果摘要' }
      }
    }
  },
  {
    name: 'bam_cleanup_review_items',
    description: '按模式清理审片台条目、批注与云端媒体（仅清理审片台数据，绝不碰控制台任务与软件安装包）。支持 approved（已审核通过）/ batch / slots / older_than / all（需 confirm: true；注意：远程网络 MCP 下已安全锁定全库清空 mode="all"，请按批次/已审清理或在本机 127.0.0.1 操作）。',
    inputSchema: {
      type: 'object',
      required: ['mode'],
      properties: {
        mode: { type: 'string', enum: ['approved', 'batch', 'slots', 'older_than', 'all'], description: '清理模式：approved=已审核 | batch=按批次 | slots=按槽位/修改单 | older_than=按小时过期 | all=全部（需 confirm:true）' },
        batch: { type: 'string', description: 'mode="batch" 时必填：批次名' },
        slotIds: { type: 'array', items: { type: 'string' }, description: 'mode="slots" 时可选：要清理的槽位或条目 ID 列表' },
        revisionIds: { type: 'array', items: { type: 'string' }, description: 'mode="slots" 时可选：要清理的修改单 ID 列表' },
        olderThanHours: { type: 'number', minimum: 0, description: 'mode="older_than" 时必填：清理早于 N 小时的审片台条目' },
        stageType: { type: 'string', enum: ['raw', 'final'], description: '可选：仅清理指定阶段条目（raw=未剪辑生片 | final=终版成片）' },
        confirm: { type: 'boolean', description: 'mode="all" 时必须显式传 true 才允许清空全部审片台条目' }
      }
    }
  }
];

function assertPlatformEnabledAndNormalizeBatchSpec(spec) {
  if (!spec || typeof spec !== 'object') return spec;
  const out = { ...spec };
  const plat = String(out.platform || '').trim().toLowerCase();
  if (plat === 'muse') {
    out.platform = 'muses';
  }
  if (!HIGGSFIELD_ENABLED && plat === 'higgsfield') {
    throw new Error('Higgsfield 已下架');
  }
  if (!RUNNINGHUB_FREE_ENABLED && plat === 'runninghub') {
    const rawMod = out.module === undefined || out.module === null ? '' : String(out.module).trim().toLowerCase();
    if (rawMod === 'qc_h3' || rawMod === 'h3' || rawMod === 'native_h3') {
      throw new Error('RunningHub 免费 H3 通道 (qc_h3) 已下架，请改用 RunningHub 积分通道 (multi / mv / inf)、Dreamina (seedance_20_fast) 或 Colab H3');
    }
    if (!rawMod) {
      out.module = 'multi';
    }
  }
  return out;
}

function guessImageMimeByExt(filePath) {
  const ext = path.extname(String(filePath || '')).toLowerCase();
  if (ext === '.jpg' || ext === '.jpeg') return 'image/jpeg';
  if (ext === '.webp') return 'image/webp';
  if (ext === '.gif') return 'image/gif';
  if (ext === '.bmp') return 'image/bmp';
  if (ext === '.mp4') return 'video/mp4';
  if (ext === '.mov') return 'video/quicktime';
  if (ext === '.webm') return 'video/webm';
  return 'image/png';
}

function localImageFileToDataUrl(rawRef) {
  if (typeof rawRef !== 'string') return rawRef;
  const s = rawRef.trim();
  if (!s || /^(https?:|gdrive:|data:)/i.test(s)) return rawRef;
  try {
    if (!fs.existsSync(s) || !fs.statSync(s).isFile()) return rawRef;
    const buf = fs.readFileSync(s);
    return `data:${guessImageMimeByExt(s)};base64,${buf.toString('base64')}`;
  } catch (_) {
    return rawRef;
  }
}

function hydrateLocalImageEntry(entry) {
  if (typeof entry === 'string') return localImageFileToDataUrl(entry);
  if (!entry || typeof entry !== 'object') return entry;
  if (typeof entry.dataUrl === 'string' && /^data:/i.test(entry.dataUrl.trim())) return entry;
  const cand = typeof entry.imagePath === 'string' && entry.imagePath.trim()
    ? entry.imagePath.trim()
    : (typeof entry.path === 'string' && entry.path.trim() ? entry.path.trim() : '');
  if (!cand || /^(https?:|gdrive:|data:)/i.test(cand)) return entry;
  const converted = localImageFileToDataUrl(cand);
  if (converted !== cand) {
    return {
      ...entry,
      name: entry.name || path.basename(cand),
      dataUrl: converted
    };
  }
  return entry;
}

function isLoopbackApiEndpoint() {
  try {
    const cfg = loadEndpointConfig();
    return /^https?:\/\/(?:127\.0\.0\.1|localhost|\[::1\])(?::|\/|$)/i.test(String(cfg?.url || ''));
  } catch (_) {
    return true;
  }
}

function hydrateLocalSubmissionImages(node, inheritedPlatform = '', forceInlineBase64 = null) {
  if (!node || typeof node !== 'object') return node;
  if (node.remote || remoteContextDepth > 0) return node;
  const inlineBase64 = forceInlineBase64 !== null ? forceInlineBase64 : !isLoopbackApiEndpoint();
  const mapRef = ref => (inlineBase64 ? localImageFileToDataUrl(ref) : ref);
  const mapEntry = entry => {
    if (!inlineBase64) {
      if (entry && typeof entry === 'object' && !entry.path && typeof entry.imagePath === 'string' && entry.imagePath.trim()) {
        return { ...entry, path: entry.imagePath.trim() };
      }
      return entry;
    }
    return hydrateLocalImageEntry(entry);
  };
  const out = { ...node };
  const plat = String(out.platform || inheritedPlatform || '').trim().toLowerCase();
  const isMuses = plat === 'muses' || plat === 'muse';

  if (typeof out.imagePath === 'string' && out.imagePath.trim()) {
    const hydrated = mapRef(out.imagePath.trim());
    out.imagePath = hydrated;
    if (!out.image) out.image = hydrated;
    if (isMuses || !Array.isArray(out.images) || out.images.length === 0) {
      const existing = Array.isArray(out.images) ? out.images.map(mapEntry) : [];
      if (!existing.length) {
        out.images = [hydrated];
      } else {
        out.images = existing;
      }
    }
  }
  for (const k of ['image', 'firstImage', 'lastImage', 'startImage', 'stopImage', 'endImage', 'image1', 'image2', 'image3', 'image4']) {
    if (typeof out[k] === 'string' && out[k].trim()) {
      out[k] = mapRef(out[k]);
    }
  }
  if (Array.isArray(out.images)) {
    out.images = out.images.map(mapEntry);
  }
  if (Array.isArray(out.extraImages)) {
    out.extraImages = out.extraImages.map(mapEntry);
  }
  if (Array.isArray(out.videos)) {
    out.videos = out.videos.map(mapEntry);
  }
  if (typeof out.video === 'string' && out.video.trim()) {
    out.video = mapRef(out.video);
  }
  for (const arrKey of ['segments', 'items', 'products']) {
    if (Array.isArray(out[arrKey])) {
      out[arrKey] = out[arrKey].map(item => hydrateLocalSubmissionImages(item, plat, inlineBase64));
    }
  }
  if (Array.isArray(out.batches)) {
    out.batches = out.batches.map(b => hydrateLocalSubmissionImages(b, plat, inlineBase64));
  }
  if (out.batchTemplate && typeof out.batchTemplate === 'object') {
    out.batchTemplate = hydrateLocalSubmissionImages(out.batchTemplate, plat, inlineBase64);
  }
  return out;
}

function assertAndNormalizeSubmissionArgs(args) {
  if (!args || typeof args !== 'object') return args;
  const out = assertPlatformEnabledAndNormalizeBatchSpec(args);
  if (Array.isArray(out.batches)) {
    out.batches = out.batches.map(assertPlatformEnabledAndNormalizeBatchSpec);
  }
  if (out.batchTemplate && typeof out.batchTemplate === 'object') {
    out.batchTemplate = assertPlatformEnabledAndNormalizeBatchSpec(out.batchTemplate);
  }
  return out;
}

async function executeTool(name, args = {}) {
  if (!HIGGSFIELD_ENABLED) {
    const hasHfBatch = Array.isArray(args?.batches) && args.batches.some(b => String(b?.platform || '').toLowerCase() === 'higgsfield');
    const hasHfTpl = String(args?.batchTemplate?.platform || '').toLowerCase() === 'higgsfield';
    if (String(args?.platform || '').toLowerCase() === 'higgsfield' || hasHfBatch || hasHfTpl) {
      throw new Error('Higgsfield 已下架');
    }
  }
  switch (name) {
    case 'bam_get_status':
      return callApi('GET', '/api/v1/status');
    case 'bam_get_schema': {
      const sp = new URLSearchParams();
      if (args && args.platform) sp.set('platform', String(args.platform));
      const qs = sp.toString() ? `?${sp}` : '';
      return callApi('GET', `/api/v1/schema${qs}`);
    }
    case 'bam_list_accounts': {
      const params = [];
      if (args.platform) params.push(`platform=${encodeURIComponent(args.platform)}`);
      if (args.includeDisabled === true || args.includeDisabled === 'true' || args.includeDisabled === '1') {
        params.push('includeDisabled=true');
      }
      const qs = params.length ? `?${params.join('&')}` : '';
      return callApi('GET', `/api/v1/accounts${qs}`);
    }
    case 'bam_manage_accounts':
      return callApi('POST', '/api/v1/accounts/action', args, 95000);
    case 'bam_submit_tasks': {
      const normalized = hydrateLocalSubmissionImages(assertAndNormalizeSubmissionArgs(args));
      const hasTts = Boolean(
        normalized?.tts ||
        (Array.isArray(normalized?.items) && normalized.items.some(x => x?.tts)) ||
        (Array.isArray(normalized?.segments) && normalized.segments.some(x => x?.tts)) ||
        (Array.isArray(normalized?.batches) && normalized.batches.some(b => b?.tts || (Array.isArray(b?.items) && b.items.some(x => x?.tts)) || (Array.isArray(b?.segments) && b.segments.some(x => x?.tts))))
      );
      return callApi('POST', '/api/v1/batches', normalized, hasTts ? 360000 : 90000);
    }
    case 'bam_get_tasks': {
      const sp = new URLSearchParams();
      for (const k of ['batchId', 'taskIds', 'platform', 'status', 'limit', 'waitSeconds']) {
        if (args[k] !== undefined && args[k] !== null && args[k] !== '') sp.set(k, String(args[k]));
      }
      const q = sp.toString();
      const waitMs = Math.max(45000, ((Number(args.waitSeconds) || 0) + 20) * 1000);
      return callApi('GET', `/api/v1/tasks${q ? '?' + q : ''}`, null, waitMs);
    }
    case 'bam_manage_tasks':
      return callApi('POST', '/api/v1/tasks/action', args);
    case 'bam_create_long_task': {
      const normalized = assertAndNormalizeSubmissionArgs(args);
      const hasLtTts = Boolean(
        normalized?.tts ||
        normalized?.batchTemplate?.tts ||
        (Array.isArray(normalized?.batchTemplate?.items) && normalized.batchTemplate.items.some(x => x?.tts)) ||
        (Array.isArray(normalized?.batchTemplate?.segments) && normalized.batchTemplate.segments.some(x => x?.tts)) ||
        (Array.isArray(normalized?.segments) && normalized.segments.some(x => x?.tts)) ||
        (Array.isArray(normalized?.batches) && normalized.batches.some(b => b?.tts || (Array.isArray(b?.items) && b.items.some(x => x?.tts)) || (Array.isArray(b?.segments) && b.segments.some(x => x?.tts))))
      );
      const raw = await callApiRaw('POST', '/api/v1/long-tasks', normalized, hasLtTts ? 360000 : 90000);
      if (raw.status === 404) {
        return createFallbackLongTask(normalized);
      }
      if (raw.status >= 400 || (raw.data && raw.data.ok === false)) {
        throw new Error((raw.data && raw.data.error) || `API HTTP ${raw.status}`);
      }
      return raw.data;
    }
    case 'bam_get_long_tasks': {
      const sp = new URLSearchParams();
      for (const k of ['id', 'mode', 'status']) {
        if (args[k] !== undefined && args[k] !== null && args[k] !== '') sp.set(k, String(args[k]));
      }
      const q = sp.toString();
      const raw = await callApiRaw('GET', `/api/v1/long-tasks${q ? '?' + q : ''}`, null, 30000);
      const localItems = loadFallbackMissions().filter(it => {
        if (args.id && it.id !== args.id) return false;
        if (args.mode && it.mode !== args.mode) return false;
        if (args.status && args.status !== 'all' && it.status !== args.status) return false;
        return true;
      });
      if (raw.status === 404) {
        return { ok: true, fallbackGuardian: true, total: localItems.length, jobs: localItems, items: localItems };
      }
      if (raw.status >= 400 || (raw.data && raw.data.ok === false)) {
        throw new Error((raw.data && raw.data.error) || `API HTTP ${raw.status}`);
      }
      const baseList = raw.data.jobs || raw.data.items || [];
      const merged = [...baseList, ...localItems];
      return { ...raw.data, total: merged.length, jobs: merged, items: merged };
    }
    case 'bam_manage_long_task': {
      if (args.id && String(args.id).startsWith('lt_cli_')) {
        if (args.action === 'pause' || args.action === 'cancel') {
          const item = updateFallbackMission(args.id, m => ({ ...m, status: args.action === 'pause' ? 'paused' : 'cancelled', updatedAt: new Date().toISOString() }));
          return { ok: !!item, longTask: item };
        }
        if (args.action === 'resume') {
          const cur = updateFallbackMission(args.id, m => ({ ...m, status: 'running', updatedAt: new Date().toISOString() }));
          if (cur) spawnDetachedWatcher(cur.id, cur.maxRetries, cur.uploadToDrive);
          return { ok: !!cur, longTask: cur };
        }
        if (args.action === 'remove') {
          const next = loadFallbackMissions().filter(m => m.id !== args.id);
          saveFallbackMissions(next);
          return { ok: true };
        }
      }
      return callApi('POST', '/api/v1/long-tasks/action', args);
    }
    case 'bam_get_logs': {
      const qs = args.limit ? `?limit=${encodeURIComponent(args.limit)}` : '';
      return callApi('GET', `/api/v1/logs${qs}`);
    }
    case 'bam_synthesize_tts': {
      const reqArgs = { ...(args || {}) };
      const wantB64 = reqArgs.includeAudioBase64 === true;
      const explicitOut = typeof reqArgs.outputPath === 'string' ? reqArgs.outputPath.trim() : '';
      const res = await callApi('POST', '/api/v1/tts', reqArgs, 600000);
      if (res && typeof res === 'object' && res.ok) {
        const rawB64 = res.base64 || res.audioBase64 || (typeof res.dataUrl === 'string' ? res.dataUrl.replace(/^data:[^;]+;base64,/i, '') : '');
        if (rawB64 && (explicitOut || !res.localFile)) {
          const ext = /mpeg|mp3/i.test(String(res.mimeType || '')) ? '.mp3' : '.wav';
          const safeVoice = String(res.voice || reqArgs.voice || 'Kore').replace(/[^a-zA-Z0-9_-]/g, '_');
          const dest = explicitOut || path.join(os.homedir(), 'Downloads', 'FlowBrowser', 'GeminiTTS', `gemini_tts_${safeVoice}_${Date.now()}${ext}`);
          try {
            fs.mkdirSync(path.dirname(dest), { recursive: true });
            fs.writeFileSync(dest, Buffer.from(rawB64, 'base64'));
            res.outputPath = dest;
            if (!res.localFile) res.localFile = dest;
          } catch (_) {}
        }
        if (!wantB64 && (res.outputPath || res.localFile || res.audioUrl)) {
          delete res.base64;
          delete res.audioBase64;
          delete res.dataUrl;
          delete res.audioDataUrl;
        }
      }
      return res;
    }
    case 'bam_list_voices':
      return callApi('GET', '/api/v1/voice-lock/voices', null, 15000);
    case 'bam_elevenlabs_tts':
      return callApi('POST', '/api/v1/elevenlabs/tts', { includeAudioBase64: false, ...(args || {}) }, 300000);
    case 'bam_voice_lock': {
      const spec = { ...(args || {}) };
      const engine = String(spec.engine || 'elevenlabs').toLowerCase();
      if (engine !== 'elevenlabs') {
        throw new Error('仅支持 ElevenLabs 语音转换引擎 (engine: "elevenlabs")');
      }
      const singleSrc = spec.audio || spec.audioUrl || spec.audioDataUrl || spec.inputPath || '';
      const segs = Array.isArray(spec.segments) ? spec.segments.filter(Boolean) : [];
      if (!singleSrc && segs.length === 0 && (spec.text || (Array.isArray(spec.items) && spec.items.length > 0))) {
        return callApi('POST', '/api/v1/elevenlabs/tts', { includeAudioBase64: false, ...spec }, 180000);
      }
      const mimeByExt = p => {
        const ext = path.extname(String(p || '')).toLowerCase();
        if (ext === '.wav') return 'audio/wav';
        if (ext === '.ogg') return 'audio/ogg';
        if (ext === '.m4a') return 'audio/mp4';
        if (ext === '.flac') return 'audio/flac';
        if (ext === '.webm') return 'audio/webm';
        if (ext === '.mp4') return 'video/mp4';
        return 'audio/mpeg';
      };
      const isLocalSource = src => Boolean(src && !/^(https?:|gdrive:|data:)/i.test(String(src).trim()));
      const resolveAudioRef = src => {
        const s = String(src || '').trim();
        if (!s || !isLocalSource(s)) return s;
        if (!fs.existsSync(s)) throw new Error(`找不到输入音频/视频文件：${s}`);
        const buf = fs.readFileSync(s);
        return `data:${mimeByExt(s)};base64,${buf.toString('base64')}`;
      };
      const saveAudioDataUrl = (dataUrl, destPath) => {
        const m = /^data:[^;]+;base64,(.+)$/i.exec(String(dataUrl || '').trim());
        if (!m || !destPath) return '';
        const buf = Buffer.from(m[1], 'base64');
        fs.mkdirSync(path.dirname(destPath), { recursive: true });
        fs.writeFileSync(destPath, buf);
        return destPath;
      };
      const deriveOutPath = (src, explicitOut, outDir, idx) => {
        if (explicitOut) return explicitOut;
        if (!outDir && !isLocalSource(src)) return '';
        const dir = outDir || path.dirname(String(src));
        const base = isLocalSource(src)
          ? path.basename(String(src), path.extname(String(src)))
          : `voice_${idx + 1}`;
        return path.join(dir, `${base}_elevenlabs.mp3`);
      };
      if (segs.length > 0) {
        const items = [];
        for (let i = 0; i < segs.length; i++) {
          const seg = segs[i];
          const payload = { ...spec, engine: 'elevenlabs', audio: resolveAudioRef(seg) };
          delete payload.segments;
          delete payload.inputPath;
          const res = await callApi('POST', '/api/v1/voice-lock/sts', payload, 120000);
          const outFile = deriveOutPath(seg, '', spec.outputDir, i);
          const savedPath = (outFile && res?.audioDataUrl) ? saveAudioDataUrl(res.audioDataUrl, outFile) : '';
          items.push({ ...res, input: seg, ...(savedPath ? { outputPath: savedPath } : {}) });
        }
        return { ok: true, engine: 'elevenlabs', items };
      }
      if (!singleSrc) {
        throw new Error('请提供 inputPath / audio / segments，或传 text 走 ElevenLabs TTS');
      }
      const payload = { ...spec, engine: 'elevenlabs', audio: resolveAudioRef(singleSrc) };
      delete payload.inputPath;
      delete payload.segments;
      const res = await callApi('POST', '/api/v1/voice-lock/sts', payload, 120000);
      const outFile = (spec.outputPath || spec.inputPath || spec.outputDir)
        ? deriveOutPath(singleSrc, spec.outputPath, spec.outputDir, 0)
        : '';
      const savedPath = (outFile && res?.audioDataUrl) ? saveAudioDataUrl(res.audioDataUrl, outFile) : '';
      return { ...res, ...(savedPath ? { outputPath: savedPath } : {}) };
    }
    case 'bam_get_review_upload_url':
      return callApi('POST', '/api/v1/review/sign-upload', args || {}, 20000);
    case 'bam_get_review_revisions': {
      const q = new URLSearchParams();
      if (args?.revisionId) q.set('revisionId', String(args.revisionId));
      if (args?.batch) q.set('batch', String(args.batch));
      if (args?.limit) q.set('limit', String(args.limit));
      const qs = q.toString();
      return callApi('GET', `/api/v1/review/revisions${qs ? '?' + qs : ''}`, null, 20000);
    }
    case 'bam_list_team_groups': {
      const q = new URLSearchParams();
      if (args && (args.includeAllGroups === true || args.includeAllGroups === '1' || args.includeAllGroups === 'true')) {
        q.set('includeAllGroups', '1');
      }
      const qs = q.toString();
      return callApi('GET', `/api/v1/team/groups${qs ? '?' + qs : ''}`, null, 15000);
    }
    case 'bam_set_group_rules':
      return callApi('POST', '/api/v1/team/group-rules', args || {}, 20000);
    case 'bam_get_group_rules': {
      const q = new URLSearchParams();
      if (args?.groupId) q.set('groupId', String(args.groupId));
      if (args?.groupName) q.set('groupName', String(args.groupName));
      if (args?.accountId) q.set('accountId', String(args.accountId));
      const qs = q.toString();
      return callApi('GET', `/api/v1/team/group-rules${qs ? '?' + qs : ''}`, null, 15000);
    }
    case 'bam_dispatch_to_group': {
      const activeAgent = getActiveCallerAgent();
      const body = activeAgent && !args?.fromAgent ? { ...(args || {}), fromAgent: activeAgent } : (args || {});
      return callApi('POST', '/api/v1/team/dispatch', body, 25000);
    }
    case 'bam_talk_to_agent': {
      const activeAgent = getActiveCallerAgent();
      const body = activeAgent && !args?.fromAgent ? { ...(args || {}), fromAgent: activeAgent } : (args || {});
      return callApi('POST', '/api/v1/team/talk', body, 55000);
    }
    case 'bam_transfer_files':
      return callApi('POST', '/api/v1/assets/sign-transfer', args || {}, 20000);
    case 'bam_get_dispatch_status': {
      const q = new URLSearchParams();
      if (args?.dispatchId) q.set('dispatchId', String(args.dispatchId));
      if (args?.batch) q.set('batch', String(args.batch));
      if (args?.limit) q.set('limit', String(args.limit));
      const qs = q.toString();
      return callApi('GET', `/api/v1/team/dispatch${qs ? '?' + qs : ''}`, null, 15000);
    }
    case 'bam_report_revision_result':
      return callApi('POST', '/api/v1/team/receipt', args || {}, 20000);
    case 'bam_cleanup_review_items':
      if (String(args?.mode || '').toLowerCase() === 'all' && args?.confirm !== true) {
        return { ok: false, error: '清空全部审片条目必须显式传入 confirm: true' };
      }
      return callApi('POST', '/api/v1/review/cleanup', args || {}, 20000);
    default:
      throw new Error(`未知工具：${name}`);
  }
}

// ---- 本地无人值守长任务看护器 (watch) ----
async function runWatchSupervisor(opts = {}) {
  const intervalSec = Math.max(5, Number(opts.intervalSec) || 15);
  const maxRetries = opts.maxRetries !== undefined ? Math.max(0, Number(opts.maxRetries)) : 2;
  const timeoutMs = Math.max(60000, (Number(opts.timeoutMin) || 360) * 60000);
  const quiet = !!opts.quiet;
  const startedAt = Date.now();
  const retryMap = new Map(); // taskId -> count
  let totalRetried = 0;

  let watchBatchIds = opts.batchId ? [opts.batchId] : [];
  let watchTaskIds = opts.taskIds ? String(opts.taskIds).split(',').map(s => s.trim()).filter(Boolean) : [];
  let uploadDrive = !!opts.uploadDrive;

  if (opts.longTaskId && String(opts.longTaskId).startsWith('lt_cli_')) {
    const found = loadFallbackMissions().find(m => m.id === opts.longTaskId);
    if (!found) throw new Error(`未找到长任务: ${opts.longTaskId}`);
    watchBatchIds = found.watchBatchIds || [];
    watchTaskIds = found.watchTaskIds || [];
    if (found.uploadToDrive) uploadDrive = true;
  }

  while (Date.now() - startedAt < timeoutMs) {
    if (opts.longTaskId && String(opts.longTaskId).startsWith('lt_cli_')) {
      const latest = loadFallbackMissions().find(m => m.id === opts.longTaskId);
      if (!latest || latest.status === 'paused' || latest.status === 'cancelled') {
        return { ok: true, stopped: latest?.status || 'removed', longTaskId: opts.longTaskId };
      }
    } else if (opts.longTaskId) {
      const ltRes = await executeTool('bam_get_long_tasks', { id: opts.longTaskId });
      const lt = (ltRes.jobs || ltRes.items || [])[0];
      if (!lt) throw new Error(`未找到长任务: ${opts.longTaskId}`);
      if (['completed', 'failed', 'cancelled', 'paused'].includes(lt.status)) {
        return { ok: true, longTask: lt };
      }
      if (!quiet) {
        process.stderr.write(`[watch] 长任务 ${lt.name} (${lt.id}) 状态=${lt.status} 重试=${lt.autoRetriedCount || lt.retriedCount || 0}\n`);
      }
      await new Promise(r => setTimeout(r, intervalSec * 1000));
      continue;
    }

    // Collect watched tasks
    let tasks = [];
    if (watchBatchIds.length > 0) {
      for (const bid of watchBatchIds) {
        const res = await executeTool('bam_get_tasks', { batchId: bid, limit: 500 });
        tasks.push(...(res.tasks || []));
      }
    } else if (watchTaskIds.length > 0) {
      const res = await executeTool('bam_get_tasks', { taskIds: watchTaskIds.join(','), limit: 500 });
      tasks = res.tasks || [];
    } else {
      const res = await executeTool('bam_get_tasks', { limit: 500 });
      tasks = res.tasks || [];
    }

    // Deduplicate
    const byId = new Map();
    for (const t of tasks) if (t && t.id) byId.set(t.id, t);
    const list = [...byId.values()];

    let activeCount = 0;
    let doneCount = 0;
    let permFailedCount = 0;
    let drivePendingCount = 0;

    for (const t of list) {
      if (t.status === 'done' || t.status === 'completed') {
        doneCount++;
        if (uploadDrive && t.driveStatus !== 'uploaded') {
          drivePendingCount++;
          if (t.driveStatus !== 'uploading') {
            try { await executeTool('bam_manage_tasks', { action: 'uploadDrive', id: t.id }); } catch (_) {}
          }
        }
        continue;
      }
      if (t.status === 'cancelled') {
        permFailedCount++;
        continue;
      }
      if (t.status === 'failed' || t.status === 'error' || t.status === 'unknown') {
        const used = retryMap.get(t.id) || 0;
        const pureDl = isPureDownloadFailure(t);
        if (used < maxRetries && !isPolicyFailure(t) && (!t.clicked || pureDl)) {
          retryMap.set(t.id, used + 1);
          totalRetried++;
          activeCount++;
          try {
            if (pureDl) {
              await executeTool('bam_manage_tasks', { action: 'redownload', id: t.id });
            } else {
              await executeTool('bam_manage_tasks', { action: 'retry', id: t.id, force: false });
            }
            if (!quiet) {
              process.stderr.write(`[watch] 自动重试偶发失败任务 ${t.id} (${used + 1}/${maxRetries})\n`);
            }
          } catch (_) {}
        } else {
          permFailedCount++;
        }
        continue;
      }
      activeCount++;
    }

    const deliverables = summarizeDeliverables(list);
    if (opts.longTaskId && String(opts.longTaskId).startsWith('lt_cli_')) {
      updateFallbackMission(opts.longTaskId, m => ({
        ...m,
        retriedCount: totalRetried,
        progress: { total: list.length, done: doneCount, active: activeCount, failed: permFailedCount, drivePending: drivePendingCount },
        deliverables,
        updatedAt: new Date().toISOString()
      }));
    }

    if (!quiet) {
      process.stderr.write(`[watch] 总计=${list.length} 完成=${doneCount} 运行/排队=${activeCount} 失败=${permFailedCount} 待传网盘=${drivePendingCount} 已自动重试=${totalRetried}\n`);
    }

    if (list.length > 0 && activeCount === 0 && drivePendingCount === 0) {
      const finalStatus = permFailedCount > 0 && doneCount === 0 ? 'failed' : 'completed';
      if (opts.longTaskId && String(opts.longTaskId).startsWith('lt_cli_')) {
        updateFallbackMission(opts.longTaskId, m => ({
          ...m,
          status: finalStatus,
          retriedCount: totalRetried,
          completedAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          deliverables
        }));
      }
      return {
        ok: true,
        status: finalStatus,
        summary: {
          total: list.length,
          done: doneCount,
          failed: permFailedCount,
          retriedCount: totalRetried
        },
        deliverables
      };
    }

    if (list.length === 0 && !opts.batchId && !opts.longTaskId) {
      return { ok: true, status: 'idle', summary: { total: 0, done: 0, failed: 0, retriedCount: 0 }, deliverables: [] };
    }

    await new Promise(r => setTimeout(r, intervalSec * 1000));
  }

  throw new Error('长任务看护超过最大等待时长');
}

// ---- 远程零信任沙盒守卫（严禁远程控制通道读取任何本机磁盘文件、访问局域网或暴露本机路径） ----
function isPrivateOrLocalHostname(hostname) {
  const h = String(hostname || '').trim().toLowerCase().replace(/^\[|\]$/g, '').replace(/\.+$/, '');
  if (!h) return true;
  if (
    h === 'localhost'
    || h.endsWith('.localhost')
    || h.endsWith('.local')
    || h.endsWith('.internal')
    || h.endsWith('.lan')
    || h.endsWith('.home')
    || h.endsWith('.corp')
    || h.endsWith('.localdomain')
  ) return true;
  if (/^\d+$/.test(h) || /^0x[0-9a-f]+$/i.test(h)) return true;
  if (
    h === '::'
    || h === '::1'
    || /^(?:0+:){7}0+$/.test(h)
    || h === '0:0:0:0:0:0:0:1'
    || /^::ffff:/i.test(h)
    || /^(?:[0:]+:)?ffff:/i.test(h)
    || /^f[cd][0-9a-f]{0,2}:/i.test(h)
    || /^fe[89ab][0-9a-f]:/i.test(h)
  ) return true;
  const parts4 = h.split('.');
  if (parts4.length === 4 && parts4.every(p => /^(?:0[0-7]*|0x[0-9a-f]+|\d+)$/i.test(p))) {
    const nums = parts4.map(p => (/^0x/i.test(p) ? parseInt(p, 16) : /^0\d+$/.test(p) ? parseInt(p, 8) : parseInt(p, 10)));
    if (nums.some(n => !Number.isFinite(n) || n < 0 || n > 255)) return true;
    const [a, b] = nums;
    if (a === 0 || a === 10 || a === 127 || (a === 169 && b === 254)) return true;
    if (a === 192 && b === 168) return true;
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 100 && b >= 64 && b <= 127) return true;
    if (a === 198 && (b === 18 || b === 19)) return true;
    if (a >= 224) return true;
  }
  return false;
}

function assertRemoteMediaSafe(ref, label = 'media') {
  if (ref == null || ref === '') return;
  const src = typeof ref === 'string' ? ref.trim() : String(ref?.path || ref?.url || ref?.data || '').trim();
  if (!src) return;
  if (/^data:(image|audio)\//i.test(src)) return;
  if (/^gdrive:\/\/[A-Za-z0-9_-]{10,}$/i.test(src)) return;
  if (/^https:\/\//i.test(src)) {
    let u;
    try { u = new URL(src); } catch (_) { throw new Error(`远程素材 URL 格式无效 (${label})`); }
    if (isPrivateOrLocalHostname(u.hostname)) {
      throw new Error(`安全拦截：远程模式严禁访问内网或本机地址 (${u.hostname})`);
    }
    return;
  }
  throw new Error(`安全拦截：远程控制模式严禁读取本机磁盘文件路径 (${label})，请仅传入公网 HTTPS 链接或 Google Drive 分享链接`);
}

function assertRemoteMediaFieldsSafe(node, prefix = '') {
  if (!node || typeof node !== 'object') return;
  const p = prefix ? `${prefix}.` : '';
  for (const k of ['audio', 'image', 'imagePath', 'firstImage', 'lastImage', 'startImage', 'stopImage', 'endImage', 'image1', 'image2', 'image3', 'image4']) {
    if (node[k] !== undefined) assertRemoteMediaSafe(node[k], `${p}${k}`);
  }
  if (Array.isArray(node.images)) node.images.forEach((x, i) => assertRemoteMediaSafe(x, `${p}images[${i}]`));
  if (Array.isArray(node.extraImages)) node.extraImages.forEach((x, i) => assertRemoteMediaSafe(x, `${p}extraImages[${i}]`));
  if (Array.isArray(node.audios)) node.audios.forEach((x, i) => assertRemoteMediaSafe(x, `${p}audios[${i}]`));
}

function assertRemotePayloadSafe(body) {
  if (!body || typeof body !== 'object') return;
  if (typeof body.driveFolder === 'string' && (/[\x00-\x1f]/.test(body.driveFolder) || /(?:^|[\\/])\.\.(?:[\\/]|$)/.test(body.driveFolder))) {
    throw new Error('安全拦截：driveFolder 路径包含非法越界字符');
  }
  assertRemoteMediaFieldsSafe(body, '');
  for (const arrKey of ['segments', 'items', 'products']) {
    if (Array.isArray(body[arrKey])) {
      body[arrKey].forEach((s, idx) => {
        if (!s || typeof s !== 'object') return;
        assertRemoteMediaFieldsSafe(s, `${arrKey}[${idx}]`);
        if (Array.isArray(s.segments)) {
          s.segments.forEach((sub, j) => assertRemoteMediaFieldsSafe(sub, `${arrKey}[${idx}].segments[${j}]`));
        }
      });
    }
  }
  if (Array.isArray(body.batches)) body.batches.forEach(b => assertRemotePayloadSafe(b));
  if (body.batchTemplate && typeof body.batchTemplate === 'object') assertRemotePayloadSafe(body.batchTemplate);
}

const RAW_VK_KEY_FIELDS = new Set(['groq_keys', 'gladia_keys', 'deepgram_keys', 'gemini_keys', 'gemini_tts_keys', 'elevenlabs_keys']);

function redactRemoteResponse(val) {
  if (!val || typeof val !== 'object') return val;
  if (Array.isArray(val)) return val.map(redactRemoteResponse);
  const out = {};
  for (const [k, v] of Object.entries(val)) {
    if (k === 'downloadDir') out[k] = '[仅本机可见]';
    else if (k === 'localFile' || k === 'relativeFile' || k === 'file' || k === 'filePath' || k === 'localMirrorDir' || k === 'mcpScriptPath') out[k] = '';
    else if (RAW_VK_KEY_FIELDS.has(k) && Array.isArray(v)) out[k] = v.map(x => (String(x).length > 8 ? `${String(x).slice(0, 4)}••••${String(x).slice(-4)}` : '••••'));
    else out[k] = redactRemoteResponse(v);
  }
  return out;
}

// ---- 远程 MCP 云端桥接守护进程 (cloud-bridge)：无需重启浏览器即可接入远程 AI 客户端 ----
async function dispatchBridgeRequestToLocal(reqItem, defaultDeliveryMode = 'cloud') {
  const method = String(reqItem.method || 'GET').toUpperCase();
  const routePath = String(reqItem.path || '/api/v1/status');
  const query = reqItem.query || {};
  const body = reqItem.body && typeof reqItem.body === 'object' ? { ...reqItem.body } : {};

  const allowedRoutes = new Set([
    '/api/v1/status',
    '/api/v1/schema',
    '/api/v1/accounts',
    '/api/v1/accounts/action',
    '/api/v1/batches',
    '/api/v1/tasks',
    '/api/v1/tasks/action',
    '/api/v1/long-tasks',
    '/api/v1/long-tasks/action',
    '/api/v1/logs',
    '/api/v1/tts',
    '/api/v1/team/groups',
    '/api/v1/team/group-rules',
    '/api/v1/team/dispatch',
    '/api/v1/team/receipt',
    '/api/v1/team/talk',
    '/api/v1/assets/sign-transfer'
  ]);
  if (!allowedRoutes.has(routePath) && !/^\/api\/v1\/batches\/[^/]+$/.test(routePath)) {
    throw new Error('安全拦截：远程通道严禁访问或修改本机配置接口');
  }

  if (method === 'POST' && ['/api/v1/batches', '/api/v1/tasks', '/api/v1/long-tasks'].includes(routePath)) {
    assertRemotePayloadSafe(body);
  }
  if (method === 'POST' && ['/api/v1/team/talk', '/api/v1/team/dispatch'].includes(routePath)) {
    if (Array.isArray(body.fileUrls)) {
      body.fileUrls.forEach((x, i) => assertRemoteMediaSafe(x, `fileUrls[${i}]`));
    }
    if (Array.isArray(body.items)) {
      body.items.forEach((it, idx) => {
        if (it && Array.isArray(it.fileUrls)) {
          it.fileUrls.forEach((x, j) => assertRemoteMediaSafe(x, `items[${idx}].fileUrls[${j}]`));
        }
      });
    }
  }

  if (method === 'POST' && routePath === '/api/v1/batches') {
    const normalizedBody = assertAndNormalizeSubmissionArgs(body);
    Object.assign(body, normalizedBody);
    if (!body.deliveryMode) body.deliveryMode = defaultDeliveryMode;
    if (body.uploadToDrive === undefined && (body.deliveryMode === 'cloud' || body.deliveryMode === 'both')) {
      body.uploadToDrive = true;
    }
  }
  if (method === 'POST' && routePath === '/api/v1/long-tasks') {
    if (!body.deliveryMode) body.deliveryMode = defaultDeliveryMode;
    if (body.uploadToDrive === undefined) body.uploadToDrive = true;
    body.remote = true;
    return redactRemoteResponse(await withRemoteContext(() => executeTool('bam_create_long_task', body)));
  }
  if (method === 'GET' && routePath === '/api/v1/long-tasks') {
    return redactRemoteResponse(await withRemoteContext(() => executeTool('bam_get_long_tasks', query)));
  }
  if (method === 'POST' && routePath === '/api/v1/long-tasks/action') {
    return redactRemoteResponse(await withRemoteContext(() => executeTool('bam_manage_long_task', body)));
  }

  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(query)) {
    if (v !== undefined && v !== null && v !== '') qs.set(k, String(v));
  }
  const rawHeaderAgent = String(reqItem.headers?.['x-bam-agent'] || '').trim();
  let decodedHeaderAgent = rawHeaderAgent;
  if (rawHeaderAgent) {
    try { decodedHeaderAgent = decodeURIComponent(rawHeaderAgent); } catch (_) {}
  }
  const callerAgent = String(decodedHeaderAgent || query.agent || body.fromAgent || '').trim();
  const fullRoute = qs.toString() ? `${routePath}?${qs.toString()}` : routePath;
  const raw = await withRemoteContext(() => withCallerAgent(callerAgent, () => callApiRaw(method, fullRoute, method === 'POST' ? body : null, 85000)));
  return redactRemoteResponse(raw.data);
}

async function runCloudBridge(opts = {}) {
  const saved = readLocalJson(MUSE_CLI_CONFIG_FILE, {});
  const workerUrl = String(opts.workerUrl || process.env.BAM_MUSE_WORKER_URL || saved.workerUrl || '').trim().replace(/\/+$/, '');
  const bridgeSecret = String(opts.bridgeSecret || process.env.BAM_MUSE_BRIDGE_SECRET || saved.bridgeSecret || '').trim();
  const defaultDeliveryMode = opts.deliveryMode || saved.defaultDeliveryMode || 'cloud';

  if (!workerUrl || !bridgeSecret) {
    throw new Error('缺少远程 MCP 云网关地址或 BRIDGE_SECRET。用法: node tools/bam-mcp-server.cjs cloud-bridge --worker https://xxx.workers.dev --secret brg_xxx');
  }

  writeLocalJson(MUSE_CLI_CONFIG_FILE, {
    ...saved,
    workerUrl,
    bridgeSecret,
    defaultDeliveryMode,
    updatedAt: new Date().toISOString()
  });

  process.stderr.write(`[cloud-bridge] 已启动远程 MCP 云端长轮询桥接 -> ${workerUrl} (默认交付=${defaultDeliveryMode})\n`);
  let backoffMs = 1500;
  let lastSnapAt = 0;
  let cachedSnap = null;

  while (true) {
    try {
      if (Date.now() - lastSnapAt > 20000) {
        try {
          cachedSnap = await callApi('GET', '/api/v1/status', null, 8000);
          lastSnapAt = Date.now();
        } catch (_) {}
      }

      const pollRes = await requestJsonUrl(`${workerUrl}/bridge/poll`, bridgeSecret, 'POST', {
        waitMs: 22000,
        client: 'bam-mcp-cli-bridge/1.4.2',
        snapshot: cachedSnap
      }, 32000);

      if (pollRes.status === 401 || pollRes.status === 403) {
        throw new Error(`Muse Worker 鉴权失败 (HTTP ${pollRes.status})，请检查 BRIDGE_SECRET 是否一致`);
      }

      if (pollRes.status === 200 && pollRes.data && Array.isArray(pollRes.data.requests)) {
        backoffMs = 1500;
        for (const reqItem of pollRes.data.requests) {
          void (async () => {
            let replyData;
            let replyStatus = 200;
            try {
              replyData = await dispatchBridgeRequestToLocal(reqItem, defaultDeliveryMode);
            } catch (err) {
              replyStatus = 500;
              replyData = { ok: false, error: String(err && err.message || err) };
            }
            try {
              await requestJsonUrl(`${workerUrl}/bridge/reply`, bridgeSecret, 'POST', {
                id: reqItem.id,
                status: replyStatus,
                data: replyData
              }, 15000);
            } catch (_) {}
          })();
        }
      } else {
        await new Promise(r => setTimeout(r, 1500));
      }
    } catch (err) {
      const msg = String(err && err.message || err);
      if (/鉴权失败/.test(msg)) throw err;
      process.stderr.write(`[cloud-bridge] 连接重试 (${backoffMs}ms): ${msg}\n`);
      await new Promise(r => setTimeout(r, backoffMs));
      backoffMs = Math.min(15000, Math.round(backoffMs * 1.6));
    }
  }
}

// ---- 免注册免登录 Muse 直连模式 (quick-tunnel: 本地 Streamable HTTP MCP 127.0.0.1:19775 + cloudflared TryCloudflare 隧道) ----
function safeTimingEqStr(a, b) {
  const sa = Buffer.from(String(a || ''), 'utf8');
  const sb = Buffer.from(String(b || ''), 'utf8');
  if (!sa.length || sa.length !== sb.length) return false;
  return crypto.timingSafeEqual(sa, sb);
}

function loadOrCreateMuseToken() {
  const saved = readLocalJson(MUSE_CLI_CONFIG_FILE, {});
  if (saved && saved.museToken) return saved.museToken;
  const workerDir = path.join(__dirname, 'mcp-worker');
  const legacySec = readLocalJson(path.join(workerDir, '.mcp-secrets.local.json'), {});
  const museSec = readLocalJson(path.join(workerDir, '.muse-secrets.local.json'), {});
  const workerSecrets = (legacySec && legacySec.MUSE_API_TOKEN) ? legacySec : museSec;
  const tok = workerSecrets.MUSE_API_TOKEN || ('muse_' + crypto.randomBytes(24).toString('hex'));
  const brg = workerSecrets.BRIDGE_SECRET || ('brg_' + crypto.randomBytes(24).toString('hex'));
  writeLocalJson(MUSE_CLI_CONFIG_FILE, {
    ...saved,
    museToken: tok,
    bridgeSecret: saved.bridgeSecret || brg,
    defaultDeliveryMode: saved.defaultDeliveryMode || 'cloud',
    updatedAt: new Date().toISOString()
  });
  return tok;
}

function signLocalJwt(secret, payload) {
  const body = Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
  const sig = crypto.createHmac('sha256', secret).update(body).digest('hex');
  return `fbq.${body}.${sig}`;
}

function verifyLocalJwt(secret, token) {
  if (!token || !String(token).startsWith('fbq.')) return null;
  const parts = String(token).split('.');
  if (parts.length !== 3) return null;
  const expected = crypto.createHmac('sha256', secret).update(parts[1]).digest('hex');
  if (!safeTimingEqStr(expected, parts[2])) return null;
  try {
    const data = JSON.parse(Buffer.from(parts[1], 'base64url').toString('utf8'));
    if (data.exp && Date.now() > data.exp) return null;
    return data;
  } catch (_) {
    return null;
  }
}

const WORKBENCH_MCP_INSTRUCTIONS = [
  '## 4. 控制台生片队列 vs 审片台与团队分组协作契约（v5.6 零配置自动遵循）',
  '1. **控制台生片队列（花点数生成视频/图）**：调用 `bam_submit_tasks` 或 `bam_create_long_task`（支持可选 `autoSendToReview: true` 生成后自动入审片台 `raw` 未剪辑生片）。提交 Colab / RunningHub 的 H3 任务（`multi` 多参考 / `mv` 数字人）时，H3 生成词优化（`opt: true`）默认已自动开启，无需询问是否开启优化，除非用户明确要求原样锁定提示词不优化才传 `opt: false`。',
  '2. **审片台发交付物（双地址同体）**：调用 `bam_get_review_upload_url`（必填 `batch`、`slot`、`originAccountId`；支持 `stageType: "raw"|"final"` 默认 `"final"`、可选 `consoleTaskId`、`localPath`、`platform`，唯一主键 `slotKey = batch::slot::stageType` 双地址同体）获取签名上传链接并上传产物，审片台将自动叠放版本并绑定原制作账号血缘。',
  '3. **读修改单与回传真实参数（<10ms 异步秒返零超时）**：调用 `bam_get_review_revisions` 读取四维标注坐标与双联对照图；修改或派单完成后**必须**调用 `bam_report_revision_result` 回传真实结构化参数（`revisionId`、`status`、`delivery`、`items`、`summary`），回执接口已升级为 `<10ms` 异步秒返零超时（同步完结审片台与组长派单回执，组长空闲第 0ms 自动合并直推），严禁只回口头文字。',
  '4. **团队分组隔离、0ms 全并发与跨组直派**：调用 `bam_list_team_groups` 默认仅返回团队工作组（自动剔除非团队账号池防截断），**仅当顶层返回了 `myIdentity` / `_self`（及 `myGroup`）时才代表本容器与本组身份；若未返回 `myIdentity` / `_self` 则说明尚未绑定容器身份，严禁拿 `groups[0]` 冒充本组**！跨组借调时查看 `otherTeamGroups`；`bam_dispatch_to_group` 不填 `targetGroup` 默认严格派给本组，跨组直派（方式 A）显式传 `targetGroup="Muse 3组"` 或跨组 `targets`/`items` 即可 0ms 全并发直派（`<1.5s` 秒返 `dispatches`），回执自动汇总回原发起组长；组长↔组员实时对话用 `bam_talk_to_agent`（0轮询同步拿回复），跨账号传图片/音频/视频用 `bam_transfer_files`（免绕道慢速网盘），规则与状态查询用 `bam_get_group_rules` / `bam_set_group_rules` / `bam_get_dispatch_status`。',
  '5. **清理审片台条目**：调用 `bam_cleanup_review_items`（支持 `approved`/`batch`/`slots`/`older_than`/`all` 及可选 `stageType: "raw"|"final"`，仅清审片台数据，绝不碰控制台任务与安装包）。'
].join('\n');

const TEAM_REALTIME_MCP_INSTRUCTIONS = [
  '### 团队实时对话、0ms 全并发派单与高速传文件契约',
  '- 组长↔组员实时对话用 `bam_talk_to_agent`（0轮询同步拿回复），直接传 `target`（如 `"组长"` / `"1组 1号"`）与 `message`（可附 `fileUrls`）即可一步直推对方对话流并原路拿回回答。',
  '- `bam_list_team_groups` 默认仅返回团队工作组（自动剔除非团队账号池防截断），仅当顶层返回了 `myIdentity` / `_self`（及 `myGroup`）时才代表本容器与本组身份（若未绑定身份无 `_self`，严禁拿 `groups[0]` 冒充本组），跨组借调时查看 `otherTeamGroups`。',
  '- `bam_dispatch_to_group` 不填 `targetGroup` 默认严格派给本组；跨组直派（方式 A）显式传 `targetGroup="Muse 3组"` 或跨组 `targets` / `items` 即可 0ms 全并发直派，`<1.5s` 返回全部 `dispatches` 且回执自动汇总回原发起组长。',
  '- 跨账号传图片/音频/视频用 `bam_transfer_files`（免绕道慢速网盘），批量签发火云 R2 直传与高速共享 `downloadUrl`（支持 `sha256` 秒传与 `consoleTaskId` 零拷贝共享）。',
  '- 回执接口 `bam_report_revision_result` 已升级 `<10ms` 异步秒返零超时，提交后立即返回并同步完结审片台与组长派单回执，系统将在组长空闲第 0ms 自动合并直推组长。'
].join('\n');

const MUSE_INSTRUCTIONS = [
  '# 火狐多账户管理 · 全自动控制指南',
  '',
  '你已连接用户电脑上的「火狐多账户管理」多账户 AI 视频生产系统。无需用户解释软件用法，请直接按以下规程自动操作：',
  '',
  '1. 平台接口选择（注意 Flow 视频与生图接口严格分离）：',
  '   - platform="flow"（Google Flow 仅视频）：模型 Omni 1.2 Flash（默认，0~4图）/ Veo 3.1 - Lite（0~3图）；支持 0 图纯文生视频、首尾帧(footage="帧")与多参考图(footage="素材")、duration("3秒"~"15秒")、aspect("9:16"|"16:9")、resolution("720p"|"360p")。',
  '   - platform="nanobanana"（Google Flow 仅生图 / Nano Banana，与 flow 共用 Google 账号池但队列独立）：模型 Nano Banana 3（默认，取代原 Pro）/ Nano Banana 2.1 / Nano Banana 2 Lite；支持 0~4 张参考图、copies(1~4)、resolution("720"|"2k")、aspect("16:9"|"4:3"|"1:1"|"3:4"|"9:16")，不使用 footage/duration。',
  '   - platform="colab"（Colab H3 工作流）：module="mv" 为 H3 数字人口播对口型（无段数上限，可传完整 audio 自动切分或传 tts:{enabled:true,script,voice}），module="multi" 为 1~9 张参考图生视频。',
  '   - platform="gpt"（ChatGPT）：单次固定 1 张、自动新开对话，支持 0~10 张参考图与 6 种画面比例（自动/1:1/2:3/3:2/9:16/16:9）。',
  ...(DREAMINA_ENABLED ? [
    '   - platform="dreamina"（Dreamina 纯积分模式 · 双模型）：支持 model="seedance_26_flash"（Seedance 2.6 Flash，默认，duration 4~30 整数秒，resolution 720p/1080p，0~10 图，提示词 ≤15000 字）与 model="seedance_20_fast"（Seedance 2.0 Fast，duration 4~15 整数秒，resolution 480p/720p/1080p/2k/4k，0~9 图，提示词 ≤5000 字）；支持 9:16/16:9/1:1/4:3/3:4/21:9（默认 9:16）、copies(1~5)、0~1 个参考音频或内置 Gemini TTS；账号操作支持 check/markLoggedIn/enable/disable/setConcurrency(1~5)/reset。'
  ] : []),
  ...(HIGGSFIELD_ENABLED ? [
    '   - platform="higgsfield"（Higgsfield · Happy Wan）：当前仅开放 model="happy_wan"，每号 1 次免费（720p/480p，2~45s）用完自动标 exhausted 退出轮询；支持 references（0~10 张图 ≤30MB + 0~1 个 MP3/WAV 音频 2~45s ≤15MB 或内置 tts）与 keyframes（1~2 张首尾帧），opt: true 默认开启自动转换 <<<image_N>>> / <<<audio_1>>>。'
  ] : []),
  '   - platform="muses"（Muses 网页批量视频池）：读取侧边栏「Muses」分组容器按序正常轮询，共用主设置全局同时运行数，不做自动登录与生成词优化；支持 duration 4~30 整数秒（默认 10 秒）、aspect="9:16"|"16:9"（默认 9:16）、0~8 张参考图，自动审批「Muse 存储的批准请求」直出 48h 免 Cookie https://muse.ai/files/... 下载直链，支持 deliveryMode="local"|"cloud"|"both"。',
  '   - 语音转换模块（纯 ElevenLabs MCP 接口）：调 bam_list_voices 查 ElevenLabs Key 池额度与可用音色；调 bam_manage_accounts(platform="elevenlabs") 管理 Key；调 bam_voice_lock({ inputPath|audio|segments, voice?, model_id?, ... }) 执行转换，参数自由透传。',
  '2. 标准流程：先调 bam_get_status 检查可用账号、colab.activeSessions 与 googleDrive.configured（Colab 提交任务后会自动开机启动已启用账号，单号异常自动切健康号，全部报错才人工接管）-> 单批调 bam_submit_tasks，多段批量优先调 bam_create_long_task(mode="mission", maxRetries=2) 自动重试偶发失败 -> 调 bam_get_tasks(waitSeconds=15) 获取 driveViewUrl / cloudVideoUrl。',
  '3. 远程沙盒与「远程 MCP + 云端接力 + Google网盘」零本机下载铁律：远程连接严禁传 C:\\ 等本机磁盘路径，图片/音频仅传 https:// 公网直链、Google Drive 分享链接(或 gdrive://<id>)或 data: Base64；默认启用 deliveryMode="cloud" 云端零往返直传（同时生成 Cloudflare 云直链 cloudVideoUrl 与 Google 网盘 driveViewUrl）。拿到 cloudVideoUrl 后，请主动在 Muse 云端工作区用 curl -fsSL 将 MP4 成片永久归档存入 Muse 的 100G 存储空间（如 videos/<批次名>/<文件名>.mp4），并把 Muse 文件与网盘链接一并交付给用户。',
  '4. H3 生成词优化 (opt: true) 默认开启与 Gemini 429 容错规程：',
  '   - 远程或本机控制提交 H3（Colab / RunningHub 的 multi 与 mv）时，生成词优化默认已自动打开 (opt: true，不传 opt 亦默认开启)，且 Colab 与 RunningHub 工作流底层均已内置方案 B 色彩矫正节点。AI 请直接保持 opt: true 提交，不要反问用户是否开启生成词优化；仅当用户明确要求“原样不优化”时才传 opt: false（Flow/ChatGPT/Inf 无此项）。',
  '   - 事前：若 bam_get_status 返回 geminiOptimizer.readyKeys === 0，远程 AI 可直接自行按 H3 规范扩写完整生成词后传 opt: false 零依赖直跑。',
  '   - 事中：若任务因 Gemini 限流重试 3 轮耗尽返回 errorCategory === "gemini_quota_exhausted"（0 算力损耗），远程 AI 直接按 H3 规范自行扩写生成词，调用 bam_manage_tasks({ action: "setPrompt", id, prompt: "扩写后完整词", opt: false, retry: true }) 秒级接管出片！',
  '',
  WORKBENCH_MCP_INSTRUCTIONS
].join('\n');

const MCP_RESOURCES = [
  {
    uri: 'flowbrowser://guide/manual',
    name: '火狐多账户管理 全自动导演与操作手册',
    description: `Flow / Nano Banana / ChatGPT / Colab H3 / RunningHub${DREAMINA_ENABLED ? ' / Dreamina Seedance 2.0 Fast' : ''}${HIGGSFIELD_ENABLED ? ' / Higgsfield Happy Wan' : ''} / Muses 网页批量视频池 平台选择、远程素材规范、长任务看护与云端交付完整说明。`,
    mimeType: 'text/markdown'
  },
  {
    uri: 'flowbrowser://guide/h3-prompt-skill',
    name: 'Colab H3 镜头与微表情导演生成词规范',
    description: 'MiniMax H3 多参考与数字人口播 6 段式物理冲击力与微表情生成词公式。',
    mimeType: 'text/markdown'
  }
];

const MCP_PROMPTS = [
  {
    name: 'flowbrowser-usage-guide',
    description: '获取「火狐多账户管理」的完整 AI 操作手册与参数规范'
  }
];

async function fetchLiveAiDocsSafe() {
  try {
    const d = await callApi('GET', '/api/v1/ai-docs', null, 3000);
    if (d && d.ok && d.manual) return d;
  } catch (_) {}
  return null;
}

function buildMcpInstructions(liveDocs) {
  const baseInstr = (liveDocs && liveDocs.manual) || MUSE_INSTRUCTIONS;
  let instructions = baseInstr.includes('bam_get_review_upload_url') ? baseInstr : `${baseInstr}\n\n${WORKBENCH_MCP_INSTRUCTIONS}`;
  if (!instructions.includes('bam_talk_to_agent') || !instructions.includes('bam_transfer_files') || !instructions.includes('<10ms')) {
    instructions = `${instructions}\n\n${TEAM_REALTIME_MCP_INSTRUCTIONS}`;
  }
  const activeAgent = getActiveCallerAgent();
  if (activeAgent) {
    instructions = `${instructions}\n\n当前 MCP 连接身份：${activeAgent}（发起 bam_talk_to_agent / bam_dispatch_to_group 时自动携带身份）。`;
  }
  return instructions;
}

async function handleHttpMcpJsonRpc(msg, defaultDeliveryMode) {
  if (!msg || typeof msg !== 'object') {
    return { jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request' } };
  }
  const { id, method, params } = msg;
  if (id === undefined || id === null) return null;
  try {
    if (method === 'initialize') {
      const clientVer = (params && params.protocolVersion) || '2025-03-26';
      const supported = ['2024-11-05', '2025-03-26', '2025-06-18'];
      const liveDocs = await fetchLiveAiDocsSafe();
      const instructions = buildMcpInstructions(liveDocs);
      return {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: supported.includes(clientVer) ? clientVer : '2025-03-26',
          capabilities: {
            tools: { listChanged: true },
            resources: { listChanged: true },
            prompts: { listChanged: true }
          },
          serverInfo: { name: 'huohu-quick-mcp', version: '1.9.4' },
          instructions
        }
      };
    }
    if (method === 'ping') return { jsonrpc: '2.0', id, result: {} };
    if (method === 'tools/list') return { jsonrpc: '2.0', id, result: { tools: TOOLS } };
    if (method === 'resources/list') return { jsonrpc: '2.0', id, result: { resources: MCP_RESOURCES } };
    if (method === 'resources/read') {
      const uri = (params && params.uri) || 'flowbrowser://guide/manual';
      const liveDocs = await fetchLiveAiDocsSafe();
      const text = uri === 'flowbrowser://guide/h3-prompt-skill'
        ? ((liveDocs && liveDocs.h3SkillGuide) || MUSE_INSTRUCTIONS)
        : ((liveDocs && liveDocs.manual) || MUSE_INSTRUCTIONS);
      return {
        jsonrpc: '2.0',
        id,
        result: { contents: [{ uri, mimeType: 'text/markdown', text }] }
      };
    }
    if (method === 'prompts/list') return { jsonrpc: '2.0', id, result: { prompts: MCP_PROMPTS } };
    if (method === 'prompts/get') {
      const liveDocs = await fetchLiveAiDocsSafe();
      return {
        jsonrpc: '2.0',
        id,
        result: {
          description: '火狐多账户管理 多账户视频生成系统全自动操作指南',
          messages: [{ role: 'user', content: { type: 'text', text: (liveDocs && liveDocs.manual) || MUSE_INSTRUCTIONS } }]
        }
      };
    }
    if (method === 'tools/call') {
      const toolName = params && params.name;
      const toolArgs = { ...((params && params.arguments) || {}) };
      try {
        if (toolName === 'bam_manage_accounts' && toolArgs.action === 'login') {
          throw new Error('安全拦截：远程通道禁止触发本机容器交互式自动登录');
        }
        if (toolName === 'bam_create_long_task' && toolArgs.routineOp === 'loginCheck') {
          throw new Error('安全拦截：远程通道禁止创建 loginCheck 本机巡检任务');
        }
        if (toolName === 'bam_manage_long_task' && ['saveConfig', 'setAutoHeal', 'loginCheck'].includes(toolArgs.action)) {
          throw new Error('安全拦截：远程通道禁止修改本机全局看护配置');
        }
        if ((toolName === 'bam_talk_to_agent' || toolName === 'bam_dispatch_to_group')) {
          if (Array.isArray(toolArgs.fileUrls)) {
            toolArgs.fileUrls.forEach((x, i) => assertRemoteMediaSafe(x, `fileUrls[${i}]`));
          }
          if (Array.isArray(toolArgs.items)) {
            toolArgs.items.forEach((it, idx) => {
              if (it && Array.isArray(it.fileUrls)) {
                it.fileUrls.forEach((x, j) => assertRemoteMediaSafe(x, `items[${idx}].fileUrls[${j}]`));
              }
            });
          }
        }
        if (toolName === 'bam_submit_tasks' || toolName === 'bam_create_long_task') {
          assertRemotePayloadSafe(toolArgs);
          toolArgs.remote = true;
          if (!toolArgs.deliveryMode) toolArgs.deliveryMode = defaultDeliveryMode || 'cloud';
          if (toolArgs.uploadToDrive === undefined && toolArgs.deliveryMode !== 'local') {
            toolArgs.uploadToDrive = true;
          }
        }
        const res = redactRemoteResponse(await withRemoteContext(() => executeTool(toolName, toolArgs)));
        return {
          jsonrpc: '2.0',
          id,
          result: {
            content: [{ type: 'text', text: JSON.stringify(res, null, 2) }],
            isError: res && res.ok === false
          }
        };
      } catch (toolErr) {
        return {
          jsonrpc: '2.0',
          id,
          result: {
            isError: true,
            content: [{ type: 'text', text: JSON.stringify({ ok: false, error: String(toolErr && toolErr.message || toolErr) }, null, 2) }]
          }
        };
      }
    }
    return { jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${method}` } };
  } catch (err) {
    return { jsonrpc: '2.0', id, error: { code: -32603, message: String(err && err.message || err) } };
  }
}

function isValidLocalOAuthRedirectUri(rawUri) {
  if (!rawUri) return false;
  let u;
  try { u = new URL(String(rawUri)); } catch (_) { return false; }
  const host = u.hostname.toLowerCase();
  if (u.protocol === 'http:') return host === '127.0.0.1' || host === 'localhost';
  if (u.protocol !== 'https:') return false;
  if (isPrivateOrLocalHostname(host)) return false;
  if (['chatgpt.com', 'chat.openai.com', 'claude.ai', 'cursor.sh', 'cursor.com', 'vscode.dev', 'github.dev'].includes(host)) return true;
  return ['.openai.com', '.anthropic.com', '.meta.com', '.fb.com', '.facebook.com', '.google.com', '.cloudflare.com'].some(sfx => host.endsWith(sfx));
}

function startHttpMcpServer(opts = {}) {
  const port = opts.port !== undefined ? Number(opts.port) : 19775;
  const museToken = opts.museToken || loadOrCreateMuseToken();
  const defaultDeliveryMode = opts.deliveryMode || 'cloud';
  let publicOriginGetter = opts.getPublicOrigin || (() => '');

  const sendJson = (res, status, obj, extraHeaders = {}) => {
    const body = Buffer.from(JSON.stringify(obj, null, 2), 'utf8');
    res.writeHead(status, {
      'Content-Type': 'application/json; charset=utf-8',
      'Content-Length': String(body.length),
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
      'Access-Control-Allow-Headers': 'Authorization, Content-Type, Accept, Mcp-Session-Id, MCP-Protocol-Version, X-BAM-Agent',
      'Access-Control-Expose-Headers': 'Mcp-Session-Id, WWW-Authenticate',
      ...extraHeaders
    });
    res.end(body);
  };

  const readReqBody = req => new Promise((resolve, reject) => {
    const chunks = [];
    let sz = 0;
    req.on('data', c => {
      sz += c.length;
      if (sz > 10 * 1024 * 1024) { req.destroy(); reject(new Error('Body too large')); return; }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });

  const usedLocalJti = new Map();
  const authFailures = [];
  const AUTH_MAX_FAILURES = 5;
  const AUTH_WINDOW_MS = 60000;
  const checkOAuthRateLimit = () => {
    const now = Date.now();
    while (authFailures.length && now - authFailures[0] > AUTH_WINDOW_MS) authFailures.shift();
    return authFailures.length < AUTH_MAX_FAILURES;
  };
  const srv = http.createServer(async (req, res) => {
    try {
      if (req.method === 'OPTIONS') {
        res.writeHead(204, {
          'Access-Control-Allow-Origin': '*',
          'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
          'Access-Control-Allow-Headers': 'Authorization, Content-Type, Accept, Mcp-Session-Id, MCP-Protocol-Version, X-BAM-Agent',
          'Access-Control-Expose-Headers': 'Mcp-Session-Id, WWW-Authenticate'
        });
        res.end();
        return;
      }

      // Never trust caller-spoofed X-Forwarded-* headers when computing OAuth issuer/origin
      const origin = publicOriginGetter() || `http://127.0.0.1:${port}`;
      const u = new URL(req.url || '/', origin);
      const p = u.pathname;

      if (p === '/' || p === '/health') {
        const body = Buffer.from(JSON.stringify({
          ok: true,
          mode: 'zero-login-quick-tunnel',
          version: '1.9.4',
          tunnelActive: Boolean(publicOriginGetter())
        }, null, 2), 'utf8');
        res.writeHead(200, {
          'Content-Type': 'application/json; charset=utf-8',
          'Content-Length': String(body.length),
          'Cache-Control': 'no-store'
        });
        res.end(body);
        return;
      }

      if (p === '/.well-known/oauth-protected-resource' || p.startsWith('/.well-known/oauth-protected-resource/')) {
        sendJson(res, 200, {
          resource: `${origin}/mcp`,
          authorization_servers: [origin],
          bearer_methods_supported: ['header'],
          scopes_supported: ['mcp']
        });
        return;
      }

      if (p === '/.well-known/oauth-authorization-server' || p === '/.well-known/openid-configuration') {
        sendJson(res, 200, {
          issuer: origin,
          authorization_endpoint: `${origin}/oauth/authorize`,
          token_endpoint: `${origin}/oauth/token`,
          registration_endpoint: `${origin}/oauth/register`,
          response_types_supported: ['code'],
          grant_types_supported: ['authorization_code'],
          token_endpoint_auth_methods_supported: ['none', 'client_secret_post'],
          code_challenge_methods_supported: ['S256'],
          scopes_supported: ['mcp']
        });
        return;
      }

      if (p === '/oauth/register' && req.method === 'POST') {
        const raw = await readReqBody(req);
        let body = {};
        try { body = JSON.parse(raw || '{}'); } catch (_) {}
        sendJson(res, 201, {
          client_id: `muse_${crypto.randomUUID().replace(/-/g, '').slice(0, 16)}`,
          client_name: body.client_name || 'Remote MCP Client',
          redirect_uris: body.redirect_uris || [],
          grant_types: ['authorization_code'],
          response_types: ['code'],
          token_endpoint_auth_method: 'none'
        });
        return;
      }

      if (p === '/oauth/authorize') {
        const redirectUri = u.searchParams.get('redirect_uri') || '';
        const state = u.searchParams.get('state') || '';
        const codeChallenge = u.searchParams.get('code_challenge') || '';
        const codeMethod = u.searchParams.get('code_challenge_method') || 'S256';
        const htmlSecHeaders = {
          'Content-Type': 'text/html; charset=utf-8',
          'X-Frame-Options': 'DENY',
          'X-Content-Type-Options': 'nosniff',
          'Cache-Control': 'no-store, max-age=0',
          'Referrer-Policy': 'no-referrer',
          'Content-Security-Policy': "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'"
        };
        if (req.method === 'GET') {
          if (!isValidLocalOAuthRedirectUri(redirectUri)) {
            sendJson(res, 400, { ok: false, error: 'invalid_redirect_uri' });
            return;
          }
          if (!codeChallenge || codeChallenge.length < 32 || codeMethod !== 'S256') {
            sendJson(res, 400, { ok: false, error: 'invalid_request', error_description: 'PKCE S256 code_challenge is required' });
            return;
          }
        }

        if (req.method === 'POST') {
          if (!checkOAuthRateLimit()) {
            sendJson(res, 429, { ok: false, error: 'too_many_requests', error_description: 'Too many failed authorization attempts; retry after 60s' });
            return;
          }
          const form = new URLSearchParams(await readReqBody(req));
          const inputKey = (form.get('access_key') || '').trim();
          const rUri = form.get('redirect_uri') || redirectUri;
          const effChallenge = form.get('code_challenge') || codeChallenge;
          const effMethod = form.get('code_challenge_method') || codeMethod;
          if (!isValidLocalOAuthRedirectUri(rUri)) {
            sendJson(res, 400, { ok: false, error: 'invalid_redirect_uri' });
            return;
          }
          if (!effChallenge || effChallenge.length < 32 || effMethod !== 'S256') {
            sendJson(res, 400, { ok: false, error: 'invalid_request', error_description: 'PKCE S256 code_challenge is required' });
            return;
          }
          if (!safeTimingEqStr(inputKey, museToken)) {
            authFailures.push(Date.now());
            res.writeHead(401, htmlSecHeaders);
            res.end('<h3>授权密钥不正确，请重新输入 MUSE_API_TOKEN</h3>');
            return;
          }
          authFailures.length = 0;
          const code = signLocalJwt(museToken, {
            typ: 'code',
            jti: crypto.randomUUID(),
            cc: effChallenge,
            cm: 'S256',
            ru: rUri,
            exp: Date.now() + 5 * 60000
          });
          const target = new URL(rUri);
          target.searchParams.set('code', code);
          const st = form.get('state') || state;
          if (st) target.searchParams.set('state', st);
          res.writeHead(302, { Location: target.toString(), 'Cache-Control': 'no-store' });
          res.end();
          return;
        }

        const esc = s => String(s || '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
        const html = `<!doctype html><html><head><meta charset="utf-8"><title>授权连接 火狐多账户管理</title></head>
<body style="font-family:system-ui;background:#f7f5f0;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0">
<form method="POST" action="/oauth/authorize" style="background:#fff;padding:28px;border-radius:14px;box-shadow:0 8px 28px rgba(0,0,0,.08);width:380px">
<h3 style="margin:0 0 10px">连接「火狐多账户管理」</h3>
<p style="font-size:13px;color:#666">请输入本机自动生成的 MUSE_API_TOKEN 完成授权：</p>
<input type="hidden" name="redirect_uri" value="${esc(redirectUri)}">
<input type="hidden" name="state" value="${esc(state)}">
<input type="hidden" name="code_challenge" value="${esc(codeChallenge)}">
<input type="hidden" name="code_challenge_method" value="${esc(codeMethod)}">
<input type="password" name="access_key" required placeholder="muse_..." style="width:100%;box-sizing:border-box;padding:10px;border:1px solid #ccc;border-radius:8px;margin-bottom:14px">
<button type="submit" style="width:100%;padding:11px;background:#2f6b55;color:#fff;border:0;border-radius:8px;font-weight:600;cursor:pointer">允许远程 MCP 控制</button>
</form></body></html>`;
        res.writeHead(200, htmlSecHeaders);
        res.end(html);
        return;
      }

      if (p === '/oauth/token' && req.method === 'POST') {
        const raw = await readReqBody(req);
        const ct = req.headers['content-type'] || '';
        let params;
        try {
          params = ct.includes('application/json') ? JSON.parse(raw || '{}') : Object.fromEntries(new URLSearchParams(raw).entries());
        } catch (_) {
          sendJson(res, 400, { error: 'invalid_request' }, { 'Cache-Control': 'no-store' });
          return;
        }
        const claims = verifyLocalJwt(museToken, params.code || '');
        if (!claims || claims.typ !== 'code' || !claims.jti || !claims.cc || claims.cm !== 'S256') {
          sendJson(res, 400, { error: 'invalid_grant' }, { 'Cache-Control': 'no-store' });
          return;
        }
        if (claims.ru && String(params.redirect_uri || '') !== String(claims.ru)) {
          sendJson(res, 400, { error: 'invalid_grant', error_description: 'redirect_uri mismatch' }, { 'Cache-Control': 'no-store' });
          return;
        }
        const verifier = String(params.code_verifier || '');
        const computed = crypto.createHash('sha256').update(verifier).digest('base64url');
        if (!verifier || !safeTimingEqStr(computed, claims.cc)) {
          sendJson(res, 400, { error: 'invalid_grant', error_description: 'PKCE mismatch' }, { 'Cache-Control': 'no-store' });
          return;
        }
        const nowJti = Date.now();
        for (const [k, expTs] of usedLocalJti.entries()) {
          if (expTs < nowJti) usedLocalJti.delete(k);
        }
        if (usedLocalJti.has(claims.jti)) {
          sendJson(res, 400, { error: 'invalid_grant', error_description: 'authorization code already used' }, { 'Cache-Control': 'no-store' });
          return;
        }
        usedLocalJti.set(claims.jti, Number(claims.exp) || (nowJti + 300000));
        const accessToken = signLocalJwt(museToken, { scope: 'mcp', exp: Date.now() + 90 * 86400000 });
        sendJson(res, 200, { access_token: accessToken, token_type: 'Bearer', expires_in: 90 * 86400, scope: 'mcp' }, { 'Cache-Control': 'no-store' });
        return;
      }

      if (p === '/openapi.json') {
        sendJson(res, 200, {
          openapi: '3.1.0',
          info: { title: '火狐多账户管理 Zero-Login Remote MCP API', version: '1.9.4' },
          servers: [{ url: origin }],
          components: { securitySchemes: { bearerAuth: { type: 'http', scheme: 'bearer' } } },
          security: [{ bearerAuth: [] }]
        });
        return;
      }

      // Authenticate Bearer token for /mcp
      const auth = req.headers.authorization || '';
      const m = /^Bearer\s+(.+)$/i.exec(auth.trim());
      const tok = m ? m[1].trim() : '';
      const validBearer = (tok && safeTimingEqStr(tok, museToken)) || !!(tok && verifyLocalJwt(museToken, tok)?.scope === 'mcp');
      if (!validBearer) {
        sendJson(res, 401, { ok: false, error: 'Unauthorized' }, {
          'WWW-Authenticate': `Bearer resource_metadata="${origin}/.well-known/oauth-protected-resource"`
        });
        return;
      }

      if (p === '/mcp') {
        const sessionId = req.headers['mcp-session-id'] || crypto.randomUUID();
        const rawHdrAgent = String(req.headers['x-bam-agent'] || '').trim();
        let hdrAgent = rawHdrAgent;
        if (rawHdrAgent) {
          try { hdrAgent = decodeURIComponent(rawHdrAgent); } catch (_) {}
        }
        const callerAgent = String(u.searchParams.get('agent') || hdrAgent || '').trim();
        if (req.method === 'DELETE') {
          res.writeHead(204, { 'Access-Control-Allow-Origin': '*' });
          res.end();
          return;
        }
        if (req.method === 'GET') {
          sendJson(res, 405, { ok: true, transport: 'streamable-http' }, { Allow: 'POST, DELETE, OPTIONS' });
          return;
        }
        if (req.method === 'POST') {
          const raw = await readReqBody(req);
          let payload;
          try { payload = JSON.parse(raw); } catch (_) {
            sendJson(res, 400, { jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } });
            return;
          }
          if (Array.isArray(payload)) {
            const out = (await withCallerAgent(callerAgent, () => Promise.all(payload.map(item => handleHttpMcpJsonRpc(item, defaultDeliveryMode))))).filter(Boolean);
            if (!out.length) {
              res.writeHead(202, { 'Mcp-Session-Id': sessionId, 'Access-Control-Allow-Origin': '*' });
              res.end();
              return;
            }
            sendJson(res, 200, out, { 'Mcp-Session-Id': sessionId });
            return;
          }
          const single = await withCallerAgent(callerAgent, () => handleHttpMcpJsonRpc(payload, defaultDeliveryMode));
          if (!single) {
            res.writeHead(202, { 'Mcp-Session-Id': sessionId, 'Access-Control-Allow-Origin': '*' });
            res.end();
            return;
          }
          sendJson(res, 200, single, { 'Mcp-Session-Id': sessionId });
          return;
        }
      }

      sendJson(res, 404, { ok: false, error: 'Not found' });
    } catch (err) {
      sendJson(res, 500, { ok: false, error: String(err && err.message || err) });
    }
  });

  return new Promise((resolve, reject) => {
    srv.on('error', reject);
    srv.listen(port, '127.0.0.1', () => {
      const actualPort = srv.address().port;
      resolve({
        server: srv,
        port: actualPort,
        museToken,
        setPublicOriginGetter: fn => { publicOriginGetter = fn; }
      });
    });
  });
}

function findCloudflaredBin() {
  const isWin = process.platform === 'win32';
  const exe = isWin ? 'cloudflared.exe' : 'cloudflared';
  const candidates = [
    path.join(__dirname, exe),
    path.join(FLOWBROWSER_HOME, exe),
    process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, 'Programs', '火狐多账户管理', 'tools', exe) : '',
    process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, 'Programs', '火狐多账号管理器', 'tools', exe) : '',
    process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, 'Programs', '浏览器多账号管理', 'tools', exe) : '',
    path.join(os.homedir(), 'Documents', 'FlowBrowser', 'tools', exe)
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return exe; // fallback to PATH
}

async function runQuickTunnel(opts = {}) {
  const cfBin = findCloudflaredBin();
  const deliveryMode = opts.deliveryMode || 'cloud';
  let currentPublicUrl = '';
  const mcpHttp = await startHttpMcpServer({
    port: opts.port || 19775,
    museToken: opts.museToken,
    deliveryMode,
    getPublicOrigin: () => currentPublicUrl
  });

  const child = spawn(cfBin, ['tunnel', '--url', `http://127.0.0.1:${mcpHttp.port}`, '--no-autoupdate'], {
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true
  });

  const cleanup = () => {
    try { child.kill(); } catch (_) {}
    try { mcpHttp.server.close(); } catch (_) {}
  };
  process.on('SIGINT', () => { cleanup(); process.exit(0); });
  process.on('SIGTERM', () => { cleanup(); process.exit(0); });

  const urlFound = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('等待 cloudflared 分配免登录 HTTPS 隧道超时')), 35000);
    const onChunk = chunk => {
      const txt = chunk.toString('utf8');
      const m = /https:\/\/[a-z0-9-]+\.trycloudflare\.com/i.exec(txt);
      if (m && !currentPublicUrl) {
        currentPublicUrl = m[0];
        clearTimeout(timer);
        resolve(currentPublicUrl);
      }
    };
    child.stdout.on('data', onChunk);
    child.stderr.on('data', onChunk);
    child.on('error', err => {
      clearTimeout(timer);
      reject(new Error(`无法启动 cloudflared (${cfBin}): ${err.message}`));
    });
    child.on('exit', code => {
      if (!currentPublicUrl) {
        clearTimeout(timer);
        reject(new Error(`cloudflared 提前退出 (code=${code})`));
      }
    });
  });

  const mcpUrl = `${urlFound}/mcp`;
  const connectorPrompt = [
    'Create a Custom Connector for a remote MCP server:',
    'Name: 火狐多账户管理',
    'Transport: streamable HTTP',
    `URL: ${mcpUrl}`,
    `Authorization Bearer Token: ${mcpHttp.museToken}`
  ].join('\n');

  const statePayload = {
    ok: true,
    mode: 'zero-login-quick-tunnel',
    pid: process.pid,
    cloudflaredPid: child.pid,
    localPort: mcpHttp.port,
    publicUrl: urlFound,
    mcpUrl,
    openApiUrl: `${urlFound}/openapi.json`,
    museToken: mcpHttp.museToken,
    defaultDeliveryMode: deliveryMode,
    connectorPrompt,
    startedAt: new Date().toISOString()
  };
  writeLocalJson(MUSE_QUICK_TUNNEL_FILE, statePayload);

  process.stdout.write(JSON.stringify(statePayload, null, 2) + '\n');
  if (opts.printAndStay !== false) {
    await new Promise(resolve => child.on('exit', resolve));
  }
}

// ---- MCP stdio 协议处理（自适应换行 JSON-RPC 与 Content-Length 双帧模式） ----
const MAX_STDIO_FRAME_BYTES = 32 * 1024 * 1024;
const CL_HEADER_PREFIX = 'content-length:';

function startMcpServer() {
  let framing = null; // 'line' | 'cl'
  let buf = Buffer.alloc(0);

  function sendMessage(msg) {
    const json = JSON.stringify(msg);
    if (framing === 'cl') {
      const body = Buffer.from(json, 'utf8');
      process.stdout.write(`Content-Length: ${body.length}\r\n\r\n`);
      process.stdout.write(body);
    } else {
      process.stdout.write(json + '\n');
    }
  }

  async function handleRpcOne(msg) {
    if (!msg || typeof msg !== 'object' || Array.isArray(msg)) {
      return { jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request' } };
    }
    const { id, method, params } = msg;
    if (id === undefined || id === null) return null; // Notification

    try {
      if (method === 'initialize') {
        const clientProto = (params && params.protocolVersion) || '2024-11-05';
        const liveDocs = await fetchLiveAiDocsSafe();
        const instructions = buildMcpInstructions(liveDocs);
        return {
          jsonrpc: '2.0',
          id,
          result: {
            protocolVersion: clientProto,
            capabilities: { tools: { listChanged: true }, resources: { listChanged: true }, prompts: { listChanged: true } },
            serverInfo: {
              name: 'huohu-account-mcp',
              version: '1.9.4'
            },
            instructions
          }
        };
      }
      if (method === 'ping') {
        return { jsonrpc: '2.0', id, result: {} };
      }
      if (method === 'tools/list') {
        return { jsonrpc: '2.0', id, result: { tools: TOOLS } };
      }
      if (method === 'resources/list') {
        return { jsonrpc: '2.0', id, result: { resources: MCP_RESOURCES } };
      }
      if (method === 'resources/read') {
        const uri = (params && params.uri) || 'flowbrowser://guide/manual';
        const liveDocs = await fetchLiveAiDocsSafe();
        const text = uri === 'flowbrowser://guide/h3-prompt-skill'
          ? ((liveDocs && liveDocs.h3SkillGuide) || MUSE_INSTRUCTIONS)
          : ((liveDocs && liveDocs.manual) || MUSE_INSTRUCTIONS);
        return { jsonrpc: '2.0', id, result: { contents: [{ uri, mimeType: 'text/markdown', text }] } };
      }
      if (method === 'prompts/list') {
        return { jsonrpc: '2.0', id, result: { prompts: MCP_PROMPTS } };
      }
      if (method === 'prompts/get') {
        const liveDocs = await fetchLiveAiDocsSafe();
        return {
          jsonrpc: '2.0',
          id,
          result: {
            description: '火狐多账户管理 全自动视频生成操作指南',
            messages: [{ role: 'user', content: { type: 'text', text: (liveDocs && liveDocs.manual) || MUSE_INSTRUCTIONS } }]
          }
        };
      }
      if (method === 'tools/call') {
        const toolName = params && params.name;
        const toolArgs = (params && params.arguments) || {};
        try {
          const res = await executeTool(toolName, toolArgs);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: JSON.stringify(res, null, 2) }],
              isError: Boolean(res && res.ok === false)
            }
          };
        } catch (toolErr) {
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: true,
              content: [{ type: 'text', text: String(toolErr && toolErr.message || toolErr) }]
            }
          };
        }
      }
      return {
        jsonrpc: '2.0',
        id,
        error: { code: -32601, message: `Method not found: ${method}` }
      };
    } catch (err) {
      return {
        jsonrpc: '2.0',
        id,
        error: { code: -32603, message: String(err && err.message || err) }
      };
    }
  }

  async function handleRpc(payload) {
    if (Array.isArray(payload)) {
      if (payload.length === 0) {
        sendMessage({ jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request' } });
        return;
      }
      const results = (await Promise.all(payload.map(item => handleRpcOne(item)))).filter(Boolean);
      if (results.length > 0) sendMessage(results);
      return;
    }
    const single = await handleRpcOne(payload);
    if (single) sendMessage(single);
  }

  let rpcChain = Promise.resolve();
  const enqueueRpc = parsed => {
    rpcChain = rpcChain.then(() => handleRpc(parsed)).catch(() => {});
  };
  const enqueueParseErr = () => {
    rpcChain = rpcChain.then(() => sendMessage({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } })).catch(() => {});
  };

  function findHeaderEnd(buffer) {
    const crlfIdx = buffer.indexOf('\r\n\r\n');
    const lfIdx = buffer.indexOf('\n\n');
    if (crlfIdx >= 0 && (lfIdx < 0 || crlfIdx <= lfIdx)) return { idx: crlfIdx, sepLen: 4 };
    if (lfIdx >= 0) return { idx: lfIdx, sepLen: 2 };
    return null;
  }

  function drainBuffer(flushEof = false) {
    while (buf.length > 0) {
      if (buf.length > MAX_STDIO_FRAME_BYTES) {
        buf = Buffer.alloc(0);
        enqueueParseErr();
        return;
      }
      if (!framing) {
        let nonWs = 0;
        while (nonWs < buf.length && (buf[nonWs] === 0x20 || buf[nonWs] === 0x09 || buf[nonWs] === 0x0d || buf[nonWs] === 0x0a)) {
          nonWs++;
        }
        if (nonWs > 0) buf = buf.subarray(nonWs);
        if (buf.length === 0) return;
        const preview = buf.subarray(0, Math.min(buf.length, 32)).toString('utf8').toLowerCase();
        if (preview.startsWith(CL_HEADER_PREFIX)) {
          framing = 'cl';
        } else if (!flushEof && CL_HEADER_PREFIX.startsWith(preview)) {
          // Wait for more bytes before deciding framing when partial "Content-..." prefix arrived
          return;
        } else {
          framing = 'line';
        }
      }

      if (framing === 'cl') {
        let lead = 0;
        while (lead < buf.length && (buf[lead] === 0x0d || buf[lead] === 0x0a)) lead++;
        if (lead > 0) buf = buf.subarray(lead);
        if (buf.length === 0) return;
        // Graceful fallback if client switches to raw JSON line starting with '{' or '['
        if (buf[0] === 0x7b || buf[0] === 0x5b) {
          const nl = buf.indexOf(0x0a);
          if (nl < 0 && !flushEof) return;
          const end = nl >= 0 ? nl : buf.length;
          const rawLine = buf.subarray(0, end).toString('utf8').trim();
          buf = nl >= 0 ? buf.subarray(nl + 1) : Buffer.alloc(0);
          if (!rawLine) continue;
          try { enqueueRpc(JSON.parse(rawLine)); } catch (_) { enqueueParseErr(); }
          continue;
        }
        const hdrEnd = findHeaderEnd(buf);
        if (!hdrEnd) return;
        const hdr = buf.subarray(0, hdrEnd.idx).toString('utf8');
        const m = /Content-Length:\s*(\d+)/i.exec(hdr);
        if (!m) {
          buf = buf.subarray(hdrEnd.idx + hdrEnd.sepLen);
          enqueueParseErr();
          continue;
        }
        const len = parseInt(m[1], 10);
        if (!Number.isFinite(len) || len < 0 || len > MAX_STDIO_FRAME_BYTES) {
          buf = Buffer.alloc(0);
          enqueueParseErr();
          return;
        }
        const bodyOffset = hdrEnd.idx + hdrEnd.sepLen;
        if (buf.length < bodyOffset + len) return;
        const bodyStr = buf.subarray(bodyOffset, bodyOffset + len).toString('utf8');
        buf = buf.subarray(bodyOffset + len);
        try {
          enqueueRpc(JSON.parse(bodyStr));
        } catch (_) {
          enqueueParseErr();
        }
      } else {
        const nl = buf.indexOf(0x0a);
        if (nl < 0) {
          if (!flushEof) return;
          const tail = buf.toString('utf8').trim();
          buf = Buffer.alloc(0);
          if (!tail) return;
          try { enqueueRpc(JSON.parse(tail)); } catch (_) { enqueueParseErr(); }
          return;
        }
        const line = buf.subarray(0, nl).toString('utf8').trim();
        buf = buf.subarray(nl + 1);
        if (!line) continue;
        // Auto-adapt if a line-mode session suddenly receives a Content-Length header
        if (/^Content-Length:\s*\d+$/i.test(line)) {
          buf = Buffer.concat([Buffer.from(line + '\r\n', 'utf8'), buf]);
          framing = 'cl';
          continue;
        }
        try {
          enqueueRpc(JSON.parse(line));
        } catch (_) {
          enqueueParseErr();
        }
      }
    }
  }

  process.stdin.on('data', chunk => {
    buf = buf.length === 0 ? Buffer.from(chunk) : Buffer.concat([buf, chunk]);
    drainBuffer(false);
  });
  process.stdin.on('end', () => {
    drainBuffer(true);
  });
}

// ---- CLI 模式 ----
async function runCli(argv) {
  const cmd = argv[0] === 'cli' ? argv[1] : argv[0];
  const rest = argv[0] === 'cli' ? argv.slice(2) : argv.slice(1);

  const readJsonArg = raw => {
    if (!raw) throw new Error('缺少 JSON 参数或 @文件路径');
    const stripBom = s => String(s || '').replace(/^\uFEFF/, '');
    if (raw.startsWith('@')) return JSON.parse(stripBom(fs.readFileSync(raw.slice(1), 'utf8')));
    if (fs.existsSync(raw)) return JSON.parse(stripBom(fs.readFileSync(raw, 'utf8')));
    return JSON.parse(stripBom(raw));
  };

  let out;
  if (!cmd || cmd === '--help' || cmd === '-h' || cmd === 'help') {
    process.stdout.write(
      '用法: node tools/bam-mcp-server.cjs [command] [args...]\n' +
      '默认无参数启动 MCP stdio server（26 个 bam_* 工具）。\n' +
      'CLI 命令:\n' +
      '  status | schema [platform] | accounts [platform] | submit @job.json\n' +
      '  tasks [--batch <id>] [--wait <sec>] | watch | action @act.json | logs [n]\n' +
      '  long-tasks | long-task-create @mission.json | long-task-action @action.json\n' +
      '  voices | voice-lock | cloud-bridge | muse-config | upload-drive | drive-test\n'
    );
    return;
  }
  if (cmd === 'status') {
    out = await executeTool('bam_get_status', {});
  } else if (cmd === 'schema') {
    out = await executeTool('bam_get_schema', { platform: rest[0] || '' });
  } else if (cmd === 'accounts') {
    out = await executeTool('bam_list_accounts', { platform: rest[0] || 'all' });
  } else if (cmd === 'voices') {
    out = await executeTool('bam_list_voices', {});
  } else if (cmd === 'voice-lock') {
    const fileFlagIdx = rest.indexOf('--file');
    const spec = fileFlagIdx >= 0 ? '@' + rest[fileFlagIdx + 1] : rest[0];
    out = await executeTool('bam_voice_lock', readJsonArg(spec));
  } else if (cmd === 'submit') {
    const fileFlagIdx = rest.indexOf('--file');
    const spec = fileFlagIdx >= 0 ? '@' + rest[fileFlagIdx + 1] : rest[0];
    out = await executeTool('bam_submit_tasks', readJsonArg(spec));
  } else if (cmd === 'tasks') {
    const args = {};
    for (let i = 0; i < rest.length; i++) {
      if (rest[i] === '--batch') args.batchId = rest[++i];
      else if (rest[i] === '--id') args.taskIds = rest[++i];
      else if (rest[i] === '--platform') args.platform = rest[++i];
      else if (rest[i] === '--status') args.status = rest[++i];
      else if (rest[i] === '--wait') args.waitSeconds = Number(rest[++i] || 0);
      else if (rest[i] === '--limit') args.limit = Number(rest[++i] || 50);
    }
    out = await executeTool('bam_get_tasks', args);
  } else if (cmd === 'watch') {
    const opts = {};
    for (let i = 0; i < rest.length; i++) {
      if (rest[i] === '--batch') opts.batchId = rest[++i];
      else if (rest[i] === '--id') opts.taskIds = rest[++i];
      else if (rest[i] === '--long-task') opts.longTaskId = rest[++i];
      else if (rest[i] === '--auto-retry') opts.maxRetries = Number(rest[++i] || 2);
      else if (rest[i] === '--interval') opts.intervalSec = Number(rest[++i] || 15);
      else if (rest[i] === '--timeout-min') opts.timeoutMin = Number(rest[++i] || 360);
      else if (rest[i] === '--upload-drive') opts.uploadDrive = true;
      else if (rest[i] === '--quiet') opts.quiet = true;
      else if (rest[i] === '--all') opts.all = true;
    }
    out = await runWatchSupervisor(opts);
  } else if (cmd === 'long-tasks') {
    const args = {};
    for (let i = 0; i < rest.length; i++) {
      if (rest[i] === '--id') args.id = rest[++i];
      else if (rest[i] === '--mode') args.mode = rest[++i];
      else if (rest[i] === '--status') args.status = rest[++i];
    }
    out = await executeTool('bam_get_long_tasks', args);
  } else if (cmd === 'long-task-create') {
    const fileFlagIdx = rest.indexOf('--file');
    const spec = fileFlagIdx >= 0 ? '@' + rest[fileFlagIdx + 1] : rest[0];
    out = await executeTool('bam_create_long_task', readJsonArg(spec));
  } else if (cmd === 'long-task-action') {
    out = await executeTool('bam_manage_long_task', readJsonArg(rest[0]));
  } else if (cmd === 'cloud-bridge') {
    const opts = {};
    for (let i = 0; i < rest.length; i++) {
      if (rest[i] === '--worker') opts.workerUrl = rest[++i];
      else if (rest[i] === '--secret') opts.bridgeSecret = rest[++i];
      else if (rest[i] === '--delivery') opts.deliveryMode = rest[++i];
    }
    await runCloudBridge(opts);
    return;
  } else if (cmd === 'quick-tunnel') {
    const opts = {};
    let daemon = false;
    for (let i = 0; i < rest.length; i++) {
      if (rest[i] === '--port') opts.port = Number(rest[++i] || 19775);
      else if (rest[i] === '--token') opts.museToken = rest[++i];
      else if (rest[i] === '--delivery') opts.deliveryMode = rest[++i];
      else if (rest[i] === '--daemon') daemon = true;
    }
    if (daemon) {
      // Stop any stale quick-tunnel first
      const prev = readLocalJson(MUSE_QUICK_TUNNEL_FILE, null);
      if (prev && prev.pid) {
        try { process.kill(prev.pid); } catch (_) {}
      }
      if (prev && prev.cloudflaredPid) {
        try { process.kill(prev.cloudflaredPid); } catch (_) {}
      }
      try { fs.unlinkSync(MUSE_QUICK_TUNNEL_FILE); } catch (_) {}
      const passArgs = [__filename, 'quick-tunnel'];
      if (opts.port) passArgs.push('--port', String(opts.port));
      if (opts.deliveryMode) passArgs.push('--delivery', opts.deliveryMode);
      const childEnv = { ...process.env };
      if (opts.museToken) childEnv.BAM_MUSE_API_TOKEN = String(opts.museToken);
      const bg = spawn(process.execPath, passArgs, { detached: true, stdio: 'ignore', windowsHide: true, env: childEnv });
      bg.unref();
      const deadline = Date.now() + 30000;
      while (Date.now() < deadline) {
        const info = readLocalJson(MUSE_QUICK_TUNNEL_FILE, null);
        if (info && info.mcpUrl) {
          out = info;
          break;
        }
        await new Promise(r => setTimeout(r, 400));
      }
      if (!out) throw new Error('后台启动免登录隧道超时，请检查网络连接');
    } else {
      if (!opts.museToken && process.env.BAM_MUSE_API_TOKEN) {
        opts.museToken = String(process.env.BAM_MUSE_API_TOKEN).trim();
      }
      await runQuickTunnel(opts);
      return;
    }
  } else if (cmd === 'quick-tunnel-status') {
    const info = readLocalJson(MUSE_QUICK_TUNNEL_FILE, null);
    let alive = false;
    if (info && info.pid) {
      try { process.kill(info.pid, 0); alive = true; } catch (_) { alive = false; }
    }
    out = { ok: true, running: alive, ...(info || {}) };
  } else if (cmd === 'quick-tunnel-stop') {
    const prev = readLocalJson(MUSE_QUICK_TUNNEL_FILE, null);
    if (prev && prev.pid) { try { process.kill(prev.pid); } catch (_) {} }
    if (prev && prev.cloudflaredPid) { try { process.kill(prev.cloudflaredPid); } catch (_) {} }
    try { fs.unlinkSync(MUSE_QUICK_TUNNEL_FILE); } catch (_) {}
    out = { ok: true, stopped: true };
  } else if (cmd === 'muse-config') {
    const saved = readLocalJson(MUSE_CLI_CONFIG_FILE, {});
    const cfg = { ...saved };
    if (process.env.BAM_MUSE_WORKER_URL) cfg.workerUrl = String(process.env.BAM_MUSE_WORKER_URL).trim().replace(/\/+$/, '');
    if (process.env.BAM_MUSE_BRIDGE_SECRET) cfg.bridgeSecret = String(process.env.BAM_MUSE_BRIDGE_SECRET).trim();
    if (process.env.BAM_MUSE_API_TOKEN) cfg.museToken = String(process.env.BAM_MUSE_API_TOKEN).trim();
    for (let i = 0; i < rest.length; i++) {
      if (rest[i] === '--worker') cfg.workerUrl = String(rest[++i] || '').trim().replace(/\/+$/, '');
      else if (rest[i] === '--secret') cfg.bridgeSecret = String(rest[++i] || '').trim();
      else if (rest[i] === '--token') cfg.museToken = String(rest[++i] || '').trim();
      else if (rest[i] === '--delivery') cfg.defaultDeliveryMode = rest[++i];
      else if (rest[i] === '--disable') cfg.enabled = false;
      else if (rest[i] === '--enable') cfg.enabled = true;
    }
    if (cfg.enabled === undefined) cfg.enabled = true;
    writeLocalJson(MUSE_CLI_CONFIG_FILE, { ...cfg, updatedAt: new Date().toISOString() });
    let browserSynced = false;
    try {
      const r = await callApiRaw('POST', '/api/v1/muse/config', cfg, 10000);
      if (r.status === 200 && r.data?.ok) browserSynced = true;
    } catch (_) {}
    out = {
      ok: true,
      savedFile: MUSE_CLI_CONFIG_FILE,
      browserSynced,
      mcpEndpoint: cfg.workerUrl ? `${cfg.workerUrl}/mcp` : '',
      defaultDeliveryMode: cfg.defaultDeliveryMode || 'cloud'
    };
  } else if (cmd === 'upload-drive') {
    const args = { action: 'uploadDrive' };
    for (let i = 0; i < rest.length; i++) {
      if (rest[i] === '--batch') args.batchId = rest[++i];
      else if (rest[i] === '--id') args.id = rest[++i];
      else if (rest[i] === '--folder') args.driveFolder = rest[++i];
    }
    out = await executeTool('bam_manage_tasks', args);
  } else if (cmd === 'action') {
    out = await executeTool('bam_manage_tasks', readJsonArg(rest[0]));
  } else if (cmd === 'logs') {
    out = await executeTool('bam_get_logs', { limit: Number(rest[0] || 60) });
  } else if (cmd === 'drive-test') {
    out = await callApi('POST', '/api/v1/drive/test', {});
  } else {
    throw new Error(`未知命令: ${cmd}（支持: status | schema | accounts | submit | tasks | watch | long-tasks | long-task-create | long-task-action | cloud-bridge | muse-config | upload-drive | action | logs | drive-test）`);
  }
  process.stdout.write(JSON.stringify(out, null, 2) + '\n');
}

if (require.main === module) {
  const args = process.argv.slice(2);
  if (args.length > 0 && !args[0].startsWith('--mcp')) {
    runCli(args).catch(err => {
      process.stderr.write(JSON.stringify({ ok: false, error: String(err && err.message || err) }) + '\n');
      process.exit(1);
    });
  } else {
    startMcpServer();
  }
}

module.exports = { TOOLS, executeTool, loadEndpointConfig, getEndpointCandidates, findCloudflaredBin, runWatchSupervisor, dispatchBridgeRequestToLocal, startHttpMcpServer };
