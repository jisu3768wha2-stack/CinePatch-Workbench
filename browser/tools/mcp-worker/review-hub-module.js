/**
 * 火狐多账户管理 · Muse 审片台云端直传 + 72小时自动清理模块 (Cloudflare Worker + R2 + DO SQLite)
 * 严格隔离在 review/ 前缀下，绝对不触碰 __software_update__/ 任何文件。
 */

export const REVIEW_TTL_MS = 3 * 24 * 3600 * 1000; // 72 hours (3 days)
const UPLOAD_SIGN_TTL_MS = 15 * 60 * 1000; // 15 min one-time upload token
const SQLITE_CHUNK_BYTES = 512 * 1024;
const MAX_SQLITE_MEDIA_BYTES = 800 * 1024 * 1024; // Shared 800 MiB cap with MCP ephemeral relay
const EPHEMERAL_MEDIA_TTL_MS = 45 * 60 * 1000;
const PROTECTED_PREFIX = '__software_update__/';
const REVIEW_PREFIXES = ['review/videos/', 'review/thumbs/', 'review/sprites/'];

export const R2_LIFECYCLE_3DAY_RULE = {
  id: 'muse-review-3day-autoclean',
  enabled: true,
  conditions: { prefix: 'review/' },
  deleteObjectsTransition: { condition: { maxAge: 259200, type: 'Age' } },
  expirationDays: 3
};

export const REVIEW_MCP_TOOLS = [{
  name: 'bam_get_review_upload_url',
  description: '生成一次性签名直传 URL，供 Muse 云端沙盒直接 `curl -T final.mp4 "<uploadUrl>"` 10Gbps 秒传至 R2 审片台（3天后自动清理）。',
  inputSchema: {
    type: 'object', required: ['batch', 'slot'],
    properties: {
      batch: { type: 'string', description: '批次名，如 2026-04-12' },
      slot: { type: 'string', description: '槽位/任务编号，如 A01' },
      title: { type: 'string', description: '视频标题' },
      account: { type: 'string', description: '生成账号或组员名' },
      prompt: { type: 'string', description: '生成提示词摘要' }
    }
  }
}];

const safeSeg = (s, fb = 'default') => String(s || fb).trim().replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 64) || fb;
const isReviewKey = (k) => typeof k === 'string' && !k.includes('..') && !k.includes('\\') && !k.includes('\0') && !k.startsWith(PROTECTED_PREFIX) && REVIEW_PREFIXES.some((p) => k.startsWith(p));
const SAFE_VIDEO_MIMES = new Set(['video/mp4', 'video/webm', 'video/quicktime']);
const SAFE_ASSET_MIMES = new Set(['image/webp', 'image/png', 'image/jpeg']);
const sanitizeMediaMime = (raw, kind = 'video') => {
  const base = String(raw || '').split(';')[0].trim().toLowerCase();
  if (kind === 'asset') return SAFE_ASSET_MIMES.has(base) ? base : 'image/webp';
  return SAFE_VIDEO_MIMES.has(base) ? base : 'video/mp4';
};
const sanitizeServedMime = (raw) => {
  const base = String(raw || '').split(';')[0].trim().toLowerCase();
  return (SAFE_VIDEO_MIMES.has(base) || SAFE_ASSET_MIMES.has(base)) ? base : 'application/octet-stream';
};
const timingSafeEq = (a, b) => {
  const ba = new TextEncoder().encode(String(a || ''));
  const bb = new TextEncoder().encode(String(b || ''));
  if (ba.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ba.length; i++) diff |= (ba[i] ^ bb[i]);
  return diff === 0;
};
const cors = () => ({ 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Methods': 'GET,HEAD,POST,PUT,OPTIONS', 'Access-Control-Allow-Headers': 'Authorization,Content-Type,Range,X-Flow-Room', 'X-Content-Type-Options': 'nosniff' });
const json = (data, status = 200) => new Response(JSON.stringify(data), { status, headers: { 'Content-Type': 'application/json; charset=utf-8', ...cors() } });

async function hmacHex(secret, msg) {
  const key = await crypto.subtle.importKey('raw', new TextEncoder().encode(secret), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  const sig = await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(msg));
  return [...new Uint8Array(sig)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

export function initReviewSchema(sql) {
  if (!sql) return;
  sql.exec(`CREATE TABLE IF NOT EXISTS review_items (
    id TEXT PRIMARY KEY, room TEXT NOT NULL, batch TEXT NOT NULL, slot TEXT NOT NULL,
    version INTEGER NOT NULL, title TEXT DEFAULT '', account TEXT DEFAULT '', prompt TEXT DEFAULT '',
    video_key TEXT NOT NULL, thumb_key TEXT DEFAULT '', sprite_key TEXT DEFAULT '',
    mime_type TEXT DEFAULT 'video/mp4', size INTEGER DEFAULT 0, storage TEXT DEFAULT 'r2',
    created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL
  )`);
  sql.exec(`CREATE INDEX IF NOT EXISTS idx_review_batch_slot ON review_items(room, batch, slot, version)`);
  sql.exec(`CREATE INDEX IF NOT EXISTS idx_review_created ON review_items(created_at)`);
  sql.exec(`CREATE TABLE IF NOT EXISTS review_upload_tokens (nonce TEXT PRIMARY KEY, exp INTEGER NOT NULL)`);
}

export async function purgeExpiredReviewMedia(env, sql) {
  const cutoff = Date.now() - REVIEW_TTL_MS;
  const stats = { deletedRows: 0, deletedR2: 0, deletedSqliteFiles: 0 };
  const r2Keys = new Set();

  if (sql) {
    initReviewSchema(sql);
    sql.exec(`DELETE FROM review_upload_tokens WHERE exp < ?`, Date.now());
    const expired = [...sql.exec(`SELECT id, video_key, thumb_key, sprite_key FROM review_items WHERE created_at < ?`, cutoff)];
    for (const row of expired) {
      for (const k of [row.video_key, row.thumb_key, row.sprite_key]) {
        if (!isReviewKey(k)) continue;
        r2Keys.add(k);
        try {
          sql.exec(`DELETE FROM video_chunks WHERE key = ?`, k);
          sql.exec(`DELETE FROM video_files WHERE key = ?`, k);
          stats.deletedSqliteFiles++;
        } catch (_) {}
      }
      sql.exec(`DELETE FROM review_items WHERE id = ?`, row.id);
      stats.deletedRows++;
    }
    try {
      const oldSql = [...sql.exec(`SELECT key FROM video_files WHERE created_at < ? AND key LIKE 'review/%'`, cutoff)];
      for (const r of oldSql) {
        if (!isReviewKey(r.key)) continue;
        sql.exec(`DELETE FROM video_chunks WHERE key = ?`, r.key);
        sql.exec(`DELETE FROM video_files WHERE key = ?`, r.key);
        stats.deletedSqliteFiles++;
      }
    } catch (_) {}
  }

  if (env?.MUSE_FILES) {
    for (const prefix of REVIEW_PREFIXES) {
      let cursor;
      do {
        const listed = await env.MUSE_FILES.list({ prefix, cursor, limit: 500 });
        for (const obj of listed.objects || []) {
          if (isReviewKey(obj.key) && obj.uploaded && obj.uploaded.getTime() < cutoff) r2Keys.add(obj.key);
        }
        cursor = listed.truncated ? listed.cursor : undefined;
      } while (cursor);
    }
    const keys = [...r2Keys].filter(isReviewKey);
    for (let i = 0; i < keys.length; i += 500) {
      await env.MUSE_FILES.delete(keys.slice(i, i + 500));
      stats.deletedR2 += Math.min(500, keys.length - i);
    }
  }
  return stats;
}

export async function createSignedReviewUpload(origin, room, params, secret, sql) {
  initReviewSchema(sql);
  const [batch, slot] = [safeSeg(params.batch, new Date().toISOString().slice(0, 10)), safeSeg(params.slot, 'S01')];
  const [exp, nonce] = [Date.now() + UPLOAD_SIGN_TTL_MS, crypto.randomUUID().replace(/-/g, '')];
  if (sql) sql.exec(`INSERT OR REPLACE INTO review_upload_tokens (nonce, exp) VALUES (?, ?)`, nonce, exp);
  const mkUrl = async (path, kind) => {
    const q = new URLSearchParams({ room, batch, slot, kind, exp: String(exp), nonce });
    if (params.title) q.set('title', String(params.title).slice(0, 160));
    if (params.account) q.set('account', String(params.account).slice(0, 80));
    if (params.prompt) q.set('prompt', String(params.prompt).slice(0, 400));
    q.set('sig', await hmacHex(secret, `${room}|${batch}|${slot}|${kind}|${exp}|${nonce}`));
    return `${origin}${path}?${q.toString()}`;
  };
  const [uploadUrl, thumbUploadUrl, spriteUploadUrl] = await Promise.all([
    mkUrl('/api/v1/review/upload', 'video'), mkUrl('/api/v1/review/asset', 'thumb'), mkUrl('/api/v1/review/asset', 'sprite')
  ]);
  return { ok: true, batch, slot, uploadUrl, thumbUploadUrl, spriteUploadUrl, expiresAt: exp, curlCommand: `curl -T final.mp4 "${uploadUrl}"` };
}

async function verifyUploadSig(u, secret, sql, consume = true) {
  const [room, batch, slot, kind, exp, nonce, sig] = [
    u.searchParams.get('room') || 'singleton', safeSeg(u.searchParams.get('batch')), safeSeg(u.searchParams.get('slot')),
    u.searchParams.get('kind') || 'video', Number(u.searchParams.get('exp') || 0), u.searchParams.get('nonce') || '', u.searchParams.get('sig') || ''
  ];
  if (!secret || !exp || Date.now() > exp || !nonce || !sig) return false;
  const expected = await hmacHex(secret, `${room}|${batch}|${slot}|${kind}|${exp}|${nonce}`);
  if (!timingSafeEq(sig, expected)) return false;
  if (sql) {
    const row = [...sql.exec(`SELECT nonce, exp FROM review_upload_tokens WHERE nonce = ?`, nonce)][0];
    if (!row || Number(row.exp || 0) < Date.now()) return false;
    if (consume) sql.exec(`DELETE FROM review_upload_tokens WHERE nonce = ?`, nonce);
  }
  return true;
}

async function buildSignedMediaUrl(origin, room, key, secret) {
  if (!key) return '';
  const rn = room || 'singleton';
  const exp = Date.now() + REVIEW_TTL_MS;
  const sig = await hmacHex(secret, `review|${rn}|${key}|${exp}`);
  return `${origin}/api/v1/review/media/${encodeURIComponent(key)}?room=${encodeURIComponent(rn)}&exp=${exp}&sig=${sig}`;
}

async function verifyMediaSig(u, key, room, secret) {
  const exp = Number(u.searchParams.get('exp') || 0);
  const sig = u.searchParams.get('sig') || '';
  if (!secret || !exp || Date.now() > exp || !sig) return false;
  const expected = await hmacHex(secret, `review|${room}|${key}|${exp}`);
  return timingSafeEq(sig, expected);
}

async function storeObject(env, sql, key, request, mimeType) {
  if (env?.MUSE_FILES) {
    const obj = await env.MUSE_FILES.put(key, request.body, { httpMetadata: { contentType: mimeType } });
    return { storage: 'r2', size: Number(obj?.size || request.headers.get('Content-Length') || 0) };
  }
  if (!sql) throw new Error('No R2 or SQLite storage available');
  const buf = new Uint8Array(await request.arrayBuffer());
  const now = Date.now();
  try {
    const expEph = [...sql.exec(`SELECT key FROM video_files WHERE created_at < ? AND key NOT LIKE 'review/%'`, now - EPHEMERAL_MEDIA_TTL_MS)];
    for (const r of expEph) {
      sql.exec(`DELETE FROM video_chunks WHERE key = ?`, r.key);
      sql.exec(`DELETE FROM video_files WHERE key = ?`, r.key);
    }
  } catch (_) {}
  await purgeExpiredReviewMedia(null, sql).catch(() => {});
  sql.exec(`DELETE FROM video_chunks WHERE key = ?`, key);
  sql.exec(`DELETE FROM video_files WHERE key = ?`, key);
  let curSum = Number([...sql.exec(`SELECT COALESCE(SUM(size), 0) AS s FROM video_files`)][0]?.s || 0);
  while (curSum + buf.byteLength > MAX_SQLITE_MEDIA_BYTES) {
    let oldest = [...sql.exec(`SELECT key, size FROM video_files WHERE key NOT LIKE 'review/%' ORDER BY created_at ASC LIMIT 1`)][0];
    if (!oldest) oldest = [...sql.exec(`SELECT key, size FROM video_files WHERE key LIKE 'review/%' ORDER BY created_at ASC LIMIT 1`)][0];
    if (!oldest) break;
    sql.exec(`DELETE FROM video_chunks WHERE key = ?`, oldest.key);
    sql.exec(`DELETE FROM video_files WHERE key = ?`, oldest.key);
    if (isReviewKey(oldest.key)) {
      try { sql.exec(`DELETE FROM review_items WHERE video_key = ?`, oldest.key); } catch (_) {}
    }
    curSum = Math.max(0, curSum - Number(oldest.size || 0));
  }
  for (let i = 0, off = 0; off < buf.byteLength; i++, off += SQLITE_CHUNK_BYTES) {
    sql.exec(`INSERT INTO video_chunks (key, idx, data) VALUES (?, ?, ?)`, key, i, buf.subarray(off, Math.min(off + SQLITE_CHUNK_BYTES, buf.byteLength)));
  }
  sql.exec(`INSERT INTO video_files (key, mime_type, size, created_at) VALUES (?, ?, ?, ?)`, key, mimeType, buf.byteLength, now);
  return { storage: 'sqlite', size: buf.byteLength };
}

async function serveReviewMedia(request, env, sql, key) {
  if (!isReviewKey(key)) return json({ ok: false, error: 'Forbidden media key' }, 403);
  const rangeHdr = request.headers.get('Range') || '';
  const rm = /^bytes=(\d+)-(\d*)$/i.exec(rangeHdr.trim());

  if (env?.MUSE_FILES) {
    const head = await env.MUSE_FILES.head(key);
    if (head) {
      const total = head.size;
      const start = rm ? Number(rm[1]) : 0;
      const end = rm && rm[2] ? Math.min(Number(rm[2]), total - 1) : Math.max(0, total - 1);
      if (rm && (start >= total || end < start)) return new Response(null, { status: 416, headers: { ...cors(), 'Content-Range': `bytes */${total}` } });
      const length = total > 0 ? end - start + 1 : 0;
      const obj = request.method === 'HEAD' ? null : await env.MUSE_FILES.get(key, rm ? { range: { offset: start, length } } : undefined);
      const h = new Headers({ ...cors(), 'Content-Type': sanitizeServedMime(head.httpMetadata?.contentType), 'Content-Security-Policy': "default-src 'none'; sandbox", 'Accept-Ranges': 'bytes', 'Content-Length': String(length), 'Cache-Control': 'public, max-age=3600' });
      if (rm) h.set('Content-Range', `bytes ${start}-${end}/${total}`);
      return new Response(obj?.body || null, { status: rm ? 206 : 200, headers: h });
    }
  }
  if (!sql) return json({ ok: false, error: 'Media not found' }, 404);
  const meta = [...sql.exec(`SELECT mime_type, size FROM video_files WHERE key = ?`, key)][0];
  if (!meta) return json({ ok: false, error: 'Media not found' }, 404);
  const total = Number(meta.size || 0);
  const start = rm ? Number(rm[1]) : 0;
  const end = rm && rm[2] ? Math.min(Number(rm[2]), total - 1) : Math.max(0, total - 1);
  if (rm && (start >= total || end < start)) return new Response(null, { status: 416, headers: { ...cors(), 'Content-Range': `bytes */${total}` } });
  const length = total > 0 ? end - start + 1 : 0;
  const h = new Headers({ ...cors(), 'Content-Type': sanitizeServedMime(meta.mime_type), 'Content-Security-Policy': "default-src 'none'; sandbox", 'Accept-Ranges': 'bytes', 'Content-Length': String(length) });
  if (rm) h.set('Content-Range', `bytes ${start}-${end}/${total}`);
  if (request.method === 'HEAD' || length === 0) return new Response(null, { status: rm ? 206 : 200, headers: h });
  let idx = Math.floor(start / SQLITE_CHUNK_BYTES);
  const lastIdx = Math.floor(end / SQLITE_CHUNK_BYTES);
  const stream = new ReadableStream({
    pull(c) {
      if (idx > lastIdx) return c.close();
      const row = [...sql.exec(`SELECT data FROM video_chunks WHERE key = ? AND idx = ?`, key, idx)][0];
      if (!row?.data) return c.close();
      const chunk = row.data instanceof Uint8Array ? row.data : new Uint8Array(row.data);
      const base = idx * SQLITE_CHUNK_BYTES;
      c.enqueue(chunk.subarray(idx === Math.floor(start / SQLITE_CHUNK_BYTES) ? start - base : 0, idx === lastIdx ? end - base + 1 : chunk.byteLength));
      idx++;
    }
  });
  return new Response(stream, { status: rm ? 206 : 200, headers: h });
}

export async function handleReviewRequest(request, env, ctx) {
  const u = new URL(request.url);
  if (!u.pathname.startsWith('/api/v1/review/')) return null;
  if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors() });

  const sql = ctx.sql;
  initReviewSchema(sql);
  const room = request.headers.get('X-Flow-Room') || u.searchParams.get('room') || 'singleton';
  const secret = ctx.secret || env?.MUSE_API_TOKEN || '';
  if (!secret) return json({ ok: false, error: 'Review signing secret unavailable' }, 500);
  const mediaUrl = async (k) => (k ? await buildSignedMediaUrl(u.origin, room, k, secret) : '');

  if (u.pathname.startsWith('/api/v1/review/media/') && (request.method === 'GET' || request.method === 'HEAD')) {
    const key = decodeURIComponent(u.pathname.slice('/api/v1/review/media/'.length));
    if (!isReviewKey(key)) return json({ ok: false, error: 'Forbidden media key' }, 403);
    const sigOk = await verifyMediaSig(u, key, room, secret);
    if (!sigOk && !ctx.isAuthed) return json({ ok: false, error: 'Forbidden: invalid or expired media signature' }, 403);
    return serveReviewMedia(request, env, sql, key);
  }
  if (u.pathname === '/api/v1/review/sign-upload' && request.method === 'POST') {
    if (!ctx.isAuthed) return json({ ok: false, error: 'Unauthorized' }, 401);
    const body = await request.json().catch(() => ({}));
    return json(await createSignedReviewUpload(u.origin, room, body, secret, sql));
  }
  if (u.pathname === '/api/v1/review/upload' && request.method === 'PUT') {
    const ok = ctx.isAuthed || (await verifyUploadSig(u, secret, sql, true));
    if (!ok) return json({ ok: false, error: 'Invalid or expired upload signature' }, 401);
    const batch = safeSeg(u.searchParams.get('batch'), new Date().toISOString().slice(0, 10));
    const slot = safeSeg(u.searchParams.get('slot'), 'S01');
    const prev = [...sql.exec(`SELECT COALESCE(MAX(version), 0) AS v FROM review_items WHERE room = ? AND batch = ? AND slot = ?`, room, batch, slot)][0];
    const version = Number(prev?.v || 0) + 1;
    const ts = Date.now();
    const key = `review/videos/${batch}/${slot}_v${version}_${ts}.mp4`;
    const mimeType = sanitizeMediaMime(request.headers.get('Content-Type'), 'video');
    const stored = await storeObject(env, sql, key, request, mimeType);
    const id = `${batch}_${slot}_v${version}_${ts}`;
    const expiresAt = ts + REVIEW_TTL_MS;
    sql.exec(
      `INSERT INTO review_items (id, room, batch, slot, version, title, account, prompt, video_key, mime_type, size, storage, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      id, room, batch, slot, version, u.searchParams.get('title') || '', u.searchParams.get('account') || '', u.searchParams.get('prompt') || '', key, mimeType, stored.size, stored.storage, ts, expiresAt
    );
    return json({ ok: true, id, batch, slot, version, cloudVideoUrl: await mediaUrl(key), expiresAt });
  }
  if (u.pathname === '/api/v1/review/asset' && request.method === 'PUT') {
    const ok = ctx.isAuthed || (await verifyUploadSig(u, secret, sql, false));
    if (!ok) return json({ ok: false, error: 'Invalid or expired asset signature' }, 401);
    const batch = safeSeg(u.searchParams.get('batch'));
    const slot = safeSeg(u.searchParams.get('slot'));
    const kind = u.searchParams.get('kind') === 'sprite' ? 'sprite' : 'thumb';
    const latest = [...sql.exec(`SELECT id, version FROM review_items WHERE room = ? AND batch = ? AND slot = ? ORDER BY version DESC LIMIT 1`, room, batch, slot)][0];
    const ver = Number(latest?.version || 1);
    const key = `review/${kind === 'sprite' ? 'sprites' : 'thumbs'}/${batch}/${slot}_v${ver}_${Date.now()}.webp`;
    const assetMime = sanitizeMediaMime(request.headers.get('Content-Type'), 'asset');
    await storeObject(env, sql, key, request, assetMime);
    if (latest) sql.exec(`UPDATE review_items SET ${kind === 'sprite' ? 'sprite_key' : 'thumb_key'} = ? WHERE id = ?`, key, latest.id);
    return json({ ok: true, kind, key, url: await mediaUrl(key) });
  }
  if (u.pathname === '/api/v1/review/list' && request.method === 'GET') {
    if (!ctx.isAuthed) return json({ ok: false, error: 'Unauthorized' }, 401);
    const cutoff = Date.now() - REVIEW_TTL_MS;
    const rows = [...sql.exec(`SELECT * FROM review_items WHERE room = ? AND created_at >= ? ORDER BY created_at DESC LIMIT 500`, room, cutoff)];
    const items = await Promise.all(rows.map(async (r) => ({
      id: r.id, batch: r.batch, slot: r.slot, version: r.version, title: r.title, account: r.account, prompt: r.prompt,
      size: r.size, storage: r.storage, createdAt: r.created_at, expiresAt: r.expires_at,
      cloudVideoUrl: await mediaUrl(r.video_key), thumbUrl: await mediaUrl(r.thumb_key), spriteUrl: await mediaUrl(r.sprite_key)
    })));
    if (u.searchParams.get('group') === 'batch') {
      const grouped = {};
      for (const it of items) (grouped[it.batch] ||= []).push(it);
      return json({ ok: true, grouped, total: items.length });
    }
    return json({ ok: true, items, total: items.length });
  }
  return json({ ok: false, error: 'Not found' }, 404);
}
