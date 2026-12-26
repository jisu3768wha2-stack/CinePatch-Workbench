# Muse 审片台云端直传 + 3天自动清理 · 主工程合并指南

> 本目录仅包含本地待审模块，**未执行任何云端部署**。确认后按以下 3 步接入主工程。

## 1. 接入 `tools/mcp-worker/worker.js`（3 行代码）

1. **顶部导入模块并合并 MCP 工具表**：
```js
import { REVIEW_MCP_TOOLS, handleReviewRequest, createSignedReviewUpload, purgeExpiredReviewMedia } from './review-hub-module.js';
// 在 MCP_TOOLS 末尾追加: ...REVIEW_MCP_TOOLS
```

2. **在 Durable Object `fetch(request)` 路由入口最前面拦截 `/api/v1/review/*`**：
```js
const reviewResp = await handleReviewRequest(request, this.env, { sql: this.ctx.storage?.sql, secret: this.getOrCreateSecret('fileSecret'), isAuthed });
if (reviewResp) return reviewResp;
```

3. **在 MCP `tools/call` 分发处处理 `bam_get_review_upload_url`**，并在 Worker 默认导出对象增加 `scheduled` 定时清理：
```js
// tools/call 内:
if (name === 'bam_get_review_upload_url') return createSignedReviewUpload(origin, room, args, this.getOrCreateSecret('fileSecret'), this.ctx.storage?.sql);

// export default { fetch, async scheduled(event, env, ctx) { ... } }
async scheduled(_event, env, ctx) {
  ctx.waitUntil(purgeExpiredReviewMedia(env, null)); // 清理 R2 review/*；DO SQLite 同步清理可调用各 room DO
}
```

## 2. 配置 Cron 触发器（每 6 小时清理一次）

在 `wrangler.toml`（或 `src/cf-deployer.js` 的 Worker cron 配置）加入：
```toml
[triggers]
crons = ["0 */6 * * *"]
```

## 3. 配置 R2 3天生命周期规则（`src/cf-deployer.js`）

导入 `R2_LIFECYCLE_3DAY_RULE` 并调用 Cloudflare R2 Bucket Lifecycle API：
```js
import { R2_LIFECYCLE_3DAY_RULE } from '../tools/mcp-worker/review-hub-module.js';
// PUT /accounts/{accountId}/r2/buckets/{bucketName}/lifecycle
// Body: { rules: [R2_LIFECYCLE_3DAY_RULE] }
```
> 安全边界：`R2_LIFECYCLE_3DAY_RULE` 仅匹配 `prefix: "review/"`，`purgeExpiredReviewMedia` 显式跳过 `__software_update__/`，绝不影响云端热更新包。
