// Plan limits: request rate, concurrency, output size, and Console usage windows (5-hour + weekly).
// All numbers are PLACEHOLDERS to be tuned after load testing (pro-hf-container/loadtest.py).
'use strict';
const HOUR = 3600e3;
const TIER_WEIGHT = { flash: 1, pro: 3, ultra: 8 };           // usage points per 1,000 tokens
const PLAN_LIMITS = {
  free:       { rpm: 10,  concurrent: 1, maxTokens: 1024, tiers: ['flash'],                 w5h: 40,    wWeek: 200 },
  flash:      { rpm: 10,  concurrent: 1, maxTokens: 1024, tiers: ['flash'],                 w5h: 40,    wWeek: 200 },   // legacy
  pro:        { rpm: 30,  concurrent: 2, maxTokens: 4096, tiers: ['flash', 'pro'],          w5h: 400,   wWeek: 4000 },
  max:        { rpm: 60,  concurrent: 4, maxTokens: 4096, tiers: ['flash', 'pro', 'ultra'], w5h: 2000,  wWeek: 20000 },
  ultra:      { rpm: 120, concurrent: 8, maxTokens: 4096, tiers: ['flash', 'pro', 'ultra'], w5h: null,  wWeek: 40000 },
  team:       { rpm: 60,  concurrent: 4, maxTokens: 4096, tiers: ['flash', 'pro', 'ultra'], w5h: 600,   wWeek: 6000 },
  enterprise: { rpm: 300, concurrent: 16, maxTokens: 4096, tiers: ['flash', 'pro', 'ultra'], w5h: null, wWeek: null },
};
// Longest reply per call. Paid plans default to 4,096. Set NEXGEN_MAX_OUTPUT_TOKENS (1,024 to 32,768) to allow longer replies
// on paid plans, ONLY after the model endpoint allows them too (its MAX_TOKENS_CAP and MAX_MODEL_LEN). Free stays at 1,024.
const outputCap = (env = process.env) => { const n = Math.floor(Number(env.NEXGEN_MAX_OUTPUT_TOKENS)); return Number.isFinite(n) && n >= 1024 ? Math.min(n, 32768) : 4096; };
const limitsFor = (plan, env = process.env) => {
  const L = PLAN_LIMITS[plan] || PLAN_LIMITS.free;
  return L.maxTokens > 1024 ? { ...L, maxTokens: outputCap(env) } : L;
};
const pointsFor = (tier, inTok, outTok) => ((inTok || 0) + (outTok || 0)) / 1000 * (TIER_WEIGHT[tier] || 1);

// In-memory per-organization counters (one server instance; move to Redis if we scale out).
const hits = new Map();      // orgId -> [timestamps in last 60 s]
const inflight = new Map();  // orgId -> count
function checkRate(orgId, plan, now = Date.now()) {
  const L = limitsFor(plan);
  const arr = (hits.get(orgId) || []).filter(t => now - t < 60e3);
  if (arr.length >= L.rpm) return { ok: false, retryAfter: Math.max(1, Math.ceil((arr[0] + 60e3 - now) / 1000)), why: `Too many requests (limit ${L.rpm} per minute on your plan).` };
  if ((inflight.get(orgId) || 0) >= L.concurrent) return { ok: false, retryAfter: 2, why: `Too many requests running at once (limit ${L.concurrent} on your plan).` };
  arr.push(now); hits.set(orgId, arr);
  return { ok: true };
}
function acquire(orgId) { inflight.set(orgId, (inflight.get(orgId) || 0) + 1); }
function release(orgId) { const n = (inflight.get(orgId) || 1) - 1; if (n <= 0) inflight.delete(orgId); else inflight.set(orgId, n); }

// Usage windows from stored events. Returns [{name, limit, used, resetsAt}] for the windows the plan has.
async function usageWindows(prisma, orgId, plan, now = Date.now()) {
  const L = limitsFor(plan);
  const defs = [['5h', 5 * HOUR, L.w5h], ['week', 168 * HOUR, L.wWeek]];
  const out = [];
  for (const [name, span, limit] of defs) {
    if (limit == null) continue;
    const since = new Date(now - span);
    const agg = await prisma.usageEvent.aggregate({ where: { organizationId: orgId, source: 'console', createdAt: { gte: since } }, _sum: { points: true }, _min: { createdAt: true } });
    const used = agg._sum.points || 0;
    const first = agg._min.createdAt ? agg._min.createdAt.getTime() : now;
    out.push({ name, limit, used: Math.round(used * 100) / 100, resetsAt: new Date(first + span).toISOString() });
  }
  return out;
}
module.exports = { outputCap, PLAN_LIMITS, TIER_WEIGHT, limitsFor, pointsFor, checkRate, acquire, release, usageWindows, _reset(){ hits.clear(); inflight.clear(); } };
