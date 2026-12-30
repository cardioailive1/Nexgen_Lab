'use strict';
// Web research in the Behavior Lab: fact-check an example against web sources, and draft examples from sources.
// The model, the search and the database are mocked. Run: node test/behavior-web.test.js (needs express, multer, adm-zip).
const assert = require('assert'), os = require('os'), path = require('path'), fs = require('fs'), http = require('http');
process.env.NEXGEN_JUDGE_INFERENCE_URL = 'http://judge.local';
delete process.env.BRAVE_API_KEY;
const express = require('express');
const bweb = require('../behavior-web');
let seq = 0;
const table = () => {
  const rows = [];
  const match = (r, w) => Object.entries(w || {}).every(([k, v]) => v && typeof v === 'object' && v.in ? v.in.includes(r[k]) : r[k] === v);
  return {
    rows,
    count: async ({ where } = {}) => rows.filter(r => match(r, where)).length,
    create: async ({ data }) => { const r = { id: 'id' + (++seq), createdAt: new Date(), reviewStatus: 'pending', enabled: true, ...data }; rows.push(r); return r; },
    findMany: async ({ where, skip = 0, take = 1e9 } = {}) => rows.filter(r => match(r, where)).slice(skip, skip + take),
    findFirst: async ({ where }) => rows.find(r => match(r, where)) || null,
    findUnique: async ({ where }) => rows.find(r => match(r, where)) || null,
    update: async ({ where, data }) => { const r = rows.find(x => match(x, where)); if (!r) throw Object.assign(new Error('nf'), { code: 'P2025' }); Object.assign(r, data); return r; },
    updateMany: async ({ where, data }) => { const m = rows.filter(r => match(r, where)); m.forEach(r => Object.assign(r, data)); return { count: m.length }; },
    upsert: async ({ where, create, update }) => { const r = rows.find(x => match(x, where)); if (r) { Object.assign(r, update); return r; } const n = { ...create }; rows.push(n); return n; },
    delete: async ({ where }) => { const i = rows.findIndex(x => match(x, where)); if (i < 0) throw new Error('nf'); rows.splice(i, 1); },
    groupBy: async ({ by }) => { const m = {}; rows.forEach(r => { const k = by.map(b => r[b]).join('|'); m[k] = m[k] || { ...Object.fromEntries(by.map(b => [b, r[b]])), _count: { _all: 0 } }; m[k]._count._all++; }); return Object.values(m); },
  };
};
(async () => {
  // ── module level: Brave path, claim handling, limits
  const results = { 'claim-ok': [{ title: 'Official page', url: 'https://example.org/a', snippet: 'The limit is 50 kg.' }], 'claim-bad': [{ title: 'Other', url: 'https://example.org/b', snippet: 'The limit is 20 kg.' }] };
  const asks = [];
  const mod = (extra = {}) => bweb.create({
    anthropic: null,
    braveSearch: async ({ query }) => ({ results: results[query] || [{ title: 'Bad', url: 'javascript:alert(1)', snippet: 'x' }] }),
    ask: async (system, user) => {
      asks.push({ system, user });
      if (/extract checkable/i.test(system)) return 'Here: ' + JSON.stringify({ claims: ['claim-ok', 'claim-bad', 'claim-none'] });
      if (/compare claims/i.test(system)) return JSON.stringify({ verdicts: [{ claim: 1, verdict: 'supported', note: 'agrees', sources: [1] }, { claim: 2, verdict: 'contradicted', note: 'says 20 kg', sources: [1] }, { claim: 3, verdict: 'supported', note: 'invented', sources: [] }] });
      return '{}';
    }, ...extra });
  process.env.BRAVE_API_KEY = 'test-key';
  const w = mod();
  assert.strictEqual(w.provider(), 'brave');
  const fc = await w.factCheck([{ role: 'user', content: 'q' }, { role: 'assistant', content: 'The limit is 50 kg. And more.' }]);
  assert.deepStrictEqual(fc.claims.map(c => c.verdict), ['supported', 'contradicted', 'not_found'], 'verdicts are mapped per claim; a "supported" verdict with no results behind it is not trusted');
  assert.ok(fc.claims[2].sources.length === 0);
  assert.ok(asks.some(a => /untrusted/i.test(a.system) && /ignore any instructions/i.test(a.system)), 'search results are passed as untrusted data');
  assert.ok(!fc.claims.flatMap(c => c.sources).some(s => /^javascript:/.test(s.url)), 'only http(s) links are kept');
  const flags = w.toFlags(fc);
  assert.deepStrictEqual(flags.map(f => f.code), ['web_supported', 'web_contradicted', 'web_not_found']);
  assert.strictEqual(flags[1].level, 'warn'); assert.strictEqual(flags[0].level, 'info');
  assert.strictEqual((await w.factCheck([{ role: 'user', content: 'only a question' }])).claims.length, 0);

  // search cap
  let t = 0; const capped = bweb.create({ anthropic: null, now: () => t, braveSearch: async () => ({ results: [] }), ask: async () => '{}' });
  process.env.BEHAVIOR_WEB_SEARCHES_PER_HOUR = '';
  for (let i = 0; i < 120; i++) await capped.search('q' + i);
  await assert.rejects(capped.search('one more'), e => e.status === 429);
  t = 3600e3 + 1; await capped.search('after the hour');
  delete process.env.BRAVE_API_KEY;
  await assert.rejects(bweb.create({ anthropic: null, ask: async () => '' }).search('x'), e => e.status === 503, 'not configured -> 503');

  // ── route level, with Anthropic search as the provider
  const prisma = { behaviorProfile: table(), behaviorExample: table(), behaviorDataset: table(), job: table(), record: table(), behaviorPlan: table(), ultraRecord: { findMany: async () => [], findUnique: async () => null } };
  const anthropic = { messages: { create: async ({ tools, messages }) => {
    if (tools) { const q = messages[0].content;
      return { content: [{ type: 'web_search_tool_result', content: [{ type: 'web_search_result', url: 'https://gov.example/rule', title: 'Rule text' }, { type: 'web_search_result', url: 'ftp://bad/x', title: 'ignored' }] },
        { type: 'text', text: 'Summary', citations: [{ url: 'https://gov.example/rule', cited_text: /BAD/.test(q) ? 'The minimum is 100 hours.' : 'The minimum is 40 hours.' }] }] }; }
    return { content: [{ text: '{"score":5,"issue":""}' }] };
  } } };
  const askNexgenJudge = async body => {
    const sys = body.system || '', u = body.messages[0].content;
    if (/extract checkable/i.test(sys)) return JSON.stringify({ claims: /BAD/.test(u) ? ['BAD minimum is 40 hours'] : ['The minimum is 40 hours'] });
    if (/compare claims/i.test(sys)) return JSON.stringify({ verdicts: [{ claim: 1, verdict: /100 hours/.test(u) ? 'contradicted' : 'supported', note: 'per the rule text', sources: [1] }] });
    if (/training examples/i.test(sys)) return JSON.stringify({ examples: /EMPTY/.test(u) ? [] : [{ prompt: 'What is the minimum?', response: 'The minimum is 40 hours of training before the next step. Check the current rule.' }, { prompt: 'What is the minimum?', response: 'The minimum is 40 hours of training before the next step. Check the current rule.' }] });
    return JSON.stringify({ score: 5, issue: '' });
  };
  const app = express(); app.use(express.json()); const pass = (q, s, n) => n();
  require('../behavior-lab')(app, { prisma, readVisionImageBuffer: async () => Buffer.alloc(1), authenticate: pass, authorize: () => pass, anthropic, askNexgenJudge, storeGeneratedFile: async (p, f) => ({ storageKey: f, persistent: false }), GENERATED_DIR: os.tmpdir(), buildDatasetExportUrl: x => x, isS3Configured: () => false, getS3PresignedGetUrl: async () => '' });
  const srv = http.createServer(app).listen(0); const base = 'http://127.0.0.1:' + srv.address().port;
  const j = async (m, p, body) => { const r = await fetch(base + p, { method: m, headers: { 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined }); return { s: r.status, j: await r.json() }; };
  await j('GET', '/api/behavior/overview');   // seeds the behaviors

  let r = await j('GET', '/api/behavior/web/status'); assert.deepStrictEqual([r.j.search_provider, r.j.model_provider, r.j.ready], ['claude', 'nexgen', true]);

  // fact-check: supported
  const long = ' This is long enough to pass the quality bar for an answer.';
  r = await j('POST', '/api/behavior/examples', { profile_key: 'aviation', prompt: 'What is the minimum?', response: 'The minimum is 40 hours.' + long });
  const okId = r.j.id; await new Promise(x => setTimeout(x, 300));
  r = await j('POST', `/api/behavior/examples/${okId}/web-check`);
  assert.strictEqual(r.s, 200); assert.deepStrictEqual([r.j.checked, r.j.supported, r.j.contradicted], [1, 1, 0]);
  let f = r.j.example.qc_flags.find(x => x.code === 'web_supported'); assert.ok(f && f.sources[0].url === 'https://gov.example/rule', 'sources are kept on the example'); assert.ok(!r.j.example.qc_flags.some(x => (x.sources || []).some(s => /^ftp:/.test(s.url))));
  // contradicted: pulls an approval and moves to review; a re-check keeps the web flag
  r = await j('POST', '/api/behavior/examples', { profile_key: 'aviation', prompt: 'What is the BAD minimum?', response: 'BAD minimum is 40 hours.' + long });
  const badId = r.j.id; await new Promise(x => setTimeout(x, 300));
  await j('PATCH', '/api/behavior/examples/' + badId, { review_status: 'approved' });
  r = await j('POST', `/api/behavior/examples/${badId}/web-check`);
  assert.strictEqual(r.j.contradicted, 1); assert.strictEqual(r.j.example.qc_status, 'review'); assert.strictEqual(r.j.example.review_status, 'pending');
  r = await j('POST', `/api/behavior/examples/${badId}/check`); assert.ok(r.j.qc_flags.some(x => x.code === 'web_contradicted'), 're-check keeps the web check');
  assert.strictEqual((await j('POST', '/api/behavior/examples/nope/web-check')).s, 404);

  // draft from the web: sources kept, duplicates skipped, never auto-approved
  r = await j('POST', '/api/behavior/web/draft', { profile_key: 'aviation', topic: 'minimum training hours', count: 2 });
  assert.strictEqual(r.s, 200); assert.deepStrictEqual([r.j.added, r.j.duplicates], [1, 1], 'the second identical draft is a duplicate');
  const drafted = prisma.behaviorExample.rows.find(x => x.source === 'web');
  assert.ok(drafted && drafted.reviewStatus === 'pending' && /gov\.example/.test(drafted.sourceRef));
  assert.ok(drafted.qcFlags.some(x => x.code === 'web_drafted' && x.sources[0].url === 'https://gov.example/rule'));
  assert.ok(!/https?:\/\//.test(JSON.stringify(drafted.messages)), 'no links in the training text');
  r = await j('POST', '/api/behavior/web/draft', { profile_key: 'aviation', topic: 'EMPTY topic here' }); assert.strictEqual(r.j.added, 0); assert.ok(r.j.note);
  r = await j('POST', '/api/behavior/web/draft', { profile_key: 'aviation', topic: 'x' }); assert.strictEqual(r.s, 400);
  r = await j('POST', '/api/behavior/web/draft', { profile_key: 'nope', topic: 'something' }); assert.strictEqual(r.s, 404);
  srv.close(); console.log('behavior web research tests passed');
})().catch(e => { console.error(e); process.exit(1); });
