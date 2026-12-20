'use strict';
// Route-level test with an in-memory prisma stand-in. Run: node test/behavior-lab.test.js (needs express + multer installed).
const assert = require('assert'), os = require('os'), path = require('path'), fs = require('fs'), http = require('http');
process.env.NEXGEN_JUDGE_INFERENCE_URL = 'http://judge.local';
const express = require('express');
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
    delete: async ({ where }) => { const i = rows.findIndex(x => match(x, where)); if (i < 0) throw new Error('nf'); rows.splice(i, 1); },
    groupBy: async ({ by }) => { const m = {}; rows.forEach(r => { const k = by.map(b => r[b]).join('|'); m[k] = m[k] || { ...Object.fromEntries(by.map(b => [b, r[b]])), _count: { _all: 0 } }; m[k]._count._all++; }); return Object.values(m); },
  };
};
const prisma = { behaviorProfile: table(), behaviorExample: table(), behaviorDataset: table(), job: table(), record: table() };
const anthropic = { messages: { create: async ({ messages }) => {
  const t = messages[0].content;
  const score = /JUDGE_LOW/.test(t) ? 1 : /JUDGE_MID/.test(t) ? 3 : 5;
  return { content: [{ text: JSON.stringify({ score, issue: score < 5 ? 'meh' : '' }) }] };
} } };
const GEN = fs.mkdtempSync(path.join(os.tmpdir(), 'bl-'));
const app = express(); app.use(express.json());
const pass = (q, s, n) => n();
require('../behavior-lab')(app, { prisma, authenticate: pass, authorize: () => pass, anthropic, askNexgenJudge: async body => { global.__nexgenCalls = (global.__nexgenCalls || 0) + 1; const t = body.messages[0].content; return 'Sure: ' + JSON.stringify({ score: /JUDGE_LOW/.test(t) ? 1 : /JUDGE_MID/.test(t) ? 3 : 5, issue: '' }); }, storeGeneratedFile: async (p, f) => ({ storageKey: f, persistent: false }), GENERATED_DIR: GEN, buildDatasetExportUrl: t => 'https://x/api/jobs/dataset/' + t, isS3Configured: () => false, getS3PresignedGetUrl: async () => '' });

const long = ' This is a long enough answer to pass the quality bar.';
(async () => {
  const srv = http.createServer(app).listen(0); const base = 'http://127.0.0.1:' + srv.address().port;
  const call = async (m, p, b) => { const r = await fetch(base + p, { method: m, headers: { 'Content-Type': 'application/json' }, body: b ? JSON.stringify(b) : undefined }); return { s: r.status, j: await r.json().catch(() => ({})) }; };
  let r = await call('GET', '/api/behavior/overview'), ov;
  assert.strictEqual(r.s, 200); assert.strictEqual(r.j.behaviors.length, 5);
  assert.ok(r.j.behaviors.find(b => b.key === 'clinical').requires_expert);

  r = await call('POST', '/api/behavior/examples', { profile_key: 'chat', prompt: 'What is DNS?', response: 'DNS maps names to IP addresses.' + long });
  assert.strictEqual(r.s, 201); assert.strictEqual(r.j.qc_status, 'unchecked');   // judge runs in the background
  const id1 = r.j.id;
  const waitFor = async (id, st) => { for (let i = 0; i < 60; i++) { const x = prisma.behaviorExample.rows.find(e => e.id === id); if (x.qcStatus === st) return x; await new Promise(r => setTimeout(r, 50)); } throw new Error('never reached ' + st + ' for ' + id); };
  const x1 = await waitFor(id1, 'passed'); assert.strictEqual(x1.qcScore, 100);
  assert.strictEqual((await call('POST', '/api/behavior/examples', { profile_key: 'chat', prompt: 'What is DNS?', response: 'DNS maps names to IP addresses.' + long })).s, 409);
  r = await call('POST', '/api/behavior/examples', { profile_key: 'chat', prompt: 'hi', response: 'no' });
  assert.strictEqual(r.j.qc_status, 'failed');   // rule failure is immediate, no judge call
  assert.strictEqual((await call('PATCH', '/api/behavior/examples/' + r.j.id, { review_status: 'approved' })).s, 400);
  assert.strictEqual((await call('POST', '/api/behavior/examples', { profile_key: 'nope', prompt: 'a', response: 'b' })).s, 404);

  // judge outcomes, approval gating, edit resets, re-check
  r = await call('POST', '/api/behavior/examples', { profile_key: 'chat', prompt: 'Explain TCP', response: 'JUDGE_LOW TCP is a protocol that provides reliable ordered delivery of bytes.' });
  assert.strictEqual((await waitFor(r.j.id, 'failed')).qcScore, 0);
  const low = r.j.id;
  assert.strictEqual((await call('PATCH', '/api/behavior/examples/' + low, { review_status: 'approved' })).s, 400);
  r = await call('POST', '/api/behavior/examples', { profile_key: 'chat', prompt: 'Explain UDP', response: 'JUDGE_MID UDP is a connectionless protocol that sends datagrams without guarantees.' });
  assert.strictEqual((await waitFor(r.j.id, 'review')).qcScore, 50);
  const mid = r.j.id;
  assert.strictEqual((await call('PATCH', '/api/behavior/examples/' + mid, { review_status: 'approved' })).s, 200);
  r = await call('PATCH', '/api/behavior/examples/' + mid, { messages: [{ role: 'user', content: 'Explain UDP' }, { role: 'assistant', content: 'UDP is a connectionless protocol that sends datagrams without delivery guarantees.' }] });
  assert.deepStrictEqual([r.j.qc_status, r.j.review_status], ['unchecked', 'pending']);   // edit resets check + approval
  await waitFor(mid, 'passed');
  assert.strictEqual((await call('POST', '/api/behavior/examples/' + mid + '/check')).j.qc_status, 'passed');
  assert.strictEqual((await call('POST', '/api/behavior/check-bulk', { profile_key: 'chat' })).j.queued >= 2, true);
  await waitFor(mid, 'passed');
  ov = await call('GET', '/api/behavior/overview'); assert.ok(ov.j.qc && ov.j.ai_judge === true);
  assert.strictEqual(ov.j.judge_provider, 'nexgen'); assert.ok(global.__nexgenCalls >= 4, 'NexGen judge was used');
  await call('DELETE', '/api/behavior/examples/' + low); await call('DELETE', '/api/behavior/examples/' + mid);

  // multipart import (jsonl)
  const fd = new FormData(); fd.append('profile_key', 'code');
  fd.append('file', new Blob([['{"prompt":"Reverse a string in Python","response":"Use slicing: s[::-1].' + long + '"}', '{"prompt":"Reverse a string in Python","response":"Use slicing: s[::-1].' + long + '"}', 'not json'].join('\n')]), 'x.jsonl');
  let imp = await (await fetch(base + '/api/behavior/import', { method: 'POST', body: fd })).json();
  assert.strictEqual(imp.error && imp.error.startsWith('Could not read'), true);
  const fd2 = new FormData(); fd2.append('profile_key', 'code');
  fd2.append('file', new Blob(['prompt,response\n"Reverse a string in Python","Use slicing: s[::-1].' + long + '"\n"Reverse a string in Python","Use slicing: s[::-1].' + long + '"\n']), 'x.csv');
  imp = await (await fetch(base + '/api/behavior/import', { method: 'POST', body: fd2 })).json();
  assert.deepStrictEqual([imp.rows, imp.added, imp.duplicates], [2, 1, 1]);

  for (const e of prisma.behaviorExample.rows) if (e.qcStatus === 'unchecked') await waitFor(e.id, 'passed');
  // approvals: clinical blocked, chat/code allowed
  assert.strictEqual((await call('POST', '/api/behavior/approve-passed', { profile_key: 'clinical' })).s, 403);
  assert.strictEqual((await call('POST', '/api/behavior/approve-passed', { profile_key: 'chat' })).j.approved, 1);
  assert.strictEqual((await call('POST', '/api/behavior/approve-passed', { profile_key: 'code' })).j.approved, 1);

  r = await call('POST', '/api/behavior/preprocess', { options: { val_fraction: 0 } });
  assert.strictEqual(r.s, 200); assert.strictEqual(r.j.stats.kept, 2); assert.strictEqual(r.j.sample[0].system.startsWith('You are NexGen'), true);
  r = await call('POST', '/api/behavior/datasets', { name: 'test', options: { val_fraction: 0 } });
  assert.strictEqual(r.s, 201);
  const ds = r.j.id;
  const body = fs.readFileSync(path.join(GEN, fs.readdirSync(GEN).find(f => f.endsWith('train.jsonl')))).toString().trim().split('\n').map(JSON.parse);
  assert.strictEqual(body.length, 2); assert.ok(body[0].domain && body[0].messages && body[0].system);

  assert.strictEqual((await call('POST', `/api/behavior/datasets/${ds}/train`, { tier: 'ultra' })).s, 400);
  r = await call('POST', `/api/behavior/datasets/${ds}/train`, { tier: 'flash', epochs: 2 });
  assert.strictEqual(r.s, 201);
  const job = prisma.job.rows[0];
  assert.strictEqual(job.datasetFormat, 'jsonl'); assert.strictEqual(job.domainsIncluded[0], 'behavior:' + ds); assert.strictEqual(job.recordCount, 2);
  assert.strictEqual((await call('POST', `/api/behavior/datasets/${ds}/train`, { tier: 'flash' })).s, 409);
  assert.strictEqual((await call('DELETE', `/api/behavior/datasets/${ds}`)).s, 409);

  // profile CRUD
  assert.strictEqual((await call('POST', '/api/behavior/profiles', { key: 'Bad Key', name: 'x', system_prompt: 'y' })).s, 400);
  assert.strictEqual((await call('POST', '/api/behavior/profiles', { key: 'legal', name: 'Legal', system_prompt: 'You are NexGen.' })).s, 201);
  assert.strictEqual((await call('PUT', '/api/behavior/profiles/legal', { system_prompt: '  ' })).s, 400);
  assert.strictEqual((await call('DELETE', '/api/behavior/profiles/chat')).s, 409);
  srv.close(); console.log('behavior lab route tests passed');
})().catch(e => { console.error(e); process.exit(1); });
