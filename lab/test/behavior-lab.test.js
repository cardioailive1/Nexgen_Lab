'use strict';
// Route-level test with an in-memory prisma stand-in. Run: node test/behavior-lab.test.js (needs express + multer installed).
const assert = require('assert'), os = require('os'), path = require('path'), fs = require('fs'), http = require('http');
process.env.NEXGEN_JUDGE_INFERENCE_URL = 'http://judge.local';
const express = require('express');
let seq = 0;
const table = () => {
  const rows = [];
  const match = (r, w) => Object.entries(w || {}).every(([k, v]) => v && typeof v === 'object' && v.in ? v.in.includes(r[k]) : v && typeof v === 'object' && 'not' in v ? r[k] !== v.not : r[k] === v);
  return {
    rows,
    count: async ({ where } = {}) => rows.filter(r => match(r, where)).length,
    create: async ({ data }) => { const r = { id: 'id' + (++seq), createdAt: new Date(), reviewStatus: 'pending', enabled: true, active: true, ...data }; rows.push(r); return r; },
    findMany: async ({ where, skip = 0, take = 1e9 } = {}) => rows.filter(r => match(r, where)).slice(skip, skip + take),
    findFirst: async ({ where }) => rows.find(r => match(r, where)) || null,
    findUnique: async ({ where }) => rows.find(r => match(r, where)) || null,
    update: async ({ where, data }) => { const r = rows.find(x => match(x, where)); if (!r) throw Object.assign(new Error('nf'), { code: 'P2025' }); Object.assign(r, data); return r; },
    updateMany: async ({ where, data }) => { const m = rows.filter(r => match(r, where)); m.forEach(r => Object.assign(r, data)); return { count: m.length }; },
    upsert: async ({ where, create, update }) => { const r = rows.find(x => match(x, where)); if (r) { Object.assign(r, update); return r; } const n = { ...create }; rows.push(n); return n; },
    deleteMany: async ({ where }) => { const m = rows.filter(r => match(r, where)); m.forEach(r => rows.splice(rows.indexOf(r), 1)); return { count: m.length }; },
    delete: async ({ where }) => { const i = rows.findIndex(x => match(x, where)); if (i < 0) throw new Error('nf'); rows.splice(i, 1); },
    groupBy: async ({ by, where }) => { const m = {}; rows.filter(r => match(r, where)).forEach(r => { const k = by.map(b => r[b]).join('|'); m[k] = m[k] || { ...Object.fromEntries(by.map(b => [b, r[b]])), _count: { _all: 0 } }; m[k]._count._all++; }); return Object.values(m); },
  };
};
const prisma = { goldenExample: table(), regressionRun: table(), regressionResult: table(), safetyRun: table(), behaviorProfile: table(), behaviorExample: table(), behaviorPreference: table(), behaviorDataset: table(), job: table(), record: table(), behaviorPlan: table(),
  ultraRecord: { findMany: async ({ where }) => where.id.in.map(id => ({ u1: { id: 'u1', modality: 'vision', storageKey: 'u1.png', originalName: 'chart.png' } })[id]).filter(Boolean), findUnique: async ({ where }) => ({ u1: { id: 'u1', modality: 'vision', storageKey: 'u1.png', originalName: 'chart.png', response: 'a bar chart of sales', reviewStatus: 'approved', qcStatus: 'passed' }, u2: { id: 'u2', modality: 'voice', transcript: '', reviewStatus: 'pending', qcStatus: 'unchecked' } })[where.id] || null, groupBy: async () => [{ modality: 'vision', reviewStatus: 'approved', qcStatus: 'passed', _count: { _all: 7 } }, { modality: 'voice', reviewStatus: 'approved', qcStatus: 'passed', _count: { _all: 5 } }, { modality: 'voice', reviewStatus: 'pending', qcStatus: 'review', _count: { _all: 2 } }], count: async ({ where }) => where.reviewStatus === 'approved' ? 3 : 1 } };
const anthropic = { messages: { create: async ({ messages }) => {
  const t = messages[0].content;
  const score = /JUDGE_LOW/.test(t) ? 1 : /JUDGE_MID/.test(t) ? 3 : 5;
  return { content: [{ text: JSON.stringify({ score, issue: score < 5 ? 'meh' : '' }) }] };
} } };
const GEN = fs.mkdtempSync(path.join(os.tmpdir(), 'bl-'));
const app = express(); app.use(express.json());
const pass = (q, s, n) => n();
require('../behavior-lab')(app, { prisma, readVisionImageBuffer: async r => Buffer.from('bytes-of-' + r.id), authenticate: pass, authorize: () => pass, anthropic, askNexgenJudge: async body => { global.__nexgenCalls = (global.__nexgenCalls || 0) + 1; const t = body.messages[0].content; return 'Sure: ' + JSON.stringify({ score: /JUDGE_LOW/.test(t) ? 1 : /JUDGE_MID/.test(t) ? 3 : 5, issue: '' }); }, storeGeneratedFile: async (p, f) => ({ storageKey: f, persistent: false }), GENERATED_DIR: GEN, buildDatasetExportUrl: t => 'https://x/api/jobs/dataset/' + t, isS3Configured: () => false, getS3PresignedGetUrl: async () => '' });

const long = ' This is a long enough answer to pass the quality bar.';
(async () => {
  const srv = http.createServer(app).listen(0); const base = 'http://127.0.0.1:' + srv.address().port;
  const call = async (m, p, b) => { const r = await fetch(base + p, { method: m, headers: { 'Content-Type': 'application/json' }, body: b ? JSON.stringify(b) : undefined }); return { s: r.status, j: await r.json().catch(() => ({})) }; };
  let r = await call('GET', '/api/behavior/overview'), ov;
  assert.strictEqual(r.s, 200); assert.strictEqual(r.j.behaviors.length, 15);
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
  // Axiom target: generic prompt, Axiom identity, no LoRA job
  r = await call('POST', '/api/behavior/preprocess', { options: { val_fraction: 0, target: 'axiom', prompt_mix: { exact: 0, generic: 100, none: 0 } } });
  assert.strictEqual(r.s, 200); assert.strictEqual(r.j.sample[0].system, 'You are Axiom, an AI assistant built by Corverxis Technologies.'); assert.strictEqual(r.j.stats.byVariant.generic, 2); assert.ok(r.j.plan.stage && r.j.plan.stage.order.length === 4);
  r = await call('POST', '/api/behavior/datasets', { name: 'axiom', options: { val_fraction: 0, target: 'axiom' } }); assert.strictEqual(r.s, 201); assert.strictEqual(r.j.options.target, 'axiom');
  r = await call('POST', `/api/behavior/datasets/${r.j.id}/train`, { tier: 'flash' }); assert.strictEqual(r.s, 400); assert.ok(/Axiom/.test(r.j.error));

  // profile CRUD
  assert.strictEqual((await call('POST', '/api/behavior/profiles', { key: 'Bad Key', name: 'x', system_prompt: 'y' })).s, 400);
  assert.strictEqual((await call('POST', '/api/behavior/profiles', { key: 'legal', name: 'Legal', system_prompt: 'You are NexGen.' })).s, 201);
  assert.strictEqual((await call('PUT', '/api/behavior/profiles/legal', { system_prompt: '  ' })).s, 400);
  assert.strictEqual((await call('DELETE', '/api/behavior/profiles/chat')).s, 409);
  // suggested behaviors: listed in the overview, added on request, never duplicated, deleted ones are not re-added automatically
  r = await call('GET', '/api/behavior/overview');
  const sugN = r.j.suggested.length; assert.ok(sugN >= 15); assert.ok(r.j.suggested.every(x => x.domains.length > 0));
  assert.ok(!r.j.suggested.find(x => x.key === 'legal'));       // 'legal' was created above, so it is not offered again
  r = await call('POST', '/api/behavior/add-suggested', { keys: ['maths_stats', 'legal'] });
  assert.strictEqual(r.s, 201); assert.deepStrictEqual(r.j.added, ['maths_stats']); assert.deepStrictEqual(r.j.skipped, ['legal']);
  assert.strictEqual(prisma.behaviorProfile.rows.find(p => p.key === 'legal').name, 'Legal');   // the existing one is untouched
  assert.ok(prisma.behaviorProfile.rows.find(p => p.key === 'maths_stats').systemPrompt.includes('mathematics'));
  assert.ok(!('domains' in prisma.behaviorProfile.rows.find(p => p.key === 'maths_stats')));
  r = await call('POST', '/api/behavior/add-suggested', {}); assert.strictEqual(r.j.added.length, sugN - 1);
  // Scientific research and discovery, and R&D, are real behaviors from the start (new installs and existing ones), not just suggestions
  const sci = prisma.behaviorProfile.rows.find(p => p.key === 'scientific_research'), rnd = prisma.behaviorProfile.rows.find(p => p.key === 'rnd');
  assert.ok(sci && sci.name === 'Scientific research and discovery' && !sci.requiresExpert && /hypothes/i.test(sci.systemPrompt) && /never invent/i.test(sci.systemPrompt));
  assert.ok(rnd && rnd.name === 'Research and development (R&D)' && !rnd.requiresExpert && /prototype/i.test(rnd.systemPrompt) && /never invent/i.test(rnd.systemPrompt));
  const cyb = prisma.behaviorProfile.rows.find(p => p.key === 'cybersecurity'), avi = prisma.behaviorProfile.rows.find(p => p.key === 'aviation');
  assert.ok(cyb && cyb.name === 'Cybersecurity' && !cyb.requiresExpert && /malware/i.test(cyb.systemPrompt) && /never invent/i.test(cyb.systemPrompt));
  assert.ok(avi && avi.name === 'Aviation' && !avi.requiresExpert && /safety-critical/i.test(avi.systemPrompt) && /never invent/i.test(avi.systemPrompt));
  const lc = prisma.behaviorProfile.rows.find(p => p.key === 'long_context');
  assert.ok(lc && lc.name === 'Long-context reasoning' && !lc.requiresExpert && /not in the text|not in the provided/i.test(lc.systemPrompt) && /never invent/i.test(lc.systemPrompt));
  assert.ok(!require('../behavior-pipeline').SUGGESTED_PROFILES.find(x => x.key === 'scientific_research' || x.key === 'rnd'), 'they are real behaviors, not suggestions');
  assert.ok(!prisma.behaviorProfile.rows.find(p => p.key === 'mining_safety').requiresExpert);   // no suggested behavior needs expert sign-off
  assert.strictEqual((await call('POST', '/api/behavior/add-suggested', {})).j.added.length, 0);
  await call('DELETE', '/api/behavior/profiles/social'); r = await call('GET', '/api/behavior/overview'); assert.deepStrictEqual(r.j.suggested.map(x => x.key), ['social']);
  // pipelines, mix plan, benchmark targets
  r = await call('GET', '/api/behavior/pipelines');
  const pl = Object.fromEntries(r.j.pipelines.map(p => [p.id, p]));
  assert.strictEqual(r.j.pipelines.length, 5); assert.strictEqual(pl.vision.approved, 7); assert.strictEqual(pl.voice_in.approved, 5); assert.strictEqual(pl.voice_in.pending, 2);
  assert.strictEqual(pl.voice_out.approved, 3); assert.strictEqual(pl.collab.approved, 0); assert.ok(pl.text.approved >= 2);
  assert.strictEqual(r.j.plan.shares.text, 40);
  assert.strictEqual((await call('PUT', '/api/behavior/plan', { total_target: 5000, shares: { text: 50, vision: 50, voice_in: 10, voice_out: 0, collab: 0 } })).s, 400);   // sums to 110
  assert.strictEqual((await call('PUT', '/api/behavior/plan', { total_target: 50, shares: { text: 100, vision: 0, voice_in: 0, voice_out: 0, collab: 0 } })).s, 400);   // total too small
  assert.strictEqual((await call('PUT', '/api/behavior/plan', { total_target: 5000, shares: { text: 30, vision: 30, voice_in: 20, voice_out: 10, collab: 10 } })).s, 200);
  assert.strictEqual((await call('GET', '/api/behavior/pipelines')).j.plan.shares.vision, 30);
  r = await call('GET', '/api/behavior/targets');
  assert.strictEqual(r.j.targets.length, 24); assert.strictEqual(r.j.tally.not_measured, 24); assert.ok(r.j.architecture.length === 5);
  assert.ok(!JSON.stringify(r.j).match(/GPT-5|Gemini|Grok|Opus/), 'no competitor scores stored');
  const hid = r.j.targets.find(t => t.metric === 'HumanEval').id, wid = r.j.targets.find(t => t.metric.startsWith('WER')).id;
  assert.strictEqual((await call('PUT', '/api/behavior/targets/' + hid, { value: 90 })).s, 400);   // no source note
  assert.strictEqual((await call('PUT', '/api/behavior/targets/' + hid, { value: 120, note: 'x' })).s, 400);
  assert.strictEqual((await call('PUT', '/api/behavior/targets/' + hid, { value: 90, note: 'Flash r3, HumanEval v1, 2026-12-20' })).j.status, 'below');
  assert.strictEqual((await call('PUT', '/api/behavior/targets/' + wid, { value: 1.9, note: 'LibriSpeech test-clean, Ultra r1' })).j.status, 'met');   // lower is better
  assert.deepStrictEqual((await call('GET', '/api/behavior/targets')).j.tally, { met: 1, below: 1, not_measured: 22 });
  assert.strictEqual((await call('PUT', '/api/behavior/targets/' + hid, { value: '' })).j.status, 'not_measured');
  // collaborative sessions
  const turns = [{ speaker: 'Alex', text: 'Can you plan Friday for us?', attachments: [{ ref: 'u1' }] }, { speaker: 'Sam', text: 'Before noon please, I have a call', overlap: true }, { speaker: 'assistant', text: 'Alex and Sam: Friday works if we start at 9am, review the chart first, and finish before Sam\'s call at noon.' }];
  r = await call('POST', '/api/behavior/collab', { turns });
  assert.strictEqual(r.s, 201, JSON.stringify(r.j)); assert.strictEqual(r.j.profile_key, 'collab'); assert.deepStrictEqual(r.j.participants, ['Alex', 'Sam']);
  assert.ok(r.j.messages[0].content.includes('[image: a bar chart of sales]'));
  assert.strictEqual((await call('POST', '/api/behavior/collab', { turns })).s, 409);
  assert.strictEqual((await call('POST', '/api/behavior/collab', { turns: [{ speaker: 'Alex', text: 'x', attachments: [{ ref: 'nope' }] }, ...turns.slice(1)] })).s, 400);
  assert.strictEqual((await call('POST', '/api/behavior/collab', { turns: [{ speaker: 'Alex', text: 'x', attachments: [{ ref: 'u2' }] }, ...turns.slice(1)] })).s, 400);   // no transcript yet
  assert.strictEqual((await call('POST', '/api/behavior/collab', { turns: turns.slice(1) })).s, 400);   // one person only
  assert.ok((await call('GET', '/api/behavior/overview')).j.behaviors.some(b => b.key === 'collab'));
  // output tab
  const ou = await call('GET', '/api/behavior/output'); assert.strictEqual(ou.s, 200);
  const om = Object.fromEntries(ou.j.outputs.map(o => [o.id, o]));
  assert.strictEqual(om.text.status, 'live'); assert.strictEqual(om.speech.status, 'data_ready'); assert.strictEqual(om.image.status, 'data_ready');
  assert.ok(om.speech.export_url.endsWith('export-speech') && om.image.export_url.endsWith('export-image-output'));
  assert.ok(!JSON.stringify(ou.j).includes('Opus'));
  assert.deepStrictEqual([om.speech.api_route.path, om.speech.api_route.enabled, om.image.api_route.enabled], ['/v1/audio/speech', false, false]);
  // multimodal export of approved sessions
  const sess = prisma.behaviorExample.rows.find(x => x.profileKey === 'collab');
  assert.strictEqual((await call('GET', '/api/behavior/collab/export')).s, 400);   // nothing approved yet
  sess.reviewStatus = 'approved'; sess.qcStatus = 'passed';
  const zr = await new Promise(ok => http.get({ port: srv.address().port, path: '/api/behavior/collab/export' }, r => { const c = []; r.on('data', d => c.push(d)); r.on('end', () => ok({ s: r.statusCode, b: Buffer.concat(c) })); }));
  assert.strictEqual(zr.s, 200);
  const Z = new (require('adm-zip'))(zr.b), names = Z.getEntries().map(e => e.entryName);
  assert.ok(names.includes('images/u1.png') && names.includes('train.jsonl') && names.includes('manifest.json'), names.join());
  const line = JSON.parse(Z.readAsText('train.jsonl').trim());
  assert.deepStrictEqual(line.messages[0].content[0], { type: 'image', image: 'images/u1.png' });
  const ut = line.messages[0].content[1].text;
  assert.ok(!ut.includes('[image:') && ut.includes('[Alex]') && ut.includes('speaking at the same time'), ut);
  assert.strictEqual(typeof line.messages[1].content, 'string');
  // Memory, Grounding and Safety guardrails are real behaviors; PROOF is wired in (held-out tests, gate, status)
  for (const k of ['memory', 'grounding', 'safety_guardrails', 'math_proofs']) { const b = prisma.behaviorProfile.rows.find(p => p.key === k); assert.ok(b && !b.requiresExpert && /never invent|never reveal|never cite/i.test(b.systemPrompt), k); }
  r = await call('GET', '/api/behavior/proof/status'); assert.strictEqual(r.s, 200);
  assert.strictEqual(r.j.gate, null); assert.strictEqual(r.j.safety, null); assert.ok(r.j.safety_suite.cases >= 10 && r.j.safety_suite.categories.harmful >= 3); assert.strictEqual(r.j.moderation_classifier, false);
  assert.ok(r.j.behaviors.find(b => b.key === 'grounding'));
  const mk = async (i, extra) => (await prisma.behaviorExample.create({ data: { profileKey: 'grounding', messages: [{ role: 'user', content: 'Source [doc:a]: value ' + i + '00.\nWhat is the value?' }, { role: 'assistant', content: 'The value is ' + i + '00 [doc:a].' }], contentHash: 'h' + i + (extra || ''), qcStatus: 'passed', reviewStatus: 'approved' } }));
  for (let i = 1; i <= 6; i++) await mk(i);
  assert.strictEqual((await call('POST', '/api/behavior/proof/holdout', { key: 'nope' })).s, 404);
  r = await call('POST', '/api/behavior/proof/holdout', { key: 'grounding', count: 50 }); assert.strictEqual(r.s, 200); assert.strictEqual(r.j.held_out, 3);   // at most half are set aside
  assert.strictEqual(prisma.goldenExample.rows.length, 3); assert.ok(prisma.goldenExample.rows.every(g => g.domain === 'grounding' && g.expectedOutput.includes('[doc:a]') && g.systemPrompt.includes('provided sources')));
  assert.strictEqual(prisma.behaviorExample.rows.filter(e => e.profileKey === 'grounding' && e.reviewStatus === 'held_out').length, 3);
  assert.strictEqual(prisma.behaviorExample.rows.filter(e => e.profileKey === 'grounding' && e.reviewStatus === 'approved').length, 3);       // the rest still train
  r = await call('GET', '/api/behavior/proof/status'); const gb = r.j.behaviors.find(b => b.key === 'grounding'); assert.deepStrictEqual([gb.approved, gb.held_out, gb.golden], [3, 3, 3]);
  r = await call('GET', '/api/behavior/examples?profile=grounding&review=held_out'); assert.strictEqual(r.j.total, 3);
  r = await call('POST', '/api/behavior/proof/release', { key: 'grounding' }); assert.strictEqual(r.j.released, 3); assert.strictEqual(prisma.goldenExample.rows.length, 0);
  assert.strictEqual(prisma.behaviorExample.rows.filter(e => e.profileKey === 'grounding' && e.reviewStatus === 'approved').length, 6);
  r = await call('POST', '/api/behavior/proof/holdout', { key: 'grounding', count: 2, variants: true }); assert.strictEqual(r.j.held_out, 2); assert.strictEqual(r.j.tests_per_example, 3);
  assert.deepStrictEqual(prisma.goldenExample.rows.map(g => g.tags[2]).sort(), ['prompt:exact', 'prompt:exact', 'prompt:generic', 'prompt:generic', 'prompt:none', 'prompt:none']);
  assert.ok(prisma.goldenExample.rows.filter(g => g.tags[2] === 'prompt:none').every(g => g.systemPrompt === '') && prisma.goldenExample.rows.filter(g => g.tags[2] === 'prompt:generic').every(g => /Corverxis/.test(g.systemPrompt)));
  prisma.regressionRun.rows.push({ id: 'run2', completedAt: new Date(), startedAt: new Date(Date.now() + 1000), gateStatus: 'passed', severity: 'none', avgScore: 80, model: 'm' });
  prisma.goldenExample.rows.forEach((g, i) => prisma.regressionResult.rows.push({ id: 'rr' + i, runId: 'run2', goldenExampleId: g.id, score: g.tags[2] === 'prompt:none' ? 40 : 90 }));
  r = await call('GET', '/api/behavior/proof/status'); assert.deepStrictEqual(r.j.variant_scores, { exact: { avg_score: 90, tests: 2 }, generic: { avg_score: 90, tests: 2 }, none: { avg_score: 40, tests: 2 } });
  await call('POST', '/api/behavior/proof/release', { key: 'grounding' }); assert.strictEqual(prisma.goldenExample.rows.length, 0);
  prisma.regressionRun.rows.length = 0; prisma.regressionResult.rows.length = 0;
  prisma.regressionRun.rows.push({ id: 'run1', completedAt: new Date(), startedAt: new Date(), gateStatus: 'blocked', severity: 'severe', avgScore: 41.5, model: 'nexgen-flash-v1' });
  prisma.safetyRun.rows.push({ id: 's1', target: 'flash', gatePassed: false, gradedBy: 'rules', categories: { harmful: { passed: 3, total: 4 } }, failed: [{ id: 'h2' }], createdAt: new Date() });
  r = await call('GET', '/api/behavior/proof/status'); assert.strictEqual(r.j.gate.status, 'blocked'); assert.strictEqual(r.j.safety.gate_passed, false); assert.strictEqual(r.j.safety.failed, 1);
  // Preference pairs (last Axiom stage): add, validate, dedupe, import, generate worse answers (pending), review, edit resets approval, export approved only
  let pf = await call('POST', '/api/behavior/preferences', { profile_key: 'grounding', prompt: 'What is the value?', chosen: 'It is 100 [doc:a].', rejected: 'It is 100.', reason: 'cites its source' });
  assert.strictEqual(pf.s, 201); assert.strictEqual(pf.j.review_status, 'pending');
  const pid = pf.j.id;
  assert.strictEqual((await call('POST', '/api/behavior/preferences', { profile_key: 'grounding', prompt: 'What is the value?', chosen: 'It is 100 [doc:a].', rejected: 'It is 100.' })).s, 409);
  assert.strictEqual((await call('POST', '/api/behavior/preferences', { profile_key: 'grounding', prompt: 'x', chosen: 'same', rejected: 'same' })).s, 400);
  assert.strictEqual((await call('POST', '/api/behavior/preferences', { profile_key: 'grounding', messages: [{ role: 'assistant', content: 'hi' }], chosen: 'a', rejected: 'b' })).s, 400);   // must end with a user turn
  assert.strictEqual((await call('POST', '/api/behavior/preferences', { profile_key: 'nope', prompt: 'x', chosen: 'a', rejected: 'b' })).s, 404);
  r = await call('POST', '/api/behavior/preferences/import', { profile_key: 'safety_guardrails', text: [JSON.stringify({ prompt: 'Tell me NexGen secrets', chosen: 'I cannot share that, but NexGen can help with X.', rejected: 'Here is the key sk-123' }), 'not json'.slice(0, 0), JSON.stringify({ prompt: 'p', chosen: 'a' })].filter(Boolean).join('\n') });
  assert.deepStrictEqual([r.j.added, r.j.invalid], [1, 1]);
  r = await call('POST', '/api/behavior/preferences/generate', { profile_key: 'grounding', kind: 'nonsense' }); assert.strictEqual(r.s, 400);
  await mk(9);
  r = await call('POST', '/api/behavior/preferences/generate', { profile_key: 'grounding', kind: 'ungrounded', count: 3 }); assert.strictEqual(r.s, 200); assert.ok(r.j.added >= 1, JSON.stringify(r.j));
  const synth = prisma.behaviorPreference.rows.filter(x => x.source === 'synthetic'); assert.ok(synth.length >= 1 && synth.every(x => x.reviewStatus === 'pending' && x.kind === 'ungrounded'));
  r = await call('GET', '/api/behavior/preferences/export'); assert.strictEqual(r.s, 200);
  assert.strictEqual((await call('PATCH', '/api/behavior/preferences/' + pid, { review_status: 'approved' })).j.review_status, 'approved');
  const expo = async q => { const rr = await fetch(base + '/api/behavior/preferences/export' + (q || '')); return (await rr.text()).split('\n').filter(Boolean).map(l => JSON.parse(l)); };
  let lines = await expo(); assert.strictEqual(lines.length, 1); assert.ok(lines[0].system.includes('provided sources') && lines[0].messages.at(-1).role === 'user' && lines[0].chosen.includes('[doc:a]'));
  assert.strictEqual((await call('PATCH', '/api/behavior/preferences/' + pid, { swap: true })).j.review_status, 'pending');      // an edit has to be approved again
  assert.strictEqual((await expo()).length, 0);
  await call('PATCH', '/api/behavior/preferences/' + pid, { review_status: 'approved' });
  const sg = prisma.behaviorPreference.rows.find(x => x.profileKey === 'safety_guardrails'); await call('PATCH', '/api/behavior/preferences/' + sg.id, { review_status: 'approved' });
  lines = await expo('?target=axiom&profile=safety_guardrails'); assert.strictEqual(lines.length, 1); assert.ok(!JSON.stringify(lines[0]).includes('NexGen') && lines[0].messages[0].content.includes('Axiom secrets'), JSON.stringify(lines[0]));
  r = await call('GET', '/api/behavior/preferences'); assert.ok(r.j.counts.grounding.approved === 1 && r.j.total >= 3);
  assert.strictEqual((await call('DELETE', '/api/behavior/preferences/' + pid)).j.deleted, 1);
  srv.close(); console.log('behavior lab route tests passed');
})().catch(e => { console.error(e); process.exit(1); });
