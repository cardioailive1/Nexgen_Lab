'use strict';
// Which judge scores Ultra Data clips, and what the clip says when it cannot. Run: node test/ultra-judge.test.js
const assert = require('assert'), os = require('os');
const Module = require('module'); const orig = Module._load;
const stub = () => Object.assign(() => ({ single: () => (q, s, n) => n() }), { memoryStorage: () => ({}) });
Module._load = function (req, ...a) {
  if (req === 'ffmpeg-static') return 'ffmpeg';
  try { return orig.call(this, req, ...a); } catch (e) { if (req === 'multer') return stub(); throw e; }
};
const rows = {};
const prisma = { ultraRecord: { update: async ({ where, data }) => Object.assign(rows[where.id], data), findMany: async () => [], count: async () => 0, findFirst: async () => null } };
const noop = () => {}, app = { get: noop, post: noop, patch: noop, put: noop, delete: noop, use: noop };
const calls = { nexgen: 0, claude: 0, model: null, nexgenBody: null };
let nexgenReply = JSON.stringify({ score: 5, issue: '' }), claudeReply = JSON.stringify({ score: 5, issue: '' }), claudeError = null, nexgenError = null;
const anthropic = { messages: { create: async (b) => { calls.claude++; calls.model = b.model; if (claudeError) throw new Error(claudeError); return { content: [{ text: claudeReply }] }; } } };
const askNexgenJudge = async (b) => { calls.nexgen++; calls.nexgenBody = b; if (nexgenError) throw new Error(nexgenError); return nexgenReply; };
const mk = deps => require('../ultra-data')(app, { prisma, authenticate: (q, s, n) => n(), GENERATED_DIR: os.tmpdir(), storeGeneratedFile: async () => ({}), readVisionImageBuffer: async () => Buffer.alloc(1), validateAndHashVisionImage: async () => ({}),
  VISION_DOMAIN_GROUPS: [{ id: 'g', name: 'G', domains: [] }], findVisionGroupForDomain: () => null, buildVisionCaptionPrompt: () => '', ...deps });
const voice = { modality: 'voice', domain: 'x', durationMs: 4000, transcript: 'please book a table for two tonight', reviewStatus: 'pending' };
const put = (id, o) => (rows[id] = Object.assign({ id }, voice, o));
const flags = id => JSON.parse(rows[id].qcFlags);
const reset = () => { calls.nexgen = 0; calls.claude = 0; calls.model = null; nexgenError = claudeError = null; nexgenReply = claudeReply = JSON.stringify({ score: 5, issue: '' }); };
(async () => {
  const env = { ...process.env }; for (const k of ['NEXGEN_JUDGE_INFERENCE_URL', 'NEXGEN_PRO_INFERENCE_URL', 'BEHAVIOR_JUDGE', 'NEXGEN_JUDGE_MODEL', 'ULTRA_JUDGE_MODEL']) delete process.env[k];
  // no NexGen judge endpoint: Claude scores voice, with the configured model
  let q = mk({ anthropic, askNexgenJudge });
  await q.runQualityCheck(put('a')); assert.deepStrictEqual([calls.nexgen, calls.claude, calls.model], [0, 1, 'claude-sonnet-4-6']);
  process.env.NEXGEN_JUDGE_MODEL = 'claude-sonnet-5-5'; reset(); q = mk({ anthropic, askNexgenJudge }); await q.runQualityCheck(put('a2'));   // settings are read when the server starts assert.strictEqual(calls.model, 'claude-sonnet-5-5');
  process.env.ULTRA_JUDGE_MODEL = 'claude-custom'; reset(); q = mk({ anthropic, askNexgenJudge }); await q.runQualityCheck(put('a3')); assert.strictEqual(calls.model, 'claude-custom');   // Ultra's own setting wins
  delete process.env.ULTRA_JUDGE_MODEL; delete process.env.NEXGEN_JUDGE_MODEL;
  // a NexGen judge endpoint is set: voice and text go to it, not to Claude; the judge is told to answer with JSON only
  process.env.NEXGEN_JUDGE_INFERENCE_URL = 'https://judge.example'; reset();
  q = mk({ anthropic, askNexgenJudge });
  nexgenReply = 'Sure! {"score": 2, "issue": "garbled words"}';
  await q.runQualityCheck(put('b')); assert.deepStrictEqual([calls.nexgen, calls.claude], [1, 0]);
  assert.deepStrictEqual([rows.b.qcStatus, rows.b.reviewStatus], ['failed', 'rejected']); assert.ok(flags('b').some(f => f.code === 'judge_low' && /garbled/.test(f.message)));
  assert.ok(/TRANSCRIPT/.test(calls.nexgenBody.messages[0].content) && /JSON/.test(calls.nexgenBody.system) && calls.nexgenBody.temperature === 0);
  reset(); await q.runQualityCheck(put('t', { modality: 'text', prompt: 'a long enough prompt', response: 'A clean and complete answer that is long enough.' })); assert.strictEqual(calls.nexgen, 1);
  // images still need Claude's vision, even when a NexGen judge exists
  reset(); await q.runQualityCheck(put('v', { modality: 'vision', originalName: 'x.png', response: 'A wooden table with two cups of coffee on it, seen from above.' })); assert.deepStrictEqual([calls.nexgen, calls.claude], [0, 1]);
  // BEHAVIOR_JUDGE=claude forces the fallback
  process.env.BEHAVIOR_JUDGE = 'claude'; reset(); await q.runQualityCheck(put('c')); assert.deepStrictEqual([calls.nexgen, calls.claude], [0, 1]); delete process.env.BEHAVIOR_JUDGE;
  // only the NexGen judge (no Anthropic key): voice is still scored; no Claude needed
  q = mk({ anthropic: null, askNexgenJudge }); reset(); await q.runQualityCheck(put('d')); assert.deepStrictEqual([calls.nexgen, rows.d.qcStatus, rows.d.reviewStatus], [1, 'passed', 'approved']);
  // failures say why on the clip, and the clip stays undecided (not rejected)
  reset(); nexgenError = 'connect ECONNREFUSED 10.0.0.5:8000'; q = mk({ anthropic, askNexgenJudge });
  await q.runQualityCheck(put('e')); let f = flags('e').find(x => x.code === 'judge_unavailable');
  assert.ok(f && /NexGen judge: connect ECONNREFUSED/.test(f.message), JSON.stringify(flags('e'))); assert.deepStrictEqual([rows.e.qcStatus, rows.e.reviewStatus], ['review', 'pending']);
  delete process.env.NEXGEN_JUDGE_INFERENCE_URL; reset(); claudeError = 'Your credit balance is too low to access the Anthropic API. key sk-ant-api03-abcdefghijklmnop';
  q = mk({ anthropic, askNexgenJudge }); await q.runQualityCheck(put('g'));
  f = flags('g').find(x => x.code === 'judge_unavailable'); assert.ok(/Claude: Your credit balance is too low/.test(f.message) && !/abcdefghij/.test(f.message) && /\[key\]/.test(f.message), f.message);
  reset(); claudeReply = 'I cannot rate this.'; await q.runQualityCheck(put('h')); assert.ok(/did not answer in the expected format/.test(flags('h').find(x => x.code === 'judge_unavailable').message));
  reset(); claudeReply = '{"score":"n/a"}'; await q.runQualityCheck(put('i')); assert.ok(/no usable score/.test(flags('i').find(x => x.code === 'judge_unavailable').message));
  // no judge at all: rules only, no "could not score" flag
  q = mk({ anthropic: null, askNexgenJudge: null }); reset(); await q.runQualityCheck(put('j')); assert.ok(!flags('j').some(x => x.code === 'judge_unavailable')); assert.strictEqual(rows.j.qcStatus, 'passed');
  // config endpoint values
  const routes = {}; const app2 = { ...app, get: (p, ...h) => { routes[p] = h[h.length - 1]; } };
  const cfgOf = deps => { mk.call(null, {}); require('../ultra-data')(app2, { prisma, authenticate: (q2, s, n) => n(), GENERATED_DIR: os.tmpdir(), storeGeneratedFile: async () => ({}), readVisionImageBuffer: async () => Buffer.alloc(1), validateAndHashVisionImage: async () => ({}), VISION_DOMAIN_GROUPS: [{ id: 'g', name: 'G', domains: [] }], findVisionGroupForDomain: () => null, buildVisionCaptionPrompt: () => '', ...deps }); let out; routes['/api/ultra-data/config']({}, { json: o => { out = o; } }); return out; };
  process.env.NEXGEN_JUDGE_INFERENCE_URL = 'https://judge.example';
  let c = cfgOf({ anthropic: null, askNexgenJudge }); assert.deepStrictEqual([c.ai_judge, c.judge_provider, c.image_captions], [true, 'nexgen', false]);
  c = cfgOf({ anthropic, askNexgenJudge }); assert.deepStrictEqual([c.ai_judge, c.judge_provider, c.image_captions], [true, 'nexgen', true]);
  delete process.env.NEXGEN_JUDGE_INFERENCE_URL; c = cfgOf({ anthropic, askNexgenJudge }); assert.deepStrictEqual([c.judge_provider, c.image_captions], ['claude', true]);
  c = cfgOf({ anthropic: null, askNexgenJudge }); assert.deepStrictEqual([c.ai_judge, c.judge_provider], [false, null]);
  for (const k of Object.keys(process.env)) if (!(k in env)) delete process.env[k]; Object.assign(process.env, env);
  console.log('ultra judge: ok');
})().catch(e => { console.error(e); process.exit(1); });
