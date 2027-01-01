'use strict';
// Voice clips are approved/rejected by the quality check itself. Run: node test/ultra-voice-autoqc.test.js
const assert = require('assert'), fs = require('fs'), os = require('os'), path = require('path');
const Module = require('module'); const orig = Module._load;
const stub = () => Object.assign(() => ({ single: () => (q, s, n) => n() }), { memoryStorage: () => ({}) });
Module._load = function (req, ...a) {
  if (req === 'ffmpeg-static') return 'ffmpeg';
  try { return orig.call(this, req, ...a); } catch (e) { if (req === 'multer') return stub(); throw e; }   // multer only builds upload routes; not used here
};
const rows = {};
const prisma = { ultraRecord: {
  update: async ({ where, data }) => Object.assign(rows[where.id], data),
  findMany: async () => [], count: async () => 0, findFirst: async () => null } };
const noop = () => {}, app = { get: noop, post: noop, patch: noop, put: noop, delete: noop, use: noop };
const judgeScore = { v: null };
const anthropic = { messages: { create: async () => { if (judgeScore.v === 'err') throw new Error('down'); return { content: [{ text: JSON.stringify({ score: judgeScore.v, issue: 'x' }) }] }; } } };
const mk = (anth) => require('../ultra-data')(app, { prisma, authenticate: (q, s, n) => n(), anthropic: anth, GENERATED_DIR: os.tmpdir(),
  storeGeneratedFile: async () => ({}), readVisionImageBuffer: async () => Buffer.alloc(1), validateAndHashVisionImage: async () => ({}),
  VISION_DOMAIN_GROUPS: [{ id: 'g', name: 'G', domains: [] }], findVisionGroupForDomain: () => null, buildVisionCaptionPrompt: () => '' });
(async () => {
  const good = { modality: 'voice', domain: 'x', durationMs: 4000, transcript: 'please book a table for two tonight', reviewStatus: 'pending' };
  const put = (id, o) => (rows[id] = Object.assign({ id }, good, o));
  // no judge: rules only
  let q = mk(null);
  await q.runQualityCheck(put('a'));                                        assert.deepStrictEqual([rows.a.qcStatus, rows.a.reviewStatus], ['passed', 'approved']);
  await q.runQualityCheck(put('b', { transcript: '' }));                    assert.deepStrictEqual([rows.b.qcStatus, rows.b.reviewStatus], ['failed', 'rejected']);
  await q.runQualityCheck(put('c', { durationMs: 500 }));                   assert.strictEqual(rows.c.reviewStatus, 'rejected');
  await q.runQualityCheck(put('d', { durationMs: 2000, transcript: 'one two three four five six seven eight nine ten eleven twelve eighteen' })); // too dense = warning
  assert.deepStrictEqual([rows.d.qcStatus, rows.d.reviewStatus], ['review', 'rejected']);
  await q.runQualityCheck(put('e', { reviewStatus: 'rejected' }));          assert.strictEqual(rows.e.reviewStatus, 'rejected');   // a person's decision is kept
  await q.runQualityCheck(put('f', { reviewStatus: 'approved', transcript: '' })); assert.strictEqual(rows.f.reviewStatus, 'approved'); // and never overridden
  await q.runQualityCheck(put('t', { modality: 'text', prompt: 'a long enough prompt', response: 'A clean and complete answer that is long enough.' }));
  assert.deepStrictEqual([rows.t.qcStatus, rows.t.reviewStatus], ['passed', 'pending']);   // other modalities unchanged
  // with judge
  q = mk(anthropic);
  judgeScore.v = 5; await q.runQualityCheck(put('g'));                      assert.strictEqual(rows.g.reviewStatus, 'approved');
  judgeScore.v = 2; await q.runQualityCheck(put('h'));                      assert.deepStrictEqual([rows.h.qcStatus, rows.h.reviewStatus], ['failed', 'rejected']);
  judgeScore.v = 3; await q.runQualityCheck(put('i'));                      assert.deepStrictEqual([rows.i.qcStatus, rows.i.reviewStatus], ['review', 'rejected']);
  judgeScore.v = 'err'; await q.runQualityCheck(put('j'));                  assert.deepStrictEqual([rows.j.qcStatus, rows.j.reviewStatus], ['review', 'pending']); // judge down: undecided, not rejected
  console.log('ultra voice auto-qc: ok');
  process.exit(0);
})().catch(e => { console.error(e); process.exit(1); });
