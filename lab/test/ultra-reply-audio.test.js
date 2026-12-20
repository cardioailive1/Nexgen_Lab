'use strict';
// Voice-output reply audio on Ultra voice records. Needs express, multer, ffmpeg on PATH. Run: node test/ultra-reply-audio.test.js
const assert = require('assert'), fs = require('fs'), os = require('os'), path = require('path'), http = require('http'), { execFileSync } = require('child_process');
const Module = require('module'); const orig = Module._load;
Module._load = function (req, ...a) { return req === 'ffmpeg-static' ? 'ffmpeg' : orig.call(this, req, ...a); };
const express = require('express');
const rows = [];
const prisma = { ultraRecord: {
  findUnique: async ({ where }) => rows.find(r => r.id === where.id) || null,
  update: async ({ where, data }) => Object.assign(rows.find(r => r.id === where.id), data),
  findMany: async ({ where } = {}) => where && where.modality === 'vision' ? rows.filter(r => r.modality === 'vision' && r.response && r.reviewStatus === 'approved') : where && where.replyStorageKey ? rows.filter(r => r.modality === 'voice' && r.replyStorageKey && r.response) : [], count: async () => 0, findFirst: async () => null, create: async ({ data }) => { rows.push(data); return data; } } };
const GEN = fs.mkdtempSync(path.join(os.tmpdir(), 'gen-'));
const files = {};
const app = express(); app.use(express.json());
require('../ultra-data')(app, { prisma, authenticate: (q, s, n) => n(), anthropic: null, GENERATED_DIR: GEN,
  storeGeneratedFile: async (tmp, name) => { files[name] = fs.readFileSync(tmp); return { storageKey: name, persistent: false }; },
  readVisionImageBuffer: async r => { if (!files[r.storageKey]) throw new Error('missing'); return files[r.storageKey]; },
  validateAndHashVisionImage: async () => ({}), VISION_DOMAIN_GROUPS: [{ id: 'group1', name: 'G1', domains: [] }], findVisionGroupForDomain: () => null, buildVisionCaptionPrompt: () => '' });
const tone = (sec, vol) => { const f = path.join(GEN, 'tone' + Math.random() + '.wav'); execFileSync('ffmpeg', ['-v', 'error', '-y', '-f', 'lavfi', '-i', `sine=frequency=440:duration=${sec}`, '-af', `volume=${vol}`, f]); return fs.readFileSync(f); };
const send = (srv, method, url, buf) => new Promise(res => {
  const b = '----x', body = buf ? Buffer.concat([Buffer.from(`--${b}\r\nContent-Disposition: form-data; name="file"; filename="r.wav"\r\nContent-Type: audio/wav\r\n\r\n`), buf, Buffer.from(`\r\n--${b}--\r\n`)]) : null;
  const rq = http.request({ port: srv.address().port, method, path: url, headers: body ? { 'Content-Type': 'multipart/form-data; boundary=' + b, 'Content-Length': body.length } : {} }, r => { const c = []; r.on('data', d => c.push(d)); r.on('end', () => { const t = Buffer.concat(c); let j; try { j = JSON.parse(t); } catch (_) {} res({ s: r.statusCode, j, t }); }); });
  if (body) rq.write(body); rq.end();
});
(async () => {
  rows.push({ id: 'v1', modality: 'voice', storageKey: 'a.wav', language: 'en', domain: 'x', groupId: 'group1' }, { id: 't1', modality: 'text', language: 'en', domain: 'x', groupId: 'group1' });
  const srv = app.listen(0);
  assert.strictEqual((await send(srv, 'POST', '/api/ultra-data/v1/reply-audio')).s, 400);                       // no file
  assert.strictEqual((await send(srv, 'POST', '/api/ultra-data/zz/reply-audio', tone(2, 1))).s, 404);
  assert.strictEqual((await send(srv, 'POST', '/api/ultra-data/t1/reply-audio', tone(2, 1))).s, 400);          // not a voice record
  assert.match((await send(srv, 'POST', '/api/ultra-data/v1/reply-audio', tone(0.4, 1))).j.error, /too short/);
  assert.match((await send(srv, 'POST', '/api/ultra-data/v1/reply-audio', tone(2, 0.00001))).j.error, /silent/);
  assert.strictEqual((await send(srv, 'POST', '/api/ultra-data/v1/reply-audio', Buffer.from('not audio'))).s, 400);
  const ok = await send(srv, 'POST', '/api/ultra-data/v1/reply-audio', tone(2, 0.5));
  assert.strictEqual(ok.s, 200, JSON.stringify(ok.j)); assert.strictEqual(ok.j.has_reply_audio, true); assert.ok(Math.abs(ok.j.reply_duration_ms - 2000) < 100);
  assert.strictEqual((await send(srv, 'GET', '/api/ultra-data/export-speech')).s, 400);   // reply audio but no reply text yet
  rows[0].response = 'Sure, I can help with that.'; rows[0].reviewStatus = 'approved'; rows[0].qcStatus = 'passed';
  const sp = await send(srv, 'GET', '/api/ultra-data/export-speech'); assert.strictEqual(sp.s, 200);
  const Z = new (require('adm-zip'))(sp.t), names = Z.getEntries().map(e => e.entryName);
  assert.ok(names.includes('ref.wav') && names.includes('audio/v1.wav') && names.includes('train_raw.jsonl'), names.join());
  const l0 = JSON.parse(Z.readAsText('train_raw.jsonl').trim()); assert.deepStrictEqual([l0.audio, l0.text, l0.ref_audio], ['audio/v1.wav', 'Sure, I can help with that.', 'ref.wav']);
  assert.strictEqual((await send(srv, 'GET', '/api/ultra-data/export-image-output')).s, 400);   // no captioned image yet
  files['a.wav'] = Buffer.from('img');
  rows.push({ id: 'i1', modality: 'vision', storageKey: 'a.wav', originalName: 'pic.png', response: 'A red bicycle against a brick wall.', reviewStatus: 'approved', qcStatus: 'passed', domain: 'x' });
  const im = await send(srv, 'GET', '/api/ultra-data/export-image-output'); assert.strictEqual(im.s, 200);
  const IZ = new (require('adm-zip'))(im.t); assert.ok(IZ.getEntries().some(e => e.entryName === 'images/i1.png'));
  assert.deepStrictEqual(JSON.parse(IZ.readAsText('metadata.jsonl').trim()), { file_name: 'images/i1.png', text: 'A red bicycle against a brick wall.', domain: 'x' });
  const media = await send(srv, 'GET', '/api/ultra-data/v1/reply-media'); assert.strictEqual(media.s, 200); assert.strictEqual(media.t.slice(0, 4).toString(), 'RIFF');
  const del = await send(srv, 'DELETE', '/api/ultra-data/v1/reply-audio'); assert.strictEqual(del.j.has_reply_audio, false);
  assert.strictEqual((await send(srv, 'GET', '/api/ultra-data/v1/reply-media')).s, 404);
  console.log('ultra reply audio tests passed'); process.exit(0);
})().catch(e => { console.error(e); process.exit(1); });
