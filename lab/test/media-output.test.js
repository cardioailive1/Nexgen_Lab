'use strict';
// Run: NODE_PATH=/tmp/nm/node_modules node test/media-output.test.js
const assert = require('assert'), http = require('http'), express = require('express');
const { registerMediaOutput, outputModalities, makeKeyGuard } = require('../media-output');
const seen = [];
const up = http.createServer((q, s) => { let b = ''; q.on('data', d => b += d); q.on('end', () => { seen.push({ url: q.url, auth: q.headers.authorization, body: JSON.parse(b) });
  if (b.includes('FAIL')) { s.statusCode = 500; return s.end('x'); }
  if (q.url.includes('audio')) { s.setHeader('Content-Type', 'audio/wav'); return s.end(Buffer.from('RIFFfake')); }
  s.setHeader('Content-Type', 'application/json'); s.end(JSON.stringify({ data: [{ b64_json: 'QUJD', revised: 'x' }] })); }); });
const call = (port, path, body) => new Promise(ok => { const d = JSON.stringify(body || {}); const r = http.request({ port, path, method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(d) } }, s => { const c = []; s.on('data', x => c.push(x)); s.on('end', () => ok({ s: s.statusCode, t: Buffer.concat(c), ct: s.headers['content-type'] })); }); r.end(d); });
up.listen(0, async () => {
  const U = 'http://127.0.0.1:' + up.address().port;
  assert.deepStrictEqual(outputModalities({}), ['text']);
  assert.deepStrictEqual(outputModalities({ NEXGEN_TTS_INFERENCE_URL: U, NEXGEN_IMAGE_INFERENCE_URL: U }), ['text', 'audio', 'image']);
  // not configured
  let app = express(); app.use(express.json()); registerMediaOutput(app, { requireApiKey: (q, s, n) => n(), env: {} });
  let srv = app.listen(0), port = srv.address().port;
  assert.strictEqual((await call(port, '/v1/audio/speech', { input: 'hi' })).s, 503);
  assert.strictEqual((await call(port, '/v1/images/generations', { prompt: 'a cat' })).s, 503);
  srv.close();
  // configured
  const env = { NEXGEN_TTS_INFERENCE_URL: U + '/', NEXGEN_TTS_API_KEY: 'k1', NEXGEN_IMAGE_INFERENCE_URL: U };
  app = express(); app.use(express.json()); registerMediaOutput(app, { requireApiKey: (q, s, n) => n(), env, screen: async t => /badword/.test(t) ? { status: 400, error: { message: 'blocked', type: 'invalid_request_error' } } : null });
  srv = app.listen(0); port = srv.address().port;
  assert.strictEqual((await call(port, '/v1/audio/speech', {})).s, 422);
  assert.strictEqual((await call(port, '/v1/audio/speech', { input: 'x'.repeat(4001) })).s, 422);
  assert.strictEqual((await call(port, '/v1/audio/speech', { input: 'hi', response_format: 'exe' })).s, 422);
  assert.strictEqual((await call(port, '/v1/audio/speech', { input: 'badword' })).s, 400);
  const sp = await call(port, '/v1/audio/speech', { input: 'Hello there', voice: 'v1' });
  assert.strictEqual(sp.s, 200); assert.strictEqual(sp.ct, 'audio/wav'); assert.strictEqual(sp.t.toString(), 'RIFFfake');
  assert.strictEqual(seen[0].url, '/v1/audio/speech'); assert.strictEqual(seen[0].auth, 'Bearer k1'); assert.strictEqual(seen[0].body.voice, 'v1');
  assert.strictEqual((await call(port, '/v1/audio/speech', { input: 'FAIL' })).s, 502);
  assert.strictEqual((await call(port, '/v1/images/generations', { prompt: 'a cat', n: 9 })).s, 422);
  assert.strictEqual((await call(port, '/v1/images/generations', { prompt: 'a cat', size: '9x9' })).s, 422);
  assert.strictEqual((await call(port, '/v1/images/generations', { prompt: 'badword' })).s, 400);
  const im = await call(port, '/v1/images/generations', { prompt: 'a cat', n: 2 });
  assert.strictEqual(im.s, 200); assert.deepStrictEqual(JSON.parse(im.t).data, [{ b64_json: 'QUJD' }]);
  assert.strictEqual(seen[seen.length - 1].body.n, 2);
  assert.strictEqual((await call(port, '/v1/images/generations', { prompt: 'FAIL' })).s, 502);
  srv.close(); up.close(); console.log('media output tests passed');
});

// customer nxr_sk_ keys on the media routes
(async () => {
  const crypto = require('crypto'), hashKey = k => crypto.createHash('sha256').update(String(k)).digest('hex');
  const rows = { [hashKey('nxr_sk_good')]: { id: 'k1', organizationId: 'o1', status: 'active' }, [hashKey('nxr_sk_revoked')]: { id: 'k2', organizationId: 'o1', status: 'revoked' }, [hashKey('nxr_sk_expired')]: { id: 'k3', organizationId: 'o1', status: 'active', expiresAt: new Date(Date.now() - 1000) }, [hashKey('nxr_sk_broke')]: { id: 'k4', organizationId: 'o2', status: 'active' }, [hashKey('nxr_sk_noorg')]: { id: 'k5', organizationId: 'o3', status: 'active' }, [hashKey('nxr_sk_limited')]: { id: 'k6', organizationId: 'o4', status: 'active' } };
  const orgs = { o1: { id: 'o1', plan: 'pro', creditBalance: 5 }, o2: { id: 'o2', plan: 'pro', creditBalance: 0 }, o4: { id: 'o4', plan: 'pro', creditBalance: 5 } };
  let updates = 0;
  const prisma = { customerApiKey: { findUnique: async ({ where }) => rows[where.keyHash] || null, findFirst: async () => null, update: async () => { updates++; return {}; } }, organization: { findUnique: async ({ where }) => orgs[where.id] || null } };
  const limits = { checkRate: id => id === 'o4' ? { ok: false, retryAfter: 7, why: 'Too many requests.' } : { ok: true } };
  let staffCalls = 0;
  const guard = makeKeyGuard({ prisma, hashKey, limits, requireApiKey: (q, s, n) => { staffCalls++; n(); } });
  const app = express(); app.use(express.json());
  registerMediaOutput(app, { requireApiKey: guard, env: { NEXGEN_TTS_INFERENCE_URL: 'http://127.0.0.1:1' } });
  const srv = app.listen(0), port = srv.address().port;
  const withKey = (key) => new Promise(ok => { const d = JSON.stringify({ input: 'hi' }); const r = http.request({ port, path: '/v1/audio/speech', method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(d), Authorization: 'Bearer ' + key } }, s => { const c = []; s.on('data', x => c.push(x)); s.on('end', () => ok({ s: s.statusCode, h: s.headers, t: Buffer.concat(c).toString() })); }); r.end(d); });
  assert.strictEqual((await withKey('nxr_sk_nope')).s, 401);
  assert.strictEqual((await withKey('nxr_sk_revoked')).s, 401);
  assert.strictEqual((await withKey('nxr_sk_expired')).s, 401);
  assert.strictEqual((await withKey('nxr_sk_broke')).s, 402);
  assert.strictEqual((await withKey('nxr_sk_noorg')).s, 404);
  const lim = await withKey('nxr_sk_limited'); assert.strictEqual(lim.s, 429); assert.strictEqual(lim.h['retry-after'], '7');
  assert.strictEqual(staffCalls, 0);
  const ok = await withKey('nxr_sk_good');
  assert.strictEqual(ok.s, 502);   // passed the key check; the fake model server is unreachable
  assert.ok(updates >= 1);
  await withKey('nxg-staff'); assert.strictEqual(staffCalls, 1);   // staff keys still use the normal check
  srv.close();
  // signed-in Console session (no API key)
  const sessions = { tokPro: { org: { id: 'o1', plan: 'pro', creditBalance: 0 }, user: { id: 'u1' } }, tokFree: { org: { id: 'o9', plan: 'free', creditBalance: 0 } }, tokLimited: { org: { id: 'o4', plan: 'pro' } }, tokNotMember: { status: 403, error: 'You are not a member of this organization.' } };
  let seenOrg = null;
  const guard2 = makeKeyGuard({ prisma, hashKey, limits, requireApiKey: (q, s, n) => { staffCalls++; n(); }, verifySession: async (t, o) => { seenOrg = o; return sessions[t] || null; } });
  const app2 = express(); app2.use(express.json());
  registerMediaOutput(app2, { requireApiKey: guard2, env: { NEXGEN_TTS_INFERENCE_URL: 'http://127.0.0.1:1', NEXGEN_TTS_VOICE: 'Vivian' } });
  const srv2 = app2.listen(0), port2 = srv2.address().port;
  const sess = (tok, org) => new Promise(ok => { const d = JSON.stringify({ input: 'hi' }); const r = http.request({ port: port2, path: '/v1/audio/speech', method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(d), Authorization: 'Bearer ' + tok, ...(org ? { 'x-nexgen-org': org } : {}) } }, s => { const c = []; s.on('data', x => c.push(x)); s.on('end', () => ok({ s: s.statusCode, t: Buffer.concat(c).toString() })); }); r.end(d); });
  const before = staffCalls;
  assert.strictEqual((await sess('garbage')).s, 401);                    // not a valid session
  assert.strictEqual((await sess('tokNotMember', 'o1')).s, 403);
  assert.strictEqual((await sess('tokFree', 'o9')).s, 403);              // free plan: paid plans only
  assert.strictEqual((await sess('tokLimited', 'o4')).s, 429);
  assert.strictEqual((await sess('tokPro', 'o1')).s, 502);               // passed the check; fake model server unreachable
  assert.strictEqual(seenOrg, 'o1');
  assert.strictEqual(staffCalls, before);                                // sessions never reach the staff check
  srv2.close();
  // default voice comes from NEXGEN_TTS_VOICE when the request names none
  const got = [];
  const up2 = http.createServer((q, s) => { let b = ''; q.on('data', d => b += d); q.on('end', () => { got.push(JSON.parse(b)); s.setHeader('Content-Type', 'audio/wav'); s.end('RIFF'); }); });
  await new Promise(r => up2.listen(0, r));
  const app3 = express(); app3.use(express.json());
  registerMediaOutput(app3, { requireApiKey: (q, s, n) => n(), env: { NEXGEN_TTS_INFERENCE_URL: 'http://127.0.0.1:' + up2.address().port, NEXGEN_TTS_VOICE: 'Vivian' } });
  const srv3 = app3.listen(0);
  const post = (body) => new Promise(ok => { const d = JSON.stringify(body); const r = http.request({ port: srv3.address().port, path: '/v1/audio/speech', method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(d) } }, s => { s.resume(); s.on('end', () => ok(s.statusCode)); }); r.end(d); });
  assert.strictEqual(await post({ input: 'hi' }), 200); assert.strictEqual(got[0].voice, 'Vivian');
  assert.strictEqual(await post({ input: 'hi', voice: 'Other' }), 200); assert.strictEqual(got[1].voice, 'Other');
  srv3.close(); up2.close();
  console.log('media key guard tests passed');
})();
