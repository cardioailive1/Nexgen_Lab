'use strict';
// Run: NODE_PATH=/tmp/nm/node_modules node test/media-output.test.js
const assert = require('assert'), http = require('http'), express = require('express');
const { registerMediaOutput, outputModalities } = require('../media-output');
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
