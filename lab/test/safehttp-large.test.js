'use strict';
// safeHttp: big responses. By default an oversized response is an error; with truncate it returns the first maxBytes.
// No network: https.request is replaced by a fake. Run: node test/safehttp-large.test.js
const assert = require('assert'), https = require('https'), { EventEmitter } = require('events');
const tools = require('../agent-tools');
let destroyed = 0, plan;
https.request = (opts, cb) => {
  const req = new EventEmitter(); req.write = () => {}; req.setTimeout = () => {};
  req.destroy = e => { destroyed++; if (e) setImmediate(() => req.emit('error', e)); };
  req.end = () => setImmediate(() => {
    const res = new EventEmitter(); res.statusCode = plan.status || 200; res.headers = { 'content-type': 'text/html', ...(plan.headers || {}) };
    cb(res);
    for (const c of plan.chunks) res.emit('data', Buffer.from(c));
    if (!plan.noEnd) res.emit('end');
  });
  return req;
};
const lookup = async () => [{ address: '93.184.216.34', family: 4 }];
const call = extra => tools.safeHttp({ method: 'GET', url: 'https://docs.example/pricing', headers: {}, lookupImpl: lookup, ...extra });
(async () => {
  const kb = n => 'a'.repeat(n * 1024);
  plan = { chunks: ['hello ', 'world'] };                                                          // small: unchanged
  let r = await call(); assert.deepStrictEqual([r.status, r.text, r.truncated], [200, 'hello world', false]);
  plan = { chunks: [kb(150), kb(150)] };                                                           // 300 KB: the old default limit (200 KB) still applies
  await assert.rejects(() => call(), /too large/);
  plan = { chunks: [kb(150), kb(150)] };                                                           // a bigger limit reads it all
  r = await call({ maxBytes: 1024 * 1024 }); assert.strictEqual(r.text.length, 300 * 1024); assert.strictEqual(r.truncated, false);
  plan = { chunks: [kb(300), kb(300), kb(300)], noEnd: true }; destroyed = 0;                      // 900 KB with a 500 KB cap and truncate: first 500 KB, connection closed, no error
  r = await call({ maxBytes: 500 * 1024, truncate: true }); assert.strictEqual(r.text.length, 500 * 1024); assert.strictEqual(r.truncated, true); assert.ok(destroyed >= 1);
  plan = { chunks: [kb(100)], status: 301, headers: { location: '/new' } };                       // redirect: the Location header comes back
  r = await call(); assert.deepStrictEqual([r.status, r.location], [301, '/new']);
  await assert.rejects(() => tools.safeHttp({ method: 'GET', url: 'http://docs.example/', lookupImpl: lookup }), /Only https/);              // still https only
  await assert.rejects(() => tools.safeHttp({ method: 'GET', url: 'https://x.example/', lookupImpl: async () => [{ address: '10.0.0.5', family: 4 }] }), /not allowed/);   // still no private addresses
  console.log('safeHttp large responses: ok');
})().catch(e => { console.error(e); process.exit(1); });
