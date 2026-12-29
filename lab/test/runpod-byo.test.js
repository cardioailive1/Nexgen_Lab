// Workbench "bring your own RunPod account": key storage, verification, fail-closed key lookup, and that server.js bills no credit for such pods.
// RunPod is mocked; nothing here uses the network.
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const http = require('http');
process.env.SECRETS_ENCRYPTION_KEY = 'unit-test-secret-not-real-0123456789';
const express = require(require.resolve('express', { paths: [process.cwd(), '/tmp/e4'] }));
const byo = require('../runpod-byo');
const mw = require('../model-weights');

const GOOD = 'rpa_' + 'A1b2C3d4'.repeat(4);
const BAD = 'rpa_' + 'Z9y8X7w6'.repeat(4);
const fetchCalls = [];
const fakeFetch = async (url, opts) => {
  fetchCalls.push({ url, opts });
  const key = new URL(url).searchParams.get('api_key');
  if (key === GOOD) return { status: 200, json: async () => ({ data: { myself: { id: 'u1', email: 'cust@example.com' } } }) };
  if (key === BAD) return { status: 401, json: async () => ({}) };
  throw new Error('network down');
};

(async () => {
  // verifyKey
  assert.deepStrictEqual(await byo.verifyKey(GOOD, fakeFetch), { status: 'ok', account: 'cust@example.com' });
  assert.strictEqual((await byo.verifyKey(BAD, fakeFetch)).status, 'invalid');
  assert.strictEqual((await byo.verifyKey('rpa_unreachable_key_000000', fakeFetch)).status, 'unknown');
  const gqlErr = async () => ({ status: 200, json: async () => ({ errors: [{ message: 'Unauthorized' }] }) });
  assert.strictEqual((await byo.verifyKey(GOOD, gqlErr)).status, 'invalid');

  // fake prisma
  const org = { runpodKeyEnc: null, runpodKeyLast4: null, runpodAccount: null };
  let running = { jobs: 0, eps: 0 };
  const prisma = {
    organization: {
      findUnique: async () => ({ ...org }),
      update: async ({ data }) => { Object.assign(org, data); return org; },
    },
    customerTrainingJob: { count: async () => running.jobs },
    modelEndpoint: { count: async () => running.eps },
  };
  const logs = [];
  const app = express(); app.use(express.json());
  let role = 'admin';
  const auth = (req, res, next) => { req.customerUser = { id: 'u1' }; next(); };
  const member = (req, res, next) => { req.orgMembership = { role }; next(); };
  const rank = { member: 1, admin: 2, owner: 3 };
  const api = byo.register(app, { prisma, authenticateCustomer: auth, requireOrgMembership: member, roleAtLeast: (r, min) => rank[r] >= rank[min], logActivity: async (...a) => logs.push(a[1]), secrets: mw, fetchImpl: fakeFetch });
  const srv = http.createServer(app).listen(0); const port = srv.address().port;
  const call = async (method, body) => {
    const r = await fetch(`http://127.0.0.1:${port}/api/organizations/o1/integrations/runpod`, { method, headers: { 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });
    return { status: r.status, body: await r.json() };
  };

  // fail closed: nothing connected => customer paths get an error, never the server key
  await assert.rejects(api.keyFor('o1'), e => e.code === 'runpod_not_connected' && e.status === 409);
  assert.strictEqual(await api.keyFor('o1', false), undefined, 'older NexGen-account pods use the server key');

  let r = await call('GET'); assert.deepStrictEqual(r.body, { connected: false, last4: null, account: null, billed_by: 'runpod' });
  r = await call('PUT', { api_key: 'short' }); assert.strictEqual(r.status, 400);
  r = await call('PUT', { api_key: BAD }); assert.strictEqual(r.status, 400); assert.ok(!org.runpodKeyEnc, 'a rejected key is not stored');
  role = 'member'; r = await call('PUT', { api_key: GOOD }); assert.strictEqual(r.status, 403); role = 'admin';
  r = await call('PUT', { api_key: GOOD }); assert.strictEqual(r.status, 200);
  assert.deepStrictEqual(r.body, { connected: true, last4: GOOD.slice(-4), account: 'cust@example.com', verified: true });
  assert.ok(org.runpodKeyEnc && !org.runpodKeyEnc.includes(GOOD), 'stored encrypted, not in clear');
  assert.strictEqual(await api.keyFor('o1'), GOOD);
  r = await call('GET'); assert.strictEqual(r.body.connected, true); assert.ok(!JSON.stringify(r.body).includes(GOOD), 'the key is never returned');

  // cannot disconnect while GPUs run in the customer's account
  running = { jobs: 1, eps: 1 };
  r = await call('DELETE'); assert.strictEqual(r.status, 409); assert.ok(/2 GPUs/.test(r.body.error)); assert.ok(org.runpodKeyEnc);
  running = { jobs: 0, eps: 0 };
  r = await call('DELETE'); assert.strictEqual(r.status, 200); assert.strictEqual(org.runpodKeyEnc, null);
  await assert.rejects(api.keyFor('o1'), e => e.code === 'runpod_not_connected');
  assert.deepStrictEqual(logs, ['integration.runpod_connected', 'integration.runpod_disconnected']);
  srv.close();

  // server.js wiring: static checks that customer paths use the customer's key and bill no credit
  const src = fs.readFileSync(path.join(__dirname, '..', 'server.js'), 'utf8');
  const start = src.indexOf('GPU billing for OLDER pods'), end = src.indexOf('// ── Download routes');
  const cust = src.slice(start, end);
  assert.ok(!/listRunpodGPUTypes\(\)/.test(cust.replace(/async function epCanAfford[\s\S]*?\n}\n/, m => m.replace(/const types = await listRunpodGPUTypes\(\);/, ''))), 'customer paths never list GPUs with the server key (except the legacy resume path)');
  assert.ok(!/terminateRunpodPod\([^,()]+\)/.test(cust), 'every customer terminate passes a key');
  assert.ok(!/stopRunpodPod\([^,()]+\)/.test(cust) && !/resumeRunpodPod\([^,()]+\)/.test(cust), 'every customer stop/resume passes a key');
  assert.ok(/byoRunpod: true/.test(cust), 'new pods are marked as BYO');
  assert.ok(/if \(job\.byoRunpod\) return 0;/.test(cust) && /if \(ep\.byoRunpod\) return 0;/.test(cust), 'no credit is charged for BYO pods');
  assert.ok(!/Not enough credit/.test(cust.replace(/const org = await prisma\.organization\.findUnique\(\{ where:\{ id: orgId \}[\s\S]*?status:402 \};/, '')), 'no credit check for new pods');
  console.log('runpod-byo tests passed');
})().catch(e => { console.error(e); process.exit(1); });
