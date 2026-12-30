// Free-plan upsell email series: stage timing, spacing, suppression, content, unsubscribe. Database and mail are mocked.
const assert = require('assert');
const http = require('http');
process.env.SECRETS_ENCRYPTION_KEY = 'unit-test-secret-not-real-0123456789';
const express = require(require.resolve('express', { paths: [process.cwd(), '/tmp/e4'] }));
const up = require('../upsell-emails');
const DAY = 86400e3, NOW = Date.UTC(2027, 0, 20, 12);

// ── stage timing
assert.strictEqual(up.dueStage(1, [], null, NOW), null, 'too early');
assert.strictEqual(up.dueStage(2, [], null, NOW).n, 1);
assert.strictEqual(up.dueStage(9, ['upsell_1'], new Date(NOW - 7 * DAY), NOW).n, 2);
assert.strictEqual(up.dueStage(9.5, ['upsell_1'], new Date(NOW - 2 * DAY), NOW), null, 'at least 5 days apart');
assert.strictEqual(up.dueStage(12, ['upsell_1'], new Date(NOW - 10 * DAY), NOW).n, 2);
assert.strictEqual(up.dueStage(50, [], null, NOW), null, 'an old organization is past every window, so turning this on does not flood it');
assert.strictEqual(up.dueStage(10, ['upsell_1', 'upsell_2'], new Date(NOW - 6 * DAY), NOW), null, 'each stage is sent once');
assert.strictEqual(up.dueStage(40, ['upsell_1', 'upsell_2', 'upsell_3'], new Date(NOW - 20 * DAY), NOW).n, 4);
assert.strictEqual(up.dueStage(40, ['upsell_4'], new Date(NOW - 6 * DAY), NOW), null, 'the series ends after 4');

// ── content: every stage has a subject, a unique angle, the plan facts from the Console cards, an unsubscribe link, and escapes the org name
const org = { id: 'o1', name: '<b>Acme & Co</b>' };
const links = { url: 'https://app.test/console?open=usage', unsubUrl: 'https://app.test/api/upsell/unsubscribe?o=o1&t=abc' };
const subjects = new Set();
for (const s of up.STAGES) {
  const m = up.render(s, org, links); subjects.add(m.subject);
  assert.ok(m.html.includes(links.unsubUrl.replace(/&/g, '&amp;')) && m.text.includes(links.unsubUrl) && /Unsubscribe/.test(m.html));
  assert.ok(!m.html.includes('<b>Acme'), 'org name is escaped');
  assert.ok(m.html.includes('open=usage') && /\$20/.test(m.html + m.text) , 'links to the Usage tab and names the Pro price');
  assert.ok(!/SOC ?2|HIPAA|GDPR|FedRAMP|ITAR|OpenAI|proprietary|free forever/i.test(m.html + m.text), 'no unverified claims');
}
assert.strictEqual(subjects.size, 4);
const plans = up.render(up.STAGES[2], org, links).text;
assert.ok(/Max, \$100/.test(plans) && /Ultra, \$200/.test(plans) && /\$100 of API credit/.test(plans) && /\$200 of API credit/.test(plans));

// ── tokens
assert.ok(up.verifyToken('o1', up.unsubToken('o1')));
assert.ok(!up.verifyToken('o2', up.unsubToken('o1')) && !up.verifyToken('o1', 'x') && !up.verifyToken('o1', ''));

(async () => {
  const mk = (id, extra = {}) => ({ id, name: 'Org ' + id, plan: 'free', upgradeEmails: true, createdByUserId: 'u_' + id, createdAt: new Date(NOW - 2.5 * DAY), ...extra });
  const orgs = [mk('a'), mk('b', { createdAt: new Date(NOW - 60 * DAY) }), mk('c', { upgradeEmails: false }), mk('d', { createdByUserId: 'u_a' }), mk('e', { plan: 'pro' }), mk('f')];
  const notices = [];   // {organizationId, kind, periodKey, sentAt, id}
  const matches = (o, w) => Object.entries(w).every(([k, v]) => k === 'createdAt' ? o.createdAt >= v.gte : o[k] === v);
  const prisma = {
    organization: {
      findMany: async ({ where }) => orgs.filter(o => matches(o, where)),
      findFirst: async ({ where }) => orgs.filter(o => o.createdByUserId === where.createdByUserId).sort((x, y) => x.createdAt - y.createdAt)[0] || null,
      update: async ({ where, data }) => { const o = orgs.find(x => x.id === where.id); if (!o) throw new Error('nf'); Object.assign(o, data); return o; },
    },
    upgradeNotice: {
      findMany: async ({ where }) => notices.filter(n => n.organizationId === where.organizationId),
      create: async ({ data }) => { if (notices.find(n => n.organizationId === data.organizationId && n.kind === data.kind && n.periodKey === data.periodKey)) { const e = new Error('dup'); e.code = 'P2002'; throw e; } const n = { ...data, id: 'n' + notices.length, sentAt: new Date(NOW) }; notices.push(n); return n; },
      delete: async ({ where }) => { const i = notices.findIndex(n => n.id === where.id); if (i >= 0) notices.splice(i, 1); },
      groupBy: async () => { const m = {}; notices.filter(n => n.kind.startsWith('upsell_')).forEach(n => { m[n.kind] = (m[n.kind] || 0) + 1; }); return Object.entries(m).map(([kind, c]) => ({ kind, _count: { _all: c } })); },
    },
  };
  const sent = []; let mailOk = true, configured = true;
  const mailer = { configured: () => configured, sendMail: async m => { if (!mailOk) return { ok: false, error: 'boom' }; sent.push(m); return { ok: true }; } };
  const app = express(); app.use(express.json());
  const svc = up.register(app, { prisma, mailer, consoleUrl: () => 'https://app.test/console', orgEmailRecipients: async o => [o.id + '@x.com'], authenticate: (q, s, n) => n(), authorize: () => (q, s, n) => n() });

  // tick: only free, opted-in, in-window orgs, first org per creator; once only
  let r = await svc.tick(NOW);
  assert.deepStrictEqual(sent.map(m => m.to[0]).sort(), ['a@x.com', 'f@x.com'], 'a and f only (b too old, c opted out, d is the same creator as a, e is paid)');
  assert.ok(sent[0].subject === 'What NexGen Pro adds to your Free plan' && sent[0].headers['List-Unsubscribe'].includes('/api/upsell/unsubscribe') && sent[0].headers['List-Unsubscribe-Post']);
  r = await svc.tick(NOW + 3600e3); assert.strictEqual(sent.length, 2, 'not sent twice');
  // failed send is rolled back so it retries next hour
  notices.length = 0; sent.length = 0; mailOk = false; await svc.tick(NOW); assert.strictEqual(notices.length, 0); mailOk = true; await svc.tick(NOW); assert.strictEqual(sent.length, 2);
  // a trial notice in the last 2 days holds the series back
  notices.length = 0; sent.length = 0; notices.push({ organizationId: 'a', kind: 'trial_7', periodKey: 'x', sentAt: new Date(NOW - 1 * DAY), id: 'tn' }); await svc.tick(NOW);
  assert.deepStrictEqual(sent.map(m => m.to[0]), ['f@x.com']);
  // switches
  notices.length = 0; sent.length = 0; process.env.UPSELL_EMAILS = 'off'; await svc.tick(NOW); assert.strictEqual(sent.length, 0); delete process.env.UPSELL_EMAILS;
  configured = false; await svc.tick(NOW); assert.strictEqual(sent.length, 0); configured = true;

  // unsubscribe endpoints
  const srv = http.createServer(app).listen(0); const base = `http://127.0.0.1:${srv.address().port}`;
  const tok = up.unsubToken('a');
  let res = await fetch(`${base}/api/upsell/unsubscribe?o=a&t=${tok}`); assert.strictEqual(res.status, 200); assert.ok((await res.text()).includes('<form'));
  assert.strictEqual(orgs.find(o => o.id === 'a').upgradeEmails, true, 'opening the link does not unsubscribe (mail scanners open links)');
  res = await fetch(`${base}/api/upsell/unsubscribe?o=a&t=bad`, { method: 'POST' }); assert.strictEqual(res.status, 400); assert.strictEqual(orgs.find(o => o.id === 'a').upgradeEmails, true);
  res = await fetch(`${base}/api/upsell/unsubscribe?o=a&t=${tok}`, { method: 'POST' }); assert.strictEqual(res.status, 200); assert.strictEqual(orgs.find(o => o.id === 'a').upgradeEmails, false);
  // staff tools
  res = await fetch(`${base}/api/upsell/preview?stage=3`); assert.ok((await res.text()).includes('Which NexGen plan fits?'));
  res = await fetch(`${base}/api/upsell/send-test`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ to: 'nope' }) }); assert.strictEqual(res.status, 400);
  sent.length = 0; res = await fetch(`${base}/api/upsell/send-test`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ to: 'me@x.com', stage: 2 }) });
  assert.strictEqual(res.status, 200); assert.ok(sent[0].subject.startsWith('[Test] ') && sent[0].to === 'me@x.com');
  notices.length = 0; notices.push({ organizationId: 'a', kind: 'upsell_1', periodKey: 'once', sentAt: new Date(NOW), id: 'z' });
  res = await (await fetch(`${base}/api/upsell/summary`)).json(); assert.strictEqual(res.stages[0].sent, 1); assert.strictEqual(res.stages.length, 4);
  srv.close(); console.log('upsell-emails tests passed');
})().catch(e => { console.error(e); process.exit(1); });
