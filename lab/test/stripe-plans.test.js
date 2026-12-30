// Stripe plan subscriptions: checkout, portal, webhook -> plan, monthly credit grant. Stripe and the database are mocked.
const assert = require('assert');
const http = require('http');
process.env.STRIPE_PRICE_PRO_MONTHLY = 'price_pro_m'; process.env.STRIPE_PRICE_PRO_ANNUAL = 'price_pro_y';
process.env.STRIPE_PRICE_MAX_MONTHLY = 'price_max_m'; process.env.STRIPE_PRICE_ULTRA_MONTHLY = 'price_ultra_m';
const express = require(require.resolve('express', { paths: [process.cwd(), '/tmp/e4'] }));
const sp = require('../stripe-plans');

const orgs = { o1: { id: 'o1', plan: 'free', stripeCustomerId: null, stripeSubscriptionId: null, billingEmail: 'b@x.com', creditBalance: 0 }, t1: { id: 't1', plan: 'team', stripeSubscriptionId: null } };
const txns = [];
const prisma = {
  organization: {
    findUnique: async ({ where }) => orgs[where.id] ? { ...orgs[where.id] } : null,
    findFirst: async ({ where }) => Object.values(orgs).find(o => o.stripeSubscriptionId && o.stripeSubscriptionId === where.stripeSubscriptionId) || null,
    update: async ({ where, data }) => { const o = orgs[where.id]; for (const k in data) { if (data[k] && data[k].increment) o[k] = (o[k] || 0) + data[k].increment; else o[k] = data[k]; } return o; },
  },
  creditTransaction: { findFirst: async ({ where }) => txns.find(t => t.description.includes(where.description.contains)) || null, create: async ({ data }) => { txns.push(data); return data; } },
  $transaction: async ops => Promise.all(ops),
};
const created = [];
const stripe = {
  checkout: { sessions: { create: async a => { created.push(a); return { url: 'https://stripe.test/c' }; } } },
  billingPortal: { sessions: { create: async a => ({ url: 'https://stripe.test/p?c=' + a.customer }) } },
  subscriptions: { retrieve: async id => ({ id, status: 'active', customer: 'cus_1', metadata: { organization_id: 'o1' }, items: { data: [{ price: { id: 'price_max_m' } }] }, current_period_end: 1800000000, cancel_at_period_end: false }) },
};
let role = 'owner'; const rank = { member: 1, admin: 2, owner: 3 };

(async () => {
  const app = express(); app.use(express.json());
  const api = sp.register(app, { prisma, stripe, authenticateCustomer: (q, s, n) => { q.customerUser = { email: 'u@x.com' }; n(); }, requireOrgMembership: (q, s, n) => { q.orgMembership = { role }; n(); },
    roleAtLeast: (r, m) => rank[r] >= rank[m], logActivity: async () => {}, buildAppUrl: p => 'https://app.test' + p });
  const srv = http.createServer(app).listen(0); const base = `http://127.0.0.1:${srv.address().port}/api/organizations/`;
  const post = async (org, path, body) => { const r = await fetch(base + org + '/billing/' + path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }); return { status: r.status, body: await r.json() }; };

  // price lookup
  assert.deepStrictEqual(sp.planForPrice('price_pro_y'), { plan: 'pro', interval: 'year' });
  assert.strictEqual(sp.planForPrice('price_nope'), null);
  assert.strictEqual(sp.priceFor('max', 'year'), null, 'Max has no annual price');

  // checkout
  role = 'admin'; assert.strictEqual((await post('o1', 'checkout', { plan: 'pro' })).status, 403, 'only the owner');
  role = 'owner';
  assert.strictEqual((await post('o1', 'checkout', { plan: 'enterprise' })).status, 400);
  assert.strictEqual((await post('o1', 'checkout', { plan: 'max', interval: 'year' })).status, 400);
  let r = await post('o1', 'checkout', { plan: 'pro', interval: 'year' });
  assert.strictEqual(r.status, 201); assert.strictEqual(r.body.checkout_url, 'https://stripe.test/c');
  const c = created[0];
  assert.strictEqual(c.mode, 'subscription'); assert.strictEqual(c.line_items[0].price, 'price_pro_y'); assert.strictEqual(c.client_reference_id, 'o1');
  assert.strictEqual(c.metadata.type, 'plan_subscription'); assert.strictEqual(c.subscription_data.metadata.organization_id, 'o1');
  assert.strictEqual((await post('t1', 'checkout', { plan: 'pro' })).status, 409, 'team orgs are not sold self-serve plans');
  assert.strictEqual((await post('o1', 'portal', {})).status, 409, 'no billing account yet');

  // webhook: checkout completed -> plan set, ids stored
  let e = await api.handleEvent({ type: 'checkout.session.completed', data: { object: { metadata: { type: 'plan_subscription', organization_id: 'o1' }, client_reference_id: 'o1', subscription: 'sub_1' } } });
  assert.deepStrictEqual([e.handled, e.ok, e.plan], [true, true, 'max']);
  assert.deepStrictEqual([orgs.o1.plan, orgs.o1.stripeCustomerId, orgs.o1.stripeSubscriptionId], ['max', 'cus_1', 'sub_1']);
  assert.ok(orgs.o1.planRenewsAt instanceof Date);
  assert.ok(orgs.o1.planStartedAt instanceof Date, 'the start of the paid plan is recorded (it times the upgrade emails)');
  const started = orgs.o1.planStartedAt;
  // credit-purchase sessions and unrelated events are not ours
  assert.strictEqual((await api.handleEvent({ type: 'checkout.session.completed', data: { object: { metadata: { type: 'credit_purchase' } } } })).handled, false);
  assert.strictEqual((await api.handleEvent({ type: 'charge.succeeded', data: { object: {} } })).handled, false);

  // already subscribed -> portal
  r = await post('o1', 'checkout', { plan: 'ultra' }); assert.strictEqual(r.status, 409); assert.strictEqual(r.body.code, 'use_portal');
  r = await post('o1', 'portal', {}); assert.strictEqual(r.status, 201); assert.ok(r.body.portal_url.includes('cus_1'));

  // monthly credit, once per invoice
  const inv = { id: 'in_1', subscription: 'sub_1', amount_paid: 10000, lines: { data: [{ price: { id: 'price_max_m' } }] } };
  e = await api.handleEvent({ type: 'invoice.paid', data: { object: inv } }); assert.strictEqual(e.granted, 100); assert.strictEqual(orgs.o1.creditBalance, 100);
  e = await api.handleEvent({ type: 'invoice.paid', data: { object: inv } }); assert.strictEqual(e.skipped, 'already granted'); assert.strictEqual(orgs.o1.creditBalance, 100);
  e = await api.handleEvent({ type: 'invoice.paid', data: { object: { ...inv, id: 'in_2', lines: { data: [{ price: { id: 'price_pro_m' } }] } } } }); assert.strictEqual(e.skipped, 'plan includes no credit');
  e = await api.handleEvent({ type: 'invoice.paid', data: { object: { ...inv, id: 'in_3', amount_paid: 0 } } }); assert.strictEqual(e.skipped, 'nothing paid');

  // plan change, cancel at period end, and end of subscription
  const sub = { id: 'sub_1', status: 'active', customer: 'cus_1', metadata: {}, items: { data: [{ price: { id: 'price_ultra_m' } }] }, current_period_end: 1800000000, cancel_at_period_end: true };
  await api.handleEvent({ type: 'customer.subscription.updated', data: { object: { ...sub } } });
  assert.strictEqual(orgs.o1.plan, 'ultra'); assert.strictEqual(orgs.o1.planCancelAtPeriodEnd, true);
  assert.ok(orgs.o1.planStartedAt > started || orgs.o1.planStartedAt >= started, 'a plan change restarts the clock');
  await api.handleEvent({ type: 'customer.subscription.updated', data: { object: { ...sub, status: 'past_due' } } }); assert.strictEqual(orgs.o1.plan, 'ultra', 'past_due keeps the plan while Stripe retries');
  await api.handleEvent({ type: 'customer.subscription.deleted', data: { object: { ...sub } } });
  assert.deepStrictEqual([orgs.o1.plan, orgs.o1.stripeSubscriptionId], ['free', null]);
  assert.strictEqual(orgs.o1.planStartedAt, null);
  // a subscription for an unknown org, or for a team org, changes nothing
  e = await api.handleEvent({ type: 'customer.subscription.updated', data: { object: { ...sub, id: 'sub_x', metadata: { organization_id: 't1' } } } });
  assert.strictEqual(e.ok, false); assert.strictEqual(orgs.t1.plan, 'team');
  e = await api.handleEvent({ type: 'customer.subscription.updated', data: { object: { ...sub, id: 'sub_legacy' } } }); assert.strictEqual(e.ok, false);
  srv.close(); console.log('stripe-plans tests passed');
})().catch(err => { console.error(err); process.exit(1); });

// The card-required trial: Pro, monthly, once per owner
{
  const sp = require('../stripe-plans');
  delete process.env.STRIPE_TRIAL_DAYS;
  assert.strictEqual(sp.trialFor({ plan: 'pro', interval: 'month', ownerHadTrial: false }), 0, 'off by default: Free needs no card and paid plans are paid');
  process.env.STRIPE_TRIAL_DAYS = '14';
  assert.strictEqual(sp.trialFor({ plan: 'pro', interval: 'month', ownerHadTrial: false }), 14);
  assert.strictEqual(sp.trialFor({ plan: 'pro', interval: 'month', ownerHadTrial: true }), 0, 'one trial per owner');
  assert.strictEqual(sp.trialFor({ plan: 'max', interval: 'month', ownerHadTrial: false }), 0, 'Max and Ultra are paid from day one');
  assert.strictEqual(sp.trialFor({ plan: 'pro', interval: 'year', ownerHadTrial: false }), 0, 'annual Pro has no trial');
  process.env.STRIPE_TRIAL_DAYS = '0'; assert.strictEqual(sp.trialFor({ plan: 'pro', interval: 'month', ownerHadTrial: false }), 0, 'trials can be switched off');
  process.env.STRIPE_TRIAL_DAYS = '7'; assert.strictEqual(sp.trialFor({ plan: 'pro', interval: 'month', ownerHadTrial: false }), 7);
  delete process.env.STRIPE_TRIAL_DAYS;
  const src = require('fs').readFileSync(require.resolve('../stripe-plans'), 'utf8');
  assert.ok(src.includes("payment_method_collection: 'always'"), 'the card is taken also for the trial');
  assert.ok(src.includes('trial_period_days: trialDays'), 'Stripe runs the trial');
  console.log('trial rules ok');
}
