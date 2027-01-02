'use strict';
// Paid plans through Stripe Checkout (subscriptions): Pro, Max, Ultra.
// Flow: the owner clicks Upgrade in the Console -> POST /billing/checkout -> Stripe Checkout (subscription, tagged with the
// organization id) -> webhook sets organization.plan. Manage / cancel / change card goes through the Stripe customer portal.
// Plans are only changed for the organization whose subscription the event belongs to; Team and Enterprise are never touched.

// Stripe price ids come from env (create the prices in Stripe, then type the ids into Render).
const PLAN_PRICES = () => ({
  pro:   { month: process.env.STRIPE_PRICE_PRO_MONTHLY,   year: process.env.STRIPE_PRICE_PRO_ANNUAL },
  max:   { month: process.env.STRIPE_PRICE_MAX_MONTHLY },
  ultra: { month: process.env.STRIPE_PRICE_ULTRA_MONTHLY },
});
// API credit included with each paid monthly invoice (what the plan cards promise).
const INCLUDED_CREDIT = { pro: 0, max: 100, ultra: 200 };
// Optional card-on-file trial for Pro: set STRIPE_TRIAL_DAYS (off by default, since Free needs no card). When on, the first time an
// owner subscribes to Pro, Stripe takes the card and gives that many free days, then bills Pro monthly. One trial per owner.
const TRIAL_DAYS = () => { const n = parseInt(process.env.STRIPE_TRIAL_DAYS, 10); return Number.isFinite(n) && n >= 0 ? n : 0; };
const TRIAL_PLAN = 'pro';
/** Whether a checkout gets the free trial: Pro, monthly, trials switched on, and this owner has never started one. */
function trialFor({ plan, interval, ownerHadTrial }) { return plan === TRIAL_PLAN && interval === 'month' && TRIAL_DAYS() > 0 && !ownerHadTrial ? TRIAL_DAYS() : 0; }
const PAID = ['pro', 'max', 'ultra'];
const ACTIVE = new Set(['active', 'trialing', 'past_due']);

function priceFor(plan, interval) { const p = PLAN_PRICES()[plan]; return p && p[interval === 'year' ? 'year' : 'month'] || null; }
function planForPrice(priceId) {
  if (!priceId) return null;
  const all = PLAN_PRICES();
  for (const plan of Object.keys(all)) for (const k of Object.keys(all[plan])) if (all[plan][k] === priceId) return { plan, interval: k };
  return null;
}
const subPrice = sub => sub && sub.items && sub.items.data && sub.items.data[0] && sub.items.data[0].price && sub.items.data[0].price.id;

function register(app, { prisma, stripe, authenticateCustomer, requireOrgMembership, roleAtLeast, logActivity, buildAppUrl }) {
  const owner = (req, res) => roleAtLeast(req.orgMembership.role, 'owner') ? true : (res.status(403).json({ error: 'Only the organization owner can change the plan or billing.' }), false);

  app.get('/api/organizations/:orgId/billing', authenticateCustomer, requireOrgMembership, async (req, res) => {
    const o = await prisma.organization.findUnique({ where: { id: req.params.orgId }, select: { plan: true, stripeCustomerId: true, stripeSubscriptionId: true, planRenewsAt: true, planCancelAtPeriodEnd: true } });
    res.json({ plan: o.plan, subscribed: !!o.stripeSubscriptionId, renews_at: o.planRenewsAt, cancels_at_period_end: !!o.planCancelAtPeriodEnd, can_manage: !!o.stripeCustomerId, configured: !!stripe });
  });

  app.post('/api/organizations/:orgId/billing/checkout', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!owner(req, res)) return;
    if (!stripe) return res.status(503).json({ error: 'Payments are not configured on this server.' });
    try {
      const plan = String(req.body.plan || ''), interval = req.body.interval === 'year' ? 'year' : 'month';
      if (!PAID.includes(plan)) return res.status(400).json({ error: 'Choose Pro, Max or Ultra. Team and Enterprise plans are arranged with support@corverxis.com.' });
      const price = priceFor(plan, interval);
      if (!price) return res.status(400).json({ error: interval === 'year' ? 'Annual billing is not available for that plan.' : 'That plan is not available for purchase yet.' });
      const o = await prisma.organization.findUnique({ where: { id: req.params.orgId }, select: { plan: true, stripeCustomerId: true, stripeSubscriptionId: true, billingEmail: true } });
      if (['team', 'enterprise'].includes(o.plan)) return res.status(409).json({ error: 'Your organization is on a Team or Enterprise plan. Contact support@corverxis.com to change it.' });
      if (o.stripeSubscriptionId) return res.status(409).json({ error: 'You already have a subscription. Use Manage billing to change or cancel it.', code: 'use_portal' });
      const org = await prisma.organization.findUnique({ where: { id: req.params.orgId }, select: { createdByUserId: true } });
      const ownerHadTrial = !!(await prisma.organization.findFirst({ where: { createdByUserId: org.createdByUserId, OR: [{ trialStartedAt: { not: null } }, { stripeSubscriptionId: { not: null } }] }, select: { id: true } }));
      const trialDays = trialFor({ plan, interval, ownerHadTrial });
      const meta = { type: 'plan_subscription', organization_id: req.params.orgId, plan, interval, ...(trialDays ? { trial_days: String(trialDays) } : {}) };
      const session = await stripe.checkout.sessions.create({
        mode: 'subscription', line_items: [{ price, quantity: 1 }],
        client_reference_id: req.params.orgId, metadata: meta, subscription_data: { metadata: meta, ...(trialDays ? { trial_period_days: trialDays } : {}) },
        payment_method_collection: 'always',   // the card is always taken, also for the free trial
        ...(o.stripeCustomerId ? { customer: o.stripeCustomerId } : { customer_email: o.billingEmail || (req.customerUser && req.customerUser.email) || undefined }),
        allow_promotion_codes: true,
        success_url: `${buildAppUrl('/console')}?billing=success`, cancel_url: `${buildAppUrl('/console')}?billing=cancelled`,
      });
      if (logActivity) await logActivity(req, 'billing.checkout_started', req.params.orgId, { org_id: req.params.orgId, plan, interval });
      res.status(201).json({ checkout_url: session.url, trial_days: trialDays });
    } catch (e) {
      // Stripe errors carry a type and code (never the key). Logged so the reason shows in Render's logs too.
      console.error('[billing] checkout failed:', e.type || e.name || 'Error', e.code || '', e.message, e.requestId ? '(Stripe request ' + e.requestId + ')' : '');
      res.status(500).json({ error: 'Could not start checkout: ' + e.message, source: e.type && /^Stripe/.test(e.type) ? 'stripe' : 'server', stripe_code: e.code || undefined });
    }
  });

  app.post('/api/organizations/:orgId/billing/portal', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!owner(req, res)) return;
    if (!stripe) return res.status(503).json({ error: 'Payments are not configured on this server.' });
    try {
      const o = await prisma.organization.findUnique({ where: { id: req.params.orgId }, select: { stripeCustomerId: true } });
      if (!o || !o.stripeCustomerId) return res.status(409).json({ error: 'No billing account yet. Upgrade first.' });
      const s = await stripe.billingPortal.sessions.create({ customer: o.stripeCustomerId, return_url: buildAppUrl('/console') });
      res.status(201).json({ portal_url: s.url });
    } catch (e) {
      console.error('[billing] portal failed:', e.type || e.name || 'Error', e.code || '', e.message);
      res.status(500).json({ error: 'Could not open billing: ' + e.message, source: e.type && /^Stripe/.test(e.type) ? 'stripe' : 'server', stripe_code: e.code || undefined });
    }
  });

  // Applies a subscription's state to the organization it belongs to.
  async function applySubscription(sub, orgIdHint) {
    const orgId = orgIdHint || (sub.metadata && sub.metadata.organization_id);
    let org = orgId ? await prisma.organization.findUnique({ where: { id: orgId } }) : null;
    if (!org) org = await prisma.organization.findFirst({ where: { stripeSubscriptionId: sub.id } });
    if (!org) return { ok: false, reason: `No organization for subscription ${sub.id}` };
    if (['team', 'enterprise'].includes(org.plan)) return { ok: false, reason: `Organization ${org.id} is on ${org.plan}; not changed` };
    if (org.stripeSubscriptionId && org.stripeSubscriptionId !== sub.id) return { ok: false, reason: `Organization ${org.id} already has subscription ${org.stripeSubscriptionId}` };
    const hit = planForPrice(subPrice(sub));
    const live = ACTIVE.has(sub.status) && hit;
    const periodEnd = sub.current_period_end || (sub.items && sub.items.data[0] && sub.items.data[0].current_period_end);
    await prisma.organization.update({ where: { id: org.id }, data: live
      ? { plan: hit.plan, ...(org.plan !== hit.plan || !org.planStartedAt ? { planStartedAt: new Date() } : {}), stripeCustomerId: String(sub.customer), stripeSubscriptionId: sub.id, planRenewsAt: periodEnd ? new Date(periodEnd * 1000) : null, planCancelAtPeriodEnd: !!sub.cancel_at_period_end,
          ...(sub.status === 'trialing' && !org.trialStartedAt ? { trialStartedAt: new Date((sub.trial_start || Math.floor(Date.now() / 1000)) * 1000) } : {}) }
      : { plan: 'free', planStartedAt: null, stripeSubscriptionId: null, planRenewsAt: null, planCancelAtPeriodEnd: false } });
    return { ok: true, organizationId: org.id, plan: live ? hit.plan : 'free' };
  }

  // Monthly API credit that the plan includes, once per paid invoice.
  async function grantIncludedCredit(invoice) {
    if (!invoice.subscription || !(invoice.amount_paid > 0)) return { ok: true, skipped: 'nothing paid' };
    const org = await prisma.organization.findFirst({ where: { stripeSubscriptionId: String(invoice.subscription) } });
    if (!org) return { ok: false, reason: `No organization for subscription ${invoice.subscription}` };
    const line = invoice.lines && invoice.lines.data && invoice.lines.data[0];
    const hit = planForPrice(line && line.price && line.price.id);
    const amt = hit && hit.interval === 'month' ? INCLUDED_CREDIT[hit.plan] : 0;
    if (!amt) return { ok: true, skipped: 'plan includes no credit' };
    const tag = `[${invoice.id}]`;
    if (await prisma.creditTransaction.findFirst({ where: { organizationId: org.id, description: { contains: tag } } })) return { ok: true, skipped: 'already granted' };
    await prisma.$transaction([
      prisma.organization.update({ where: { id: org.id }, data: { creditBalance: { increment: amt } } }),
      prisma.creditTransaction.create({ data: { organizationId: org.id, type: 'bonus', amountUsd: amt, description: `${hit.plan[0].toUpperCase() + hit.plan.slice(1)} plan: monthly API credit ${tag}` } }),
    ]);
    return { ok: true, organizationId: org.id, granted: amt };
  }

  // Returns true when the event was a plan-subscription event (so the legacy handler must not also process it).
  async function handleEvent(event) {
    const obj = event.data.object;
    if (event.type === 'checkout.session.completed') {
      if (!obj.metadata || obj.metadata.type !== 'plan_subscription') return { handled: false };
      if (!obj.subscription) return { handled: true, ok: false, reason: 'Checkout session has no subscription' };
      const sub = await stripe.subscriptions.retrieve(String(obj.subscription));
      return { handled: true, ...(await applySubscription(sub, obj.client_reference_id || obj.metadata.organization_id)) };
    }
    if (event.type === 'customer.subscription.created' || event.type === 'customer.subscription.updated' || event.type === 'customer.subscription.deleted') {
      if (event.type === 'customer.subscription.deleted') obj.status = 'canceled';
      return { handled: true, ...(await applySubscription(obj)) };
    }
    if (event.type === 'invoice.paid') return { handled: true, ...(await grantIncludedCredit(obj)) };
    return { handled: false };
  }
  return { handleEvent, applySubscription, grantIncludedCredit };
}

module.exports = { register, planForPrice, priceFor, trialFor, TRIAL_DAYS, INCLUDED_CREDIT, PLAN_PRICES };
