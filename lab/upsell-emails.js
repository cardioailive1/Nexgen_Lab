'use strict';
// Upsell email service: a short series of emails to organizations that still have a plan above theirs, recommending
// the next step and explaining what it adds: Free -> Pro/Max/Ultra (4 emails), Pro -> Max/Ultra (2), Max -> Ultra (2).
// Ultra is the top plan, so it gets none. The existing trial and "you hit your limit" notices stay as they are; this
// series is separate and gentle: never closer than 5 days apart, never sent to an organization that is past a
// stage's window (so turning this on does not flood old accounts), and every email has a one-click unsubscribe.
// Free is timed from when the organization was created; Pro and Max from when the paid plan started (planStartedAt,
// set by the Stripe webhook), so a paid organization with no recorded start date gets nothing.
// Plan facts below are the same ones the Console plan cards show.
//
// Env: UPSELL_EMAILS=off turns the whole series off (UPGRADE_EMAILS=off does too). UNSUBSCRIBE_SECRET signs the
// unsubscribe links (falls back to SECRETS_ENCRYPTION_KEY). RESEND_API_KEY and EMAIL_FROM are needed to send.

const crypto = require('crypto');

const MIN_GAP_DAYS = 5;
const WINDOW_DAYS = 7;          // a stage is only sent from its day until this many days later
const MAX_PER_TICK = 200;
// day = days since the organization was created (Free) or since its paid plan started (Pro, Max) when the stage becomes due.
const SERIES = {
  free: [{ n: 1, day: 2 }, { n: 2, day: 9 }, { n: 3, day: 18 }, { n: 4, day: 35 }],
  pro:  [{ n: 1, day: 21 }, { n: 2, day: 60 }],
  max:  [{ n: 1, day: 30 }, { n: 2, day: 90 }],
};
const STAGES = [];
for (const plan of Object.keys(SERIES)) for (const s of SERIES[plan]) STAGES.push({ plan, n: s.n, day: s.day, kind: plan === 'free' ? 'upsell_' + s.n : `upsell_${plan}_${s.n}` });
const stagesFor = plan => STAGES.filter(s => s.plan === plan);
const MAX_DAY = Math.max(...STAGES.map(s => s.day));

const esc = t => String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const secret = () => process.env.UNSUBSCRIBE_SECRET || process.env.SECRETS_ENCRYPTION_KEY || '';
const unsubToken = orgId => crypto.createHmac('sha256', secret()).update('upsell-unsub:' + orgId).digest('hex').slice(0, 40);
function verifyToken(orgId, token) {
  if (!secret() || !orgId || !token) return false;
  const a = Buffer.from(unsubToken(orgId)), b = Buffer.from(String(token));
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

// Which stage (if any) is due for an organization, given its age, the stages already sent and the last send time.
function dueStage(ageDays, sentKinds, lastSentAt, now = Date.now(), plan = 'free') {
  if (lastSentAt && now - new Date(lastSentAt).getTime() < MIN_GAP_DAYS * 86400e3) return null;
  const sent = new Set(sentKinds);
  const due = stagesFor(plan).filter(s => ageDays >= s.day && ageDays <= s.day + WINDOW_DAYS && !sent.has(s.kind));
  return due.length ? due[due.length - 1] : null;
}

// Content per stage. Returns { subject, preheader, headline, blocks:[{h?, p?, items?}], cta }.
const PLAN_NAME = { free: 'Free', pro: 'Pro', max: 'Max' };
function paidContent(stage, org) {
  const name = org.name, key = stage.plan + stage.n;
  switch (key) {
    case 'pro1': return { subject: 'Reaching your Pro limits? Max has 5x the room', preheader: 'More usage, $100 of API credit every month and priority support.',
      headline: 'Need more room than Pro?',
      blocks: [
        { p: `${name} is on Pro. If your team keeps reaching the 5-hour usage limit, the next step is Max ($100 a month):` },
        { items: ['5x the usage of Pro.', '$100 of API credit included every month.', '60 requests a minute (Pro is 30).', 'Priority support.'] },
        { p: 'You can switch from the Console at any time with Manage billing, and the new plan applies straight away.' },
      ], cta: 'Compare Pro and Max' };
    case 'pro2': return { subject: 'For heavy use: NexGen Ultra', preheader: 'No 5-hour limit, $200 of API credit a month, the highest rate limits.',
      headline: 'The biggest allowance NexGen offers',
      blocks: [
        { p: 'If NexGen is now central to how your team works, Ultra ($200 a month) is built for that:' },
        { items: ['10x the usage of Pro, with a weekly limit only and no 5-hour limit.', '$200 of API credit included every month.', '120 requests a minute, the highest rate limits.', 'A priority queue and priority support.'] },
        { p: 'Max ($100 a month) sits in between if you only need a little more than Pro.' },
      ], cta: 'See Max and Ultra' };
    case 'max1': return { subject: 'Ultra: 2x the usage of Max, with no 5-hour limit', preheader: 'More usage, $200 of API credit a month, and a priority queue.',
      headline: 'Ready for Ultra?',
      blocks: [
        { p: `${name} is on Max. If you regularly use most of your allowance, Ultra ($200 a month) gives you more room:` },
        { items: ['10x the usage of Pro (Max is 5x), with a weekly limit only and no 5-hour limit.', '$200 of API credit included every month (Max includes $100).', '120 requests a minute (Max is 60).', 'A priority queue.'] },
        { p: 'You can switch at any time from the Console with Manage billing.' },
      ], cta: 'Compare Max and Ultra' };
    default: return { subject: 'Is Max still the right size for you?', preheader: 'A short note on when Ultra is worth it.',
      headline: 'Right-sizing your plan',
      blocks: [
        { p: `This is the last of these emails for ${name}. Ultra makes sense if you often reach your Max usage or need the highest rate limits and a priority queue. If you do not, Max is the right plan and nothing needs to change.` },
        { p: 'Questions about which plan fits? Reply to this email and a person will answer.' },
      ], cta: 'See the plans' };
  }
}
function content(stage, org) {
  if (stage.plan !== 'free') return paidContent(stage, org);
  const name = org.name;
  switch (stage.n) {
    case 1: return { subject: 'What NexGen Pro adds to your Free plan', preheader: 'Longer replies, the Pro model, agents, memory and API access.',
      headline: 'Get more from NexGen',
      blocks: [
        { p: `${name} is on the Free plan, which is a good way to try NexGen Flash. Here is what Pro ($20 a month, or $18 a month billed annually) adds when you are ready for more:` },
        { items: ['The NexGen Pro model as well as Flash.', 'About 10x the Free usage, with a limit that resets every 5 hours.', 'Replies up to 4,096 tokens (Free is 1,024) and 30 requests a minute (Free is 10).', 'Agents, memory and documents.', 'API access, paid with credits.', 'Email support.'] },
      ], cta: 'See the Pro plan' };
    case 2: return { subject: 'Build with agents, memory and the NexGen API', preheader: 'What you can do on a paid plan that you cannot on Free.',
      headline: 'Turn NexGen into part of your workflow',
      blocks: [
        { p: 'Free is built for trying NexGen in the Console. A paid plan lets you build with it:' },
        { items: ['Agents that use your documents and remember context between chats.', 'The API, so your own product or script can call NexGen models.', 'The Workbench for fine-tuning and deploying a model, which runs on your own RunPod account.', 'Room to keep working instead of waiting for a usage window to reset.'] },
        { p: 'Pro is $20 a month and you can cancel any time from the Console.' },
      ], cta: 'Choose a plan' };
    case 3: return { subject: 'Pro, Max or Ultra: which fits?', preheader: 'A quick comparison of the NexGen plans.',
      headline: 'Which NexGen plan fits?',
      blocks: [
        { items: ['Pro, $20 a month: Flash and Pro models, everyday work, agents, memory and API access.', 'Max, $100 a month: 5x the usage of Pro, $100 of API credit included each month, higher rate limits and priority support.', 'Ultra, $200 a month: 10x the usage of Pro with a weekly limit only, $200 of API credit included each month, the highest rate limits and a priority queue.'] },
        { p: 'Most people start on Pro and move up only if they keep reaching the limit. Team and Enterprise plans are available through support@corverxis.com.' },
      ], cta: 'Compare plans' };
    default: return { subject: 'A last note about your NexGen plan', preheader: 'Your Free plan stays as it is. Upgrade whenever it suits you.',
      headline: 'Your Free plan is still here',
      blocks: [
        { p: `This is the last of these emails for ${name}. Your Free plan is unchanged and nothing is expiring because of this message.` },
        { p: 'If you want longer replies, the Pro model, agents, memory or API access, Pro is $20 a month and can be cancelled any time. If you have questions, reply to this email and a person will answer.' },
      ], cta: 'See the plans' };
  }
}

function render(stage, org, { url, unsubUrl }) {
  const c = content(stage, org);
  const body = c.blocks.map(b => b.p ? `<p style="margin:0 0 12px;line-height:1.55">${esc(b.p)}</p>`
    : `<ul style="margin:0 0 14px;padding-left:20px;line-height:1.6">${b.items.map(i => `<li>${esc(i)}</li>`).join('')}</ul>`).join('');
  const html = `<div style="font-family:Arial,sans-serif;max-width:540px;margin:0 auto;color:#10243C">
    <div style="display:none;max-height:0;overflow:hidden">${esc(c.preheader)}</div>
    <h2 style="margin:0 0 14px">${esc(c.headline)}</h2>${body}
    <p style="margin:20px 0"><a href="${esc(url)}" style="background:#00A8D6;color:#fff;text-decoration:none;padding:11px 20px;border-radius:6px;display:inline-block">${esc(c.cta)}</a></p>
    <p style="margin:0 0 6px;font-size:13px;color:#4A6C84">Questions? Reply to this email or write to support@corverxis.com.</p>
    <p style="margin:18px 0 0;font-size:12px;color:#7A8FA6">You get this because you are the billing contact for ${esc(org.name)} on NexGen by Corverxis Technologies. <a href="${esc(unsubUrl)}" style="color:#7A8FA6">Unsubscribe from upgrade emails</a>.</p></div>`;
  const text = `${c.headline}\n\n` + c.blocks.map(b => b.p ? b.p : b.items.map(i => '- ' + i).join('\n')).join('\n\n') +
    `\n\n${c.cta}: ${url}\nQuestions? Reply to this email or write to support@corverxis.com.\n\nYou get this as the billing contact for ${org.name}. Unsubscribe: ${unsubUrl}`;
  return { subject: c.subject, html, text };
}

function register(app, { prisma, mailer, consoleUrl, orgEmailRecipients, authenticate, authorize }) {
  const enabled = () => process.env.UPSELL_EMAILS !== 'off' && process.env.UPGRADE_EMAILS !== 'off';
  const origin = () => new URL(consoleUrl()).origin;
  const links = org => ({ url: consoleUrl() + '?open=usage', unsubUrl: `${origin()}/api/upsell/unsubscribe?o=${encodeURIComponent(org.id)}&t=${unsubToken(org.id)}` });
  const headers = l => ({ 'List-Unsubscribe': `<${l.unsubUrl}>`, 'List-Unsubscribe-Post': 'List-Unsubscribe=One-Click' });

  async function sendStage(org, stage) {
    const to = await orgEmailRecipients(org); if (!to.length) return { sent: false, reason: 'no recipient' };
    let row;
    try { row = await prisma.upgradeNotice.create({ data: { organizationId: org.id, kind: stage.kind, periodKey: 'once' } }); }
    catch (e) { if (e.code === 'P2002') return { sent: false, duplicate: true }; throw e; }
    const l = links(org), m = render(stage, org, l);
    const r = await mailer.sendMail({ to, subject: m.subject, html: m.html, text: m.text, replyTo: 'support@corverxis.com', headers: headers(l) });
    if (!r.ok) { await prisma.upgradeNotice.delete({ where: { id: row.id } }).catch(() => {}); console.error('[mail] upsell failed:', r.error); return { sent: false, reason: r.error }; }
    return { sent: true, to };
  }

  // Hourly. Looks only at organizations that could still be inside a stage's window: Free ones created recently,
  // Pro and Max ones whose paid plan started recently.
  async function tick(now = Date.now()) {
    if (!enabled() || !mailer.configured() || !secret()) return { sent: 0 };
    let sent = 0;
    try {
      const since = new Date(now - (MAX_DAY + WINDOW_DAYS + 1) * 86400e3);
      const orgs = await prisma.organization.findMany({ where: { upgradeEmails: true, OR: [{ plan: 'free', createdAt: { gte: since } }, { plan: { in: ['pro', 'max'] }, planStartedAt: { gte: since } }] }, orderBy: { createdAt: 'asc' }, take: 2000 });
      for (const org of orgs) {
        if (sent >= MAX_PER_TICK) break;
        const notices = await prisma.upgradeNotice.findMany({ where: { organizationId: org.id }, select: { kind: true, sentAt: true } });
        const upsells = notices.filter(n => n.kind.startsWith('upsell_'));
        const last = notices.reduce((a, n) => (!a || n.sentAt > a ? n.sentAt : a), null);
        // Do not stack on top of a trial or limit notice sent in the last 2 days.
        if (notices.some(n => !n.kind.startsWith('upsell_') && now - new Date(n.sentAt).getTime() < 2 * 86400e3)) continue;
        // Free: only the creator's first organization gets the series, so one person is not emailed once per organization.
        if (org.plan === 'free') {
          const first = await prisma.organization.findFirst({ where: { createdByUserId: org.createdByUserId }, orderBy: { createdAt: 'asc' }, select: { id: true } });
          if (first && first.id !== org.id) continue;
        }
        const from = org.plan === 'free' ? org.createdAt : org.planStartedAt; if (!from) continue;
        const age = (now - new Date(from).getTime()) / 86400e3;
        const stage = dueStage(age, upsells.map(n => n.kind), last, now, org.plan);
        if (!stage) continue;
        const r = await sendStage(org, stage);
        if (r.sent) sent++;
      }
    } catch (e) { console.error('[mail] upsell tick:', e.message); }
    return { sent };
  }

  // One-click unsubscribe (the link in every email, also sent as a List-Unsubscribe header). GET shows a confirm button
  // so mail scanners that open links do not unsubscribe anyone; POST does it.
  const unsubPage = (msg, org, t) => `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Upgrade emails</title><body style="font-family:Arial,sans-serif;background:#021830;color:#D0E8FF;display:flex;min-height:100vh;align-items:center;justify-content:center;margin:0"><div style="max-width:420px;padding:28px;background:#0A1628;border:1px solid #1B3050;border-radius:10px"><h2 style="margin:0 0 10px">${esc(msg)}</h2>${org ? `<form method="POST" action="/api/upsell/unsubscribe?o=${encodeURIComponent(org)}&t=${encodeURIComponent(t)}"><p style="color:#7A9CC4;line-height:1.5">Stop upgrade and trial emails for this organization?</p><button style="background:#00A8D6;color:#fff;border:0;padding:10px 18px;border-radius:6px;cursor:pointer">Unsubscribe</button></form>` : ''}</div></body>`;
  app.get('/api/upsell/unsubscribe', (req, res) => {
    const o = String(req.query.o || ''), t = String(req.query.t || '');
    if (!verifyToken(o, t)) return res.status(400).type('html').send(unsubPage('This link is not valid.'));
    res.type('html').send(unsubPage('Unsubscribe from upgrade emails', o, t));
  });
  app.post('/api/upsell/unsubscribe', async (req, res) => {
    const o = String(req.query.o || ''), t = String(req.query.t || '');
    if (!verifyToken(o, t)) return res.status(400).type('html').send(unsubPage('This link is not valid.'));
    try { await prisma.organization.update({ where: { id: o }, data: { upgradeEmails: false } }); } catch (_) { return res.status(404).type('html').send(unsubPage('Organization not found.')); }
    res.type('html').send(unsubPage('You are unsubscribed. No more upgrade emails for this organization.'));
  });

  // Staff tools: preview an email and send a test to your own address.
  const staff = [authenticate, authorize('jobs:write')];
  const sampleOrg = { id: 'sample', name: 'Your Organization' };
  const pick = (plan, n) => stagesFor(SERIES[plan] ? plan : 'free').find(s => s.n === Number(n)) || stagesFor(SERIES[plan] ? plan : 'free')[0];
  app.get('/api/upsell/preview', ...staff, (req, res) => {
    const stage = pick(req.query.plan, req.query.stage);
    res.type('html').send(render(stage, sampleOrg, links(sampleOrg)).html);
  });
  app.post('/api/upsell/send-test', ...staff, async (req, res) => {
    const to = String(req.body.to || '').trim();
    if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(to)) return res.status(400).json({ error: 'Enter an email address.' });
    if (!mailer.configured()) return res.status(503).json({ error: 'Email is not configured (RESEND_API_KEY and EMAIL_FROM).' });
    if (!secret()) return res.status(503).json({ error: 'Set UNSUBSCRIBE_SECRET (or SECRETS_ENCRYPTION_KEY) so unsubscribe links can be signed.' });
    const stage = pick(req.body.plan, req.body.stage);
    const l = links(sampleOrg), m = render(stage, sampleOrg, l);
    const r = await mailer.sendMail({ to, subject: '[Test] ' + m.subject, html: m.html, text: m.text, replyTo: 'support@corverxis.com' });
    r.ok ? res.json({ sent: true }) : res.status(502).json({ error: r.error || 'Could not send.' });
  });
  app.get('/api/upsell/summary', ...staff, async (req, res) => {
    const rows = await prisma.upgradeNotice.groupBy({ by: ['kind'], where: { kind: { startsWith: 'upsell_' } }, _count: { _all: true } });
    res.json({ enabled: enabled(), mail_configured: mailer.configured(), signing_secret: !!secret(), stages: STAGES.map(s => ({ plan: s.plan, stage: s.n, day: s.day, sent: (rows.find(r => r.kind === s.kind) || { _count: { _all: 0 } })._count._all })) });
  });

  return { tick, sendStage };
}

module.exports = { register, STAGES, SERIES, stagesFor, dueStage, render, content, unsubToken, verifyToken, MIN_GAP_DAYS, WINDOW_DAYS };
