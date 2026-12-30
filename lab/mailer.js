// Sends email through Resend's HTTPS API. Set RESEND_API_KEY and EMAIL_FROM (an address on a domain verified in Resend,
// e.g. "NexGen <notifications@corverxis.com>"). Without them nothing is sent and callers get { ok:false, skipped:true }.
'use strict';
const configured = () => !!(process.env.RESEND_API_KEY && process.env.EMAIL_FROM);
let warned = false;
async function sendMail({ to, subject, html, text, replyTo, headers }) {
  if (!configured()) {
    if (!warned) { warned = true; console.log('[mail] RESEND_API_KEY / EMAIL_FROM not set — emails are skipped.'); }
    return { ok: false, skipped: true };
  }
  const list = (Array.isArray(to) ? to : [to]).filter(Boolean);
  if (!list.length) return { ok: false, skipped: true, error: 'no recipient' };
  try {
    const r = await fetch('https://api.resend.com/emails', {
      method: 'POST',
      headers: { Authorization: 'Bearer ' + process.env.RESEND_API_KEY, 'Content-Type': 'application/json' },
      body: JSON.stringify({ from: process.env.EMAIL_FROM, to: list, subject, html, text, reply_to: replyTo || process.env.EMAIL_REPLY_TO || undefined, headers: headers || undefined }),
      signal: AbortSignal.timeout(15000),
    });
    if (!r.ok) { const t = await r.text().catch(() => ''); return { ok: false, error: `Resend ${r.status}: ${t.slice(0, 200)}` }; }
    return { ok: true };
  } catch (e) { return { ok: false, error: e.message }; }
}
module.exports = { sendMail, configured };
