// The list of enterprise applications, read from the pages that already define them so there is one place to edit:
// every card in the Console's Enterprise tab, plus the products in the home page's "Live Products" section that the Console does not have.
'use strict';
const dec = t => String(t).replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&mdash;/g, '-').replace(/&middot;/g, '·').replace(/&#39;|&rsquo;/g, "'").replace(/&quot;/g, '"').replace(/&nbsp;/g, ' ').replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();
const norm = n => dec(n).toLowerCase().replace(/[^a-z0-9]/g, '');
// Sentences that make claims we have not verified are dropped; the rest is trimmed to a short blurb that keeps the review note.
const UNVERIFIED = /compliance|compliant|certif|accurate|guarantee|SOC ?2|HIPAA|GDPR|\d+\s?%|\d+\+/i;
function blurb(text) {
  const parts = dec(text).split(/(?<=[.!?])\s+/).filter(s => s && !UNVERIFIED.test(s));
  let out = '';
  for (const s of parts.slice(0, 3)) { if ((out + ' ' + s).length > 400) break; out = (out + ' ' + s).trim(); }
  return out;
}

function consoleApps(html) {
  const links = {}, lm = /var ENT_LINKS=\{([^}]*)\}/.exec(html);
  if (lm) for (const m of lm[1].matchAll(/'?([a-z-]+)'?:'([^']+)'/g)) links[m[1]] = m[2];
  const out = [], re = /<div class="ent-card" onclick="entRequest\('([^']+)'\)"/g; let m;
  while ((m = re.exec(html))) {
    const seg = html.slice(m.index, m.index + 5000), slug = m[1];
    const g = r => { const x = r.exec(seg); return x ? x[1] : ''; };
    const name = dec(g(/class="ent-name">([^<]*)/));
    if (!name) continue;
    out.push({ slug, name, tag: dec(g(/class="ent-sub">([^<]*)/)), desc: blurb(g(/class="ent-desc">([^<]*)/)), url: links[slug] || '', source: 'console' });
  }
  return out;
}

function homeApps(html) {
  const i = html.indexOf('id="nexgen-products"'); if (i < 0) return [];
  const seg = html.slice(i, html.indexOf('</section>', i)), out = [];
  for (const c of seg.split(/<!-- ── \d+\. /).slice(1)) {
    const name = dec((/font-size:20px;font-weight:800;color:#fff">([^<]*)</.exec(c) || [])[1] || '');
    const href = (/href="(https?:[^"]+)"/.exec(c) || [])[1] || '';
    const p = (/<p[^>]*>([\s\S]*?)<\/p>/.exec(c) || [])[1] || '';
    if (name && href) out.push({ slug: norm(name), name, tag: dec((/letter-spacing:2px;margin-top:2px">([^<]*)</.exec(c) || [])[1] || ''), desc: blurb(p), url: href, source: 'home' });
  }
  return out;
}

// Names the same product goes by in the two pages.
const SAME = { nexgenstudy: 'nexgenstudy', nexagentstudioapp: 'nexagentstudio', nexgenlegal: 'nexgenlegal', nexgenlife: 'nexgenlife' };
function buildApps(consoleHtml, homeHtml) {
  const c = consoleApps(consoleHtml), have = new Set(c.map(a => norm(a.name)));
  const extra = homeApps(homeHtml).filter(a => { const n = SAME[norm(a.name)] || norm(a.name); return !have.has(n) && !have.has(norm(a.name)); });
  return [...c, ...extra];
}
module.exports = { buildApps, consoleApps, homeApps, blurb };
