// AI search support for the public Corverxis site: robots.txt rules for named crawlers, llms.txt, sitemap.xml,
// IndexNow notices, and question-and-answer markup (JSON-LD) built from the page's own FAQ.
'use strict';
const https = require('https');

// Crawlers that fetch pages so AI products can find and cite us.
const SEARCH_BOTS = ['OAI-SearchBot', 'ChatGPT-User', 'Claude-SearchBot', 'Claude-User', 'PerplexityBot', 'Perplexity-User', 'Bingbot', 'Googlebot', 'Applebot', 'DuckAssistBot'];
// Crawlers that collect pages to train models. Controlled separately.
const TRAINING_BOTS = ['GPTBot', 'ClaudeBot', 'Google-Extended', 'Applebot-Extended', 'CCBot', 'Bytespider', 'Meta-ExternalAgent'];
const PUBLIC_PATHS = ['/', '/product', '/pricing', '/llms.txt'];
const PRIVATE_PATHS = ['/api/', '/v1/', '/console', '/home', '/lab'];   // /home duplicates /, the rest are apps

const trainingAllowed = () => String(process.env.AI_TRAINING_CRAWLERS || 'allow').toLowerCase() !== 'block';

function robotsTxt(origin, isSite) {
  if (!isSite) return 'User-agent: *\nDisallow: /\n';            // the staff Lab and the Console host are not for crawlers
  const group = (agents, allow) => agents.map(a => 'User-agent: ' + a).join('\n') + '\n' +
    (allow ? PUBLIC_PATHS.map(p => 'Allow: ' + p).join('\n') + '\n' + PRIVATE_PATHS.map(p => 'Disallow: ' + p).join('\n') : 'Disallow: /');
  const parts = [
    '# Corverxis Technologies. AI search crawlers are welcome on the public pages.',
    group(['*'], true),
    ...SEARCH_BOTS.map(b => group([b], true)),
    ...TRAINING_BOTS.map(b => group([b], trainingAllowed())),
    'Sitemap: ' + origin + '/sitemap.xml',
  ];
  return parts.join('\n\n') + '\n';
}

// Returns the rules that apply to a crawler for a path, using the longest matching rule (as search engines do).
function robotsAllows(robots, agent, p) {
  const groups = []; let cur = null;
  for (const raw of robots.split('\n')) {
    const l = raw.trim(); if (!l || l[0] === '#') continue;
    const [k, ...v] = l.split(':'); const key = k.toLowerCase(), val = v.join(':').trim();
    if (key === 'user-agent') { if (!cur || cur.rules.length) { cur = { agents: [], rules: [] }; groups.push(cur); } cur.agents.push(val.toLowerCase()); }
    else if ((key === 'allow' || key === 'disallow') && cur) cur.rules.push({ allow: key === 'allow', path: val });
  }
  const g = groups.find(x => x.agents.includes(agent.toLowerCase())) || groups.find(x => x.agents.includes('*'));
  if (!g) return true;
  let best = null;
  for (const r of g.rules) if (r.path && p.startsWith(r.path) && (!best || r.path.length >= best.path.length)) best = r;
  return best ? best.allow : true;
}

const PAGES = [{ path: '/', priority: '1.0' }, { path: '/product', priority: '0.9' }, { path: '/pricing', priority: '0.7' }];
function sitemapXml(origin) {
  return '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' +
    PAGES.map(p => `  <url><loc>${origin}${p.path === '/' ? '/' : p.path}</loc><priority>${p.priority}</priority></url>`).join('\n') + '\n</urlset>\n';
}

// plans: [{name, price, per, sub}] read from the Console's own plan list so prices cannot drift.
function llmsTxt(origin, plans) {
  const money = p => p.price + (p.per || '') + (p.sub ? ' (' + p.sub + ')' : '');
  return [
    '# Corverxis Technologies',
    '',
    '> Corverxis Technologies builds AI models and enterprise applications. NexGen is a family of fine-tuned models with a safety layer around every request. Axiom is our own multimodal mixture-of-experts series, trained from scratch.',
    '',
    '## Models and their status',
    '- NexGen Flash: fine-tuned model, available in the Console.',
    '- NexGen Pro: fine-tuned model, available in the Console.',
    '- NexGen Ultra: fine-tuned model, hosting coming soon.',
    '- Axiom Seed: 1B proof model, trained on demo data only.',
    '- Axiom Core: design (102.8B total, 5.3B active parameters). Not trained yet.',
    '- Axiom Apex: design. Not trained yet.',
    '- Axiom Zenith: the 1.8 trillion parameter model (about 47B active), in development. Not trained yet.',
    '- We have not published benchmark scores.',
    '',
    '## Plans',
    ...plans.map(p => `- ${p.name}: ${money(p)}`),
    '',
    '## Enterprise applications',
    '- NexChat Enterprise, NexAgent Studio, NexGen Console, NexCloud',
    '- NexGen Study: https://nexgenaistudy.com/',
    '- NexGenLife: https://nexgenailife.com/',
    '- NexGenLegal: https://nexgenailegal.com/',
    '- NexGen Finance: https://nexgenaifinance.com/',
    '',
    '## Pages',
    `- [Home](${origin}/): what Corverxis does`,
    `- [Product](${origin}/product): models, the Axiom series, the Frontier Lab, safety, API request builder, FAQ`,
    `- [Pricing](${origin}/pricing): plans and usage`,
    `- [Console](${origin}/console): sign in to use the models`,
    '',
    '## Contact',
    '- support@corverxis.com',
    '',
  ].join('\n');
}

// ── Question-and-answer markup ──
const dec = t => t.replace(/<[^>]+>/g, '').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&mdash;/g, '-').replace(/&rarr;/g, '').replace(/&#39;|&rsquo;/g, "'").replace(/&quot;/g, '"').replace(/\s+/g, ' ').trim();
function faqFromHtml(html) {
  const out = [], re = /<div class="q[^"]*"[^>]*><button[^>]*>([\s\S]*?)<\/button><div><p>([\s\S]*?)<\/p><\/div><\/div>/g; let m;
  while ((m = re.exec(html))) out.push({ q: dec(m[1]), a: dec(m[2]) });
  return out;
}
const ld = o => '<script type="application/ld+json">' + JSON.stringify(o).replace(/</g, '\\u003c') + '</script>';
const faqLd = faq => ({ '@context': 'https://schema.org', '@type': 'FAQPage', mainEntity: faq.map(f => ({ '@type': 'Question', name: f.q, acceptedAnswer: { '@type': 'Answer', text: f.a } })) });
const orgLd = origin => ({ '@context': 'https://schema.org', '@graph': [
  { '@type': 'Organization', name: 'Corverxis Technologies', url: origin + '/', email: 'support@corverxis.com', description: 'AI models and enterprise applications.' },
  { '@type': 'WebSite', name: 'Corverxis Technologies', url: origin + '/' },
] });

// Adds the canonical link and structured data to a page's <head>. kind: 'home' | 'product' | 'pricing'.
function decorate(html, kind, origin) {
  const canon = origin + (kind === 'home' ? '/' : '/' + kind);
  let extra = html.includes('rel="canonical"') ? '' : `<link rel="canonical" href="${canon}">`;
  if (kind === 'home') extra += ld(orgLd(origin));
  if (kind === 'product') { const faq = faqFromHtml(html); if (faq.length) extra += ld(faqLd(faq)); }
  const i = html.search(/<\/head>/i);
  return i < 0 ? html : html.slice(0, i) + extra + html.slice(i);
}

// ── IndexNow: tells Bing (and so Copilot) that pages changed. Needs INDEXNOW_KEY; the key file is served at /<key>.txt. ──
function indexNow(host, key, urls) {
  return new Promise(resolve => {
    const body = JSON.stringify({ host, key, keyLocation: `https://${host}/${key}.txt`, urlList: urls });
    const req = https.request({ hostname: 'api.indexnow.org', path: '/indexnow', method: 'POST', headers: { 'Content-Type': 'application/json; charset=utf-8', 'Content-Length': Buffer.byteLength(body) }, timeout: 15000 },
      r => { r.resume(); r.on('end', () => resolve({ ok: r.statusCode >= 200 && r.statusCode < 300, status: r.statusCode })); });
    req.on('error', e => resolve({ ok: false, error: e.message })); req.on('timeout', () => { req.destroy(); resolve({ ok: false, error: 'timeout' }); });
    req.end(body);
  });
}
const indexNowKeyOk = k => /^[A-Za-z0-9-]{8,128}$/.test(k || '');

// Reads the plan list from the Console's NX_PLANS so llms.txt always shows the prices the Console shows.
function plansFromConsole(html) {
  const ps = html.indexOf('var NX_PLANS = ['), pe = html.indexOf('];', ps), out = [];
  if (ps < 0) return out;
  const re = /\{\s*id:'([a-z]+)',\s*name:'([^']*)',\s*price:'([^']*)',\s*per:'([^']*)'(?:,\s*sub:'([^']*)')?/g; let m;
  const seg = html.slice(ps, pe);
  while ((m = re.exec(seg))) out.push({ id: m[1], name: m[2], price: m[3], per: m[4], sub: m[5] || '' });
  return out;
}

module.exports = { plansFromConsole, SEARCH_BOTS, TRAINING_BOTS, PUBLIC_PATHS, PRIVATE_PATHS, trainingAllowed, robotsTxt, robotsAllows, sitemapXml, llmsTxt, faqFromHtml, faqLd, decorate, indexNow, indexNowKeyOk, PAGES };
