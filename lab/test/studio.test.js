'use strict';
// Studio (research, website, slides) and the image-edit / video routes. No network and no express needed.
// Run: node test/studio.test.js   (slides need pptxgenjs; in a bare sandbox use NODE_PATH=/path/with/pptxgenjs)
const assert = require('assert');
const studio = require('../studio'), slides = require('../studio-slides'), media = require('../media-output');

(async () => {
  // ── parsing helpers
  assert.strictEqual(studio.extractHtml('Sure!\n```html\n<!doctype html><html><head></head><body><p>x</p></body></html>\n```'), '<!doctype html><html><head></head><body><p>x</p></body></html>');
  assert.strictEqual(studio.extractHtml('<!doctype html><html><body><p>cut off'), null);          // ran out of tokens
  assert.strictEqual(studio.extractHtml('I cannot do that'), null);
  assert.deepStrictEqual(studio.parseJson('here: ```json\n["a","b"]\n```'), ['a', 'b']);
  assert.strictEqual(studio.parseJson('no json'), null);
  assert.strictEqual(studio.htmlToText('<style>a{}</style><p>Hi &amp; bye</p><script>x()</script>'), 'Hi & bye');

  // ── research: plan -> search -> read -> notes -> report; bad citations dropped
  const calls = [];
  const deps = {
    chat: async ({ system, messages }) => {
      calls.push(messages[0].content.length);
      const m = messages[0].content;
      if (/Break this into/.test(m)) return '["what is moe", "moe cost"]';
      if (/QUESTION: what is moe/.test(m)) return '- Experts are sparse [1]\n- Routing picks few [2]';
      if (/QUESTION: moe cost/.test(m)) return '- Cheaper per token [2]';
      return 'Summary: MoE is sparse [1][2]. It costs less [2]. A made-up claim [9].\n\n## Detail\nMore [1].';
    },
    search: async q => [{ title: 'A', url: 'https://a.example/x', snippet: 's'.repeat(100) }, { title: 'B', url: 'https://b.example/y', snippet: 't'.repeat(100) }, { title: 'bad', url: 'javascript:alert(1)', snippet: 'z'.repeat(100) }],
    fetchPage: async url => 'page text for ' + url + ' '.repeat(1) + 'w'.repeat(3000),
  };
  const steps = [];
  const r = await studio.runResearch({ question: 'How do MoE models compare?', depth: 'quick' }, deps, s => steps.push(s));
  assert.strictEqual(r.sources.length, 2);                                   // the javascript: url never becomes a source; same urls reused across questions
  assert.ok(!/\[9\]/.test(r.report), 'an invented source id must be removed');
  assert.ok(/## Sources\n1\. \[A\]\(https:\/\/a\.example\/x\) \u2014 secondary\n2\. \[B\]/.test(r.report));
  assert.ok(/Warning: none of these sources is a primary or official one/.test(r.report));   // all blogs: the report says so
  assert.ok(/Check the sources/.test(r.report));
  assert.ok(Math.max(...calls) < 12000, 'every model call stays inside the small window: ' + Math.max(...calls));
  assert.ok(steps.some(s => /Reading/.test(s)) && steps.some(s => /Writing the report/.test(s)));
  // source quality: tiers, ordering, labels, warnings
  const Q = 'What does OpenAI charge for its API?';
  const tiers = { 'https://arxiv.org/abs/2505.11415v2': 'primary', 'https://www.sec.gov/x': 'primary', 'https://www.gov.uk/x': 'primary', 'https://cs.stanford.edu/a': 'primary', 'https://www.ox.ac.uk/x': 'primary',
    'https://developers.openai.com/api/pricing': 'official', 'https://openai.com/api/pricing/': 'official', 'https://docs.example.com/x': 'official', 'https://en.wikipedia.org/wiki/X': 'reference',
    'https://www.aipricing.guru/pricing/': 'secondary', 'https://govfake.com/x': 'secondary', 'https://sivaro.in/a': 'secondary', 'not a url': 'secondary' };
  for (const [u, t] of Object.entries(tiers)) assert.strictEqual(studio.sourceTier(u, Q), t, u);
  assert.strictEqual(studio.sourceTier('https://openai.com/x', 'best coffee in Portland'), 'secondary');
  const Qai = 'How do AI companies price API access and what limits apply?';
  for (const u of ['https://claude.com/pricing', 'https://openai.com/api/pricing/', 'https://ai.google.dev/pricing', 'https://mistral.ai/pricing', 'https://www.anthropic.com/pricing']) assert.strictEqual(studio.sourceTier(u, Qai), 'official', u);   // vendors' own sites, question names none of them
  assert.strictEqual(studio.sourceTier('https://claude.com/pricing', 'best coffee in Portland'), 'secondary');   // the list only applies to AI questions
  assert.strictEqual(studio.sourceTier('https://pricepertoken.com/', Qai), 'secondary');
  assert.strictEqual(studio.sourceTier('https://notopenai.com/x', Qai), 'secondary');                                 // not a subdomain match
  // long page: the part that answers the question is kept, not only the first characters
  const nav = 'Home Products Company Careers Blog Contact Login Sign up. '.repeat(120);
  const price = 'Standard plan: $8.00 per 1M input tokens and $40.00 per 1M output tokens. Rate limits: 500 requests per minute.';
  const long = nav + price + ' ' + nav;
  const ex = studio.pickExcerpt(long, 'what are the api token prices and rate limits', 2200);
  assert.ok(ex.length <= 2200 + 20 && ex.includes('$8.00 per 1M input tokens') && ex.includes('500 requests per minute'), ex.slice(0, 120));
  assert.ok(!long.slice(0, 2200).includes('$8.00'), 'the naive first-2200 cut would have missed it');
  assert.strictEqual(studio.pickExcerpt('short page', 'x', 100), 'short page');
  assert.ok(studio.pickExcerpt(long, 'api prices', 1500).startsWith('Home Products'));                                   // the opening is always kept
   // a company is "official" only when the question names it
  assert.strictEqual(studio.sourceTier('https://ai.com/x', 'ai tools'), 'secondary');                       // very short names are never matched
  const mixed = await studio.runResearch({ question: Q, depth: 'quick' }, { ...deps, search: async () => [
    { title: 'Blog', url: 'https://sivaro.in/a', snippet: 's'.repeat(100) }, { title: 'Comparison', url: 'https://www.aipricing.guru/pricing/', snippet: 't'.repeat(100) },
    { title: 'OpenAI pricing', url: 'https://openai.com/api/pricing/', snippet: 'u'.repeat(100) }, { title: 'Paper', url: 'https://arxiv.org/abs/2505.11415', snippet: 'v'.repeat(100) }] });
  assert.deepStrictEqual(mixed.sources.map(s => [s.title, s.tier]), [['Paper', 'primary'], ['OpenAI pricing', 'official']]);   // the best two were read first, blogs left out
  assert.ok(/\u2014 primary/.test(mixed.report) || /\u2014 official/.test(mixed.report));
  assert.ok(!/Warning: none|most of these sources are secondary/.test(mixed.report));
  const mostlyBlogs = await studio.runResearch({ question: 'something about coffee', depth: 'quick' }, { ...deps, search: async () => [
    { title: 'B1', url: 'https://one.example/a', snippet: 's'.repeat(100) }, { title: 'B2', url: 'https://two.example/b', snippet: 't'.repeat(100) }, { title: 'W', url: 'https://en.wikipedia.org/wiki/Coffee', snippet: 'u'.repeat(100) }] });
  assert.deepStrictEqual(mostlyBlogs.sources.map(s => s.tier), ['reference', 'secondary']);
  assert.ok(!/Warning: none/.test(mostlyBlogs.report));                                                       // one of two is not secondary: no warning
  let planPrompt = ''; await studio.runResearch({ question: Q, depth: 'quick' }, { ...deps, chat: async o => { if (/Break this into/.test(o.messages[0].content)) planPrompt = o.messages[0].content; return deps.chat(o); } });
  assert.ok(/original source/.test(planPrompt));                                                              // planning asks for an original-source question
  // a sentence backed only by secondary sources is marked with a dagger, with a footnote; well-sourced sentences are not
  const dag = await studio.runResearch({ question: Qai, depth: 'quick' }, { ...deps, search: async () => [{ title: 'Blog', url: 'https://sivaro.in/a', snippet: 's'.repeat(100) }, { title: 'Vendor', url: 'https://claude.com/pricing', snippet: 't'.repeat(100) }],
    chat: async o => { const m = o.messages[0].content; if (/Break this into/.test(m)) return '["q1"]'; if (/QUESTION: q1/.test(m)) return '- x [1]'; if (/QUESTION:/.test(m)) return 'Only a blog says this [2]. The vendor says that [1]. Both say this [1][2].'; return '- n'; } });   // the vendor is read first, so it is source 1
  assert.ok(/Only a blog says this \[2\]\u2020\./.test(dag.report) && /The vendor says that \[1\]\./.test(dag.report) && /Both say this \[1\]\[2\]\./.test(dag.report), dag.report);
  assert.ok(/\u2020 Supported only by secondary sources/.test(dag.report));
  // pages that give no text are reported as snippet-only, with a warning
  const thin = await studio.runResearch({ question: Qai, depth: 'quick' }, { ...deps, fetchPage: async url => (/claude\.com\/pricing/.test(url) ? '' : 'w'.repeat(3000)), search: async () => [{ title: 'Vendor', url: 'https://claude.com/pricing', snippet: 's'.repeat(100) }, { title: 'Docs', url: 'https://platform.claude.com/docs/x', snippet: 't'.repeat(100) }] });
  assert.deepStrictEqual(thin.sources.map(x => x.title + ':' + x.read).sort(), ['Docs:page', 'Vendor:snippet']);
  assert.ok(/\u2014 official, search snippet only/.test(thin.report) && /1 of these page gave no readable text/.test(thin.report) && /JavaScript/.test(thin.report));
  assert.ok(!/search snippet only/.test(mixed.report));                                                          // pages that were read carry no such note
  // a pricing page whose text has no amounts is flagged; one with amounts is not
  const nofig = await studio.runResearch({ question: Qai, depth: 'quick' }, { ...deps, fetchPage: async url => (/claude\.com\/pricing/.test(url) ? 'Plans and pricing. Choose a plan. Compare features. '.repeat(20) : 'Input: $8.00 per 1M tokens. ' + 'w'.repeat(400)), search: async () => [{ title: 'Vendor', url: 'https://claude.com/pricing', snippet: 's'.repeat(100) }, { title: 'Docs', url: 'https://platform.claude.com/docs/x', snippet: 't'.repeat(100) }] });
  assert.deepStrictEqual(nofig.sources.map(x => x.title + ':' + x.no_figures).sort(), ['Docs:false', 'Vendor:true']);
  assert.ok(/\u2014 official, no prices in the page text/.test(nofig.report) && /1 of these page has readable text but no prices/.test(nofig.report));
  const notMoney = await studio.runResearch({ question: 'Who wrote the Mixtral paper?', depth: 'quick' }, { ...deps, fetchPage: async () => 'Plain text with no money. '.repeat(30), search: async () => [{ title: 'P', url: 'https://arxiv.org/abs/2401.04088', snippet: 's'.repeat(100) }] });
  assert.ok(notMoney.sources.every(x => x.no_figures === false));                                               // only price questions look for prices
  // fetchReadable: redirects are followed hop by hop, and a failure says why
  const page = '<html><head><title>t</title></head><body><main>' + 'Readable pricing text. '.repeat(30) + '</main></body></html>';
  const mk = routes => { const seen = []; const f = async o => { seen.push(o.url); const r = routes[o.url]; if (!r) throw new Error('boom'); return r; }; f.seen = seen; return f; };
  let h = mk({ 'https://a.example/x': { status: 301, location: '/y' }, 'https://a.example/y': { status: 302, location: 'https://b.example/z' }, 'https://b.example/z': { status: 200, type: 'text/html; charset=utf-8', text: page } });
  let fr = await studio.fetchReadable('https://a.example/x', h);
  assert.ok(fr.text.includes('Readable pricing text') && fr.note === '' && fr.status === 200); assert.deepStrictEqual(h.seen, ['https://a.example/x', 'https://a.example/y', 'https://b.example/z']);   // relative and cross-site redirects
  assert.match((await studio.fetchReadable('https://a.example/x', mk({ 'https://a.example/x': { status: 301, location: 'http://a.example/x' } }))).note, /non-https/);
  assert.match((await studio.fetchReadable('https://a.example/x', mk({ 'https://a.example/x': { status: 302, location: '/x' } }))).note, /too many redirects/);
  assert.match((await studio.fetchReadable('https://a.example/x', mk({ 'https://a.example/x': { status: 403, type: 'text/html', text: 'Forbidden' } }))).note, /blocked automated access \(HTTP 403\)/);
  assert.strictEqual((await studio.fetchReadable('https://a.example/x', mk({ 'https://a.example/x': { status: 404, type: 'text/html', text: '' } }))).note, 'HTTP 404');
  assert.match((await studio.fetchReadable('https://a.example/x', mk({ 'https://a.example/x': { status: 200, type: 'application/pdf', text: '%PDF' } }))).note, /not a web page \(application\/pdf\)/);
  assert.match((await studio.fetchReadable('https://a.example/x', mk({ 'https://a.example/x': { status: 200, type: 'text/html', text: '<html><body><div id="root"></div><script>app()</script></body></html>' } }))).note, /almost no text.*JavaScript/);
  assert.match((await studio.fetchReadable('https://nowhere.example/', mk({}))).note, /could not fetch it: boom/);
  // the reason shows up next to the source in the report
  const why = await studio.runResearch({ question: Qai, depth: 'quick' }, { ...deps, fetchPage: async () => ({ text: '', status: 403, note: 'the site blocked automated access (HTTP 403)' }), search: async () => [{ title: 'Vendor', url: 'https://claude.com/pricing', snippet: 's'.repeat(100) }] });
  assert.ok(/\u2014 official, search snippet only \(the site blocked automated access \(HTTP 403\)\)/.test(why.report), why.report);
  assert.strictEqual(why.sources[0].why, 'the site blocked automated access (HTTP 403)');
  // the same arXiv paper under two links/versions is one source
  const dup = await studio.runResearch({ question: 'How do MoE models compare?', depth: 'quick' }, { ...deps, search: async () => [{ title: 'P v1', url: 'https://arxiv.org/html/2505.11415v1', snippet: 's'.repeat(100) }, { title: 'P v2', url: 'https://arxiv.org/abs/2505.11415v2', snippet: 't'.repeat(100) }, { title: 'Other', url: 'https://b.example/y', snippet: 'u'.repeat(100) }] });
  assert.deepStrictEqual(dup.sources.map(s => s.title), ['P v1', 'Other']);
  // a question about several companies reads each company's own page first (not three pages of one company)
  const mk3 = (t, u) => ({ title: t, url: u, snippet: 's'.repeat(100) });
  const multi = [mk3('OAI 1', 'https://developers.openai.com/api/docs/pricing'), mk3('OAI 2', 'https://developers.openai.com/api/docs/guides/rate-limits'), mk3('OAI 3', 'https://learn.chatgpt.com/docs/pricing'),
    mk3('Blog', 'https://blog.example/prices'), mk3('Claude', 'https://claude.com/pricing'), mk3('Docs', 'https://platform.claude.com/docs/en/api/rate-limits'), mk3('Google', 'https://ai.google.dev/pricing')];
  const mres = await studio.runResearch({ question: 'Compare OpenAI, Anthropic and Google API pricing', depth: 'quick' }, { ...deps, search: async () => multi, chat: async ({ messages }) => (/Break this into/.test(messages[0].content) ? '["api prices"]' : 'ok [1]') });
  assert.deepStrictEqual(mres.sources.map(x => x.title), ['OAI 1', 'Claude', 'Google'], mres.sources.map(x => x.title).join(','));   // one per publisher; 3 = usual 2 + 1 extra
  const single = await studio.runResearch({ question: 'Compare OpenAI, Anthropic and Google API pricing', depth: 'quick' }, { ...deps, search: async () => multi.slice(0, 4), chat: async ({ messages }) => (/Break this into/.test(messages[0].content) ? '["api prices"]' : 'ok [1]') });
  assert.deepStrictEqual(single.sources.map(x => x.title), ['OAI 1', 'OAI 2'], 'with only one publisher available the usual limit applies');
  // a price table beats a chunk that mentions one price
  const navx = 'Menu Products Company Careers Blog. '.repeat(80), one = 'Our plans start at $20 per month for individuals. ' + 'Lorem ipsum dolor sit amet. '.repeat(14), table = Array.from({ length: 12 }, (_, i) => `Model M${i}: $${i + 1}.00 input $${(i + 1) * 5}.00 output`).join('. ');
  const pg = navx + one + navx + table + navx;
  const ex2 = studio.pickExcerpt(pg, 'what are the api prices per million tokens', 1600);
  assert.ok(ex2.includes('Model M0: $1.00') && ex2.includes('Model M9'), 'the price table is kept: ' + ex2.slice(0, 200));
  // no sources at all: error, never a made-up report
  await assert.rejects(() => studio.runResearch({ question: 'anything at all here' }, { ...deps, search: async () => [] }), /No readable web sources/);
  // search not configured: the 503 surfaces
  await assert.rejects(() => studio.runResearch({ question: 'anything at all here' }, { ...deps, search: async () => { throw Object.assign(new Error('Web search is not configured on this server.'), { status: 503 }); } }), /not configured/);

  // ── website
  const good = '<!doctype html><html><head><style>a{}</style></head><body><h1>Hi</h1></body></html>';
  let n = 0;
  const html = await studio.buildSite({ prompt: 'a bakery site' }, async () => (++n === 1 ? '<!doctype html><html><body>cut' : good));
  assert.strictEqual(html, good); assert.strictEqual(n, 2);                  // one retry when the first reply is cut off
  await assert.rejects(() => studio.buildSite({ prompt: 'x site' }, async () => 'nope'), /did not return a complete page/);
  const big = '<html><body>' + 'x'.repeat(studio.limitsFor({}).editMax) + '</body></html>';
  await assert.rejects(() => studio.buildSite({ current: big, instruction: 'change' }, async () => good), e => e.status === 413);
  let seen; await studio.buildSite({ current: good, instruction: 'make it blue' }, async ({ messages }) => { seen = messages[0].content; return good; });
  assert.ok(seen.includes(good) && seen.includes('make it blue'));

  // cut-off recovery, thinking, plain text
  const L16x = studio.limitsFor({ NEXGEN_CONTEXT_TOKENS: '16384', NEXGEN_STUDIO_MAX_OUTPUT: '8192' });
  const p1 = '<!doctype html><html><head><style>a{}</style></head><body><h1>Hi</h1>', p2 = '<p>The rest</p></body></html>';
  const seq = list => { let i = 0; const seen = []; const f = async o => { seen.push(o); return list[Math.min(i++, list.length - 1)]; }; f.seen = seen; return f; };
  let c1 = seq([p1, p2]);                                                                        // cut off, then the model carries on
  assert.strictEqual(await studio.buildSite({ prompt: 'a bakery website' }, c1, L16x), p1 + p2);
  assert.strictEqual(c1.seen[1].messages[1].role, 'assistant'); assert.strictEqual(c1.seen[1].messages[1].content, p1);   // the continuation sees what was written
  c1 = seq(['```html\n' + p1, p2 + '\n```']);                                                    // fences around both parts
  assert.strictEqual(await studio.buildSite({ prompt: 'a bakery website' }, c1, L16x), p1 + p2);
  await assert.rejects(() => studio.buildSite({ prompt: 'a bakery website' }, seq([p1, '']), L16x), /cut off after about 7,792 tokens/);
  // window too small for a continuation: a clear message naming the settings
  await assert.rejects(() => studio.buildSite({ prompt: 'a bakery website' }, seq([p1]), studio.limitsFor({})), /did not return a complete page: it was cut off.*NEXGEN_STUDIO_MAX_OUTPUT/);
  assert.strictEqual(await studio.buildSite({ prompt: 'a bakery website' }, seq(['<think>planning the layout</think>\n' + good]), L16x), good);   // reasoning is ignored
  await assert.rejects(() => studio.buildSite({ prompt: 'a bakery website' }, seq(['<think>let me think about colours and sections and']), L16x), /used its whole reply thinking/);
  await assert.rejects(() => studio.buildSite({ prompt: 'a bakery website' }, seq(['Sure! Here is a plan for your bakery site: 1. hero']), L16x), /answered with text instead \("Sure! Here is a plan/);
  assert.ok(studio.extractHtml('<think>x</think>' + good) === good && studio.extractHtml('no page') === null);

  // ── limits follow the model window
  const L0 = studio.limitsFor({}), L16 = studio.limitsFor({ NEXGEN_CONTEXT_TOKENS: '16384' }), L16o = studio.limitsFor({ NEXGEN_CONTEXT_TOKENS: '16384', NEXGEN_STUDIO_MAX_OUTPUT: '8192' });
  assert.deepStrictEqual([L0.ctx, L0.outMax, L0.pageExcerpt, L0.notesMax, L0.perQuestion], [8192, 4096, 2200, 6500, 2]);   // unset = today's behaviour
  assert.ok(L16.pageExcerpt === 2 * L0.pageExcerpt && L16.notesMax === 2 * L0.notesMax && L16.perQuestion === 3);          // research reads more with a bigger window
  assert.strictEqual(L16.editMax, L0.editMax);                                                                                // but a page is re-written in one reply: the OUTPUT cap limits it
  assert.ok(L16o.editMax > 2 * L0.editMax && L16o.siteOut > 7000);                                                            // raising the output cap is what grows pages
  assert.deepStrictEqual(studio.limitsFor({ NEXGEN_CONTEXT_TOKENS: 'abc', NEXGEN_STUDIO_MAX_OUTPUT: '-1' }), L0);              // junk values fall back
  for (const L of [L0, L16, L16o, studio.limitsFor({ NEXGEN_CONTEXT_TOKENS: '32768', NEXGEN_STUDIO_MAX_OUTPUT: '16384' })]) {
    assert.ok(L.siteOut + Math.ceil(L.editMax / 3) + 700 <= L.ctx, 'a page edit (page in + page out) fits the window: ' + JSON.stringify(L));
    assert.ok(L.siteOut <= L.outMax && L.reportOut <= L.outMax && L.slidesOut <= L.outMax, 'replies never ask for more than the output cap');
  }
  let asked; await studio.buildSite({ prompt: 'a bakery website' }, async o => { asked = o; return good; }, L16o); assert.strictEqual(asked.max_tokens, L16o.siteOut); assert.ok(asked.system.includes(String(L16o.siteLines)));
  const big2 = '<html><body>' + 'x'.repeat(L0.editMax + 100) + '</body></html>';
  await studio.buildSite({ current: big2.slice(0, 9000), instruction: 'change it' }, async () => good, L16o);                  // fits under the bigger limit
  await assert.rejects(() => studio.buildSite({ current: big2, instruction: 'change it' }, async () => good), e => e.status === 413);   // rejected at the default

  // ── slides
  const deckOk = { title: 'T', slides: [{ layout: 'title', title: 'T' }, { layout: 'chart', title: 'C', chart: { type: 'bar', labels: ['a', 'b'], values: [1, 2] } }, { layout: 'closing', title: 'Bye' }] };
  assert.ok(slides.validateDeck(deckOk).deck);
  assert.match(slides.validateDeck({ slides: [{ layout: 'chart', title: 'x', chart: { labels: ['a', 'b'], values: [1] } }] }).error, /same number/);
  assert.match(slides.validateDeck({ slides: [{ layout: 'stat', title: 'x' }] }).error, /value/);
  assert.match(slides.validateDeck({ slides: Array(31).fill({ layout: 'bullets', title: 'x' }) }).error, /limited/);
  assert.strictEqual(slides.validateDeck({ slides: [{ layout: 'weird', title: 'x', bullets: ['a'] }] }).deck.slides[0].layout, 'bullets');   // unknown layout falls back
  // stat slides: up to three numbers; the older single value still works
  const statSl = slides.validateDeck({ slides: [{ layout: 'stat', title: 'k', stats: [{ value: '3', label: 'cafes' }, { value: '14,000', label: 'cups' }, { value: '62%', label: 'repeat' }, { value: '9', label: 'extra' }, { value: '', label: 'empty' }] }] }).deck.slides[0];
  assert.deepStrictEqual(statSl.stats.map(x => x.value), ['3', '14,000', '62%']);
  assert.deepStrictEqual(slides.validateDeck({ slides: [{ layout: 'stat', title: 'k', value: '42%', label: 'x' }] }).deck.slides[0].stats, [{ value: '42%', label: 'x' }]);
  assert.match(slides.validateDeck({ slides: [{ layout: 'stat', title: 'k', stats: [{ value: '', label: 'x' }] }] }).error, /value/);
  // chart units and number formats
  assert.strictEqual(slides.validateDeck({ slides: [{ layout: 'chart', title: 'c', chart: { unit: '$', labels: ['a'], values: [1] } }] }).deck.slides[0].chart.unit, '$');
  assert.strictEqual(slides.validateDeck({ slides: [{ layout: 'chart', title: 'c', chart: { unit: 'rm -rf', labels: ['a'], values: [1] } }] }).deck.slides[0].chart.unit, '');
  assert.strictEqual(slides.numberFormat('$', [310000, 1100000]), '"$"#,##0.00,,"M"');
  assert.strictEqual(slides.numberFormat('$', [3100, 52000]), '"$"#,##0,"k"');
  assert.strictEqual(slides.numberFormat('%', [10, 20]), '0"%"');
  assert.strictEqual(slides.numberFormat('', [5, 40]), '#,##0');
  // text sizing: short text gets the big size, long text a smaller one, never below the minimum
  assert.strictEqual(slides.fitSize(['Open a fourth cafe'], 11, 4.9, 30, 14), 30);
  const longT = Array(6).fill('x'.repeat(190));
  assert.ok(slides.fitSize(longT, 11, 4.9, 30, 14) < 24 && slides.fitSize(longT, 11, 4.9, 30, 14) >= 14);
  assert.strictEqual(slides.fitSize(Array(40).fill('x'.repeat(190)), 11, 4.9, 30, 14), 14);
  // the planner is told not to invent facts
  let sysSeen = ''; await studio.planSlides({ topic: 'x topic here', count: 3 }, async ({ system }) => { sysSeen = sysSeen || system; return JSON.stringify(deckOk); });
  assert.ok(/Never invent statistics/.test(sysSeen) && /\[add/.test(sysSeen) && /No images or decoration/.test(sysSeen));
  let dn = 0;
  const deck = await studio.planSlides({ topic: 'the quarterly review of our company', count: 3 }, async () => (++dn === 1 ? 'sorry, no' : JSON.stringify(deckOk)));
  assert.strictEqual(deck.slides.length, 3); assert.strictEqual(dn, 3);   // failed draft, good draft, fact check
  // ── fact check pass
  const SRC = 'Harbor Coffee, 3 cafes in Portland. Revenue 2023: $310k, 2024: $520k, 2025: $780k, 2026: $1.1M. 14,000 cups a month, 62% repeat customers, 48 hours from roast. The ask is $400k.';
  const draft = { title: 'Harbor Coffee', slides: [
    { layout: 'title', title: 'Harbor Coffee' },
    { layout: 'bullets', title: 'Why us', bullets: ['Beans delivered within 48 hours', 'Repeat rate well above industry average', 'Flavor fades after 2-3 weeks'] },
    { layout: 'stat', title: 'Numbers', stats: [{ value: '62%', label: 'repeat customers' }, { value: '14,000', label: 'cups a month' }] },
    { layout: 'chart', title: 'Revenue', chart: { type: 'bar', unit: '$', labels: ['2023', '2024', '2025', '2026'], values: [310000, 520000, 780000, 1100000] }, bullets: ['Revenue grew 255% since 2023'] },
    { layout: 'table', title: 'Streams', rows: [['Stream', 'Timing'], ['Cafe', 'Now'], ['Wholesale', '3-6 months']] },
    { layout: 'closing', title: 'The ask: $400,000', bullets: ['Seeking equity investment'] }] };
  const vd = slides.validateDeck(draft).deck;
  // numbers: what is in the source (also as 1.1M / 310k / 14,000) is fine; 255, 2, 3, 6 are reported
  const fl = studio.unsupportedNumbers(SRC, vd), flNums = fl.map(x => x.number);
  assert.ok(flNums.includes('255') && flNums.includes('2') && flNums.includes('6'), JSON.stringify(fl));
  assert.ok(!flNums.includes('1100000') && !flNums.includes('310000') && !flNums.includes('48') && !flNums.includes('62') && !flNums.includes('14000') && !flNums.includes('400000'), JSON.stringify(fl));
  assert.ok(fl.find(x => x.number === '255').slide === 4);
  assert.deepStrictEqual(studio.unsupportedNumbers('no numbers here', { slides: [{ layout: 'bullets', title: 'x', bullets: ['[add margin 30%]'] }] }), []);   // placeholders are not flagged
  // the checker may reword text but cannot change layouts, slide count or chart data
  const checkedOk = JSON.parse(JSON.stringify(vd));
  checkedOk.slides[1].bullets = ['Beans delivered within 48 hours', '[add how your repeat rate compares]', '[add freshness claim]'];
  checkedOk.slides[3].bullets = ['Revenue grew from $310k to $1.1M']; checkedOk.slides[3].chart.values = [1, 2, 3, 4]; checkedOk.slides[4].rows[2][1] = '[add timing]';
  checkedOk.slides[5].bullets = ['[add the type of funding]'];
  const mg = studio.mergeChecked(vd, checkedOk);
  assert.strictEqual(mg.changed, 5); assert.deepStrictEqual(mg.deck.slides[3].chart.values, [310000, 520000, 780000, 1100000]);   // chart data kept
  assert.strictEqual(mg.deck.slides[4].rows[2][1], '[add timing]'); assert.strictEqual(mg.deck.slides[1].layout, 'bullets');
  assert.strictEqual(studio.mergeChecked(vd, { slides: checkedOk.slides.slice(1) }), null);                                                 // different slide count
  const swapped = JSON.parse(JSON.stringify(checkedOk)); swapped.slides[1].layout = 'quote'; assert.strictEqual(studio.mergeChecked(vd, swapped), null);   // different layout
  // planSlides: draft, then the check; its answer is used; the review is attached but not part of the deck JSON
  const calls2 = []; const prog = [];
  const out = await studio.planSlides({ topic: SRC, count: 6, strict: false }, async ({ system }) => { calls2.push(system); return JSON.stringify(calls2.length === 1 ? draft : checkedOk); }, undefined, m => prog.push(m));
  assert.strictEqual(calls2.length, 2); assert.ok(/fact-check/.test(calls2[1]) && prog.some(x => /Checking/.test(x)));
  assert.strictEqual(out.slides[1].bullets[1], '[add how your repeat rate compares]');
  assert.deepStrictEqual([out.review.checked, out.review.replaced], [true, 5]); assert.deepStrictEqual(out.review.numbers, []);   // the checker removed the unsupported numbers, so nothing is left to report
  assert.ok(!('review' in JSON.parse(JSON.stringify(out))), 'the review is not part of the editable deck');
  // a check that fails or is unusable leaves the draft as it was, and says so
  const badCk = await studio.planSlides({ topic: SRC, count: 6, strict: false }, (() => { let k = 0; return async () => (++k === 1 ? JSON.stringify(draft) : 'I cannot do that'); })());
  assert.ok(!badCk.review.checked && /first draft/.test(badCk.review.note) && badCk.slides[1].bullets[1] === 'Repeat rate well above industry average');
  assert.ok(badCk.review.numbers.some(x => x.number === '255' && x.slide === 4), 'an unchecked draft still gets the number scan');
  const thrown = await studio.planSlides({ topic: SRC, count: 6, strict: false }, (() => { let k = 0; return async () => { if (++k === 1) return JSON.stringify(draft); throw new Error('timeout'); }; })());
  assert.ok(!thrown.review.checked && /could not run/.test(thrown.review.note));
  await assert.rejects(() => studio.planSlides({ topic: SRC, count: 6, strict: false }, (() => { let k = 0; return async () => { if (++k === 1) return JSON.stringify(draft); const e = new Error('no model'); e.status = 503; throw e; }; })()), e => e.status === 503);
  // a check that would wipe out most of the deck is ignored (e.g. a general-knowledge deck, or very short input)
  const wipe = JSON.parse(JSON.stringify(vd)); wipe.slides.forEach(x => { if (x.bullets) x.bullets = x.bullets.map(() => '[add]'); if (x.stats) x.stats = x.stats.map(() => ({ value: '[add]', label: '[add]' })); if (x.rows) x.rows = x.rows.map(r => r.map(() => '[add]')); x.title = '[add]'; });
  const ign = await studio.planSlides({ topic: SRC, count: 6, strict: false }, (() => { let k = 0; return async () => JSON.stringify(++k === 1 ? draft : wipe); })());
  assert.ok(!ign.review.checked && /ignored/.test(ign.review.note) && ign.slides[0].title === 'Harbor Coffee');
  // ── only-my-facts mode (plain code)
  const SRC2 = `An investor update for Harbor Coffee, a specialty coffee roaster with three cafes in Portland.
2. The problem: beans sit in warehouses for weeks
3. Key numbers: 3 cafes, 14,000 cups sold per month, 62% repeat customers
4. Revenue: 2023: $310k, 2026: $1.1M
5. Plan comparison (table): Cafe, Wholesale, Subscription, with columns for margin, effort and timing
6. Next 12 months: open a fourth cafe, launch a bean subscription, start wholesale to local offices
7. The ask ($400k), how to get in touch`;
  const strictDeck = { title: 'H', slides: [
    { layout: 'bullets', title: 'The Problem', bullets: ['Most beans sit in warehouses for weeks before use', 'Stale beans produce flat, inconsistent flavor for customers', 'Repeat rate well above industry average'] },
    { layout: 'stat', title: 'Traction That Speaks for Itself', stats: [{ value: '3', label: 'Cafes operating in Portland, OR' }, { value: '62%', label: 'Repeat customers - strong retention signal' }, { value: '99%', label: 'Happy' }], bullets: ['14,000 cups/month across 3 cafes = about 4,667 per cafe'] },
    { layout: 'table', title: 'Streams', rows: [['Stream', 'Margin', 'Effort', 'Timing'], ['Cafe (existing)', 'High', 'High - daily operations', 'Immediate'], ['Wholesale', 'Medium', 'Low', '3-6 months']] },
    { layout: 'bullets', title: 'Next', bullets: ['Open a fourth cafe in Portland - location identified, buildout planned', 'Launch a bean subscription for home drinkers', 'Contact: [add contact email]'], notes: 'Mention the lease we signed in March.' },
    { layout: 'quote', title: 'Regulars', quote: 'Best coffee ever, says everyone', attribution: 'A regular' },
    { layout: 'chart', title: 'Revenue', chart: { type: 'bar', unit: '$', labels: ['2023', '2026'], values: [310000, 1100000] }, bullets: ['Revenue grew from $310k to $1.1M', 'Growth is accelerating'] }] };
  const strictRes = studio.strictFilter(SRC2, slides.validateDeck(strictDeck).deck), SD = strictRes.deck.slides;
  assert.deepStrictEqual(SD[0].bullets, ['Most beans sit in warehouses for weeks before use', '[add your details]']);   // two removed lines leave one placeholder
  assert.deepStrictEqual(SD[1].stats.map(x => x.value), ['3', '62%', '[add number]']);                       // 99% is not in the text
  assert.strictEqual(SD[1].stats[1].label, 'Repeat customers'); assert.strictEqual(SD[1].stats[0].label, 'Cafes operating in Portland, OR');   // the invented tail is cut, the rest stays
  assert.deepStrictEqual(SD[1].bullets, []);                                                                   // 4,667 is calculated, not given; optional bullets of a stat slide are dropped, not replaced
  assert.deepStrictEqual(SD[2].rows[0], ['Stream', 'Margin', 'Effort', 'Timing']);                              // header row untouched
  assert.deepStrictEqual(SD[2].rows[1], ['Cafe (existing)', '[add]', '[add]', '[add]']);                        // ratings and timings are not in the text
  assert.strictEqual(SD[2].rows[2][3], '[add]');                                                                // 3-6 months: 6 is not in the text (list numbering does not count)
  assert.deepStrictEqual(SD[3].bullets, ['Open a fourth cafe in Portland', 'Launch a bean subscription for home drinkers', 'Contact: [add contact email]']);
  assert.strictEqual(SD[3].notes, '');                                                                          // speaker notes follow the same rule
  assert.ok(/^\[add a real customer quote\]$/.test(SD[4].quote) && SD[4].attribution === '[name, role]');
  assert.deepStrictEqual(SD[5].chart.values, [310000, 1100000]); assert.deepStrictEqual(SD[5].bullets, ['Revenue grew from $310k to $1.1M']);   // chart data and supported numbers stay
  assert.strictEqual(SD[0].title, 'The Problem'); assert.strictEqual(SD[1].title, 'Traction That Speaks for Itself');   // titles are never touched
  assert.ok(strictRes.removed >= 10 && strictRes.placeholders >= 8);
  // a line whose opening clause is unsupported is dropped whole (no fragments); bolted-on purpose clauses are cut
  const fragRes = studio.strictFilter(SRC2, slides.validateDeck({ slides: [{ layout: 'bullets', title: 'f', bullets: ['Zorblax quibbled wonkily, freshly roasted coffee', 'Gnarvle thistledown - roasting', 'Open a fourth cafe in Portland to capture additional foot traffic', 'Launch a bean subscription so that customers stay longer'] }] }).deck).deck.slides[0].bullets;
  assert.deepStrictEqual(fragRes, ['Open a fourth cafe in Portland', 'Launch a bean subscription', '[add your details]']);
  // quotes must be verbatim; praise and cause words need the user's own words
  const quoteSrc = 'Harbor Coffee. One regular said: "Best coffee in Portland, roasted this week." Revenue grew from $310k to $1.1M.';
  const qd = slides.validateDeck({ slides: [
    { layout: 'quote', title: 'q', quote: "I've tried every coffee shop in Portland. Harbor is the only one where the coffee tastes roasted this week.", attribution: 'A regular' },
    { layout: 'quote', title: 'q2', quote: 'Best coffee in Portland, roasted this week.', attribution: 'A regular' },
    { layout: 'bullets', title: 'b', bullets: ['Consistent year-over-year growth driven by cafe expansion', 'Open a fourth cafe in a high-traffic Portland neighborhood', 'Revenue grew from $310k to $1.1M'] }] }).deck;
  const qr = studio.strictFilter(quoteSrc, qd).deck.slides;
  assert.strictEqual(qr[0].quote, '[add a real customer quote]');                                       // invented quote: most of its words are in the text, but it is not there word for word
  assert.strictEqual(qr[1].quote, 'Best coffee in Portland, roasted this week.');                     // the user's own quote stays
  assert.deepStrictEqual(qr[2].bullets, ['Revenue grew from $310k to $1.1M', '[add your details]']);   // consistent/driven by and high-traffic are not the user's words
  assert.ok(studio.strictFilter(quoteSrc + ' We plan to open a fourth cafe in a high-traffic Portland neighborhood.', qd).deck.slides[2].bullets.includes('Open a fourth cafe in a high-traffic Portland neighborhood'));   // but the same words from the user are fine
  // a placeholder does not excuse the claim written next to it; labels in front of placeholders are fine
  const pl = studio.strictFilter(SRC2, slides.validateDeck({ slides: [{ layout: 'closing', title: 'Ask', bullets: ['Revenue trajectory supports strong ROI within [add projected ROI timeline]', 'Contact: [add founder name], [add email], [add phone number]', 'Open a fourth cafe in a high-foot-traffic Portland neighborhood'] }] }).deck).deck.slides[0].bullets;
  assert.deepStrictEqual(pl, ['Contact: [add founder name], [add email], [add phone number]', '[add your details]']);
  // numbers glued to letters are read as what they are: 3.6x is 3.6 (not 3, which the text has), 5 minutes is not 5 million
  const glue = studio.strictFilter('Harbor has 3 cafes, 14,000 cups a month, revenue $310k to $1.1M.', slides.validateDeck({ slides: [{ layout: 'bullets', title: 'g', bullets: ['Revenue grew approximately 3.6x', 'Revenue is $1.1M and 14,000 cups a month', 'Revenue grew 5 minutes ago'] }] }).deck).deck.slides[0].bullets;
  assert.deepStrictEqual(glue, ['Revenue is $1.1M and 14,000 cups a month', '[add your details]']);
  assert.ok(studio.unsupportedNumbers('3 cafes', { slides: [{ layout: 'bullets', title: 'x', bullets: ['12mo plan, 3.6x'] }] }).map(x => x.number).join() === '12,3.6');
  // placeholders: only the filter's own generic one is collapsed; the model's specific ones stay; columns keep at most one each
  const ph = studio.strictFilter(SRC2, slides.validateDeck({ slides: [{ layout: 'two_column', title: 'm', left_title: 'a', left: ['Zorblax quibbled wonkily', 'Frumple yonder splorch', 'Gnarvle thistledown plinth'], right_title: 'b', right: ['Open a fourth cafe', 'Blorptastic quarkle vennix', 'Snorkel wumpus zindle'] },
    { layout: 'closing', title: 'Ask', bullets: ['[add contact email]', 'Flibbertigibbet crumpet yawnsome', '[add phone number]'] }, { layout: 'chart', title: 'c', chart: { labels: ['a'], values: [1] }, bullets: ['Jabberwock snickerdoodle glimmer'] }] }).deck).deck.slides;
  assert.deepStrictEqual(ph[0].left, ['[add your details]']); assert.deepStrictEqual(ph[0].right, ['Open a fourth cafe', '[add your details]']);
  assert.deepStrictEqual(ph[1].bullets, ['[add contact email]', '[add phone number]', '[add your details]']); assert.deepStrictEqual(ph[2].bullets, []);
  // through planSlides: on by default, off with strict:false, and not applied to a deck that is mostly general knowledge
  const twice = fn => { let k = 0; return async () => JSON.stringify(++k === 1 ? fn() : fn()); };
  const on = await studio.planSlides({ topic: SRC2, count: 6 }, twice(() => strictDeck));
  assert.ok(on.review.strict && on.review.removed > 0 && on.slides[0].bullets[1] === '[add your details]');
  const off = await studio.planSlides({ topic: SRC2, count: 6, strict: false }, twice(() => strictDeck));
  assert.ok(!off.review.strict && off.slides[0].bullets[2] === 'Repeat rate well above industry average');
  const general = { title: 'MoE', slides: [{ layout: 'bullets', title: 'What is MoE', bullets: ['A router sends each token to a few experts', 'Only some parameters are active per token', 'Experts specialise during training'] }, { layout: 'bullets', title: 'Why', bullets: ['Lower compute per token', 'Larger total capacity', 'Harder to serve'] }] };
  const gen = await studio.planSlides({ topic: 'How mixture of experts language models work', count: 3 }, twice(() => general));
  assert.ok(!gen.review.strict && /most of the deck/.test(gen.review.strictNote) && gen.slides[0].bullets[0] === 'A router sends each token to a few experts');
  let built = false;
  try { require('pptxgenjs'); built = true; } catch (_) { console.log('  (pptxgenjs not installed here: skipping the .pptx build check)'); }
  if (built) { const buf = await slides.buildDeck(deckOk, 'light'); assert.strictEqual(buf.slice(0, 2).toString(), 'PK'); }

  // ── routes: paid plan, feature gates, rate limit, ownership of research jobs
  const routes = {};
  const app = { get: (p, ...h) => (routes['GET ' + p] = h), post: (p, ...h) => (routes['POST ' + p] = h) };
  let plan = 'pro', rateOk = true, model = true, siteReply = good;
  studio.registerStudio(app, {
    authenticateCustomer: (q, s, nx) => { q.customerUser = { id: 'u1' }; nx(); }, requireOrgMembership: (q, s, nx) => nx(),
    getOrg: async id => (id === 'o1' || id === 'o2') ? { id, plan } : null, checkRate: () => rateOk ? { ok: true } : { ok: false, why: 'Too many.', retryAfter: 7 },
    hasModel: () => model, env: { BRAVE_API_KEY: 'k', NEXGEN_STUDIO_TIMEOUT_MS: '1000' },
    chat: async ({ messages }) => { if (/Break this into/.test(messages[0].content)) return '["q1"]'; if (/QUESTION: q1/.test(messages[0].content)) return '- fact [1]'; if (/QUESTION:/.test(messages[0].content)) return 'Report body [1].'; if (siteReply === 'HANG') return new Promise(() => {}); return siteReply; },
    search: async () => [{ title: 'A', url: 'https://a.example/x', snippet: 's'.repeat(100) }], fetchPage: async () => 'p'.repeat(400),
  });
  const call = async (key, { orgId = 'o1', body = {}, params = {} } = {}) => {
    const req = { params: { orgId, ...params }, body, headers: {} }; let out = { code: 200, json: null, headers: {} };
    const res = { status(c) { out.code = c; return this; }, json(j) { out.json = j; return this; }, setHeader(k, v) { out.headers[k] = v; }, send(b) { out.body = b; return this; } };
    const chain = routes[key]; let i = 0;
    await new Promise(resolve => { const nx = () => { const h = chain[i++]; if (!h) return resolve(); Promise.resolve(h(req, res, nx)).then(() => { if (res.done) resolve(); }).catch(e => { out.json = { error: e.message }; resolve(); }); };
      const origJson = res.json; res.json = function (j) { origJson.call(this, j); res.done = true; resolve(); return this; }; const origSend = res.send; res.send = function (b) { origSend.call(this, b); res.done = true; resolve(); return this; }; nx(); });
    return out;
  };
  const B = '/api/organizations/:orgId/studio';
  plan = 'free'; assert.strictEqual((await call('POST ' + B + '/site', { body: { prompt: 'a long enough prompt' } })).code, 403);
  plan = 'pro';
  assert.strictEqual((await call('POST ' + B + '/site', { orgId: 'nope', body: { prompt: 'a long enough prompt' } })).code, 404);
  assert.strictEqual((await call('POST ' + B + '/site', { body: { prompt: 'short' } })).code, 400);
  rateOk = false; const rl = await call('POST ' + B + '/research', { body: { question: 'a proper research question' } }); assert.strictEqual(rl.code, 429); assert.strictEqual(rl.headers['Retry-After'], '7'); rateOk = true;
  model = false; assert.strictEqual((await call('POST ' + B + '/slides/plan', { body: { topic: 'a topic long enough' } })).code, 503); model = true;
  assert.strictEqual((await call('POST ' + B + '/research', { body: { question: 'tiny' } })).code, 400);
  const st = await call('GET ' + B + '/status'); assert.strictEqual(st.json.features.research, true); assert.strictEqual(st.json.features.video, false);
  const job = await call('POST ' + B + '/research', { body: { question: 'a proper research question', depth: 'quick' } });
  assert.strictEqual(job.code, 202);
  let got; for (let i = 0; i < 50; i++) { got = await call('GET ' + B + '/research/:jobId', { params: { jobId: job.json.job_id } }); if (got.json.status !== 'running') break; await new Promise(r => setTimeout(r, 20)); }
  assert.strictEqual(got.json.status, 'done', JSON.stringify(got.json)); assert.ok(/## Sources/.test(got.json.report));
  assert.strictEqual((await call('GET ' + B + '/research/:jobId', { orgId: 'o1', params: { jobId: 'missing' } })).code, 404);
  // website and slide planning are jobs too: start, then poll /jobs/:id
  const waitJob = async (id, orgId = 'o1') => { let g; for (let i = 0; i < 200; i++) { g = await call('GET ' + B + '/jobs/:jobId', { orgId, params: { jobId: id } }); if (g.json.status !== 'running') break; await new Promise(r => setTimeout(r, 20)); } return g; };
  siteReply = good;
  const sj = await call('POST ' + B + '/site', { body: { prompt: 'a bakery website in Brooklyn' } }); assert.strictEqual(sj.code, 202);
  const sd = await waitJob(sj.json.job_id); assert.strictEqual(sd.json.status, 'done'); assert.strictEqual(sd.json.html, good); assert.strictEqual(sd.json.editable, true); assert.ok(sd.json.elapsed_s >= 0);
  siteReply = 'I am unable to do that';
  const sf = await waitJob((await call('POST ' + B + '/site', { body: { prompt: 'a bakery website in Brooklyn' } })).json.job_id);
  assert.strictEqual(sf.json.status, 'error'); assert.match(sf.json.error, /did not return a complete page/);        // failures are reported, not silent
  const tooBig = await call('POST ' + B + '/site', { body: { current_html: 'x'.repeat(studio.limitsFor({}).editMax + 50), instruction: 'change' } }); assert.strictEqual(tooBig.code, 413);
  siteReply = JSON.stringify(deckOk);
  const pj = await call('POST ' + B + '/slides/plan', { body: { topic: 'a topic that is long enough' } }); assert.strictEqual(pj.code, 202);
  const pd = await waitJob(pj.json.job_id); assert.strictEqual(pd.json.status, 'done'); assert.strictEqual(pd.json.deck.slides.length, 3);
  assert.strictEqual((await call('GET ' + B + '/jobs/:jobId', { orgId: 'o2', params: { jobId: sj.json.job_id } })).code, 404);   // another org cannot read it
  // a model that never answers: the job ends with a clear timeout error instead of hanging
  siteReply = 'HANG';
  const hj = await call('POST ' + B + '/site', { body: { prompt: 'a bakery website in Brooklyn' } });
  const hd = await waitJob(hj.json.job_id); assert.strictEqual(hd.json.status, 'error'); assert.match(hd.json.error, /did not answer within/);

  const bad = await call('POST ' + B + '/slides/build', { body: { deck: { slides: [] } } }); assert.strictEqual(bad.code, 400);
  if (built) { const ok = await call('POST ' + B + '/slides/build', { body: { deck: deckOk, theme: 'bold' } }); assert.strictEqual(ok.code, 200); assert.match(ok.headers['Content-Disposition'], /T\.pptx/); }

  // ── image edit + video routes (fetch is faked)
  const mr = {}; const mapp = { post: (p, ...h) => (mr['POST ' + p] = h[h.length - 1]), get: (p, ...h) => (mr['GET ' + p] = h[h.length - 1]) };
  const env = {}; media.registerMediaOutput(mapp, { requireApiKey: (q, s, nx) => nx(), screen: async t => (/blocked/.test(t) ? { status: 400, error: 'no' } : null), env });
  const run = async (key, body, params) => { const out = { code: 200 }; await mr[key]({ body, params: params || {} }, { status(c) { out.code = c; return this; }, json(j) { out.json = j; return this; }, set() {}, send() {} }); return out; };
  const png = 'data:image/png;base64,' + 'A'.repeat(200);
  assert.strictEqual((await run('POST /v1/images/edits', { prompt: 'x', image: png })).code, 503);
  assert.strictEqual((await run('POST /v1/videos/generations', { prompt: 'x' })).code, 503);
  env.NEXGEN_IMAGE_EDIT_INFERENCE_URL = 'https://img.example'; env.NEXGEN_VIDEO_INFERENCE_URL = 'https://vid.example';
  assert.strictEqual((await run('POST /v1/images/edits', { prompt: 'x', image: 'not base64!!' })).code, 422);
  assert.strictEqual((await run('POST /v1/images/edits', { prompt: 'x', image: 'A'.repeat(3100000) })).code, 413);
  assert.strictEqual((await run('POST /v1/images/edits', { prompt: 'blocked words', image: png })).code, 400);
  const sent = []; global.fetch = async (url, o) => { sent.push([url, o.method, o.body && JSON.parse(o.body)]);
    const J = j => ({ ok: true, status: 200, json: async () => j });
    if (/images\/edits/.test(url)) return J({ data: [{ b64_json: 'QUJD', extra: 1 }] });
    if (/generations\/job1/.test(url)) return J({ status: 'completed', data: [{ url: 'https://cdn.example/v.mp4' }, { url: 'http://insecure/v.mp4' }] });
    return J({ id: 'job1', status: 'queued' }); };
  const ed = await run('POST /v1/images/edits', { prompt: 'make it blue', image: png }); assert.deepStrictEqual(ed.json.data, [{ b64_json: 'QUJD' }]);
  assert.strictEqual(sent[0][0], 'https://img.example/v1/images/edits'); assert.strictEqual(sent[0][2].image, 'A'.repeat(200));   // data: prefix stripped
  assert.strictEqual((await run('POST /v1/videos/generations', { prompt: 'a boat', seconds: 99 })).code, 422);
  assert.strictEqual((await run('POST /v1/videos/generations', { prompt: 'a boat', size: '1x1' })).code, 422);
  const v = await run('POST /v1/videos/generations', { prompt: 'a boat', seconds: 4 }); assert.strictEqual(v.code, 202); assert.deepStrictEqual(v.json, { id: 'job1', status: 'queued' });
  const pv = await run('GET /v1/videos/generations/:id', null, { id: 'job1' }); assert.deepStrictEqual(JSON.parse(JSON.stringify(pv.json.data)), [{ url: 'https://cdn.example/v.mp4' }]);   // http link dropped
  assert.strictEqual((await run('GET /v1/videos/generations/:id', null, { id: '../etc' })).code, 422);
  assert.deepStrictEqual(media.outputModalities(env), ['text', 'video']);
  console.log('studio: ok');
})().catch(e => { console.error(e); process.exit(1); });
