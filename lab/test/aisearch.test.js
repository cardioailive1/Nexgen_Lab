// AI search: crawler rules, llms.txt prices match the Console, FAQ markup matches the page.
const assert = require('assert'), fs = require('fs'), path = require('path');
const ai = require('../aisearch');
const O = 'https://corverxis.com';
// robots.txt
const robots = ai.robotsTxt(O, true);
for (const bot of [...ai.SEARCH_BOTS, '*']) {
  for (const p of ['/', '/product', '/pricing', '/llms.txt']) assert(ai.robotsAllows(robots, bot, p), bot + ' should read ' + p);
  for (const p of ['/api/console/x', '/v1/chat/completions', '/console', '/home', '/lab/x']) assert(!ai.robotsAllows(robots, bot, p), bot + ' must not read ' + p);
}
for (const bot of ai.TRAINING_BOTS) assert(ai.robotsAllows(robots, bot, '/product') && !ai.robotsAllows(robots, bot, '/api/x'), bot + ' (training allowed)');
process.env.AI_TRAINING_CRAWLERS = 'block';
const blocked = ai.robotsTxt(O, true);
for (const bot of ai.TRAINING_BOTS) assert(!ai.robotsAllows(blocked, bot, '/product') && !ai.robotsAllows(blocked, bot, '/'), bot + ' blocked');
for (const bot of ai.SEARCH_BOTS) assert(ai.robotsAllows(blocked, bot, '/product'), bot + ' still allowed when training is blocked');
delete process.env.AI_TRAINING_CRAWLERS;
assert(/Disallow: \/\n/.test(ai.robotsTxt(O, false)) && !/Allow:/.test(ai.robotsTxt(O, false)), 'staff and Console hosts closed');
assert(/Sitemap: https:\/\/corverxis\.com\/sitemap\.xml/.test(robots));
// llms.txt prices come from the Console
const plans = ai.plansFromConsole(fs.readFileSync(path.join(__dirname, '..', 'static', 'console.html'), 'utf8'));
assert.deepStrictEqual(plans.map(p => p.name + ' ' + p.price), ['Free trial $0', 'Pro $20', 'Max $100', 'Ultra $200']);
const llms = ai.llmsTxt(O, plans);
assert(/Pro: \$20\/mo \(\$18\/mo billed annually\)/.test(llms) && /Axiom Core: design/.test(llms) && /Not trained yet/.test(llms));
assert(!/Qwen|SOC 2|HIPAA|150\+/.test(llms), 'no base-model names or unverified claims');
// FAQ markup is built from the page, so it matches what visitors read
const html = fs.readFileSync(path.join(__dirname, '..', '..', 'product', 'index.html'), 'utf8');
const faq = ai.faqFromHtml(html);
assert(faq.length >= 9 && faq.some(f => /status of Axiom Core/.test(f.q) && /not been trained/.test(f.a)) && faq.some(f => /How much/.test(f.q) && /\$20/.test(f.a)));
const page = ai.decorate(html, 'product', O);
assert(/<link rel="canonical" href="https:\/\/corverxis\.com\/product">/.test(page) && /"@type":"FAQPage"/.test(page));
const m = /<script type="application\/ld\+json">([\s\S]*?)<\/script>/.exec(page); const j = JSON.parse(m[1]);
assert.strictEqual(j.mainEntity.length, faq.length);
assert(/"@type":"Organization"/.test(ai.decorate('<html><head></head></html>', 'home', O)));
assert(ai.indexNowKeyOk('abcdef1234567890') && !ai.indexNowKeyOk('short') && !ai.indexNowKeyOk('../etc/passwd'));
console.log('aisearch ok');
