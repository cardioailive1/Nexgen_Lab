// Hero stats: the same numbers and labels on every page, written as final values (no count-up).
const assert = require('assert'), fs = require('fs'), path = require('path');
const rd = f => fs.readFileSync(path.join(__dirname, '..', '..', f), 'utf8');
const home = rd('lab/static/corverxis-home.html'), product = rd('product/index.html'), pricing = rd('product/pricing.html'), pricingCopy = rd('lab/static/pricing.html');
const homeStats = [...home.matchAll(/class="stat-num">([^<]*)<\/div><div class="stat-label">([^<]*)</g)].map(m => [m[2], m[1]]);
const prodStats = [...product.matchAll(/<div class="stat"><b>([^<]*)<\/b><span>([^<]*)<\/span>/g)].map(m => [m[2], m[1]]);
const priceStats = [...pricing.matchAll(/class="stat-num">([^<]*)<\/div><div class="stat-label">([^<]*)</g)].map(m => [m[2], m[1]]);
const SHARED = [['Fine-tuned Model Tiers', '3'], ['Axiom Model Series', '3'], ['Frontier Lab Modules', '21'], ['PROOF Safety Cases', '17']];
const pick = (stats) => SHARED.map(([l]) => stats.find(s => s[0] === l));
assert.deepStrictEqual(pick(homeStats), SHARED, 'home hero');
assert.deepStrictEqual(pick(prodStats), SHARED, 'product hero');
assert.deepStrictEqual(pick(priceStats), SHARED, 'pricing hero');
assert.strictEqual(pricing, pricingCopy, 'both pricing copies match');
// Industry verticals equals the number of verticals the home page lists.
const listed = (home.match(/\{id:\d+,icon:/g) || []).length;
assert.strictEqual(homeStats.find(s => s[0] === 'Industry Verticals')[1], String(listed), 'verticals stat equals verticals listed');
// The home hero numbers are final in the HTML and nothing rewrites them.
assert(!/animateCounter|countersRun/.test(home), 'no count-up');
// The lab modules and PROOF numbers match what the product page itself lists.
const lab = product.slice(product.indexOf('<section id="lab"'), product.indexOf('<section id="engineering"'));
assert.strictEqual((lab.match(/<article class="card/g) || []).length, 21, 'Lab section lists 21 modules');
assert(/17-case|17 case|17 cases/i.test(product), 'product page says PROOF has 17 cases');
console.log('site-stats ok');
