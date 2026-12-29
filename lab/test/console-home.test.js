// The Console's front page: every plan and price from the Console's own list, and buttons that open sign-up.
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const h = require('../console-home');
const staticDir = path.join(__dirname, '..', 'static');
const consoleHtml = fs.readFileSync(path.join(staticDir, 'console.html'), 'utf8');

const plans = h.plansFrom(consoleHtml);
assert.deepStrictEqual(plans.map((p) => p.id), ['free', 'pro', 'max', 'ultra'], 'reads the plans from console.html');
const html = h.render({ staticDir });
for (const p of plans) assert.ok(html.includes(`${p.price}<small>${p.per || ''}</small>`), `shows the ${p.name} price`);
assert.ok(!/<!--NX_/.test(html), 'no template markers left');
assert.ok(html.includes('href="/console?signup=1&plan=trial">Start free trial'), 'the trial card opens sign-up for the trial');
assert.ok(!/no card|Free plan needs/i.test(html), 'the page no longer promises access without a card');
assert.ok(/card is required/i.test(html), 'it says a card is required');
for (const id of ['pro', 'max', 'ultra']) assert.ok(html.includes(`href="/console?signup=1&plan=${id}"`), `${id} opens sign-up with the plan`);
assert.ok(html.includes('href="/console?signin=1"'), 'returning customers can sign in');
assert.ok(html.includes('id="themeLbl"'), 'a labelled dark and light switch');
assert.ok(html.includes('href="/pricing"'), 'links the full pricing page');
const ld = JSON.parse(html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/)[1]);
assert.deepStrictEqual(ld.offers.map((o) => o.price), ['0.00', '20.00', '100.00', '200.00'], 'search engines see the same prices');
assert.equal(plans[0].name, 'Free trial');
assert.ok(!/qwen/i.test(html), 'no base model names');

// Malformed or missing lists never break the page
assert.deepStrictEqual(h.plansFrom('<html></html>'), []);
assert.deepStrictEqual(h.plansFrom('var NX_PLANS = [ this is not javascript ];'), []);
assert.ok(h.planCards([{ id: 'x', name: '<b>', price: '$1', color: 'red;}' }]).includes('&lt;b&gt;'), 'escapes text');

// The Console opens the right form and remembers a chosen plan
assert.ok(consoleHtml.includes("window._nxAuthTab = q.get('signin') ? 'in' : 'up';"));
assert.ok(consoleHtml.includes("localStorage.setItem('nx_after_auth_plan', pl)"));
assert.ok(consoleHtml.includes("nxBillingPost('checkout',{plan:pl,interval:'month'})"), 'a paid plan goes straight to Stripe checkout');
assert.ok(consoleHtml.includes("fetch(getBackendUrl()+'/api/organizations',{method:'POST'"), 'a new account gets its organization first');
console.log('console-home: all checks passed');

// The full pricing page sends every plan to sign-up and credits to the Console
for (const f of ['../static/pricing.html', '../../product/pricing.html']) { const t = fs.readFileSync(path.join(__dirname, f), 'utf8'); assert.ok(t.includes("'/console?signup=1&plan=' + (['pro', 'max', 'ultra'].indexOf(plan) >= 0 ? plan : 'trial')"), f); assert.ok(!t.includes('needs no credit card'), f); assert.ok(t.includes('Card required through Stripe'), f); assert.ok(!t.includes("plan changes go through sales"), f); assert.ok(t.includes("'/console?signin=1&open=usage'"), f); }

// The payment gate in the Console
assert.ok(consoleHtml.includes("if(pl==='trial' || (q.get('signup') && !pl)) pl='pro';"), 'every new account starts the card-required trial');
assert.ok(consoleHtml.includes('function nxGate()') && consoleHtml.includes('setTimeout(nxGate, 0);'), 'the gate runs once organizations load');
assert.ok(consoleHtml.includes("var NX_OPEN_PLANS=['pro','max','ultra','team','enterprise'];"), 'paid, trialing (Pro), Team and Enterprise organizations pass');
console.log('console gate: checks passed');
