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
assert.ok(html.includes('href="/console?signup=1">Start free'), 'Free opens sign-up');
for (const id of ['pro', 'max', 'ultra']) assert.ok(html.includes(`href="/console?signup=1&plan=${id}"`), `${id} opens sign-up with the plan`);
assert.ok(html.includes('href="/console?signin=1"'), 'returning customers can sign in');
assert.ok(html.includes('id="themeLbl"'), 'a labelled dark and light switch');
assert.ok(html.includes('href="/pricing"'), 'links the full pricing page');
const ld = JSON.parse(html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/)[1]);
assert.deepStrictEqual(ld.offers.map((o) => o.price), ['0.00', '20.00', '100.00', '200.00'], 'search engines see the same prices');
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
for (const f of ['../static/pricing.html', '../../product/pricing.html']) { const t = fs.readFileSync(path.join(__dirname, f), 'utf8'); assert.ok(t.includes("'/console?signup=1' + (['pro', 'max', 'ultra']"), f); assert.ok(!t.includes("plan changes go through sales"), f); assert.ok(t.includes("'/console?signin=1&open=usage'"), f); }

// Free goes straight in; paid plans are paid on Stripe before the Console opens on them
assert.ok(consoleHtml.includes("wanted_plan:paid?plan:null"), 'sign-up remembers the paid plan, the organization stays Free until Stripe confirms');
assert.ok(consoleHtml.includes("if(paid){ try{ localStorage.removeItem('nx_after_auth_plan'); }catch(e){} setTimeout(function(){ nxFinishChosenPlan(plan); }, 900); }"), 'a paid plan picked on the form goes to Stripe');
assert.ok(consoleHtml.includes('function nxGate()') && consoleHtml.includes('setTimeout(nxGate, 0);'), 'the unpaid-plan screen runs once organizations load');
assert.ok(consoleHtml.includes("'Continue to payment \\u2192'"), 'the sign-up button says payment comes next for paid plans');
assert.ok(consoleHtml.includes('Free: no card. You go straight into the Console.'), 'Free needs no card');
assert.ok(!consoleHtml.includes('STRIPE[plan]'), 'the old empty payment links are gone');
assert.ok(/Free needs no card/.test(html) && /paid on Stripe/.test(html), 'the front page says how each kind of plan starts');
console.log('paid-plan gate: checks passed');

// A click on the payment screen is never silent: progress and errors show on the screen, and messages sit above it
assert.ok(consoleHtml.includes('id=\\"nxGateMsg\\" role=\\"alert\\"'), 'an error line on the payment screen');
assert.ok(consoleHtml.includes("nxGateSay('Could not open Stripe checkout for '"), 'checkout errors are shown on it');
assert.ok(/\.toast\{[^}]*z-index:100001/.test(consoleHtml), 'messages appear above the payment screen');
console.log('payment screen messages: checks passed');
