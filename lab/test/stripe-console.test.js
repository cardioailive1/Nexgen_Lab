// Console billing: which plan a Stripe subscription means for an organization.
const assert = require('assert');
const { priceIdOfSession, planForSubscription } = require('../stripe-console');

const prices = { price_flash: 'flash', price_pro: 'pro', price_ultra: 'ultra' };
const sub = (status, price) => ({ id: 'sub_1', customer: 'cus_1', status, items: { data: [{ price: { id: price } }] } });

// The price on a checkout session
assert.equal(priceIdOfSession({ line_items: { data: [{ price: { id: 'price_pro' } }] } }), 'price_pro');
assert.equal(priceIdOfSession({ metadata: { price_id: 'price_flash' } }), 'price_flash');
assert.equal(priceIdOfSession({ id: 'cs_1' }), null, 'webhook events usually carry no line items, so the server looks them up');

// Upgrades, downgrades and renewals follow the price paid
assert.equal(planForSubscription(sub('active', 'price_ultra'), prices), 'ultra');
assert.equal(planForSubscription(sub('trialing', 'price_pro'), prices), 'pro');
assert.equal(planForSubscription(sub('past_due', 'price_pro'), prices), 'pro', 'a late payment keeps the plan while Stripe retries');

// Ending a subscription returns the organization to free
assert.equal(planForSubscription(sub('active', 'price_pro'), prices, true), 'free', 'deleted');
for (const s of ['canceled', 'unpaid', 'incomplete_expired']) assert.equal(planForSubscription(sub(s, 'price_pro'), prices), 'free', s);

// Nothing changes when the price or state says nothing certain
assert.equal(planForSubscription(sub('active', 'price_unknown'), prices), null, 'an unknown price changes nothing');
assert.equal(planForSubscription(sub('incomplete', 'price_pro'), prices), null, 'waits until the first payment');
assert.equal(planForSubscription({ status: 'active' }, prices), null);

console.log('stripe-console: all checks passed');
