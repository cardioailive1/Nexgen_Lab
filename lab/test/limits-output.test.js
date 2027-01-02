'use strict';
// Reply-length cap per plan, and the NEXGEN_MAX_OUTPUT_TOKENS override. Run: node test/limits-output.test.js
const assert = require('assert'), L = require('../limits');
assert.strictEqual(L.limitsFor('pro', {}).maxTokens, 4096);                                        // unchanged by default
assert.strictEqual(L.limitsFor('free', {}).maxTokens, 1024);
assert.strictEqual(L.limitsFor('pro', { NEXGEN_MAX_OUTPUT_TOKENS: '8192' }).maxTokens, 8192);
for (const p of ['pro', 'max', 'ultra', 'team', 'enterprise']) assert.strictEqual(L.limitsFor(p, { NEXGEN_MAX_OUTPUT_TOKENS: '8192' }).maxTokens, 8192, p);
assert.strictEqual(L.limitsFor('free', { NEXGEN_MAX_OUTPUT_TOKENS: '8192' }).maxTokens, 1024);      // free never rises
assert.strictEqual(L.limitsFor('flash', { NEXGEN_MAX_OUTPUT_TOKENS: '8192' }).maxTokens, 1024);
assert.strictEqual(L.limitsFor('pro', { NEXGEN_MAX_OUTPUT_TOKENS: '999999' }).maxTokens, 32768);  // upper bound
for (const bad of ['abc', '', '0', '-5', '500']) assert.strictEqual(L.limitsFor('pro', { NEXGEN_MAX_OUTPUT_TOKENS: bad }).maxTokens, 4096, bad);
assert.strictEqual(L.limitsFor('pro', {}).rpm, 30);                                               // other limits untouched
assert.strictEqual(L.PLAN_LIMITS.pro.maxTokens, 4096);                                             // the table itself is not mutated
console.log('limits output cap: ok');
