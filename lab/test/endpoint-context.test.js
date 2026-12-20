'use strict';
const assert = require('assert'), { yarnOverrides, checkNative } = require('../endpoint-context');
assert.strictEqual(yarnOverrides(32768, null), null);
assert.strictEqual(yarnOverrides(32768, 32768), null);
const j = JSON.parse(yarnOverrides(131072, 32768));
assert.deepStrictEqual(j, { rope_scaling: { rope_type: 'yarn', factor: 4, original_max_position_embeddings: 32768 }, max_position_embeddings: 131072 });
assert.ok(!yarnOverrides(131072, 8192));   // 16x is refused
assert.deepStrictEqual(checkNative(131072, ''), { ok: true, native: null });
assert.deepStrictEqual(checkNative(131072, '32768'), { ok: true, native: 32768 });
assert.ok(!checkNative(32768, 32768).ok); assert.ok(!checkNative(131072, 8192).ok); assert.ok(!checkNative(131072, 1234).ok);
assert.ok(!/'/.test(yarnOverrides(131072, 32768)));   // safe inside single quotes
console.log('endpoint context tests passed');
