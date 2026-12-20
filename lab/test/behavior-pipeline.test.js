'use strict';
const assert = require('assert');
const bp = require('../behavior-pipeline');

const ok = (q, a) => [{ role: 'user', content: q }, { role: 'assistant', content: a }];
const long = 'This is a sufficiently long assistant answer for the pipeline.';

// toMessages
assert.deepStrictEqual(bp.toMessages({ prompt: 'a', response: 'b' }), ok('a', 'b'));
assert.deepStrictEqual(bp.toMessages({ question: 'q', answer: 'x' }), ok('q', 'x'));
assert.strictEqual(bp.toMessages({ foo: 1 }), null);
assert.strictEqual(bp.toMessages({ messages: ok('a', 'b') }).length, 2);

// validate
assert.strictEqual(bp.validate(ok('hi', long)).status, 'passed');
assert.strictEqual(bp.validate(ok('hi', 'ok')).status, 'failed');
assert.strictEqual(bp.validate([{ role: 'user', content: 'x' }]).status, 'failed');
assert.strictEqual(bp.validate([{ role: 'assistant', content: long }, { role: 'user', content: 'x' }]).status, 'failed');
assert.strictEqual(bp.validate([{ role: 'system', content: 'x' }, ...ok('a', long)]).status, 'failed');
assert.strictEqual(bp.validate(ok('hi', long + ' key sk-abcdefghijklmnopqrstuvwxyz123456')).status, 'failed');
assert.strictEqual(bp.validate(ok('hi', 'x'.repeat(20000))).status, 'failed');

// preprocess
const profiles = { chat: { systemPrompt: 'SYS' }, code: { systemPrompt: 'CODE' } };
const ex = [
  { id: 'a', profileKey: 'chat', messages: ok('What is 2+2?', long) },
  { id: 'b', profileKey: 'chat', messages: ok('what is  2+2?', long) },                 // duplicate after normalising
  { id: 'c', profileKey: 'chat', messages: ok('What is 2+2?', long + ' Different.') },  // same prompt, other answer
  { id: 'd', profileKey: 'code', messages: ok('Write hello', 'print("hello") is the shortest answer here.') },
  { id: 'e', profileKey: 'chat', messages: ok('bad', 'no') },                           // too short
  { id: 'f', profileKey: 'gone', messages: ok('x', long) },                             // behavior missing
  { id: 'g', profileKey: 'chat', messages: ok('Mail me', 'Sure, write to jane.doe@example.com for details on this.') },
];
const r = bp.preprocess(ex, profiles, { valFraction: 0 });
assert.strictEqual(r.stats.kept, 3);
assert.strictEqual(r.stats.dropped.duplicate, 1);
assert.strictEqual(r.stats.dropped.same_prompt, 1);
assert.strictEqual(r.stats.dropped.invalid, 1);
assert.strictEqual(r.stats.dropped.no_behavior, 1);
assert.strictEqual(r.stats.scrubbed, 1);
assert.ok(r.train.find(x => x.id === 'g').messages[1].content.includes('[EMAIL]'));
assert.strictEqual(r.train.find(x => x.id === 'd').system, 'CODE');
assert.strictEqual(r.eval.length, 0);

// split is deterministic and roughly proportional
const many = Array.from({ length: 400 }, (_, i) => ({ id: 'n' + i, profileKey: 'chat', messages: ok('Question number ' + i, long + ' ' + i) }));
const s1 = bp.preprocess(many, profiles, { valFraction: 0.1 }), s2 = bp.preprocess(many, profiles, { valFraction: 0.1 });
assert.deepStrictEqual(s1.eval.map(x => x.id), s2.eval.map(x => x.id));
assert.ok(s1.eval.length > 15 && s1.eval.length < 70, 'eval size ' + s1.eval.length);
assert.strictEqual(s1.train.length + s1.eval.length, 400);

// no system when disabled; jsonl; plan
assert.strictEqual(bp.preprocess(ex.slice(0, 1), profiles, { includeSystem: false, valFraction: 0 }).train[0].system, undefined);
assert.strictEqual(bp.toJsonl(r.train).trim().split('\n').length, 3);
assert.ok(bp.plan(s1.stats, { epochs: 3 }).steps > 0);
console.log('behavior pipeline tests passed');
