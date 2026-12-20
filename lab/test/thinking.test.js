'use strict';
const assert = require('assert');
const t = require('../thinking');

// parse
assert.strictEqual(t.parse({}, 4096), null);
assert.strictEqual(t.parse({ thinking: { type: 'disabled' } }, 4096), null);
assert.deepStrictEqual(t.parse({ thinking: { type: 'enabled', budget_tokens: 2000 } }, 4096), { budget: 2000 });
assert.deepStrictEqual(t.parse({ thinking: { enabled: true, budget: 99999 } }, 4096), { budget: 3584 });   // clamped to leave answer room
assert.deepStrictEqual(t.parse({ thinking: true }, 4096), { budget: 3584 > 4000 ? 4000 : 3584 });
assert.strictEqual(t.parse({ thinking: { type: 'enabled', budget_tokens: 10 } }, 4096).budget, 256);
assert.ok(t.parse({ thinking: true }, 1024).unavailable);
assert.strictEqual(t.parse({ thinking: { type: 'enabled', budget_tokens: 50000 } }, 100000).budget, 16000);

// split
assert.deepStrictEqual(t.split('<think>2+2 is 4</think>The answer is 4.'), { thinking: '2+2 is 4', answer: 'The answer is 4.', truncated: false });
assert.deepStrictEqual(t.split('no tags here'), { thinking: '', answer: 'no tags here', truncated: false });
assert.deepStrictEqual(t.split('reasoning only</think>\nFinal.'), { thinking: 'reasoning only', answer: 'Final.', truncated: false });
assert.deepStrictEqual(t.split('<think>never closes'), { thinking: 'never closes', answer: '', truncated: true });
assert.strictEqual(t.split('<THINK>x</THINK>y').answer, 'y');

// apply: anthropic shape
let d = { content: [{ type: 'text', text: '<think>step one\nstep two</think>Result: 42' }], usage: { input_tokens: 10, output_tokens: 30 } };
t.apply(d, { budget: 2000 });
assert.deepStrictEqual(d.content.map(b => b.type), ['thinking', 'text']);
assert.strictEqual(d.content[1].text, 'Result: 42');
assert.ok(d.thinking_tokens > 0 && d.usage.thinking_tokens === d.thinking_tokens && d.thinking_budget === 2000);
// apply: openai shape
d = { choices: [{ message: { role: 'assistant', content: '<think>hmm</think>Hi' } }] };
t.apply(d, null);
assert.strictEqual(d.choices[0].message.content, 'Hi');
assert.strictEqual(d.choices[0].message.reasoning_content, 'hmm');
// apply: nothing to split leaves reply untouched
d = { content: [{ type: 'text', text: 'plain' }] };
t.apply(d, { budget: 500 });
assert.deepStrictEqual(d.content, [{ type: 'text', text: 'plain' }]);
// truncated flag
d = { content: [{ type: 'text', text: '<think>cut off' }] };
t.apply(d, { budget: 500 });
assert.strictEqual(d.thinking_truncated, true);
console.log('thinking tests passed');
