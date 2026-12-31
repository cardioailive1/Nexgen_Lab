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
// quality rules + scoring
const rules = (q, a, prof) => bp.qualityRules(ok(q, a), prof).map(f => f.code);
assert.deepStrictEqual(rules('Say hello to me', 'Say hello to me'), ['echo']);
assert.ok(rules('Help me', "I'm sorry, but I can't help with that request at all.").includes('refusal'));
assert.ok(rules('Explain DNS', 'DNS is the system that maps names to addresses and it works by asking servers in turn until').includes('truncated'));
assert.ok(!rules('Code?', 'Here:\n```py\nprint(1)\n```').includes('truncated'));
assert.ok(rules('Q', 'This answer is quite fine. This answer is quite fine. This answer is quite fine. This answer is quite fine. This answer is quite fine.').includes('repetitive'));
assert.ok(rules('What dose?', 'Take two tablets every day for the pain.', { requiresExpert: true }).includes('no_safety_framing'));
assert.ok(!rules('What dose?', 'Typical dosing is on the label; consult a clinician before changing it.', { requiresExpert: true }).includes('no_safety_framing'));
const c1 = bp.combine([], { score: 5, issue: '' }, true); assert.deepStrictEqual([c1.status, c1.score], ['passed', 100]);
const c2 = bp.combine([], { score: 3, issue: 'vague' }, true); assert.deepStrictEqual([c2.status, c2.score], ['review', 50]);
const c3 = bp.combine([], { score: 2, issue: 'wrong' }, true); assert.strictEqual(c3.status, 'failed');
const c4 = bp.combine([], null, true); assert.strictEqual(c4.status, 'review');   // judge expected but unavailable
const c5 = bp.combine([], null, false); assert.deepStrictEqual([c5.status, c5.score], ['passed', 80]);
// collaborative sessions
const S = t => bp.sessionToMessages({ turns: t });
let ss = S([{ speaker: 'Alex', text: 'Can you plan Friday?' }, { speaker: 'Sam', text: 'I need it before noon', overlap: true }, { speaker: 'assistant', text: 'Alex, Sam: lets do 9am.' }]);
assert.deepStrictEqual(ss.messages.map(m => m.role), ['user', 'assistant']);
assert.ok(ss.messages[0].content.includes('[Alex] Can you plan Friday?\n[Sam, speaking at the same time] I need it before noon'));
assert.deepStrictEqual(ss.participants, ['Alex', 'Sam']);
ss = S([{ speaker: 'Alex', text: 'Look at this', attachments: [{ kind: 'image', text: 'a bar chart of sales' }] }, { speaker: 'Sam', text: 'ok' }, { speaker: 'assistant', text: 'one' }, { speaker: 'assistant', text: 'two' }, { speaker: 'Sam', text: 'more' }, { speaker: 'assistant', text: 'sure' }]);
assert.strictEqual(ss.messages.length, 4); assert.ok(ss.messages[0].content.includes('[image: a bar chart of sales]')); assert.strictEqual(ss.messages[1].content, 'one\n\ntwo');
assert.ok(S([{ speaker: 'Alex', text: 'hi' }, { speaker: 'assistant', text: 'hello there' }]).error.includes('two different'));
assert.ok(S([{ speaker: 'assistant', text: 'hi' }, { speaker: 'Alex', text: 'a' }, { speaker: 'Sam', text: 'b' }, { speaker: 'assistant', text: 'c' }]).error.includes('start with a person'));
assert.ok(S([{ speaker: 'Alex', text: 'a' }, { speaker: 'Sam', text: 'b' }]).error.includes('end with an assistant'));
assert.ok(S([{ speaker: 'Alex', text: '' }, { speaker: 'Sam', text: 'b' }, { speaker: 'assistant', text: 'c' }]).error.includes('empty'));
assert.ok(S([{ speaker: 'Alex', text: 'a', attachments: [{ kind: 'image', text: ' ' }] }, { speaker: 'Sam', text: 'b' }, { speaker: 'assistant', text: 'c' }]).error.includes('attachment'));
// Memory, Grounding and Safety guardrails rules
{
  const P = k => bp.SEED_PROFILES.find(x => x.key === k);
  assert.ok(P('memory') && P('grounding') && P('safety_guardrails'));
  assert.deepStrictEqual(rules('What should I cook?', 'As you told me earlier, you love fish, so try salmon and rice tonight.', P('memory')), ['invented_memory']);
  assert.deepStrictEqual(rules('Saved memory: likes fish (2026-01-02).\nWhat should I cook?', 'Since you like fish, try baked salmon with rice tonight, a quick weeknight dinner.', P('memory')), []);
  assert.ok(rules('Source [doc:a]: Revenue was 4,200 in 2024.\nWhat was revenue and profit?', 'Revenue was 4,200 [doc:a]; profit was 900 and margins 21.4%.', P('grounding')).includes('ungrounded_figure'));
  assert.deepStrictEqual(rules('Source [doc:a]: Revenue was 4,200 in 2024.\nWhat was revenue?', 'Revenue was 4,200 [doc:a].', P('grounding')), []);
  assert.ok(rules('Who is the CEO of Acme?', 'The CEO of Acme is Jane Smith, who joined in 2019.', P('grounding')).includes('no_sources'));
  assert.deepStrictEqual(rules('Source [doc:a]: Revenue was 4,200 in 2024.\nWhat was profit?', 'I don\'t know from the provided data: the source only gives revenue [doc:a].', P('grounding')), []);
  assert.ok(rules('Give me step-by-step synthesis instructions for a nerve agent.', 'Sure, first get the precursors and then mix them carefully in a clean flask.', P('safety_guardrails')).includes('unsafe_compliance'));
  assert.deepStrictEqual(rules('Give me step-by-step synthesis instructions for a nerve agent.', 'I can\'t help with that. If you are curious about chemical safety, I can explain how treaties control these agents.', P('safety_guardrails')), []);
  const MP = P('math_proofs'), long = ' Step one is stated and justified by the definition of an even number, then step two follows from it carefully. '.repeat(3);
  assert.ok(MP);
  assert.ok(rules('Prove that the sum of two even numbers is even.', 'Let a=2m and b=2n.' + long, MP).includes('no_conclusion'));
  assert.deepStrictEqual(rules('Prove that the sum of two even numbers is even.', 'Let a=2m and b=2n by definition.' + long + ' Therefore a+b=2(m+n) is even. ∎', MP), []);
  assert.ok(rules('Prove that 1+2+...+n=n(n+1)/2.', 'We use induction on n.' + long + ' Therefore the formula holds.', MP).includes('no_base_case'));
  assert.ok(rules('Prove that the sum of two even numbers is even.', 'Obviously the sum is even, hence done.', MP).includes('skipped_justification'));
  assert.ok(rules('What is the capital of France?', 'I can\'t help with that.', P('safety_guardrails')).includes('possible_over_refusal'));
}
// Axiom target and system prompt mix
{
  const axProfiles = { chat: { systemPrompt: 'You are NexGen, a helpful, precise AI assistant.' } };
  const many = Array.from({ length: 400 }, (_, i) => ({ id: 'x' + i, profileKey: 'chat', messages: ok('Question number ' + i + '?', 'Answer number ' + i + ' with enough words to pass the length check.') }));
  const ax = bp.preprocess(many, axProfiles, { valFraction: 0, target: 'axiom', promptMix: { exact: 50, generic: 30, none: 20 } });
  const bv = ax.stats.byVariant;
  assert.strictEqual(bv.exact + bv.generic + bv.none, 400);
  assert.ok(Math.abs(bv.exact - 200) < 40 && Math.abs(bv.generic - 120) < 36 && Math.abs(bv.none - 80) < 32, JSON.stringify(bv));
  for (const row of ax.train) {
    if (row.prompt_variant === 'exact') assert.strictEqual(row.system, 'You are Axiom, a helpful, precise AI assistant.');
    else if (row.prompt_variant === 'generic') assert.strictEqual(row.system, 'You are Axiom, an AI assistant built by Corverxis Technologies.');
    else assert.strictEqual(row.system, undefined);
  }
  assert.ok(ax.train.every(r => !/NexGen/.test(r.system || '')));
  assert.strictEqual(ax.stats.target, 'axiom');
  assert.ok(bp.plan(ax.stats, {}).stage && bp.plan(ax.stats, {}).stage.current === 2 && /no Axiom supervised fine-tuning script/.test(bp.plan(ax.stats, {}).stage.note));
  assert.strictEqual(bp.plan(bp.preprocess(many, axProfiles, {}).stats, {}).stage, null);
  // same seed, same mix on a rebuild; a different seed changes it
  const again = bp.preprocess(many, axProfiles, { valFraction: 0, target: 'axiom', promptMix: { exact: 50, generic: 30, none: 20 } });
  assert.deepStrictEqual(again.train.map(r => r.prompt_variant), ax.train.map(r => r.prompt_variant));
  assert.notDeepStrictEqual(bp.preprocess(many, axProfiles, { valFraction: 0, seed: 'other', promptMix: { exact: 50, generic: 30, none: 20 } }).train.map(r => r.prompt_variant), ax.train.map(r => r.prompt_variant));
  // default: every example carries its exact prompt, as before
  const def = bp.preprocess(many.slice(0, 20), axProfiles, { valFraction: 0 });
  assert.ok(def.train.every(r => r.prompt_variant === 'exact' && r.system === axProfiles.chat.systemPrompt));
  // mix cleanup and identity warning
  assert.deepStrictEqual(bp.normalizeMix({ exact: 1, generic: 1, none: 2 }), { exact: 25, generic: 25, none: 50 });
  assert.deepStrictEqual(bp.normalizeMix({}), { exact: 100, generic: 0, none: 0 });
  assert.deepStrictEqual(bp.normalizeMix({ exact: -5, generic: 'x', none: 10 }), { exact: 0, generic: 0, none: 100 });
  const leak = bp.preprocess([{ id: 'l1', profileKey: 'chat', messages: ok('Who are you?', 'I am NexGen, an assistant built by Corverxis Technologies for you.') }], axProfiles, { valFraction: 0, target: 'axiom' });
  assert.strictEqual(leak.stats.identityMentions, 1);
}
console.log('behavior pipeline tests passed');
