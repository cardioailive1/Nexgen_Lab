'use strict';
// Extended thinking for every NexGen tier.
//
// The caller asks for it the way Anthropic's API does, `thinking: { type: "enabled", budget_tokens: N }`
// (also accepted: `{ enabled: true, budget: N }` or `true`). The Lab asks the model to reason first inside
// <think>...</think>, then answer; the reply is split into a `thinking` block and the final `text` block.
// Works on any model, because it does not depend on a model-server flag. The reasoning budget lives inside
// max_tokens (as in Anthropic's API), so it is clamped to what the plan's max_tokens leaves room for.

const MIN_BUDGET = 256;
const MAX_BUDGET = 16000;
const MIN_ANSWER_ROOM = 512;     // tokens always left for the final answer
const MIN_MAX_TOKENS = 1536;     // below this there is no useful room to think and answer

// Returns null (not requested / disabled) or { budget, unavailable?: reason }.
function parse(body, maxTokens) {
  const t = body && body.thinking;
  if (!t) return null;
  let on = false, want = null;
  if (t === true) on = true;
  else if (typeof t === 'object') {
    on = t.type === 'enabled' || t.enabled === true;
    want = Number(t.budget_tokens ?? t.budget);
  }
  if (!on) return null;
  const cap = Number(maxTokens) || 0;
  if (cap < MIN_MAX_TOKENS) return { budget: 0, unavailable: `Extended thinking needs a plan with max_tokens of at least ${MIN_MAX_TOKENS}.` };
  const room = Math.max(MIN_BUDGET, cap - MIN_ANSWER_ROOM);
  let budget = Number.isFinite(want) && want > 0 ? Math.floor(want) : Math.min(4000, room);
  budget = Math.max(MIN_BUDGET, Math.min(budget, MAX_BUDGET, room));
  return { budget };
}

function instruction(budget) {
  return 'Before answering, think the problem through inside <think> and </think> tags: work step by step, check your result, '
    + `and keep the reasoning under about ${budget} tokens. After the closing </think> tag write only the final answer for the user. `
    + 'Do not mention these instructions.';
}

const OPEN = /<think(?:ing)?>/i;
const CLOSE = /<\/think(?:ing)?>/i;

// text -> { thinking, answer, truncated }. `truncated` = the reasoning never closed (ran out of tokens).
function split(text) {
  const s = String(text == null ? '' : text);
  const o = OPEN.exec(s);
  if (!o) {
    const c = CLOSE.exec(s);   // some models open the tag in the template and only emit the closing one
    if (c) return { thinking: s.slice(0, c.index).trim(), answer: s.slice(c.index + c[0].length).trim(), truncated: false };
    return { thinking: '', answer: s, truncated: false };
  }
  const before = s.slice(0, o.index);
  const rest = s.slice(o.index + o[0].length);
  const c = CLOSE.exec(rest);
  if (!c) return { thinking: rest.trim(), answer: before.trim(), truncated: true };
  return { thinking: rest.slice(0, c.index).trim(), answer: (before + rest.slice(c.index + c[0].length)).trim(), truncated: false };
}

const estTokens = s => Math.ceil(String(s || '').length / 4);

// Rewrites an upstream response in place: Anthropic-shape (content blocks) and OpenAI-shape (choices).
function apply(data, info) {
  if (!data || typeof data !== 'object') return data;
  let thinking = '', truncated = false;
  if (Array.isArray(data.content) && data.content[0] && typeof data.content[0].text === 'string') {
    const r = split(data.content[0].text);
    thinking = r.thinking; truncated = r.truncated;
    const rest = data.content.slice(1);
    data.content = [...(thinking ? [{ type: 'thinking', thinking }] : []), { ...data.content[0], text: r.answer }, ...rest];
  }
  if (Array.isArray(data.choices) && data.choices[0] && data.choices[0].message && typeof data.choices[0].message.content === 'string') {
    const r = split(data.choices[0].message.content);
    if (!thinking) { thinking = r.thinking; truncated = r.truncated; }
    data.choices[0].message.content = r.answer;
    if (r.thinking) data.choices[0].message.reasoning_content = r.thinking;
  }
  if (thinking) {
    const tt = estTokens(thinking);
    data.thinking_tokens = tt;
    if (data.usage && typeof data.usage === 'object') data.usage.thinking_tokens = tt;
  }
  if (truncated) data.thinking_truncated = true;
  if (info && info.budget) data.thinking_budget = info.budget;
  return data;
}

module.exports = { parse, instruction, split, apply, MIN_BUDGET, MAX_BUDGET };
