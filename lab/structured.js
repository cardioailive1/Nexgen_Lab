'use strict';
// Tool calling and JSON output for the NexGen tiers (Flash, Pro, Ultra).
//
// Works the same on every tier because it lives in the Lab, not in the model server: the request's
// `tools`, `tool_choice` and `response_format` are turned into instructions, the model's reply is parsed
// and checked against the tool or output schema, and an invalid reply is sent back to the model for a
// correction (up to MAX_RETRIES times). Nothing is ever executed here: a tool call is returned to the
// caller, who runs it and sends the result back as a `role: "tool"` message.
//
// Request (OpenAI-compatible):
//   tools:           [{ type:"function", function:{ name, description, parameters:<JSON Schema> } }]
//   tool_choice:     "auto" (default) | "none" | "required" | { type:"function", function:{ name } }
//   response_format: { type:"json_object" } | { type:"json_schema", json_schema:{ name, schema } }
// Response additions: tool_calls, finish_reason, parsed, structured:{ attempts }, plus OpenAI-style `choices`.

const crypto = require('crypto');
const Ajv = require('ajv');

const MAX_RETRIES = 2;
const MAX_TOOLS = 32;
const MAX_SCHEMA_BYTES = 20000;
const NAME_RE = /^[a-zA-Z0-9_-]{1,64}$/;

class StructuredError extends Error {
  constructor(message, status = 400) { super(message); this.status = status; }
}

const ajv = new Ajv({ allErrors: true, strict: false, useDefaults: true });
const compiled = new Map();
function validatorFor(schema) {
  const clean = { ...schema }; delete clean.$schema; delete clean.$id;
  const key = JSON.stringify(clean);
  if (!compiled.has(key)) {
    if (compiled.size > 500) compiled.clear();
    try { compiled.set(key, ajv.compile(clean)); }
    catch (e) { throw new StructuredError('Invalid JSON schema: ' + e.message); }
  }
  return compiled.get(key);
}
function check(schema, value) {
  const v = validatorFor(schema);
  return v(value) ? null : ajv.errorsText(v.errors, { dataVar: 'value' });
}

// ── Request validation ───────────────────────────────────────────────────────
function buildPlan(body) {
  const tools = body.tools, choice = body.tool_choice, rf = body.response_format;
  const plan = { tools: null, choice: 'auto', format: null, schema: null };

  if (tools !== undefined && tools !== null) {
    if (!Array.isArray(tools) || tools.length === 0) throw new StructuredError('tools must be a non-empty array.');
    if (tools.length > MAX_TOOLS) throw new StructuredError(`At most ${MAX_TOOLS} tools per request.`);
    const seen = new Set();
    plan.tools = tools.map((t, i) => {
      const f = t && t.type === 'function' ? t.function : null;
      if (!f || typeof f.name !== 'string' || !NAME_RE.test(f.name)) throw new StructuredError(`tools[${i}] needs type "function" and a function.name of letters, numbers, _ or - (max 64).`);
      if (seen.has(f.name)) throw new StructuredError(`Duplicate tool name "${f.name}".`);
      seen.add(f.name);
      const parameters = f.parameters || { type: 'object', properties: {} };
      if (typeof parameters !== 'object' || Array.isArray(parameters)) throw new StructuredError(`tools[${i}].function.parameters must be a JSON Schema object.`);
      if (JSON.stringify(parameters).length > MAX_SCHEMA_BYTES) throw new StructuredError(`tools[${i}].function.parameters is too large.`);
      validatorFor(parameters);   // fail early on a bad schema
      return { name: f.name, description: String(f.description || '').slice(0, 1000), parameters };
    });
    if (choice === undefined || choice === null || choice === 'auto') plan.choice = 'auto';
    else if (choice === 'none' || choice === 'required') plan.choice = choice;
    else if (choice && choice.type === 'function' && choice.function && seen.has(choice.function.name)) plan.choice = { name: choice.function.name };
    else throw new StructuredError('tool_choice must be "auto", "none", "required", or {type:"function",function:{name}} naming one of the tools.');
    if (plan.choice === 'none') plan.tools = null;
  }

  if (rf !== undefined && rf !== null) {
    if (rf.type === 'json_object') plan.format = 'json_object';
    else if (rf.type === 'json_schema' && rf.json_schema && typeof rf.json_schema.schema === 'object') {
      if (JSON.stringify(rf.json_schema.schema).length > MAX_SCHEMA_BYTES) throw new StructuredError('response_format schema is too large.');
      validatorFor(rf.json_schema.schema);
      plan.format = 'json_schema'; plan.schema = rf.json_schema.schema;
    } else if (rf.type !== 'text') throw new StructuredError('response_format.type must be "text", "json_object" or "json_schema" (with json_schema.schema).');
  }
  if (!plan.tools && !plan.format) return null;
  if (body.stream) throw new StructuredError('Streaming is not supported together with tools or response_format yet.');
  return plan;
}

// ── Prompt ───────────────────────────────────────────────────────────────────
function instructions(plan) {
  const parts = [];
  if (plan.tools) {
    const list = plan.tools.map(t => ({ name: t.name, description: t.description, parameters: t.parameters }));
    const must = plan.choice === 'required' ? 'You MUST call at least one tool.'
      : plan.choice && plan.choice.name ? `You MUST call the tool "${plan.choice.name}" and no other.`
        : 'Call a tool only when it is needed to answer; otherwise answer normally.';
    parts.push(
      'You can call tools. Available tools (JSON):\n' + JSON.stringify(list) + '\n\n' +
      'To call tools, reply with ONLY this JSON and nothing else (no prose, no code fences):\n' +
      '{"tool_calls":[{"name":"<tool name>","arguments":{...}}]}\n' +
      'Arguments must follow the tool\'s parameters schema exactly. Use only the tools listed. ' + must);
  }
  if (plan.format === 'json_object') {
    parts.push((plan.tools ? 'When you give your final answer (not a tool call), r' : 'R') +
      'eply with ONLY a single valid JSON object. No prose, no code fences.');
  } else if (plan.format === 'json_schema') {
    parts.push((plan.tools ? 'When you give your final answer (not a tool call), r' : 'R') +
      'eply with ONLY valid JSON matching this schema. No prose, no code fences.\nSchema: ' + JSON.stringify(plan.schema));
  }
  return parts.join('\n\n');
}

const callText = calls => JSON.stringify({ tool_calls: calls.map(c => ({ name: c.function.name, arguments: safeParse(c.function.arguments) ?? {} })) });
function safeParse(s) { try { return typeof s === 'string' ? JSON.parse(s) : s; } catch (_) { return null; } }
const asText = c => typeof c === 'string' ? c : c == null ? '' : Array.isArray(c) ? c.map(b => b && b.type === 'text' ? b.text : '').filter(Boolean).join('\n') : JSON.stringify(c);

// Rewrites tool-related messages as plain user/assistant turns and merges neighbours with the same role.
function convertMessages(messages) {
  const names = {};
  const out = [];
  const push = (role, content) => {
    const last = out[out.length - 1];
    if (last && last.role === role && typeof last.content === 'string' && typeof content === 'string') last.content += '\n\n' + content;
    else out.push({ role, content });
  };
  for (const m of messages || []) {
    if (m.role === 'assistant' && Array.isArray(m.tool_calls) && m.tool_calls.length) {
      m.tool_calls.forEach(c => { if (c.id) names[c.id] = c.function?.name; });
      push('assistant', (asText(m.content) ? asText(m.content) + '\n' : '') + callText(m.tool_calls));
    } else if (m.role === 'tool') {
      push('user', `Tool result${names[m.tool_call_id] ? ' for ' + names[m.tool_call_id] : ''}${m.tool_call_id ? ' (' + m.tool_call_id + ')' : ''}:\n${asText(m.content)}`);
    } else if (m.role === 'user' || m.role === 'assistant') {
      push(m.role, m.content);
    }
  }
  return out;
}

// ── Reply parsing ────────────────────────────────────────────────────────────
function extractJson(text) {
  const t = String(text || '').trim();
  const direct = safeParse(t);
  if (direct !== null && t !== '' && typeof direct === 'object') return direct;
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(t);
  if (fenced) { const v = safeParse(fenced[1].trim()); if (v !== null && typeof v === 'object') return v; }
  for (let i = 0; i < t.length; i++) {
    if (t[i] !== '{' && t[i] !== '[') continue;
    let depth = 0, inStr = false, esc = false;
    for (let j = i; j < t.length; j++) {
      const c = t[j];
      if (inStr) { if (esc) esc = false; else if (c === '\\') esc = true; else if (c === '"') inStr = false; continue; }
      if (c === '"') inStr = true;
      else if (c === '{' || c === '[') depth++;
      else if (c === '}' || c === ']') { depth--; if (depth === 0) { const v = safeParse(t.slice(i, j + 1)); if (v !== null && typeof v === 'object') return v; break; } }
    }
  }
  return null;
}

// Returns { kind:'tool_calls', calls } | { kind:'final', parsed? } | { kind:'invalid', error }
function interpret(plan, text) {
  const obj = extractJson(text);
  const looksLikeCall = obj && !Array.isArray(obj) && Array.isArray(obj.tool_calls);
  const mustCall = plan.tools && (plan.choice === 'required' || plan.choice.name);

  if (plan.tools && (looksLikeCall || mustCall || /"tool_calls"/.test(text))) {
    if (!looksLikeCall) return { kind: 'invalid', error: 'Reply must be a JSON object {"tool_calls":[{"name":...,"arguments":{...}}]} and nothing else.' };
    if (!obj.tool_calls.length) return { kind: 'invalid', error: 'tool_calls must not be empty.' };
    const calls = [];
    for (const c of obj.tool_calls) {
      const tool = plan.tools.find(t => t.name === (c && c.name));
      if (!tool) return { kind: 'invalid', error: `Unknown tool "${c && c.name}". Use only: ${plan.tools.map(t => t.name).join(', ')}.` };
      if (plan.choice.name && tool.name !== plan.choice.name) return { kind: 'invalid', error: `Only the tool "${plan.choice.name}" may be called.` };
      const args = c.arguments === undefined ? {} : (typeof c.arguments === 'string' ? safeParse(c.arguments) : c.arguments);
      if (args === null || typeof args !== 'object' || Array.isArray(args)) return { kind: 'invalid', error: `Arguments for ${tool.name} must be a JSON object.` };
      const err = check(tool.parameters, args);
      if (err) return { kind: 'invalid', error: `Arguments for ${tool.name} do not match its schema: ${err}.` };
      calls.push({ id: 'call_' + crypto.randomBytes(8).toString('hex'), type: 'function', function: { name: tool.name, arguments: JSON.stringify(args) } });
    }
    return { kind: 'tool_calls', calls };
  }

  if (plan.format) {
    if (obj === null) return { kind: 'invalid', error: 'Reply must be valid JSON only.' };
    if (plan.format === 'json_object' && Array.isArray(obj)) return { kind: 'invalid', error: 'Reply must be a JSON object, not an array.' };
    if (plan.format === 'json_schema') {
      const err = check(plan.schema, obj);
      if (err) return { kind: 'invalid', error: `JSON does not match the schema: ${err}.` };
    }
    return { kind: 'final', parsed: obj };
  }
  return { kind: 'final' };
}

// ── Run ──────────────────────────────────────────────────────────────────────
// call(body) -> { ok, status, data } (the same shape callInferenceUrl returns).
async function run(plan, requestBody, call) {
  const system = [requestBody.system, instructions(plan)].filter(Boolean).join('\n\n');
  const base = { ...requestBody, system, messages: convertMessages(requestBody.messages) };
  delete base.tools; delete base.tool_choice; delete base.response_format;
  if (!plan.tools || plan.choice !== 'auto') base.temperature = Math.min(base.temperature ?? 0, 0.3);   // structured output wants low randomness

  let messages = base.messages, usageIn = 0, usageOut = 0, last = null, lastText = '', verdict = null;
  for (let attempt = 1; attempt <= MAX_RETRIES + 1; attempt++) {
    last = await call({ ...base, messages });
    if (!last.ok) return last;
    const d = last.data || {};
    usageIn += d.usage?.input_tokens || d.usage?.prompt_tokens || 0;
    usageOut += d.usage?.output_tokens || d.usage?.completion_tokens || 0;
    lastText = d.content?.[0]?.text ?? d.choices?.[0]?.message?.content ?? '';
    verdict = interpret(plan, lastText);
    if (verdict.kind !== 'invalid') {
      const data = { ...d, usage: { ...(d.usage || {}), input_tokens: usageIn, output_tokens: usageOut } };
      if (!data.content) data.content = [{ type: 'text', text: lastText }];
      const msg = { role: 'assistant', content: verdict.kind === 'tool_calls' ? null : lastText };
      if (verdict.kind === 'tool_calls') { msg.tool_calls = verdict.calls; data.tool_calls = verdict.calls; }
      else if (verdict.parsed !== undefined) data.parsed = verdict.parsed;
      data.finish_reason = verdict.kind === 'tool_calls' ? 'tool_calls' : 'stop';
      data.choices = [{ index: 0, message: msg, finish_reason: data.finish_reason }];
      data.structured = { attempts: attempt };
      return { ok: true, status: 200, data };
    }
    messages = [...messages, { role: 'assistant', content: lastText || '(empty reply)' },
      { role: 'user', content: `Your reply was not valid: ${verdict.error}\nReply again with ONLY the corrected JSON.` }];
  }
  return {
    ok: false, status: 422, passStatus: true,
    data: { error: 'The model did not produce valid structured output after ' + (MAX_RETRIES + 1) + ' attempts: ' + verdict.error, raw: lastText, usage: { input_tokens: usageIn, output_tokens: usageOut } },
  };
}

module.exports = { buildPlan, run, convertMessages, extractJson, interpret, instructions, StructuredError, MAX_RETRIES };
