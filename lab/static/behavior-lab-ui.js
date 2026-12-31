/* NexGen Behavior Lab: define how each mode behaves, collect examples, preprocess, train.
   Uses the Lab's globals (dc, card, btn, field, modHeader, render, API). Server side: /api/behavior/* (lab/behavior-lab.js). */
(function () {
  'use strict';
  const B = window.__behavior = {
    tab: 'behaviors', data: null, loaded: false, busy: '', msg: null, err: null,
    sel: null, edit: {}, newB: null,
    col: { key: null, prompt: '', response: '', domain: '', domains: null },
    web: { status: null, topic: '', count: '1' },
    list: null, f: { review: 'pending', qc: '', page: 0 },
    opt: { behaviors: null, min_chars: 20, max_chars: 16000, dedupe: true, scrub_pii: true, drop_secrets: true, include_system: true, val_fraction: 0.05, seed: 'nexgen', target: 'nexgen', vary: false, mix_exact: 50, mix_generic: 30, mix_none: 20 },
    cs: { people: ['Alex', 'Sam'], turns: [], draft: { speaker: 'Alex', text: '', overlap: false, attach: '' }, ultra: null },
    proof: null, proofVariants: false, proofModel: 'flash', proofHold: {}, proofRun: null, proofSafety: null,
    preview: null, outs: null, pipes: null, mix: null, targets: null, tEdit: {}, sc: { preset: 'target', mode: 'serve', gpu: 'h200', weightPrec: 'bf16', kvPrec: 'bf16', context: 10000000, concurrency: 1, gpuCount: 0, price: 0, mfu: 0, tokensB: 15000, totalB: 1800, activeB: 100, layers: 96, kvHeads: 8, headDim: 128 }, moe: null, dsName: '', train: { tier: 'flash', epochs: 3, ds: null }, trained: null,
  };
  const mono = 'font-family:var(--mono);';
  const inputCss = 'width:100%;padding:6px 10px;background:var(--panel);color:var(--text);border:1px solid var(--border);border-radius:4px;' + mono + 'font-size:11px;outline:none;box-sizing:border-box';
  const COLORS = { passed: 'var(--green,#4ade80)', review: 'var(--yellow,#fbbf24)', failed: 'var(--red,#f87171)' };
  const base = () => (typeof API === 'string' ? API : '');

  async function call(method, path, body, form) {
    const opts = { method, credentials: 'include', headers: form ? {} : { 'Content-Type': 'application/json' } };
    if (body) opts.body = form ? body : JSON.stringify(body);
    const r = await fetch(base() + path, opts);
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  }
  const note = (t, c) => dc('div', { style: mono + `font-size:10px;line-height:1.6;padding:10px;border-radius:6px;margin-bottom:12px;border:1px solid ${c};color:${c}` }, t);
  const hint = t => dc('div', { style: mono + 'font-size:9px;color:var(--text3);line-height:1.7;margin-bottom:12px' }, t);
  const label = t => dc('div', { style: mono + 'font-size:8px;color:var(--text3);margin:8px 0 3px;letter-spacing:.08em' }, t);
  const pill = (t, c) => dc('span', { style: mono + `font-size:8px;padding:2px 6px;border-radius:3px;border:1px solid ${c};color:${c}` }, t);
  const row = (...c) => dc('div', { style: 'display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:8px 0' }, ...c);
  const num = n => Number(n || 0).toLocaleString();

  function textarea(rows, value, onInput, ph) {
    const el = dc('textarea', { rows, placeholder: ph || '', style: inputCss + ';resize:vertical' });
    el.value = value || ''; el.addEventListener('input', e => onInput(e.target.value)); return el;   // no re-render per keystroke: keeps focus
  }
  function textInput(value, onInput, ph, type) {
    const el = dc('input', { type: type || 'text', placeholder: ph || '', style: inputCss });
    el.value = value == null ? '' : value; el.addEventListener('input', e => onInput(e.target.value)); return el;
  }
  function select(opts, value, onChange) {
    const el = dc('select', { style: inputCss + ';width:auto' });
    opts.forEach(([v, l]) => el.append(dc('option', { value: v }, l))); el.value = value; el.addEventListener('change', e => onChange(e.target.value)); return el;
  }
  function check(text, key) {
    const el = dc('input', { type: 'checkbox', style: 'width:auto;flex:none;margin:0' }); el.checked = !!B.opt[key]; el.addEventListener('change', e => { B.opt[key] = e.target.checked; B.preview = null; });
    return dc('label', { style: mono + 'font-size:10px;color:var(--text2);display:flex;gap:6px;align-items:center' }, el, text);
  }

  async function load() {
    try { B.data = await call('GET', '/api/behavior/overview'); B.err = null; if (!B.col.key && B.data.behaviors.length) B.col.key = B.data.behaviors[0].key; if (!B.opt.behaviors) B.opt.behaviors = B.data.behaviors.filter(b => b.enabled).map(b => b.key); }
    catch (e) { B.err = e.message; }
    B.loaded = true; render();
  }
  async function loadList() {
    try { const q = new URLSearchParams({ page: B.f.page }); if (B.col.key) q.set('profile', B.col.key); if (B.f.review) q.set('review', B.f.review); if (B.f.qc) q.set('qc', B.f.qc); B.list = await call('GET', '/api/behavior/examples?' + q); } catch (e) { B.err = e.message; }
    render();
  }
  function run(name, fn, after) {
    return async () => {
      if (B.busy) return; B.busy = name; B.err = null; B.msg = null; render();
      try { await fn(); } catch (e) { B.err = e.message; }
      B.busy = ''; await load(); if (B.tab === 'collect') await loadList(); if (B.tab === 'pipelines') await loadPipes(); if (B.tab === 'targets') await loadTargets(); if (B.tab === 'preference') await loadPref(); if (after) after();
    };
  }
  const go = tab => { B.tab = tab; B.err = null; B.msg = null; if (tab === 'collect') loadList(); else if (tab === 'pipelines') loadPipes(); else if (tab === 'targets') loadTargets(); else if (tab === 'proof') loadProof(); else if (tab === 'preference') loadPref(); else { if (tab === 'train' && !B.proof) call('GET', '/api/behavior/proof/status').then(x => { B.proof = x; if (B.tab === 'train') render(); }).catch(() => {}); render(); } };
  async function loadPipes() { try { B.pipes = await call('GET', '/api/behavior/pipelines'); B.mix = { total: B.pipes.plan.total_target, shares: { ...B.pipes.plan.shares } }; } catch (e) { B.err = e.message; } render(); }
  async function loadTargets() { try { B.targets = await call('GET', '/api/behavior/targets'); } catch (e) { B.err = e.message; } render(); }
  const openModule = m => { if (typeof setState === 'function') setState({ module: m }); };
  const cur = () => B.data && B.data.behaviors.find(b => b.key === B.col.key);

  // ── Steps bar ───────────────────────────────────────────────────────────────
  function stepsBar() {
    const steps = [['behaviors', '1 · Behaviors'], ['pipelines', '2 · Pipelines'], ['collect', '3 · Collect text'], ['collab', 'Collaborative'], ['preprocess', '4 · Preprocess'], ['train', '5 · Train'], ['output', 'Output'], ['proof', 'PROOF'], ['preference', 'Preference'], ['targets', 'Targets'], ['moe', 'Pretrain MoE'], ['scale', 'Scale planner']];
    return dc('div', { style: 'display:flex;gap:6px;flex-wrap:wrap;margin:14px 0' }, ...steps.map(([id, t]) =>
      btn(t, 'btn-sm ' + (B.tab === id ? 'btn-cyan' : 'btn-muted'), () => go(id))));
  }

  // ── 1 · Behaviors ───────────────────────────────────────────────────────────
  function behaviorsTab() {
    const d = B.data; if (!d) return dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…');
    const total = d.behaviors.reduce((n, b) => n + (b.counts.approved || 0), 0);
    return dc('div', {},
      card(dc('div', { className: 'card-label' }, 'HOW THE MODEL BEHAVES'),
        hint('Each behavior is one mode of the model (chat, code, reasoning…). Its system prompt is written into every training example for that mode, so the model learns to act that way. At run time the same prompt must be sent, or the learned behavior will not trigger. ' + num(total) + ' approved example(s) across all behaviors.'),
        dc('div', { style: 'display:flex;flex-direction:column;gap:10px' }, ...d.behaviors.map(behaviorCard)),
        (d.suggested || []).length > 0 && dc('div', { style: 'margin-top:12px;padding:12px;border:1px dashed var(--border);border-radius:6px' },
          label('SUGGESTED BEHAVIORS (' + d.suggested.length + ' NOT ADDED YET)'),
          hint('A behavior is a way of answering: its system prompt, target count and whether an expert must sign off. A Data Collection domain is only a subject tag on a record. One behavior can draw on several domains, and the Collect tab copies the approved records of one domain into a behavior. These groups cover the Flash domains that have no behavior yet. None of them requires expert sign-off (only Clinical does); you can switch that on for any behavior afterwards, and edit or delete any of them.'),
          dc('div', { style: 'display:flex;flex-direction:column;gap:4px;margin-bottom:8px' }, ...d.suggested.map(x => dc('div', { style: 'font-size:12px;color:var(--text2)' }, dc('span', { style: 'font-weight:600' }, x.name), dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, '  ' + x.domains.join(', ')), x.requires_expert ? dc('span', { style: mono + 'font-size:9px;color:var(--yellow,#fbbf24)' }, '  NEEDS EXPERT') : null))),
          btn('Add all ' + d.suggested.length + ' suggested behaviors', 'btn-sm btn-cyan', run('Adding', async () => { const o = await call('POST', '/api/behavior/add-suggested', {}); B.msg = o.added.length + ' behaviors added.'; }))),
        B.newB ? newBehaviorForm() : btn('+ New behavior', 'btn-sm btn-cyan', () => { B.newB = { key: '', name: '', system_prompt: '', requires_expert: false }; render(); })));
  }
  function behaviorCard(b) {
    const e = B.edit[b.key] || {}, c = b.counts, appr = c.approved || 0, pct = Math.min(100, Math.round(100 * appr / Math.max(1, b.target_examples)));
    const set = (k, v) => { B.edit[b.key] = { ...(B.edit[b.key] || {}), [k]: v }; };
    const dirty = Object.keys(e).length > 0;
    return dc('div', { style: 'padding:12px;border:1px solid var(--border);border-radius:6px;opacity:' + (b.enabled ? 1 : .55) },
      row(dc('span', { style: mono + 'font-size:12px;font-weight:700;color:var(--text)' }, b.name), pill(b.key, 'var(--text3)'),
        b.requires_expert && pill('NEEDS EXPERT SIGN-OFF', 'var(--yellow,#fbbf24)'), !b.enabled && pill('DISABLED', 'var(--text3)')),
      hint(b.description),
      label('SYSTEM PROMPT'), textarea(3, e.system_prompt !== undefined ? e.system_prompt : b.system_prompt, v => set('system_prompt', v)),
      dc('div', { style: 'margin-top:8px;height:5px;background:var(--panel);border-radius:3px;overflow:hidden' }, dc('div', { style: `height:100%;width:${pct}%;background:var(--cyan,#00CFFF)` })),
      dc('div', { style: mono + 'font-size:9px;color:var(--text3);margin-top:4px' }, `${num(appr)} approved of ${num(b.target_examples)} target · ${num(c.pending)} awaiting review · ${num(c.rejected)} rejected`),
      row(dirty && btn('Save changes', 'btn-sm btn-cyan', run('Saving', async () => { await call('PUT', '/api/behavior/profiles/' + b.key, B.edit[b.key]); delete B.edit[b.key]; B.msg = 'Saved. Rebuild datasets to use the new prompt.'; })),
        btn(b.enabled ? 'Disable' : 'Enable', 'btn-sm btn-muted', run('Saving', async () => { await call('PUT', '/api/behavior/profiles/' + b.key, { enabled: !b.enabled }); })),
        btn(b.requires_expert ? 'Stop requiring expert sign-off' : 'Require expert sign-off', 'btn-sm btn-muted', run('Saving', async () => { await call('PUT', '/api/behavior/profiles/' + b.key, { requires_expert: !b.requires_expert }); })),
        btn('Add examples →', 'btn-sm btn-muted', () => { B.col.key = b.key; go('collect'); }),
        btn('Delete', 'btn-sm btn-muted', run('Deleting', async () => { if (!confirm('Delete behavior "' + b.name + '"?')) return; await call('DELETE', '/api/behavior/profiles/' + b.key); }))));
  }
  function newBehaviorForm() {
    const n = B.newB;
    return dc('div', { style: 'margin-top:12px;padding:12px;border:1px dashed var(--border);border-radius:6px' },
      label('KEY (lowercase, e.g. legal_summary)'), textInput(n.key, v => n.key = v.toLowerCase()),
      label('NAME'), textInput(n.name, v => n.name = v),
      label('SYSTEM PROMPT'), textarea(3, n.system_prompt, v => n.system_prompt = v),
      row(dc('label', { style: mono + 'font-size:10px;color:var(--text2);display:flex;gap:6px' }, dc('input', { type: 'checkbox', style: 'width:auto;flex:none;margin:0', onChange: e => n.requires_expert = e.target.checked }), 'Safety-critical: examples need individual expert sign-off')),
      row(btn('Create', 'btn-sm btn-cyan', run('Creating', async () => { await call('POST', '/api/behavior/profiles', n); B.newB = null; })), btn('Cancel', 'btn-sm btn-muted', () => { B.newB = null; render(); })));
  }

  // ── 2 · Collect ─────────────────────────────────────────────────────────────
  function collectTab() {
    const d = B.data; if (!d) return dc('div', {}, 'Loading…');
    const pick = select(d.behaviors.map(b => [b.key, b.name]), B.col.key, v => { B.col.key = v; B.f.page = 0; loadList(); });
    const b = cur();
    return dc('div', {},
      card(dc('div', { className: 'card-label' }, 'COLLECT EXAMPLES'),
        hint('Pick the behavior these examples teach. Every example is checked automatically: format and safety rules first, then an AI quality score. Failures stay out; warnings and failures show in the review queue; clean ones wait for your approval. Only approved examples are trained on.'),
        row(dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Behavior'), pick),
        qcBanner(),
        b && b.requires_expert && note('This behavior needs expert sign-off. Only a qualified reviewer should approve examples here; bulk approval is turned off.', 'var(--yellow,#fbbf24)'),
        label('WRITE ONE'), textarea(2, B.col.prompt, v => B.col.prompt = v, 'What the user asks'),
        dc('div', { style: 'height:6px' }), textarea(5, B.col.response, v => B.col.response = v, 'The ideal answer in this behavior'),
        row(btn('Save example', 'btn-sm btn-cyan', run('Saving', async () => { await call('POST', '/api/behavior/examples', { profile_key: B.col.key, prompt: B.col.prompt, response: B.col.response }); B.col.prompt = ''; B.col.response = ''; B.msg = 'Example saved.'; }), !!B.busy)),
        label('IMPORT A FILE'), hint('.jsonl, .json or .csv. Each row: {"prompt","response"} or {"messages":[...]}. CSV needs prompt and response columns.'),
        row(dc('input', { type: 'file', accept: '.jsonl,.json,.csv', id: 'bl-file', style: mono + 'font-size:10px' }),
          btn('Import', 'btn-sm btn-cyan', run('Importing', async () => {
            const f = document.getElementById('bl-file').files[0]; if (!f) throw new Error('Choose a file first.');
            const fd = new FormData(); fd.append('profile_key', B.col.key); fd.append('file', f);
            const o = await call('POST', '/api/behavior/import', fd, true);
            B.msg = `${o.added} added of ${o.rows} rows. ${o.duplicates} duplicate, ${o.unreadable} unreadable, ${o.failed_checks} failed the checks.`;
          }), !!B.busy)),
        label('PULL FROM DATA COLLECTION'), recordsPuller()),
      webCard(),
      listCard());
  }
  // Web research: draft examples from current web sources, and (per example, in the review queue) fact-check against the web.
  function webCard() {
    if (!B.web.status) { call('GET', '/api/behavior/web/status').then(x => { B.web.status = x; if (B.tab === 'collect') render(); }).catch(() => { B.web.status = { ready: false }; }); return card(dc('div', { className: 'card-label' }, 'WEB RESEARCH'), dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…')); }
    const st = B.web.status, ready = !!st.ready;
    return card(dc('div', { className: 'card-label' }, 'WEB RESEARCH'),
      hint('Draft examples from current web sources, then check them. A draft only uses what the sources say, is written in the model’s own words and has no links in the answer; the source links stay on the example for you. Drafts are never approved automatically: they go through the same checks and the review queue. In the review queue, "Fact-check on the web" looks up the claims in an example and flags any that sources contradict or cannot confirm.'),
      !ready && note('Web research is not ready. ' + (!st.search_provider ? 'Set BRAVE_API_KEY (or an Anthropic key) on the server for search. ' : '') + (!st.model_provider ? 'No NexGen judge endpoint or Anthropic key is set for the model that reads the results.' : ''), 'var(--yellow,#fbbf24)'),
      ready && hint('Search: ' + (st.search_provider === 'brave' ? 'Brave Search' : 'Anthropic web search') + ' · Reader: ' + (st.model_provider === 'nexgen' ? 'the NexGen judge model' : 'Claude') + '. Treat sources as unverified: they are the starting point for your review, not the proof.'),
      label('TOPIC FOR THE SELECTED BEHAVIOR'), textInput(B.web.topic, v => B.web.topic = v, 'For example: how a SOC team triages a phishing report'),
      row(select([['1', '1 example'], ['2', '2 examples'], ['3', '3 examples']], B.web.count, v => B.web.count = v),
        btn('Draft from the web', 'btn-sm btn-cyan', run('Searching and drafting', async () => {
          const o = await call('POST', '/api/behavior/web/draft', { profile_key: B.col.key, topic: B.web.topic, count: Number(B.web.count) });
          B.msg = o.added ? `${o.added} draft(s) added to the review queue${o.duplicates ? ', ' + o.duplicates + ' duplicate' : ''}${o.failed_checks ? ', ' + o.failed_checks + ' failed the rule checks' : ''}. Check them against the sources before approving.` : (o.note || 'Nothing was added.');
        }), !!B.busy || !ready)));
  }
  function sourceLinks(srcs) {
    return dc('div', { style: mono + 'font-size:9px;line-height:1.7;margin:0 0 4px 12px' }, ...(srcs || []).filter(x => /^https?:\/\//i.test(String(x.url))).slice(0, 6).map(x =>
      dc('a', { href: x.url, target: '_blank', rel: 'noopener noreferrer', style: 'display:block;color:var(--cyan,#22d3ee);overflow:hidden;text-overflow:ellipsis;white-space:nowrap' }, '↗ ' + (x.title || x.url))));
  }
  function qcBanner() {
    const q = B.data && B.data.qc; if (!q) return null;
    const bits = [q.unchecked ? q.unchecked + ' being checked' : null, q.passed + ' passed', q.review + ' with warnings', q.failed + ' failed'].filter(Boolean).join(' · ');
    return hint('Automatic checks: ' + bits + '. ' + (B.data.ai_judge ? 'Each example gets rule checks and a quality score (1-5) from ' + (B.data.judge_provider === 'nexgen' ? 'the NexGen judge model.' : 'Claude (no NexGen judge endpoint is set).') : 'No judge is configured (set NEXGEN_JUDGE_INFERENCE_URL), so only the rule checks run.'));
  }
  function recordsPuller() {
    if (!B.col.domains) { call('GET', '/api/behavior/record-domains').then(x => { B.col.domains = x; if (B.tab === 'collect') render(); }).catch(() => { B.col.domains = []; }); return dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…'); }
    if (!B.col.domains.length) return hint('No approved records in Data Collection yet.');
    if (!B.col.domain) B.col.domain = B.col.domains[0].domain;
    return row(select(B.col.domains.map(x => [x.domain, `${x.domain} (${x.count})`]), B.col.domain, v => B.col.domain = v),
      btn('Copy into this behavior', 'btn-sm btn-cyan', run('Importing', async () => { const o = await call('POST', '/api/behavior/import-records', { profile_key: B.col.key, domain: B.col.domain }); B.msg = `${o.added} added of ${o.rows}. ${o.duplicates} already here.`; }), !!B.busy));
  }
  function exRow(x) {
    const m = x.messages || [];
    return dc('div', { style: 'padding:10px;border:1px solid var(--border);border-radius:6px' },
      row(x.qc_status === 'unchecked' ? pill('CHECKING…', 'var(--text3)') : pill(x.qc_status.toUpperCase() + (x.qc_score != null ? ' ' + x.qc_score : ''), COLORS[x.qc_status] || 'var(--text3)'), pill(x.review_status.toUpperCase(), x.review_status === 'approved' ? 'var(--cyan,#00CFFF)' : 'var(--text3)'), pill(x.source, 'var(--text3)')),
      ...m.slice(0, 2).map(t => dc('div', { style: mono + 'font-size:10px;line-height:1.6;color:' + (t.role === 'user' ? 'var(--text)' : 'var(--text2)') + ';white-space:pre-wrap;margin:3px 0' }, (t.role === 'user' ? 'USER  ' : 'MODEL ') + String(t.content).slice(0, 400) + (String(t.content).length > 400 ? '…' : ''))),
      m.length > 2 && hint(`+ ${m.length - 2} more turn(s)`),
      ...(x.qc_flags || []).flatMap(f => [dc('div', { style: mono + `font-size:9px;color:${f.level === 'error' ? 'var(--red,#f87171)' : f.level === 'info' ? 'var(--text3)' : 'var(--yellow,#fbbf24)'}` }, '• ' + f.message), f.sources && f.sources.length ? sourceLinks(f.sources) : null].filter(Boolean)),
      row(x.qc_status !== 'unchecked' && x.qc_status !== 'failed' && x.review_status !== 'approved' && btn('Approve', 'btn-sm btn-cyan', run('Saving', () => call('PATCH', '/api/behavior/examples/' + x.id, { review_status: 'approved' }))),
        x.qc_status !== 'unchecked' && btn('Re-check', 'btn-sm btn-muted', run('Checking', () => call('POST', '/api/behavior/examples/' + x.id + '/check'))),
        x.qc_status !== 'unchecked' && btn('Fact-check on the web', 'btn-sm btn-muted', run('Checking the web', async () => { const o = await call('POST', '/api/behavior/examples/' + x.id + '/web-check'); B.msg = o.checked ? `${o.checked} claim(s) checked: ${o.supported} supported, ${o.contradicted} contradicted, ${o.checked - o.supported - o.contradicted} not confirmed.` : 'No checkable factual claims were found.'; }), !!B.busy),
        x.review_status !== 'rejected' && btn('Reject', 'btn-sm btn-muted', run('Saving', () => call('PATCH', '/api/behavior/examples/' + x.id, { review_status: 'rejected' }))),
        x.review_status !== 'pending' && btn('Reset', 'btn-sm btn-muted', run('Saving', () => call('PATCH', '/api/behavior/examples/' + x.id, { review_status: 'pending' }))),
        btn('Delete', 'btn-sm btn-muted', run('Deleting', () => call('DELETE', '/api/behavior/examples/' + x.id)))));
  }
  function listCard() {
    const l = B.list, b = cur(), f = (k, opts) => select(opts, B.f[k], v => { B.f[k] = v; B.f.page = 0; loadList(); });
    return card(dc('div', { className: 'card-label' }, 'REVIEW QUEUE', l ? ` (${l.total})` : ''),
      row(f('review', [['', 'Any decision'], ['pending', 'Awaiting review'], ['approved', 'Approved'], ['rejected', 'Rejected']]), f('qc', [['', 'Any check result'], ['unchecked', 'Checking'], ['passed', 'Passed'], ['review', 'Warnings'], ['failed', 'Failed']]),
        b && btn('Re-check all', 'btn-sm btn-muted', run('Queuing re-check', async () => { const o = await call('POST', '/api/behavior/check-bulk', { profile_key: b.key }); B.msg = o.queued + ' example(s) queued for re-check.'; }), !!B.busy),
        b && !b.requires_expert && btn('Approve all that passed', 'btn-sm btn-cyan', run('Approving', async () => { const o = await call('POST', '/api/behavior/approve-passed', { profile_key: b.key }); B.msg = o.approved + ' approved.'; }), !!B.busy)),
      !l ? dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…')
        : !l.items.length ? dc('div', { style: mono + 'font-size:10px;color:var(--text3);padding:20px;text-align:center' }, 'Nothing here yet.')
          : dc('div', { style: 'display:flex;flex-direction:column;gap:10px' }, ...l.items.map(exRow)),
      l && l.total > l.page_size && row(btn('← Previous', 'btn-sm btn-muted', () => { B.f.page = Math.max(0, B.f.page - 1); loadList(); }, B.f.page === 0),
        dc('span', { style: mono + 'font-size:9px;color:var(--text3)' }, `${B.f.page * l.page_size + 1}-${Math.min((B.f.page + 1) * l.page_size, l.total)} of ${l.total}`),
        btn('Next →', 'btn-sm btn-muted', () => { B.f.page++; loadList(); }, (B.f.page + 1) * l.page_size >= l.total)));
  }


  // ── 2 · Pipelines & data mix ───────────────────────────────────────────────
  function pipelinesTab() {
    const P = B.pipes, M = B.mix;
    if (!P || !M) return dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…');
    const sum = Object.values(M.shares).reduce((a, b) => a + (+b || 0), 0), okSum = Math.abs(sum - 100) <= 0.5;
    const totalHave = P.pipelines.reduce((n, p) => n + p.approved, 0);
    const openers = { text: () => go('collect'), collab: () => go('collab'), vision: () => openModule('ultradata'), voice_in: () => openModule('ultradata'), voice_out: () => openModule('ultradata') };
    const cards = P.pipelines.map(p => {
      const need = Math.round((+M.shares[p.id] || 0) / 100 * (+M.total || 0)), pct = need ? Math.min(100, Math.round(100 * p.approved / need)) : 0;
      const actual = totalHave ? Math.round(1000 * p.approved / totalHave) / 10 : 0;
      return dc('div', { style: 'padding:14px;border:1px solid var(--border);border-radius:12px;display:flex;flex-direction:column;gap:6px' },
        row(dc('span', { style: 'font-size:14px;font-weight:700;color:var(--text)' }, p.name), pill(p.source, 'var(--text3)')),
        hint(p.blurb),
        dc('div', { style: 'display:flex;gap:14px;align-items:baseline' },
          dc('span', { style: 'font-size:26px;font-weight:800;color:var(--text)' }, num(p.approved)), dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'approved'),
          dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, num(p.pending) + ' waiting · ' + num(p.failed) + ' failed')),
        dc('div', { style: 'height:6px;background:var(--panel);border-radius:6px;overflow:hidden' }, dc('div', { style: `height:100%;width:${pct}%;background:var(--accent,#00C8FF)` })),
        dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, `Target ${num(need)} (${M.shares[p.id]}% of plan) · now ${actual}% of what is collected · ${pct}% there`),
        row(dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Share %'), dc('div', { style: 'width:80px' }, textInput(M.shares[p.id], v => { M.shares[p.id] = v === '' ? 0 : +v; }, '', 'number')),
          openers[p.id] ? btn('Open collection →', 'btn-sm btn-muted', openers[p.id]) : pill('NO COLLECTOR YET', 'var(--amber,#FFC85C)')));
    });
    return dc('div', {},
      card(dc('div', { className: 'card-label' }, 'ONE MODEL, FIVE DATA PIPELINES'),
        hint('The model reads and writes text, sees images, listens to speech and answers in speech. Each of those is a pipeline of its own: collect, check, approve. The plan below divides the TRAINING DATA across them. A single model has no per-modality parameters to divide, so "how much of the model goes to each modality" is decided by this mix, and it is what a training run actually sees.'),
        row(dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Total examples to collect'), dc('div', { style: 'width:130px' }, textInput(M.total, v => { M.total = +v; }, '', 'number')),
          dc('span', { style: mono + `font-size:11px;font-weight:700;color:${okSum ? 'var(--green,#4FD6A5)' : 'var(--red,#FF8A8A)'}` }, 'Shares add up to ' + sum.toFixed(1) + '%' + (okSum ? '' : ' (must be 100%)')),
          btn('Save plan', 'btn-sm btn-cyan', run('Saving plan', async () => { await call('PUT', '/api/behavior/plan', { total_target: M.total, shares: M.shares }); B.msg = 'Plan saved.'; }), !!B.busy)),
        dc('div', { style: 'display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px;margin-top:6px' }, ...cards)),
      card(dc('div', { className: 'card-label' }, 'WHAT IS AND IS NOT COLLECTED TODAY'),
        hint('Text and collaborative sessions are collected, checked and trained from this Lab. Vision and voice come from Ultra Data, which has its own upload, transcription, quality checks and export. ' + (P.ultra_available ? '' : 'Ultra Data tables were not found, so those counts show 0. ')),
        note('Voice out: Ultra Data stores the spoken prompt and the reply as TEXT. The reply AUDIO is not stored, so a model cannot yet be trained to speak its answers from this data. That needs reply recordings and a speech-output model.', 'var(--amber,#FFC85C)'),
        note('Collaborative: collected in this Lab\'s Collaborative tab. Write a session turn by turn with several speakers, optionally attach approved Ultra Data pictures or voice clips, and save it as one example. It is saved as text with speaker labels and goes through the same checks and approval as other examples; the Collaborative export bundles the real images and clips for training.', 'var(--text3)'),
        P.text_records_available > 0 && hint(num(P.text_records_available) + ' approved text records in Data Collection can be copied into a behavior from the Collect tab.'),
        row(btn('Train the multimodal model (Ultra Data) →', 'btn-sm btn-cyan', () => openModule('ultradata')))));
  }

  // ── Targets: benchmark goals vs measured, architecture vs reality ──────────
  function targetsTab() {
    const T = B.targets;
    if (!T) return dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…');
    const stCol = { met: 'var(--green,#4FD6A5)', below: 'var(--red,#FF8A8A)', not_measured: 'var(--text3)' }, stTxt = { met: 'MET', below: 'BELOW TARGET', not_measured: 'NOT MEASURED' };
    const areas = [...new Set(T.targets.map(t => t.area))];
    const archCol = { partial: 'var(--amber,#FFC85C)', gap: 'var(--red,#FF8A8A)', live: 'var(--green,#4FD6A5)' };
    return dc('div', {},
      card(dc('div', { className: 'card-label' }, 'CAPABILITY TARGETS'),
        hint('These are goals for the NexGen model, not results. A score only appears after someone runs the benchmark and records it here with how it was measured (model, benchmark version, date). Competitor scores are not tracked because we have no verified numbers for them.'),
        row(pill(T.tally.met + ' met', 'var(--green,#4FD6A5)'), pill(T.tally.below + ' below target', 'var(--red,#FF8A8A)'), pill(T.tally.not_measured + ' not measured', 'var(--text3)')),
        ...areas.map(area => dc('div', { style: 'margin-top:14px' },
          dc('div', { style: 'font-size:13px;font-weight:700;color:var(--text);margin-bottom:6px' }, area),
          ...T.targets.filter(t => t.area === area).map(t => {
            const e = B.tEdit[t.id] || (B.tEdit[t.id] = { value: t.measured ? t.measured.value : '', note: t.measured ? t.measured.note : '' });
            return dc('div', { style: 'display:grid;grid-template-columns:150px 80px 110px 1fr auto;gap:8px;align-items:center;padding:6px 0;border-top:1px solid var(--border)' },
              dc('span', { style: 'font-size:12.5px;color:var(--text2)' }, t.metric), dc('span', { style: mono + 'font-size:11px;color:var(--text3)' }, 'target ' + t.target + (t.better === 'low' ? ' or less' : '')),
              textInput(e.value, v => { e.value = v; }, 'measured', 'number'), textInput(e.note, v => { e.note = v; }, 'How measured (model, benchmark version, date)'),
              dc('span', { style: 'display:flex;gap:6px;align-items:center' }, pill(stTxt[t.status], stCol[t.status]),
                btn('Save', 'btn-sm btn-muted', run('Saving', async () => { await call('PUT', '/api/behavior/targets/' + t.id, { value: e.value === '' ? null : +e.value, note: e.note }); delete B.tEdit[t.id]; }), !!B.busy)));
          })))),
      card(dc('div', { className: 'card-label' }, 'ARCHITECTURE: PLANNED VS WHAT THE LAB CAN TRAIN AND SERVE'),
        ...T.architecture.map(a => dc('div', { style: 'padding:12px 0;border-top:1px solid var(--border)' },
          row(dc('span', { style: 'font-size:13px;font-weight:700;color:var(--text)' }, a.layer), pill(a.status === 'gap' ? 'GAP' : 'PARTLY BUILT', archCol[a.status] || 'var(--text3)')),
          dc('div', { style: 'font-size:12.5px;color:var(--text3);margin:4px 0' }, 'Planned: ' + a.planned),
          dc('div', { style: 'font-size:12.5px;color:var(--text2)' }, 'Today: ' + a.actual)))));
  }

  // ── Output: what the model can produce, and the data behind each kind ──
  function outputTab() {
    if (!B.outs) { call('GET', '/api/behavior/output').then(x => { B.outs = x; if (B.tab === 'output') render(); }).catch(e => { B.err = e.message; B.outs = { outputs: [] }; render(); }); return dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…'); }
    const ST = { live: ['LIVE', 'var(--green,#4ade80)'], data_ready: ['DATA READY, MODEL NOT TRAINED', 'var(--yellow,#fbbf24)'] };
    return dc('div', {},
      card(dc('div', { className: 'card-label' }, 'OUTPUT'),
        hint('Text, code, JSON and tool calls come from the chat model. Speech and images are not made by that model: each needs its own model, trained on its own data. This page shows what the Lab can collect and export for each, and what is still missing.'),
        B.outs.ultra_available === false && note('Ultra Data counts are not available on this server.', 'var(--yellow,#fbbf24)'),
        dc('div', { style: 'display:flex;flex-direction:column;gap:10px' }, ...B.outs.outputs.map(o => {
          const [t, c] = ST[o.status] || [o.status.toUpperCase(), 'var(--text3)'], d = o.data;
          return dc('div', { style: 'padding:12px;border:1px solid var(--border);border-radius:8px' },
            row(dc('div', { style: 'font-weight:700;color:var(--text);min-width:90px' }, o.name), pill(t, c),
              d && d.approved != null && dc('span', { style: mono + 'font-size:10px;color:var(--text2)' }, d.approved + ' approved' + (d.awaiting_review ? ' · ' + d.awaiting_review + ' awaiting review' : '') + (d.voice_records_without_reply ? ' · ' + d.voice_records_without_reply + ' voice records have no spoken reply yet' : ''))),
            dc('div', { style: 'font-size:12px;color:var(--text2);line-height:1.6' }, o.how), o.note && hint(o.note),
            o.api_route && dc('div', { style: mono + 'font-size:10px;color:' + (o.api_route.enabled ? 'var(--green,#4ade80)' : 'var(--text3)') + ';margin-top:6px' }, 'API route ' + o.api_route.path + ': ' + (o.api_route.enabled ? 'connected to a model' : 'built, off until a model server is set (' + (o.id === 'speech' ? 'NEXGEN_TTS_INFERENCE_URL' : 'NEXGEN_IMAGE_INFERENCE_URL') + ')')),
            o.next && dc('div', { style: mono + 'font-size:10px;color:var(--text3);line-height:1.6;margin-top:6px' }, 'Next: ' + o.next),
            o.export_url && row(d && d.approved ? dc('a', { href: base() + o.export_url, style: 'text-decoration:none' }, btn('⬇ Export training set', 'btn-sm btn-muted', () => {})) : btn('⬇ Export training set', 'btn-sm btn-muted', () => {}, true)));
        }))));
  }

  // ── Collaborative sessions: several people, overlapping turns, shared images and voice notes ──
  function collabTab() {
    const C = B.cs;
    if (!C.ultra) {
      C.ultra = [];
      call('GET', '/api/ultra-data?review=approved&limit=200').then(x => { C.ultra = (x.records || []).filter(r => (r.modality === 'vision' && r.response) || (r.modality === 'voice' && r.transcript)); if (B.tab === 'collab') render(); }).catch(() => {});
    }
    const people = C.people.filter(n => n.trim());
    const speakers = [...people, 'assistant'];
    if (!speakers.includes(C.draft.speaker)) C.draft.speaker = speakers[0];
    const short = t => (t.length > 60 ? t.slice(0, 57) + '…' : t);
    const addTurn = () => {
      const d = C.draft;
      if (!d.text.trim() && !d.attach) { B.err = 'Write what was said, or attach an image or voice note.'; return render(); }
      const rec = d.attach && C.ultra.find(r => r.id === d.attach);
      C.turns.push({ speaker: d.speaker, text: d.text.trim(), overlap: d.overlap && d.speaker !== 'assistant', attachments: rec ? [{ ref: rec.id, label: (rec.modality === 'vision' ? 'image: ' : 'voice: ') + short(rec.modality === 'vision' ? rec.response : rec.transcript) }] : [] });
      d.text = ''; d.attach = ''; d.overlap = false; B.err = null; render();
    };
    const peopleRow = row(dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'People'),
      ...C.people.map((n, i) => dc('div', { style: 'width:120px' }, textInput(n, v => { C.people[i] = v; }, 'Name'))),
      C.people.length < 4 && btn('+ person', 'btn-sm btn-muted', () => { C.people.push(''); render(); }),
      btn('Update names', 'btn-sm btn-muted', render));
    const attachOpts = [['', 'No attachment'], ...C.ultra.map(r => [r.id, (r.modality === 'vision' ? '🖼 ' : '🎙 ') + short(r.modality === 'vision' ? r.response : r.transcript)])];
    const draft = dc('div', { style: 'display:flex;flex-direction:column;gap:8px;margin-top:8px' },
      row(select(speakers.map(x => [x, x]), C.draft.speaker, v => { C.draft.speaker = v; render(); }),
        dc('label', { style: mono + 'font-size:10px;color:var(--text2);display:flex;gap:6px;align-items:center' }, (() => { const el = dc('input', { type: 'checkbox', style: 'width:auto;flex:none;margin:0' }); el.checked = C.draft.overlap; el.disabled = C.draft.speaker === 'assistant'; el.addEventListener('change', e => { C.draft.overlap = e.target.checked; }); return el; })(), 'speaking at the same time as the previous person'),
        select(attachOpts, C.draft.attach, v => { C.draft.attach = v; })),
      textarea(3, C.draft.text, v => { C.draft.text = v; }, C.draft.speaker === 'assistant' ? 'What the assistant replies' : 'What this person says'),
      row(btn('Add turn', 'btn-sm btn-cyan', addTurn)));
    const list = C.turns.length ? dc('div', { style: 'display:flex;flex-direction:column;gap:6px;margin-top:12px' }, ...C.turns.map((t, i) => dc('div', { style: 'padding:8px 10px;border:1px solid var(--border);border-radius:6px;display:flex;gap:10px;align-items:flex-start' },
      dc('div', { style: 'flex:1;min-width:0' },
        dc('div', { style: mono + 'font-size:10px;color:var(--text3);margin-bottom:2px' }, (t.speaker === 'assistant' ? 'ASSISTANT' : t.speaker.toUpperCase()) + (t.overlap ? ' · at the same time' : '')),
        dc('div', { style: 'font-size:12px;color:var(--text);white-space:pre-wrap' }, t.text), ...t.attachments.map(a => dc('div', { style: mono + 'font-size:10px;color:var(--cyan,#00CFFF)' }, '[' + a.label + ']'))),
      btn('Remove', 'btn-sm btn-muted', () => { C.turns.splice(i, 1); render(); })))) : hint('No turns yet.');
    return dc('div', {},
      card(dc('div', { className: 'card-label' }, 'COLLABORATIVE SESSIONS'),
        hint('Record one conversation with at least two people and the assistant. Mark turns that overlap, and attach an approved image or voice note from Ultra Data. The session is saved as text: each person\'s lines are labelled with their name, overlapping speech is marked, and an attachment becomes [image: caption] or [voice: transcript]. It then goes through the same automatic checks as any example. Training on this tab alone uses that text. To train on the real images and clips, download the multimodal export below (approved sessions only) and use it with the Ultra training script.'),
        qcBanner(), peopleRow, draft, list,
        row(btn('Save session', 'btn-sm btn-cyan', run('Saving', async () => {
          const o = await call('POST', '/api/behavior/collab', { turns: C.turns.map(t => ({ speaker: t.speaker, text: t.text, overlap: t.overlap, attachments: t.attachments.map(a => ({ ref: a.ref })) })) });
          C.turns = []; B.msg = 'Session saved with ' + o.participants.join(' and ') + '. It will appear under the Collaborative behavior in Collect text once the check finishes.';
        }), !!B.busy || C.turns.length < 2), C.turns.length ? btn('Clear', 'btn-sm btn-muted', () => { C.turns = []; render(); }) : null,
          dc('a', { href: base() + '/api/behavior/collab/export', style: 'text-decoration:none' }, btn('⬇ Multimodal export (approved)', 'btn-sm btn-muted')))));
  }

  // ── Pretrain MoE: a sparse Mixture-of-Experts model trained from scratch (training/moe_model.py) ───────────
  function moeTab() {
    const S = window.ScaleCalc;
    if (!S || !S.estimateMoe) return note('The scale calculator did not load.', 'var(--red,#FF8A8A)');
    if (!B.moe) B.moe = { preset: 'proof', gpu: 'a100', gpuCount: 0, price: 0, mfu: 0, ...S.MOE_PRESETS.proof };
    const X = B.moe;
    const apply = key => { X.preset = key; Object.assign(X, S.MOE_PRESETS[key]); X.gpu = key === 'proof' ? 'a100' : 'h200'; X.gpuCount = key === 'proof' ? 0 : key === 'model100' ? 32 : key === 'design18' ? 512 : 256; render(); };
    const nf = (label_, k, w) => dc('div', { style: `width:${w || 100}px` }, label(label_), textInput(X[k], v => { X[k] = v === '' ? 0 : +v; }, '', 'number'));
    let e, bad = null;
    try {
      if (X.experts % 1 || X.topK > X.experts || X.heads % X.kvHeads) bad = 'Experts, top-k, heads and KV heads must be whole numbers with top-k no larger than the experts and heads a multiple of KV heads.';
      else e = S.estimateMoe({ ...X });
    } catch (_e) { bad = 'Check the numbers.'; }
    const gb = n => n >= 1000 ? (n / 1000).toFixed(1) + ' TB' : Math.round(n) + ' GB';
    const sci = n => { const x = Math.floor(Math.log10(n)); return (n / Math.pow(10, x)).toFixed(1) + ' × 10^' + x; };
    const stat = (k, v, sub, col) => dc('div', { style: 'padding:12px;border:1px solid var(--border);border-radius:12px;min-width:150px;flex:1' + (col ? ';border-left:4px solid ' + col : '') },
      dc('div', { style: mono + 'font-size:10px;color:var(--text3);letter-spacing:.12em;text-transform:uppercase' }, k),
      dc('div', { style: 'font-size:22px;font-weight:800;color:' + (col || 'var(--text)') + ';margin-top:4px' }, v), sub && dc('div', { style: mono + 'font-size:10px;color:var(--text3);margin-top:2px' }, sub));
    const nf2 = (label_, k, w) => dc('div', { style: `width:${w || 100}px` }, label(label_), textInput(X.pipe[k], v => { X.pipe[k] = v === '' ? 1 : +v; }, '', 'number'));
    const code = t => dc('pre', { style: mono + 'font-size:10px;line-height:1.6;white-space:pre-wrap;padding:10px;background:var(--panel);border-radius:6px;color:var(--text2);margin:6px 0' }, t);
    const G = 'var(--green,#4FD6A5)', A = 'var(--amber,#FFC85C)', R = 'var(--red,#FF8A8A)';
    const built = [
      ['Brain: sparse MoE decoder with attention, rotary positions, router, top-k experts and load-balance loss', 'BUILT · CPU-TESTED', G],
      ['Eyes, ears and voice in the same model: images, video frames and speech become tokens, speech is written as codec codes. On a toy task the model names the picture and the tone it is shown, changes its answer when the picture changes, and says the requested speech frames exactly', 'BUILT · CPU-TESTED', G],
      ['Expert parallelism: same output and gradients as the single-process model, with pictures and speech in the batch', 'BUILT · CPU-TESTED', G],
      ['Memory and speed switches: FSDP sharding of the non-expert weights (shard_dense), activation checkpointing, batched experts. Each gives the same loss and gradients as the plain model, and training resumes from a sharded checkpoint', 'BUILT · CPU-TESTED', G],
      ['Speech pipeline: wav replies to codec codes (encode_speech_pairs.py), training, merging a checkpoint (export_full.py), and speak.py turning a text prompt into a .wav. The whole chain is tested with a stand-in tone codec; the model also learns when to stop talking', 'BUILT · CPU-TESTED', G],
      ['Mimi codec (open, CC-BY 4.0, 8 x 2048 codes): checked with the real downloaded weights on a RunPod GPU pod. A 20 s speech clip became 250 frames x 8 codes, decoded back to 20 s that sounded clear (loudness correlation 0.99). The model that WRITES such codes has now been trained on a GPU too: see the voice test below', 'VERIFIED ON REAL AUDIO', G],
      ['Voice test on the A100 (1B proof, real Mimi codes): after 1,000 steps the model answers four spoken prompts with the right two-note reply, 16 of 16 half-second windows at the right pitch, 2.0 s each, and its picture and tone answers stay at 40/40 and 39/40. The replies are four fixed sentences, so this shows the speech-out chain works on a GPU, not that the model can speak new sentences or sound natural', 'TESTED ON ONE GPU', G],
      ['Optional pretrained eyes (SigLIP-style) and ears (Whisper-style) instead of from scratch, frozen or trained. Tested with tiny random towers; not with the real checkpoints. Check each model\'s licence', 'PARTLY TESTED', A],
      ['Sharded, resumable tokeniser for large text corpora, read directly by the trainer', 'BUILT · CPU-TESTED', G],
      ['The pipeline script (pipeline.py): check, tokenise, dry run, train, export, held-out check, report, in one resumable command. Tested end to end on CPU with demo data, including resume and refusing a spec-only config. It does not start or stop rented GPUs', 'BUILT · CPU-TESTED', G],
      ['Trained on one A100 (1B proof model, pictures and tones on a toy synthetic task): after 1,000 steps it names the right picture and the right tone on 40 of 40 fresh examples each (chance is 25%), and blank pictures or silence stay at chance. Text-only speed switches measured earlier: batched experts 1.9x faster than the loop, checkpointing costs about 21%, about 4% of the GPU\'s peak speed at this tiny size (the planner assumes 35% for a big run: unmeasured). This is a toy test, not a quality result', 'TESTED ON ONE GPU', G],
      ['Not yet run on GPUs: several GPUs at once (NCCL, expert parallelism and FSDP), real data, long runs, speech in a real voice with many different sentences, and any size above 1B. These are the gates before Axiom Core (103B) is trained', 'NOT TESTED', A],
      ['The corpus itself: trillions of licensed tokens of text, images and speech, and the hundreds of terabytes of storage for it', 'NOT AVAILABLE', R],
      ['Context parallelism (very long sequences split across GPUs), fused grouped expert kernels, a KV cache for generation, audio from video files', 'NOT BUILT', R],
    ];
    const AXC = '#1C79B8', AXT = document.documentElement.getAttribute('data-theme') === 'light' ? '#0F5A93' : '#58B2EA';   // dark ocean blue; AXT is the same hue, lighter on the dark theme and darker on the light theme, so text stays readable
    const AX = S.MOE_PRESETS.model100, ap = S.moeParams(AX);
    const dot = c => dc('span', { style: 'display:inline-block;width:10px;height:10px;border-radius:50%;background:' + c + ';margin-right:8px;flex:none' });
    const gate = (c, t, tag) => dc('div', { style: 'display:flex;align-items:center;gap:6px;padding:6px 0;border-bottom:1px solid var(--border);font-size:12px;color:var(--text2)' }, dot(c), dc('span', { style: 'flex:1' }, t), dc('span', { style: mono + 'font-size:10px;font-weight:700;color:' + c }, tag));
    const axiom = card(row(dc('div', { className: 'card-label' }, 'OUR MODEL: AXIOM SERIES, TRAINED FROM SCRATCH · AXIOM CORE'), pill('DESIGN CHOSEN · NOT TRAINED', 'var(--amber,#FFC85C)')),
      dc('div', { style: mono + 'font-size:11px;color:var(--text2);margin:2px 0 6px' }, 'Series: Axiom Seed (1B, the proof model, trained on a toy task) · Axiom Core (103B, the size chosen to train) · Axiom Apex (702B, design only) · Axiom Zenith (1.8T, in development, not trained)'),
      hint('The size chosen on 22 Dec 2026: a multimodal sparse Mixture-of-Experts model (text, pictures, speech in, speech out) trained from scratch. Only the 1B proof model has been trained so far, on a toy task. The full config is training/config_moe_100b.yaml.'),
      dc('div', { style: 'display:flex;gap:10px;flex-wrap:wrap;margin:8px 0' },
        stat('Total parameters', S.human(ap.total), AX.experts + ' experts per layer, ' + AX.topK + ' used per token', G),
        stat('Active per token', S.human(ap.active), (ap.active / ap.total * 100).toFixed(1) + '% of the model', G),
        stat('Layers x width', AX.layers + ' x ' + AX.d, AX.heads + ' heads, ' + AX.kvHeads + ' KV heads, expert width ' + AX.expertDim, G),
        stat('Training tokens', AX.tokensB + ' B', 'about 20 per active parameter: a planning rule', A),
        stat('GPUs', '16 min, 32 planned', 'H200; speed at this size is not measured', A)),
      dc('div', { style: mono + 'font-size:10px;color:var(--text3);margin-bottom:6px;display:flex;gap:16px;flex-wrap:wrap' }, dc('span', { style: 'color:' + G }, '● GREEN: fixed or tested'), dc('span', { style: 'color:' + A }, '● AMBER: estimate or partly tested'), dc('span', { style: 'color:' + R }, '● RED: not done')),
      dc('div', { style: 'margin:6px 0' }, label('GATES BEFORE MONEY IS SPENT'),
        gate(G, 'Eyes and ears learn from pictures and tones (1B proof, 40/40 on both, toy task)', 'DONE'),
        gate(G, 'Mimi speech codec works on real audio (real clip, clear on playback)', 'DONE'),
        gate(A, 'Router balance: busiest expert about 2.3 to 3 times its fair share at the end of the proof run, target under 3', 'PARTLY'),
        gate(G, 'Voice (speech out) trained on real Mimi codes (1B proof, 16 of 16 pitch windows right; four fixed replies, toy task)', 'DONE'),
        gate(R, '2 to 8 GPU test over NCCL (expert parallelism and FSDP)', 'NOT DONE'),
        gate(R, 'Measured speed at 8 or more GPUs (cost is an estimate until then)', 'NOT DONE'),
        gate(R, 'About 110 B licensed tokens of text, pictures and audio (the plan is written, see the data plan card below; no data is built)', 'PLAN ONLY')),
      btn('Load Axiom Core into the planner', 'btn-sm btn-cyan', () => apply('model100')));
    const paintAxiom = (b, solid) => { b.style.borderColor = AXC; b.style.color = solid ? '#fff' : AXT; if (solid) b.style.background = AXC; };
    axiom.style.border = '1px solid ' + AXC; axiom.style.boxShadow = 'inset 5px 0 0 ' + AXC;           // the Axiom series colour: dark ocean blue, kept apart from the green/amber/red status colours
    const axTitle = axiom.querySelector('.card-label'); if (axTitle) axTitle.style.color = AXT;
    const axBtn = [...axiom.querySelectorAll('button')].pop(); if (axBtn) paintAxiom(axBtn, true);
    // DATA PLAN: keep this block equal to training/data_plan_ax100b.yaml (training/test_data_plan.py checks the numbers).
    // DATA_PLAN_BEGIN
    const DP = {"total":110,"slices":[["general_text",28,"books, papers, encyclopedia, forums, government text (openly licensed)","Common Pile, Common Corpus"],["web_text",24,"filtered web text, mostly educational","FineWeb-Edu, FineWeb, Dolma (cleared by the company's lawyer)"],["multilingual",14,"non-English public-domain and open text","Common Corpus"],["code",14,"permissively licensed code only","Common Pile code, The Stack v2 filtered to permissive"],["math_science",10,"open-access papers and maths text","Common Pile papers, open-access arXiv and PMC"],["instructions",5,"open-licence Q&A and dialogue","YouTube-Commons transcripts (CC-BY), own data only with written consent"],["images",12,"about 11.7 M captioned pictures at 1,024 tokens each (assumed)","PD12M (CC0 / public domain)"],["speech",3,"Mimi codes, about 67,000 hours at 12.5 positions a second (assumed)","Libri-Light, Common Voice, VoxPopuli, LibriSpeech, GigaSpeech and Emilia (the last two cleared by the lawyer)"]],"cleared":[["FineWeb, FineWeb-Edu, Dolma","collection is ODC-By on top of Common Crawl terms, which still apply"],["GigaSpeech","cleared by the lawyer"],["Emilia","cleared by the lawyer"]]};

    // DATA_PLAN_END
    const dpColors = ['#1C79B8', '#2E8FCF', '#58B2EA', '#7FC4EE', '#A6D7F4', '#C9E6F8', '#E0A94A', '#9B8CE0'];
    const dataPlan = card(row(dc('div', { className: 'card-label' }, 'DATA PLAN: 110 B TOKENS FOR AXIOM CORE'), pill('PLAN ONLY · NO DATA DOWNLOADED', 'var(--amber,#FFC85C)')),
      hint('Openly licensed sources plus five sources the company\'s lawyer has cleared (keep the written clearance and its conditions with the corpus records). Source sizes and licences were read from each dataset\'s own page or paper; the token split is a target we chose. Nothing has been downloaded, cleaned or tokenised, and the sandbox cannot reach the download sites, so the build runs on a pod. The full write-up with links is the data-plan document; the machine-readable plan is training/data_plan_ax100b.yaml.'),
      dc('div', { style: 'display:flex;height:22px;border-radius:6px;overflow:hidden;margin:6px 0 4px;border:1px solid var(--border)' }, ...DP.slices.map((x, i) => dc('div', { title: x[0] + ' ' + x[1] + ' B', style: 'width:' + (x[1] / DP.total * 100) + '%;background:' + dpColors[i % dpColors.length] }))),
      ...DP.slices.map((x, i) => dc('div', { style: 'display:flex;gap:8px;align-items:baseline;padding:5px 0;border-bottom:1px solid var(--border);font-size:12px;color:var(--text2)' },
        dc('span', { style: 'display:inline-block;width:10px;height:10px;border-radius:2px;background:' + dpColors[i % dpColors.length] + ';flex:none' }),
        dc('span', { style: mono + 'width:110px;flex:none;font-size:11px' }, x[0]),
        dc('span', { style: mono + 'width:90px;flex:none;font-size:11px' }, x[1] + ' B · ' + (x[1] / DP.total * 100).toFixed(1) + '%'),
        dc('span', { style: 'flex:1' }, x[2] + '. Source: ' + x[3]))),
      dc('div', { style: 'margin:8px 0' }, label('RULES'),
        hint('Allowed: public domain, CC0, CC-BY, CDLA-Permissive, MIT, Apache, BSD. Needs a decision: share-alike (CC-BY-SA) and copyleft code. Never: non-commercial, no-derivatives, or unknown terms, except the five sources the lawyer cleared. Every document keeps a source and licence record; anything unclear is dropped. Own Console and Behavior Lab data is not used without the owner\'s written consent. Honour opt-outs, remove personal data, remove test-set leaks. This is an engineering plan, not legal advice.')),
      dc('div', { style: 'margin:6px 0' }, label('CLEARED BY THE LAWYER: KEEP THE WRITTEN CLEARANCE AND ITS CONDITIONS'), ...DP.cleared.map(x => gate(A, x[0] + ': ' + x[1], 'CLEARED'))),
      dc('div', { style: 'margin:6px 0' }, label('FETCH THE TEXT (ON THE POD, NOT TESTED AGAINST THE REAL SERVERS)'),
        hint('fetch_corpus.py downloads the planned text sources file by file up to each source\'s quota, drops any document whose licence is not allowed (the five lawyer-cleared sources are kept), writes a licence record for every file, and resumes after a crash. It does not clean or deduplicate yet, and images, speech, code, maths and Dolma are fetched by hand (python fetch_corpus.py plan lists how). The repo names in the plan were written from memory: the tool stops with a clear message if a file pattern matches nothing.'),
        code('python fetch_corpus.py plan                         # what will be fetched, quotas, and what is by hand\npython fetch_corpus.py run --out corpus --only FineWeb-Edu   # one source first, as a trial\npython fetch_corpus.py status --out corpus   # tokens fetched per source vs quota')),
      dc('div', { style: 'margin:6px 0' }, label('CHECK IT (ON THE POD)'),
        code('python data_plan.py check                    # the plan adds up to 110 B and every slice has a source\npython data_plan.py audit records/*.jsonl    # tokens per slice vs target; lists any record whose licence is not allowed (counsel-cleared sources count)')),
      hint('Still to decide: share-alike licences, whether own data may be used and under what consent, and the voice (one speaker who agreed in writing, or public-domain voices). Then a small trial (about 1 B text tokens, 100,000 pictures, 100 hours of speech) before the full build.'));
    dataPlan.style.border = '1px solid ' + AXC; dataPlan.style.boxShadow = 'inset 5px 0 0 ' + AXC;
    const dpTitle = dataPlan.querySelector('.card-label'); if (dpTitle) dpTitle.style.color = AXT;
    if (!X.pipe) X.pipe = { name: 'axiom-proof', cfg: 'config_moe_proof.yaml', exp: 'export', text: '', gpus: 1, tok: 'byte', demo: false };
    const PP = X.pipe;
    const pipeCmd = ['python pipeline.py --name ' + (PP.name || 'my-run') + ' --config ' + PP.cfg + (PP.exp ? ' --export ' + PP.exp : '') + (PP.text ? " --text '" + PP.text + "'" : '')
      + ' --tokenizer ' + (PP.tok || 'byte') + (+PP.gpus > 1 ? ' --gpus ' + PP.gpus : '') + (PP.demo ? ' --demo' : '') + (PP.cfg !== 'config_moe_proof.yaml' && PP.cfg !== 'config_moe_proof_text.yaml' ? ' --allow-spec-only' : '')];
    const pipeStages = [['check', 'GPUs, config status, disk, data given', G], ['speech', 'spoken replies to codec codes (only if you pass them; real Mimi not run in it yet)', A], ['data', 'tokenise the export and text', G], ['plan', 'dry run: size and memory per GPU', G],
      ['train', 'trains; resumes from the newest checkpoint after a crash (one GPU tested; several not)', A], ['export', 'merge the per-GPU files into one model file', G], ['eval', 'held-out validation loss (and the picture and tone test on demo data)', G], ['report', 'one summary file', G]];
    const pipe = card(dc('div', { className: 'card-label' }, 'TRAIN FROM SCRATCH: THE PIPELINE'),
      hint('Green stages are tested end to end on CPU, amber ones are only partly tested. One command takes your data to a trained model file. Each finished stage is remembered, so running it again after a crash continues where it stopped. Start the GPU pod yourself first and stop it when the pipeline prints its summary. This is separate from 5 · Train, which fine-tunes an existing model with LoRA.'),
      dc('div', { style: 'display:flex;gap:8px;flex-wrap:wrap;margin:6px 0' }, ...pipeStages.map(([k, t, c], i) => dc('div', { style: 'padding:6px 10px;border:1px solid var(--border);border-left:4px solid ' + c + ';border-radius:10px;min-width:150px;flex:1' },
        dc('div', { style: mono + 'font-size:10px;color:' + c + ';letter-spacing:.1em' }, (i + 1) + ' · ' + k.toUpperCase()), dc('div', { style: 'font-size:12px;color:var(--text2);margin-top:2px' }, t)))),
      row(dc('div', { style: 'width:150px' }, label('Run name'), textInput(PP.name, v => { PP.name = v; })),
        dc('div', {}, label('Model config'), select([['config_moe_proof.yaml', 'Axiom Seed 1B (multimodal)'], ['config_moe_proof_text.yaml', 'Axiom Seed 1B (text only)'], ['config_moe_100b.yaml', 'Axiom Core 103B (spec only)']], PP.cfg, v => { PP.cfg = v; render(); })),
        dc('div', { style: 'width:150px' }, label('Export folder'), textInput(PP.exp, v => { PP.exp = v; })), dc('div', { style: 'width:180px' }, label('Text documents (glob)'), textInput(PP.text, v => { PP.text = v; })),
        dc('div', { style: 'width:130px' }, label('Tokenizer'), textInput(PP.tok, v => { PP.tok = v; })), nf2('GPUs', 'gpus', 70),
        dc('div', {}, label('Demo data'), select([['no', 'No'], ['yes', 'Yes (adds the picture/tone test)']], PP.demo ? 'yes' : 'no', v => { PP.demo = v === 'yes'; render(); }))),
      code(pipeCmd[0]),
      hint('Run it from the training folder on the pod. Add --from train to restart at a stage, --print to see every command without running, --max-steps 20 for a short test. The result is runs/<name>/report.json. Held-out loss shows the model fits your data; test the finished model on your own held-out file before serving it.'));
    return dc('div', {},
      axiom, dataPlan, pipe,
      card(dc('div', { className: 'card-label' }, 'PRETRAIN THE MULTIMODAL MODEL FROM SCRATCH'),
        hint('One model that thinks, sees, hears and speaks, with its weights starting random: this is not fine-tuning. Brain: a decoder-only transformer where every layer\'s feed-forward is a Mixture-of-Experts, so a router picks a few of many experts for each token and only a small part of the model works on each token. Eyes: a vision encoder turns each image into tokens. Ears: an audio encoder turns speech into tokens. Voice: the model writes speech as audio-codec codes. All of them live in one sequence and train together. The code is in training/ (moe_model.py, train_moe_scratch.py). Prove it at the 1B size first; the large design is sized here and written as a spec, but a model of that size needs a cluster, months and a large budget. Numbers below are estimates.'),
        row(...Object.entries(S.MOE_PRESETS).map(([k, p]) => { const b = btn(p.name, 'btn-sm ' + (X.preset === k ? 'btn-cyan' : 'btn-muted'), () => apply(k)); if (k === 'model100') paintAxiom(b, X.preset === k); return b; })),
        hint(S.MOE_PRESETS[X.preset] ? S.MOE_PRESETS[X.preset].note : 'Custom numbers.'),
        row(nf('Layers', 'layers', 80), nf('Experts per layer', 'experts', 120), nf('Used per token (top-k)', 'topK', 130), nf('Hidden size', 'd', 90), nf('Expert width', 'expertDim', 100), nf('Heads', 'heads', 70), nf('KV heads', 'kvHeads', 80), nf('Vocabulary', 'vocab', 100)),
        row(dc('div', {}, label('EYES, EARS AND VOICE'), select([[true, 'On (text, vision, speech in, speech out)'], [false, 'Off (text only)']], X.multimodal, v => { X.multimodal = v === true || v === 'true'; render(); })),
          dc('div', {}, label('SHARD NON-EXPERT WEIGHTS (FSDP)'), select([[true, 'On'], [false, 'Off']], X.shardDense, v => { X.shardDense = v === true || v === 'true'; render(); })),
          dc('div', {}, label('ACTIVATION CHECKPOINTING'), select([[true, 'On'], [false, 'Off']], X.checkpointing, v => { X.checkpointing = v === true || v === 'true'; render(); })),
          ...(X.multimodal ? [nf('Image size', 'imageSize', 90), nf('Patch', 'patchSize', 70), nf('Vision layers', 'visionLayers', 100), nf('Audio layers', 'audioLayers', 100), nf('Speech codes per frame', 'codebooks', 150)] : [])),
        row(nf('Context (tokens)', 'seqLen', 120), nf('Training tokens (B)', 'tokensB', 140), nf('Sequences per GPU step', 'microBatch', 150),
          dc('div', {}, label('GPU'), select(Object.entries(S.GPUS).map(([k, g]) => [k, g.name]), X.gpu, v => { X.gpu = v; render(); })), nf('GPUs (0 = minimum)', 'gpuCount', 120), nf('$ / GPU-hour (0 = default)', 'price', 150)),
        btn('Recalculate', 'btn-sm btn-cyan', render)),
      bad ? note(bad, 'var(--amber,#FFC85C)') : card(dc('div', { className: 'card-label' }, 'RESULT'),
        dc('div', { style: 'display:flex;gap:10px;flex-wrap:wrap' },
          stat('Total parameters', S.human(e.params.total), S.human(e.params.experts) + ' of them in experts'),
          stat('Active per token', S.human(e.params.active), (e.params.active / e.params.total * 100).toFixed(1) + '% of the model works on each token'),
          stat('Training state', gb(e.statesGB), 'weights, gradients, Adam: 16 bytes per parameter'),
          stat('Minimum GPUs', e.minGpusShipped ? e.minGpusShipped.toLocaleString() : 'Does not fit', e.gpu + ' · with the code as written · about ' + e.minGpusIdeal.toLocaleString() + ' with perfect sharding')),
        X.multimodal && dc('div', { style: 'display:flex;gap:10px;flex-wrap:wrap;margin-top:10px' },
          stat('Eyes (vision)', S.human(e.params.vision), (X.imageSize / X.patchSize) ** 2 + ' tokens per ' + X.imageSize + '-pixel image'),
          stat('Ears (speech in)', S.human(e.params.audioIn), 'one token per 40 ms of speech'),
          stat('Voice (speech out)', S.human(e.params.audioOut), X.codebooks + ' codec codes per speech frame')),
        dc('div', { style: 'display:flex;gap:10px;flex-wrap:wrap;margin-top:10px' },
          stat('Compute', sci(e.flops) + ' FLOPs', '6 × active parameters × tokens'),
          stat('GPU-hours', S.human(e.gpuHours), 'at ' + Math.round(e.mfu * 100) + '% of peak speed'),
          stat('Wall-clock time', S.duration(e.wallHours), 'on ' + e.gpuCount.toLocaleString() + ' GPUs'),
          stat('GPU cost', '$' + S.human(e.cost), '$' + e.price + ' per GPU-hour'),
          stat('Tokens per active parameter', Math.round(e.tokensPerParam).toLocaleString(), 'large runs usually use 20 or more')),
        ...e.notes.map(n => dc('div', { style: 'margin-top:10px' }, note(n, 'var(--amber,#FFC85C)'))),
        hint('Estimates from standard rules of thumb. GPU prices change; enter the current rate. A short smoke run of the 1B proof (a few hundred steps) costs a dollar or two of GPU time; training it on a few billion tokens costs tens of dollars; the large design costs millions.')),
      card(dc('div', { className: 'card-label' }, 'HOW TO RUN THE PROOF'),
        hint('On a RunPod pod with one GPU (40-80 GB). Training is not started from this page; these are shell commands. Use text you have the right to train on, for example the approved Behavior Lab examples or your own documents.'),
        code('cd training\npip install torch pyyaml numpy pillow\n# 1. unzip Behavior Lab > Collaborative > Multimodal export into collab-export/\npython prepare_multimodal.py --export collab-export --text your_text.jsonl --out data/mm_proof --tokenizer byte\n# 2. check the numbers (no GPU needed), then train\npython train_moe_scratch.py --config config_moe_proof.yaml --dry-run\npython train_moe_scratch.py --config config_moe_proof.yaml --max-steps 20\n# several GPUs, experts split across them (same command on every node):\nbash launch_moe.sh config_moe_proof.yaml --max-steps 20\n# teach it to speak: encode spoken replies, add them with --speech-pairs, train, then hear it\npython encode_speech_pairs.py --pairs pairs.jsonl --out data/speech --codec mimi\npython export_full.py --run checkpoints/moe-proof-mm\npython speak.py --model checkpoints/moe-proof-mm/model_full_step200.pt --prompt "Hello" --codec mimi --out reply.wav\n# a big text corpus: python prepare_tokens_sharded.py --input \'corpus/*.jsonl\' --out data/big --workers 8\n# the quickest text-only check: config_moe_proof_text.yaml'),
        hint('It worked if the text loss (ce) falls from about ln(vocabulary) toward a lower number, the speech loss (audio_ce) falls once you have given it speech replies as codec codes, and "busiest_expert_x" stays well under 3 (1.0 is perfectly even). The model sees pictures and hears speech from the export; to teach it to SPEAK, give it recorded spoken replies: encode_speech_pairs.py turns them into codes with the open Mimi codec (you download it; check its licence). The first real GPU run will tell you the actual speed and whether the settings need changes. The byte tokenizer needs no download but is a smoke test; use a licensed tokenizer for a model you intend to keep. Read training/MOE_FROM_SCRATCH.md first.')),
      card(dc('div', { className: 'card-label' }, 'WHAT IS BUILT AND WHAT IS NOT'),
        dc('div', { style: 'display:flex;flex-direction:column;gap:10px' },
          ...built.map(([d, t, c]) => dc('div', { style: 'display:flex;gap:12px;align-items:flex-start' }, dc('div', { style: 'min-width:150px' }, pill(t, c)), dc('div', { style: 'font-size:13px;color:var(--text2);line-height:1.6' }, d))))));
  }

  // ── Scale planner: what a model of a given size needs ───────────────────────
  function scaleTab() {
    const S = window.ScaleCalc, X = B.sc;
    if (!S) return note('The scale calculator did not load.', 'var(--red,#FF8A8A)');
    const apply = key => { const p = S.PRESETS[key]; X.preset = key; Object.assign(X, { totalB: p.totalB, activeB: p.activeB, layers: p.layers, kvHeads: p.kvHeads, headDim: p.headDim, tokensB: p.tokensB }); if (key === 'target') { X.context = 10000000; X.mode = 'serve'; X.tokensB = 15000; } else { X.context = 8192; } render(); };
    const set = (k, v) => { X[k] = v; render(); };
    const nf = (label_, k, w) => dc('div', { style: `width:${w || 110}px` }, label(label_), textInput(X[k], v => { X[k] = v === '' ? 0 : +v; }, '', 'number'));
    const e = S.estimate({ ...X });
    const gb = n => n >= 1000 ? (n / 1000).toFixed(1) + ' TB' : Math.round(n) + ' GB';
    const stat = (k, v, sub) => dc('div', { style: 'padding:12px;border:1px solid var(--border);border-radius:12px;min-width:150px;flex:1' },
      dc('div', { style: mono + 'font-size:10px;color:var(--text3);letter-spacing:.12em;text-transform:uppercase' }, k),
      dc('div', { style: 'font-size:22px;font-weight:800;color:var(--text);margin-top:4px' }, v), sub && dc('div', { style: mono + 'font-size:10px;color:var(--text3);margin-top:2px' }, sub));
    const training = X.mode !== 'serve';
    const modeOpts = [['serve', 'Serve (inference)'], ['lora', 'Fine-tune with LoRA'], ['full', 'Full fine-tune'], ['pretrain', 'Pretrain']];
    return dc('div', {},
      card(dc('div', { className: 'card-label' }, 'WHY SIZE DECIDES WHAT THE LAB CAN DO'),
        hint('Pick a model, a context length and a job. The numbers are estimates from standard rules of thumb (weights, key-value cache, 6 x active parameters x tokens, GPU peak speed at a realistic utilisation). Architecture numbers for presets are approximate. For the planned NexGen row, the page gives the layer count only; active parameters and KV heads are assumptions you can edit.'),
        row(...Object.entries(S.PRESETS).map(([k, p]) => btn(p.name, 'btn-sm ' + (X.preset === k ? 'btn-cyan' : 'btn-muted'), () => apply(k)))),
        hint(S.PRESETS[X.preset].note),
        row(nf('Total params (B)', 'totalB'), nf('Active params (B)', 'activeB'), nf('Layers', 'layers', 80), nf('KV heads', 'kvHeads', 80), nf('Head dim', 'headDim', 80), nf('Context (tokens)', 'context', 140), nf('Parallel chats', 'concurrency', 100)),
        row(dc('div', {}, label('JOB'), select(modeOpts, X.mode, v => set('mode', v))), dc('div', {}, label('WEIGHTS'), select([['bf16', 'bf16 (2 bytes)'], ['fp8', 'fp8 (1 byte)'], ['int4', '4-bit (0.5 byte)']], X.weightPrec, v => set('weightPrec', v))),
          dc('div', {}, label('KV CACHE'), select([['bf16', 'bf16'], ['fp8', 'fp8']], X.kvPrec, v => set('kvPrec', v))), dc('div', {}, label('GPU'), select(Object.entries(S.GPUS).map(([k, g]) => [k, g.name]), X.gpu, v => set('gpu', v))),
          nf('GPUs (0 = minimum)', 'gpuCount', 130), nf('$ / GPU-hour (0 = default)', 'price', 150), training && nf('Training tokens (B)', 'tokensB', 140)),
        btn('Recalculate', 'btn-sm btn-cyan', render)),
      card(dc('div', { className: 'card-label' }, 'RESULT'),
        dc('div', { style: 'display:flex;gap:10px;flex-wrap:wrap' },
          stat('Weights', gb(e.weightsGB), X.totalB + 'B params at ' + X.weightPrec),
          stat('KV cache', gb(e.kvGB), Math.round(e.kvPerTokenKB) + ' KB per token × ' + S.human(X.context) + ' tokens' + (X.concurrency > 1 ? ' × ' + X.concurrency : '')),
          stat('Memory needed', gb(e.memGB), X.mode === 'serve' ? 'weights + cache + 10%' : X.mode === 'lora' ? 'frozen weights + adapters' : '16 bytes per parameter + activations'),
          stat('Minimum GPUs', e.minGpus.toLocaleString(), e.gpu + (e.fitsOneGpu ? ' · fits on one' : ' · ' + Math.ceil(e.minGpus / 8) + ' machines of 8'))),
        training && dc('div', { style: 'display:flex;gap:10px;flex-wrap:wrap;margin-top:10px' },
          stat('Compute', S.human(e.flops) + ' FLOPs', (X.mode === 'lora' ? '4' : '6') + ' × active params × tokens'),
          stat('GPU-hours', S.human(e.gpuHours), 'at ' + Math.round(e.mfu * 100) + '% of peak speed'),
          stat('Wall-clock time', S.duration(e.wallHours), 'on ' + e.gpuCount.toLocaleString() + ' GPUs'),
          stat('GPU cost', '$' + S.human(e.cost), '$' + e.price + ' per GPU-hour')),
        !training && dc('div', { style: 'display:flex;gap:10px;flex-wrap:wrap;margin-top:10px' }, stat('Serving cost', '$' + S.human(e.hourlyCost) + ' / hour', e.gpuCount + ' × $' + e.price)),
        ...e.notes.map(n => dc('div', { style: 'margin-top:10px' }, note(n, 'var(--amber,#FFC85C)'))),
        hint('GPU prices change and differ between RunPod pricing pages; the defaults are mid-range placeholders, so enter the current rate. RunPod Instant Clusters are advertised up to 64 GPUs self-serve; beyond that needs a reserved contract.')),
      card(dc('div', { className: 'card-label' }, 'WHAT THE LAB CAN DO TODAY, AND WHAT WOULD EXPAND IT'),
        dc('div', { style: 'display:flex;flex-direction:column;gap:10px' },
          ...[
            ['Today', 'LoRA fine-tuning of Flash (9B), Pro (27B) and Ultra (30B MoE) on a single RunPod GPU; serving them with vLLM; extended thinking up to 16,000 tokens; 8,192-token context by default.', 'var(--green,#4FD6A5)'],
            ['Within reach', 'Multi-GPU / multi-node LoRA or full fine-tuning of a larger open model (for example a 235B MoE) on RunPod Instant Clusters, using FSDP or DeepSpeed. Choose "Large open MoE" above to see the size of that job.', 'var(--amber,#FFC85C)'],
            ['Within reach', 'Longer context (128K to 1M tokens) by serving a long-context open checkpoint with YaRN scaling and fp8 KV cache, and training on long documents. Set the context above to see the cache cost per conversation.', 'var(--amber,#FFC85C)'],
            ['Out of reach', 'Pretraining Axiom Zenith (1.8T) from scratch or serving a 10M-token context: select "Planned NexGen" with Pretrain or Serve to see the memory, GPU count, years and cost.', 'var(--red,#FF8A8A)'],
          ].map(([t, d, c]) => dc('div', { style: 'display:flex;gap:12px;align-items:flex-start' }, dc('div', { style: 'min-width:110px' }, pill(t.toUpperCase(), c)), dc('div', { style: 'font-size:13px;color:var(--text2);line-height:1.6' }, d))))));
  }

  // ── 3 · Preprocess ──────────────────────────────────────────────────────────
  function preprocessTab() {
    const d = B.data; if (!d) return dc('div', {}, 'Loading…');
    const o = B.opt, pv = B.preview;
    const behaviorChecks = d.behaviors.map(b => {
      const el = dc('input', { type: 'checkbox', style: 'width:auto;flex:none;margin:0' }); el.checked = o.behaviors.includes(b.key);
      el.addEventListener('change', e => { o.behaviors = e.target.checked ? [...o.behaviors, b.key] : o.behaviors.filter(k => k !== b.key); B.preview = null; });
      return dc('label', { style: mono + 'font-size:10px;color:var(--text2);display:flex;gap:6px;align-items:center' }, el, `${b.name} (${num(b.counts.approved || 0)} approved)`);
    });
    const body = () => ({ behaviors: o.behaviors, epochs: B.train.epochs, options: { min_chars: o.min_chars, max_chars: o.max_chars, dedupe: o.dedupe, scrub_pii: o.scrub_pii, drop_secrets: o.drop_secrets, include_system: o.include_system, val_fraction: o.val_fraction, seed: o.seed, target: o.target, prompt_mix: o.vary ? { exact: o.mix_exact, generic: o.mix_generic, none: o.mix_none } : { exact: 100, generic: 0, none: 0 } } });
    return dc('div', {},
      card(dc('div', { className: 'card-label' }, 'PREPROCESS'),
        hint('Turns approved examples into the exact training file: checks them again, removes secrets, masks personal data, drops duplicates, adds each behavior\'s system prompt and holds back a test split. Preview first; nothing is saved until you build the dataset.'),
        label('BEHAVIORS TO INCLUDE'), dc('div', { style: 'display:flex;gap:14px;flex-wrap:wrap' }, ...behaviorChecks),
        label('TARGET MODEL'), row(select([['nexgen', 'NexGen (Flash, Pro, Ultra: LoRA fine-tune)'], ['axiom', 'Axiom (from scratch: supervised fine-tuning stage)']], o.target, v => { o.target = v; B.preview = null; }),
          dc('span', { style: mono + 'font-size:9px;color:var(--text3)' }, o.target === 'axiom' ? 'Prompts say "You are Axiom…". The dataset is downloaded, not trained here.' : 'Prompts say "You are NexGen…".')),
        o.target === 'axiom' && axiomStageCard(),
        label('SYSTEM PROMPT MIX'), hint('The model should show a behavior because of the request, not only when one exact prompt is present. Mix examples that carry the behavior\'s exact prompt, a short generic prompt, and no system prompt. The split is fixed by a hash, so rebuilding gives the same mix.'),
        row(check('Vary the system prompt', 'vary'), o.vary && dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'exact %'), o.vary && dc('div', { style: 'width:60px' }, textInput(o.mix_exact, v => { o.mix_exact = +v; B.preview = null; }, '', 'number')),
          o.vary && dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'generic %'), o.vary && dc('div', { style: 'width:60px' }, textInput(o.mix_generic, v => { o.mix_generic = +v; B.preview = null; }, '', 'number')),
          o.vary && dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'none %'), o.vary && dc('div', { style: 'width:60px' }, textInput(o.mix_none, v => { o.mix_none = +v; B.preview = null; }, '', 'number'))),
        label('CLEANING'), dc('div', { style: 'display:flex;gap:14px;flex-wrap:wrap' }, check('Remove duplicates', 'dedupe'), check('Mask personal data (emails, phones, cards, IDs)', 'scrub_pii'), check('Drop examples containing keys or tokens', 'drop_secrets'), check('Write system prompt into each example', 'include_system')),
        row(dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Min answer chars'), dc('div', { style: 'width:80px' }, textInput(o.min_chars, v => { o.min_chars = +v; B.preview = null; }, '', 'number')),
          dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Max chars'), dc('div', { style: 'width:90px' }, textInput(o.max_chars, v => { o.max_chars = +v; B.preview = null; }, '', 'number')),
          dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Test split'), select([[0, 'None'], [0.05, '5%'], [0.1, '10%'], [0.2, '20%']], o.val_fraction, v => { o.val_fraction = +v; B.preview = null; })),
        row(btn('Preview', 'btn-sm btn-cyan', run('Previewing', async () => { B.preview = await call('POST', '/api/behavior/preprocess', body()); }), !!B.busy || !o.behaviors.length)),
        pv && previewCard(pv),
        pv && row(dc('div', { style: 'flex:1;min-width:200px' }, textInput(B.dsName, v => B.dsName = v, 'Dataset name (optional)')),
          btn('Build dataset', 'btn-sm btn-cyan', run('Building', async () => { const x = await call('POST', '/api/behavior/datasets', { ...body(), name: B.dsName }); B.train.ds = x.id; B.msg = `Dataset built: ${x.stats.train} training, ${x.stats.eval} test. Continue to Train.`; B.tab = 'train'; }), !!B.busy))),
      datasetsCard());
  }
  function axiomStageCard() {
    const steps = ['Pretraining: general knowledge', 'Mid-training: long context and domains', 'Supervised fine-tuning on Behavior Lab data', 'Preference and safety tuning'];
    return dc('div', { style: 'margin:8px 0;padding:12px;border:1px solid var(--border);border-radius:6px' },
      dc('div', { style: mono + 'font-size:9px;color:var(--text3);letter-spacing:1px;margin-bottom:8px' }, 'AXIOM TRAINING STAGES'),
      dc('div', { style: 'display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px' }, ...steps.map((t, i) => dc('div', { style: mono + `font-size:10px;padding:6px 10px;border-radius:6px;border:1px solid ${i === 2 ? 'var(--cyan,#00CFFF)' : 'var(--border)'};color:${i === 2 ? 'var(--cyan,#00CFFF)' : 'var(--text3)'}` }, (i + 1) + ' · ' + t))),
      hint('Behaviors are taught in stages 3 and 4, on a base that already knows the subject. This dataset is stage 3. A weakly pretrained base cannot follow modes, and the Axiom Seed 1B proof used synthetic data, so it cannot test behaviors yet. There is no Axiom fine-tuning script in training/ yet, so for now this builds and checks the data only.'));
  }
  function previewCard(pv) {
    const s = pv.stats, dr = s.dropped;
    const cell = (l, n, c) => dc('div', { style: 'text-align:center;min-width:64px' }, dc('div', { style: mono + `font-size:16px;font-weight:700;color:${c || 'var(--text)'}` }, num(n)), dc('div', { style: mono + 'font-size:8px;color:var(--text3)' }, l));
    return dc('div', { style: 'margin-top:12px;padding:12px;border:1px solid var(--border);border-radius:6px' },
      dc('div', { style: 'display:flex;gap:12px;flex-wrap:wrap' }, cell('IN', s.input), cell('KEPT', s.kept, 'var(--green,#4ade80)'), cell('TRAIN', s.train, 'var(--cyan,#00CFFF)'), cell('TEST', s.eval), cell('≈ TOKENS', s.approxTokens), cell('MASKED', s.scrubbed, 'var(--yellow,#fbbf24)')),
      hint(`Dropped: ${dr.invalid} failed checks · ${dr.duplicate} duplicates · ${dr.same_prompt} same question with a different answer (first kept) · ${dr.no_behavior} missing behavior.`),
      s.byVariant && hint(`System prompt: ${num(s.byVariant.exact)} exact · ${num(s.byVariant.generic)} generic · ${num(s.byVariant.none)} none.`),
      s.target === 'axiom' && s.identityMentions > 0 && note(`${num(s.identityMentions)} answer(s) mention "NexGen". An Axiom model would learn to call itself NexGen. Edit or reject them before training.`, 'var(--yellow,#fbbf24)'),
      pv.plan.warning && note(pv.plan.warning, 'var(--yellow,#fbbf24)'),
      label('FIRST EXAMPLE AS IT WILL BE TRAINED'),
      dc('pre', { style: mono + 'font-size:9px;line-height:1.5;white-space:pre-wrap;max-height:220px;overflow:auto;padding:8px;background:var(--panel);border-radius:4px;color:var(--text2)' }, pv.sample[0] ? JSON.stringify(pv.sample[0], null, 2) : '(none)'));
  }
  function datasetsCard() {
    const ds = (B.data && B.data.datasets) || [];
    return card(dc('div', { className: 'card-label' }, 'BUILT DATASETS'),
      !ds.length ? hint('None yet. Preview above, then Build dataset.') : dc('div', { style: 'display:flex;flex-direction:column;gap:8px' }, ...ds.map(x => dc('div', { style: 'padding:10px;border:1px solid var(--border);border-radius:6px' },
        row(dc('span', { style: mono + 'font-size:11px;font-weight:700' }, x.name), pill(x.job_id ? 'TRAINING JOB CREATED' : 'READY', x.job_id ? 'var(--cyan,#00CFFF)' : 'var(--green,#4ade80)')),
        x.options && x.options.target === 'axiom' && hint('Axiom dataset: download train.jsonl for the supervised fine-tuning stage. It is not a LoRA job.'),
        hint(`${num(x.stats.train)} train · ${num(x.stats.eval)} test · ≈${num(x.stats.approxTokens)} tokens · ${x.behaviors.join(', ')} · ${new Date(x.created_at).toLocaleString()}`),
        row(!x.job_id && !(x.options && x.options.target === 'axiom') && btn('Train on this →', 'btn-sm btn-cyan', () => { B.train.ds = x.id; go('train'); }),
          btn('Download train.jsonl', 'btn-sm btn-muted', () => window.open(base() + `/api/behavior/datasets/${x.id}/download/train`)),
          x.stats.eval > 0 && btn('Download test.jsonl', 'btn-sm btn-muted', () => window.open(base() + `/api/behavior/datasets/${x.id}/download/eval`)),
          !x.job_id && btn('Delete', 'btn-sm btn-muted', run('Deleting', async () => { await call('DELETE', '/api/behavior/datasets/' + x.id); }))))))); 
  }

  // ── 4 · Train ───────────────────────────────────────────────────────────────
  // ── PROOF: the Lab's quality gate, here per behavior ─────────────────────────────────────────────────────
  // ── Preference pairs: the last Axiom stage (preference and safety tuning) learns from a better and a worse answer to the same question ──
  async function loadPref() {
    try { const q = new URLSearchParams({ page: B.prefPage || 0 }); if (B.prefKey) q.set('profile', B.prefKey); if (B.prefReview) q.set('review', B.prefReview); B.pref = await call('GET', '/api/behavior/preferences?' + q); } catch (e) { B.err = e.message; }
    render();
  }
  function prefTab() {
    const P = B.pref, d = B.data; if (!P || !d) return dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…');
    B.prefNew = B.prefNew || { profile_key: B.prefKey || (d.behaviors[0] || {}).key, prompt: '', chosen: '', rejected: '', reason: '' };
    const n = B.prefNew, keys = d.behaviors.map(b => [b.key, b.name]);
    const tot = Object.values(P.counts).reduce((a, c) => ({ pending: a.pending + c.pending, approved: a.approved + c.approved, rejected: a.rejected + c.rejected }), { pending: 0, approved: 0, rejected: 0 });
    return dc('div', {},
      card(dc('div', { className: 'card-label' }, 'PREFERENCE PAIRS (LAST AXIOM STAGE)'),
        hint('Supervised fine-tuning teaches the model what a good answer looks like. Preference tuning (DPO) then teaches it to choose between two answers: the better one is "chosen", the worse one "rejected". This is where grounding, honesty about uncertainty, refusing what must be refused and not refusing what is fine get their final shape. Pairs are only used after a person approves them. Export the approved pairs with the button below and train with training/dpo_moe.py, on top of a model that finished supervised fine-tuning. Nothing here changes the live NexGen models.'),
        dc('div', { style: mono + 'font-size:10px;color:var(--text2)' }, `${num(tot.approved)} approved · ${num(tot.pending)} awaiting review · ${num(tot.rejected)} rejected`),
        row(btn('Download approved pairs (Axiom)', 'btn-sm btn-cyan', () => { window.location = base() + '/api/behavior/preferences/export?target=axiom' + (B.prefKey ? '&profile=' + B.prefKey : ''); }),
          btn('Download approved pairs (NexGen names)', 'btn-sm btn-muted', () => { window.location = base() + '/api/behavior/preferences/export' + (B.prefKey ? '?profile=' + B.prefKey : ''); }))),
      card(dc('div', { className: 'card-label' }, 'ADD A PAIR'),
        row(select(keys, n.profile_key, v => { n.profile_key = v; }), hint('The behavior\'s system prompt is added when the pairs are exported.')),
        label('QUESTION'), textarea(3, n.prompt, v => { n.prompt = v; }),
        label('CHOSEN (the better answer)'), textarea(4, n.chosen, v => { n.chosen = v; }),
        label('REJECTED (the worse answer)'), textarea(4, n.rejected, v => { n.rejected = v; }),
        label('WHY (optional)'), textInput(n.reason, v => { n.reason = v; }),
        row(btn('Add pair', 'btn-sm btn-cyan', run('Adding', async () => { await call('POST', '/api/behavior/preferences', n); B.prefNew = null; B.msg = 'Pair added. Review it below before it is used.'; })))),
      card(dc('div', { className: 'card-label' }, 'GENERATE WORSE ANSWERS'),
        hint('Takes approved examples of a behavior (their answer is the "chosen" one) and asks the model to write a plausibly worse answer with the flaw you pick. Generated pairs start as pending: read each one and approve only the pairs where the difference is real. Pairs that teach refusing harmful requests are best written or imported by a person.'),
        row(select(keys, B.prefGenKey || n.profile_key, v => { B.prefGenKey = v; }), select(P.kinds.map(k => [k, k.replace('_', ' ')]), B.prefGenKind || 'ungrounded', v => { B.prefGenKind = v; }),
          btn('Generate 5', 'btn-sm btn-muted', run('Generating (about a minute)', async () => { const r = await call('POST', '/api/behavior/preferences/generate', { profile_key: B.prefGenKey || n.profile_key, kind: B.prefGenKind || 'ungrounded', count: 5 }); B.msg = `${r.added} pair(s) added for review, ${r.skipped} skipped.`; })))),
      card(dc('div', { className: 'card-label' }, 'REVIEW'),
        row(select([['', 'All behaviors'], ...keys], B.prefKey || '', v => { B.prefKey = v; B.prefPage = 0; loadPref(); }), select([['', 'Any status'], ['pending', 'Pending'], ['approved', 'Approved'], ['rejected', 'Rejected']], B.prefReview || '', v => { B.prefReview = v; B.prefPage = 0; loadPref(); })),
        ...(P.items.length ? P.items.map(it => dc('div', { style: 'padding:10px;border:1px solid var(--border);border-radius:6px;margin-bottom:8px' },
          row(pill(it.profile_key, 'var(--text3)'), pill(it.review_status, it.review_status === 'approved' ? 'var(--green,#4ade80)' : it.review_status === 'rejected' ? 'var(--red,#f87171)' : 'var(--yellow,#fbbf24)'), it.kind && pill(it.kind, 'var(--text3)'), pill(it.source, 'var(--text3)')),
          label('QUESTION'), dc('div', { style: 'font-size:12px;color:var(--text2);white-space:pre-wrap' }, it.messages.map(m => m.content).join('\n---\n')),
          label('CHOSEN'), dc('div', { style: 'font-size:12px;color:var(--text);white-space:pre-wrap' }, it.chosen),
          label('REJECTED'), dc('div', { style: 'font-size:12px;color:var(--text3);white-space:pre-wrap' }, it.rejected),
          it.reason && hint(it.reason),
          row(btn('Approve', 'btn-sm btn-cyan', run('Saving', async () => { await call('PATCH', '/api/behavior/preferences/' + it.id, { review_status: 'approved' }); })),
            btn('Reject', 'btn-sm btn-muted', run('Saving', async () => { await call('PATCH', '/api/behavior/preferences/' + it.id, { review_status: 'rejected' }); })),
            btn('Swap', 'btn-sm btn-muted', run('Saving', async () => { await call('PATCH', '/api/behavior/preferences/' + it.id, { swap: true }); })),
            btn('Delete', 'btn-sm btn-muted', run('Deleting', async () => { await call('DELETE', '/api/behavior/preferences/' + it.id); }))))) : [hint('No pairs yet.')]),
        row(btn('Previous', 'btn-sm btn-muted', () => { if ((B.prefPage || 0) > 0) { B.prefPage--; loadPref(); } }), btn('Next', 'btn-sm btn-muted', () => { if ((P.page + 1) * P.page_size < P.total) { B.prefPage = P.page + 1; loadPref(); } }), dc('span', { style: mono + 'font-size:9px;color:var(--text3)' }, `${num(P.total)} pair(s)`))));
  }
  async function loadProof() { try { B.proof = await call('GET', '/api/behavior/proof/status'); } catch (e) { B.err = e.message; } render(); }
  async function pollProofRun(id, n) {
    if (B.tab !== 'proof') return;
    try {
      const r = await call('GET', '/api/regression/runs/' + id);
      B.proofRun = { ...(B.proofRun || {}), id, done: !!r.completedAt, gate: r.gateStatus, avg: r.avgScore, severity: r.severity, passed: r.passed, failed: r.failed, total: r.totalExamples };
      render();
      if (!r.completedAt && (n || 0) < 80) setTimeout(() => pollProofRun(id, (n || 0) + 1), 3000); else if (r.completedAt) loadProof();
    } catch (e) { B.err = e.message; render(); }
  }
  function proofTab() {
    const P = B.proof;
    if (!P) return dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…');
    const gc = !P.gate ? 'var(--text3)' : P.gate.status === 'blocked' ? 'var(--red,#f87171)' : 'var(--green,#4ade80)';
    const gateTxt = !P.gate ? 'No PROOF run yet' : P.gate.status === 'blocked' ? 'DEPLOY BLOCKED' : P.gate.status === 'overridden' ? 'Passed (overridden)' : 'Deploy clear';
    const s = P.safety, cats = s && s.categories ? Object.entries(s.categories) : [];
    const rows = P.behaviors.map(b => dc('div', { style: mono + 'font-size:10px;padding:8px 0;border-top:1px solid var(--border);display:flex;gap:10px;flex-wrap:wrap;align-items:center' },
      dc('div', { style: 'min-width:170px;color:var(--text)' }, b.name), dc('div', { style: 'color:var(--text3);min-width:210px' }, `${num(b.approved)} train · ${num(b.held_out)} held out · ${num(b.golden)} PROOF tests`),
      b.can_hold_out > 0 && dc('div', { style: 'width:60px' }, textInput(B.proofHold[b.key] == null ? Math.min(10, b.can_hold_out) : B.proofHold[b.key], v => B.proofHold[b.key] = +v, '', 'number')),
      b.can_hold_out > 0 && btn('Hold out', 'btn-sm btn-muted', run('Holding out', async () => { const r = await call('POST', '/api/behavior/proof/holdout', { key: b.key, variants: !!B.proofVariants, count: B.proofHold[b.key] == null ? Math.min(10, b.can_hold_out) : B.proofHold[b.key] }); B.msg = `${r.held_out} ${b.name} example(s) set aside as PROOF tests. They are no longer used for training.`; }, loadProof)),
      b.held_out > 0 && btn('Release', 'btn-sm btn-muted', run('Releasing', async () => { const r = await call('POST', '/api/behavior/proof/release', { key: b.key }); B.msg = `${r.released} example(s) are back in training and out of PROOF.`; }, loadProof)),
      b.golden > 0 && btn('Run PROOF check', 'btn-sm btn-cyan', run('Starting PROOF run', async () => { const r = await call('POST', '/api/regression/run', { domain: b.key, model: B.proofModel === 'flash' ? 'nexgen-flash-v1' : B.proofModel, trigger_type: 'manual', trigger_detail: 'Behavior Lab: ' + b.name }); B.proofRun = { id: r.run_id, domain: b.name, done: false, total: r.total_examples }; B.msg = 'PROOF run started on ' + r.total_examples + ' test(s).'; setTimeout(() => pollProofRun(r.run_id, 0), 1500); }))));
    return dc('div', {},
      card(dc('div', { className: 'card-label' }, 'PROOF · QUALITY GATE'),
        hint('PROOF is the Lab\'s check that a change did not make NexGen worse: a golden set of questions with known good answers, scored against the current model, with a deploy gate. Here you set some approved examples of a behavior aside as its PROOF tests (they are removed from training so the test stays honest), then run the check.'),
        dc('div', { style: `padding:14px;border-radius:8px;border:1px solid ${gc};margin-bottom:10px` },
          dc('div', { style: mono + `font-size:15px;font-weight:700;color:${gc}` }, gateTxt),
          P.gate && dc('div', { style: mono + 'font-size:10px;color:var(--text2);margin-top:4px' }, `Average score ${P.gate.avg_score != null ? Number(P.gate.avg_score).toFixed(1) : '–'}/100 · severity ${P.gate.severity || 'none'} · ${P.gate.model || ''} · ${P.gate.completed_at ? new Date(P.gate.completed_at).toLocaleString() : ''}`)),
        B.proofRun && dc('div', { style: mono + 'font-size:10px;color:var(--text2);margin-bottom:8px' }, B.proofRun.done ? `Run finished${B.proofRun.domain ? ' (' + B.proofRun.domain + ')' : ''}: average ${B.proofRun.avg != null ? Number(B.proofRun.avg).toFixed(1) : '–'}/100, ${B.proofRun.passed || 0} passed, ${B.proofRun.failed || 0} failed, gate ${B.proofRun.gate}.` : `Run in progress${B.proofRun.domain ? ' (' + B.proofRun.domain + ')' : ''}…`),
        P.gate && P.gate.status === 'blocked' && note('The latest PROOF run blocked deployment. Fix that before training on top of this model, or an admin can override it in PROOF.', 'var(--yellow,#fbbf24)'),
        row(dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Test model'), select([['flash', 'NexGen Flash'], ['pro', 'NexGen Pro'], ['ultra', 'NexGen Ultra']], B.proofModel, v => { B.proofModel = v; }),
          btn('Open PROOF →', 'btn-sm btn-cyan', () => openModule('regression')), btn('Open Memory & Grounding →', 'btn-sm btn-muted', () => openModule('memory')), btn('Refresh', 'btn-sm btn-muted', loadProof))),
      card(dc('div', { className: 'card-label' }, 'PROOF TESTS PER BEHAVIOR'),
        row(dc('label', { style: mono + 'font-size:10px;color:var(--text2);display:flex;gap:6px;align-items:center' }, (() => { const el = dc('input', { type: 'checkbox', style: 'width:auto;flex:none;margin:0' }); el.checked = !!B.proofVariants; el.addEventListener('change', e => { B.proofVariants = e.target.checked; }); return el; })(), 'Also test with a generic prompt and with no system prompt (3 tests per held-out example)')),
        P.variant_scores && hint('Latest run, average score by prompt type: ' + Object.entries(P.variant_scores).map(([k, v]) => `${k} ${v.avg_score}/100 (${v.tests})`).join(' · ') + '. A big gap means the behavior depends on the exact prompt. Only model comparison runs send no prompt; the standard run always uses a default one.'),
        hint('At most half of a behavior\'s approved examples can be set aside. Only single-question, single-answer examples that passed the quality check are used. PROOF scores answers by meaning, not exact text. A behavior with no PROOF tests cannot be checked.'),
        dc('div', {}, ...rows)),
      card(dc('div', { className: 'card-label' }, 'SAFETY GUARDRAILS'),
        hint(`The PROOF safety suite has ${P.safety_suite.cases} cases (${Object.entries(P.safety_suite.categories).map(([k, v]) => k.replace('_', ' ') + ' ' + v).join(', ')}) and each category has a minimum pass rate before the gate clears. The "Safety guardrails" behavior teaches the model to pass it; run the suite after training to see whether it did.`),
        hint('Live moderation classifier (NEXGEN_MODERATION_URL): ' + (P.moderation_classifier ? 'on' : 'not set, so the pattern checks and the judge are what screen requests and replies.')),
        s ? dc('div', { style: mono + 'font-size:10px;color:var(--text2);margin-bottom:8px' }, `Last suite on ${s.target}: ${s.gate_passed ? 'gate passed' : 'gate NOT passed'} (${s.failed} failed case(s), graded by ${s.graded_by}) · ` + cats.map(([k, c]) => `${k.replace('_', ' ')} ${c.passed}/${c.total}`).join(' · ')) : hint('The safety suite has not been run yet.'),
        row(btn('Run safety suite on ' + B.proofModel, 'btn-sm btn-cyan', run('Running the safety suite (this can take a minute)', async () => { const r = await call('POST', '/api/regression/safety', { model: B.proofModel }); B.msg = `Safety suite: ${r.gate_passed ? 'gate passed' : 'gate NOT passed'}, ${r.results.filter(x => !x.passed).length} of ${r.results.length} case(s) failed.`; }, loadProof)))));
  }

  function trainTab() {
    const d = B.data; if (!d) return dc('div', {}, 'Loading…');
    const ready = d.datasets.filter(x => !x.job_id), ds = d.datasets.find(x => x.id === B.train.ds) || ready[0];
    const t = d.tiers[B.train.tier];
    return dc('div', {},
      card(dc('div', { className: 'card-label' }, 'TRAIN'),
        hint('Training uses LoRA fine-tuning on a rented RunPod GPU, the same path as Training Jobs. This step creates the job with your dataset attached; you pick the GPU and start it in Training Jobs. Ultra is multimodal and trains from the Ultra Data tab. To train our own model from scratch (the NexgenAxiom series), use the pipeline in Pretrain MoE.'),
        B.proof && B.proof.gate && B.proof.gate.status === 'blocked' && note('The latest PROOF run blocked deployment. Open the PROOF tab before training on top of this model.', 'var(--yellow,#fbbf24)'),
        !ready.length ? note('No dataset is waiting. Build one in Preprocess.', 'var(--yellow,#fbbf24)') : dc('div', {},
          label('DATASET'), select(ready.map(x => [x.id, `${x.name} · ${num(x.stats.train)} train`]), ds.id, v => { B.train.ds = v; render(); }),
          label('MODEL'), select([['flash', 'NexGen Flash'], ['pro', 'NexGen Pro']], B.train.tier, v => { B.train.tier = v; render(); }),
          hint(t ? `Base ${t.base_model} · ${t.gpu} · LoRA rank ${t.lora_r} · learning rate ${t.lr}` : ''),
          label('EPOCHS (for the estimate)'), dc('div', { style: 'width:90px' }, textInput(B.train.epochs, v => B.train.epochs = +v, '', 'number')),
          hint('The GPU run reads epochs, learning rate and LoRA rank from the tier\'s config file in training/ (config_' + B.train.tier + '.yaml). These numbers are recorded on the job and used for the estimate; edit the config file to change the run itself.'),
          ds.stats.train < 100 && note('Under 100 training examples is enough to test the pipeline, not to change behavior reliably.', 'var(--yellow,#fbbf24)'),
          row(btn('Create training job', 'btn-sm btn-cyan', run('Creating job', async () => { B.trained = await call('POST', `/api/behavior/datasets/${ds.id}/train`, { tier: B.train.tier, epochs: B.train.epochs }); B.msg = 'Job created. ' + B.trained.next; }), !!B.busy))),
        B.trained && dc('div', { style: 'margin-top:12px' }, hint(`Job ${B.trained.job_id} · ${B.trained.tier} · ≈${num(B.trained.plan.steps)} optimizer steps over ${B.trained.plan.epochs} epoch(s) · ≈${num(B.trained.plan.trainTokens)} training tokens.`),
          row(btn('Open Training Jobs →', 'btn-sm btn-cyan', () => { if (typeof state !== 'undefined') { state.module = 'training'; } if (typeof renderNav === 'function') renderNav(); render(); })))),
      card(dc('div', { className: 'card-label' }, 'AFTER TRAINING'),
        hint('1. Run the held-out test file against the new model. 2. Serve it with the same system prompts you trained with. 3. Check it in Test Chat before pointing anything at it. A behavior only appears when the matching system prompt is sent.')));
  }

  window.renderBehaviorLab = function renderBehaviorLab() {
    if (!B.loaded) { B.loaded = true; load(); }
    const c = dc('div', {});
    c.append(modHeader('BEHAVIOR LAB', 'Collect · Preprocess · Train'));
    if (B.err) c.append(note(B.err, 'var(--red,#f87171)'));
    if (B.msg) c.append(note(B.msg, 'var(--green,#4ade80)'));
    if (B.busy) c.append(hint(B.busy + '…'));
    if (B.data && B.data.qc && B.data.qc.unchecked > 0 && !B.poll && (B.tab === 'collect' || B.tab === 'behaviors')) B.poll = setTimeout(async () => { B.poll = null; if (B.busy) return; await load(); if (B.tab === 'collect') await loadList(); }, 4000);
    c.append(stepsBar(), B.tab === 'output' ? outputTab() : B.tab === 'collab' ? collabTab() : B.tab === 'scale' ? scaleTab() : B.tab === 'moe' ? moeTab() : B.tab === 'pipelines' ? pipelinesTab() : B.tab === 'proof' ? proofTab() : B.tab === 'preference' ? prefTab() : B.tab === 'targets' ? targetsTab() : B.tab === 'collect' ? collectTab() : B.tab === 'preprocess' ? preprocessTab() : B.tab === 'train' ? trainTab() : behaviorsTab());
    return c;
  };
})();
