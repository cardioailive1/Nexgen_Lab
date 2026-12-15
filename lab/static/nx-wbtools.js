/* Workbench > Evaluations and Fine-Tune.
 * Evaluations: run the prompt-test suite (plus pasted cases) against one or more NexGen models and compare pass rate,
 * latency and tokens. Fine-Tune: the pipeline from dataset to deployed model, with the state of each step.
 * Needs globals from console.html: _wbItems, getNexGenKey, getSupabaseAccessToken, getActiveOrg, getBackendUrl, nxText, ex, toast, wbSection, nxApi. */
(function () {
  'use strict';
  var MODELS = [['flash', 'nexgen-flash-v1', 'NexGen Flash'], ['pro', 'nexgen-pro-v1', 'NexGen Pro'], ['ultra', 'nexgen-ultra-v1', 'NexGen Ultra']];
  var RANK = { flash: 1, pro: 2, ultra: 3 };

  // One chat call. Never throws: returns { ok, status, text, ms, tok, error, code }.
  window.nxWbCall = async function (model, prompt, system, maxTokens, deployment) {
    var t0 = Date.now(), key = getNexGenKey(), hdrs = { 'Content-Type': 'application/json' };
    try {
      if (key) hdrs.Authorization = 'Bearer ' + key;
      else {
        var tok = await getSupabaseAccessToken(), org = getActiveOrg();
        if (!tok || !org) return { ok: false, status: 0, error: 'Sign in and select an organization (or connect an API key) first.', ms: 0, tok: 0 };
        hdrs.Authorization = 'Bearer ' + tok; hdrs['x-nexgen-org'] = org.id;
      }
      var resp = await fetch(getBackendUrl() + '/v1/console/chat/completions', { method: 'POST', headers: hdrs,
        body: JSON.stringify(deployment ? { deployment: deployment, max_tokens: maxTokens || 1024, messages: [{ role: 'user', content: prompt }] } : { model: model, max_tokens: maxTokens || 1024, system: system || 'You are NexGen by Corverxis Technologies.', messages: [{ role: 'user', content: prompt }] }) });
      var d = await resp.json().catch(function () { return {}; });
      var text = nxText(d), ms = Date.now() - t0;
      var tokens = (d.usage && (d.usage.output_tokens || d.usage.completion_tokens)) || Math.round(text.length / 4);
      if (!resp.ok) return { ok: false, status: resp.status, error: (d && d.error && (d.error.message || d.error)) || ('Request failed (HTTP ' + resp.status + ')'), code: d && d.code, ms: ms, tok: 0 };
      if (!text) return { ok: false, status: resp.status, error: 'The model returned an empty reply.', ms: ms, tok: tokens };
      return { ok: true, status: resp.status, text: text, ms: ms, tok: tokens };
    } catch (e) { return { ok: false, status: 0, error: 'Could not reach the server: ' + e.message, ms: Date.now() - t0, tok: 0 }; }
  };

  // Asks a model whether a reply meets the expectation. Returns { pass, reason } or { error }.
  window.nxWbJudge = async function (model, expected, reply) {
    var r = await nxWbCall(model,
      'Expectation: ' + expected + '\n\nResponse to grade:\n' + String(reply).slice(0, 6000),
      'You grade AI answers against an expectation. Reply with JSON only, no other text: {"pass": true or false, "reason": "one short sentence"}', 200);
    if (!r.ok) return { error: r.error };
    var m = /\{[\s\S]*\}/.exec(r.text);
    try { var j = JSON.parse(m ? m[0] : r.text); return { pass: j.pass === true, reason: String(j.reason || '').slice(0, 300) }; }
    catch (e) { return { error: 'The grader did not return a verdict.' }; }
  };

  function planRank() { var o = getActiveOrg(); var p = o && o.plan; return p === 'free' || p === 'flash' || !p ? 1 : p === 'pro' ? 2 : 3; }
  function modelAllowed(tier) { return RANK[tier] <= planRank() && (tier !== 'ultra' || (typeof NX_ULTRA_LIVE !== 'undefined' && NX_ULTRA_LIVE)); }
  window.nxWbModelAllowed = modelAllowed;
  function go(key, id) { var b = document.getElementById(id); if (b) wbSection(key, b); }
  window.wbGo = function (key) { go(key, { tests: 'wbBtnTests', evals: 'wbBtnEvals', finetune: 'wbBtnFT', train: 'wbBtnTrain', models: 'wbBtnModels', endpoints: 'wbBtnEndpoints' }[key]); };

  // ───────────────────── Evaluations ─────────────────────
  var EV = { extra: '', picked: { flash: true }, agents: {}, judge: true, running: false, progress: '', results: null, err: '' };
  var INP = 'background:var(--bg,#06101F);color:var(--text,#D0E8FF);border:1px solid var(--b,#1B3050);border-radius:6px;padding:8px 10px;font-size:12px;width:100%;box-sizing:border-box;font-family:inherit';
  function cases() {
    var out = (_wbItems || []).map(function (i) { return { title: i.title, prompt: i.prompt, expected: i.expected || '' }; });
    String(EV.extra || '').split('\n').forEach(function (ln, n) {
      ln = ln.trim(); if (!ln) return;
      var parts = ln.split('|||'); out.push({ title: 'Pasted case ' + (n + 1), prompt: parts[0].trim(), expected: (parts[1] || '').trim() });
    });
    return out.filter(function (c) { return c.prompt; });
  }
  function liveAgents() {
    var out = [];
    (window._deployments || []).forEach(function (d) {
      if (d.status !== 'active') return;
      var a = (window._agents || []).filter(function (x) { return x.id === d.agent_id; })[0];
      out.push(['agent:' + d.slug, 'agent:' + d.slug, (a ? a.name : d.slug) + ' (agent)', d.slug]);
    });
    return out;
  }
  function targets() {
    return MODELS.filter(function (m) { return EV.picked[m[0]] && modelAllowed(m[0]); }).concat(liveAgents().filter(function (g) { return EV.agents[g[3]]; }));
  }
  function evRender() {
    var el = document.getElementById('evRoot'); if (!el) return;
    var cs = cases(), picked = targets();
    var calls = cs.length * picked.length * (EV.judge ? 2 : 1);
    var h = '<div class="ng-card"><div class="ng-card-body">' +
      '<div style="font-size:12px;color:var(--dim);margin-bottom:10px">Runs every test in your Prompt Tests suite (' + (_wbItems || []).length + ') against each model you pick, so you can compare them side by side. Add more cases below, one per line as <code>prompt ||| what a good answer contains</code>.</div>' +
      '<textarea id="evExtra" rows="4" style="' + INP + ';margin-bottom:10px" placeholder="Summarise this contract clause: ... ||| Mentions the 30-day notice period" oninput="EVX.extra=this.value;evSummary()">' + ex(EV.extra) + '</textarea>' +
      '<div style="display:flex;gap:16px;flex-wrap:wrap;align-items:center;margin-bottom:10px;font-size:12px;color:var(--text)">' +
        MODELS.map(function (m) { var ok = modelAllowed(m[0]); return '<label style="' + (ok ? '' : 'opacity:.45') + '"><input type="checkbox" ' + (EV.picked[m[0]] && ok ? 'checked ' : '') + (ok ? '' : 'disabled ') + 'onchange="EVX.picked.' + m[0] + '=this.checked;evSummary()"/> ' + m[2] + (ok ? '' : (m[0] === 'ultra' ? ' (coming soon)' : ' (upgrade)')) + '</label>'; }).join('') +
        '<label style="margin-left:auto"><input type="checkbox" ' + (EV.judge ? 'checked ' : '') + 'onchange="EVX.judge=this.checked;evSummary()"/> Grade answers with AI (needs an expected answer)</label></div>' +
      (liveAgents().length ? '<div style="display:flex;gap:16px;flex-wrap:wrap;margin-bottom:10px;font-size:12px;color:var(--text)"><span style="color:var(--dim)">Your agents:</span>' + liveAgents().map(function (g) { return '<label><input type="checkbox" ' + (EV.agents[g[3]] ? 'checked ' : '') + 'onchange="EVX.agents[\'' + g[3] + '\']=this.checked;evSummary()"/> ' + ex(g[2]) + '</label>'; }).join('') + '</div>' : '') +
      '<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap"><button class="ng-btn ng-btn-primary" id="evRun" ' + (EV.running ? 'disabled' : '') + ' onclick="evRun()">&#9654; Run evaluation</button>' +
      '<span id="evSummary" style="font-size:11px;color:var(--dim)">' + cs.length + ' cases &times; ' + picked.length + ' model' + (picked.length === 1 ? '' : 's') + ' = about ' + calls + ' requests, counted against your usage</span>' +
      '<span style="font-size:12px;color:var(--accent,#00CFFF)">' + ex(EV.progress) + '</span></div>' +
      (EV.err ? '<div style="color:#F87171;font-size:12px;margin-top:10px">' + ex(EV.err) + '</div>' : '') + '</div></div>';
    if (EV.results) h += evResults();
    else h += '<div style="border:1px dashed var(--b,#1B3050);border-radius:8px;padding:22px;color:var(--dim);font-size:13px">No results yet. Choose the models to compare and run the evaluation.</div>';
    el.innerHTML = h;
  }
  window.evSummary = function () {
    var cs = cases(), picked = targets();
    var s = document.getElementById('evSummary');
    if (s) s.innerHTML = cs.length + ' cases &times; ' + picked.length + ' model' + (picked.length === 1 ? '' : 's') + ' = about ' + cs.length * picked.length * (EV.judge ? 2 : 1) + ' requests, counted against your usage';
  };
  function evResults() {
    var R = EV.results, best = 0;
    R.models.forEach(function (m) { if (m.rate > best) best = m.rate; });
    var h = '<div class="ng-card"><div class="ng-card-body"><table style="width:100%;border-collapse:collapse;font-size:12px;color:var(--text)"><thead><tr style="color:var(--dim);text-align:left"><th style="padding:6px">Model</th><th>Passed</th><th>Avg latency</th><th>Avg tokens</th><th>Errors</th></tr></thead><tbody>' +
      R.models.map(function (m) {
        return '<tr style="border-top:1px solid var(--b,#1B3050)"><td style="padding:8px 6px"><b>' + ex(m.name) + '</b>' + (m.rate === best && R.models.length > 1 && best > 0 ? ' <span style="color:#22D3A5;font-size:10px">BEST</span>' : '') + '</td>' +
          '<td>' + m.pass + '/' + m.total + ' (' + Math.round(m.rate * 100) + '%)</td><td>' + m.avgMs + ' ms</td><td>' + m.avgTok + '</td><td style="color:' + (m.errors ? '#F87171' : 'inherit') + '">' + m.errors + '</td></tr>';
      }).join('') + '</tbody></table>' +
      '<div style="margin-top:10px"><button class="ng-btn" onclick="evCsv()">Download CSV</button></div></div></div>';
    h += R.cases.map(function (c) {
      return '<details class="ng-card" style="padding:10px 14px"><summary style="cursor:pointer;font-size:13px;color:var(--text)">' + ex(c.title) + ' ' + R.models.map(function (m) { var r = c.byModel[m.id]; return '<span style="font-size:10px;margin-left:6px;color:' + (r.error ? '#F87171' : r.pass === false ? '#F87171' : '#22D3A5') + '">' + ex(m.name.replace('NexGen ', '')) + ' ' + (r.error ? 'error' : r.pass === false ? 'fail' : r.pass === true ? 'pass' : 'ok') + '</span>'; }).join('') + '</summary>' +
        '<div style="font-size:12px;color:var(--dim);margin:8px 0">Prompt: ' + ex(c.prompt) + (c.expected ? '<br>Expected: ' + ex(c.expected) : '') + '</div>' +
        R.models.map(function (m) { var r = c.byModel[m.id]; return '<div style="margin:8px 0"><b style="font-size:11px;color:var(--accent,#00CFFF)">' + ex(m.name) + '</b> <span style="font-size:10px;color:var(--dim)">' + r.ms + ' ms &middot; ' + r.tok + ' tokens</span>' +
          '<div style="white-space:pre-wrap;font-size:12px;background:rgba(255,255,255,.03);border-radius:6px;padding:8px;margin-top:4px;color:var(--text)">' + ex(r.error ? 'Error: ' + r.error : r.text) + '</div>' + (r.reason ? '<div style="font-size:11px;color:var(--dim);margin-top:3px">Grader: ' + ex(r.reason) + '</div>' : '') + '</div>'; }).join('') + '</details>';
    }).join('');
    return h;
  }
  window.EVX = EV;
  window.evRun = async function () {
    var cs = cases(), picked = targets();
    EV.err = '';
    if (!cs.length) { EV.err = 'Add at least one test case first.'; evRender(); return; }
    if (!picked.length) { EV.err = 'Pick at least one model or agent.'; evRender(); return; }
    EV.running = true; EV.results = null; var done = 0, total = cs.length * picked.length;
    var out = { models: picked.map(function (m) { return { id: m[1], name: m[2], pass: 0, total: 0, ms: 0, tok: 0, ok: 0, errors: 0 }; }), cases: cs.map(function (c) { return { title: c.title, prompt: c.prompt, expected: c.expected, byModel: {} }; }) };
    var judgeModel = (MODELS.filter(function (m) { return modelAllowed(m[0]); })[0] || MODELS[0])[1], stop = false;
    for (var mi = 0; mi < picked.length && !stop; mi++) {
      for (var ci = 0; ci < cs.length && !stop; ci++) {
        EV.progress = 'Running ' + (++done) + ' of ' + total + '…'; var pb = document.getElementById('evRun'); if (pb) pb.disabled = true;
        var st = document.querySelector('#evRoot span[style*="accent"]'); if (st) st.textContent = EV.progress;
        var M = out.models[mi], c = cs[ci], r = await nxWbCall(M.id, c.prompt, null, null, picked[mi][3]), rec = { text: r.text || '', ms: r.ms, tok: r.tok };
        M.total++;
        if (!r.ok) {
          rec.error = r.error; M.errors++;
          if (r.status === 403 || r.status === 429 || r.status === 402 || r.status === 0) { EV.err = r.error + (r.status === 429 ? ' Stopped to save your usage; run again later.' : ''); stop = true; }
        } else {
          M.ok++; M.ms += r.ms; M.tok += r.tok;
          if (EV.judge && c.expected) { var j = await nxWbJudge(judgeModel, c.expected, r.text); if (j.error) rec.reason = j.error; else { rec.pass = j.pass; rec.reason = j.reason; } }
          else rec.pass = undefined;
          if (rec.pass === true || (rec.pass === undefined)) M.pass++;
        }
        out.cases[ci].byModel[M.id] = rec;
      }
    }
    out.models.forEach(function (m) { m.rate = m.total ? m.pass / m.total : 0; m.avgMs = m.ok ? Math.round(m.ms / m.ok) : 0; m.avgTok = m.ok ? Math.round(m.tok / m.ok) : 0; });
    out.cases.forEach(function (c) { out.models.forEach(function (m) { if (!c.byModel[m.id]) c.byModel[m.id] = { text: '', ms: 0, tok: 0, error: 'Not run' }; }); });
    EV.results = out; EV.running = false; EV.progress = ''; evRender();
    if (!EV.err) toast('Evaluation complete', 'ok');
  };
  window.evCsv = function () {
    var R = EV.results; if (!R) return;
    var q = function (s) { return '"' + String(s == null ? '' : s).replace(/"/g, '""') + '"'; }, rows = [['case', 'model', 'prompt', 'expected', 'result', 'latency_ms', 'tokens', 'answer', 'grader_reason'].map(q).join(',')];
    R.cases.forEach(function (c) { R.models.forEach(function (m) { var r = c.byModel[m.id]; rows.push([c.title, m.name, c.prompt, c.expected, r.error ? 'error' : r.pass === false ? 'fail' : r.pass === true ? 'pass' : 'ok', r.ms, r.tok, r.error || r.text, r.reason || ''].map(q).join(',')); }); });
    var url = URL.createObjectURL(new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' })), a = document.createElement('a');
    a.href = url; a.download = 'nexgen-evaluation.csv'; document.body.appendChild(a); a.click(); a.remove(); setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  };
  window.wbEvalsInit = function () {
    var o = getActiveOrg(); if (!modelAllowed('flash')) EV.picked.flash = false;
    if (!Object.keys(EV.picked).some(function (k) { return EV.picked[k] && modelAllowed(k); })) EV.picked = { flash: true };
    evRender();
    if (window.loadAgentsAndDeployments) loadAgentsAndDeployments().then(evRender).catch(function () {});
  };

  // ───────────────────── Fine-Tune ─────────────────────
  var FT = { datasets: [], jobs: [], models: [], eps: [], err: '', loaded: false, busy: '' };
  async function ftLoad() {
    var org = getActiveOrg(); if (!org) { FT.err = 'Select an organization first.'; ftRender(); return; }
    FT.err = '';
    async function get(p) { try { return await nxApi('GET', p); } catch (e) { return null; } }
    var r = await Promise.all([get('/datasets'), get('/training-jobs'), get('/models'), get('/model-endpoints')]);
    FT.datasets = r[0] || []; FT.jobs = r[1] || []; FT.models = r[2] || []; FT.eps = r[3] || []; FT.loaded = true; ftRender();
  }
  function step(n, title, state, body, btns) {
    return '<div class="ng-card"><div class="ng-card-body" style="display:flex;gap:14px;align-items:center;flex-wrap:wrap"><div style="width:30px;height:30px;border-radius:50%;background:' + (state === 'done' ? '#22D3A5' : 'rgba(0,207,255,.15)') + ';color:' + (state === 'done' ? '#04110C' : 'var(--accent,#00CFFF)') + ';display:flex;align-items:center;justify-content:center;font-weight:700">' + (state === 'done' ? '&#10003;' : n) + '</div>' +
      '<div style="flex:1;min-width:220px"><div style="font-weight:600;color:var(--text)">' + title + '</div><div style="font-size:12px;color:var(--dim);margin-top:2px">' + body + '</div></div><div style="display:flex;gap:8px;flex-wrap:wrap">' + btns + '</div></div></div>';
  }
  function ftRender() {
    var el = document.getElementById('ftRoot'); if (!el) return;
    if (FT.err) { el.innerHTML = '<div style="color:#F87171;font-size:13px">' + ex(FT.err) + '</div>'; return; }
    if (!FT.loaded) { el.innerHTML = '<div style="color:var(--dim);font-size:13px">Loading…</div>'; return; }
    var done = FT.jobs.filter(function (j) { return j.status === 'completed' && j.checkpoint_uri; }), running = FT.jobs.filter(function (j) { return j.status === 'running' || j.status === 'provisioning' || j.status === 'queued'; });
    var versions = 0; FT.models.forEach(function (m) { versions += (m.versions || []).length; });
    var live = FT.eps.filter(function (e) { return e.status === 'running'; });
    var locked = (getActiveOrg() || {}).plan === 'free' || !(getActiveOrg() || {}).plan;
    var h = (locked ? '<div style="border:1px solid #F59E0B;border-radius:8px;padding:12px 14px;margin-bottom:12px;font-size:13px;color:var(--text);max-width:760px">Fine-tuning needs a paid plan. You can prepare a dataset on Free, but training starts at Pro. <a href="#" style="color:var(--accent,#00CFFF)" onclick="nxGoPlans();return false">See plans</a></div>' : '') +
      '<div style="font-size:13px;color:var(--dim);margin-bottom:12px;max-width:760px">Fine-tuning teaches a model your own data. Follow the steps below: prepare a dataset, train, compare the result against the base model, register it and deploy it to an endpoint.</div>' +
      step(1, 'Prepare a dataset', FT.datasets.length ? 'done' : '', FT.datasets.length ? FT.datasets.length + ' dataset' + (FT.datasets.length === 1 ? '' : 's') + ' uploaded.' : 'Upload a JSONL or CSV file of example prompts and answers.', '<button class="ng-btn ng-btn-primary" onclick="ftUpload()">' + (FT.datasets.length ? 'Add dataset' : 'Upload dataset') + '</button>') +
      step(2, 'Train', done.length ? 'done' : '', running.length ? running.length + ' job' + (running.length === 1 ? '' : 's') + ' running.' : done.length ? done.length + ' finished job' + (done.length === 1 ? '' : 's') + '.' : 'Pick a base model and your dataset, then start a GPU training job.', '<button class="ng-btn ng-btn-primary" onclick="' + (locked ? 'nxGoPlans()' : 'ftNewJob()') + '">' + (locked ? 'Upgrade to train' : 'New training job') + '</button><button class="ng-btn" onclick="wbGo(\'train\')">All jobs</button>') +
      step(3, 'Evaluate', '', 'Compare the tuned model with the base model on your test cases.', '<button class="ng-btn" onclick="wbGo(\'evals\')">Open Evaluations</button>') +
      step(4, 'Register', versions ? 'done' : '', versions ? versions + ' version' + (versions === 1 ? '' : 's') + ' in your model registry.' : 'File the result in the registry so you can version it and track what is in production.', '<button class="ng-btn" onclick="wbGo(\'models\')">Open Models</button>') +
      step(5, 'Deploy', live.length ? 'done' : '', live.length ? live.length + ' endpoint' + (live.length === 1 ? '' : 's') + ' running.' : 'Serve it on a GPU endpoint you can call with the API.', '<button class="ng-btn" onclick="wbGo(\'endpoints\')">Open Endpoints</button>');
    h += '<div style="font-size:11px;letter-spacing:2px;color:var(--muted,#4A6C84);text-transform:uppercase;margin:18px 0 8px">Your fine-tuned models</div>';
    if (!done.length) h += '<div style="border:1px dashed var(--b,#1B3050);border-radius:8px;padding:18px;color:var(--dim);font-size:13px">Finished training jobs appear here, ready to register and deploy.</div>';
    h += done.map(function (j) {
      var reg = FT.models.some(function (m) { return (m.versions || []).some(function (v) { return v.training_job_id === j.id; }); });
      return '<div class="ng-card"><div class="ng-card-body" style="display:flex;gap:12px;align-items:center;flex-wrap:wrap"><div style="flex:1;min-width:200px"><b style="color:var(--text)">' + ex(j.name) + '</b><div style="font-size:11px;color:var(--dim)">' + ex(j.base_tier || '') + (reg ? ' &middot; registered' : '') + '</div></div>' +
        '<button class="ng-btn" ' + (FT.busy === j.id ? 'disabled' : '') + ' onclick="ftRegister(\'' + j.id + '\',false)">' + (reg ? 'Open in registry' : 'Register') + '</button><button class="ng-btn ng-btn-primary" ' + (FT.busy === j.id ? 'disabled' : '') + ' onclick="ftRegister(\'' + j.id + '\',true)">Deploy</button></div></div>';
    }).join('');
    el.innerHTML = h;
  }
  window.ftUpload = function () { wbGo('train'); if (window.showDatasetUpload) setTimeout(function () { var w = document.getElementById('datasetUploadWrap'); if (w && w.style.display === 'none') showDatasetUpload(); }, 50); };
  window.ftNewJob = function () { wbGo('train'); if (window.trainNewJob) setTimeout(trainNewJob, 50); };
  window.ftRegister = async function (jobId, deploy) {
    var versionId = null;
    FT.models.forEach(function (m) { (m.versions || []).forEach(function (v) { if (v.training_job_id === jobId) versionId = v.id; }); });
    var job = FT.jobs.filter(function (j) { return j.id === jobId; })[0] || {};
    try {
      if (!versionId) { FT.busy = jobId; ftRender(); var v = await nxApi('POST', '/models', { name: job.name || 'fine-tuned model', origin: 'training', training_job_id: jobId, notes: 'Registered from Fine-Tune' }); versionId = v.id; toast('Registered in your model registry', 'ok'); }
    } catch (e) { toast(e.message, 'err'); FT.busy = ''; ftRender(); return; }
    FT.busy = ''; await ftLoad();
    wbGo('models');
    if (deploy && window.mdDeploy) mdDeploy(versionId, String(job.name || 'model').toLowerCase().replace(/[^a-z0-9]+/g, '-'));
  };
  window.wbFinetuneInit = function () { ftLoad(); };
})();
