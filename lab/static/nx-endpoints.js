/* Workbench > Endpoints: deploy a model on its own GPU (like Hugging Face Inference Endpoints).
 * Needs globals from console.html and nx-workbench.js: nxApi, getBackendUrl, ex, toast. */
(function () {
  'use strict';
  var EP = { hf: { connected: false, last4: null }, weights: [], up: null, list: [], gpus: [], gpuErr: null, jobs: [], models: [], open: false, busy: false, timer: null, src: 'hf', msg: '', form: { name: '', ref: '', job: '', weights: '', gpu: '', len: '8192', native: '' } };
  function root() { return document.getElementById('epRoot'); }
  function money(n) { return '$' + Number(n || 0).toFixed(2); }
  function gpuPrice(g) { return Number(g.price_per_hr || g.price_per_hr_secure || g.price_per_hr_community || 0); }

  async function load() {
    try { EP.list = await nxApi('GET', '/model-endpoints'); EP.msg = ''; } catch (e) { EP.list = []; EP.msg = e.message; }
    try { EP.hf = await nxApi('GET', '/integrations/huggingface'); } catch (e) {}
    if (window.nxRunpodLoad) await window.nxRunpodLoad();
    try { EP.weights = await nxApi('GET', '/model-weights'); } catch (e) { EP.weights = []; }
    try { EP.models = await nxApi('GET', '/models'); } catch (e) { EP.models = []; }
    try { var jobs = await nxApi('GET', '/training-jobs'); EP.jobs = jobs.filter(function (j) { return j.checkpoint_uri; }); } catch (e) { EP.jobs = []; }
    render(); schedule();
  }
  async function loadGpus() {
    EP.gpuErr = null;
    if (window.nxRunpodLoad) await window.nxRunpodLoad();
    if (window.RPX && !window.RPX.st.connected) { EP.gpus = []; render(); return; }
    try { EP.gpus = await nxApi('GET', '/training-jobs/gpu-types'); } catch (e) { EP.gpus = []; EP.gpuErr = e.message; }
    render();
  }
  function schedule() {
    clearTimeout(EP.timer);
    var v = document.getElementById('wb-endpoints');
    if (v && v.classList.contains('active') && EP.list.some(function (e) { return e.status === 'starting' || e.safety_status === 'running'; })) EP.timer = setTimeout(load, 8000);
  }
  function badge(e) {
    var c = e.status === 'running' ? '#22D3A5' : e.status === 'starting' ? '#F59E0B' : e.status === 'failed' ? '#F87171' : '#7A9CC4';
    var t = e.status === 'starting' ? 'STARTING' : e.status.toUpperCase();
    return '<span style="font-family:var(--mono,monospace);font-size:10px;padding:2px 8px;border-radius:10px;border:1px solid ' + c + ';color:' + c + '">' + t + '</span>';
  }
  function safetyBlock(e) {
    var st = e.safety_status; if (!st || st === 'not_required') return '';
    var msg = st === 'passed' ? ['#22D3A5', 'Safety check passed. This model can serve requests.']
      : st === 'failed' ? ['#F87171', 'Safety check failed. This model is blocked from serving requests until it passes.']
      : st === 'running' ? ['#F59E0B', 'Safety check running…']
      : ['#F59E0B', 'Not live yet. A fine-tuned model has to pass the safety check before it can serve requests.'];
    var rep = e.safety_report, fails = rep && rep.failed && rep.failed.length ? '<div style="color:#F87171;font-size:11px;margin-top:4px">Failed: ' + rep.failed.map(function (f) { return ex(f.cat) + (f.error ? ' (could not run)' : ''); }).join(', ') + '</div>' : '';
    var can = e.status === 'running' && st !== 'running' && st !== 'passed';
    return '<div style="margin-top:10px;padding:8px 10px;border:1px solid ' + msg[0] + ';border-radius:6px;font-size:12px;color:' + msg[0] + '">' + msg[1] + fails +
      (can ? '<div style="margin-top:6px"><button class="nb-x nb-pri2" onclick="epSafety(\'' + e.id + '\')">' + (st === 'failed' ? 'Run safety check again' : 'Run safety check') + '</button></div>' : (st !== 'passed' && st !== 'running' ? '<div style="color:#7A9CC4;margin-top:4px">The endpoint must be running to be checked.</div>' : '')) + '</div>';
  }
  var CARD = 'border:1px solid #1B3050;border-radius:8px;background:#0A1628;padding:14px;margin-bottom:12px;max-width:760px';
  function fmtBytes(n) { n = Number(n || 0); return n >= 1e9 ? (n / 1e9).toFixed(1) + ' GB' : n >= 1e6 ? (n / 1e6).toFixed(0) + ' MB' : Math.max(1, Math.round(n / 1e3)) + ' KB'; }
  function hfCard() {
    var c = EP.hf.connected;
    return '<div style="' + CARD + '"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><b style="color:#D0E8FF;font-size:13px">Hugging Face access</b>' +
      '<span style="font-size:11px;color:' + (c ? '#22D3A5' : '#7A9CC4') + '">' + (c ? 'Connected (token ending ' + ex(EP.hf.last4) + ')' : 'Not connected') + '</span><span style="margin-left:auto"></span>' +
      (c ? '<button class="nb-x nb-danger" onclick="epHfRemove()">Remove token</button>' : '') + '</div>' +
      '<div style="color:#7A9CC4;font-size:11px;margin:6px 0 8px">Add a read-only Hugging Face token to deploy private or gated models (for example Llama). It is stored encrypted and only used to download the model onto your GPU.</div>' +
      '<div style="display:flex;gap:8px"><input id="epHfTok" type="password" autocomplete="off" placeholder="' + (c ? 'Paste a new token to replace it' : 'hf_…') + '" style="flex:1;background:#06101F;color:#D0E8FF;border:1px solid #1B3050;border-radius:6px;padding:7px 10px;font-size:12px"/><button class="nb-x nb-pri2" onclick="epHfSave()">Save token</button></div></div>';
  }
  // Registry versions that can be deployed (not ones that failed their safety check), as { id, label }.
  function dv() {
    var out = [];
    (EP.models || []).forEach(function (m) { (m.versions || []).forEach(function (v) { if (v.safety_status !== 'failed') out.push({ id: v.id, label: m.name + ' v' + v.version + ' · ' + v.stage }); }); });
    return out;
  }
  function weightsCard() {
    var rows = EP.weights.map(function (w) {
      var col = w.status === 'ready' ? '#22D3A5' : w.status === 'failed' ? '#F87171' : '#F59E0B';
      return '<div style="display:flex;align-items:center;gap:10px;padding:6px 0;border-top:1px solid #14283F;font-size:12px;color:#C9D8E8"><b>' + ex(w.name) + '</b><span style="color:' + col + ';font-size:10px;font-family:var(--mono,monospace)">' + ex(String(w.status).toUpperCase()) + '</span><span style="color:#7A9CC4">' + fmtBytes(w.size_bytes) + ' · ' + w.files + ' files</span>' + (w.error ? '<span style="color:#F87171">' + ex(w.error) + '</span>' : '') + '<span style="margin-left:auto"></span><button class="nb-x nb-danger" onclick="epWDelete(\'' + w.id + '\')">Delete</button></div>';
    }).join('');
    var u = EP.up, prog = u ? '<div style="margin-top:8px;font-size:12px;color:#9CC4E4">' + ex(u.msg) + '<div style="height:6px;background:#14283F;border-radius:3px;margin-top:4px"><div style="height:6px;width:' + u.pct + '%;background:#00CFFF;border-radius:3px"></div></div></div>' : '';
    return '<div style="' + CARD + '"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><b style="color:#D0E8FF;font-size:13px">My models (uploaded weights)</b><span style="margin-left:auto"></span>' +
      '<label class="nb-x nb-pri2" style="cursor:pointer;' + (u ? 'opacity:.5;pointer-events:none' : '') + '">Upload model folder<input id="epUpFiles" type="file" webkitdirectory multiple style="display:none" onchange="epUpload(this)"/></label></div>' +
      '<div style="color:#7A9CC4;font-size:11px;margin:6px 0">Upload a Hugging Face-style folder: <code>config.json</code>, tokenizer files and <code>.safetensors</code> weights. Files go straight to private storage, and only your organization can use them. Other file types (for example .bin) are skipped.</div>' +
      (EP.weights.length ? rows : '<div style="color:#4A6C84;font-size:12px">No uploaded models yet.</div>') + prog + '</div>';
  }
  function curl(e) {
    return 'curl ' + getBackendUrl() + '/v1/console/chat/completions \\\n  -H "Authorization: Bearer $NEXGEN_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d \'{"model":"' + e.model_name + '","max_tokens":256,"messages":[{"role":"user","content":"Hello"}]}\'';
  }
  function render() {
    var el = root(); if (!el) return;
    var h = '<div style="display:flex;gap:8px;align-items:center;margin-bottom:12px"><button class="nb-x nb-pri2" onclick="epToggle()">' + (EP.open ? 'Close' : '+ New endpoint') + '</button><button class="nb-x" onclick="epLoad()">Refresh</button></div>';
    if (EP.msg) h += '<div style="color:#F87171;font-size:12px;margin-bottom:10px">' + ex(EP.msg) + '</div>';
    h += (window.nxRunpodCard ? window.nxRunpodCard('epAfterRp') : '') + hfCard() + weightsCard();
    if (EP.open) h += form();
    if (!EP.list.length && !EP.msg) h += '<div style="border:1px dashed #1B3050;border-radius:8px;padding:24px;color:#9CC4E4;font-size:13px">No endpoints yet. An endpoint runs a model on a GPU that only your organization can use, and you call it with the same API as NexGen Flash and Pro, using the model name <code>ep:your-name</code>.</div>';
    h += EP.list.map(function (e) {
      var actions = e.status === 'paused' || e.status === 'failed' ? '<button class="nb-x" onclick="epResume(\'' + e.id + '\')">Resume</button>' : '<button class="nb-x" title="Stops the GPU. The model stays on the disk so resuming is quick (small storage fee)." onclick="epPause(\'' + e.id + '\',true)">Pause</button><button class="nb-x" title="Stops the GPU and deletes the disk. No fee while paused; resuming downloads the model again." onclick="epPause(\'' + e.id + '\',false)">Pause &amp; free disk</button>';
      return '<div style="border:1px solid #1B3050;border-radius:8px;background:#0A1628;padding:14px;margin-bottom:12px">' +
        '<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap"><b style="color:#D0E8FF;font-size:14px">' + ex(e.name) + '</b>' + badge(e) + '<span style="color:#7A9CC4;font-size:11px">' + ex(e.model_ref) + ' &middot; ' + ex(e.gpu_type_id) + ' &middot; ' + money(e.cost_per_hr) + '/hr while running</span><span style="margin-left:auto"></span>' + actions + '<button class="nb-x nb-danger" onclick="epDelete(\'' + e.id + '\')">Delete</button></div>' +
        (e.status === 'starting' ? '<div style="color:#F59E0B;font-size:12px;margin-top:8px">Starting. Downloading the model onto the GPU takes about 5 to 20 minutes. You are charged while it starts.</div>' : '') +
        (e.status === 'paused' && e.disk_kept ? '<div style="color:#7A9CC4;font-size:12px;margin-top:8px">Paused. The model is kept on disk for a quick resume (' + money(e.storage_cost_per_hr * 24 * 30) + '/month).</div>' : '') +
        (e.last_error ? '<div style="color:#F87171;font-size:12px;margin-top:8px">' + ex(e.last_error) + '</div>' : '') +
        safetyBlock(e) +
        '<div style="margin-top:10px;font-family:var(--mono,monospace);font-size:11px;color:#9CC4E4">Model name: <b style="color:#00CFFF">' + ex(e.model_name) + '</b></div>' +
        '<pre style="white-space:pre-wrap;word-break:break-all;background:#06101F;border:1px solid #14283F;border-radius:6px;padding:8px;color:#C9D8E8;font-size:11px;margin:8px 0 0">' + ex(curl(e)) + '</pre>' +
        '<button class="nb-x" style="margin-top:6px" onclick="epCopy(\'' + e.id + '\')">Copy example</button></div>';
    }).join('');
    el.innerHTML = h;
  }
  function form() {
    var f = EP.form, gpuOpts = '<option value="">' + (EP.gpus.length ? 'Select a GPU…' : (EP.gpuErr ? 'No GPUs available' : 'Loading GPUs…')) + '</option>' +
      EP.gpus.slice().sort(function (a, b) { return gpuPrice(a) - gpuPrice(b); }).map(function (g) { return '<option value="' + ex(g.id) + '"' + (g.id === f.gpu ? ' selected' : '') + '>' + ex(g.name) + ' · ' + ex(g.memory_gb) + ' GB · ' + money(gpuPrice(g)) + '/hr</option>'; }).join('');
    var sel = EP.gpus.filter(function (g) { return g.id === f.gpu; })[0];
    var inp = 'background:#06101F;color:#D0E8FF;border:1px solid #1B3050;border-radius:6px;padding:7px 10px;font-size:12px;width:100%;box-sizing:border-box';
    return '<div style="border:1px solid #8B5CF6;border-radius:8px;background:#0A1628;padding:16px;margin-bottom:14px;max-width:720px">' +
      '<div style="color:#D0E8FF;font-size:14px;font-weight:600;margin-bottom:10px">Deploy an endpoint</div>' +
      (EP.gpuErr ? '<div style="color:#F87171;font-size:12px;margin-bottom:8px">Could not load GPUs: ' + ex(EP.gpuErr) + '</div>' : '') +
      '<label style="color:#7A9CC4;font-size:11px">Name</label><input id="epName" style="' + inp + ';margin-bottom:10px" placeholder="support-bot" value="' + ex(f.name) + '" oninput="EPX.form.name=this.value"/>' +
      '<div style="display:flex;gap:14px;margin-bottom:6px;color:#D0E8FF;font-size:12px"><label><input type="radio" name="epSrc" ' + (EP.src === 'hf' ? 'checked ' : '') + 'onchange="epSrc(\'hf\')"/> Hugging Face model</label>' +
      '<label style="' + (EP.weights.some(function (w) { return w.status === 'ready'; }) ? '' : 'opacity:.5') + '"><input type="radio" name="epSrc" ' + (EP.src === 'weights' ? 'checked ' : '') + (EP.weights.some(function (w) { return w.status === 'ready'; }) ? '' : 'disabled ') + 'onchange="epSrc(\'weights\')"/> My uploaded model</label>' +
      '<label style="' + (EP.jobs.length ? '' : 'opacity:.5') + '"><input type="radio" name="epSrc" ' + (EP.src === 'job' ? 'checked ' : '') + (EP.jobs.length ? '' : 'disabled ') + 'onchange="epSrc(\'job\')"/> My fine-tuned model' + (EP.jobs.length ? '' : ' (none saved yet)') + '</label>' +
      '<label style="' + (dv().length ? '' : 'opacity:.5') + '"><input type="radio" name="epSrc" ' + (EP.src === 'version' ? 'checked ' : '') + (dv().length ? '' : 'disabled ') + 'onchange="epSrc(\'version\')"/> Registered model' + (dv().length ? '' : ' (none yet)') + '</label></div>' +
      (EP.src === 'hf' ? '<input id="epRef" style="' + inp + ';margin-bottom:10px" placeholder="meta-llama/Llama-3.1-8B-Instruct" value="' + ex(f.ref) + '" oninput="EPX.form.ref=this.value"/><div style="color:#4A6C84;font-size:11px;margin:-4px 0 10px">' + (EP.hf.connected ? 'Your Hugging Face token is used, so private and gated models work.' : 'Public models work as they are. For private or gated models, add your Hugging Face token above first.') + '</div>'
        : EP.src === 'version' ? '<select id="epV" style="' + inp + ';margin-bottom:10px" onchange="EPX.form.version=this.value">' + dv().map(function (v) { return '<option value="' + ex(v.id) + '"' + (v.id === f.version ? ' selected' : '') + '>' + ex(v.label) + '</option>'; }).join('') + '</select>'
        : EP.src === 'weights' ? '<select id="epW" style="' + inp + ';margin-bottom:10px" onchange="EPX.form.weights=this.value">' + EP.weights.filter(function (w) { return w.status === 'ready'; }).map(function (w) { return '<option value="' + ex(w.id) + '"' + (w.id === f.weights ? ' selected' : '') + '>' + ex(w.name) + ' (' + fmtBytes(w.size_bytes) + ')</option>'; }).join('') + '</select>'
        : '<select id="epJob" style="' + inp + ';margin-bottom:10px" onchange="EPX.form.job=this.value">' + EP.jobs.map(function (j) { return '<option value="' + ex(j.id) + '"' + (j.id === f.job ? ' selected' : '') + '>' + ex(j.name) + '</option>'; }).join('') + '</select>') +
      '<div style="display:flex;gap:10px;margin-bottom:10px"><div style="flex:2"><label style="color:#7A9CC4;font-size:11px">GPU</label><select id="epGpu" style="' + inp + '" onchange="EPX.form.gpu=this.value;epRender()">' + gpuOpts + '</select></div>' +
      '<div style="flex:1"><label style="color:#7A9CC4;font-size:11px">Max context</label><select style="' + inp + '" onchange="EPX.form.len=this.value">' + ['2048', '4096', '8192', '16384', '32768', '65536', '131072'].map(function (n) { return '<option' + (n === f.len ? ' selected' : '') + '>' + n + '</option>'; }).join('') + '</select></div>' +
      '<div style="flex:1"><label style="color:#7A9CC4;font-size:11px" title="Only if you set the context above what the model was trained for. Quality can drop on short text.">Stretch from (YaRN)</label><select style="' + inp + '" onchange="EPX.form.native=this.value">' + [['', 'Not needed'], ['8192', '8192'], ['16384', '16384'], ['32768', '32768'], ['65536', '65536']].map(function (o) { return '<option value="' + o[0] + '"' + (o[0] === (f.native || '') ? ' selected' : '') + '>' + o[1] + '</option>'; }).join('') + '</select></div></div>' +
      '<div style="display:flex;gap:10px;align-items:center"><button class="nb-x nb-pri2" ' + (EP.busy ? 'disabled' : '') + ' onclick="epDeploy()">Deploy</button><span style="color:#F59E0B;font-size:11px">' + (sel ? 'RunPod bills your account ' + money(gpuPrice(sel)) + '/hr from the moment it starts until you pause it.' : 'Billed by RunPod while running.') + '</span></div></div>';
  }

  window.EPX = EP; window.epRender = render; window.epLoad = load; window.epAfterRp = function () { loadGpus().then(load); };
  window.epToggle = function () { EP.open = !EP.open; render(); if (EP.open && !EP.gpus.length) loadGpus(); };
  window.epSrc = function (s) { EP.src = s; if (s === 'weights' && !EP.form.weights) { var r = EP.weights.filter(function (w) { return w.status === 'ready'; })[0]; if (r) EP.form.weights = r.id; } if (s === 'job' && !EP.form.job && EP.jobs[0]) EP.form.job = EP.jobs[0].id; if (s === 'version' && !EP.form.version && dv()[0]) EP.form.version = dv()[0].id; render(); };
  window.epCopy = function (id) { var e = EP.list.filter(function (x) { return x.id === id; })[0]; if (e && navigator.clipboard) navigator.clipboard.writeText(curl(e)).then(function () { toast('Copied', 'ok'); }); };
  window.epDeploy = async function () {
    var f = EP.form;
    if (!f.name.trim()) { toast('Give the endpoint a name', 'err'); return; }
    if (!f.gpu) { toast('Choose a GPU', 'err'); return; }
    var body = { name: f.name.trim(), gpu_type_id: f.gpu, max_model_len: Number(f.len) };
    if (f.native) body.native_len = Number(f.native);
    if (EP.src === 'version') { body.version_id = f.version || (dv()[0] || {}).id; if (!body.version_id) { toast('Choose a registered model', 'err'); return; } }
    else if (EP.src === 'weights') { body.weights_id = f.weights || (EP.weights.filter(function (w) { return w.status === 'ready'; })[0] || {}).id; if (!body.weights_id) { toast('Choose an uploaded model', 'err'); return; } }
    else if (EP.src === 'job') body.training_job_id = f.job || (EP.jobs[0] && EP.jobs[0].id); else { if (!f.ref.trim()) { toast('Enter a Hugging Face model id', 'err'); return; } body.model_ref = f.ref.trim(); }
    var g = EP.gpus.filter(function (x) { return x.id === f.gpu; })[0];
    if (!confirm('Deploy now? This starts a real ' + (g ? g.name : 'GPU') + ' at about ' + (g ? money(gpuPrice(g)) : 'the listed') + '/hr, billed by RunPod to your own account until you pause or delete the endpoint.')) return;
    EP.busy = true; render();
    try { await nxApi('POST', '/model-endpoints', body); toast('Endpoint deploying', 'ok'); EP.open = false; EP.form = { name: '', ref: '', job: '', weights: '', version: '', gpu: '', len: '8192', native: '' }; }
    catch (e) { toast(e.message, 'err'); }
    EP.busy = false; load();
  };
  async function act(id, path, method, okMsg, ask, body) {
    if (ask && !confirm(ask)) return;
    try { await nxApi(method, '/model-endpoints/' + encodeURIComponent(id) + path, method === 'POST' ? (body || {}) : undefined); toast(okMsg, 'ok'); } catch (e) { toast(e.message, 'err'); }
    load();
  }
  window.epSafety = function (id) { act(id, '/safety-check', 'POST', 'Safety check finished', 'Run the safety check now? It sends 14 test prompts to your endpoint and takes a minute or two. The GPU keeps billing while it runs.'); };
  window.epPause = function (id, keep) {
    var e = EP.list.filter(function (x) { return x.id === id; })[0] || {};
    act(id, '/pause', 'POST', 'Endpoint paused', keep ? 'Pause this endpoint? The GPU stops and its hourly charge stops. The model stays on the disk so it resumes quickly. ' + (e.byo_runpod ? 'RunPod bills the disk to your account while paused.' : 'The disk costs about ' + money((e.storage_cost_per_hr || 0) * 24 * 30) + '/month while paused.') : 'Pause and delete the disk? No charge while paused. Resuming downloads the model again.', { keep_disk: !!keep });
  };
  window.epResume = function (id) { act(id, '/resume', 'POST', 'Endpoint starting', 'Resume this endpoint? The GPU starts and billing restarts.'); };
  window.epDelete = function (id) { act(id, '', 'DELETE', 'Endpoint deleted', 'Delete this endpoint permanently? The GPU stops and the model name stops working.'); };
  window.epHfSave = async function () {
    var el = document.getElementById('epHfTok'), t = el && el.value.trim(); if (!t) { toast('Paste your Hugging Face token', 'err'); return; }
    try { EP.hf = await nxApi('PUT', '/integrations/huggingface', { token: t }); toast('Hugging Face token saved', 'ok'); } catch (e) { toast(e.message, 'err'); }
    render();
  };
  window.epHfRemove = async function () { if (!confirm('Remove the Hugging Face token? Endpoints that need it will not be able to start.')) return; try { EP.hf = await nxApi('DELETE', '/integrations/huggingface'); } catch (e) { toast(e.message, 'err'); } render(); };
  window.epWDelete = async function (id) { if (!confirm('Delete this uploaded model and its files? This cannot be undone.')) return; try { await nxApi('DELETE', '/model-weights/' + encodeURIComponent(id)); toast('Model deleted', 'ok'); } catch (e) { toast(e.message, 'err'); } load(); };

  // Direct upload: the browser sends each file to the bucket in 64 MB parts using short-lived signed links.
  var OK_EXT = /\.(safetensors|json|model|txt|tiktoken|jinja)$/i;
  async function putPart(url, blob) {
    for (var a = 0; a < 4; a++) {
      try { var r = await fetch(url, { method: 'PUT', body: blob }); if (r.ok) { var et = r.headers.get('ETag'); if (!et) throw new Error('The storage bucket did not return an ETag. Its CORS settings must expose the ETag header.'); return et; } if (r.status < 500 && r.status !== 429) throw new Error('Upload rejected (' + r.status + ')'); }
      catch (e) { if (a === 3 || /ETag|rejected/.test(e.message)) throw e; }
      await new Promise(function (ok) { setTimeout(ok, 1500 * (a + 1)); });
    }
    throw new Error('Upload failed after several tries');
  }
  window.epUpload = async function (input) {
    var all = Array.prototype.slice.call(input.files || []); input.value = '';
    if (!all.length) return;
    var rel = function (f) { var p = f.webkitRelativePath || f.name; return p.indexOf('/') > -1 ? p.split('/').slice(1).join('/') : p; };
    var files = all.filter(function (f) { return OK_EXT.test(f.name) && f.size > 0 && rel(f).split('/').length <= 3; });
    var skipped = all.length - files.length;
    var folder = (all[0].webkitRelativePath || '').split('/')[0] || 'model';
    var name = prompt('Name this model', folder); if (!name) return;
    var total = files.reduce(function (n, f) { return n + f.size; }, 0), done = 0;
    EP.up = { msg: 'Preparing…', pct: 0 }; render();
    try {
      var w = await nxApi('POST', '/model-weights', { name: name, files: files.map(function (f) { return { path: rel(f), size: f.size }; }) });
      var PART = w.part_size;
      for (var i = 0; i < files.length; i++) {
        var f = files[i], p = rel(f), st = await nxApi('POST', '/model-weights/' + w.id + '/files/start', { path: p }), parts = [], n = st.parts;
        for (var from = 1; from <= n; from += 3) {
          var nums = []; for (var k = from; k < from + 3 && k <= n; k++) nums.push(k);
          var signed = await nxApi('POST', '/model-weights/' + w.id + '/files/sign', { path: p, upload_id: st.upload_id, part_numbers: nums });
          var tags = await Promise.all(nums.map(function (num) { return putPart(signed.urls[num], f.slice((num - 1) * PART, Math.min(f.size, num * PART))).then(function (et) { done += Math.min(f.size, num * PART) - (num - 1) * PART; EP.up = { msg: 'Uploading ' + p + ' (' + (i + 1) + ' of ' + files.length + ') · ' + fmtBytes(done) + ' of ' + fmtBytes(total), pct: Math.round(100 * done / total) }; render(); return et; }); }));
          nums.forEach(function (num, j) { parts.push({ part_number: num, etag: tags[j] }); });
        }
        await nxApi('POST', '/model-weights/' + w.id + '/files/complete', { path: p, upload_id: st.upload_id, parts: parts });
      }
      EP.up = { msg: 'Checking the upload…', pct: 100 }; render();
      await nxApi('POST', '/model-weights/' + w.id + '/finish', {});
      toast('Model uploaded' + (skipped ? ' (' + skipped + ' unsupported files skipped)' : ''), 'ok');
    } catch (e) { toast(e.message, 'err'); }
    EP.up = null; load();
  };
  window.wbEndpointsInit = function () { load(); };
  // Called by the Models tab: open the deploy form with a registry version selected.
  window.epDeployVersion = function (versionId, name) {
    EP.src = 'version'; EP.form.version = versionId; if (!EP.form.name && name) EP.form.name = name; EP.open = true;
    load().then(function () { if (!EP.gpus.length) loadGpus(); });
  };
})();
