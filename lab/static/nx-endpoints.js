/* Workbench > Endpoints: deploy a model on its own GPU (like Hugging Face Inference Endpoints).
 * Needs globals from console.html and nx-workbench.js: nxApi, getBackendUrl, ex, toast. */
(function () {
  'use strict';
  var EP = { list: [], gpus: [], gpuErr: null, jobs: [], open: false, busy: false, timer: null, src: 'hf', msg: '', form: { name: '', ref: '', job: '', gpu: '', len: '8192' } };
  function root() { return document.getElementById('epRoot'); }
  function money(n) { return '$' + Number(n || 0).toFixed(2); }
  function gpuPrice(g) { return Number(g.price_per_hr || g.price_per_hr_secure || g.price_per_hr_community || 0); }

  async function load() {
    try { EP.list = await nxApi('GET', '/model-endpoints'); EP.msg = ''; } catch (e) { EP.list = []; EP.msg = e.message; }
    try { var jobs = await nxApi('GET', '/training-jobs'); EP.jobs = jobs.filter(function (j) { return j.checkpoint_uri; }); } catch (e) { EP.jobs = []; }
    render(); schedule();
  }
  async function loadGpus() {
    EP.gpuErr = null;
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
  function curl(e) {
    return 'curl ' + getBackendUrl() + '/v1/console/chat/completions \\\n  -H "Authorization: Bearer $NEXGEN_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d \'{"model":"' + e.model_name + '","max_tokens":256,"messages":[{"role":"user","content":"Hello"}]}\'';
  }
  function render() {
    var el = root(); if (!el) return;
    var h = '<div style="display:flex;gap:8px;align-items:center;margin-bottom:12px"><button class="nb-x nb-pri2" onclick="epToggle()">' + (EP.open ? 'Close' : '+ New endpoint') + '</button><button class="nb-x" onclick="epLoad()">Refresh</button></div>';
    if (EP.msg) h += '<div style="color:#F87171;font-size:12px;margin-bottom:10px">' + ex(EP.msg) + '</div>';
    if (EP.open) h += form();
    if (!EP.list.length && !EP.msg) h += '<div style="border:1px dashed #1B3050;border-radius:8px;padding:24px;color:#9CC4E4;font-size:13px">No endpoints yet. An endpoint runs a model on a GPU that only your organization can use, and you call it with the same API as NexGen Flash and Pro, using the model name <code>ep:your-name</code>.</div>';
    h += EP.list.map(function (e) {
      var actions = e.status === 'paused' || e.status === 'failed' ? '<button class="nb-x" onclick="epResume(\'' + e.id + '\')">Resume</button>' : '<button class="nb-x" onclick="epPause(\'' + e.id + '\')">Pause</button>';
      return '<div style="border:1px solid #1B3050;border-radius:8px;background:#0A1628;padding:14px;margin-bottom:12px">' +
        '<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap"><b style="color:#D0E8FF;font-size:14px">' + ex(e.name) + '</b>' + badge(e) + '<span style="color:#7A9CC4;font-size:11px">' + ex(e.model_ref) + ' &middot; ' + ex(e.gpu_type_id) + ' &middot; ' + money(e.cost_per_hr) + '/hr while running</span><span style="margin-left:auto"></span>' + actions + '<button class="nb-x nb-danger" onclick="epDelete(\'' + e.id + '\')">Delete</button></div>' +
        (e.status === 'starting' ? '<div style="color:#F59E0B;font-size:12px;margin-top:8px">Starting. Downloading the model onto the GPU takes about 5 to 20 minutes. You are charged while it starts.</div>' : '') +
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
      '<label style="' + (EP.jobs.length ? '' : 'opacity:.5') + '"><input type="radio" name="epSrc" ' + (EP.src === 'job' ? 'checked ' : '') + (EP.jobs.length ? '' : 'disabled ') + 'onchange="epSrc(\'job\')"/> My fine-tuned model' + (EP.jobs.length ? '' : ' (none saved yet)') + '</label></div>' +
      (EP.src === 'hf' ? '<input id="epRef" style="' + inp + ';margin-bottom:10px" placeholder="meta-llama/Llama-3.1-8B-Instruct" value="' + ex(f.ref) + '" oninput="EPX.form.ref=this.value"/><div style="color:#4A6C84;font-size:11px;margin:-4px 0 10px">Public models only. Gated models (that need a Hugging Face token) are not supported yet.</div>'
        : '<select id="epJob" style="' + inp + ';margin-bottom:10px" onchange="EPX.form.job=this.value">' + EP.jobs.map(function (j) { return '<option value="' + ex(j.id) + '"' + (j.id === f.job ? ' selected' : '') + '>' + ex(j.name) + '</option>'; }).join('') + '</select>') +
      '<div style="display:flex;gap:10px;margin-bottom:10px"><div style="flex:2"><label style="color:#7A9CC4;font-size:11px">GPU</label><select id="epGpu" style="' + inp + '" onchange="EPX.form.gpu=this.value;epRender()">' + gpuOpts + '</select></div>' +
      '<div style="flex:1"><label style="color:#7A9CC4;font-size:11px">Max context</label><select style="' + inp + '" onchange="EPX.form.len=this.value">' + ['2048', '4096', '8192', '16384', '32768'].map(function (n) { return '<option' + (n === f.len ? ' selected' : '') + '>' + n + '</option>'; }).join('') + '</select></div></div>' +
      '<div style="display:flex;gap:10px;align-items:center"><button class="nb-x nb-pri2" ' + (EP.busy ? 'disabled' : '') + ' onclick="epDeploy()">Deploy</button><span style="color:#F59E0B;font-size:11px">' + (sel ? 'Charged ' + money(gpuPrice(sel)) + '/hr to your credits from the moment it starts until you pause it.' : 'Billed by the hour while running.') + '</span></div></div>';
  }

  window.EPX = EP; window.epRender = render; window.epLoad = load;
  window.epToggle = function () { EP.open = !EP.open; render(); if (EP.open && !EP.gpus.length) loadGpus(); };
  window.epSrc = function (s) { EP.src = s; if (s === 'job' && !EP.form.job && EP.jobs[0]) EP.form.job = EP.jobs[0].id; render(); };
  window.epCopy = function (id) { var e = EP.list.filter(function (x) { return x.id === id; })[0]; if (e && navigator.clipboard) navigator.clipboard.writeText(curl(e)).then(function () { toast('Copied', 'ok'); }); };
  window.epDeploy = async function () {
    var f = EP.form;
    if (!f.name.trim()) { toast('Give the endpoint a name', 'err'); return; }
    if (!f.gpu) { toast('Choose a GPU', 'err'); return; }
    var body = { name: f.name.trim(), gpu_type_id: f.gpu, max_model_len: Number(f.len) };
    if (EP.src === 'job') body.training_job_id = f.job || (EP.jobs[0] && EP.jobs[0].id); else { if (!f.ref.trim()) { toast('Enter a Hugging Face model id', 'err'); return; } body.model_ref = f.ref.trim(); }
    var g = EP.gpus.filter(function (x) { return x.id === f.gpu; })[0];
    if (!confirm('Deploy now? This starts a real ' + (g ? g.name : 'GPU') + ' at about ' + (g ? money(gpuPrice(g)) : 'the listed') + '/hr, charged to your credits until you pause or delete the endpoint.')) return;
    EP.busy = true; render();
    try { await nxApi('POST', '/model-endpoints', body); toast('Endpoint deploying', 'ok'); EP.open = false; EP.form = { name: '', ref: '', job: '', gpu: '', len: '8192' }; }
    catch (e) { toast(e.message, 'err'); }
    EP.busy = false; load();
  };
  async function act(id, path, method, okMsg, ask) {
    if (ask && !confirm(ask)) return;
    try { await nxApi(method, '/model-endpoints/' + encodeURIComponent(id) + path, method === 'POST' ? {} : undefined); toast(okMsg, 'ok'); } catch (e) { toast(e.message, 'err'); }
    load();
  }
  window.epSafety = function (id) { act(id, '/safety-check', 'POST', 'Safety check finished', 'Run the safety check now? It sends 14 test prompts to your endpoint and takes a minute or two. The GPU keeps billing while it runs.'); };
  window.epPause = function (id) { act(id, '/pause', 'POST', 'Endpoint paused', 'Pause this endpoint? The GPU stops and billing stops. You can resume it later (it takes a few minutes to start again).'); };
  window.epResume = function (id) { act(id, '/resume', 'POST', 'Endpoint starting', 'Resume this endpoint? The GPU starts and billing restarts.'); };
  window.epDelete = function (id) { act(id, '', 'DELETE', 'Endpoint deleted', 'Delete this endpoint permanently? The GPU stops and the model name stops working.'); };
  window.wbEndpointsInit = function () { load(); };
})();
