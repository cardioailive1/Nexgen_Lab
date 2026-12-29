/* NexGen Workbench: Notebook and Shell.
 *
 * A real Python kernel (Pyodide) runs in a sandboxed iframe + Web Worker with NO allow-same-origin, so notebook code can never read
 * the Console page, its cookies or its tokens. State persists between cells until the kernel is restarted.
 * The kernel has no network of its own. The only way out is the `nexgen` helper, which asks this page to call a short
 * allow-list of the organization's own endpoints (datasets, training jobs, usage, chat) with the signed-in user's session.
 *
 * Heavy GPU training is not run in the browser: notebooks prepare data, evaluate models and start training jobs through `nexgen`;
 * the jobs themselves run on the GPU provisioned from Workbench > Model Training.
 *
 * Needs these globals from console.html: getBackendUrl, getSupabaseAccessToken, getActiveOrg, ex (HTML escape), toast, mdR (optional).
 */
(function () {
  'use strict';
  var PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js';
  var CSP = "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' blob: https://cdn.jsdelivr.net; worker-src blob:; connect-src https://cdn.jsdelivr.net";

  var HELPER = [
    'import json',
    'from js import nx_api',
    'class _NexGen:',
    '    """Talk to your organization from a notebook. Use await: ds = await nexgen.datasets()"""',
    '    async def _call(self, method, path, body=None):',
    '        r = json.loads(await nx_api(method, path, json.dumps(body) if body is not None else ""))',
    '        if not r["ok"]:',
    '            d = r.get("data")',
    '            raise RuntimeError(str(r["status"]) + ": " + (d.get("error") if isinstance(d, dict) and d.get("error") else str(d)))',
    '        return r["data"]',
    '    async def datasets(self): return await self._call("GET", "/datasets")',
    '    async def jobs(self): return await self._call("GET", "/training-jobs")',
    '    async def gpu_types(self): return await self._call("GET", "/training-jobs/gpu-types")',
    '    async def train(self, dataset_id, base_tier="flash", name=None):',
    '        """Create a training job (admins/owners). Start its GPU from Workbench > Model Training."""',
    '        b = {"dataset_id": dataset_id, "base_tier": base_tier}',
    '        if name: b["name"] = name',
    '        return await self._call("POST", "/training-jobs", b)',
    '    async def credits(self): return await self._call("GET", "/credits")',
    '    async def usage(self): return await self._call("GET", "/usage-limits")',
    '    async def chat(self, prompt, model="nexgen-flash-v1", system=None, max_tokens=512):',
    '        b = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}',
    '        if system: b["system"] = system',
    '        d = await self._call("POST", "/chat", b)',
    '        try: return d["choices"][0]["message"]["content"]',
    '        except Exception:',
    '            try: return d["content"][0]["text"]',
    '            except Exception: return d',
    'nexgen = _NexGen()',
    ''
  ].join('\n');

  var WORKER = [
    'var py=null,cur=null,pend={},nid=1,ready=null;',
    'function send(t,x,c){self.postMessage({t:t,x:x,c:c})}',
    'self.nx_api=function(m,p,b){return new Promise(function(res){var i=nid++;pend[i]=res;self.postMessage({t:"api",x:{i:i,m:m,p:p,b:b}})})};',
    'async function init(){send("status","Loading Python runtime (first start takes a few seconds)...");',
    ' try{importScripts("' + PYODIDE_URL + '")}catch(e){throw new Error("Could not download the Python runtime from cdn.jsdelivr.net. Check your connection, or whether an ad-blocker or firewall blocks that site.")}',
    ' py=await loadPyodide({indexURL:"https://cdn.jsdelivr.net/pyodide/v0.26.4/full/"});py.setStdout({batched:function(s){send("out",s,cur)}});py.setStderr({batched:function(s){send("err",s,cur)}});',
    ' await py.runPythonAsync(' + JSON.stringify(HELPER) + ');send("ready","")}',
    'ready=init().catch(function(e){send("fatal",String(e&&e.message||e))});',
    'function clean(m){var t=String(m).trim().split("\\n");var k=-1;for(var i=0;i<t.length;i++){if(t[i].indexOf(\'File "<exec>"\')!==-1){k=i;break}}',
    ' var head=(k>0&&t[0].indexOf("Traceback")===0)?[t[0]]:[];return (k>=0?head.concat(t.slice(k)):t.slice(-6)).join("\\n")+hint(m)}',
    'function hint(m){m=String(m);if(m.indexOf("Failed to fetch")>=0||m.indexOf("SSL is not supported")>=0||m.indexOf("NetworkError")>=0)return "\\n\\nHint: Python here runs in a locked-down browser sandbox with no internet access, so downloads and API calls are blocked (this is a security rule, not a bug in your code). Run code that calls outside servers in a terminal, or paste the data in as text.";if(m.indexOf("asyncio.run() cannot be called")>=0)return "\\n\\nHint: an event loop is already running here. Replace asyncio.run(main()) with: await main()";return ""}',
    'self.onmessage=async function(e){var d=e.data||{};',
    ' if(d.t==="api-res"){var r=pend[d.i];delete pend[d.i];if(r)r(d.x);return}',
    ' if(d.t!=="run")return;await ready;if(!py){send("done","",d.c);return}cur=d.c;',
    ' try{try{await py.loadPackagesFromImports(d.code)}catch(e){}',
    '  var v=await py.runPythonAsync(d.code);',
    '  if(v!==undefined&&v!==null){var s;try{s=String(v)}catch(e){s=""}if(s)send("value",s,d.c);try{if(v.destroy)v.destroy()}catch(e){}}}',
    ' catch(err){send("error",clean(err&&err.message||err),d.c)}',
    ' send("done","",d.c)};'
  ].join('\n');

  function safeJson(v) { return JSON.stringify(v).replace(/</g, '\\u003c').split(String.fromCharCode(8232)).join('\\u2028').split(String.fromCharCode(8233)).join('\\u2029'); }

  function kernelDoc(id) {
    return '<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="' + CSP + '"></head><body><script>(function(){' +
      'var id=' + id + ',src=' + safeJson(WORKER) + ';' +
      'function up(m){try{parent.postMessage(m,"*")}catch(e){}}' +
      'try{var w=new Worker(URL.createObjectURL(new Blob([src],{type:"text/javascript"})));' +
      'w.onmessage=function(e){var d=e.data||{};up({__nxk:id,t:d.t,x:d.x,c:d.c})};' +
      'w.onerror=function(e){e.preventDefault();up({__nxk:id,t:"fatal",x:(e.message||"Script error")})};' +
      'window.addEventListener("message",function(e){var d=e.data;if(d&&d.__nxk===id&&e.source===parent)w.postMessage(d.m)});up({__nxk:id,t:"boot"})}' +
      'catch(err){up({__nxk:id,t:"fatal",x:"Your browser blocked the code sandbox: "+(err&&err.message||err)})}' +
      '})();<\/script></body></html>';
  }

  // ── Kernel: one persistent Python session ─────────────────────────────────
  var _kid = 1, _kernels = {};
  window.addEventListener('message', function (ev) {
    var d = ev.data; if (!d || typeof d !== 'object' || !d.__nxk) return;
    var k = _kernels[d.__nxk]; if (!k || !k.frame || ev.source !== k.frame.contentWindow) return;
    k.onMessage(d);
  });

  function Kernel(host, handlers) {
    var self = this, id = _kid++;
    this.id = id; this.state = 'starting'; this.handlers = handlers;
    var f = document.createElement('iframe');
    f.setAttribute('sandbox', 'allow-scripts');   // NO allow-same-origin
    f.setAttribute('referrerpolicy', 'no-referrer');
    f.style.display = 'none';
    this.frame = f; _kernels[id] = this;
    this.onMessage = function (d) {
      if (d.t === 'api') { self.api(d.x); return; }
      if (d.t === 'ready') { self.state = 'idle'; }
      if (d.t === 'fatal') { self.state = 'dead'; }
      if (d.t === 'done') { self.state = 'idle'; }
      handlers.onEvent && handlers.onEvent(d, self);
    };
    f.srcdoc = kernelDoc(id);
    host.appendChild(f);
  }
  Kernel.prototype.run = function (cellId, code) {
    if (this.state === 'dead') return false;
    this.state = 'busy';
    this.frame.contentWindow.postMessage({ __nxk: this.id, m: { t: 'run', c: cellId, code: code } }, '*');
    return true;
  };
  Kernel.prototype.api = function (req) {
    var self = this;
    Promise.resolve(this.handlers.api(req.m, req.p, req.b)).then(function (r) {
      self.frame.contentWindow.postMessage({ __nxk: self.id, m: { t: 'api-res', i: req.i, x: JSON.stringify(r) } }, '*');
    });
  };
  Kernel.prototype.stop = function () { delete _kernels[this.id]; if (this.frame) { this.frame.remove(); this.frame = null; } this.state = 'dead'; };

  // ── API bridge (allow-list) ────────────────────────────────────────────────
  async function nxBridge(method, path, bodyJson) {
    method = String(method || 'GET').toUpperCase();
    var org = getActiveOrg();
    if (!org) return { ok: false, status: 0, data: { error: 'Select an organization first.' } };
    var GET_OK = ['/datasets', '/training-jobs', '/training-jobs/gpu-types', '/credits', '/usage-limits'];
    var POST_OK = ['/training-jobs', '/chat'];
    var allowed = method === 'GET' ? GET_OK.indexOf(path) >= 0 : (method === 'POST' && POST_OK.indexOf(path) >= 0);
    if (!allowed) return { ok: false, status: 403, data: { error: 'The notebook is not allowed to call ' + method + ' ' + path } };
    var token = await getSupabaseAccessToken();
    if (!token) return { ok: false, status: 401, data: { error: 'Your sign-in expired. Please sign in again.' } };
    var url, headers = { Authorization: 'Bearer ' + token };
    if (path === '/chat') { url = getBackendUrl() + '/v1/console/chat/completions'; headers['x-nexgen-org'] = org.id; }
    else url = getBackendUrl() + '/api/organizations/' + encodeURIComponent(org.id) + path;
    var opts = { method: method, headers: headers };
    if (method === 'POST') { headers['Content-Type'] = 'application/json'; opts.body = bodyJson || '{}'; }
    try {
      var r = await fetch(url, opts), data = null;
      try { data = await r.json(); } catch (e) { data = null; }
      return { ok: r.ok, status: r.status, data: data };
    } catch (e) { return { ok: false, status: 0, data: { error: 'Network error: ' + e.message } }; }
  }

  // ═════════════════════════════ NOTEBOOK ═════════════════════════════
  var NB = { cells: [], name: 'Untitled notebook', kernel: null, running: null, queue: [], booted: false, nextId: 1 };
  function orgKey() { var o = getActiveOrg(); return 'nx_nb_' + (o ? o.id : 'none'); }
  function newCell(type, src) { return { id: 'c' + (NB.nextId++), type: type || 'code', src: src || '', out: [], n: null }; }
  function starter() {
    return [
      newCell('markdown', '# Training notebook\nPython runs in your browser (state is kept between cells). Use `await` for the `nexgen` helper:\n\n- `await nexgen.datasets()` lists your datasets\n- `await nexgen.train(dataset_id, "flash", "my-run")` creates a training job\n- `await nexgen.jobs()` shows job status\n- `await nexgen.chat("hello", model="nexgen-pro-v1")` calls a model\n\nGPU training itself runs on the GPU you provision in **Model Training**; this notebook prepares data and drives the jobs.'),
      newCell('code', 'ds = await nexgen.datasets()\nfor d in ds:\n    print(d["id"], "|", d["name"], "|", d.get("row_count"), "rows |", d.get("columns"))\nif not ds:\n    print("No datasets yet. Upload one in Model Training.")'),
      newCell('code', 'import statistics\nvals = [3.1, 4.7, 2.2, 5.9, 4.4]\nprint("mean", statistics.mean(vals), "stdev", round(statistics.stdev(vals), 3))'),
      newCell('code', 'jobs = await nexgen.jobs()\nfor j in jobs:\n    print(j["id"], j["name"], j["base_tier"], j["status"])\nif not jobs:\n    print("No training jobs yet.")')
    ];
  }
  function nbSave() {
    try { localStorage.setItem(orgKey(), JSON.stringify({ name: NB.name, cells: NB.cells.map(function (c) { return { type: c.type, src: c.src }; }) })); } catch (e) {}
  }
  var _saveT = null; function nbSaveSoon() { clearTimeout(_saveT); _saveT = setTimeout(nbSave, 600); }
  function nbLoad() {
    var raw = null; try { raw = localStorage.getItem(orgKey()); } catch (e) {}
    var d = null; try { d = raw && JSON.parse(raw); } catch (e) {}
    NB.nextId = 1;
    if (d && Array.isArray(d.cells) && d.cells.length) {
      NB.name = d.name || 'Untitled notebook';
      NB.cells = d.cells.map(function (c) { return newCell(c.type === 'markdown' ? 'markdown' : 'code', String(c.src || '')); });
    } else { NB.name = 'Untitled notebook'; NB.cells = starter(); }
  }
  function root() { return document.getElementById('nbRoot'); }
  function cellById(id) { return NB.cells.filter(function (c) { return c.id === id; })[0]; }
  function setStatus(txt) { var s = document.getElementById('nbStatus'); if (s) s.textContent = txt; }

  function nbFatal(msg) {
    clearTimeout(NB.watch);
    var ids = (NB.running ? [NB.running] : []).concat(NB.queue);
    ids.forEach(function (id) { var c = cellById(id); if (c) { c.out = c.out.filter(function (o) { return o.k !== 'sys'; }); c.out.push({ k: 'err', x: msg }); } });
    NB.running = null; NB.queue = [];
    if (NB.kernel) NB.kernel.state = 'dead';
    setStatus('Python could not start'); var st = document.getElementById('nbStatus'); if (st) st.style.color = '#F87171';
    if (!ids.length) { var b = document.getElementById('nbBanner'); if (b) { b.style.display = ''; b.textContent = msg; } }
    renderCells();
  }
  function ensureKernel() {
    if (NB.kernel && NB.kernel.state !== 'dead') return NB.kernel;
    var host = document.getElementById('nbKernelHost');
    NB.kernel = new Kernel(host, { api: nxBridge, onEvent: nbEvent });
    setStatus('Starting Python… the first start downloads about 10 MB and can take 10 to 30 seconds');
    var st = document.getElementById('nbStatus'); if (st) st.style.color = '';
    var b = document.getElementById('nbBanner'); if (b) b.style.display = 'none';
    clearTimeout(NB.watch);
    NB.watch = setTimeout(function () { if (NB.kernel && NB.kernel.state === 'starting') nbFatal('Python did not start within 60 seconds. Check your internet connection, and make sure cdn.jsdelivr.net is not blocked by an ad-blocker, VPN or company firewall. Then click Restart kernel and run the cell again.'); }, 60000);
    return NB.kernel;
  }
  function nbEvent(d) {
    if (d.t === 'ready') { clearTimeout(NB.watch); setStatus('Python ready'); pump(); return; }
    if (d.t === 'status') { setStatus(d.x); return; }
    if (d.t === 'fatal') { nbFatal(d.x); return; }
    var c2 = cellById(d.c); if (!c2) return;
    if (d.t === 'out') c2.out.push({ k: 'out', x: d.x });
    else if (d.t === 'err') c2.out.push({ k: 'err', x: d.x });
    else if (d.t === 'value') c2.out.push({ k: 'val', x: d.x });
    else if (d.t === 'error') c2.out.push({ k: 'err', x: d.x });
    else if (d.t === 'done') { NB.running = null; setStatus('Kernel idle'); pump(); }
    renderCell(c2);
  }
  var _count = 0;
  function pump() {
    if (NB.running || !NB.queue.length) return;
    var k = NB.kernel; if (!k || k.state === 'starting') return;
    var id = NB.queue.shift(), c = cellById(id); if (!c) { pump(); return; }
    c.out = []; c.n = ++_count; NB.running = id; setStatus('Running…');
    renderCell(c);
    if (!k.run(id, c.src)) { NB.running = null; c.out.push({ k: 'err', x: 'The kernel is not running. Click Restart kernel.' }); renderCell(c); }
  }
  function runCell(id) {
    var c = cellById(id); if (!c) return;
    if (c.type === 'markdown') { c.rendered = true; renderCell(c); return; }
    ensureKernel();
    if (NB.queue.indexOf(id) < 0 && NB.running !== id) NB.queue.push(id);
    renderCell(c);
    if (NB.kernel.state !== 'starting') pump();
  }

  function mdHtml(src) { return (typeof mdR === 'function') ? mdR(src) : '<pre style="white-space:pre-wrap">' + ex(src) + '</pre>'; }
  function cellHtml(c, i) {
    var run = (NB.running === c.id), queued = NB.queue.indexOf(c.id) >= 0;
    if (queued && !run && NB.kernel && NB.kernel.state === 'starting' && !c.out.length) c.out = [{ k: 'sys', x: 'Waiting for Python to start…' }];
    var lbl = c.type === 'markdown' ? 'MD' : '[' + (run ? '*' : queued ? '…' : (c.n || ' ')) + ']';
    var outs = c.out.map(function (o) { return '<div class="nb-o nb-o-' + o.k + '">' + ex(o.x) + '</div>'; }).join('');
    var body;
    if (c.type === 'markdown' && c.rendered) body = '<div class="nb-md" ondblclick="nbEdit(\'' + c.id + '\')">' + mdHtml(c.src) + '</div>';
    else body = '<textarea class="nb-ta" id="nbta-' + c.id + '" spellcheck="false" rows="' + Math.max(3, Math.min(18, c.src.split('\n').length + 1)) + '" oninput="nbInput(\'' + c.id + '\',this)" onkeydown="nbKey(event,\'' + c.id + '\')">' + ex(c.src) + '</textarea>';
    return '<div class="nb-cell" id="nbcell-' + c.id + '"><div class="nb-gut">' + lbl + '</div><div class="nb-main">' + body + (outs ? '<div class="nb-outs">' + outs + '</div>' : '') + '</div>' +
      '<div class="nb-act"><button title="Run (Shift+Enter)" onclick="nbRun(\'' + c.id + '\')">&#9654;</button><button title="Move up" onclick="nbMove(\'' + c.id + '\',-1)">&uarr;</button><button title="Move down" onclick="nbMove(\'' + c.id + '\',1)">&darr;</button>' +
      '<button title="Switch code/markdown" onclick="nbType(\'' + c.id + '\')">' + (c.type === 'code' ? 'MD' : 'Py') + '</button><button title="Delete" onclick="nbDel(\'' + c.id + '\')">&times;</button></div></div>';
  }
  function renderCell(c) {
    var el = document.getElementById('nbcell-' + c.id); if (!el) return renderCells();
    var keep = document.getElementById('nbta-' + c.id), sel = keep && document.activeElement === keep ? [keep.selectionStart, keep.selectionEnd] : null;
    var t = document.createElement('div'); t.innerHTML = cellHtml(c); el.replaceWith(t.firstChild);
    if (sel) { var ta = document.getElementById('nbta-' + c.id); if (ta) { ta.focus(); ta.setSelectionRange(sel[0], sel[1]); } }
  }
  function renderCells() {
    var r = document.getElementById('nbCells'); if (!r) return;
    r.innerHTML = NB.cells.map(cellHtml).join('') + '<div class="nb-add"><button onclick="nbAdd(\'code\')">+ Code</button><button onclick="nbAdd(\'markdown\')">+ Markdown</button></div>';
  }

  window.nbInput = function (id, ta) { var c = cellById(id); if (c) { c.src = ta.value; ta.rows = Math.max(3, Math.min(18, ta.value.split('\n').length + 1)); nbSaveSoon(); } };
  window.nbKey = function (ev, id) {
    if (ev.key === 'Enter' && ev.shiftKey) { ev.preventDefault(); runCell(id); var i = NB.cells.findIndex(function (c) { return c.id === id; }); if (i === NB.cells.length - 1) nbAdd('code'); else { var n = document.getElementById('nbta-' + NB.cells[i + 1].id); if (n) n.focus(); } }
    else if (ev.key === 'Tab') { ev.preventDefault(); var t = ev.target, s = t.selectionStart; t.value = t.value.slice(0, s) + '    ' + t.value.slice(t.selectionEnd); t.selectionStart = t.selectionEnd = s + 4; nbInput(id, t); }
  };
  window.nbRun = runCell;
  window.nbEdit = function (id) { var c = cellById(id); if (c) { c.rendered = false; renderCell(c); var t = document.getElementById('nbta-' + id); if (t) t.focus(); } };
  window.nbAdd = function (type) { var c = newCell(type, ''); NB.cells.push(c); nbSaveSoon(); renderCells(); var t = document.getElementById('nbta-' + c.id); if (t) t.focus(); };
  window.nbDel = function (id) { if (NB.cells.length <= 1) { var c = cellById(id); c.src = ''; c.out = []; renderCells(); nbSaveSoon(); return; } NB.cells = NB.cells.filter(function (c) { return c.id !== id; }); NB.queue = NB.queue.filter(function (q) { return q !== id; }); nbSaveSoon(); renderCells(); };
  window.nbMove = function (id, dir) { var i = NB.cells.findIndex(function (c) { return c.id === id; }), j = i + dir; if (i < 0 || j < 0 || j >= NB.cells.length) return; var t = NB.cells[i]; NB.cells[i] = NB.cells[j]; NB.cells[j] = t; nbSaveSoon(); renderCells(); };
  window.nbType = function (id) { var c = cellById(id); if (!c) return; c.type = c.type === 'code' ? 'markdown' : 'code'; c.out = []; c.rendered = false; nbSaveSoon(); renderCell(c); };
  window.nbRunAll = function () { NB.cells.forEach(function (c) { if (c.type === 'code') { c.out = []; runCell(c.id); } else { c.rendered = true; } }); renderCells(); };
  window.nbRestart = function () {
    if (NB.kernel) NB.kernel.stop(); NB.kernel = null; NB.running = null; NB.queue = [];
    NB.cells.forEach(function (c) { c.out = []; c.n = null; }); _count = 0; renderCells(); setStatus('Kernel stopped. It starts again when you run a cell.');
  };
  window.nbInterrupt = function () { if (!NB.running) { toast('Nothing is running', 'ok'); return; } nbRestart(); toast('Stopped. The kernel was restarted (variables cleared).', 'ok'); };
  window.nbRename = function (v) { NB.name = (v || '').trim() || 'Untitled notebook'; nbSaveSoon(); };
  window.nbNew = function () { if (NB.cells.some(function (c) { return c.src.trim(); }) && !confirm('Start a new notebook? The current one stays only if you export it.')) return; nbRestart(); NB.name = 'Untitled notebook'; NB.nextId = 1; NB.cells = [newCell('code', '')]; nbSave(); mountNotebook(); };
  window.nbExport = function () {
    var nb = { nbformat: 4, nbformat_minor: 5, metadata: { kernelspec: { name: 'python3', display_name: 'Python 3 (NexGen)', language: 'python' }, language_info: { name: 'python' } },
      cells: NB.cells.map(function (c) { var src = c.src.split('\n').map(function (l, i, a) { return i < a.length - 1 ? l + '\n' : l; });
        return c.type === 'markdown' ? { cell_type: 'markdown', metadata: {}, source: src } : { cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: src }; }) };
    var a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(nb, null, 1)], { type: 'application/json' }));
    a.download = (NB.name.replace(/[^a-z0-9_-]+/gi, '_') || 'notebook') + '.ipynb'; document.body.appendChild(a); a.click(); a.remove();
  };
  window.nbImport = function (inp) {
    var f = inp.files && inp.files[0]; if (!f) return;
    var rd = new FileReader();
    rd.onload = function () {
      try {
        var d = JSON.parse(rd.result); if (!d || !Array.isArray(d.cells)) throw new Error('not a notebook');
        nbRestart(); NB.nextId = 1; NB.name = f.name.replace(/\.ipynb$/i, '');
        NB.cells = d.cells.map(function (c) { var s = Array.isArray(c.source) ? c.source.join('') : String(c.source || ''); return newCell(c.cell_type === 'markdown' ? 'markdown' : 'code', s); });
        if (!NB.cells.length) NB.cells = [newCell('code', '')];
        nbSave(); mountNotebook(); toast('Notebook imported', 'ok');
      } catch (e) { toast('Could not read that file: ' + e.message, 'err'); }
      inp.value = '';
    };
    rd.readAsText(f);
  };

  function ensureStyles() {
    if (document.getElementById('nbStyles')) return;
    var s = document.createElement('style'); s.id = 'nbStyles';
    s.textContent = '.nb-bar{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:12px}.nb-bar input.nb-name{background:var(--bg,#0A1628);color:#D0E8FF;border:1px solid var(--b,#1B3050);border-radius:6px;padding:6px 10px;font-family:var(--mono,monospace);font-size:11px;min-width:180px}' +
      '.nb-bar button{padding:6px 11px;background:transparent;color:#9CC4E4;border:1px solid var(--b,#1B3050);border-radius:6px;font-family:var(--mono,monospace);font-size:10px;cursor:pointer}.nb-bar button:hover{border-color:#00CFFF;color:#00CFFF}.nb-bar .nb-pri{background:rgba(0,207,255,.12);border-color:rgba(0,207,255,.4);color:#00CFFF}' +
      '#nbStatus{margin-left:auto;font-family:var(--mono,monospace);font-size:10px;color:#4A6C84}' +
      '.nb-cell{display:flex;gap:8px;margin-bottom:10px;border:1px solid var(--b,#1B3050);border-radius:8px;background:#0A1628;padding:8px}.nb-gut{width:44px;flex-shrink:0;font-family:var(--mono,monospace);font-size:10px;color:#4A6C84;padding-top:6px;text-align:right}' +
      '.nb-main{flex:1;min-width:0}.nb-ta{width:100%;box-sizing:border-box;background:#06101F;color:#D0E8FF;border:1px solid #14283F;border-radius:6px;padding:8px 10px;font-family:var(--mono,monospace);font-size:12px;line-height:1.5;resize:vertical;outline:none;white-space:pre;overflow:auto}.nb-ta:focus{border-color:#00CFFF}' +
      '.nb-md{padding:6px 4px;color:#D0E8FF;font-size:13px;line-height:1.6}.nb-outs{margin-top:6px;border-top:1px dashed #14283F;padding-top:6px}.nb-o{font-family:var(--mono,monospace);font-size:11px;white-space:pre-wrap;word-break:break-word;color:#C9D8E8}.nb-o-err{color:#F87171}.nb-o-val{color:#22D3A5}' +
      '.nb-act{display:flex;flex-direction:column;gap:3px}.nb-act button{width:26px;height:24px;background:transparent;color:#7A9CC4;border:1px solid #14283F;border-radius:5px;font-size:10px;cursor:pointer;font-family:var(--mono,monospace)}.nb-act button:hover{color:#00CFFF;border-color:#00CFFF}' +
      '.nb-add{display:flex;gap:8px;margin:4px 0 24px}.nb-add button{padding:6px 12px;background:transparent;color:#7A9CC4;border:1px dashed #1B3050;border-radius:6px;font-family:var(--mono,monospace);font-size:10px;cursor:pointer}' +
      '.nb-x{padding:5px 10px;background:transparent;color:#9CC4E4;border:1px solid #1B3050;border-radius:6px;font-family:var(--mono,monospace);font-size:10px;cursor:pointer}.nb-x:hover:not(:disabled){border-color:#00CFFF;color:#00CFFF}.nb-x:disabled{opacity:.5;cursor:default}.nb-danger{color:#F87171;border-color:rgba(248,113,113,.4)}.nb-pri2{background:rgba(139,92,246,.18);border-color:#8B5CF6;color:#D8C8FF}.nb-sel{background:#06101F;color:#D0E8FF;border:1px solid #1B3050;border-radius:6px;padding:5px 8px;font-size:11px}'+
      '.sh-wrap{display:flex;flex-direction:column;height:calc(100vh - 220px);min-height:360px;background:#050D1A;border:1px solid var(--b,#1B3050);border-radius:8px;overflow:hidden}.sh-out{flex:1;overflow:auto;padding:12px 14px;font-family:var(--mono,monospace);font-size:12px;line-height:1.55;color:#C9D8E8;white-space:pre-wrap;word-break:break-word}' +
      '.sh-out .e{color:#F87171}.sh-out .d{color:#4A6C84}.sh-out .p{color:#00CFFF}.sh-out .v{color:#22D3A5}.sh-in{display:flex;align-items:center;gap:8px;border-top:1px solid #14283F;padding:8px 12px}.sh-in span{color:#00CFFF;font-family:var(--mono,monospace);font-size:12px}.sh-in input{flex:1;background:transparent;border:none;outline:none;color:#EAF4FF;font-family:var(--mono,monospace);font-size:12px}';
    document.head.appendChild(s);
  }

  function mountNotebook() {
    var host = document.getElementById('nbRoot'); if (!host) return;
    ensureStyles();
    host.innerHTML = '<div class="nb-bar"><input class="nb-name" value="' + ex(NB.name) + '" onchange="nbRename(this.value)" aria-label="Notebook name"/>' +
      '<button class="nb-pri" onclick="nbRunAll()">&#9654; Run all</button><button onclick="nbInterrupt()">&#9632; Stop</button><button onclick="nbRestart()">&#8635; Restart kernel</button>' +
      '<button class="nb-pri" onclick="gpuToggle()">&#128421; GPU</button><button onclick="nbNew()">New</button><button onclick="nbExport()">Export .ipynb</button><button onclick="document.getElementById(\'nbImp\').click()">Import</button><input id="nbImp" type="file" accept=".ipynb,application/json" style="display:none" onchange="nbImport(this)"/>' +
      '<span id="nbStatus">Python starts when you run a cell</span></div><div id="nbBanner" style="display:none;margin-bottom:10px;padding:10px 12px;border:1px solid rgba(248,113,113,.4);border-radius:6px;color:#F87171;font-size:12px"></div><div id="nbGpu" style="display:none"></div><div id="nbCells"></div><div id="nbKernelHost" style="display:none"></div>';
    NB.kernel = null; NB.running = null; NB.queue = [];
    GPU.open = false;
    NB.cells.forEach(function (c) { if (c.type === 'markdown') c.rendered = true; });
    renderCells();
  }
  window.wbNotebookInit = function () {
    if (!NB.booted || NB.orgId !== (getActiveOrg() || {}).id) { NB.orgId = (getActiveOrg() || {}).id; nbLoad(); NB.booted = true; if (NB.kernel) { NB.kernel.stop(); NB.kernel = null; } }
    mountNotebook();
  };

  // ═════════════════════════════ GPU PANEL ═════════════════════════════
  // Runs in this page (never in notebook code), so a cell cannot start a GPU. Every start needs a click and a confirmation.
  var GPU = { open: false, jobs: [], datasets: [], types: [], typesErr: null, pick: {}, ds: '', tier: 'flash', msg: '', busy: false, boot: null };
  async function gApi(method, path, body) {
    var org = getActiveOrg(); if (!org) throw new Error('Select an organization first.');
    var token = await getSupabaseAccessToken(); if (!token) throw new Error('Your sign-in expired. Please sign in again.');
    var opts = { method: method, headers: { Authorization: 'Bearer ' + token } };
    if (body !== undefined) { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
    var r = await fetch(getBackendUrl() + '/api/organizations/' + encodeURIComponent(org.id) + path, opts), d = null;
    try { d = await r.json(); } catch (e) {}
    if (!r.ok) throw new Error((d && d.error) || ('Request failed (' + r.status + ')'));
    return d;
  }
  // ── Your RunPod account. GPUs for training and endpoints run in the customer's own RunPod account and RunPod bills them.
  var RPX = { st: { connected: false, last4: null, account: null }, loaded: false, busy: false, msg: '' };
  window.RPX = RPX;
  window.nxRunpodLoad = async function () { try { RPX.st = await gApi('GET', '/integrations/runpod'); RPX.msg = ''; } catch (e) { RPX.msg = e.message; } RPX.loaded = true; };
  window.nxRunpodCard = function (rerender) {
    var c = RPX.st.connected;
    return '<div style="border:1px solid #1B3050;border-radius:8px;background:#06101F;padding:12px;margin:8px 0 12px"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><b style="color:#D0E8FF;font-size:13px">Your RunPod account</b>' +
      '<span style="font-size:11px;color:' + (c ? '#22D3A5' : '#F59E0B') + '">' + (c ? 'Connected (key ending ' + ex(RPX.st.last4) + (RPX.st.account ? ', ' + ex(RPX.st.account) : '') + ')' : 'Not connected: required to start a GPU') + '</span><span style="margin-left:auto"></span>' +
      (c ? '<button class="nb-x nb-danger" onclick="nxRunpodRemove(' + (rerender || 'null') + ')">Disconnect</button>' : '') + '</div>' +
      '<div style="color:#7A9CC4;font-size:11px;line-height:1.6;margin:6px 0 8px">GPUs for training and endpoints run in your own RunPod account and RunPod bills you directly at its own prices. They do not use NexGen credits. Add funds in RunPod, then paste an API key from RunPod under Settings &gt; API Keys. A restricted key with Pods access is enough. The key is stored encrypted and is only used to start and stop your pods. A GPU keeps billing on RunPod until you stop it.</div>' +
      (RPX.msg ? '<div style="color:#F87171;font-size:12px;margin-bottom:6px">' + ex(RPX.msg) + '</div>' : '') +
      '<div style="display:flex;gap:8px"><input id="rpKey" type="password" autocomplete="off" placeholder="' + (c ? 'Paste a new key to replace it' : 'RunPod API key') + '" style="flex:1;background:#0A1628;color:#D0E8FF;border:1px solid #1B3050;border-radius:6px;padding:7px 10px;font-size:12px"/><button class="nb-x nb-pri2" ' + (RPX.busy ? 'disabled' : '') + ' onclick="nxRunpodSave(' + (rerender || 'null') + ')">Save key</button></div></div>';
  };
  window.nxRunpodSave = async function (after) {
    var el = document.getElementById('rpKey'), k = el && el.value.trim(); if (!k) { toast('Paste your RunPod API key', 'err'); return; }
    RPX.busy = true; RPX.msg = '';
    try { RPX.st = await gApi('PUT', '/integrations/runpod', { api_key: k }); toast('RunPod account connected', 'ok'); } catch (e) { RPX.msg = e.message; }
    RPX.busy = false; if (typeof after === 'function') after(); else { gpuRender(); if (window.epLoad) window.epLoad(); }
  };
  window.nxRunpodRemove = async function (after) {
    if (!confirm('Disconnect your RunPod account? You will not be able to start GPUs until you connect one again.')) return;
    try { RPX.st = await gApi('DELETE', '/integrations/runpod'); RPX.msg = ''; } catch (e) { RPX.msg = e.message; }
    if (typeof after === 'function') after(); else { gpuRender(); if (window.epLoad) window.epLoad(); }
  };
  function gMoney(g) { var v = g.price_per_hr || g.price_per_hr_secure || g.price_per_hr_community || 0; return '$' + Number(v).toFixed(2) + '/hr'; }
  async function gpuLoad() {
    GPU.msg = ''; GPU.typesErr = null;
    try { GPU.jobs = await gApi('GET', '/training-jobs'); } catch (e) { GPU.jobs = []; GPU.msg = e.message; }
    try { GPU.datasets = await gApi('GET', '/datasets'); } catch (e) { GPU.datasets = []; }
    await window.nxRunpodLoad();
    if (RPX.st.connected) { try { GPU.types = await gApi('GET', '/training-jobs/gpu-types'); } catch (e) { GPU.types = []; GPU.typesErr = e.message; } } else { GPU.types = []; }
    if (!GPU.ds && GPU.datasets[0]) GPU.ds = GPU.datasets[0].id;
    gpuRender();
  }
  function gpuRender() {
    var el = document.getElementById('nbGpu'); if (!el) return;
    if (!GPU.open) { el.style.display = 'none'; return; }
    el.style.display = '';
    var h = '<div style="border:1px solid #8B5CF6;border-radius:8px;background:#0A1628;padding:14px;margin-bottom:14px">' +
      '<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px"><b style="color:#D0E8FF;font-size:13px">GPU for training</b><span style="font-family:var(--mono,monospace);font-size:10px;color:#F59E0B">Starting a GPU bills your own RunPod account until you stop it.</span><button class="nb-x" style="margin-left:auto" onclick="gpuToggle()">Close</button></div>';
    h += window.nxRunpodCard();
    if (GPU.msg) h += '<div style="color:#F87171;font-size:12px;margin:6px 0">' + ex(GPU.msg) + '</div>';
    if (GPU.typesErr && RPX.st.connected) h += '<div style="color:#F87171;font-size:12px;margin:6px 0">Could not load GPU types: ' + ex(GPU.typesErr) + '' + '</div>';
    if (!GPU.datasets.length && !GPU.jobs.length) h += '<div style="color:#9CC4E4;font-size:12px;margin:8px 0">No datasets or training jobs yet. Upload a dataset in Model Training first, then come back here to create a job and start a GPU.</div>';
    // create job
    if (GPU.datasets.length) {
      h += '<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:8px 0"><span style="color:#7A9CC4;font-size:11px">New job from</span><select id="gDs" class="nb-sel" onchange="GPUX.ds=this.value">' +
        GPU.datasets.map(function (d) { return '<option value="' + ex(d.id) + '"' + (d.id === GPU.ds ? ' selected' : '') + '>' + ex(d.name) + '</option>'; }).join('') + '</select>' +
        '<select id="gTier" class="nb-sel" onchange="GPUX.tier=this.value"><option value="flash"' + (GPU.tier === 'flash' ? ' selected' : '') + '>Flash</option><option value="pro"' + (GPU.tier === 'pro' ? ' selected' : '') + '>Pro</option></select>' +
        '<button class="nb-x" ' + (GPU.busy ? 'disabled' : '') + ' onclick="gpuCreate()">Create job</button></div>';
    }
    // jobs
    h += GPU.jobs.map(function (j) {
      var active = j.runpod_pod_id && !j.gpu_terminated_at;
      var line = '<div style="border:1px solid #14283F;border-radius:6px;padding:8px 10px;margin-top:8px"><div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap"><b style="color:#D0E8FF;font-size:12px">' + ex(j.name) + '</b><span style="color:#7A9CC4;font-size:11px">' + ex(j.base_tier) + ' &middot; ' + ex(j.status) + (active ? ' &middot; GPU running' + (j.cost_per_hr ? ' $' + Number(j.cost_per_hr).toFixed(2) + '/hr' : '') : '') + '</span><span style="margin-left:auto"></span>';
      if (active) line += '<button class="nb-x" onclick="wbSection(\'jupyter\',document.getElementById(\'wbBtnJupyter\'))">Open JupyterLab</button> <button class="nb-x nb-danger" ' + (GPU.busy ? 'disabled' : '') + ' onclick="gpuStop(\'' + j.id + '\')">Stop GPU</button>';
      else if (!j.gpu_terminated_at) line += '<button class="nb-x" onclick="gpuPick(\'' + j.id + '\')">' + (GPU.pickJob === j.id ? 'Choose a GPU below' : 'Start GPU') + '</button>';
      else line += '<span style="color:#4A6C84;font-size:11px">GPU stopped</span>';
      line += '</div>';
      if (GPU.pickJob === j.id && !active) {
        line += '<div style="margin-top:8px">' + (GPU.types.length ? GPU.types.map(function (g) {
          return '<label style="display:flex;gap:8px;align-items:center;padding:5px 8px;border:1px solid ' + (GPU.pick[j.id] === g.id ? '#00CFFF' : '#14283F') + ';border-radius:5px;margin-bottom:4px;cursor:pointer;font-size:12px;color:#D0E8FF"><input type="radio" name="g-' + j.id + '" ' + (GPU.pick[j.id] === g.id ? 'checked ' : '') + 'onchange="GPUX.pick[\'' + j.id + '\']=\'' + ex(g.id).replace(/'/g, '') + '\';gpuRender()"/> ' + ex(g.name) + ' (' + ex(g.memory_gb) + ' GB)<span style="margin-left:auto;color:#00CFFF">' + gMoney(g) + '</span></label>';
        }).join('') + '<button class="nb-x nb-pri2" ' + (GPU.pick[j.id] && !GPU.busy ? '' : 'disabled') + ' onclick="gpuStart(\'' + j.id + '\')">Confirm and start GPU</button>' : '<div style="color:#F87171;font-size:12px">No GPU types available.' + (GPU.typesErr ? ' ' + ex(GPU.typesErr) : '') + '</div>') + '</div>';
      }
      return line + '</div>';
    }).join('');
    if (GPU.boot) h += '<div style="margin-top:10px;color:#22D3A5;font-size:12px">GPU started. Run this on the GPU machine to fetch the training config (also copied to your clipboard):</div><pre style="white-space:pre-wrap;word-break:break-all;background:#06101F;border:1px solid #14283F;border-radius:6px;padding:8px;color:#C9D8E8;font-size:11px">' + ex(GPU.boot) + '</pre>';
    h += '</div>';
    el.innerHTML = h;
  }
  window.GPUX = GPU; window.gpuRender = gpuRender; window.nxApi = gApi;
  window.gpuToggle = function () { GPU.open = !GPU.open; GPU.boot = null; if (GPU.open) { GPU.msg = ''; gpuRender(); gpuLoad(); } else gpuRender(); };
  window.gpuPick = function (id) { GPU.pickJob = GPU.pickJob === id ? null : id; gpuRender(); };
  window.gpuCreate = async function () {
    if (!GPU.ds) return; GPU.busy = true; GPU.msg = '';
    try { await gApi('POST', '/training-jobs', { dataset_id: GPU.ds, base_tier: GPU.tier }); toast('Training job created', 'ok'); }
    catch (e) { GPU.msg = e.message; }
    GPU.busy = false; await gpuLoad();
  };
  window.gpuStart = async function (jobId) {
    var g = GPU.types.filter(function (t) { return t.id === GPU.pick[jobId]; })[0]; if (!g) return;
    if (!confirm('Start a real ' + g.name + ' GPU now at about ' + gMoney(g) + '?\nRunPod bills your own RunPod account from the moment it starts until you click Stop GPU.')) return;
    GPU.busy = true; GPU.msg = ''; gpuRender();
    try { var d = await gApi('POST', '/training-jobs/' + encodeURIComponent(jobId) + '/provision-gpu', { gpu_type_id: g.id }); GPU.boot = d.bootstrap_command || null; GPU.pickJob = null; if (GPU.boot && navigator.clipboard) navigator.clipboard.writeText(GPU.boot).catch(function () {}); toast('GPU started', 'ok'); }
    catch (e) { GPU.msg = e.message; }
    GPU.busy = false; await gpuLoad();
  };
  window.gpuStop = async function (jobId) {
    if (!confirm('Stop this GPU now? Billing on RunPod stops.')) return;
    GPU.busy = true; GPU.msg = ''; gpuRender();
    try { await gApi('POST', '/training-jobs/' + encodeURIComponent(jobId) + '/terminate-gpu', {}); toast('GPU stopped', 'ok'); }
    catch (e) { GPU.msg = e.message; }
    GPU.busy = false; await gpuLoad();
  };

  // ═════════════════════════════ JUPYTERLAB (on the GPU) ═════════════════════════════
  var JL = { jobs: [], sel: '', info: null, timer: null, loadedFor: null, msg: '', tool: 'lab', codeLoaded: false };
  function jlEl() { return document.getElementById('jlRoot'); }
  async function jlLoad() {
    try { var all = await gApi('GET', '/training-jobs'); JL.jobs = all.filter(function (j) { return j.runpod_pod_id && !j.gpu_terminated_at; }); }
    catch (e) { JL.jobs = []; JL.msg = e.message; }
    if (!JL.jobs.some(function (j) { return j.id === JL.sel; })) { JL.sel = JL.jobs[0] ? JL.jobs[0].id : ''; JL.info = null; JL.loadedFor = null; }
    jlRender(); jlPoll();
  }
  async function jlPoll() {
    clearTimeout(JL.timer);
    if (!JL.sel || !document.getElementById('jlRoot')) return;
    try { JL.info = await gApi('GET', '/training-jobs/' + encodeURIComponent(JL.sel) + '/jupyter'); JL.msg = ''; }
    catch (e) { JL.info = null; JL.msg = e.message; }
    jlRender();
    var view = document.getElementById('wb-jupyter');
    if (view && view.classList.contains('active') && !(JL.info && JL.info.ready)) JL.timer = setTimeout(jlPoll, 5000);
  }
  function jlRender() {
    var el = jlEl(); if (!el) return;
    if (!JL.jobs.length) {
      el.innerHTML = '<div style="border:1px solid #1B3050;border-radius:8px;background:#0A1628;padding:20px;max-width:640px"><div style="color:#D0E8FF;font-size:14px;font-weight:600;margin-bottom:6px">No GPU is running</div>' +
        '<div style="color:#9CC4E4;font-size:12px;line-height:1.7;margin-bottom:14px">JupyterLab runs on a GPU machine you start in Model Training. It has a file browser, notebooks, a real terminal, <code>pip install</code> and PyTorch. The GPU is charged to your organization\'s credit balance by the hour, and it stops by itself when your credit runs out.</div>' +
        (JL.msg ? '<div style="color:#F87171;font-size:12px;margin-bottom:10px">' + ex(JL.msg) + '</div>' : '') +
        '<button class="nb-x nb-pri2" onclick="wbSection(\'train\',document.getElementById(\'wbBtnTrain\'))">Start a GPU in Model Training</button> <button class="nb-x" onclick="jlLoad()">Refresh</button></div>';
      return;
    }
    var job = JL.jobs.filter(function (j) { return j.id === JL.sel; })[0] || JL.jobs[0], inf = JL.info;
    var bar = '<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px"><select class="nb-sel" onchange="jlPick(this.value)">' + JL.jobs.map(function (j) { return '<option value="' + ex(j.id) + '"' + (j.id === JL.sel ? ' selected' : '') + '>' + ex(j.name) + '</option>'; }).join('') + '</select>' +
      '<span style="color:#7A9CC4;font-size:11px">' + ex(job.gpu_type_id || '') + (inf && inf.cost_per_hr ? ' &middot; $' + Number(inf.cost_per_hr).toFixed(2) + '/hr, billed by RunPod' : '') + '</span><span style="margin-left:auto"></span>' +
      (inf && inf.ready ? '<button class="nb-x' + (JL.tool === 'lab' ? ' nb-pri2' : '') + '" onclick="jlTool(\'lab\')">JupyterLab</button><button class="nb-x' + (JL.tool === 'code' ? ' nb-pri2' : '') + '" onclick="jlTool(\'code\')">VS Code</button>' : '') +
      (inf && inf.url ? '<button class="nb-x" onclick="window.open(JL.tool===\'code\'&&JL.info.vscode_url?JL.info.vscode_url:JL.info.url,\'_blank\',\'noopener\')">Open in new tab</button>' : '') +
      '<button class="nb-x" onclick="jlLoad()">Refresh</button><button class="nb-x nb-danger" onclick="jlStop()">Stop GPU</button></div>';
    var body;
    if (JL.msg) body = '<div style="color:#F87171;font-size:12px;margin:8px 0">' + ex(JL.msg) + '</div>';
    else if (!inf || !inf.ready) body = '<div style="border:1px dashed #1B3050;border-radius:8px;padding:28px;color:#9CC4E4;font-size:13px;text-align:center">Starting JupyterLab on your GPU. This usually takes 1 to 3 minutes the first time&hellip;<div style="color:#4A6C84;font-size:11px;margin-top:6px">This page checks every few seconds.</div></div>';
    else {
      if (JL.loadedFor !== inf.url) { JL.loadedFor = inf.url; JL.frameUrl = inf.url; JL.codeLoaded = false; }
      var fs = 'width:100%;height:calc(100vh - 300px);min-height:480px;border:1px solid #1B3050;border-radius:8px;background:#fff';
      body = '<iframe id="jlFrame" src="' + ex(JL.frameUrl) + '" referrerpolicy="no-referrer" allow="clipboard-read; clipboard-write" style="' + fs + (JL.tool === 'lab' ? '' : ';display:none') + '"></iframe>' +
        '<iframe id="jlCode" ' + (JL.codeLoaded ? 'src="' + ex(inf.vscode_url || '') + '" ' : '') + 'referrerpolicy="no-referrer" allow="clipboard-read; clipboard-write" style="' + fs + (JL.tool === 'code' ? '' : ';display:none') + '"></iframe>' +
        '<div style="color:#4A6C84;font-size:11px;margin-top:6px">VS Code (with Python and Jupyter notebook support) opens the same files as JupyterLab. The first time, it needs a minute to install. If a window stays blank or asks you to sign in, use Open in new tab.</div>';
    }
    // keep the iframe element (and the user's session in it) alive across refreshes
    var cur = document.getElementById('jlFrame');
    if (cur && inf && inf.ready && JL.frameUrl === inf.url) { var barEl = document.getElementById('jlBar'); if (barEl) barEl.innerHTML = bar; return; }
    el.innerHTML = '<div id="jlBar">' + bar + '</div>' + body;
  }
  window.JLX = JL; window.jlLoad = jlLoad;
  window.jlTool = function (t) {
    JL.tool = t;
    var a = document.getElementById('jlFrame'), c = document.getElementById('jlCode');
    if (t === 'code' && c && !c.getAttribute('src') && JL.info && JL.info.vscode_url) { c.src = JL.info.vscode_url; JL.codeLoaded = true; }
    if (a) a.style.display = t === 'lab' ? '' : 'none';
    if (c) c.style.display = t === 'code' ? '' : 'none';
    var bar = document.getElementById('jlBar'); if (bar) jlRender();
  };
  window.jlPick = function (id) { JL.sel = id; JL.info = null; JL.loadedFor = null; JL.frameUrl = null; jlRender(); jlPoll(); };
  window.jlStop = async function () {
    if (!JL.sel || !confirm('Stop this GPU now? JupyterLab closes and billing on RunPod stops. Files on the GPU machine are deleted unless you saved them elsewhere.')) return;
    try { await gApi('POST', '/training-jobs/' + encodeURIComponent(JL.sel) + '/terminate-gpu', {}); toast('GPU stopped', 'ok'); } catch (e) { toast(e.message, 'err'); }
    JL.sel = ''; JL.info = null; JL.loadedFor = null; JL.frameUrl = null; jlLoad();
  };
  window.wbJupyterInit = function () { jlLoad(); };

  // ═════════════════════════════ SHELL ═════════════════════════════
  var SH = { kernel: null, hist: [], hi: 0, queue: [], running: false, busyCb: null, booted: false };
  function shPrint(text, cls) { var o = document.getElementById('shOut'); if (!o) return; var d = document.createElement('div'); if (cls) d.className = cls; d.textContent = text; o.appendChild(d); o.scrollTop = o.scrollHeight; }
  function shKernel() {
    if (SH.kernel && SH.kernel.state !== 'dead') return SH.kernel;
    var host = document.getElementById('shKernelHost');
    SH.kernel = new Kernel(host, { api: nxBridge, onEvent: shEvent });
    shPrint('Starting Python…', 'd'); return SH.kernel;
  }
  function shEvent(d) {
    if (d.t === 'ready') { shPrint('Python ready.', 'd'); shNext(); return; }
    if (d.t === 'status') { return; }
    if (d.t === 'fatal') { shPrint(d.x, 'e'); SH.running = false; SH.queue = []; return; }
    if (d.t === 'out') shPrint(d.x); else if (d.t === 'err' || d.t === 'error') shPrint(d.x, 'e'); else if (d.t === 'value') shPrint(d.x, 'v');
    else if (d.t === 'done') { SH.running = false; shNext(); }
  }
  function shNext() { if (SH.running || !SH.queue.length || !SH.kernel || SH.kernel.state === 'starting') return; var code = SH.queue.shift(); SH.running = true; SH.kernel.run('sh', code); }
  function shPython(code) { shKernel(); SH.queue.push(code); shNext(); }

  function fmtTable(rows, cols) {
    if (!rows.length) return '(none)';
    var w = cols.map(function (c) { return Math.max(c.length, Math.min(40, Math.max.apply(null, rows.map(function (r) { return String(r[c] == null ? '' : r[c]).length; })))); });
    function line(vals) { return vals.map(function (v, i) { v = String(v == null ? '' : v); return (v.length > 40 ? v.slice(0, 39) + '…' : v).padEnd(w[i]); }).join('  '); }
    return [line(cols), line(cols.map(function (c, i) { return '-'.repeat(w[i]); }))].concat(rows.map(function (r) { return line(cols.map(function (c) { return r[c]; })); })).join('\n');
  }
  function parseArgs(s) { var out = [], re = /"([^"]*)"|'([^']*)'|(\S+)/g, m; while ((m = re.exec(s))) out.push(m[1] != null ? m[1] : m[2] != null ? m[2] : m[3]); return out; }
  function flag(a, name) { var i = a.indexOf('--' + name); return i >= 0 && i + 1 < a.length ? a[i + 1] : null; }
  async function shNexgen(args) {
    var sub = args[0], act = args[1];
    function need(r) { if (!r.ok) throw new Error(r.status + ': ' + ((r.data && r.data.error) || 'request failed')); return r.data; }
    if (!sub || sub === 'help') { shPrint('nexgen datasets ls\nnexgen jobs ls\nnexgen jobs create --dataset ID [--tier flash|pro] [--name NAME]\nnexgen gpus\nnexgen credits\nnexgen usage\nnexgen chat "your question" [--model nexgen-pro-v1]', 'd'); return; }
    if (sub === 'datasets') { var d = need(await nxBridge('GET', '/datasets')); shPrint(fmtTable(d.map(function (x) { return { id: x.id, name: x.name, rows: x.row_count, type: x.source_type }; }), ['id', 'name', 'rows', 'type'])); return; }
    if (sub === 'jobs' && (!act || act === 'ls')) { var j = need(await nxBridge('GET', '/training-jobs')); shPrint(fmtTable(j.map(function (x) { return { id: x.id, name: x.name, tier: x.base_tier, status: x.status, gpu: x.gpu_type_id || '' }; }), ['id', 'name', 'tier', 'status', 'gpu'])); return; }
    if (sub === 'jobs' && act === 'create') {
      var ds = flag(args, 'dataset'); if (!ds) throw new Error('usage: nexgen jobs create --dataset ID [--tier flash|pro] [--name NAME]');
      var b = { dataset_id: ds, base_tier: flag(args, 'tier') || 'flash' }; if (flag(args, 'name')) b.name = flag(args, 'name');
      var c = need(await nxBridge('POST', '/training-jobs', JSON.stringify(b))); shPrint('Created job ' + c.id + ' (' + c.status + '). Start its GPU from Workbench > Model Training.', 'v'); return;
    }
    if (sub === 'gpus') { var g = need(await nxBridge('GET', '/training-jobs/gpu-types')); shPrint(fmtTable(g.map(function (x) { return { id: x.id, name: x.name, gb: x.memory_gb, secure_hr: x.price_per_hr_secure, community_hr: x.price_per_hr_community }; }), ['id', 'name', 'gb', 'secure_hr', 'community_hr'])); return; }
    if (sub === 'credits') { var cr = need(await nxBridge('GET', '/credits')); shPrint('Balance: $' + Number(cr.balance).toFixed(2) + '   Spend (30 days): $' + Number(cr.spend_30d || 0).toFixed(2)); return; }
    if (sub === 'usage') { var u = need(await nxBridge('GET', '/usage-limits')); shPrint('Plan: ' + u.plan + '\n' + (u.windows || []).map(function (w) { return w.name + ': ' + w.used + '/' + w.limit + ' points, resets ' + w.resetsAt; }).join('\n')); return; }
    if (sub === 'chat') {
      var model = flag(args, 'model') || 'nexgen-flash-v1', i = args.indexOf('--model'), words = args.slice(1); if (i > 0) words.splice(i - 1, 2);
      var prompt = words.join(' '); if (!prompt) throw new Error('usage: nexgen chat "your question"');
      var r = need(await nxBridge('POST', '/chat', JSON.stringify({ model: model, max_tokens: 512, messages: [{ role: 'user', content: prompt }] })));
      shPrint((r.choices && r.choices[0] && r.choices[0].message && r.choices[0].message.content) || (r.content && r.content[0] && r.content[0].text) || JSON.stringify(r)); return;
    }
    throw new Error('unknown command. Try: nexgen help');
  }
  async function shRun(line) {
    shPrint('$ ' + line, 'p');
    var t = line.trim(); if (!t) return;
    SH.hist.push(t); SH.hi = SH.hist.length;
    try {
      if (t === 'clear' || t === 'cls') { document.getElementById('shOut').innerHTML = ''; return; }
      if (t === 'help') { shPrint('Commands:\n  nexgen ...       platform commands (type: nexgen help)\n  py <code>        run one line of Python\n  reset            restart the Python session\n  clear            clear the screen\n\nAnything else is treated as Python and runs in a real Python session that keeps its variables.\nUse await for nexgen calls, e.g.  await nexgen.datasets()', 'd'); return; }
      if (t === 'reset') { if (SH.kernel) SH.kernel.stop(); SH.kernel = null; SH.queue = []; SH.running = false; shPrint('Python session restarted.', 'd'); return; }
      if (/^nexgen(\s|$)/.test(t)) { await shNexgen(parseArgs(t).slice(1)); return; }
      if (/^(ls|cd|cat|rm|mkdir|sudo|apt|pip|npm|git|curl|wget|bash|sh)\b/.test(t)) { shPrint('This terminal runs Python and nexgen commands. It is not a Linux shell. For packages use: import micropip; await micropip.install("name")', 'd'); return; }
      shPython(t.replace(/^py\s+/, ''));
    } catch (e) { shPrint(e.message, 'e'); }
  }
  window.shKey = function (ev) {
    var inp = ev.target;
    if (ev.key === 'Enter') { var v = inp.value; inp.value = ''; shRun(v); }
    else if (ev.key === 'ArrowUp') { ev.preventDefault(); if (SH.hi > 0) inp.value = SH.hist[--SH.hi] || ''; }
    else if (ev.key === 'ArrowDown') { ev.preventDefault(); if (SH.hi < SH.hist.length - 1) inp.value = SH.hist[++SH.hi]; else { SH.hi = SH.hist.length; inp.value = ''; } }
  };
  window.wbShellInit = function () {
    var host = document.getElementById('shRoot'); if (!host) return;
    ensureStyles();
    if (!host.firstChild) {
      host.innerHTML = '<div class="sh-wrap"><div class="sh-out" id="shOut"></div><div class="sh-in"><span>&gt;</span><input id="shIn" autocomplete="off" spellcheck="false" placeholder="python or: nexgen datasets ls" onkeydown="shKey(event)"/></div></div><div id="shKernelHost" style="display:none"></div>';
      shPrint('NexGen Terminal. Python runs for real in a sandbox in your browser (variables persist).', 'd');
      shPrint('Type  help  for commands, or  nexgen datasets ls  to see your data.', 'd');
    }
    var i = document.getElementById('shIn'); if (i) i.focus();
  };
})();
