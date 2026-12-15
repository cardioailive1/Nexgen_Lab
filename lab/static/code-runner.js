/* NexGen Code Runner - runs model-written code in the browser and previews websites.
 *
 *  - HTML/CSS/JS  -> live preview in a sandboxed iframe (inline, resizable, full-screen, download)
 *  - JavaScript   -> runs in a Web Worker inside a sandboxed iframe (killable), console output captured
 *  - Python       -> runs in-browser via Pyodide in the same kind of worker (runtime loaded from the jsDelivr CDN on first use)
 *  - Every code box is editable; Run re-runs it; on an error, "Ask model to fix" sends the error back.
 *
 * Safety: every execution happens in an <iframe sandbox="allow-scripts"> WITHOUT allow-same-origin,
 * so model-written code gets a throw-away null origin and cannot read the Lab/console page,
 * its cookies, localStorage or tokens. Nothing here runs on any server.
 *
 * Public API (window.NexGenRunner):
 *   extractBlocks(text)            -> [{lang, code, complete}]   fenced code blocks
 *   runnableBlocks(text)           -> block state objects worth mounting (html/css/js/python)
 *   mount(hostEl, blocks, {onFix}) -> renders the panels into hostEl
 */
(function () {
  'use strict';

  var PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js';
  var JS_TIMEOUT_MS = 15000, PY_TIMEOUT_MS = 90000;
  var LANG_ALIASES = { js: 'javascript', javascript: 'javascript', mjs: 'javascript', py: 'python', python: 'python', python3: 'python', html: 'html', htm: 'html', css: 'css' };

  // ── one-time styles (self-contained so both pages look right) ───────────────
  function ensureStyles() {
    if (document.getElementById('nxr-styles')) return;
    var s = document.createElement('style'); s.id = 'nxr-styles';
    s.textContent =
      '.nxr{margin:10px 0;border:1px solid #26324a;border-radius:8px;background:#0b1220;color:#d6e2f5;overflow:hidden;font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}' +
      '.nxr-bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:6px 8px;background:#101a2e;border-bottom:1px solid #26324a}' +
      '.nxr-title{flex:1;min-width:90px;color:#8aa0c2;font-size:10px;letter-spacing:.08em;text-transform:uppercase}' +
      '.nxr-btn{background:#16233b;color:#d6e2f5;border:1px solid #2c3d5e;border-radius:5px;padding:3px 9px;font:inherit;font-size:11px;cursor:pointer}' +
      '.nxr-btn:hover{border-color:#38bdf8}.nxr-btn.on{background:#0e7490;border-color:#38bdf8}' +
      '.nxr-btn.run{background:#0369a1;border-color:#38bdf8;font-weight:600}.nxr-btn[disabled]{opacity:.5;cursor:default}' +
      '.nxr-btn.fix{background:#7c2d12;border-color:#fb923c}' +
      '.nxr-code{display:block;width:100%;box-sizing:border-box;min-height:90px;max-height:340px;resize:vertical;border:0;outline:0;padding:10px 12px;background:#0b1220;color:#7de8f8;font:inherit;white-space:pre;tab-size:2;overflow:auto}' +
      '.nxr-stage{background:#fff;display:flex;justify-content:center;border-top:1px solid #26324a}' +
      '.nxr-frame{border:0;background:#fff;width:100%;height:380px;display:block}' +
      '.nxr-out{margin:0;padding:8px 12px;border-top:1px solid #26324a;background:#060b16;max-height:220px;overflow:auto;white-space:pre-wrap;word-break:break-word}' +
      '.nxr-out .e{color:#fca5a5}.nxr-out .w{color:#fde68a}.nxr-out .s{color:#8aa0c2}.nxr-out .l{color:#d6e2f5}' +
      '.nxr-status{color:#8aa0c2;font-size:10px;padding:4px 12px;border-top:1px solid #26324a}' +
      '.nxr-warn{color:#fde68a;font-size:10px;padding:4px 12px;border-top:1px solid #26324a;background:#2a2108}' +
      '.nxr-full{position:fixed;inset:0;z-index:2147483000;background:rgba(3,7,18,.96);display:flex;flex-direction:column}' +
      '.nxr-full .nxr-bar{flex:0 0 auto}.nxr-full iframe{flex:1;width:100%;border:0;background:#fff}';
    document.head.appendChild(s);
  }

  // ── helpers ─────────────────────────────────────────────────────────────────
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function btn(label, cls, onClick) { var b = el('button', 'nxr-btn' + (cls ? ' ' + cls : ''), label); b.type = 'button'; b.addEventListener('click', onClick); return b; }
  function escScript(s) { return String(s).replace(/<\/(script)/gi, '<\\/$1').replace(/<!--/g, '<\\!--'); }
  function download(name, text, type) {
    var a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type: type || 'text/plain' })); a.download = name;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(function () { URL.revokeObjectURL(a.href); }, 3000);
  }
  function copy(text, b) {
    var done = function () { if (b) { var o = b.textContent; b.textContent = 'Copied'; setTimeout(function () { b.textContent = o; }, 1500); } };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, done); else done();
  }

  // ── extracting code blocks from a model reply ───────────────────────────────
  function extractBlocks(text) {
    var out = [], s = String(text || ''), re = /```([A-Za-z0-9_+-]*)[^\n]*\n([\s\S]*?)(```|$)/g, m;
    while ((m = re.exec(s)) !== null) {
      var lang = LANG_ALIASES[(m[1] || '').toLowerCase()] || (m[1] || '').toLowerCase();
      var code = m[2].replace(/\s+$/, '');
      if (!code.trim()) continue;
      if (!lang && /^\s*<(!doctype|html|head|body|div|section|main|style|script)/i.test(code)) lang = 'html';
      out.push({ lang: lang, code: code, complete: m[3] === '```' });
    }
    return out;
  }
  // Returns the state objects to mount: one "web" block (html + any css/js merged) and each standalone js/python block.
  function runnableBlocks(text) {
    var all = extractBlocks(text), res = [];
    var html = all.filter(function (b) { return b.lang === 'html'; })[0];
    var css = all.filter(function (b) { return b.lang === 'css'; }).map(function (b) { return b.code; }).join('\n');
    var js = all.filter(function (b) { return b.lang === 'javascript'; });
    if (html) {
      var st = { kind: 'web', lang: 'html', code: html.code, complete: html.complete, extraCss: css, extraJs: '' };
      var hasScript = /<script[\s>]/i.test(html.code);
      if (!hasScript && js.length) { st.extraJs = js.map(function (b) { return b.code; }).join('\n'); js = []; }
      if (/<style[\s>]|<link[^>]+stylesheet/i.test(html.code)) st.extraCss = '';
      res.push(st);
    }
    js.concat(all.filter(function (b) { return b.lang === 'python'; })).forEach(function (b) {
      res.push({ kind: 'code', lang: b.lang, code: b.code, complete: b.complete });
    });
    return res;
  }

  // ── sandbox plumbing ────────────────────────────────────────────────────────
  var listeners = {}, nextId = 1;
  window.addEventListener('message', function (ev) {
    var d = ev.data; if (!d || typeof d !== 'object' || !d.__nx) return;
    var h = listeners[d.__nx];
    if (!h) return;
    if (!h.frame.isConnected) { delete listeners[d.__nx]; return; }
    if (ev.source !== h.frame.contentWindow) return;     // only trust the frame we created
    h.cb(d);
  });

  function captureScript(id) {
    return '<script>(function(){var id=' + id + ';' +
      'function f(v){try{if(typeof v==="string")return v;if(v instanceof Error)return v.stack||v.message;return JSON.stringify(v,null,2)}catch(e){return String(v)}}' +
      'function send(t,x){try{parent.postMessage({__nx:id,type:t,text:x},"*")}catch(e){}}' +
      'window.__nxSend=send;' +
      '["log","info","debug","warn","error"].forEach(function(k){var o=console[k];console[k]=function(){send(k==="warn"?"warn":k==="error"?"error":"log",Array.prototype.map.call(arguments,f).join(" "));try{o.apply(console,arguments)}catch(e){}}});' +
      'window.addEventListener("error",function(e){send("error",(e.message||"Error")+(e.lineno?" (line "+e.lineno+")":""))});' +
      'window.addEventListener("unhandledrejection",function(e){var r=e.reason;send("error","Unhandled promise rejection: "+(r&&r.message||r))});' +
      '})();<\/script>';
  }
  function csp(policy) { return '<meta http-equiv="Content-Security-Policy" content="' + policy + '">'; }
  var CSP_JS = "default-src 'none'; script-src 'unsafe-inline' blob:; worker-src blob:; connect-src 'none'";
  var CSP_WEB = "default-src 'none'; script-src 'unsafe-inline' https:; style-src 'unsafe-inline' https:; img-src data: https:; font-src data: https:; media-src data: https:; connect-src 'none'";
  var CSP_PY = "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' blob: https://cdn.jsdelivr.net; worker-src blob:; connect-src https://cdn.jsdelivr.net";

  function webDoc(st, code, id) {
    var h = String(code);
    var inject = csp(CSP_WEB) + captureScript(id);
    if (st.extraCss) inject += '<style>' + st.extraCss.replace(/<\/style/gi, '<\\/style') + '</style>';
    var tail = st.extraJs ? '<script>' + escScript(st.extraJs) + '<\/script>' : '';
    if (!/<html[\s>]/i.test(h) && !/<!doctype/i.test(h)) h = '<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' + inject + '</head><body>' + h + tail + '</body></html>';
    else {
      h = /<head[^>]*>/i.test(h) ? h.replace(/<head[^>]*>/i, function (m) { return m + inject; }) : h.replace(/<html[^>]*>/i, function (m) { return m + '<head>' + inject + '</head>'; });
      if (tail) h = /<\/body>/i.test(h) ? h.replace(/<\/body>/i, tail + '</body>') : h + tail;
    }
    return h;
  }
  // JS and Python run inside a Web Worker that itself lives in the sandboxed iframe. A runaway loop can
  // therefore never freeze the page: on timeout the iframe is removed, which kills the worker.
  var WORKER_PRELUDE = 'function __f(v){try{if(typeof v==="string")return v;if(v instanceof Error)return v.stack||v.message;return JSON.stringify(v,null,2)}catch(e){return String(v)}}' +
    'function __send(t,x){self.postMessage({t:t,x:x})}' +
    '["log","info","debug","warn","error"].forEach(function(k){console[k]=function(){__send(k==="warn"?"warn":k==="error"?"error":"log",Array.prototype.map.call(arguments,__f).join(" "))}});' +
    'self.addEventListener("unhandledrejection",function(e){var r=e.reason;__send("error","Unhandled promise rejection: "+(r&&r.message||r))});';
  function safeJson(v) { return JSON.stringify(v).replace(/</g, '\\u003c').replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029'); }
  function workerDoc(id, workerSrc, policy) {
    return '<!DOCTYPE html><html><head><meta charset="utf-8">' + csp(policy) + '</head><body><script>(function(){var id=' + id + ',src=' + safeJson(workerSrc) + ';' +
      'function send(t,x){try{parent.postMessage({__nx:id,type:t,text:x},"*")}catch(e){}}' +
      'try{var w=new Worker(URL.createObjectURL(new Blob([src],{type:"text/javascript"})));' +
      'w.onmessage=function(e){var d=e.data||{};send(d.t,d.x)};' +
      'w.onerror=function(e){e.preventDefault();send("error",(e.message||"Script error")+(e.lineno>1?" (line "+(e.lineno-1)+")":""));send("done","")}}' +
      'catch(err){send("error","Your browser blocked the code sandbox: "+(err&&err.message||err));send("done","")}' +
      '})();<\/script></body></html>';
  }
  function jsDoc(code, id) {
    // prelude stays on line 1 so the user's line numbers are (reported line - 1)
    return workerDoc(id, WORKER_PRELUDE + '\n' + code + '\n;setTimeout(function(){__send("done","")},1200);', CSP_JS);
  }
  function pyDoc(code, id) {
    var body =
      'var CODE=' + safeJson(code) + ';' +
      '(async function(){try{' +
      '__send("status","Loading Python runtime (first run takes a few seconds)...");' +
      'try{importScripts("' + PYODIDE_URL + '")}catch(e){throw new Error("Could not download the Python runtime from cdn.jsdelivr.net. Check your internet connection, or whether an ad-blocker/firewall is blocking that site.")}' +
      'var py=await loadPyodide();py.setStdout({batched:function(s){__send("log",s)}});py.setStderr({batched:function(s){__send("error",s)}});' +
      'try{await py.loadPackagesFromImports(CODE)}catch(e){}' +
      '__send("status","Running...");await py.runPythonAsync(CODE);__send("done","")}' +
      'catch(e){var m=String(e&&e.message||e);var t=m.trim().split("\\n");var k=-1;' +
      'for(var i=0;i<t.length;i++){if(t[i].indexOf(\'File "<exec>"\')!==-1){k=i;break}}' +      // hide Pyodide-internal frames
      'var head=(k>0&&t[0].indexOf("Traceback")===0)?[t[0]]:[];' +
      'function hint(m){m=String(m);if(m.indexOf("Failed to fetch")>=0||m.indexOf("SSL is not supported")>=0||m.indexOf("NetworkError")>=0)return "\\n\\nHint: Python here runs in a locked-down browser sandbox with no internet access, so downloads and API calls are blocked (this is a security rule, not a bug in your code). Run code that calls outside servers in a terminal, or paste the data in as text.";if(m.indexOf("asyncio.run() cannot be called")>=0)return "\\n\\nHint: an event loop is already running here. Replace asyncio.run(main()) with: await main()";return ""}'+ 'var shown=k>=0?head.concat(t.slice(k)):t.slice(-6);__send("error",shown.join("\\n")+hint(m));__send("done","")}})();';
    return workerDoc(id, WORKER_PRELUDE + '\n' + body, CSP_PY);
  }

  function makeFrame(doc, id, cb) {
    var f = document.createElement('iframe');
    f.setAttribute('sandbox', 'allow-scripts allow-forms allow-modals allow-popups');   // NO allow-same-origin
    f.setAttribute('referrerpolicy', 'no-referrer');
    listeners[id] = { frame: f, cb: cb };
    f.srcdoc = doc;
    return f;
  }

  // ── panels ──────────────────────────────────────────────────────────────────
  var PY_NOTE = 'Note: this Python runs in a browser sandbox (Pyodide) with no internet access and no sockets, so aiohttp, requests and similar libraries cannot connect, and asyncio.run() fails because a loop is already running (use await main()). If the error is a network error, do not try another network library: say plainly that the code must be run in a terminal, and give a version that works on sample or pasted data.';
  function fixPrompt(lang, code, errText) {
    return 'The ' + (lang === 'html' ? 'web page' : lang) + ' code you wrote gave this problem when I ran it:\n\n' + errText +
      '\n\nHere is the code I ran:\n```' + lang + '\n' + code + '\n```\n\n' + (lang === 'python' ? PY_NOTE + '\n\n' : '') + 'Please fix it and reply with the complete corrected code in a single code block.';
  }
  function autoGrow(ta) { ta.style.height = 'auto'; ta.style.height = Math.min(340, Math.max(90, ta.scrollHeight + 4)) + 'px'; }

  function mountWeb(host, st, opts) {
    var root = el('div', 'nxr'), bar = el('div', 'nxr-bar');
    bar.appendChild(el('span', 'nxr-title', 'Website preview'));
    var stage = el('div', 'nxr-stage'), frame = null, errors = [], outEl = el('pre', 'nxr-out'), fixBtn = btn('Ask model to fix', 'fix', function () {
      opts && opts.onFix && opts.onFix(fixPrompt('html', ta.value, errors.join('\n')));
    });
    outEl.style.display = 'none'; fixBtn.style.display = 'none';
    var ta = el('textarea', 'nxr-code'); ta.value = st.code; ta.spellcheck = false; ta.style.display = 'none';
    ta.addEventListener('input', function () { st.code = ta.value; });
    var frameWidth = '100%';
    function refresh() {
      st.code = ta.value; errors = []; outEl.textContent = ''; outEl.style.display = 'none'; fixBtn.style.display = 'none';
      if (frame) { delete listeners[frame._nxid]; frame.remove(); }
      var id = nextId++;
      frame = makeFrame(webDoc(st, st.code, id), id, function (d) {
        if (d.type === 'error' || d.type === 'warn') {
          if (d.type === 'error') errors.push(d.text);
          var line = el('div', d.type === 'error' ? 'e' : 'w', d.text); outEl.appendChild(line); outEl.style.display = ''; if (errors.length) fixBtn.style.display = '';
        } else if (d.type === 'log') { outEl.appendChild(el('div', 'l', d.text)); outEl.style.display = ''; }
      });
      frame._nxid = id; frame.className = 'nxr-frame'; frame.style.width = frameWidth; stage.appendChild(frame);
    }
    function showTab(code) { ta.style.display = code ? '' : 'none'; stage.style.display = code ? 'none' : ''; tabCode.classList.toggle('on', code); tabPrev.classList.toggle('on', !code); if (code) autoGrow(ta); else refresh(); }
    var tabPrev = btn('Preview', 'on', function () { showTab(false); }), tabCode = btn('Code', '', function () { showTab(true); });
    bar.appendChild(tabPrev); bar.appendChild(tabCode);
    [['Mobile', '375px'], ['Tablet', '768px'], ['Desktop', '100%']].forEach(function (p) {
      bar.appendChild(btn(p[0], '', function () { frameWidth = p[1]; if (frame) frame.style.width = p[1]; if (ta.style.display !== 'none') showTab(false); }));
    });
    bar.appendChild(btn('Refresh', 'run', function () { showTab(false); }));
    bar.appendChild(btn('Full screen', '', function () {
      st.code = ta.value;
      var ov = el('div', 'nxr-full'), b2 = el('div', 'nxr-bar'), id = nextId++, ff = makeFrame(webDoc(st, st.code, id), id, function () {});
      b2.appendChild(el('span', 'nxr-title', 'Website preview - full screen'));
      b2.appendChild(btn('Close', 'run', function () { delete listeners[id]; ov.remove(); }));
      ov.appendChild(b2); ov.appendChild(ff); document.body.appendChild(ov);
    }));
    var cp = btn('Copy', '', function () { copy(ta.value, cp); });
    bar.appendChild(cp);
    bar.appendChild(btn('Download .html', '', function () { download('nexgen-website.html', webDoc({ extraCss: st.extraCss, extraJs: st.extraJs }, ta.value, 0).replace(/<meta http-equiv="Content-Security-Policy"[^>]*>/, '').replace(/<script>\(function\(\)\{var id=0;[\s\S]*?<\/script>/, ''), 'text/html'); }));
    root.appendChild(bar); root.appendChild(stage); root.appendChild(ta); root.appendChild(outEl);
    var act = el('div', 'nxr-status'); act.appendChild(fixBtn); root.appendChild(act);
    if (!st.complete) root.appendChild(el('div', 'nxr-warn', 'This reply looks cut off (the code block never closed), so the page may be incomplete. Ask the model to continue or raise max tokens.'));
    host.appendChild(root);
    refresh();
  }

  function mountCode(host, st, opts) {
    var langName = st.lang === 'python' ? 'Python' : 'JavaScript';
    var root = el('div', 'nxr'), bar = el('div', 'nxr-bar');
    bar.appendChild(el('span', 'nxr-title', langName + ' - runs in your browser' + (/python/i.test(langName) ? ' (no internet)' : '')));
    var ta = el('textarea', 'nxr-code'); ta.value = st.code; ta.spellcheck = false;
    ta.addEventListener('input', function () { st.code = ta.value; autoGrow(ta); });
    var out = el('pre', 'nxr-out'), status = el('div', 'nxr-status'), frame = null, timer = null, errors = [], running = false;
    var fixBtn = btn('Ask model to fix', 'fix', function () { opts && opts.onFix && opts.onFix(fixPrompt(st.lang, ta.value, errors.join('\n'))); });
    fixBtn.style.display = 'none'; out.style.display = 'none';
    var statusText = el('span', '', st._status || 'Not run yet.'); status.appendChild(statusText); status.appendChild(document.createTextNode(' ')); status.appendChild(fixBtn);
    function add(cls, text) { out.appendChild(el('div', cls, text)); out.style.display = ''; out.scrollTop = out.scrollHeight; }
    function finish(msg) {
      running = false; clearTimeout(timer); runBtn.disabled = false; statusText.textContent = msg; st._status = msg;
      st._out = out.textContent; fixBtn.style.display = errors.length ? '' : 'none';
    }
    function stop(msg) { if (frame) { delete listeners[frame._nxid]; frame.remove(); frame = null; } finish(msg); }
    var runBtn = btn('Run', 'run', function () {
      if (running) return;
      st.code = ta.value; errors = []; out.textContent = ''; out.style.display = 'none'; fixBtn.style.display = 'none';
      running = true; runBtn.disabled = true; statusText.textContent = 'Running...';
      if (frame) { delete listeners[frame._nxid]; frame.remove(); }
      var id = nextId++, isPy = st.lang === 'python';
      frame = makeFrame(isPy ? pyDoc(st.code, id) : jsDoc(st.code, id), id, function (d) {
        if (d.type === 'status') statusText.textContent = d.text;
        else if (d.type === 'log') add('l', d.text);
        else if (d.type === 'warn') add('w', d.text);
        else if (d.type === 'error') { var tx = d.text; if (st.lang === 'javascript' && /\b(document|window|localStorage|alert|prompt) is not defined/.test(tx)) tx += '\n(Hint: JavaScript boxes run with no web page. Code that touches the page belongs in an HTML block.)'; errors.push(tx); add('e', tx); }
        else if (d.type === 'done') { var n = errors.length; stop(n ? 'Finished with ' + n + ' error' + (n > 1 ? 's' : '') + '.' : 'Finished OK.'); if (!out.textContent) { add('s', '(no output - use print() / console.log())'); st._out = out.textContent; } }
      });
      frame._nxid = id; frame.style.cssText = 'position:absolute;width:0;height:0;border:0;visibility:hidden'; root.appendChild(frame);
      timer = setTimeout(function () { errors.push('Stopped: took longer than ' + ((isPy ? PY_TIMEOUT_MS : JS_TIMEOUT_MS) / 1000) + ' seconds.'); add('e', errors[errors.length - 1]); stop('Stopped (time limit).'); }, isPy ? PY_TIMEOUT_MS : JS_TIMEOUT_MS);
    });
    var cp = btn('Copy', '', function () { copy(ta.value, cp); });
    bar.appendChild(runBtn); bar.appendChild(cp);
    root.appendChild(bar); root.appendChild(ta); root.appendChild(out); root.appendChild(status);
    if (!st.complete) root.appendChild(el('div', 'nxr-warn', 'This reply looks cut off (the code block never closed), so the code may be incomplete.'));
    host.appendChild(root);
    if (st._out) { out.textContent = st._out; out.style.display = ''; }
    setTimeout(function () { autoGrow(ta); }, 0);
  }

  function mount(host, blocks, opts) {
    if (!host || !blocks || !blocks.length) return;
    ensureStyles();
    blocks.forEach(function (st) { try { (st.kind === 'web' ? mountWeb : mountCode)(host, st, opts || {}); } catch (e) { console.error('NexGenRunner mount failed', e); } });
  }

  window.NexGenRunner = { extractBlocks: extractBlocks, runnableBlocks: runnableBlocks, mount: mount, version: 1 };
})();
