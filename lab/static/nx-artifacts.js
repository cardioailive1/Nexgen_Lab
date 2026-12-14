/* Console chat artifacts. When the Artifacts option is on, the model is asked to put a finished page, document, image or
 * piece of code inside <artifact type="html|markdown|svg|code" title="..."> ... </artifact>. The chat shows a card for each
 * one and opens it in a side panel. Pages run in a sandboxed iframe with no access to the Console, its cookies or the network.
 * Needs globals from console.html: mdR, ex, copyTxt, toast, getT, _cur, nxApi. */
(function () {
  'use strict';
  var TYPES = { html: 1, markdown: 1, svg: 1, code: 1, infographic: 1 };
  var REG = {};          // id -> { id, type, title, lang, content }
  var S = null;          // the open panel's state

  window.NX_ART_PROMPT = 'When the user asks for something substantial they will keep, run or reuse (a web page or app, a document, an SVG image, a script or a longer piece of code), put that content inside one artifact block and keep your chat reply short:\n' +
    '<artifact type="html" title="Short title">...content...</artifact>\n' +
    'type is html (one self-contained page with inline CSS and JS; no external requests except scripts from cdnjs.cloudflare.com or cdn.jsdelivr.net), markdown (a document or slide deck: # title, then ## for each section or slide, with bullets; the person can download it as Word or PowerPoint), svg, code (add language="python" etc.), or infographic ' +
    '(content is JSON only, like {"stats":[{"label":"Uptime","value":"99.9%"}]} with 1 to 12 stats, each with an optional "color" such as "#22D3A5"). ' +
    'Do not wrap the content in a code fence inside the block. To change an artifact, send the complete updated content in a new block with the same title. Do not use artifact blocks for short answers or snippets.';

  function hash(s) { var h = 5381; for (var i = 0; i < s.length; i++) h = ((h << 5) + h + s.charCodeAt(i)) | 0; return (h >>> 0).toString(36); }
  function attr(a, k) { var m = new RegExp('\\b' + k + '\\s*=\\s*"([^"]*)"', 'i').exec(a) || new RegExp('\\b' + k + "\\s*=\\s*'([^']*)'", 'i').exec(a); return m ? m[1] : ''; }
  function unfence(c) {
    c = c.replace(/^\s*\n/, '').replace(/\s+$/, '');
    var m = /^```[\w+-]*\n([\s\S]*?)\n?```$/.exec(c.trim());
    return m ? m[1] : c;
  }
  // Replaces every artifact block in a reply with a marker, and returns the blocks found.
  function split(text, streaming) {
    var arts = [], out = String(text || '').replace(/<artifact\b([^>]*)>([\s\S]*?)<\/artifact>/gi, function (m, a, body) {
      var type = attr(a, 'type').toLowerCase(); if (!TYPES[type]) type = 'code';
      var art = { type: type, title: attr(a, 'title') || 'Untitled', lang: attr(a, 'language') || attr(a, 'lang') || '', content: unfence(body) };
      art.id = type + '_' + hash(art.title + '\u0001' + art.content);
      REG[art.id] = art; arts.push(art);
      return '\n\n[[NXART:' + (arts.length - 1) + ']]\n\n';
    });
    var open = /<artifact\b([^>]*)(>[\s\S]*)?$/i.exec(out);
    if (open) {   // a block that has started but not finished: still streaming (or the reply was cut off)
      var t = attr(open[1], 'title') || 'artifact';
      out = out.slice(0, open.index) + (streaming ? '\n\n*⏳ Creating ' + t.replace(/[*_`<>]/g, '') + '…*' : '\n\n*(An artifact was cut off before it finished.)*');
    }
    return { text: out, arts: arts };
  }
  var ICON = { html: '🌐', markdown: '📄', svg: '🖼️', code: '⌨️', infographic: '📊' };
  function card(a) {
    return '<div class="nxart-card" onclick="nxArtOpen(\'' + a.id + '\')"><span class="nxart-ic">' + ICON[a.type] + '</span><span class="nxart-meta"><b>' + ex(a.title) + '</b><small>' + a.type + (a.lang ? ' · ' + ex(a.lang) : '') + ' · click to open</small></span></div>';
  }
  window.nxBody = function (text, useMD, streaming) {
    var s = split(text, streaming), html = useMD ? mdR(s.text) : ex(s.text);
    return html.replace(/\[\[NXART:(\d+)\]\]/g, function (m, n) { return s.arts[+n] ? card(s.arts[+n]) : m; });
  };

  // ── Panel ──
  function css() {
    if (document.getElementById('nxartCss')) return;
    var st = document.createElement('style'); st.id = 'nxartCss';
    st.textContent = '.nxart-card{display:flex;gap:10px;align-items:center;border:1px solid var(--b);background:var(--surface);border-radius:8px;padding:10px 12px;margin:8px 0;cursor:pointer;max-width:420px}' +
      '.nxart-card:hover{border-color:var(--accent)}.nxart-ic{font-size:20px}.nxart-meta{display:flex;flex-direction:column;line-height:1.3}.nxart-meta small{color:var(--dim);font-size:11px}' +
      '#nxArt{position:fixed;top:0;right:0;bottom:0;width:min(620px,100vw);background:var(--bg,#050B14);border-left:1px solid var(--b);z-index:9000;display:none;flex-direction:column;box-shadow:-8px 0 30px rgba(0,0,0,.4)}#nxArt.open{display:flex}' +
      '#nxArt .ah{display:flex;gap:6px;align-items:center;padding:8px 10px;border-bottom:1px solid var(--b);flex-wrap:wrap}#nxArt .at{font-weight:600;color:var(--text);flex:1;min-width:120px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}' +
      '#nxArt button,#nxArt select{background:var(--surface);color:var(--text);border:1px solid var(--b);border-radius:6px;padding:4px 9px;font-size:12px;cursor:pointer}#nxArt button.on{border-color:var(--accent);color:var(--accent)}#nxArt button:disabled{opacity:.5;cursor:default}' +
      '#nxArt .ab{flex:1;min-height:0;overflow:auto;background:var(--bg,#050B14)}#nxArt iframe{width:100%;height:100%;border:0;background:#fff;display:block}#nxArt pre{margin:0;padding:14px;font-size:12px;white-space:pre-wrap;word-break:break-word;color:var(--text)}#nxArt .md{padding:16px;color:var(--text)}#nxArt .list div{padding:10px 14px;border-bottom:1px solid var(--b);display:flex;gap:10px;align-items:center;cursor:pointer;color:var(--text)}';
    document.head.appendChild(st);
    var d = document.createElement('div'); d.id = 'nxArt'; document.body.appendChild(d);
  }
  function csp() { return "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; base-uri 'none'; form-action 'none'; script-src 'unsafe-inline' https://cdnjs.cloudflare.com https://cdn.jsdelivr.net; style-src 'unsafe-inline' https://cdnjs.cloudflare.com https://cdn.jsdelivr.net https://fonts.googleapis.com; font-src data: https://fonts.gstatic.com https://cdnjs.cloudflare.com; img-src data: blob: https:; media-src data: blob:\">"; }
  // An infographic artifact is JSON; this turns it into the SVG text (or throws a readable error).
  function infoSvg(a) {
    var j; try { j = JSON.parse(a.content); } catch (e) { throw new Error('The infographic data is not valid JSON.'); }
    if (!j || !Array.isArray(j.stats) || !j.stats.length) throw new Error('The infographic needs a "stats" list.');
    return window.NxInfographic.build(a.title, j.stats);
  }
  function srcdoc(a) {
    var c = a.content;
    if (a.type === 'infographic') {
      try { c = infoSvg(a); } catch (e) { return '<!doctype html><body style="font-family:sans-serif;padding:24px;color:#b91c1c">' + ex(e.message) + '</body>'; }
      return '<!doctype html>' + csp() + '<meta name="viewport" content="width=device-width,initial-scale=1"><body style="margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;background:#0A1628"><div style="max-width:100%;overflow:auto">' + c + '</div>';
    }
    if (a.type === 'svg') return '<!doctype html>' + csp() + '<meta name="viewport" content="width=device-width,initial-scale=1"><body style="margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;background:#fff">' + c;
    return '<!doctype html>' + csp() + c.replace(/^\s*<!doctype[^>]*>/i, '');
  }
  // The artifact's versions: every block with the same title and type in this chat, oldest first (or the saved versions).
  function chatVersions(a) {
    var t = typeof getT === 'function' ? getT(_cur) : null, out = [];
    ((t && t.msgs) || []).forEach(function (m) {
      if (m.role !== 'assistant') return;
      split(m.content, false).arts.forEach(function (x) { if (x.title === a.title && x.type === a.type && (!out.length || out[out.length - 1].content !== x.content)) out.push(x); });
    });
    if (!out.some(function (x) { return x.id === a.id; })) out.push(a);
    return out;
  }
  window.nxArtOpen = function (id) {
    var a = REG[id]; if (!a) return; css();
    var vs = chatVersions(a);
    S = { mode: 'view', versions: vs, idx: Math.max(0, vs.findIndex(function (x) { return x.id === id; })), tab: 'preview', saved: [] };
    draw(); document.getElementById('nxArt').classList.add('open');
  };
  function cur() { return S.versions[S.idx]; }
  function draw() {
    var el = document.getElementById('nxArt'); if (!el || !S) return;
    if (S.mode === 'saved') {
      el.innerHTML = '<div class="ah"><span class="at">Saved artifacts</span><button onclick="nxArtBack()">Back</button><button onclick="nxArtClose()">✕</button></div><div class="ab list">' +
        (S.saved.length ? S.saved.map(function (x) { return '<div onclick="nxArtOpenSaved(\'' + x.id + '\')"><span>' + ICON[x.type] + '</span><b style="flex:1">' + ex(x.title) + '</b><small style="color:var(--dim)">v' + x.version + '</small><button onclick="event.stopPropagation();nxArtDel(\'' + x.id + '\')">Delete</button></div>'; }).join('') : '<div style="cursor:default;color:var(--dim)">' + (S.err ? ex(S.err) : 'Nothing saved yet. Open an artifact and choose Save to organization.') + '</div>') + '</div>';
      return;
    }
    var a = cur(), canPrev = a.type === 'html' || a.type === 'svg' || a.type === 'markdown' || a.type === 'infographic';
    var body = S.tab === 'preview' && canPrev
      ? (a.type === 'markdown' ? '<div class="md">' + mdR(a.content) + '</div>' : '<iframe sandbox="allow-scripts" referrerpolicy="no-referrer" title="' + ex(a.title) + '"></iframe>')
      : '<pre></pre>';
    el.innerHTML = '<div class="ah"><span class="at">' + ex(a.title) + '</span>' +
      (S.versions.length > 1 ? '<select onchange="nxArtVer(this.value)">' + S.versions.map(function (v, i) { return '<option value="' + i + '"' + (i === S.idx ? ' selected' : '') + '>v' + (i + 1) + (i === S.versions.length - 1 ? ' (latest)' : '') + '</option>'; }).join('') + '</select>' : '') +
      (canPrev ? '<button class="' + (S.tab === 'preview' ? 'on' : '') + '" onclick="nxArtTab(\'preview\')">Preview</button><button class="' + (S.tab === 'code' ? 'on' : '') + '" onclick="nxArtTab(\'code\')">Code</button>' : '') +
      '<button onclick="nxArtCopy()">Copy</button>' + dlSelect(a) + '<button id="nxArtSave" onclick="nxArtSave()">Save to organization</button><button onclick="nxArtSaved()">Saved</button><button onclick="nxArtClose()">✕</button></div><div class="ab">' + body + '</div>';
    var ab = el.querySelector('.ab');
    var fr = ab.querySelector('iframe'); if (fr) fr.srcdoc = srcdoc(a);
    var pre = ab.querySelector('pre'); if (pre) pre.textContent = a.content;
  }
  window.nxArtClose = function () { var el = document.getElementById('nxArt'); if (el) { el.classList.remove('open'); el.innerHTML = ''; } S = null; };
  window.nxArtVer = function (i) { S.idx = +i; draw(); };
  window.nxArtTab = function (t) { S.tab = t; draw(); };
  window.nxArtBack = function () { S.mode = 'view'; if (!S.versions.length) { nxArtClose(); return; } draw(); };
  window.nxArtCopy = function () { var a = cur(); if (navigator.clipboard) navigator.clipboard.writeText(a.content).then(function () { toast('Copied', 'ok'); }); };
  var LEXT = { python: 'py', javascript: 'js', typescript: 'ts', bash: 'sh', shell: 'sh', java: 'java', go: 'go', rust: 'rs', c: 'c', cpp: 'cpp', sql: 'sql', json: 'json', yaml: 'yml', css: 'css' };
  function fileBase(a) { return a.title.replace(/[^\w.-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60) || 'artifact'; }
  function saveBlob(blob, name) {
    var url = URL.createObjectURL(blob), l = document.createElement('a');
    l.href = url; l.download = name; document.body.appendChild(l); l.click(); l.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  }
  // The "Download as" choices for each kind of artifact.
  function dlOptions(a) {
    if (a.type === 'markdown') return [['md', 'Markdown (.md)'], ['docx', 'Word (.docx)'], ['pptx', 'PowerPoint (.pptx)']];
    if (a.type === 'infographic') return [['svg', 'SVG image (.svg)'], ['png', 'PNG image (.png)'], ['json', 'Data (.json)']];
    if (a.type === 'svg') return [['svg', 'SVG image (.svg)'], ['png', 'PNG image (.png)']];
    if (a.type === 'html') return [['html', 'Web page (.html)']];
    return [['code', 'File']];
  }
  function dlSelect(a) {
    return '<select onchange="nxArtDownload(this.value);this.selectedIndex=0"><option value="">Download…</option>' + dlOptions(a).map(function (o) { return '<option value="' + o[0] + '">' + o[1] + '</option>'; }).join('') + '</select>';
  }
  function svgToPng(svg, name) {
    var m = /width="(\d+)"[^>]*height="(\d+)"/.exec(svg) || [0, 800, 600], w = +m[1], h = +m[2], img = new Image();
    var url = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml;charset=utf-8' }));
    img.onload = function () {
      var c = document.createElement('canvas'); c.width = w * 2; c.height = h * 2; var x = c.getContext('2d'); x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height); x.drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(url); c.toBlob(function (b) { if (b) saveBlob(b, name); else toast('Could not make the PNG', 'err'); }, 'image/png');
    };
    img.onerror = function () { URL.revokeObjectURL(url); toast('Could not make the PNG from this image', 'err'); };
    img.src = url;
  }
  async function exportOffice(a, fmt) {
    var tok = await getSupabaseAccessToken(), org = getActiveOrg();
    if (!tok || !org) { toast('Sign in and pick an organization first', 'err'); return; }
    toast('Building the ' + (fmt === 'docx' ? 'Word' : 'PowerPoint') + ' file…', 'ok');
    var r = await fetch(getBackendUrl() + '/api/organizations/' + encodeURIComponent(org.id) + '/artifacts/export', { method: 'POST', headers: { Authorization: 'Bearer ' + tok, 'Content-Type': 'application/json' }, body: JSON.stringify({ format: fmt, title: a.title, content: a.content }) });
    if (!r.ok) { var d = null; try { d = await r.json(); } catch (e) {} toast((d && d.error) || 'Could not build the file', 'err'); return; }
    saveBlob(await r.blob(), fileBase(a) + '.' + fmt);
  }
  window.nxArtDownload = function (fmt) {
    var a = cur(); if (!fmt) return;
    try {
      if (fmt === 'docx' || fmt === 'pptx') { exportOffice(a, fmt).catch(function (e) { toast(e.message, 'err'); }); return; }
      if (fmt === 'png') { svgToPng(a.type === 'infographic' ? infoSvg(a) : a.content, fileBase(a) + '.png'); return; }
      if (a.type === 'infographic' && fmt === 'svg') { saveBlob(new Blob([infoSvg(a)], { type: 'image/svg+xml;charset=utf-8' }), fileBase(a) + '.svg'); return; }
      var ext = fmt === 'code' ? (LEXT[String(a.lang).toLowerCase()] || 'txt') : fmt;
      var mime = ext === 'html' ? 'text/html' : ext === 'svg' ? 'image/svg+xml' : ext === 'json' ? 'application/json' : 'text/plain';
      saveBlob(new Blob([a.content], { type: mime + ';charset=utf-8' }), fileBase(a) + '.' + ext);
    } catch (e) { toast(e.message, 'err'); }
  };
  window.nxArtSave = async function () {
    var a = cur(), b = document.getElementById('nxArtSave');
    if (b) b.disabled = true;
    try { var r = await nxApi('POST', '/artifacts', { title: a.title, type: a.type, language: a.lang, content: a.content }); toast('Saved as version ' + r.version, 'ok'); }
    catch (e) { toast(e.message, 'err'); }
    if (b) b.disabled = false;
  };
  window.nxArtSaved = async function () {
    S.mode = 'saved'; S.saved = []; S.err = ''; draw();
    try { S.saved = await nxApi('GET', '/artifacts'); } catch (e) { S.err = e.message; }
    draw();
  };
  window.nxArtOpenSaved = async function (id) {
    try {
      var r = await nxApi('GET', '/artifacts/' + encodeURIComponent(id));
      var vs = r.versions.map(function (v) { var a = { type: r.type, title: r.title, lang: r.language || '', content: v.content }; a.id = r.type + '_' + hash(a.title + '\u0001' + a.content); REG[a.id] = a; return a; });
      S.versions = vs; S.idx = vs.length - 1; S.mode = 'view'; S.tab = 'preview'; draw();
    } catch (e) { toast(e.message, 'err'); }
  };
  window.nxArtDel = async function (id) {
    if (!confirm('Delete this saved artifact and all its versions?')) return;
    try { await nxApi('DELETE', '/artifacts/' + encodeURIComponent(id)); } catch (e) { toast(e.message, 'err'); }
    nxArtSaved();
  };
  window.nxArtSplit = split;
  window.nxHasArt = function (t) { return /<artifact\b/i.test(String(t || '')); };
})();
