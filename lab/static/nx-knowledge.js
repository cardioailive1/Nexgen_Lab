/* Workbench > Knowledge: upload documents for agents to search, and point an agent at them (and at a fine-tuned endpoint).
 * Needs globals from console.html and nx-workbench.js: nxApi, ex, toast, getActiveOrg, getSupabaseAccessToken, getBackendUrl, wbSection, _agents. */
(function () {
  'use strict';
  var K = { bases: [], limits: null, err: '', open: null, msg: '', busy: false, found: {} };
  var CARD = 'border:1px solid #1B3050;border-radius:8px;background:#0A1628;padding:14px;margin-bottom:12px;max-width:820px';
  var INP = 'background:#06101F;color:#D0E8FF;border:1px solid #1B3050;border-radius:6px;padding:7px 10px;font-size:12px;width:100%;box-sizing:border-box;font-family:inherit';
  function root() { return document.getElementById('kbRoot'); }
  function kb(n) { n = Number(n) || 0; return n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? Math.round(n / 1e3) + 'k' : String(n); }

  async function load() {
    try { var r = await nxApi('GET', '/knowledge-bases'); K.bases = r.bases; K.limits = r.limits; K.err = ''; } catch (e) { K.bases = []; K.err = e.message; }
    render();
  }
  function render() {
    var el = root(); if (!el) return;
    if (K.err) { el.innerHTML = '<div style="color:#F87171;font-size:13px">' + ex(K.err) + '</div>'; return; }
    var L = K.limits || {}, used = L.used_chars || 0, pct = L.chars ? Math.min(100, Math.round(used / L.chars * 100)) : 0;
    var h = '<div style="font-size:13px;color:#7A9CC4;max-width:760px;margin-bottom:12px">Upload your documents here, then attach a knowledge base to an agent (Agents tab, "Knowledge &amp; model"). Before it answers, the agent searches these documents and uses the best passages. Text files only for now: .txt .md .csv .json .html and similar.</div>' +
      '<div style="' + CARD + '"><div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap"><input id="kbName" style="' + INP + ';max-width:280px" placeholder="New knowledge base name"/>' +
      '<button class="nb-x nb-pri2" onclick="kbCreate()">Create</button>' +
      '<span style="margin-left:auto;font-size:11px;color:#7A9CC4">' + K.bases.length + ' of ' + (L.bases || 0) + ' bases &middot; ' + kb(used) + ' of ' + kb(L.chars) + ' characters (' + pct + '%)</span></div>' + (K.msg ? '<div style="color:#F87171;font-size:12px;margin-top:8px">' + ex(K.msg) + '</div>' : '') + '</div>';
    if (!K.bases.length) h += '<div style="border:1px dashed #1B3050;border-radius:8px;padding:20px;color:#7A9CC4;font-size:13px;max-width:820px">No knowledge bases yet. Create one, then add documents.</div>';
    h += K.bases.map(function (b) {
      var f = K.found[b.id];
      return '<div style="' + CARD + '"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><b style="color:#D0E8FF;font-size:14px">' + ex(b.name) + '</b><span style="font-size:11px;color:#7A9CC4">' + b.docs.length + ' document' + (b.docs.length === 1 ? '' : 's') + '</span>' +
        '<span style="margin-left:auto;display:flex;gap:6px"><label class="nb-x" style="cursor:pointer">Add file<input type="file" style="display:none" accept=".txt,.md,.markdown,.csv,.tsv,.json,.jsonl,.html,.htm,.log,.yaml,.yml,.xml" onchange="kbUpload(\'' + b.id + '\',this)"/></label><button class="nb-x" onclick="kbPaste(\'' + b.id + '\')">Paste text</button><button class="nb-x nb-danger" onclick="kbDelete(\'' + b.id + '\')">Delete</button></span></div>' +
        b.docs.map(function (d) { return '<div style="display:flex;gap:10px;padding:6px 0;border-top:1px solid #14283F;font-size:12px;color:#C9D8E8"><span style="flex:1;word-break:break-all">' + ex(d.name) + '</span><span style="color:#7A9CC4">' + d.chunks + ' passages</span><a href="#" style="color:#F87171" onclick="kbDelDoc(\'' + b.id + '\',\'' + d.id + '\');return false">remove</a></div>'; }).join('') +
        (b.docs.length ? '<div style="display:flex;gap:8px;margin-top:10px"><input id="kbq-' + b.id + '" style="' + INP + '" placeholder="Try a question to see which passages the agent would get" onkeydown="if(event.key===\'Enter\')kbSearch(\'' + b.id + '\')"/><button class="nb-x" onclick="kbSearch(\'' + b.id + '\')">Search</button></div>' : '') +
        (f ? (f.length ? f.map(function (r) { return '<div style="margin-top:8px;font-size:12px;color:#C9D8E8"><b style="color:#00CFFF">' + ex(r.doc) + '</b><div style="white-space:pre-wrap;background:rgba(255,255,255,.03);border-radius:6px;padding:8px;margin-top:3px">' + ex(r.text) + '</div></div>'; }).join('') : '<div style="margin-top:8px;font-size:12px;color:#F59E0B">Nothing matched. Try other words from your documents.</div>') : '') + '</div>';
    }).join('');
    el.innerHTML = h;
  }
  async function post(path, body, fd) {
    var org = getActiveOrg(); if (!org) throw new Error('Select an organization first.');
    var token = await getSupabaseAccessToken(); if (!token) throw new Error('Your sign-in expired. Please sign in again.');
    var opts = { method: 'POST', headers: { Authorization: 'Bearer ' + token } };
    if (fd) opts.body = fd; else { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body || {}); }
    var r = await fetch(getBackendUrl() + '/api/organizations/' + encodeURIComponent(org.id) + path, opts), d = {};
    try { d = await r.json(); } catch (e) {}
    if (!r.ok) throw new Error(d.error || ('Request failed (' + r.status + ')'));
    return d;
  }
  window.kbCreate = async function () {
    var n = (document.getElementById('kbName') || {}).value || ''; if (!n.trim()) { toast('Give it a name', 'err'); return; }
    try { await nxApi('POST', '/knowledge-bases', { name: n }); K.msg = ''; } catch (e) { K.msg = e.message; }
    load();
  };
  window.kbDelete = async function (id) { if (!confirm('Delete this knowledge base and its documents? Agents using it will stop searching it.')) return; try { await nxApi('DELETE', '/knowledge-bases/' + id); } catch (e) { K.msg = e.message; } load(); };
  window.kbDelDoc = async function (id, did) { try { await nxApi('DELETE', '/knowledge-bases/' + id + '/docs/' + did); } catch (e) { K.msg = e.message; } load(); };
  window.kbUpload = async function (id, inp) {
    var f = inp.files && inp.files[0]; if (!f) return; var fd = new FormData(); fd.append('file', f); K.msg = '';
    try { var r = await post('/knowledge-bases/' + id + '/docs', null, fd); toast('Added ' + r.name + ' (' + r.chunks + ' passages)', 'ok'); } catch (e) { K.msg = e.message; }
    inp.value = ''; load();
  };
  window.kbPaste = async function (id) {
    var name = prompt('Name for this text (for example: Returns policy)'); if (!name) return;
    var text = prompt('Paste the text:'); if (!text) return; K.msg = '';
    try { var r = await post('/knowledge-bases/' + id + '/docs', { name: name, text: text }); toast('Added ' + r.name, 'ok'); } catch (e) { K.msg = e.message; }
    load();
  };
  window.kbSearch = async function (id) {
    var q = (document.getElementById('kbq-' + id) || {}).value || ''; if (!q.trim()) return;
    try { K.found[id] = (await post('/knowledge-bases/' + id + '/search', { query: q })).results; } catch (e) { K.msg = e.message; }
    render();
  };
  window.wbKnowledgeInit = load;

  // Agent settings: which knowledge bases it searches, and which dedicated endpoint (fine-tuned model) serves it.
  window.agentKbEdit = async function (agentId) {
    var a = (window._agents || []).filter(function (x) { return x.id === agentId; })[0]; if (!a) return;
    var bases = [], eps = [];
    try { bases = (await nxApi('GET', '/knowledge-bases')).bases; } catch (e) { toast(e.message, 'err'); return; }
    try { eps = await nxApi('GET', '/model-endpoints'); } catch (e) { eps = []; }
    var old = document.getElementById('agKbModal'); if (old) old.remove();
    var sel = a.knowledge_base_ids || [];
    var m = document.createElement('div'); m.id = 'agKbModal';
    m.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.6);z-index:99990;display:flex;align-items:center;justify-content:center;padding:16px';
    m.innerHTML = '<div style="background:#0A1628;border:1px solid #1B3050;border-radius:10px;padding:18px;max-width:460px;width:100%;color:#D0E8FF;font-size:13px;max-height:90vh;overflow:auto"><b>' + ex(a.name) + ': knowledge &amp; model</b>' +
      '<div style="margin:14px 0 6px;font-size:11px;color:#7A9CC4;letter-spacing:1px">KNOWLEDGE BASES THE AGENT SEARCHES</div>' +
      (bases.length ? bases.map(function (b) { return '<label style="display:block;padding:4px 0"><input type="checkbox" class="agkb" value="' + b.id + '" ' + (sel.indexOf(b.id) > -1 ? 'checked' : '') + '/> ' + ex(b.name) + ' <span style="color:#7A9CC4;font-size:11px">(' + b.docs.length + ' docs)</span></label>'; }).join('') : '<div style="color:#7A9CC4">None yet. Create one in Workbench &gt; Knowledge.</div>') +
      '<div style="margin:14px 0 6px;font-size:11px;color:#7A9CC4;letter-spacing:1px">MODEL</div>' +
      '<select id="agEp" style="' + INP + '"><option value="">Base model (' + ex(a.base_tier) + ')</option>' + eps.map(function (e) { return '<option value="' + ex(e.slug) + '" ' + (a.endpoint_slug === e.slug ? 'selected' : '') + '>Your endpoint: ' + ex(e.name) + ' (' + ex(e.status) + ')</option>'; }).join('') + '</select>' +
      '<div style="font-size:11px;color:#7A9CC4;margin-top:6px">Endpoints come from Workbench &gt; Endpoints. A fine-tuned model must have passed its safety check before the agent can use it.</div>' +
      '<div style="display:flex;gap:8px;justify-content:flex-end;margin-top:16px"><button class="key-act-btn" onclick="document.getElementById(\'agKbModal\').remove()">Cancel</button><button class="key-act-btn primary" onclick="agentKbSave(\'' + a.id + '\')">Save</button></div></div>';
    document.body.appendChild(m);
  };
  window.agentKbSave = async function (agentId) {
    var ids = Array.prototype.map.call(document.querySelectorAll('#agKbModal .agkb:checked'), function (c) { return c.value; });
    var ep = (document.getElementById('agEp') || {}).value || null;
    try {
      await nxApi('PATCH', '/agents/' + agentId, { knowledge_base_ids: ids, endpoint_slug: ep });
      document.getElementById('agKbModal').remove(); toast('Agent updated', 'ok');
      if (window.loadAgentsAndDeployments) await loadAgentsAndDeployments();
      if (window.renderAgentsView) renderAgentsView();
    } catch (e) { toast(e.message, 'err'); }
  };
})();
