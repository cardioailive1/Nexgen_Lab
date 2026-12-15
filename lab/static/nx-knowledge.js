/* Workbench > Knowledge: upload documents for agents to search, and point an agent at them (and at a fine-tuned endpoint).
 * Needs globals from console.html and nx-workbench.js: nxApi, ex, toast, getActiveOrg, getSupabaseAccessToken, getBackendUrl, wbSection, _agents. */
(function () {
  'use strict';
  var K = { audit: [], tools: [], webOk: false, tform: false, tres: {}, bases: [], limits: null, err: '', open: null, msg: '', busy: false, found: {} };
  var CARD = 'border:1px solid #1B3050;border-radius:8px;background:#0A1628;padding:14px;margin-bottom:12px;max-width:820px';
  var INP = 'background:#06101F;color:#D0E8FF;border:1px solid #1B3050;border-radius:6px;padding:7px 10px;font-size:12px;width:100%;box-sizing:border-box;font-family:inherit';
  function root() { return document.getElementById('kbRoot'); }
  function kb(n) { n = Number(n) || 0; return n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? Math.round(n / 1e3) + 'k' : String(n); }

  async function load() {
    try { var r = await nxApi('GET', '/knowledge-bases'); K.bases = r.bases; K.limits = r.limits; K.err = ''; } catch (e) { K.bases = []; K.err = e.message; }
    try { K.audit = await nxApi('GET', '/agent-tool-audit?limit=30'); } catch (e) { K.audit = []; }
    try { var t = await nxApi('GET', '/agent-tools'); K.tools = t.tools; K.webOk = !!t.web_search_available; } catch (e) { K.tools = []; }
    render();
  }
  function render() {
    var el = root(); if (!el) return;
    if (K.err) { el.innerHTML = '<div style="color:#F87171;font-size:13px">' + ex(K.err) + '</div>'; return; }
    var L = K.limits || {}, used = L.used_chars || 0, pct = L.chars ? Math.min(100, Math.round(used / L.chars * 100)) : 0;
    var h = '<div style="font-size:13px;color:#7A9CC4;max-width:760px;margin-bottom:12px">Upload your documents here, then attach a knowledge base to an agent (Agents tab, "Knowledge &amp; model"). Before it answers, the agent searches these documents and uses the best passages. PDF and text files (.txt .md .csv .json .html and similar). Scanned PDFs need OCR first.</div>' +
      '<div style="' + CARD + '"><div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap"><input id="kbName" style="' + INP + ';max-width:280px" placeholder="New knowledge base name"/>' +
      '<button class="nb-x nb-pri2" onclick="kbCreate()">Create</button>' +
      '<span style="margin-left:auto;font-size:11px;color:#7A9CC4">' + K.bases.length + ' of ' + (L.bases || 0) + ' bases &middot; ' + kb(used) + ' of ' + kb(L.chars) + ' characters (' + pct + '%)</span></div>' + (K.msg ? '<div style="color:#F87171;font-size:12px;margin-top:8px">' + ex(K.msg) + '</div>' : '') + '</div>';
    if (!K.bases.length) h += '<div style="border:1px dashed #1B3050;border-radius:8px;padding:20px;color:#7A9CC4;font-size:13px;max-width:820px">No knowledge bases yet. Create one, then add documents.</div>';
    h += K.bases.map(function (b) {
      var f = K.found[b.id];
      return '<div style="' + CARD + '"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><b style="color:#D0E8FF;font-size:14px">' + ex(b.name) + '</b><span style="font-size:11px;color:#7A9CC4">' + b.docs.length + ' document' + (b.docs.length === 1 ? '' : 's') + '</span>' +
        '<span style="margin-left:auto;display:flex;gap:6px"><label class="nb-x" style="cursor:pointer">Add file<input type="file" style="display:none" accept=".pdf,.txt,.md,.markdown,.csv,.tsv,.json,.jsonl,.html,.htm,.log,.yaml,.yml,.xml" onchange="kbUpload(\'' + b.id + '\',this)"/></label><button class="nb-x" onclick="kbPaste(\'' + b.id + '\')">Paste text</button><button class="nb-x nb-danger" onclick="kbDelete(\'' + b.id + '\')">Delete</button></span></div>' +
        b.docs.map(function (d) { return '<div style="display:flex;gap:10px;padding:6px 0;border-top:1px solid #14283F;font-size:12px;color:#C9D8E8"><span style="flex:1;word-break:break-all">' + ex(d.name) + '</span><span style="color:#7A9CC4">' + d.chunks + ' passages</span><a href="#" style="color:#F87171" onclick="kbDelDoc(\'' + b.id + '\',\'' + d.id + '\');return false">remove</a></div>'; }).join('') +
        (b.docs.length ? '<div style="display:flex;gap:8px;margin-top:10px"><input id="kbq-' + b.id + '" style="' + INP + '" placeholder="Try a question to see which passages the agent would get" onkeydown="if(event.key===\'Enter\')kbSearch(\'' + b.id + '\')"/><button class="nb-x" onclick="kbSearch(\'' + b.id + '\')">Search</button></div>' : '') +
        (f ? (f.length ? f.map(function (r) { return '<div style="margin-top:8px;font-size:12px;color:#C9D8E8"><b style="color:#00CFFF">' + ex(r.doc) + '</b><div style="white-space:pre-wrap;background:rgba(255,255,255,.03);border-radius:6px;padding:8px;margin-top:3px">' + ex(r.text) + '</div></div>'; }).join('') : '<div style="margin-top:8px;font-size:12px;color:#F59E0B">Nothing matched. Try other words from your documents.</div>') : '') + '</div>';
    }).join('');
    h += toolsHtml();
    el.innerHTML = h;
  }
  function toolsHtml() {
    var h = '<div style="font-size:11px;letter-spacing:2px;color:#4A6C84;text-transform:uppercase;margin:22px 0 8px">Agent tools</div>' +
      '<div style="font-size:13px;color:#7A9CC4;max-width:760px;margin-bottom:12px">Let an agent call your own HTTP APIs (for example "get order status"). The web address is fixed when you add the tool, and the model can only fill in the arguments you define. Only public https addresses work, and responses are limited to 200 KB. API keys you add are stored encrypted and never shown again.</div>';
    h += K.tools.map(function (t) {
      var r = K.tres[t.id];
      return '<div style="' + CARD + '"><div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap"><b style="color:#D0E8FF">' + ex(t.name) + '</b><span style="font-size:11px;color:#7A9CC4">' + ex(t.method) + ' ' + ex(t.url) + '</span><span style="margin-left:auto;display:flex;gap:6px"><button class="nb-x" onclick="toolTest(\'' + t.id + '\')">Test</button><button class="nb-x nb-danger" onclick="toolDel(\'' + t.id + '\')">Remove</button></span></div>' +
        '<div style="font-size:12px;color:#C9D8E8;margin-top:4px">' + ex(t.description) + '</div>' +
        (t.header_names.length ? '<div style="font-size:11px;color:#7A9CC4;margin-top:4px">Headers sent: ' + t.header_names.map(ex).join(', ') + '</div>' : '') +
        (r ? '<pre style="white-space:pre-wrap;font-size:11px;background:rgba(255,255,255,.03);border-radius:6px;padding:8px;margin:8px 0 0;max-height:180px;overflow:auto;color:#C9D8E8">' + ex(r) + '</pre>' : '') + '</div>';
    }).join('');
    if (!K.tools.length && !K.tform) h += '<div style="border:1px dashed #1B3050;border-radius:8px;padding:16px;color:#7A9CC4;font-size:13px;max-width:820px;margin-bottom:10px">No tools yet.</div>';
    if (K.tform) h += '<div style="' + CARD + '"><div style="display:grid;gap:8px">' +
      '<input id="tlName" style="' + INP + '" placeholder="name, e.g. get_order_status"/><input id="tlDesc" style="' + INP + '" placeholder="What it does, e.g. Looks up an order by its id and returns its status"/>' +
      '<div style="display:flex;gap:8px"><select id="tlMethod" style="' + INP + ';width:90px"><option>GET</option><option>POST</option></select><input id="tlUrl" style="' + INP + '" placeholder="https://api.yourcompany.com/orders"/></div>' +
      '<input id="tlHdr" style="' + INP + '" placeholder="Header (optional), e.g. Authorization: Bearer sk-live-..." autocomplete="off"/>' +
      '<input id="tlArgs" style="' + INP + '" placeholder="Arguments the model fills in, comma separated, e.g. order_id, email"/>' +
      '<div style="display:flex;gap:8px;justify-content:flex-end"><button class="nb-x" onclick="K_tform(false)">Cancel</button><button class="nb-x nb-pri2" onclick="toolSave()">Add tool</button></div></div></div>';
    else h += '<button class="nb-x nb-pri2" onclick="K_tform(true)">Add a tool</button>';
    h += '<div style="font-size:11px;color:#7A9CC4;margin-top:10px">Web search for agents: ' + (K.webOk ? 'available. Turn it on per agent in Knowledge &amp; model.' : 'not set up on this server yet (the operator adds a search key).') + '</div>';
    h += '<div style="font-size:11px;letter-spacing:2px;color:#4A6C84;text-transform:uppercase;margin:22px 0 8px">Recent tool activity</div>';
    h += K.audit.length ? '<div style="' + CARD + ';padding:8px 14px">' + K.audit.map(function (a) {
      return '<div style="display:flex;gap:10px;padding:6px 0;border-top:1px solid #14283F;font-size:12px;color:#C9D8E8;flex-wrap:wrap"><span style="color:' + (a.ok ? '#22D3A5' : '#F87171') + '">' + (a.ok ? 'ok' : 'failed') + '</span><b>' + ex(a.tool) + '</b><span style="color:#7A9CC4">' + ex(a.agent || '') + '</span><span style="flex:1;min-width:200px;word-break:break-all;color:#9CC4E4">' + ex(a.detail) + '</span><span style="color:#7A9CC4">' + a.duration_ms + ' ms &middot; ' + new Date(a.at).toLocaleString() + '</span></div>';
    }).join('') + '</div>' : '<div style="font-size:12px;color:#7A9CC4">No tool calls yet. Every call an agent makes to a tool or web search is recorded here for 180 days.</div>';
    return h;
  }
  window.K_tform = function (v) { K.tform = v; render(); };
  window.toolSave = async function () {
    var g = function (i) { return ((document.getElementById(i) || {}).value || '').trim(); };
    var hdr = g('tlHdr'), headers = {};
    if (hdr) { var i = hdr.indexOf(':'); if (i < 1) { K.msg = 'Write the header as Name: value'; render(); return; } headers[hdr.slice(0, i).trim()] = hdr.slice(i + 1).trim(); }
    var props = {}, req = [];
    g('tlArgs').split(',').map(function (x) { return x.trim(); }).filter(Boolean).forEach(function (a) { props[a] = { type: 'string' }; req.push(a); });
    try { await nxApi('POST', '/agent-tools', { name: g('tlName'), description: g('tlDesc'), method: g('tlMethod'), url: g('tlUrl'), headers: headers, parameters: { type: 'object', properties: props, required: req } }); K.msg = ''; K.tform = false; toast('Tool added', 'ok'); }
    catch (e) { K.msg = e.message; }
    load();
  };
  window.toolDel = async function (id) { if (!confirm('Remove this tool? Agents using it will stop calling it.')) return; try { await nxApi('DELETE', '/agent-tools/' + id); } catch (e) { K.msg = e.message; } load(); };
  window.toolTest = async function (id) {
    var t = K.tools.filter(function (x) { return x.id === id; })[0], args = {};
    var names = Object.keys((t.parameters && t.parameters.properties) || {});
    for (var i = 0; i < names.length; i++) { var v = prompt('Test value for "' + names[i] + '"'); if (v === null) return; args[names[i]] = v; }
    try { var r = await post('/agent-tools/' + id + '/test', { args: args }); K.tres[id] = 'HTTP ' + r.status + '\n' + r.body; } catch (e) { K.tres[id] = 'Error: ' + e.message; }
    render();
  };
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
    var bases = [], eps = [], tools = [], webOk = false;
    try { bases = (await nxApi('GET', '/knowledge-bases')).bases; } catch (e) { toast(e.message, 'err'); return; }
    try { eps = await nxApi('GET', '/model-endpoints'); } catch (e) { eps = []; }
    try { var tr = await nxApi('GET', '/agent-tools'); tools = tr.tools; webOk = !!tr.web_search_available; } catch (e) {}
    var old = document.getElementById('agKbModal'); if (old) old.remove();
    var sel = a.knowledge_base_ids || [];
    var m = document.createElement('div'); m.id = 'agKbModal';
    m.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.6);z-index:99990;display:flex;align-items:center;justify-content:center;padding:16px';
    m.innerHTML = '<div style="background:#0A1628;border:1px solid #1B3050;border-radius:10px;padding:18px;max-width:460px;width:100%;color:#D0E8FF;font-size:13px;max-height:90vh;overflow:auto"><b>' + ex(a.name) + ': knowledge &amp; model</b>' +
      '<div style="margin:14px 0 6px;font-size:11px;color:#7A9CC4;letter-spacing:1px">KNOWLEDGE BASES THE AGENT SEARCHES</div>' +
      (bases.length ? bases.map(function (b) { return '<label style="display:block;padding:4px 0"><input type="checkbox" class="agkb" value="' + b.id + '" ' + (sel.indexOf(b.id) > -1 ? 'checked' : '') + '/> ' + ex(b.name) + ' <span style="color:#7A9CC4;font-size:11px">(' + b.docs.length + ' docs)</span></label>'; }).join('') : '<div style="color:#7A9CC4">None yet. Create one in Workbench &gt; Knowledge.</div>') +
      '<div style="margin:14px 0 6px;font-size:11px;color:#7A9CC4;letter-spacing:1px">TOOLS THE AGENT MAY CALL</div>' +
      (tools.length ? tools.map(function (t) { return '<label style="display:block;padding:4px 0"><input type="checkbox" class="agtl" value="' + t.id + '" ' + ((a.tool_ids || []).indexOf(t.id) > -1 ? 'checked' : '') + '/> ' + ex(t.name) + ' <span style="color:#7A9CC4;font-size:11px">' + ex(t.method) + '</span></label>'; }).join('') : '<div style="color:#7A9CC4">None yet. Add them in Workbench &gt; Knowledge.</div>') +
      '<label style="display:block;padding:8px 0 0;' + (webOk ? '' : 'opacity:.5') + '"><input type="checkbox" id="agWeb" ' + (a.web_search ? 'checked ' : '') + (webOk ? '' : 'disabled') + '/> Web search' + (webOk ? '' : ' (not set up on this server)') + '</label>' +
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
      var tids = Array.prototype.map.call(document.querySelectorAll('#agKbModal .agtl:checked'), function (c) { return c.value; });
      await nxApi('PATCH', '/agents/' + agentId, { knowledge_base_ids: ids, endpoint_slug: ep, tool_ids: tids, web_search: !!(document.getElementById('agWeb') || {}).checked });
      document.getElementById('agKbModal').remove(); toast('Agent updated', 'ok');
      if (window.loadAgentsAndDeployments) await loadAgentsAndDeployments();
      if (window.renderAgentsView) renderAgentsView();
    } catch (e) { toast(e.message, 'err'); }
  };
})();
