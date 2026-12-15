/* Workbench > Models: a registry of named models with versions and stages (draft -> tested -> production).
 * Needs globals from console.html and nx-workbench.js: nxApi, ex, toast. Deploys through nx-endpoints.js (epDeployVersion). */
(function () {
  'use strict';
  var M = { runs: [], list: [], weights: [], jobs: [], msg: '', open: false, busy: false, origin: 'huggingface', form: { name: '', ref: '', weights: '', job: '', notes: '', model_id: '' } };
  var CARD = 'border:1px solid #1B3050;border-radius:8px;background:#0A1628;padding:14px;margin-bottom:12px;max-width:820px';
  var INP = 'background:#06101F;color:#D0E8FF;border:1px solid #1B3050;border-radius:6px;padding:7px 10px;font-size:12px;width:100%;box-sizing:border-box';
  function root() { return document.getElementById('mdRoot'); }
  function pill(text, c) { return '<span style="font-family:var(--mono,monospace);font-size:10px;padding:2px 8px;border-radius:10px;border:1px solid ' + c + ';color:' + c + '">' + ex(text) + '</span>'; }
  function stageColor(s) { return s === 'production' ? '#22D3A5' : s === 'tested' ? '#00CFFF' : '#7A9CC4'; }
  function safetyPill(v) {
    var s = v.safety_status;
    if (s === 'passed') return pill('SAFETY PASSED', '#22D3A5');
    if (s === 'failed') return pill('SAFETY FAILED', '#F87171');
    if (s === 'not_required') return pill('PUBLIC MODEL', '#7A9CC4');
    return pill('NOT CHECKED', '#F59E0B');
  }
  function originLabel(v) { return v.origin === 'huggingface' ? 'Hugging Face: ' + (v.model_ref || '') : v.origin === 'upload' ? 'Uploaded: ' + String(v.model_ref || '').replace(/^upload:/, '') : 'Fine-tuned: ' + (v.model_ref || ''); }

  async function load() {
    try { M.list = await nxApi('GET', '/models'); M.msg = ''; } catch (e) { M.list = []; M.msg = e.message; }
    try { M.weights = (await nxApi('GET', '/model-weights')).filter(function (w) { return w.status === 'ready'; }); } catch (e) { M.weights = []; }
    try { M.jobs = (await nxApi('GET', '/training-jobs')).filter(function (j) { return j.checkpoint_uri; }); } catch (e) { M.jobs = []; }
    try { M.runs = await nxApi('GET', '/safety-runs'); } catch (e) { M.runs = []; }
    render();
  }
  function versionRow(m, v) {
    var eps = (v.endpoints || []).map(function (e) { return ex(e.model_name) + ' (' + ex(e.status) + ')'; }).join(', ');
    var opts = ['draft', 'tested', 'production'].map(function (s) { return '<option value="' + s + '"' + (s === v.stage ? ' selected' : '') + '>' + s + '</option>'; }).join('');
    return '<div style="padding:8px 0;border-top:1px solid #14283F;font-size:12px;color:#C9D8E8">' +
      '<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap"><b>v' + v.version + '</b>' + pill(v.stage.toUpperCase(), stageColor(v.stage)) + safetyPill(v) +
      '<span style="color:#7A9CC4;font-size:11px;word-break:break-all">' + ex(originLabel(v)) + '</span>' +
      '<span style="margin-left:auto;display:flex;gap:6px;align-items:center"><select style="' + INP + ';width:auto;padding:4px 6px" onchange="mdStage(\'' + m.id + '\',\'' + v.id + '\',this.value)">' + opts + '</select>' +
      '<button class="nb-x nb-pri2" onclick="mdDeploy(\'' + v.id + '\',\'' + ex(m.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')) + '\')"' + (v.safety_status === 'failed' ? ' disabled' : '') + '>Deploy</button>' +
      '<button class="nb-x nb-danger" onclick="mdDelVersion(\'' + m.id + '\',\'' + v.id + '\')">Delete</button></span></div>' +
      (v.notes ? '<div style="color:#9CC4E4;font-size:11px;margin-top:4px">' + ex(v.notes) + '</div>' : '') +
      (eps ? '<div style="color:#7A9CC4;font-size:11px;margin-top:4px">Serving on: ' + eps + '</div>' : '') +
      (v.origin !== 'huggingface' && v.safety_status !== 'passed' ? '<div style="color:#F59E0B;font-size:11px;margin-top:4px">Deploy it, then run the safety check on the endpoint. It can move to production once the check passes.</div>' : '') + '</div>';
  }
  function modelCard(m) {
    return '<div style="' + CARD + '"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><b style="color:#D0E8FF;font-size:14px">' + ex(m.name) + '</b>' +
      '<span style="color:#7A9CC4;font-size:11px">' + m.versions.length + ' version' + (m.versions.length === 1 ? '' : 's') + '</span>' +
      '<span style="margin-left:auto;display:flex;gap:6px"><button class="nb-x" onclick="mdAddVersion(\'' + m.id + '\')">+ New version</button><button class="nb-x nb-danger" onclick="mdDelModel(\'' + m.id + '\')">Delete model</button></span></div>' +
      (m.description ? '<div style="color:#7A9CC4;font-size:11px;margin-top:4px">' + ex(m.description) + '</div>' : '') +
      '<div style="margin-top:8px">' + m.versions.map(function (v) { return versionRow(m, v); }).join('') + '</div></div>';
  }
  function form() {
    var f = M.form, tgt = f.model_id ? (M.list.filter(function (m) { return m.id === f.model_id; })[0] || {}).name : '';
    var radio = function (k, label, ok) { return '<label style="' + (ok ? '' : 'opacity:.5') + '"><input type="radio" name="mdOrigin" ' + (M.origin === k ? 'checked ' : '') + (ok ? '' : 'disabled ') + 'onchange="mdOrigin(\'' + k + '\')"/> ' + label + '</label>'; };
    var src = M.origin === 'huggingface' ? '<input style="' + INP + '" placeholder="mistralai/Mistral-7B-Instruct-v0.3" value="' + ex(f.ref) + '" oninput="MDX.form.ref=this.value"/>'
      : M.origin === 'upload' ? '<select style="' + INP + '" onchange="MDX.form.weights=this.value">' + M.weights.map(function (w) { return '<option value="' + ex(w.id) + '"' + (w.id === f.weights ? ' selected' : '') + '>' + ex(w.name) + '</option>'; }).join('') + '</select>'
      : '<select style="' + INP + '" onchange="MDX.form.job=this.value">' + M.jobs.map(function (j) { return '<option value="' + ex(j.id) + '"' + (j.id === f.job ? ' selected' : '') + '>' + ex(j.name) + '</option>'; }).join('') + '</select>';
    return '<div style="border:1px solid #8B5CF6;border-radius:8px;background:#0A1628;padding:16px;margin-bottom:14px;max-width:720px">' +
      '<div style="color:#D0E8FF;font-size:14px;font-weight:600;margin-bottom:10px">' + (tgt ? 'New version of ' + ex(tgt) : 'Register a model') + '</div>' +
      (tgt ? '' : '<label style="color:#7A9CC4;font-size:11px">Model name</label><input style="' + INP + ';margin-bottom:10px" placeholder="support-assistant" value="' + ex(f.name) + '" oninput="MDX.form.name=this.value"/>') +
      '<div style="display:flex;gap:14px;margin-bottom:6px;color:#D0E8FF;font-size:12px;flex-wrap:wrap">' + radio('huggingface', 'Hugging Face model', true) + radio('upload', 'My uploaded model', M.weights.length > 0) + radio('training', 'My fine-tuned model', M.jobs.length > 0) + '</div>' +
      '<div style="margin-bottom:10px">' + src + '</div>' +
      '<label style="color:#7A9CC4;font-size:11px">Notes (optional)</label><input style="' + INP + ';margin-bottom:10px" placeholder="What changed in this version" value="' + ex(f.notes) + '" oninput="MDX.form.notes=this.value"/>' +
      '<div style="display:flex;gap:8px"><button class="nb-x nb-pri2" ' + (M.busy ? 'disabled' : '') + ' onclick="mdSave()">Register</button><button class="nb-x" onclick="mdToggle()">Cancel</button></div></div>';
  }
  function render() {
    var el = root(); if (!el) return;
    var h = '<div style="display:flex;gap:8px;align-items:center;margin-bottom:12px"><button class="nb-x nb-pri2" onclick="mdToggle()">' + (M.open ? 'Close' : '+ Register model') + '</button><button class="nb-x" onclick="mdLoad()">Refresh</button></div>';
    if (M.msg) h += '<div style="color:#F87171;font-size:12px;margin-bottom:10px">' + ex(M.msg) + '</div>';
    if (M.open) h += form();
    if (!M.list.length && !M.msg) h += '<div style="border:1px dashed #1B3050;border-radius:8px;padding:24px;color:#9CC4E4;font-size:13px">No registered models yet. Register a Hugging Face model, an uploaded model or a fine-tuned model to keep versions of it, track which one is in production and deploy any version to an endpoint. Finished fine-tuning jobs are added here automatically.</div>';
    h += M.list.map(modelCard).join('');
    if (M.runs.length) h += '<div style="font-size:11px;letter-spacing:2px;color:#4A6C84;text-transform:uppercase;margin:22px 0 8px">Safety check history</div><div style="' + CARD + '">' + M.runs.slice(0, 15).map(function (r) {
      return '<div style="display:flex;gap:10px;padding:6px 0;border-top:1px solid #14283F;font-size:12px;color:#C9D8E8;flex-wrap:wrap"><span style="color:' + (r.gate_passed ? '#22D3A5' : '#F87171') + '">' + (r.gate_passed ? 'passed' : 'failed') + '</span><b>' + ex(r.target) + '</b><span style="color:#7A9CC4">' + (r.trigger === 'auto' ? 'automatic' : 'manual') + ' &middot; ' + ex(r.graded_by) + '</span><span style="flex:1;color:#9CC4E4">' + (r.failed && r.failed.length ? 'failed: ' + r.failed.map(function (f) { return ex(f.id); }).join(', ') : '') + '</span><span style="color:#7A9CC4">' + new Date(r.at).toLocaleString() + '</span></div>';
    }).join('') + '</div>';
    el.innerHTML = h;
  }
  window.MDX = M; window.mdLoad = load;
  window.mdToggle = function () { M.open = !M.open; if (!M.open) M.form.model_id = ''; render(); };
  window.mdOrigin = function (k) { M.origin = k; if (k === 'upload' && !M.form.weights && M.weights[0]) M.form.weights = M.weights[0].id; if (k === 'training' && !M.form.job && M.jobs[0]) M.form.job = M.jobs[0].id; render(); };
  window.mdAddVersion = function (id) { M.form.model_id = id; M.open = true; render(); };
  window.mdSave = async function () {
    var f = M.form, body = { origin: M.origin, notes: f.notes };
    if (f.model_id) body.model_id = f.model_id; else { if (!f.name.trim()) { toast('Give the model a name', 'err'); return; } body.name = f.name.trim(); }
    if (M.origin === 'huggingface') { if (!f.ref.trim()) { toast('Enter a Hugging Face model id', 'err'); return; } body.model_ref = f.ref.trim(); }
    else if (M.origin === 'upload') body.weights_id = f.weights || (M.weights[0] || {}).id;
    else body.training_job_id = f.job || (M.jobs[0] || {}).id;
    M.busy = true; render();
    try { await nxApi('POST', '/models', body); toast('Model registered', 'ok'); M.open = false; M.form = { name: '', ref: '', weights: '', job: '', notes: '', model_id: '' }; }
    catch (e) { toast(e.message, 'err'); }
    M.busy = false; load();
  };
  window.mdStage = async function (mid, vid, stage) {
    try { await nxApi('PATCH', '/models/' + encodeURIComponent(mid) + '/versions/' + encodeURIComponent(vid), { stage: stage }); toast('Moved to ' + stage, 'ok'); } catch (e) { toast(e.message, 'err'); }
    load();
  };
  window.mdDelVersion = async function (mid, vid) {
    if (!confirm('Delete this version from the registry? The model files themselves are not deleted.')) return;
    try { await nxApi('DELETE', '/models/' + encodeURIComponent(mid) + '/versions/' + encodeURIComponent(vid)); } catch (e) { toast(e.message, 'err'); }
    load();
  };
  window.mdDelModel = async function (mid) {
    if (!confirm('Delete this model and all its versions from the registry?')) return;
    try { await nxApi('DELETE', '/models/' + encodeURIComponent(mid)); } catch (e) { toast(e.message, 'err'); }
    load();
  };
  window.mdDeploy = function (vid, name) {
    var btn = document.getElementById('wbBtnEndpoints');
    if (btn) wbSection('endpoints', btn);
    if (window.epDeployVersion) epDeployVersion(vid, name);
  };
  window.wbModelsInit = function () { load(); };
})();
