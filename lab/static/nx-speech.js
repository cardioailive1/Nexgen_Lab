/* Workbench > Speech: type text, press Speak, hear it (and download it).
 * Calls POST /v1/audio/speech, which forwards to the text-to-speech model server (a separate model from chat).
 * Needs globals from console.html: getNexGenKey, getSupabaseAccessToken, getActiveOrg, loadOrgs, getBackendUrl, ex, toast. */
(function () {
  'use strict';
  var MAX = 4000, S = { busy: false, url: null, msg: '', msgKind: '', text: '', voice: '' };
  function root() { return document.getElementById('spRoot'); }

  async function authHeaders() {
    var h = { 'Content-Type': 'application/json' }, key = getNexGenKey();
    if (key) { h['Authorization'] = 'Bearer ' + key; return h; }
    var tok = await getSupabaseAccessToken();
    if (!tok) throw new Error('Please sign in first.');
    if (!getActiveOrg() && typeof loadOrgs === 'function') { try { await loadOrgs(); } catch (_e) {} }
    var org = getActiveOrg();
    if (!org) throw new Error('Create an organization first (Organization tab).');
    h['Authorization'] = 'Bearer ' + tok; h['x-nexgen-org'] = org.id;
    return h;
  }
  function friendly(status, em) {
    if (status === 503) return 'Speech is not turned on for this server yet.';
    if (status === 402) return 'You are out of credit. Open the Usage tab to add credit.';
    if (status === 403 && /paid plan/i.test(em)) return 'Speech is available on paid plans.';
    if (status === 429) return em || 'Too many requests. Wait a moment and try again.';
    if (status === 502) return 'The speech model could not be reached. Check that its server is running, then try again.';
    if (status === 401) return 'Your sign-in expired or the API key is not valid.';
    return em || ('Something went wrong (HTTP ' + status + ').');
  }
  function clearAudio() { if (S.url) { URL.revokeObjectURL(S.url); S.url = null; } }

  async function speak() {
    var ta = document.getElementById('spText'), vo = document.getElementById('spVoice');
    S.text = ta ? ta.value : S.text; S.voice = vo ? vo.value.trim() : S.voice;
    var text = S.text.trim();
    if (!text) { S.msg = 'Type some text first.'; S.msgKind = 'err'; return render(); }
    if (text.length > MAX) { S.msg = 'The text is limited to ' + MAX + ' characters.'; S.msgKind = 'err'; return render(); }
    S.busy = true; S.msg = 'Generating speech. The first request can take a little longer.'; S.msgKind = ''; clearAudio(); render();
    try {
      var body = { input: text }; if (S.voice) body.voice = S.voice;
      var r = await fetch(getBackendUrl() + '/v1/audio/speech', { method: 'POST', headers: await authHeaders(), body: JSON.stringify(body) });
      if (!r.ok) {
        var e = await r.json().catch(function () { return {}; });
        var em = (e.error && (e.error.message || e.error)) || '';
        throw new Error(friendly(r.status, typeof em === 'string' ? em : ''));
      }
      var blob = await r.blob();
      S.url = URL.createObjectURL(blob); S.msg = 'Done.'; S.msgKind = 'ok';
    } catch (err) { S.msg = err.message || 'Speech failed.'; S.msgKind = 'err'; }
    S.busy = false; render();
    var au = document.getElementById('spAudio'); if (au && S.url) { try { await au.play(); } catch (_e) {} }
  }

  function render() {
    var el = root(); if (!el) return;
    var col = S.msgKind === 'err' ? '#F87171' : S.msgKind === 'ok' ? '#22D3A5' : '#7A9CC4';
    el.innerHTML =
      '<div style="max-width:760px;display:flex;flex-direction:column;gap:12px">'
      + '<div style="font-size:12px;color:var(--muted)">Type text and press Speak. It is read by a separate text-to-speech model, not the chat model, so it works even when no chat model is running. The speech model server has to be running.</div>'
      + '<textarea id="spText" maxlength="' + MAX + '" rows="7" placeholder="Type or paste the text you want to hear..." style="width:100%;box-sizing:border-box;padding:10px 12px;border-radius:8px;border:1px solid var(--b2);background:var(--panel);color:var(--text);font-size:14px;line-height:1.5;resize:vertical">' + ex(S.text) + '</textarea>'
      + '<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">'
      +   '<input id="spVoice" type="text" value="' + ex(S.voice) + '" placeholder="Voice (optional, e.g. Vivian)" style="padding:8px 10px;border-radius:6px;border:1px solid var(--b2);background:var(--panel);color:var(--text);font-size:13px;width:230px"/>'
      +   '<button class="ng-btn ng-btn-primary" id="spGo" ' + (S.busy ? 'disabled' : '') + ' onclick="wbSpeechSpeak()">' + (S.busy ? '&#8987; Generating...' : '&#128266; Speak') + '</button>'
      +   '<span id="spCount" style="font-family:var(--mono,monospace);font-size:11px;color:var(--muted)">' + S.text.length + ' / ' + MAX + '</span>'
      + '</div>'
      + (S.msg ? '<div style="font-size:12.5px;color:' + col + '">' + ex(S.msg) + '</div>' : '')
      + (S.url ? '<div style="display:flex;flex-direction:column;gap:8px"><audio id="spAudio" controls src="' + S.url + '" style="width:100%"></audio><a class="ng-btn ng-btn-secondary" download="nexgen-speech.wav" href="' + S.url + '" style="align-self:flex-start;text-decoration:none">&#11015; Download audio</a></div>' : '')
      + '</div>';
    var ta = document.getElementById('spText');
    if (ta) ta.oninput = function () { S.text = ta.value; var c = document.getElementById('spCount'); if (c) c.textContent = ta.value.length + ' / ' + MAX; };
  }

  window.wbSpeechInit = render;
  window.wbSpeechSpeak = speak;
})();
