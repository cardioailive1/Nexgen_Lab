/* NexgenBOT: a small chat bubble that answers questions from our own pages and guides. */
(function () {
  if (window.__nexgenbot || window.top !== window.self) return;   // one bubble per page; none inside the Console's Home/Product frames
  window.__nexgenbot = true;
  var css = '#nxb-btn{position:fixed;right:22px;bottom:22px;z-index:2147483000;width:56px;height:56px;border-radius:50%;border:0;cursor:pointer;background:#05D2FD;color:#021830;box-shadow:0 8px 28px rgba(5,210,253,.35);display:flex;align-items:center;justify-content:center;transition:transform .2s}' +
    '#nxb-btn:hover{transform:scale(1.07)}#nxb-btn svg{width:26px;height:26px}' +
    '#nxb{position:fixed;right:22px;bottom:92px;z-index:2147483000;width:min(380px,calc(100vw - 32px));height:min(540px,calc(100vh - 120px));display:none;flex-direction:column;background:#0B1725;color:#E6F1F8;border:1px solid rgba(5,210,253,.35);border-radius:16px;box-shadow:0 20px 60px rgba(0,0,0,.5);font:14px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;overflow:hidden}' +
    '#nxb.open{display:flex}#nxb *{box-sizing:border-box}' +
    '#nxb-h{padding:14px 16px;background:#021830;border-bottom:1px solid rgba(5,210,253,.25);display:flex;align-items:center;justify-content:space-between}' +
    '#nxb-h b{font-size:15px;color:#fff}#nxb-h small{display:block;font-size:11px;color:#7FA6BC;font-weight:400}' +
    '#nxb-x{background:none;border:0;color:#7FA6BC;font-size:22px;cursor:pointer;line-height:1}' +
    '#nxb-m{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px}' +
    '.nxb-b{max-width:88%;padding:9px 12px;border-radius:12px;white-space:pre-wrap;word-wrap:break-word}' +
    '.nxb-u{align-self:flex-end;background:#05D2FD;color:#021830;border-bottom-right-radius:4px}' +
    '.nxb-a{align-self:flex-start;background:#132840;border-bottom-left-radius:4px}' +
    '.nxb-s{align-self:flex-start;font-size:12px;color:#7FA6BC}.nxb-s a{color:#05D2FD;margin-right:10px}' +
    '.nxb-q{display:flex;flex-wrap:wrap;gap:6px}.nxb-q button{background:transparent;border:1px solid rgba(5,210,253,.4);color:#05D2FD;border-radius:999px;padding:5px 11px;font-size:12px;cursor:pointer}.nxb-q button:hover{background:rgba(5,210,253,.12)}' +
    '#nxb-f{display:flex;gap:8px;padding:10px;border-top:1px solid rgba(5,210,253,.2);background:#0B1725}' +
    '#nxb-i{flex:1;background:#132840;border:1px solid rgba(5,210,253,.25);border-radius:10px;color:#fff;padding:9px 11px;font:inherit;outline:none}#nxb-i:focus{border-color:#05D2FD}' +
    '#nxb-go{background:#05D2FD;color:#021830;border:0;border-radius:10px;padding:0 14px;font-weight:700;cursor:pointer}#nxb-go:disabled{opacity:.5;cursor:default}' +
    '#nxb-n{padding:0 14px 8px;font-size:11px;color:#5E8499}';
  var st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);
  var btn = document.createElement('button'); btn.id = 'nxb-btn'; btn.type = 'button'; btn.setAttribute('aria-label', 'Ask NexgenBOT');
  btn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>';
  var box = document.createElement('div'); box.id = 'nxb'; box.setAttribute('role', 'dialog'); box.setAttribute('aria-label', 'NexgenBOT');
  box.innerHTML = '<div id="nxb-h"><div><b>NexgenBOT</b><small>Ask about NexGen, plans, the API and the Console</small></div><button id="nxb-x" type="button" aria-label="Close">&times;</button></div><div id="nxb-m"></div><div id="nxb-n">Answers come from our pages and guides. Do not share keys or personal data.</div><form id="nxb-f"><input id="nxb-i" type="text" maxlength="500" placeholder="Type your question" autocomplete="off"><button id="nxb-go" type="submit">Send</button></form>';
  document.body.appendChild(btn); document.body.appendChild(box);
  var msgs = box.querySelector('#nxb-m'), input = box.querySelector('#nxb-i'), go = box.querySelector('#nxb-go'), hist = [], busy = false, started = false;
  function add(cls, text) { var d = document.createElement('div'); d.className = 'nxb-b ' + cls; d.textContent = text; msgs.appendChild(d); msgs.scrollTop = msgs.scrollHeight; return d; }
  function srcs(list) { if (!list || !list.length) return; var d = document.createElement('div'); d.className = 'nxb-s'; d.appendChild(document.createTextNode('Sources: ')); list.forEach(function (s) { var a = document.createElement('a'); a.href = s.url; a.target = '_blank'; a.rel = 'noopener'; a.textContent = s.title; d.appendChild(a); }); msgs.appendChild(d); msgs.scrollTop = msgs.scrollHeight; }
  function ask(q) {
    q = (q || '').trim(); if (!q || busy) return; busy = true; go.disabled = true; input.value = '';
    var chips = msgs.querySelector('.nxb-q'); if (chips) chips.remove();
    add('nxb-u', q); var wait = add('nxb-a', 'Thinking...');
    fetch('/api/nexgenbot/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: q, history: hist.slice(-4) }) })
      .then(function (r) { return r.json().then(function (j) { return { ok: r.ok, j: j }; }); })
      .then(function (x) {
        if (!x.ok) { wait.textContent = (x.j && x.j.error) || 'Something went wrong. Please try again.'; return; }
        wait.textContent = x.j.answer; hist.push({ role: 'user', content: q }, { role: 'assistant', content: x.j.answer }); srcs(x.j.sources);
      })
      .catch(function () { wait.textContent = 'I could not reach the server. Please try again.'; })
      .then(function () { busy = false; go.disabled = false; input.focus(); });
  }
  function open() {
    box.classList.add('open'); input.focus();
    if (!started) {
      started = true; add('nxb-a', 'Hi, I am NexgenBOT. Ask me about NexGen models, plans, the API or the Console.');
      var q = document.createElement('div'); q.className = 'nxb-q';
      ['What does it cost?', 'How do I get an API key?', 'Which models are available?'].forEach(function (t) { var b = document.createElement('button'); b.type = 'button'; b.textContent = t; b.onclick = function () { ask(t); }; q.appendChild(b); });
      msgs.appendChild(q);
    }
  }
  btn.onclick = function () { box.classList.contains('open') ? box.classList.remove('open') : open(); };
  box.querySelector('#nxb-x').onclick = function () { box.classList.remove('open'); };
  box.querySelector('#nxb-f').onsubmit = function (e) { e.preventDefault(); ask(input.value); };
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape') box.classList.remove('open'); });
})();
