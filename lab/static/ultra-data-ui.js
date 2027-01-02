/* NexGen Ultra data collection tab (text + vision + voice).
   Uses the Lab's globals (state, dc, card, btn, field, modHeader, api, render, getBackendUrl).
   Server side: /api/ultra-data/* (lab/ultra-data.js). */
(function () {
  'use strict';

  const U = window.__ultra = {
    cfg: null, summary: null, list: null, skipped: null, loaded: false,
    tab: 'text', domain: null, language: 'en', scope: '', busy: '', msg: null, err: null,
    text: { prompt: '', response: '' }, file: null, caption: '', transcript: '', reply: '', zip: null,
    rec: { on: false, ms: 0, blob: null, url: null, recorder: null, timer: null, stream: null },
    f: { modality: '', qc: 'attention', review: '', page: 0 }, showSkipped: false, edit: {}, groups: null,
  };
  const PAGE = 20;
  const mono = 'font-family:var(--mono);';
  const sel = 'width:100%;padding:6px 10px;background:var(--panel);color:var(--text);border:1px solid var(--border);border-radius:4px;' + mono + 'font-size:11px;outline:none';
  const area = sel + ';resize:vertical';
  const LANGS = [['en','English'],['zh','Chinese'],['es','Spanish'],['fr','French'],['de','German'],['it','Italian'],['pt','Portuguese'],['ru','Russian'],['ja','Japanese'],['ko','Korean'],['ar','Arabic'],['hi','Hindi'],['id','Indonesian'],['th','Thai'],['vi','Vietnamese'],['tr','Turkish'],['ur','Urdu']];
  const MOD_LABEL = { text: 'TEXT', vision: 'VISION', voice: 'VOICE' };
  const MOD_ICON = { text: '✎', vision: '🖼', voice: '🎙' };
  const QC_COLOR = { passed: 'var(--green,#4ade80)', review: 'var(--yellow,#fbbf24)', failed: 'var(--red,#f87171)', unchecked: 'var(--text3)' };

  const base = () => getBackendUrl();
  async function post(path, body) {
    const r = await fetch(base() + path, { method: 'POST', credentials: 'include', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  }
  async function postForm(path, fd) {
    const r = await fetch(base() + path, { method: 'POST', credentials: 'include', body: fd });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  }
  async function patch(path, body) {
    const r = await fetch(base() + path, { method: 'PATCH', credentials: 'include', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  }
  const get = path => api('GET', path);

  async function refresh() {
    try {
      const q = new URLSearchParams({ limit: PAGE, offset: U.f.page * PAGE });
      if (U.f.modality) q.set('modality', U.f.modality);
      if (U.f.qc) q.set('qc', U.f.qc);
      if (U.f.review) q.set('review', U.f.review);
      const [summary, list] = await Promise.all([get('/api/ultra-data/summary'), get('/api/ultra-data?' + q)]);
      U.summary = summary; U.list = list;
    } catch (e) { U.err = e.message; }
    render();
  }
  async function loadAll() {
    U.loaded = true;
    try {
      [U.cfg, U.groups] = await Promise.all([get('/api/ultra-data/config'), get('/api/ultra-data/groups')]);
      if (!U.domain && U.groups.length) U.domain = U.groups[0].domains[0];
    } catch (e) { U.err = e.message; }
    await refresh();
  }
  async function loadSkipped() { try { U.skipped = await get('/api/ultra-data/skipped'); } catch (e) { U.err = e.message; } render(); }

  function run(label, fn) {
    return async () => {
      if (U.busy) return;
      U.busy = label; U.err = null; U.msg = null; render();
      try { await fn(); } catch (e) { U.err = e.message; }
      U.busy = ''; await refresh();
    };
  }

  // ── Collection actions ─────────────────────────────────────────────────────
  const addText = run('Saving text', async () => {
    await post('/api/ultra-data/text', { domain: U.domain, language: U.language, prompt: U.text.prompt, response: U.text.response });
    U.text = { prompt: '', response: '' }; U.msg = 'Text example saved.';
  });
  const addImage = run('Uploading image', async () => {
    if (!U.file) throw new Error('Choose an image first.');
    const fd = new FormData(); fd.append('file', U.file); fd.append('domain', U.domain); fd.append('language', U.language);
    if (U.caption.trim()) fd.append('caption', U.caption.trim());
    await postForm('/api/ultra-data/image', fd);
    U.file = null; U.caption = ''; U.msg = 'Image saved.';
  });
  const addAudio = run('Uploading audio', async () => {
    const file = U.file || (U.rec.blob && new File([U.rec.blob], 'recording.' + (U.rec.blob.type.includes('mp4') ? 'm4a' : 'webm'), { type: U.rec.blob.type }));
    if (!file) throw new Error('Choose an audio file or record a clip first.');
    const fd = new FormData(); fd.append('file', file); fd.append('domain', U.domain); fd.append('language', U.language);
    if (U.transcript.trim()) fd.append('transcript', U.transcript.trim());
    if (U.reply.trim()) fd.append('response', U.reply.trim());
    const out = await postForm('/api/ultra-data/audio', fd);
    U.file = null; U.transcript = ''; U.reply = ''; clearRecording();
    U.msg = 'Clip saved (' + (out.duration_ms / 1000).toFixed(1) + ' s).' + ((out.warnings || []).length ? ' Warning: ' + out.warnings.map(w => w.message).join(' ') : '');
  });
  const addZip = run('Importing ZIP', async () => {
    if (!U.zip) throw new Error('Choose a ZIP first.');
    const fd = new FormData(); fd.append('file', U.zip); fd.append('domain', U.domain); fd.append('language', U.language);
    const out = await postForm('/api/ultra-data/upload-zip', fd);
    U.zip = null;
    U.msg = `${out.created} of ${out.total} imported.` + (out.skipped.length ? ' Skipped: ' + out.skipped.slice(0, 5).map(s => `${s.name} (${s.reason})`).join('; ') + (out.skipped.length > 5 ? ` and ${out.skipped.length - 5} more (see Skipped list).` : '') : '');
  });

  // ── Recording ──────────────────────────────────────────────────────────────
  function clearRecording() {
    if (U.rec.url) URL.revokeObjectURL(U.rec.url);
    clearInterval(U.rec.timer);
    if (U.rec.stream) U.rec.stream.getTracks().forEach(t => t.stop());
    U.rec = { on: false, ms: 0, blob: null, url: null, recorder: null, timer: null, stream: null };
  }
  async function startRecording() {
    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') throw new Error('This browser cannot record audio. Upload a file instead.');
      clearRecording(); U.file = null;
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      const rec = new MediaRecorder(stream), chunks = [];
      rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
      rec.onstop = () => {
        clearInterval(U.rec.timer); stream.getTracks().forEach(t => t.stop());
        const blob = new Blob(chunks, { type: rec.mimeType || 'audio/webm' });
        U.rec.on = false; U.rec.blob = blob; U.rec.url = URL.createObjectURL(blob); render();
      };
      const t0 = Date.now();
      U.rec = { on: true, ms: 0, blob: null, url: null, recorder: rec, stream, timer: setInterval(() => {
        U.rec.ms = Date.now() - t0;
        const el = document.getElementById('ultra-rec-time'); if (el) el.textContent = (U.rec.ms / 1000).toFixed(1) + ' s';
        if (U.rec.ms >= 120000) stopRecording();
      }, 200) };
      rec.start(); render();
    } catch (e) { U.err = e.name === 'NotAllowedError' ? 'Microphone permission was denied.' : e.message; render(); }
  }
  function stopRecording() { if (U.rec.recorder && U.rec.recorder.state !== 'inactive') U.rec.recorder.stop(); }

  // ── Pipeline actions ───────────────────────────────────────────────────────
  const scopeBody = () => ({ ...(U.scope ? { modality: U.scope } : {}) });
  const generateAll = run('Generating captions/transcripts', async () => {
    let done = 0, failed = 0, guard = 0, last = null;
    while (guard++ < 200) {
      const r = await post('/api/ultra-data/generate-bulk', U.scope === 'text' ? { modality: 'text' } : scopeBody());
      done += r.processed; failed += r.failed; last = r.last_error;
      U.busy = `Generating… ${done} done`; render();
      if (r.remaining <= 0 || (r.processed === 0)) break;
    }
    U.msg = `${done} generated` + (failed ? `, ${failed} failed (${last})` : '') + '.';
    if (done === 0 && !failed) U.msg = 'Nothing is waiting for a caption or transcript.';
  });
  const checkAll = run('Running quality check', async () => {
    let n = 0, guard = 0;
    while (guard++ < 200) {
      const r = await post('/api/ultra-data/check-bulk', scopeBody());
      n += r.checked; U.busy = `Checking… ${n} done`; render();
      if (r.remaining <= 0 || r.checked === 0) break;
    }
    U.msg = n ? `${n} item(s) checked.` : 'Nothing is waiting for a quality check.';
  });
  const approvePassed = run('Approving', async () => {
    const r = await post('/api/ultra-data/approve-passed', scopeBody());
    U.msg = `${r.approved} item(s) that passed cleanly were approved. Items marked "review" still need your decision.`;
  });
  const loadProPreview = async () => { try { U.pro = await get('/api/ultra-data/import-pro-vision/preview'); } catch (e) { U.err = e.message; } render(); };
  const importPro = run('Importing Pro vision data', async () => {
    const r = await post('/api/ultra-data/import-pro-vision', {});
    U.pro = null;
    U.msg = `Imported ${r.imported} Pro vision items (${r.duplicates} already in Ultra). Rule check: ${r.passed} passed, ${r.needs_review} need review, ${r.failed_checks} failed. They were not judged by AI or approved; use Approve All Passed (scope: Vision only) when ready.`;
  });
  const loadFlashPreview = async () => { try { U.flash = await get('/api/ultra-data/import-flash-text/preview'); } catch (e) { U.err = e.message; } render(); };
  const importFlash = run('Importing Flash text data', async () => {
    const r = await post('/api/ultra-data/import-flash-text', {});
    U.flash = null;
    const unk = Object.keys(r.unknown_domain || {});
    U.msg = `Imported ${r.imported} Flash text items: ${r.approved} passed the check and arrived approved, ${r.needs_review} need review, ${r.failed_checks} failed. Skipped ${r.multi_turn_skipped} multi-turn, ${r.duplicates} duplicates` + (unk.length ? `, and domains not in Ultra: ${unk.join(', ')} (add them, then import again)` : '') + '.';
  });
  const generateOne = id => run('Generating', async () => { await post('/api/ultra-data/' + id + '/generate'); })();
  const checkOne = id => run('Checking', async () => { await post('/api/ultra-data/' + id + '/check'); })();
  const decide = (id, review_status) => run('Saving', async () => { await patch('/api/ultra-data/' + id, { review_status }); })();
  const uploadReply = (id, file) => run('Uploading spoken reply', async () => {
    const fd = new FormData(); fd.append('file', file);
    const out = await postForm('/api/ultra-data/' + id + '/reply-audio', fd);
    U.msg = 'Spoken reply saved (' + (out.reply_duration_ms / 1000).toFixed(1) + ' s).' + ((out.warnings || []).length ? ' Warning: ' + out.warnings.map(w => w.message).join(' ') : '');
  })();
  const removeReply = id => run('Removing spoken reply', async () => { await api('DELETE', '/api/ultra-data/' + id + '/reply-audio'); })();
  const removeOne = id => { if (!confirm('Delete this item permanently?')) return; run('Deleting', async () => { await api('DELETE', '/api/ultra-data/' + id); })(); };
  const saveEdit = (r) => run('Saving edit', async () => {
    const e = U.edit[r.id]; if (!e) return;
    await patch('/api/ultra-data/' + r.id, e); delete U.edit[r.id];
    U.msg = 'Saved. The item was reset; run the quality check again.';
  })();
  const setEdit = (id, k, v) => { U.edit[id] = { ...(U.edit[id] || {}), [k]: v }; };

  // ── Rendering ──────────────────────────────────────────────────────────────
  const pill = (text, color) => dc('span', { style: mono + `font-size:8px;padding:2px 8px;border-radius:10px;border:1px solid ${color};color:${color};white-space:nowrap` }, text);
  const note = (text, color) => dc('div', { style: mono + `font-size:10px;line-height:1.6;padding:10px;border-radius:6px;margin-bottom:12px;border:1px solid ${color};color:${color}` }, text);
  const hint = text => dc('div', { style: mono + 'font-size:9px;color:var(--text3);line-height:1.7;margin-bottom:12px' }, text);

  function tallyBox(t, title) {
    const cell = (label, n, color) => dc('div', { style: 'text-align:center;min-width:56px' },
      dc('div', { style: mono + `font-size:15px;font-weight:700;color:${color || 'var(--text)'}` }, String(n)),
      dc('div', { style: mono + 'font-size:8px;color:var(--text3)' }, label));
    return dc('div', { style: 'flex:1;min-width:260px;padding:12px;border:1px solid var(--border);border-radius:6px' },
      dc('div', { style: mono + 'font-size:10px;font-weight:600;color:var(--text);margin-bottom:10px' }, title),
      dc('div', { style: 'display:flex;gap:10px;flex-wrap:wrap' },
        cell('TOTAL', t.total), cell('NO CONTENT', t.awaiting_content, t.awaiting_content ? 'var(--yellow,#fbbf24)' : null),
        cell('UNCHECKED', t.unchecked), cell('PASSED', t.passed, 'var(--green,#4ade80)'),
        cell('REVIEW', t.review, 'var(--yellow,#fbbf24)'), cell('FAILED', t.failed, 'var(--red,#f87171)'),
        cell('APPROVED', t.approved, 'var(--cyan,#00CFFF)')));
  }

  function progressCard() {
    const s = U.summary;
    return card(
      dc('div', { className: 'card-label' }, 'COLLECTION PROGRESS'),
      hint('Pipeline: 1) Collect  →  2) Caption / transcribe  →  3) Quality check  →  4) Approve  →  5) Export. Only approved items that passed the check are exported. Aim for ~100 approved examples per domain per modality before training, then evaluate before collecting more.'),
      !s ? dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…')
        : dc('div', { style: 'display:flex;gap:10px;flex-wrap:wrap' }, ...s.by_modality.map(m => tallyBox(m, `${MOD_ICON[m.modality]} ${MOD_LABEL[m.modality]}`))),
      s && dc('div', { style: mono + 'font-size:9px;color:var(--text3);margin-top:12px;line-height:1.8' },
        (s.by_language && s.by_language.length ? ['Languages: ' + s.by_language.map(l => l.language + ' ' + l.count).join(' · ')] : []).concat(s.by_group.map(g => `${g.group_name}: ${g.modalities.text} text · ${g.modalities.vision} vision · ${g.modalities.voice} voice · ${g.approved} approved`)).join('\n').split('\n').map(l => dc('div', {}, l))));
  }

  function actionsCard() {
    const c = U.cfg || {};
    const scopeEl = dc('select', { style: sel, onChange: e => { U.scope = e.target.value; } },
      dc('option', { value: '' }, 'All types'), dc('option', { value: 'text' }, 'Text only'), dc('option', { value: 'vision' }, 'Vision only'), dc('option', { value: 'voice' }, 'Voice only'));
    scopeEl.value = U.scope;
    const b = !!U.busy;
    return card(
      dc('div', { className: 'card-label' }, 'QUALITY PIPELINE'),
      U.cfg && !c.audio_processing && note('Audio processing (ffmpeg) is not available on this server, so voice uploads will be rejected.', 'var(--red,#f87171)'),
      U.cfg && !c.transcription && note('Automatic transcription is off. Add GROQ_API_KEY (or OPENAI_API_KEY) on the server to transcribe clips automatically; until then type the transcript.', 'var(--yellow,#fbbf24)'),
      U.cfg && c.transcription && note('Automatic transcription is on (' + c.transcription_provider + '). Clips uploaded without a transcript are transcribed on upload.', 'var(--green,#4ade80)'),
      U.cfg && !c.ai_judge && note('AI judge is off (no NexGen judge endpoint and no ANTHROPIC_API_KEY). The quality check runs the rule checks only.', 'var(--yellow,#fbbf24)'),
      U.cfg && c.ai_judge && note('AI judge: ' + (c.judge_provider === 'nexgen' ? 'NexGen judge model (text and voice transcripts)' : 'Claude') + (c.image_captions ? '; image scoring and captions use Claude.' : '; image captions and image scoring are off without ANTHROPIC_API_KEY.'), 'var(--green,#4ade80)'),
      field('SCOPE', scopeEl),
      dc('div', { style: 'margin-top:10px;display:flex;gap:8px;flex-wrap:wrap' },
        btn('✎ Generate Captions / Transcripts', 'btn-sm btn-cyan', generateAll, b),
        btn('✔ Re-run Checks Now', 'btn-sm btn-muted', checkAll, b),
        btn('★ Approve All Passed', 'btn-sm btn-cyan', approvePassed, b),
        dc('a', { href: base() + '/api/ultra-data/export' + (U.scope ? '?modality=' + U.scope : ''), style: 'text-decoration:none' }, btn('⬇ Export Approved', 'btn-sm btn-muted')),
        dc('a', { href: base() + '/api/ultra-data/export-speech', style: 'text-decoration:none', title: 'Approved voice records that have a spoken reply and reply text, for fine-tuning a separate text-to-speech model' }, btn('⬇ Speech-output set', 'btn-sm btn-muted'))),
      dc('div', { style: mono + 'font-size:9px;color:var(--text3);margin-top:10px;line-height:1.7' },
        'Checks run automatically after every upload, caption and edit. They apply hard rules (text length, duplicates, placeholders; image size and caption sanity; audio duration 1-120 s, decodable, not silent, transcript length vs. duration) and an AI judge score. FAILED items cannot be approved. REVIEW items (warnings) need your decision. VOICE clips decide themselves: a clip that passes the check is approved automatically, and one that does not pass is rejected (you can still override a rejected clip that only had warnings).'),
      U.busy && dc('div', { style: mono + 'font-size:10px;color:var(--cyan,#00CFFF);margin-top:10px' }, '⟳ ' + U.busy));
  }

  function domainField() {
    const el = dc('select', { style: sel, onChange: e => { U.domain = e.target.value; } });
    (U.groups || []).forEach(g => g.domains.forEach(d => el.append(dc('option', { value: d }, `${d} (${g.name})`))));
    el.value = U.domain || '';
    const gsel = dc('select', { style: sel.replace('width:100%', 'width:auto'), onChange: e => { U.newGroup = e.target.value; } }, ...(U.groups || []).map(g => dc('option', { value: g.id }, g.name)));
    gsel.value = U.newGroup || (U.groups && U.groups[0] ? U.groups[0].id : '');
    const nameIn = dc('input', { type: 'text', placeholder: 'new domain, e.g. agriculture', style: sel.replace('width:100%', 'width:200px'), onInput: e => { U.newName = e.target.value; } });
    nameIn.value = U.newName || '';
    const lsel = dc('select', { style: sel, onChange: e => { U.language = e.target.value; } }, ...LANGS.map(([c, n]) => dc('option', { value: c }, `${n} (${c})`)));
    lsel.value = U.language;
    return dc('div', {}, field('DOMAIN', el), field('LANGUAGE (spoken or written in this item)', lsel),
      dc('div', { style: 'display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:-4px 0 10px' }, nameIn, gsel,
        btn('+ Add domain', 'btn-sm btn-muted', run('Adding domain', async () => {
          const g = await post('/api/ultra-data/domains', { domain: U.newName || '', group_id: gsel.value || U.newGroup || (U.groups[0] && U.groups[0].id) });
          U.groups = g; const n = U.newName.trim().toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, ''); U.domain = n; U.newName = ''; U.msg = `Domain '${n}' added.`;
        }), !!U.busy)));
  }
  const fileInput = (accept, onPick, label) => dc('input', { type: 'file', accept, style: sel.replace('width:100%;', 'width:100%;') + ';font-size:10px', onChange: e => { onPick(e.target.files?.[0] || null); render(); } });
  const ta = (rows, val, onIn, ph) => { const el = dc('textarea', { rows, style: area, placeholder: ph || '', onInput: e => onIn(e.target.value) }); el.value = val; return el; };

  function collectForm() {
    const t = U.tab, b = !!U.busy;
    if (t === 'text') return dc('div', {},
      hint('A prompt and the ideal response, as a normal chat example. Both are checked for length, placeholders and exact duplicates.'),
      field('USER PROMPT', ta(3, U.text.prompt, v => { U.text.prompt = v; })),
      field('IDEAL RESPONSE', ta(6, U.text.response, v => { U.text.response = v; })),
      dc('div', { style: 'margin-top:10px' }, btn('＋ Save Text Example', 'btn btn-cyan btn-full', addText, b)));
    if (t === 'vision') return dc('div', {},
      hint('Same rules as Pro Vision Data: JPEG/PNG/WebP, at least 200x200 px, no exact duplicates. Leave the caption blank to generate one.'),
      field('IMAGE FILE', fileInput('.jpg,.jpeg,.png,.webp', f => { U.file = f; })),
      U.file && dc('div', { style: mono + 'font-size:9px;color:var(--cyan,#00CFFF);margin:-6px 0 6px' }, '✓ ' + U.file.name),
      field('CAPTION (optional)', ta(3, U.caption, v => { U.caption = v; })),
      dc('div', { style: 'margin-top:10px' }, btn('⬆ Upload Image', 'btn btn-cyan btn-full', addImage, b)));
    if (t === 'voice') {
      const r = U.rec;
      return dc('div', {},
        hint('Clips must be 1-120 s, decodable, and not silent. They are converted to 16 kHz mono WAV. Provide the transcript (what is said); optionally the assistant reply you want the model to give. With a reply, the example is "audio → reply"; without one, it is "audio → transcript".'),
        dc('div', { style: 'display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:10px' },
          !r.on && btn('🎙 Record', 'btn-sm btn-cyan', startRecording, b),
          r.on && btn('■ Stop', 'btn-sm btn-red', stopRecording),
          r.on && dc('span', { id: 'ultra-rec-time', style: mono + 'font-size:11px;color:var(--red,#f87171)' }, (r.ms / 1000).toFixed(1) + ' s'),
          r.blob && btn('Discard', 'btn-sm btn-muted', () => { clearRecording(); render(); })),
        r.url && dc('audio', { src: r.url, controls: true, style: 'width:100%;margin-bottom:10px' }),
        field('…OR AUDIO FILE (wav, mp3, m4a, ogg, webm, flac)', fileInput('audio/*,.wav,.mp3,.m4a,.ogg,.webm,.flac,.opus', f => { U.file = f; if (f) clearRecording(); })),
        U.file && dc('div', { style: mono + 'font-size:9px;color:var(--cyan,#00CFFF);margin:-6px 0 6px' }, '✓ ' + U.file.name),
        field('TRANSCRIPT (leave blank to auto-transcribe)', ta(3, U.transcript, v => { U.transcript = v; })),
        field('ASSISTANT REPLY (optional)', ta(3, U.reply, v => { U.reply = v; })),
        dc('div', { style: 'margin-top:10px' }, btn('⬆ Upload Clip', 'btn btn-cyan btn-full', addAudio, b || r.on)));
    }
    return dc('div', {},
      hint('Images and audio together in one ZIP (up to 200 files). Optional sidecar text files: "name.txt" next to "name.png" = caption, next to "name.wav" = transcript; "name.reply.txt" = assistant reply for a clip.'),
      field('ZIP FILE', fileInput('.zip', f => { U.zip = f; })),
      U.zip && dc('div', { style: mono + 'font-size:9px;color:var(--cyan,#00CFFF);margin:-6px 0 6px' }, '✓ ' + U.zip.name),
      dc('div', { style: 'margin-top:10px' }, btn('⬆ Import ZIP', 'btn btn-cyan btn-full', addZip, b)));
  }

  function proImportCard() {
    const p = U.pro;
    return card(
      dc('div', { className: 'card-label' }, 'IMPORT FROM NEXGEN PRO'),
      hint('Copies every captioned Pro vision image and its caption into Ultra. Pro is not changed, and the image files are shared, so nothing is re-uploaded. Safe to run again: only new items are added.'),
      !p ? btn('Check what can be imported', 'btn-sm btn-muted', loadProPreview, !!U.busy)
        : dc('div', {},
          dc('div', { style: mono + 'font-size:10px;color:var(--text2);margin-bottom:10px;line-height:1.8' }, `${p.pro_captioned} captioned in Pro · ${p.already_in_ultra} already in Ultra · ${p.to_import} to import`),
          btn(p.to_import ? `Import ${p.to_import} items` : 'Nothing new to import', 'btn btn-cyan btn-full', importPro, !!U.busy || !p.to_import)));
  }

  function flashImportCard() {
    const p = U.flash;
    const unk = p ? Object.entries(p.unknown_domain || {}) : [];
    return card(
      dc('div', { className: 'card-label' }, 'IMPORT FROM NEXGEN FLASH'),
      hint('Copies approved Flash text examples (one question, one answer) into Ultra. Flash is not changed. Items that pass the rule check keep their approval; the rest go to Needs review. Multi-turn conversations are skipped. Safe to run again: only new items are added.'),
      !p ? btn('Check what can be imported', 'btn-sm btn-muted', loadFlashPreview, !!U.busy)
        : dc('div', {},
          dc('div', { style: mono + 'font-size:10px;color:var(--text2);margin-bottom:10px;line-height:1.8' },
            `${p.flash_approved} approved in Flash · ${p.to_import} to import · ${p.duplicates} already in Ultra · ${p.multi_turn_skipped} multi-turn skipped` + (unk.length ? ` · domains not in Ultra: ${unk.map(([d, n]) => d + ' (' + n + ')').join(', ')}` : '')),
          btn(p.to_import ? `Import ${p.to_import} items` : 'Nothing new to import', 'btn btn-cyan btn-full', importFlash, !!U.busy || !p.to_import)));
  }

  function collectCard() {
    const tabs = [['text', '✎ Text'], ['vision', '🖼 Image'], ['voice', '🎙 Voice'], ['zip', '▣ ZIP']];
    return card(
      dc('div', { className: 'card-label' }, 'ADD TRAINING DATA'),
      dc('div', { style: 'display:flex;gap:6px;margin-bottom:12px;flex-wrap:wrap' },
        ...tabs.map(([id, label]) => btn(label, 'btn-sm ' + (U.tab === id ? 'btn-cyan' : 'btn-muted'), () => { U.tab = id; U.file = null; U.err = null; U.msg = null; render(); }))),
      domainField(), collectForm());
  }

  function flagLines(r) {
    return (r.qc_flags || []).map(f => dc('div', { style: mono + `font-size:9px;color:${f.level === 'fail' ? 'var(--red,#f87171)' : 'var(--yellow,#fbbf24)'}` }, (f.level === 'fail' ? '✗ ' : '⚠ ') + f.message));
  }

  function recordRow(r) {
    const e = U.edit[r.id] || {};
    const val = (k, cur) => (e[k] !== undefined ? e[k] : (cur || ''));
    const lbl = t => dc('div', { style: mono + 'font-size:8px;color:var(--text3);margin:6px 0 2px' }, t);
    const media = r.modality === 'vision' ? dc('img', { src: base() + '/api/ultra-data/' + r.id + '/media', loading: 'lazy', style: 'width:84px;height:84px;object-fit:cover;border-radius:4px;flex-shrink:0' })
      : r.modality === 'voice' ? dc('div', { style: 'width:200px;flex-shrink:0' }, dc('audio', { src: base() + '/api/ultra-data/' + r.id + '/media', controls: true, preload: 'none', style: 'width:200px' }),
        dc('div', { style: mono + 'font-size:8px;color:var(--text3)' }, r.duration_ms ? (r.duration_ms / 1000).toFixed(1) + ' s' : ''))
        : null;
    const replyBox = r.modality === 'voice' ? dc('div', { style: 'margin-top:6px' }, lbl('SPOKEN REPLY (voice output, optional)'),
      r.has_reply_audio ? dc('div', { style: 'display:flex;gap:8px;align-items:center;flex-wrap:wrap' }, dc('audio', { src: base() + '/api/ultra-data/' + r.id + '/reply-media', controls: true, preload: 'none', style: 'width:220px' }),
        dc('span', { style: mono + 'font-size:9px;color:var(--text3)' }, (r.reply_duration_ms / 1000).toFixed(1) + ' s'), btn('Remove', 'btn-sm btn-muted', () => removeReply(r.id), !!U.busy))
      : dc('input', { type: 'file', accept: 'audio/*,.wav,.mp3,.m4a,.ogg,.webm,.flac,.opus', style: 'width:auto;font-size:11px', onChange: e => { const f = e.target.files[0]; if (f) uploadReply(r.id, f); } })) : null;
    const fields = [];
    if (r.modality === 'text') { fields.push(lbl('PROMPT'), ta(2, val('prompt', r.prompt), v => setEdit(r.id, 'prompt', v)), lbl('RESPONSE'), ta(4, val('response', r.response), v => setEdit(r.id, 'response', v))); }
    else if (r.modality === 'vision') fields.push(lbl('CAPTION'), ta(3, val('response', r.response), v => setEdit(r.id, 'response', v), 'No caption yet'));
    else fields.push(lbl('TRANSCRIPT'), ta(2, val('transcript', r.transcript), v => setEdit(r.id, 'transcript', v), 'No transcript yet'), lbl('ASSISTANT REPLY (optional)'), ta(2, val('response', r.response), v => setEdit(r.id, 'response', v)));
    const dirty = Object.keys(e).length > 0, b = !!U.busy;
    return dc('div', { style: 'display:flex;gap:12px;padding:10px;border:1px solid var(--border);border-radius:6px' }, media,
      dc('div', { style: 'flex:1;min-width:0' },
        dc('div', { style: 'display:flex;gap:6px;align-items:center;flex-wrap:wrap' },
          dc('span', { style: mono + 'font-size:10px;color:var(--text3)' }, `${MOD_ICON[r.modality]} ${r.domain} · ${r.language || 'en'}${r.original_name ? ' · ' + r.original_name : ''}`),
          pill(r.qc_status.toUpperCase() + (r.qc_score != null ? ' ' + r.qc_score : ''), QC_COLOR[r.qc_status] || 'var(--text3)'),
          r.review_status !== 'pending' && pill(r.review_status.toUpperCase(), r.review_status === 'approved' ? 'var(--cyan,#00CFFF)' : 'var(--text3)')),
        ...fields, replyBox, ...flagLines(r),
        dc('div', { style: 'margin-top:8px;display:flex;gap:6px;flex-wrap:wrap' },
          dirty && btn('Save edit', 'btn-sm btn-cyan', () => saveEdit(r), b),
          r.modality !== 'text' && r.content_status !== 'ready' && btn(r.modality === 'vision' ? 'Generate caption' : 'Generate transcript', 'btn-sm btn-cyan', () => generateOne(r.id), b),
          r.content_status === 'ready' && !dirty && btn(r.qc_status === 'unchecked' ? 'Run check' : 'Re-check', 'btn-sm btn-muted', () => checkOne(r.id), b),
          r.qc_status !== 'unchecked' && r.qc_status !== 'failed' && r.review_status !== 'approved' && !dirty && btn('Approve', 'btn-sm btn-cyan', () => decide(r.id, 'approved'), b),
          r.review_status !== 'rejected' && btn('Reject', 'btn-sm btn-muted', () => decide(r.id, 'rejected'), b),
          r.review_status !== 'pending' && btn('Reset', 'btn-sm btn-muted', () => decide(r.id, 'pending'), b),
          btn('Delete', 'btn-sm btn-muted', () => removeOne(r.id), b))));
  }

  function filterSelect(key, options) {
    const el = dc('select', { style: sel.replace('width:100%', 'width:auto'), onChange: e => { U.f[key] = e.target.value; U.f.page = 0; refresh(); } });
    options.forEach(([v, l]) => el.append(dc('option', { value: v }, l)));
    el.value = U.f[key]; return el;
  }

  function listCard() {
    const l = U.list;
    return card(
      dc('div', { className: 'card-label' }, 'REVIEW QUEUE', l ? ` (${l.total})` : ''),
      hint('Quality checks run automatically in the background. Anything that fails or gets a warning appears here. Fix the text or transcript and it is re-checked on its own, or reject it. Clean items wait under "Passed" for approval.'),
      dc('div', { style: 'display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px' },
        filterSelect('modality', [['', 'All types'], ['text', 'Text'], ['vision', 'Vision'], ['voice', 'Voice']]),
        filterSelect('qc', [['attention', 'Needs review (failed + warnings)'], ['', 'Any check result'], ['unchecked', 'Unchecked'], ['passed', 'Passed'], ['review', 'Needs review'], ['failed', 'Failed']]),
        filterSelect('review', [['', 'Any decision'], ['pending', 'Undecided'], ['approved', 'Approved'], ['rejected', 'Rejected']])),
      !l ? dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…')
        : l.records.length === 0 ? dc('div', { style: mono + 'font-size:10px;color:var(--text3);padding:20px;text-align:center' }, 'Nothing here yet.')
          : dc('div', { style: 'display:flex;flex-direction:column;gap:10px' }, ...l.records.map(recordRow)),
      l && l.total > PAGE && dc('div', { style: 'display:flex;justify-content:space-between;align-items:center;margin-top:10px' },
        btn('← Previous', 'btn-sm btn-muted', () => { U.f.page = Math.max(0, U.f.page - 1); refresh(); }, U.f.page === 0),
        dc('span', { style: mono + 'font-size:9px;color:var(--text3)' }, `${U.f.page * PAGE + 1}-${Math.min((U.f.page + 1) * PAGE, l.total)} of ${l.total}`),
        btn('Next →', 'btn-sm btn-muted', () => { U.f.page++; refresh(); }, (U.f.page + 1) * PAGE >= l.total)));
  }

  function skippedCard() {
    return card(
      dc('div', { className: 'card-label' }, 'REJECTED AT UPLOAD'),
      hint('Everything refused by the ingest checks (duplicates, unreadable, too short, silent…) is kept here, not silently dropped.'),
      !U.showSkipped ? btn('Show rejected uploads', 'btn-sm btn-muted', () => { U.showSkipped = true; loadSkipped(); })
        : !U.skipped ? dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Loading…')
          : U.skipped.length === 0 ? dc('div', { style: mono + 'font-size:10px;color:var(--text3)' }, 'Nothing rejected.')
            : dc('div', { style: 'display:flex;flex-direction:column;gap:6px;max-height:320px;overflow-y:auto' }, ...U.skipped.map(s => dc('div', { style: 'display:flex;justify-content:space-between;gap:8px;padding:8px;border:1px solid var(--border);border-radius:6px' },
              dc('div', { style: mono + 'font-size:10px;color:var(--text2)' }, `${MOD_ICON[s.modality] || ''} ${s.source_name} (${s.domain}): ${s.reason}`),
              btn('Dismiss', 'btn-sm btn-muted', async () => { try { await api('DELETE', '/api/ultra-data/skipped/' + s.id); await loadSkipped(); } catch (e) { alert(e.message); } })))));
  }

  window.renderUltraData = function renderUltraData() {
    if (!U.loaded) { U.loaded = true; loadAll(); }
    const c = dc('div', {});
    c.append(modHeader('ULTRA TRAINING DATA', 'Ultra Data Collection · text · vision · voice'));
    if (U.err) c.append(note(U.err, 'var(--red,#f87171)'));
    if (U.msg) c.append(note(U.msg, 'var(--green,#4ade80)'));
    const o = U.summary && U.summary.overall;
    if (o && o.needs_review) c.append(note(o.needs_review + ' item(s) need your review. They are in the Review Queue below.', 'var(--yellow,#fbbf24)'));
    if (o && o.unchecked > 0 && !U.poll) { U.poll = setTimeout(() => { U.poll = null; refresh(); }, 4000); }
    c.append(progressCard(), actionsCard(), proImportCard(), flashImportCard(), collectCard(), listCard(), skippedCard());
    return c;
  };
})();
