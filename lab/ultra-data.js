'use strict';
// NexGen Ultra training-data collection: text + vision + voice.
// Mirrors the Pro Vision Data flow (upload -> hard ingest checks -> content
// generation -> quality check -> review -> export) for all three modalities.
// Registered from server.js:  require('./ultra-data')(app, deps)

const path = require('path');
const fs = require('fs');
const os = require('os');
const crypto = require('crypto');
const { execFile } = require('child_process');
const multer = require('multer');

// ── Limits (the quality bar for ingest) ──────────────────────────────────────
const AUDIO_MAX_BYTES = 25 * 1024 * 1024;
const AUDIO_MIN_MS = 1000;
const AUDIO_MAX_MS = 120 * 1000;
const AUDIO_SILENCE_DB = -50;          // mean volume below this = effectively silent
const AUDIO_CLIP_DB = -1;              // max volume at/above this = likely clipped
const TEXT_MIN_PROMPT = 10;
const TEXT_MIN_RESPONSE = 30;
const TEXT_MAX_CHARS = 20000;
const CAPTION_MIN = 40;
const TRANSCRIPT_MIN_WORDS = 3;
const ZIP_MAX_FILES = 200;
const MODALITIES = ['text', 'vision', 'voice'];
const IMAGE_EXTS = ['.jpg', '.jpeg', '.png', '.webp'];
const AUDIO_EXTS = ['.wav', '.mp3', '.m4a', '.mp4', '.webm', '.ogg', '.oga', '.opus', '.flac', '.aac'];

let FFMPEG = null;
try { FFMPEG = require('ffmpeg-static'); } catch (_) { FFMPEG = null; }

function run(bin, args, timeout = 60000) {
  return new Promise((resolve) => {
    execFile(bin, args, { timeout, maxBuffer: 16 * 1024 * 1024 }, (err, stdout, stderr) => {
      resolve({ err, stdout: String(stdout || ''), stderr: String(stderr || '') });
    });
  });
}

// Domains Ultra has beyond Pro's vision domains (they come from Flash's text data), by Pro group id.
const ULTRA_EXTRA_DOMAINS = {
  group1: ['life_science'],
  group2: ['automation'],
  group3: ['ai_engineering'],
  group6: ['clinical', 'cardiovascular'],
};

const LANG_RE = /^[a-z]{2,3}(-[A-Za-z]{2,4})?$/;
const normLang = v => { const l = String(v || 'en').trim(); return LANG_RE.test(l) ? l : null; };

const flag = (level, code, message) => ({ level, code, message });   // level: fail | warn

module.exports = function registerUltraData(app, deps) {
  const {
    prisma, authenticate, anthropic, askNexgenJudge, storeGeneratedFile, GENERATED_DIR, readVisionImageBuffer,
    validateAndHashVisionImage, VISION_DOMAIN_GROUPS, findVisionGroupForDomain, buildVisionCaptionPrompt,
  } = deps;

  const memUpload = (maxBytes, filter) => multer({
    storage: multer.memoryStorage(), limits: { fileSize: maxBytes },
    fileFilter: (req, file, cb) => { const ok = filter(file); cb(ok ? null : new Error('Unsupported file type: ' + file.originalname), ok); },
  });
  const extOf = f => path.extname(f.originalname || '').toLowerCase();
  const imageUpload = memUpload(20 * 1024 * 1024, f => IMAGE_EXTS.includes(extOf(f)) || /^image\/(jpeg|png|webp)$/.test(f.mimetype));
  const audioUpload = memUpload(AUDIO_MAX_BYTES, f => AUDIO_EXTS.includes(extOf(f)) || /^audio\//.test(f.mimetype) || f.mimetype === 'video/webm');
  const zipUpload = memUpload(300 * 1024 * 1024, f => extOf(f) === '.zip' || /zip/.test(f.mimetype));

  const sha = buf => crypto.createHash('sha256').update(buf).digest('hex');
  const normText = s => String(s || '').toLowerCase().replace(/\s+/g, ' ').trim();
  const words = s => (String(s || '').trim().match(/\S+/g) || []).length;
  const parseFlags = r => { try { return JSON.parse(r.qcFlags || '[]'); } catch (_) { return []; } };

  const toDto = r => ({
    id: r.id, modality: r.modality, domain: r.domain, group_id: r.groupId,
    group_name: VISION_DOMAIN_GROUPS.find(g => g.id === r.groupId)?.name || r.groupId,
    original_name: r.originalName, has_media: !!r.storageKey, has_reply_audio: !!r.replyStorageKey, reply_duration_ms: r.replyDurationMs, width: r.width, height: r.height,
    duration_ms: r.durationMs, prompt: r.prompt, response: r.response, transcript: r.transcript,
    content_status: r.contentStatus, qc_status: r.qcStatus, qc_score: r.qcScore, qc_flags: parseFlags(r),
    language: r.language, review_status: r.reviewStatus, source_doc: r.sourceDoc, created_at: r.createdAt,
  });

  async function logSkip({ modality, domain, groupId, sourceName, reason, duplicateOfId, uploadedById }) {
    return prisma.ultraSkipped.create({ data: { modality, domain, groupId, sourceName: sourceName || 'unnamed', reason, duplicateOfId: duplicateOfId || null, uploadedById: uploadedById || null } });
  }
  const dupeOf = async (hash) => prisma.ultraRecord.findFirst({ where: { contentHash: hash }, select: { id: true } });

  async function storeBuffer(buf, ext) {
    const filename = `ultra-${crypto.randomBytes(8).toString('hex')}${ext}`;
    const tmp = path.join(GENERATED_DIR, filename);
    fs.writeFileSync(tmp, buf);
    return storeGeneratedFile(tmp, filename);
  }

  // ── Audio: decode -> 16 kHz mono WAV, measure duration and loudness ─────────
  async function analyzeAudio(buffer, origName) {
    if (!FFMPEG) return { ok: false, reason: 'Audio processing is unavailable on this server (ffmpeg missing).' };
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ultra-aud-'));
    const inPath = path.join(dir, 'in' + (path.extname(origName || '') || '.bin'));
    const outPath = path.join(dir, 'out.wav');
    try {
      fs.writeFileSync(inPath, buffer);
      const conv = await run(FFMPEG, ['-v', 'error', '-y', '-i', inPath, '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', outPath], 120000);
      if (conv.err || !fs.existsSync(outPath)) return { ok: false, reason: 'File is not decodable audio: ' + (conv.stderr.trim().split('\n').pop() || 'unknown error') };
      const wav = fs.readFileSync(outPath);
      const durationMs = Math.round(Math.max(0, wav.length - 44) / 32000 * 1000);   // 16 kHz * 2 bytes
      const vol = await run(FFMPEG, ['-hide_banner', '-nostats', '-i', outPath, '-af', 'volumedetect', '-f', 'null', '-'], 60000);
      const mean = /mean_volume:\s*(-?[\d.]+|-inf)\s*dB/.exec(vol.stderr);
      const max = /max_volume:\s*(-?[\d.]+|-inf)\s*dB/.exec(vol.stderr);
      const num = m => (m ? (m[1] === '-inf' ? -120 : parseFloat(m[1])) : null);
      return { ok: true, wav, durationMs, meanDb: num(mean), maxDb: num(max) };
    } catch (e) {
      return { ok: false, reason: 'Audio processing failed: ' + e.message };
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }

  // ── Speech-to-text (optional: needs OPENAI_API_KEY) ──────────────────────────
  // Provider: GROQ_API_KEY (whisper-large-v3, cheap) or OPENAI_API_KEY (whisper-1). Groq wins if both are set.
  const sttProvider = () => process.env.GROQ_API_KEY
    ? { name: 'groq', apiKey: process.env.GROQ_API_KEY, baseURL: 'https://api.groq.com/openai/v1', model: process.env.ULTRA_STT_MODEL || 'whisper-large-v3' }
    : process.env.OPENAI_API_KEY ? { name: 'openai', apiKey: process.env.OPENAI_API_KEY, baseURL: undefined, model: process.env.ULTRA_STT_MODEL || 'whisper-1' } : null;
  async function transcribeWav(wavBuffer, language) {
    const p = sttProvider();
    if (!p) throw new Error('Automatic transcription needs GROQ_API_KEY or OPENAI_API_KEY on the server. Type or paste the transcript instead.');
    const OpenAI = require('openai');
    const client = new OpenAI({ apiKey: p.apiKey, baseURL: p.baseURL });
    const file = await OpenAI.toFile(wavBuffer, 'clip.wav', { type: 'audio/wav' });
    const out = await client.audio.transcriptions.create({ file, model: p.model, ...(language && language.length === 2 ? { language } : {}) });
    return (out.text || '').trim();
  }

  // ── Quality check: deterministic rules, then an AI judge ────────────────────
  // Hard failures (fail) block approval; warnings (warn) push to manual review.
  function ruleChecks(r) {
    const f = [];
    if (r.modality === 'text') {
      const p = (r.prompt || '').trim(), a = (r.response || '').trim();
      if (p.length < TEXT_MIN_PROMPT) f.push(flag('fail', 'prompt_short', `Prompt under ${TEXT_MIN_PROMPT} characters.`));
      if (a.length < TEXT_MIN_RESPONSE) f.push(flag('fail', 'response_short', `Response under ${TEXT_MIN_RESPONSE} characters.`));
      if (p.length > TEXT_MAX_CHARS || a.length > TEXT_MAX_CHARS) f.push(flag('fail', 'too_long', `Prompt or response over ${TEXT_MAX_CHARS} characters.`));
      if (p && normText(p) === normText(a)) f.push(flag('fail', 'echo', 'Response is identical to the prompt.'));
      if (/lorem ipsum|\[insert|\bTODO\b|<placeholder>/i.test(p + ' ' + a)) f.push(flag('fail', 'placeholder', 'Contains placeholder text.'));
      if (/as an ai language model|i('| a)m sorry, but i (can('|no)t|am unable)/i.test(a)) f.push(flag('warn', 'boilerplate', 'Response contains refusal/boilerplate wording.'));
      if (a.length >= TEXT_MIN_RESPONSE && !/[.!?)"'`\]}\d]\s*$/.test(a)) f.push(flag('warn', 'truncated', 'Response does not end cleanly; it may be cut off.'));
    } else if (r.modality === 'vision') {
      const c = (r.response || '').trim();
      if (!c) f.push(flag('fail', 'no_caption', 'No caption yet.'));
      else {
        if (c.length < CAPTION_MIN) f.push(flag('fail', 'caption_short', `Caption under ${CAPTION_MIN} characters.`));
        if (c.length > 4000) f.push(flag('warn', 'caption_long', 'Caption is unusually long.'));
        if (/i (can('|no)t|am unable to) (see|view|open|access)|no image (was )?(provided|attached)|unable to (see|view) (the|this) image/i.test(c)) f.push(flag('fail', 'caption_refusal', 'Caption says the image could not be seen.'));
        if (!/[.!?)"']\s*$/.test(c)) f.push(flag('warn', 'truncated', 'Caption does not end cleanly; it may be cut off.'));
      }
    } else if (r.modality === 'voice') {
      const t = (r.transcript || '').trim();
      if (r.durationMs != null) {
        if (r.durationMs < AUDIO_MIN_MS) f.push(flag('fail', 'too_short', 'Clip is under 1 second.'));
        if (r.durationMs > AUDIO_MAX_MS) f.push(flag('fail', 'too_long', 'Clip is over 120 seconds.'));
      }
      if (!t) f.push(flag('fail', 'no_transcript', 'No transcript yet.'));
      else {
        const n = words(t);
        if (n < TRANSCRIPT_MIN_WORDS) f.push(flag('fail', 'transcript_short', `Transcript has fewer than ${TRANSCRIPT_MIN_WORDS} words.`));
        if (r.durationMs) {
          const wps = n / (r.durationMs / 1000);
          if (wps > 6) f.push(flag('warn', 'transcript_too_dense', `Transcript has ${wps.toFixed(1)} words/second; it looks too long for the audio.`));
          if (wps < 0.4 && r.durationMs > 5000) f.push(flag('warn', 'transcript_too_sparse', `Only ${wps.toFixed(2)} words/second; the transcript may miss most of the speech.`));
        }
      }
      if (r.response && r.response.trim().length < 20) f.push(flag('warn', 'response_short', 'Assistant response is under 20 characters.'));
    }
    return f;
  }

  // Which judge scores what. Text and voice (judged from its transcript; the judge never hears the audio) use NexGen's own judge model
  // when one is configured (the same endpoint the Behavior Lab uses); Claude is the fallback. Images need Claude's vision.
  const JUDGE_MODEL = process.env.ULTRA_JUDGE_MODEL || process.env.NEXGEN_JUDGE_MODEL || 'claude-sonnet-4-6';
  const nexgenJudgeOn = () => !!askNexgenJudge && !!(process.env.NEXGEN_JUDGE_INFERENCE_URL || process.env.NEXGEN_PRO_INFERENCE_URL) && process.env.BEHAVIOR_JUDGE !== 'claude';
  const judgeFor = r => (r.modality === 'vision' ? (anthropic ? 'claude' : null) : nexgenJudgeOn() ? 'nexgen' : anthropic ? 'claude' : null);
  const judgeProviderName = () => (nexgenJudgeOn() ? 'nexgen' : anthropic ? 'claude' : null);
  const reason = e => String((e && e.message) || e || 'unknown error').replace(/\b(?:sk|nxr|gsk|hf|rk)[-_][A-Za-z0-9_-]{10,}/g, '[key]').replace(/\s+/g, ' ').slice(0, 160);

  // Returns { score, issue }, or { error } with the reason it could not score (shown on the clip and logged), or null when no judge applies.
  async function judge(r) {
    const provider = judgeFor(r);
    if (!provider) return null;
    const rubric = 'Rate this training example for a domain-specific AI model from 1 (unusable) to 5 (excellent). ' +
      'Judge accuracy, specificity, domain relevance and whether it would teach good behavior. Reply with JSON only: {"score":<1-5>,"issue":"<one short sentence, empty if none>"}.\n';
    try {
      let text;
      if (r.modality === 'vision') {
        const buf = await readVisionImageBuffer(r);
        const ext = path.extname(r.originalName || '').toLowerCase();
        const mt = ext === '.png' ? 'image/png' : ext === '.webp' ? 'image/webp' : 'image/jpeg';
        const content = [
          { type: 'image', source: { type: 'base64', media_type: mt, data: buf.toString('base64') } },
          { type: 'text', text: `${rubric}Domain: ${r.domain}. The caption below should accurately describe the image above.\n\nCAPTION:\n${r.response}` },
        ];
        text = ((await anthropic.messages.create({ model: JUDGE_MODEL, max_tokens: 200, messages: [{ role: 'user', content }] })).content[0] || {}).text;
      } else {
        const prompt = r.modality === 'text'
          ? `${rubric}Domain: ${r.domain}\n\nUSER:\n${r.prompt}\n\nASSISTANT:\n${r.response}`
          : `${rubric}Domain: ${r.domain}. This is the transcript of a spoken clip (${Math.round((r.durationMs || 0) / 1000)} s). Judge whether it reads as clean, plausible, correctly punctuated speech for this domain${r.response ? ', and whether the assistant reply answers it well' : ''}.\n\nTRANSCRIPT:\n${r.transcript}${r.response ? `\n\nASSISTANT REPLY:\n${r.response}` : ''}`;
        text = provider === 'nexgen'
          ? await askNexgenJudge({ system: 'You grade training examples for an AI model. Answer with ONLY the JSON object requested.', max_tokens: 200, temperature: 0, messages: [{ role: 'user', content: prompt }] })
          : ((await anthropic.messages.create({ model: JUDGE_MODEL, max_tokens: 200, messages: [{ role: 'user', content: prompt }] })).content[0] || {}).text;
      }
      const m = /\{[\s\S]*\}/.exec(text || '');
      if (!m) return { error: `the ${provider} judge did not answer in the expected format` };
      const j = JSON.parse(m[0]);
      const score = Math.max(1, Math.min(5, Math.round(Number(j.score))));
      return Number.isFinite(score) ? { score, issue: String(j.issue || '').slice(0, 300) } : { error: `the ${provider} judge gave no usable score` };
    } catch (e) {
      console.error(`Ultra judge (${provider}) failed for`, r.id, reason(e));
      return { error: `${provider === 'nexgen' ? 'NexGen judge' : 'Claude'}: ${reason(e)}` };
    }
  }

  async function runQualityCheck(r, { useJudge = true } = {}) {
    const flags = ruleChecks(r);
    // Re-check duplicates for text content (media duplicates are caught at ingest by hash).
    const hasFail = flags.some(x => x.level === 'fail');
    let judged = null;
    if (useJudge && !hasFail) {
      const res = await judge(r);
      if (res && res.error) flags.push(flag('warn', 'judge_unavailable', `AI judge could not score this item (${res.error}).`));
      else if (res) {
        judged = res;
        if (judged.score <= 2) flags.push(flag('fail', 'judge_low', `AI judge ${judged.score}/5: ${judged.issue || 'low quality'}`));
        else if (judged.score === 3) flags.push(flag('warn', 'judge_mid', `AI judge 3/5: ${judged.issue || 'borderline quality'}`));
      }
    }
    const fails = flags.filter(x => x.level === 'fail').length;
    const warns = flags.filter(x => x.level === 'warn').length;
    const status = fails ? 'failed' : warns ? 'review' : 'passed';
    let score = judged ? judged.score * 20 : 80;
    score = Math.max(0, Math.min(100, score - fails * 40 - warns * 10));
    const data = { qcStatus: status, qcScore: score, qcFlags: JSON.stringify(flags) };
    const decision = autoDecision(r, status, flags);
    if (decision) data.reviewStatus = decision;
    return prisma.ultraRecord.update({ where: { id: r.id }, data });
  }

  // Voice clips are decided by the quality check itself: passed = approved, anything that does not pass = rejected.
  // Exceptions: a person's own decision is never overridden (only undecided clips are touched), and a check that
  // could not finish (AI judge down, check error) is not the clip's fault, so it stays undecided for a re-check.
  const AUTO_DECIDE = ['voice'];
  const INCONCLUSIVE = ['judge_unavailable', 'check_error'];
  function autoDecision(r, status, flags) {
    if (!AUTO_DECIDE.includes(r.modality) || r.reviewStatus !== 'pending') return null;
    if (status === 'passed') return 'approved';
    if (flags.some(x => INCONCLUSIVE.includes(x.code))) return null;
    return 'rejected';
  }

  // ── Background quality check ───────────────────────────────────────────────
  // Anything with content and no check yet is checked automatically, one batch at a time. Items that fail
  // or get warnings land in the review queue ("Needs review"); clean ones wait for approval.
  let sweeping = false, again = false;
  async function sweep() {
    if (sweeping) { again = true; return; }   // a kick during a sweep must not be lost
    sweeping = true;
    try {
      for (let i = 0; i < 100; i++) {
        again = false;
        const batch = await prisma.ultraRecord.findMany({ where: { contentStatus: 'ready', qcStatus: 'unchecked' }, take: 10, orderBy: { createdAt: 'asc' } });
        if (!batch.length) { if (again) continue; break; }
        for (const r of batch) {
          try { await runQualityCheck(r); }
          catch (e) { console.error('Ultra background check failed', r.id, e.message); try { await prisma.ultraRecord.update({ where: { id: r.id }, data: { qcStatus: 'review', qcFlags: JSON.stringify([flag('warn', 'check_error', 'The automatic check could not finish; run it again.')]) } }); } catch (_) {} }
        }
      }
    } catch (e) { console.error('Ultra sweep error:', e.message); }
    finally { sweeping = false; }
  }
  const kick = () => setImmediate(sweep);
  const timer = setInterval(sweep, 30000); if (timer.unref) timer.unref();
  kick();

  // Rule-only result (no AI judge): used for bulk-imported items that already have Claude captions.
  function ruleOnlyResult(r) {
    const flags = ruleChecks(r);
    const fails = flags.filter(x => x.level === 'fail').length, warns = flags.filter(x => x.level === 'warn').length;
    return { qcStatus: fails ? 'failed' : warns ? 'review' : 'passed', qcScore: Math.max(0, Math.min(100, 80 - fails * 40 - warns * 10)), qcFlags: JSON.stringify(flags) };
  }

  // Edits to content invalidate the old check and any approval.
  const invalidate = { qcStatus: 'unchecked', qcScore: null, qcFlags: null, reviewStatus: 'pending' };

  async function captionImage(r) {
    if (!anthropic) throw new Error('ANTHROPIC_API_KEY is not configured on this server.');
    const group = VISION_DOMAIN_GROUPS.find(g => g.id === r.groupId);
    const buf = await readVisionImageBuffer(r);
    const ext = path.extname(r.originalName || '').toLowerCase();
    const mt = ext === '.png' ? 'image/png' : ext === '.webp' ? 'image/webp' : 'image/jpeg';
    const msg = await anthropic.messages.create({
      model: 'claude-sonnet-4-6', max_tokens: 500,
      messages: [{ role: 'user', content: [
        { type: 'image', source: { type: 'base64', media_type: mt, data: buf.toString('base64') } },
        { type: 'text', text: buildVisionCaptionPrompt(r.domain, group?.caption_hint || 'relevant visual content') },
      ] }],
    });
    return (msg.content[0]?.text || '').trim();
  }

  // ── Ingest helpers shared by single uploads and ZIP import ───────────────────
  async function ingestText({ domain, groupId, language = 'en', prompt, response, uploadedById, sourceName }) {
    const p = String(prompt || '').trim(), a = String(response || '').trim();
    const early = ruleChecks({ modality: 'text', prompt: p, response: a }).filter(x => x.level === 'fail');
    if (early.length) { await logSkip({ modality: 'text', domain, groupId, sourceName: sourceName || p.slice(0, 40), reason: early.map(x => x.message).join(' '), uploadedById }); return { error: early.map(x => x.message).join(' '), status: 400 }; }
    const hash = sha(Buffer.from(normText(p) + '\n' + normText(a)));
    const promptDupe = await prisma.ultraRecord.findFirst({ where: { modality: 'text', contentHash: hash }, select: { id: true } });
    if (promptDupe) { await logSkip({ modality: 'text', domain, groupId, sourceName: sourceName || p.slice(0, 40), reason: 'Exact duplicate of an existing text example.', duplicateOfId: promptDupe.id, uploadedById }); return { error: 'This exact example already exists.', status: 409 }; }
    const rec = await prisma.ultraRecord.create({ data: { modality: 'text', domain, groupId, language, contentHash: hash, prompt: p, response: a, contentStatus: 'ready', uploadedById: uploadedById || null } });
    kick();
    return { record: rec };
  }

  async function ingestImage({ domain, groupId, language = 'en', buffer, name, caption, uploadedById, sourceDoc }) {
    const check = await validateAndHashVisionImage(buffer);
    if (!check.valid) { await logSkip({ modality: 'vision', domain, groupId, sourceName: name, reason: check.reason, uploadedById }); return { error: check.reason, status: 400 }; }
    const d = await dupeOf(check.hash);
    if (d) { await logSkip({ modality: 'vision', domain, groupId, sourceName: name, reason: 'Exact duplicate of an existing record.', duplicateOfId: d.id, uploadedById }); return { error: 'This exact image has already been uploaded.', status: 409 }; }
    const { storageKey, persistent } = await storeBuffer(buffer, path.extname(name) || '.jpg');
    const rec = await prisma.ultraRecord.create({ data: {
      modality: 'vision', domain, groupId, language, storageKey, persistent, originalName: name, contentHash: check.hash,
      width: check.width, height: check.height, response: caption || null, contentStatus: caption ? 'ready' : 'pending',
      sourceDoc: sourceDoc || null, uploadedById: uploadedById || null,
    } });
    kick();
    return { record: rec };
  }

  async function ingestAudio({ domain, groupId, language = 'en', buffer, name, transcript, response, uploadedById, sourceDoc }) {
    const hash = sha(buffer);
    const d = await dupeOf(hash);
    if (d) { await logSkip({ modality: 'voice', domain, groupId, sourceName: name, reason: 'Exact duplicate of an existing clip.', duplicateOfId: d.id, uploadedById }); return { error: 'This exact audio clip has already been uploaded.', status: 409 }; }
    const a = await analyzeAudio(buffer, name);
    const fail = async reason => { await logSkip({ modality: 'voice', domain, groupId, sourceName: name, reason, uploadedById }); return { error: reason, status: 400 }; };
    if (!a.ok) return fail(a.reason);
    if (a.durationMs < AUDIO_MIN_MS) return fail(`Clip too short (${(a.durationMs / 1000).toFixed(1)} s); minimum is 1 s.`);
    if (a.durationMs > AUDIO_MAX_MS) return fail(`Clip too long (${Math.round(a.durationMs / 1000)} s); maximum is 120 s.`);
    if (a.meanDb != null && a.meanDb < AUDIO_SILENCE_DB) return fail(`Clip is silent or nearly silent (mean ${a.meanDb.toFixed(0)} dB).`);
    const { storageKey, persistent } = await storeBuffer(a.wav, '.wav');
    const t = (transcript || '').trim();
    const rec = await prisma.ultraRecord.create({ data: {
      modality: 'voice', domain, groupId, language, storageKey, persistent, originalName: name, contentHash: hash,
      durationMs: a.durationMs, sampleRate: 16000, transcript: t || null, response: (response || '').trim() || null,
      contentStatus: t ? 'ready' : 'pending', sourceDoc: sourceDoc || null, uploadedById: uploadedById || null,
    } });
    let created = rec;
    if (!t && sttProvider()) {   // no transcript supplied: transcribe now; on failure the clip stays pending
      try { created = await prisma.ultraRecord.update({ where: { id: rec.id }, data: { transcript: await transcribeWav(a.wav, language), contentStatus: 'ready' } }); }
      catch (e) { console.error('Auto-transcribe failed for', rec.id, e.message); }
    }
    const warnings = [];
    if (a.maxDb != null && a.maxDb >= AUDIO_CLIP_DB) warnings.push(flag('warn', 'clipping', `Audio peaks at ${a.maxDb.toFixed(1)} dB; it may be clipped/distorted.`));
    if (a.meanDb != null && a.meanDb < -40) warnings.push(flag('warn', 'quiet', `Audio is very quiet (mean ${a.meanDb.toFixed(0)} dB).`));
    if (warnings.length) await prisma.ultraRecord.update({ where: { id: rec.id }, data: { qcFlags: JSON.stringify(warnings) } });
    kick();
    return { record: created, warnings };
  }

  // Ultra starts with every Pro vision domain; more can be added from the tab (stored in UltraDomain).
  async function allGroups() {
    const custom = await prisma.ultraDomain.findMany({ orderBy: { createdAt: 'asc' } });
    return VISION_DOMAIN_GROUPS.map(g => ({ id: g.id, name: g.name, domains: [...new Set([...g.domains, ...(ULTRA_EXTRA_DOMAINS[g.id] || []), ...custom.filter(c => c.groupId === g.id).map(c => c.name)])], custom: custom.filter(c => c.groupId === g.id).map(c => c.name) }));
  }
  const pickDomain = async (req, res) => {
    const domain = req.body.domain;
    const group = (await allGroups()).find(g => g.domains.includes(domain));
    if (!group) { res.status(400).json({ error: `'${domain}' is not a recognized training domain.` }); return null; }
    const language = normLang(req.body.language);
    if (!language) { res.status(400).json({ error: 'language must be a code like en, es, zh, fr.' }); return null; }
    return { domain, group, language };
  };
  const uploader = (mw) => (req, res, next) => mw(req, res, err => err ? res.status(400).json({ error: err.code === 'LIMIT_FILE_SIZE' ? 'File too large.' : err.message }) : next());

  // ── Routes ───────────────────────────────────────────────────────────────────
  app.get('/api/ultra-data/config', authenticate, (req, res) => res.json({
    modalities: MODALITIES,
    audio_processing: !!FFMPEG, transcription: !!sttProvider(), transcription_provider: sttProvider()?.name || null, ai_judge: !!judgeProviderName(), judge_provider: judgeProviderName(), image_captions: !!anthropic,
    limits: { audio_min_s: AUDIO_MIN_MS / 1000, audio_max_s: AUDIO_MAX_MS / 1000, audio_max_mb: AUDIO_MAX_BYTES / 1048576, image_min_px: 200, zip_max_files: ZIP_MAX_FILES },
  }));

  app.get('/api/ultra-data/groups', authenticate, async (req, res) => {
    try { res.json(await allGroups()); } catch (e) { res.status(500).json({ error: e.message }); }
  });
  app.post('/api/ultra-data/domains', authenticate, async (req, res) => {
    try {
      const name = String(req.body?.domain || '').trim().toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
      if (name.length < 2 || name.length > 60) return res.status(400).json({ error: 'Domain name must be 2-60 characters (letters, numbers, underscores).' });
      const group = VISION_DOMAIN_GROUPS.find(g => g.id === req.body?.group_id);
      if (!group) return res.status(400).json({ error: 'Choose a group for the new domain.' });
      if ((await allGroups()).some(g => g.domains.includes(name))) return res.status(409).json({ error: `Domain '${name}' already exists.` });
      await prisma.ultraDomain.create({ data: { name, groupId: group.id } });
      res.json(await allGroups());
    } catch (e) { res.status(500).json({ error: e.message }); }
  });

  // ── Copy captioned Pro vision records into Ultra (Pro is left untouched) ─────
  // Images are shared by storage key (no re-upload, no extra storage). Re-running only adds new ones.
  let importing = false;
  async function proImportPlan(domains, groupId) {
    const where = { captionStatus: { in: ['captioned', 'manual'] } };
    if (Array.isArray(domains) && domains.length) where.domain = { in: domains };
    if (groupId) where.groupId = groupId;
    const have = new Set((await prisma.ultraRecord.findMany({ where: { modality: 'vision' }, select: { contentHash: true } })).map(r => r.contentHash));
    return { where, have };
  }
  app.get('/api/ultra-data/import-pro-vision/preview', authenticate, async (req, res) => {
    try {
      const { where, have } = await proImportPlan(null, req.query.group_id);
      const pro = await prisma.visionRecord.findMany({ where, select: { contentHash: true } });
      const seen = new Set(), fresh = pro.filter(r => !have.has(r.contentHash) && !seen.has(r.contentHash) && seen.add(r.contentHash));
      res.json({ pro_captioned: pro.length, already_in_ultra: pro.filter(r => have.has(r.contentHash)).length, to_import: fresh.length });
    } catch (e) { res.status(500).json({ error: e.message }); }
  });
  app.post('/api/ultra-data/import-pro-vision', authenticate, async (req, res) => {
    if (importing) return res.status(409).json({ error: 'An import is already running.' });
    importing = true;
    try {
      const { where, have } = await proImportPlan(req.body?.domains, req.body?.group_id);
      const out = { considered: 0, imported: 0, duplicates: 0, failed_checks: 0, needs_review: 0, passed: 0 };
      for (let skip = 0; ; skip += 500) {
        const page = await prisma.visionRecord.findMany({ where, orderBy: { createdAt: 'asc' }, take: 500, skip });
        if (!page.length) break;
        const rows = [];
        for (const v of page) {
          out.considered++;
          if (have.has(v.contentHash)) { out.duplicates++; continue; }
          have.add(v.contentHash);
          const base = { modality: 'vision', response: (v.caption || '').trim() };
          const qc = ruleOnlyResult(base);
          out[qc.qcStatus === 'passed' ? 'passed' : qc.qcStatus === 'review' ? 'needs_review' : 'failed_checks']++;
          rows.push({ modality: 'vision', domain: v.domain, groupId: v.groupId, language: 'en', storageKey: v.storageKey, persistent: v.persistent,
            originalName: v.originalName, contentHash: v.contentHash, width: v.width, height: v.height, response: base.response,
            contentStatus: base.response ? 'ready' : 'pending', sourceDoc: v.sourceDoc ? 'pro:' + v.sourceDoc : 'pro-vision', uploadedById: req.user?.id || null, ...qc,
            reviewStatus: qc.qcStatus === 'passed' ? 'approved' : 'pending' });
        }
        if (rows.length) { await prisma.ultraRecord.createMany({ data: rows }); out.imported += rows.length; }
      }
      res.json(out);
    } catch (e) { res.status(500).json({ error: 'Import failed: ' + e.message }); }
    finally { importing = false; }
  });

  // ── Copy approved Flash text records into Ultra (Flash is left untouched) ─────
  // Only plain single-turn examples (one user message, one assistant reply) map onto an Ultra text item;
  // multi-turn conversations are counted and skipped rather than flattened. Humans already approved these
  // in Flash, so items that also pass the rule checks arrive approved; the rest go to Needs review.
  const asText = c => typeof c === 'string' ? c : Array.isArray(c) ? c.filter(b => b && b.type === 'text').map(b => b.text).join('\n') : '';
  function flashPair(rec) {
    const m = (Array.isArray(rec.messages) ? rec.messages : []).filter(x => x && x.role !== 'system');
    if (m.length !== 2 || m[0].role !== 'user' || m[1].role !== 'assistant') return null;
    const prompt = asText(m[0].content).trim(), response = asText(m[1].content).trim();
    return prompt && response ? { prompt, response } : null;
  }
  const flashHash = p => sha(Buffer.from(normText(p.prompt) + '\n' + normText(p.response)));
  let importingFlash = false;
  async function flashPlan(domains) {
    const where = { reviewStatus: 'approved' };
    if (Array.isArray(domains) && domains.length) where.domain = { in: domains };
    const have = new Set((await prisma.ultraRecord.findMany({ where: { modality: 'text' }, select: { contentHash: true } })).map(r => r.contentHash));
    const groups = await allGroups();
    return { where, have, groupOf: d => groups.find(g => g.domains.includes(d)) };
  }
  async function walkFlash(domains, visit) {
    const { where, have, groupOf } = await flashPlan(domains);
    const out = { flash_approved: 0, multi_turn_skipped: 0, unknown_domain: {}, duplicates: 0, to_import: 0 };
    const batch = [];
    for (let skip = 0; ; skip += 500) {
      const page = await prisma.record.findMany({ where, orderBy: { createdAt: 'asc' }, take: 500, skip });
      if (!page.length) break;
      for (const rec of page) {
        out.flash_approved++;
        const pair = flashPair(rec);
        if (!pair) { out.multi_turn_skipped++; continue; }
        const group = groupOf(rec.domain);
        if (!group) { out.unknown_domain[rec.domain] = (out.unknown_domain[rec.domain] || 0) + 1; continue; }
        const hash = flashHash(pair);
        if (have.has(hash)) { out.duplicates++; continue; }
        have.add(hash); out.to_import++;
        if (visit) batch.push({ rec, pair, group, hash });
      }
      if (visit) { await visit(batch.splice(0)); }
    }
    return out;
  }
  app.get('/api/ultra-data/import-flash-text/preview', authenticate, async (req, res) => {
    try { res.json(await walkFlash(null, null)); } catch (e) { res.status(500).json({ error: e.message }); }
  });
  app.post('/api/ultra-data/import-flash-text', authenticate, async (req, res) => {
    if (importingFlash) return res.status(409).json({ error: 'An import is already running.' });
    importingFlash = true;
    try {
      const res2 = { imported: 0, approved: 0, needs_review: 0, failed_checks: 0 };
      const summary = await walkFlash(req.body?.domains, async items => {
        if (!items.length) return;
        const rows = items.map(({ rec, pair, group, hash }) => {
          const qc = ruleOnlyResult({ modality: 'text', prompt: pair.prompt, response: pair.response });
          res2[qc.qcStatus === 'passed' ? 'approved' : qc.qcStatus === 'review' ? 'needs_review' : 'failed_checks']++;
          return { modality: 'text', domain: rec.domain, groupId: group.id, language: 'en', contentHash: hash, prompt: pair.prompt, response: pair.response,
            contentStatus: 'ready', sourceDoc: 'flash', uploadedById: req.user?.id || null, ...qc, reviewStatus: qc.qcStatus === 'passed' ? 'approved' : 'pending' };
        });
        await prisma.ultraRecord.createMany({ data: rows });
        res2.imported += rows.length;
      });
      res.json({ ...summary, ...res2 });
    } catch (e) { res.status(500).json({ error: 'Import failed: ' + e.message }); }
    finally { importingFlash = false; }
  });

  app.get('/api/ultra-data/summary', authenticate, async (req, res) => {
    try {
      const all = await prisma.ultraRecord.findMany({ select: { modality: true, language: true, groupId: true, qcStatus: true, reviewStatus: true, contentStatus: true } });
      const tally = rs => ({
        total: rs.length, awaiting_content: rs.filter(r => r.contentStatus !== 'ready').length,
        unchecked: rs.filter(r => r.contentStatus === 'ready' && r.qcStatus === 'unchecked').length,
        needs_review: rs.filter(r => (r.qcStatus === 'failed' || r.qcStatus === 'review') && r.reviewStatus === 'pending').length,
        passed: rs.filter(r => r.qcStatus === 'passed').length, review: rs.filter(r => r.qcStatus === 'review').length,
        failed: rs.filter(r => r.qcStatus === 'failed').length, approved: rs.filter(r => r.reviewStatus === 'approved').length,
      });
      res.json({
        overall: tally(all),
        by_language: Object.entries(all.reduce((o, r) => { o[r.language || 'en'] = (o[r.language || 'en'] || 0) + 1; return o; }, {})).map(([language, count]) => ({ language, count })).sort((a, b) => b.count - a.count),
        by_modality: MODALITIES.map(m => ({ modality: m, ...tally(all.filter(r => r.modality === m)) })),
        by_group: VISION_DOMAIN_GROUPS.map(g => ({ group_id: g.id, group_name: g.name, ...tally(all.filter(r => r.groupId === g.id)),
          modalities: Object.fromEntries(MODALITIES.map(m => [m, all.filter(r => r.groupId === g.id && r.modality === m).length])) })),
      });
    } catch (e) { res.status(500).json({ error: e.message }); }
  });

  app.get('/api/ultra-data/skipped', authenticate, async (req, res) => {
    const rows = await prisma.ultraSkipped.findMany({ orderBy: { createdAt: 'desc' }, take: 500 });
    res.json(rows.map(s => ({ id: s.id, modality: s.modality, domain: s.domain, group_id: s.groupId, source_name: s.sourceName, reason: s.reason, duplicate_of_id: s.duplicateOfId, created_at: s.createdAt })));
  });
  app.delete('/api/ultra-data/skipped/:id', authenticate, async (req, res) => {
    try { await prisma.ultraSkipped.delete({ where: { id: req.params.id } }); res.json({ deleted: req.params.id }); }
    catch (e) { res.status(e.code === 'P2025' ? 404 : 500).json({ error: e.message }); }
  });

  app.get('/api/ultra-data', authenticate, async (req, res) => {
    try {
      const where = {};
      for (const [q, k] of [['modality', 'modality'], ['group_id', 'groupId'], ['domain', 'domain'], ['language', 'language'], ['qc', 'qcStatus'], ['review', 'reviewStatus']]) if (req.query[q]) where[k] = String(req.query[q]);
      if (where.qcStatus === 'attention') { where.qcStatus = { in: ['failed', 'review'] }; where.reviewStatus = 'pending'; }   // the review queue
      const take = Math.min(parseInt(req.query.limit) || 50, 200), skip = parseInt(req.query.offset) || 0;
      const [rows, total] = await Promise.all([prisma.ultraRecord.findMany({ where, orderBy: { createdAt: 'desc' }, take, skip }), prisma.ultraRecord.count({ where })]);
      res.json({ total, records: rows.map(toDto) });
    } catch (e) { res.status(500).json({ error: e.message }); }
  });

  app.get('/api/ultra-data/:id/media', authenticate, async (req, res) => {
    try {
      const r = await prisma.ultraRecord.findUnique({ where: { id: req.params.id } });
      if (!r || !r.storageKey) return res.status(404).json({ error: 'No media for this record' });
      const buf = await readVisionImageBuffer(r);
      const ext = path.extname(r.storageKey).toLowerCase();
      res.set('Content-Type', r.modality === 'voice' ? 'audio/wav' : ext === '.png' ? 'image/png' : ext === '.webp' ? 'image/webp' : 'image/jpeg');
      res.set('Cache-Control', 'private, max-age=3600');
      res.send(buf);
    } catch (e) { res.status(404).json({ error: e.message }); }
  });


  // Voice output: the spoken assistant reply that goes with a voice record (for speech-output training).
  const replyRef = r => ({ storageKey: r.replyStorageKey, persistent: r.replyPersistent });
  app.post('/api/ultra-data/:id/reply-audio', authenticate, uploader(audioUpload.single('file')), async (req, res) => {
    if (!req.file) return res.status(400).json({ error: 'file is required (field "file")' });
    try {
      const r = await prisma.ultraRecord.findUnique({ where: { id: req.params.id } });
      if (!r) return res.status(404).json({ error: 'Record not found' });
      if (r.modality !== 'voice') return res.status(400).json({ error: 'Reply audio can only be added to voice records.' });
      const a = await analyzeAudio(req.file.buffer, req.file.originalname || 'reply.webm');
      if (!a.ok) return res.status(400).json({ error: a.reason });
      if (a.durationMs < AUDIO_MIN_MS) return res.status(400).json({ error: `Reply too short (${(a.durationMs / 1000).toFixed(1)} s); minimum is 1 s.` });
      if (a.durationMs > AUDIO_MAX_MS) return res.status(400).json({ error: `Reply too long (${Math.round(a.durationMs / 1000)} s); maximum is 120 s.` });
      if (a.meanDb != null && a.meanDb < AUDIO_SILENCE_DB) return res.status(400).json({ error: `Reply is silent or nearly silent (mean ${a.meanDb.toFixed(0)} dB).` });
      const { storageKey, persistent } = await storeBuffer(a.wav, '.wav');
      const saved = await prisma.ultraRecord.update({ where: { id: r.id }, data: { replyStorageKey: storageKey, replyPersistent: persistent, replyDurationMs: a.durationMs } });
      const warnings = [];
      if (a.maxDb != null && a.maxDb >= AUDIO_CLIP_DB) warnings.push(flag('warn', 'clipping', `Reply peaks at ${a.maxDb.toFixed(1)} dB; it may be clipped.`));
      res.json({ ...toDto(saved), warnings });
    } catch (e) { res.status(500).json({ error: e.message }); }
  });
  app.get('/api/ultra-data/:id/reply-media', authenticate, async (req, res) => {
    try {
      const r = await prisma.ultraRecord.findUnique({ where: { id: req.params.id } });
      if (!r || !r.replyStorageKey) return res.status(404).json({ error: 'No reply audio for this record' });
      res.set('Content-Type', 'audio/wav'); res.set('Cache-Control', 'private, max-age=3600');
      res.send(await readVisionImageBuffer(replyRef(r)));
    } catch (e) { res.status(404).json({ error: e.message }); }
  });
  app.delete('/api/ultra-data/:id/reply-audio', authenticate, async (req, res) => {
    try {
      const r = await prisma.ultraRecord.findUnique({ where: { id: req.params.id } });
      if (!r) return res.status(404).json({ error: 'Record not found' });
      res.json(toDto(await prisma.ultraRecord.update({ where: { id: r.id }, data: { replyStorageKey: null, replyPersistent: false, replyDurationMs: null } })));
    } catch (e) { res.status(500).json({ error: e.message }); }
  });

  // Text
  app.post('/api/ultra-data/text', authenticate, async (req, res) => {
    const d = await pickDomain(req, res); if (!d) return;
    try {
      const out = await ingestText({ domain: d.domain, groupId: d.group.id, language: d.language, prompt: req.body.prompt, response: req.body.response, uploadedById: req.user?.id });
      if (out.error) return res.status(out.status).json({ error: out.error });
      res.json(toDto(out.record));
    } catch (e) { res.status(500).json({ error: e.message }); }
  });

  // Vision
  app.post('/api/ultra-data/image', authenticate, uploader(imageUpload.single('file')), async (req, res) => {
    if (!req.file) return res.status(400).json({ error: 'file is required (field "file")' });
    const d = await pickDomain(req, res); if (!d) return;
    try {
      const out = await ingestImage({ domain: d.domain, groupId: d.group.id, language: d.language, buffer: req.file.buffer, name: req.file.originalname, caption: (req.body.caption || '').trim(), uploadedById: req.user?.id });
      if (out.error) return res.status(out.status).json({ error: out.error });
      res.json(toDto(out.record));
    } catch (e) { res.status(500).json({ error: e.message }); }
  });

  // Voice (file upload or in-browser recording; both arrive as a file)
  app.post('/api/ultra-data/audio', authenticate, uploader(audioUpload.single('file')), async (req, res) => {
    if (!req.file) return res.status(400).json({ error: 'file is required (field "file")' });
    const d = await pickDomain(req, res); if (!d) return;
    try {
      const out = await ingestAudio({ domain: d.domain, groupId: d.group.id, language: d.language, buffer: req.file.buffer, name: req.file.originalname || 'recording.webm', transcript: req.body.transcript, response: req.body.response, uploadedById: req.user?.id });
      if (out.error) return res.status(out.status).json({ error: out.error });
      res.json({ ...toDto(out.record), warnings: out.warnings });
    } catch (e) { res.status(500).json({ error: e.message }); }
  });

  // ZIP: images and audio together. A sidecar "<name>.txt" holds the caption (image) or transcript (audio);
  // "<name>.reply.txt" holds an optional assistant reply for audio.
  app.post('/api/ultra-data/upload-zip', authenticate, uploader(zipUpload.single('file')), async (req, res) => {
    if (!req.file) return res.status(400).json({ error: 'file is required (field "file")' });
    const d = await pickDomain(req, res); if (!d) return;
    try {
      const AdmZip = require('adm-zip');
      const entries = new AdmZip(req.file.buffer).getEntries().filter(e => !e.isDirectory && !/(^|\/)(__MACOSX|\.)/.test(e.entryName));
      const side = new Map(entries.filter(e => extOf({ originalname: e.entryName }) === '.txt').map(e => [e.entryName.toLowerCase(), e.getData().toString('utf8').trim()]));
      const media = entries.filter(e => { const x = extOf({ originalname: e.entryName }); return IMAGE_EXTS.includes(x) || AUDIO_EXTS.includes(x); });
      if (!media.length) return res.status(400).json({ error: 'No supported images or audio files found in this ZIP.' });
      if (media.length > ZIP_MAX_FILES) return res.status(400).json({ error: `ZIP has ${media.length} media files; the limit is ${ZIP_MAX_FILES} per upload. Split it up.` });
      const created = [], skipped = [];
      for (const e of media) {
        const name = path.basename(e.entryName), base = e.entryName.replace(/\.[^.]+$/, '').toLowerCase();
        const text = side.get(base + '.txt') || '', reply = side.get(base + '.reply.txt') || '';
        try {
          const isImg = IMAGE_EXTS.includes(extOf({ originalname: name }));
          const out = isImg
            ? await ingestImage({ domain: d.domain, groupId: d.group.id, language: d.language, buffer: e.getData(), name, caption: text, uploadedById: req.user?.id, sourceDoc: req.file.originalname })
            : await ingestAudio({ domain: d.domain, groupId: d.group.id, language: d.language, buffer: e.getData(), name, transcript: text, response: reply, uploadedById: req.user?.id, sourceDoc: req.file.originalname });
          out.error ? skipped.push({ name, reason: out.error }) : created.push(out.record.id);
        } catch (err) { skipped.push({ name, reason: err.message }); }
      }
      res.json({ total: media.length, created: created.length, skipped });
    } catch (e) { res.status(500).json({ error: 'ZIP import failed: ' + e.message }); }
  });

  // Content generation: caption an image, or transcribe a clip
  app.post('/api/ultra-data/:id/generate', authenticate, async (req, res) => {
    const r = await prisma.ultraRecord.findUnique({ where: { id: req.params.id } });
    if (!r) return res.status(404).json({ error: 'Record not found' });
    try {
      let data;
      if (r.modality === 'vision') data = { response: await captionImage(r) };
      else if (r.modality === 'voice') data = { transcript: await transcribeWav(await readVisionImageBuffer(r), r.language) };
      else return res.status(400).json({ error: 'Text records need no generation.' });
      const updated = await prisma.ultraRecord.update({ where: { id: r.id }, data: { ...data, contentStatus: 'ready', ...invalidate } });
      kick();
      res.json(toDto(updated));
    } catch (e) { res.status(r.modality === 'voice' && /_API_KEY/.test(e.message) ? 503 : 500).json({ error: e.message }); }
  });

  const bulkWhere = q => {
    const w = { contentStatus: 'pending' };
    if (q.modality) w.modality = q.modality;
    if (q.group_id) w.groupId = q.group_id;
    return w;
  };
  // Bulk generate (sequential, capped per call so a request never runs long)
  app.post('/api/ultra-data/generate-bulk', authenticate, async (req, res) => {
    const batch = await prisma.ultraRecord.findMany({ where: { ...bulkWhere(req.body || {}), modality: (req.body || {}).modality || { in: ['vision', 'voice'] } }, take: 15, orderBy: { createdAt: 'asc' } });
    const remainingBefore = await prisma.ultraRecord.count({ where: { ...bulkWhere(req.body || {}), modality: (req.body || {}).modality || { in: ['vision', 'voice'] } } });
    let done = 0, failed = 0, lastError = null;
    for (const r of batch) {
      try {
        const data = r.modality === 'vision' ? { response: await captionImage(r) } : { transcript: await transcribeWav(await readVisionImageBuffer(r), r.language) };
        await prisma.ultraRecord.update({ where: { id: r.id }, data: { ...data, contentStatus: 'ready', ...invalidate } });
        done++;
      } catch (e) { failed++; lastError = e.message; if (/_API_KEY/.test(e.message)) break; }
    }
    if (done) kick();
    res.json({ processed: done, failed, remaining: Math.max(0, remainingBefore - done), last_error: lastError });
  });

  // Quality check: one record, or every unchecked record (capped per call)
  app.post('/api/ultra-data/:id/check', authenticate, async (req, res) => {
    const r = await prisma.ultraRecord.findUnique({ where: { id: req.params.id } });
    if (!r) return res.status(404).json({ error: 'Record not found' });
    try { res.json(toDto(await runQualityCheck(r))); } catch (e) { res.status(500).json({ error: e.message }); }
  });
  app.post('/api/ultra-data/check-bulk', authenticate, async (req, res) => {
    const where = { contentStatus: 'ready', qcStatus: 'unchecked' };
    if (req.body?.modality) where.modality = req.body.modality;
    if (req.body?.group_id) where.groupId = req.body.group_id;
    const batch = await prisma.ultraRecord.findMany({ where, take: 20, orderBy: { createdAt: 'asc' } });
    const remainingBefore = await prisma.ultraRecord.count({ where });
    let checked = 0;
    for (const r of batch) { try { await runQualityCheck(r); checked++; } catch (e) { console.error('Ultra check failed', r.id, e.message); } }
    res.json({ checked, remaining: Math.max(0, remainingBefore - checked) });
  });

  // Edit content (prompt/response/transcript) and/or review decision
  app.patch('/api/ultra-data/:id', authenticate, async (req, res) => {
    const r = await prisma.ultraRecord.findUnique({ where: { id: req.params.id } });
    if (!r) return res.status(404).json({ error: 'Record not found' });
    try {
      const b = req.body || {}, data = {};
      const editing = ['prompt', 'response', 'transcript'].some(k => typeof b[k] === 'string');
      for (const k of ['prompt', 'response', 'transcript']) if (typeof b[k] === 'string') data[k] = b[k].trim() || null;
      if (editing) {
        const next = { ...r, ...data };
        data.contentStatus = (r.modality === 'text' || (r.modality === 'vision' ? next.response : next.transcript)) ? 'ready' : 'pending';
        Object.assign(data, invalidate);
        if (r.modality === 'text') data.contentHash = sha(Buffer.from(normText(next.prompt) + '\n' + normText(next.response)));
      }
      if (b.review_status) {
        if (!['approved', 'rejected', 'pending'].includes(b.review_status)) return res.status(400).json({ error: 'review_status must be approved, rejected or pending' });
        if (b.review_status === 'approved') {
          if (editing) return res.status(400).json({ error: 'Save the edit first; edited items must be re-checked before approval.' });
          if (r.qcStatus === 'unchecked') return res.status(400).json({ error: 'Run the quality check before approving.' });
          if (r.qcStatus === 'failed') return res.status(400).json({ error: 'This item failed the quality check. Fix it and re-check, or reject it.' });
        }
        data.reviewStatus = b.review_status;
      }
      const saved = await prisma.ultraRecord.update({ where: { id: r.id }, data });
      if (editing) kick();
      res.json(toDto(saved));
    } catch (e) { res.status(500).json({ error: e.message }); }
  });

  // Approve everything that passed the check cleanly
  app.post('/api/ultra-data/approve-passed', authenticate, async (req, res) => {
    const where = { qcStatus: 'passed', reviewStatus: 'pending' };
    if (req.body?.modality) where.modality = req.body.modality;
    if (req.body?.group_id) where.groupId = req.body.group_id;
    const out = await prisma.ultraRecord.updateMany({ where, data: { reviewStatus: 'approved' } });
    res.json({ approved: out.count });
  });

  app.delete('/api/ultra-data/:id', authenticate, async (req, res) => {
    try { await prisma.ultraRecord.delete({ where: { id: req.params.id } }); res.json({ deleted: req.params.id }); }
    catch (e) { res.status(e.code === 'P2025' ? 404 : 500).json({ error: e.message }); }
  });

  // Export: approved + not-failed records only, as train.jsonl plus images/ and audio/.
  // Speech-output training set: approved voice records that have a spoken reply AND the reply's text.
  // Layout follows the open Qwen3-TTS fine-tuning input: train_raw.jsonl lines {audio, text, ref_audio}.
  // That recipe trains ONE speaker, so only export replies recorded by the same voice (filter by domain if needed).
  app.get('/api/ultra-data/export-speech', authenticate, async (req, res) => {
    try {
      const AdmZip = require('adm-zip');
      const where = { modality: 'voice', reviewStatus: 'approved', qcStatus: { in: ['passed', 'review'] }, replyStorageKey: { not: null }, response: { not: null } };
      if (req.query.domain) where.domain = String(req.query.domain);
      if (req.query.language) where.language = String(req.query.language);
      const rows = (await prisma.ultraRecord.findMany({ where, orderBy: { createdAt: 'asc' } })).filter(r => (r.response || '').trim());
      if (rows.length < 1) return res.status(400).json({ error: 'No approved voice records have both a spoken reply and the reply text. Add reply audio in Ultra Data first.' });
      const zip = new AdmZip(), lines = [];
      // The reference clip fixes the speaker's voice: use the reply closest to 8 s (long enough to carry the voice, short enough to be clean).
      const ref = rows.reduce((b, r) => Math.abs((r.replyDurationMs || 0) - 8000) < Math.abs((b.replyDurationMs || 0) - 8000) ? r : b, rows[0]);
      zip.addFile('ref.wav', await readVisionImageBuffer(replyRef(ref)));
      let skipped = 0, seconds = 0;
      for (const r of rows) {
        try {
          const name = `audio/${r.id}.wav`;
          zip.addFile(name, await readVisionImageBuffer(replyRef(r)));
          lines.push({ audio: name, text: r.response.trim(), ref_audio: 'ref.wav', language: r.language });
          seconds += (r.replyDurationMs || 0) / 1000;
        } catch (e) { skipped++; }
      }
      if (!lines.length) return res.status(500).json({ error: 'None of the replies had readable audio.' });
      zip.addFile('train_raw.jsonl', Buffer.from(lines.map(l => JSON.stringify(l)).join('\n') + '\n'));
      zip.addFile('manifest.json', Buffer.from(JSON.stringify({ kind: 'speech-output', exported_at: new Date().toISOString(), clips: lines.length, minutes: Math.round(seconds / 6) / 10, skipped, audio_format: 'wav 16 kHz mono PCM16 (resample to 24 kHz before training; see training/prepare_speech_output.py)', single_speaker_required: true, ref_clip: ref.id }, null, 2)));
      res.set('Content-Type', 'application/zip'); res.set('Content-Disposition', 'attachment; filename="speech-output-export.zip"');
      res.send(zip.toBuffer());
    } catch (e) { res.status(500).json({ error: 'Export failed: ' + e.message }); }
  });

  // Image-output training set: approved captioned images as (caption -> image) pairs in the Hugging Face "imagefolder"
  // layout (images/ + metadata.jsonl with file_name and text), for fine-tuning a SEPARATE text-to-image model.
  app.get('/api/ultra-data/export-image-output', authenticate, async (req, res) => {
    try {
      const AdmZip = require('adm-zip');
      const where = { modality: 'vision', reviewStatus: 'approved', qcStatus: { in: ['passed', 'review'] }, response: { not: null } };
      if (req.query.domain) where.domain = String(req.query.domain);
      const rows = (await prisma.ultraRecord.findMany({ where, orderBy: { createdAt: 'asc' } })).filter(r => (r.response || '').trim());
      if (!rows.length) return res.status(400).json({ error: 'No approved, captioned images yet. Approve vision records with captions in Ultra Data first.' });
      const zip = new AdmZip(), meta = []; let skipped = 0;
      for (const r of rows) {
        try {
          const name = `images/${r.id}${path.extname(r.originalName || '') || '.jpg'}`;
          zip.addFile(name, await readVisionImageBuffer(r));
          meta.push({ file_name: name, text: r.response.trim(), domain: r.domain });
        } catch (e) { skipped++; }
      }
      if (!meta.length) return res.status(500).json({ error: 'None of the images were readable.' });
      zip.addFile('metadata.jsonl', Buffer.from(meta.map(m => JSON.stringify(m)).join('\n') + '\n'));
      zip.addFile('manifest.json', Buffer.from(JSON.stringify({ kind: 'image-output', exported_at: new Date().toISOString(), images: meta.length, skipped, layout: 'huggingface imagefolder (images/ + metadata.jsonl)' }, null, 2)));
      res.set('Content-Type', 'application/zip'); res.set('Content-Disposition', 'attachment; filename="image-output-export.zip"');
      res.send(zip.toBuffer());
    } catch (e) { res.status(500).json({ error: 'Export failed: ' + e.message }); }
  });

  app.get('/api/ultra-data/export', authenticate, async (req, res) => {
    try {
      const AdmZip = require('adm-zip');
      const where = { reviewStatus: 'approved', qcStatus: { in: ['passed', 'review'] } };
      for (const [q, k] of [['modality', 'modality'], ['group_id', 'groupId'], ['domain', 'domain']]) if (req.query[q]) where[k] = String(req.query[q]);
      const rows = await prisma.ultraRecord.findMany({ where, orderBy: { createdAt: 'asc' } });
      if (!rows.length) return res.status(400).json({ error: 'No approved records match this filter. Run the quality check and approve items first.' });
      const zip = new AdmZip(), lines = [], counts = { text: 0, vision: 0, voice: 0 };
      for (const r of rows) {
        const system = `You are an expert assistant specializing in the ${r.domain} domain.`;
        try {
          if (r.modality === 'text') {
            lines.push({ system, language: r.language, messages: [{ role: 'user', content: r.prompt }, { role: 'assistant', content: r.response }] });
          } else if (r.modality === 'vision') {
            const name = `images/${r.id}${path.extname(r.originalName || '') || '.jpg'}`;
            zip.addFile(name, await readVisionImageBuffer(r));
            lines.push({ system, language: r.language, messages: [{ role: 'user', content: [{ type: 'image', image: name }, { type: 'text', text: 'Describe what is shown in this image.' }] }, { role: 'assistant', content: r.response }] });
          } else {
            const name = `audio/${r.id}.wav`;
            zip.addFile(name, await readVisionImageBuffer(r));
            const userContent = r.response ? [{ type: 'audio', audio: name }] : [{ type: 'audio', audio: name }, { type: 'text', text: 'Transcribe this audio.' }];
            const line = { system, language: r.language, messages: [{ role: 'user', content: userContent }, { role: 'assistant', content: r.response || r.transcript }], transcript: r.transcript };
            if (r.replyStorageKey) { const rn = `audio/${r.id}.reply.wav`; zip.addFile(rn, await readVisionImageBuffer(replyRef(r))); line.reply_audio = rn; }
            lines.push(line);
          }
          counts[r.modality]++;
        } catch (e) { console.error(`Ultra export: skipping ${r.id} (${e.message})`); }
      }
      if (!lines.length) return res.status(500).json({ error: 'None of the matched records had readable media.' });
      zip.addFile('train.jsonl', Buffer.from(lines.map(l => JSON.stringify(l)).join('\n')));
      zip.addFile('manifest.json', Buffer.from(JSON.stringify({ tier: 'ultra', exported_at: new Date().toISOString(), counts, audio_format: 'wav 16 kHz mono PCM16' }, null, 2)));
      res.set('Content-Type', 'application/zip');
      res.set('Content-Disposition', 'attachment; filename="ultra-training-export.zip"');
      res.send(zip.toBuffer());
    } catch (e) { res.status(500).json({ error: 'Export failed: ' + e.message }); }
  });

  // ── Training-job snapshot ───────────────────────────────────────────────────
  // Streams approved Ultra records (text + vision + voice) into a ZIP on disk, one media file at a time
  // so memory stays flat. Same layout as the manual export: train.jsonl + images/ + audio/ + manifest.json.
  const approvedWhere = domains => {
    // Training set = everything that passed the quality check (unless a person rejected it), plus items a person
    // approved after review. Failed items and un-approved "review" items stay out.
    const w = { OR: [
      { qcStatus: 'passed', reviewStatus: { not: 'rejected' } },
      { qcStatus: 'review', reviewStatus: 'approved' },
    ] };
    if (Array.isArray(domains) && domains.length) w.domain = { in: domains };
    return w;
  };
  // Per-domain/modality counts of what a training job would include (used by the Training screen).
  app.get('/api/ultra-data/approved-by-domain', authenticate, async (req, res) => {
    try {
      const g = await prisma.ultraRecord.groupBy({ by: ['domain', 'modality'], where: approvedWhere(null), _count: { _all: true } });
      res.json(g.map(x => ({ domain: x.domain, modality: x.modality, count: x._count._all })));
    } catch (e) { res.status(500).json({ error: e.message }); }
  });
  const countUltraApproved = domains => prisma.ultraRecord.count({ where: approvedWhere(domains) });

  async function snapshotUltraDataset(jobId, domains) {
    const archiver = require('archiver');
    const rows = await prisma.ultraRecord.findMany({ where: approvedWhere(domains), orderBy: { createdAt: 'asc' } });
    if (!rows.length) throw new Error('No approved Ultra records match this filter. Approve items in the Ultra Data tab first.');
    const filename = `nexgen-ultra-dataset-${jobId}-${Date.now()}.zip`;
    const localPath = path.join(GENERATED_DIR, filename);
    const output = fs.createWriteStream(localPath);
    const archive = archiver('zip', { zlib: { level: 0 } });
    const closed = new Promise((resolve, reject) => { output.on('close', resolve); output.on('error', reject); archive.on('error', reject); });
    closed.catch(() => {});
    archive.pipe(output);
    const lines = [], counts = { text: 0, vision: 0, voice: 0 }, languages = {};
    let skipped = 0;
    const addMedia = async (name, buf) => {
      const written = new Promise(resolve => archive.once('entry', resolve));
      archive.append(require('stream').Readable.from([buf]), { name });
      await written;
      while (archive.readableLength + output.writableLength > 8 * 1024 * 1024) await new Promise(r => setTimeout(r, 5));
    };
    for (const r of rows) {
      const system = `You are an expert assistant specializing in the ${r.domain} domain.`;
      try {
        if (r.modality === 'text') {
          lines.push({ system, language: r.language, messages: [{ role: 'user', content: r.prompt }, { role: 'assistant', content: r.response }] });
        } else if (r.modality === 'vision') {
          const name = `images/${r.id}${path.extname(r.originalName || '') || '.jpg'}`;
          await addMedia(name, await readVisionImageBuffer(r));
          lines.push({ system, language: r.language, messages: [{ role: 'user', content: [{ type: 'image', image: name }, { type: 'text', text: 'Describe what is shown in this image.' }] }, { role: 'assistant', content: r.response }] });
        } else {
          const name = `audio/${r.id}.wav`;
          await addMedia(name, await readVisionImageBuffer(r));
          const user = r.response ? [{ type: 'audio', audio: name }] : [{ type: 'audio', audio: name }, { type: 'text', text: 'Transcribe this audio.' }];
          const line = { system, language: r.language, messages: [{ role: 'user', content: user }, { role: 'assistant', content: r.response || r.transcript }], transcript: r.transcript };
          if (r.replyStorageKey) { const rn = `audio/${r.id}.reply.wav`; await addMedia(rn, await readVisionImageBuffer(replyRef(r))); line.reply_audio = rn; }
          lines.push(line);
        }
        counts[r.modality]++; languages[r.language || 'en'] = (languages[r.language || 'en'] || 0) + 1;
      } catch (e) { skipped++; console.error(`Ultra snapshot ${jobId}: skipping ${r.id} (${e.message})`); }
    }
    if (!lines.length) { archive.abort(); fs.unlink(localPath, () => {}); throw new Error(`None of the ${rows.length} approved records had readable media.`); }
    archive.append(Buffer.from(lines.map(l => JSON.stringify(l)).join('\n')), { name: 'train.jsonl' });
    archive.append(Buffer.from(JSON.stringify({ tier: 'ultra', exported_at: new Date().toISOString(), counts, languages, skipped, audio_format: 'wav 16 kHz mono PCM16' }, null, 2)), { name: 'manifest.json' });
    await archive.finalize();
    await closed;
    return { filename, localPath, recordCount: lines.length, counts, skipped };
  }

  return { runQualityCheck, ruleChecks, snapshotUltraDataset, countUltraApproved };
};
