'use strict';
// Speech and image output through the API. These are NOT produced by the chat model: each route forwards to its own
// inference server (set NEXGEN_TTS_INFERENCE_URL / NEXGEN_IMAGE_INFERENCE_URL, OpenAI-compatible). Without a URL the
// route answers 503 and /v1/models does not list the modality. Registered from server.js.

const MAX_SPEECH_CHARS = 4000, MAX_PROMPT_CHARS = 2000, MAX_IMAGES = 4, TIMEOUT_MS = 120000;
const SIZES = ['256x256', '512x512', '1024x1024', '1024x1536', '1536x1024'];
const FORMATS = ['wav', 'mp3', 'flac', 'opus'];
const err = (res, status, message, type) => res.status(status).json({ error: { message, type: type || (status >= 500 ? 'service_error' : 'invalid_request_error') } });
const base = v => String(v || '').trim().replace(/\/$/, '');

const speechUrl = (env = process.env) => base(env.NEXGEN_TTS_INFERENCE_URL);
const imageUrl = (env = process.env) => base(env.NEXGEN_IMAGE_INFERENCE_URL);
// Image editing uses its own server when NEXGEN_IMAGE_EDIT_INFERENCE_URL is set, otherwise the image server (which must then support /v1/images/edits).
const imageEditUrl = (env = process.env) => base(env.NEXGEN_IMAGE_EDIT_INFERENCE_URL) || imageUrl(env);
const videoUrl = (env = process.env) => base(env.NEXGEN_VIDEO_INFERENCE_URL);
// What /v1/models should say the API can output right now.
const outputModalities = (env = process.env) => ['text', ...(speechUrl(env) ? ['audio'] : []), ...(imageUrl(env) ? ['image'] : []), ...(videoUrl(env) ? ['video'] : [])];

async function forward(url, apiKey, body, { method = 'POST', timeout = TIMEOUT_MS } = {}) {
  const ctl = new AbortController(), t = setTimeout(() => ctl.abort(), timeout);
  try {
    return await fetch(url, { method, signal: ctl.signal, headers: { 'Content-Type': 'application/json', ...(apiKey ? { Authorization: 'Bearer ' + apiKey } : {}) }, ...(method === 'GET' ? {} : { body: JSON.stringify(body) }) });
  } finally { clearTimeout(t); }
}
const VIDEO_SIZES = ['640x360', '1280x720', '720x1280', '1024x1024'];
const MAX_VIDEO_SECONDS = 10, MAX_EDIT_B64 = 3 * 1000 * 1000;   // about 2.2 MB of picture (the server's JSON body limit is 4 MB)
// A bare base64 string from a data: URL or raw base64; null if it is neither.
const toB64 = v => { const t = String(v || '').trim(), m = /^data:image\/(?:png|jpeg|webp);base64,([A-Za-z0-9+/=]+)$/.exec(t); const b = m ? m[1] : (/^[A-Za-z0-9+/=]+$/.test(t) ? t : ''); return b.length > 100 ? b : null; };


// Auth for the media routes: a staff nxg- key goes to the normal /v1 check; a customer nxr_sk_ key (Console > API Keys) is
// checked here like the Console chat route: active, not expired, organization found, credit above zero, plan rate limit.
// There is no per-call charge on these routes yet (a pricing decision still to make).
function makeKeyGuard({ prisma, hashKey, limits, requireApiKey, verifySession }) {
  return async function requireMediaKey(req, res, next) {
    const header = req.headers['authorization'] || req.headers['x-api-key'] || '';
    const key = String(header).replace(/^Bearer\s+/i, '').trim();
    const fail = (status, message) => res.status(status).json({ error: { message, type: status === 429 ? 'rate_limit_error' : status === 402 ? 'insufficient_credit' : 'authentication_error' } });
    if (key.startsWith('nxg-') || !key) return requireApiKey(req, res, next);
    if (!key.startsWith('nxr_sk_')) {
      // A signed-in Console session (not an API key). Without a session checker, fall back to the staff check (which answers 401).
      if (!verifySession) return requireApiKey(req, res, next);
      try {
        const r = await verifySession(key, String(req.headers['x-nexgen-org'] || '').trim());
        if (!r || r.error) return fail(r && r.status || 401, r && r.error || 'Your sign-in expired. Please sign in again.');
        const org = r.org;
        if (!org || org.plan === 'free') return fail(403, 'This output is available on paid plans.');
        const rate = limits.checkRate(org.id, org.plan);
        if (!rate.ok) { res.setHeader('Retry-After', String(rate.retryAfter)); return fail(429, rate.why + ` Try again in ${rate.retryAfter}s.`); }
        req.organization = org; req.sessionUser = r.user || null;
        return next();
      } catch (e) { console.error('[media-session]', e.message); return fail(500, 'Could not check your sign-in.'); }
    }
    try {
      let row = await prisma.customerApiKey.findUnique({ where: { keyHash: hashKey(key) } });
      if (!row) {   // a key created before hashing: accept it once and hash it now
        const old = await prisma.customerApiKey.findFirst({ where: { key } });
        if (old) row = await prisma.customerApiKey.update({ where: { id: old.id }, data: { keyHash: hashKey(key), key: null } }).catch(() => old);
      }
      if (!row || row.status !== 'active') return fail(401, 'Invalid or revoked API key.');
      if (row.expiresAt && row.expiresAt < new Date()) return fail(401, 'This API key has expired.');
      const org = await prisma.organization.findUnique({ where: { id: row.organizationId } });
      if (!org) return fail(404, 'Organization not found.');
      if (!(org.creditBalance > 0)) return fail(402, 'This organization has no remaining credit balance. Add credits to continue making calls.');
      const rate = limits.checkRate(org.id, org.plan);
      if (!rate.ok) { res.setHeader('Retry-After', String(rate.retryAfter)); return fail(429, rate.why + ` Try again in ${rate.retryAfter}s.`); }
      await prisma.customerApiKey.update({ where: { id: row.id }, data: { usageCalls: { increment: 1 }, lastUsedAt: new Date() } }).catch(() => {});
      req.customerKey = row; req.organization = org;
      next();
    } catch (e) { console.error('[media-key]', e.message); fail(500, 'Could not check the API key.'); }
  };
}

function registerMediaOutput(app, { requireApiKey, screen, env = process.env }) {
  const guard = async (res, text) => { const s = screen ? await screen(text) : null; if (s) { res.status(s.status).json({ error: s.error }); return true; } return false; };

  app.post('/v1/audio/speech', requireApiKey, async (req, res) => {
    const root = speechUrl(env);
    if (!root) return err(res, 503, 'Speech output is not enabled on this server. It needs a text-to-speech model (NEXGEN_TTS_INFERENCE_URL).');
    const b = req.body || {}, input = typeof b.input === 'string' ? b.input.trim() : '';
    if (!input) return err(res, 422, 'input is required');
    if (input.length > MAX_SPEECH_CHARS) return err(res, 422, `input is limited to ${MAX_SPEECH_CHARS} characters.`);
    const fmt = b.response_format ? String(b.response_format) : 'wav';
    if (!FORMATS.includes(fmt)) return err(res, 422, 'response_format must be one of ' + FORMATS.join(', '));
    if (await guard(res, input)) return;
    try {
      const up = await forward(root + '/v1/audio/speech', env.NEXGEN_TTS_API_KEY, { model: env.NEXGEN_TTS_MODEL || b.model || 'tts', input, voice: b.voice || env.NEXGEN_TTS_VOICE || undefined, language: b.language, response_format: fmt, instructions: b.instructions });
      if (!up.ok) return err(res, 502, 'The speech model returned an error (' + up.status + ').', 'api_error');
      res.set('Content-Type', up.headers.get('content-type') || 'audio/' + fmt);
      res.send(Buffer.from(await up.arrayBuffer()));
    } catch (e) { err(res, 502, e.name === 'AbortError' ? 'The speech model took too long.' : 'Could not reach the speech model.', 'api_error'); }
  });

  app.post('/v1/images/generations', requireApiKey, async (req, res) => {
    const root = imageUrl(env);
    if (!root) return err(res, 503, 'Image output is not enabled on this server. It needs an image model (NEXGEN_IMAGE_INFERENCE_URL).');
    const b = req.body || {}, prompt = typeof b.prompt === 'string' ? b.prompt.trim() : '';
    if (!prompt) return err(res, 422, 'prompt is required');
    if (prompt.length > MAX_PROMPT_CHARS) return err(res, 422, `prompt is limited to ${MAX_PROMPT_CHARS} characters.`);
    const n = b.n == null ? 1 : Number(b.n);
    if (!Number.isInteger(n) || n < 1 || n > MAX_IMAGES) return err(res, 422, `n must be 1 to ${MAX_IMAGES}.`);
    const size = b.size ? String(b.size) : '1024x1024';
    if (!SIZES.includes(size)) return err(res, 422, 'size must be one of ' + SIZES.join(', '));
    if (await guard(res, prompt)) return;
    try {
      const up = await forward(root + '/v1/images/generations', env.NEXGEN_IMAGE_API_KEY, { model: env.NEXGEN_IMAGE_MODEL || b.model || 'image', prompt, n, size, response_format: 'b64_json' });
      if (!up.ok) return err(res, 502, 'The image model returned an error (' + up.status + ').', 'api_error');
      const j = await up.json();
      if (!Array.isArray(j.data) || !j.data.length) return err(res, 502, 'The image model returned no images.', 'api_error');
      res.json({ created: Math.floor(Date.now() / 1000), data: j.data.map(d => ({ b64_json: d.b64_json })).filter(d => d.b64_json) });
    } catch (e) { err(res, 502, e.name === 'AbortError' ? 'The image model took too long.' : 'Could not reach the image model.', 'api_error'); }
  });
  // Edit a picture from a text instruction (optionally inside a mask). The image server must speak the OpenAI-style
  // POST /v1/images/edits JSON contract: { model, prompt, image (base64), mask? (base64, transparent = edit here), n, size }.
  app.post('/v1/images/edits', requireApiKey, async (req, res) => {
    const root = imageEditUrl(env);
    if (!root) return err(res, 503, 'Image editing is not enabled on this server. It needs an image-editing model (NEXGEN_IMAGE_EDIT_INFERENCE_URL).');
    const b = req.body || {}, prompt = typeof b.prompt === 'string' ? b.prompt.trim() : '';
    if (!prompt) return err(res, 422, 'prompt is required');
    if (prompt.length > MAX_PROMPT_CHARS) return err(res, 422, `prompt is limited to ${MAX_PROMPT_CHARS} characters.`);
    const image = toB64(b.image); if (!image) return err(res, 422, 'image must be a PNG, JPEG or WebP, as base64 or a data: URL.');
    if (image.length > MAX_EDIT_B64) return err(res, 413, 'The image is too large. The limit is about 2 MB; shrink it first.');
    let mask; if (b.mask) { mask = toB64(b.mask); if (!mask) return err(res, 422, 'mask must be a PNG as base64 or a data: URL.'); if (mask.length > MAX_EDIT_B64) return err(res, 413, 'The mask is too large.'); }
    const n = b.n == null ? 1 : Number(b.n);
    if (!Number.isInteger(n) || n < 1 || n > MAX_IMAGES) return err(res, 422, `n must be 1 to ${MAX_IMAGES}.`);
    if (await guard(res, prompt)) return;
    try {
      const up = await forward(root + '/v1/images/edits', env.NEXGEN_IMAGE_API_KEY, { model: env.NEXGEN_IMAGE_EDIT_MODEL || env.NEXGEN_IMAGE_MODEL || b.model || 'image-edit', prompt, image, ...(mask ? { mask } : {}), n, ...(b.size && SIZES.includes(String(b.size)) ? { size: String(b.size) } : {}), response_format: 'b64_json' });
      if (!up.ok) return err(res, 502, 'The image-editing model returned an error (' + up.status + ').', 'api_error');
      const j = await up.json();
      if (!Array.isArray(j.data) || !j.data.length) return err(res, 502, 'The image-editing model returned no images.', 'api_error');
      res.json({ created: Math.floor(Date.now() / 1000), data: j.data.map(d => ({ b64_json: d.b64_json })).filter(d => d.b64_json) });
    } catch (e) { err(res, 502, e.name === 'AbortError' ? 'The image-editing model took too long.' : 'Could not reach the image-editing model.', 'api_error'); }
  });

  // Text (and optionally a first-frame image) to video. Video models are slow, so the contract is a job:
  //   POST {NEXGEN_VIDEO_INFERENCE_URL}/v1/videos/generations { model, prompt, seconds, size, image? } -> { id, status } or, if finished, { status:'completed', data:[{ b64_json | url }] }
  //   GET  {NEXGEN_VIDEO_INFERENCE_URL}/v1/videos/generations/{id} -> the same shape.
  // We pass the job through (id, status, and the finished video as base64 or an https link).
  const videoOut = j => {
    const o = { id: j.id ? String(j.id).slice(0, 120) : undefined, status: ['queued', 'running', 'completed', 'failed'].includes(j.status) ? j.status : (Array.isArray(j.data) && j.data.length ? 'completed' : 'running') };
    if (o.status === 'failed') o.error = String(j.error && j.error.message || j.error || 'The video model could not make this video.').slice(0, 300);
    if (o.status === 'completed') o.data = (Array.isArray(j.data) ? j.data : []).map(d => ({ b64_json: d.b64_json, url: /^https:\/\//.test(d.url || '') ? d.url : undefined })).filter(d => d.b64_json || d.url);
    return o;
  };
  app.post('/v1/videos/generations', requireApiKey, async (req, res) => {
    const root = videoUrl(env);
    if (!root) return err(res, 503, 'Video output is not enabled on this server. It needs a video model (NEXGEN_VIDEO_INFERENCE_URL).');
    const b = req.body || {}, prompt = typeof b.prompt === 'string' ? b.prompt.trim() : '';
    if (!prompt) return err(res, 422, 'prompt is required');
    if (prompt.length > MAX_PROMPT_CHARS) return err(res, 422, `prompt is limited to ${MAX_PROMPT_CHARS} characters.`);
    const seconds = b.seconds == null ? 5 : Number(b.seconds);
    if (!Number.isInteger(seconds) || seconds < 2 || seconds > MAX_VIDEO_SECONDS) return err(res, 422, `seconds must be 2 to ${MAX_VIDEO_SECONDS}.`);
    const size = b.size ? String(b.size) : '1280x720';
    if (!VIDEO_SIZES.includes(size)) return err(res, 422, 'size must be one of ' + VIDEO_SIZES.join(', '));
    let image; if (b.image) { image = toB64(b.image); if (!image) return err(res, 422, 'image must be a PNG, JPEG or WebP, as base64 or a data: URL.'); if (image.length > MAX_EDIT_B64) return err(res, 413, 'The image is too large.'); }
    if (await guard(res, prompt)) return;
    try {
      const up = await forward(root + '/v1/videos/generations', env.NEXGEN_VIDEO_API_KEY, { model: env.NEXGEN_VIDEO_MODEL || b.model || 'video', prompt, seconds, size, ...(image ? { image } : {}) });
      if (!up.ok) return err(res, 502, 'The video model returned an error (' + up.status + ').', 'api_error');
      res.status(202).json(videoOut(await up.json()));
    } catch (e) { err(res, 502, e.name === 'AbortError' ? 'The video model took too long to accept the job.' : 'Could not reach the video model.', 'api_error'); }
  });
  app.get('/v1/videos/generations/:id', requireApiKey, async (req, res) => {
    const root = videoUrl(env);
    if (!root) return err(res, 503, 'Video output is not enabled on this server. It needs a video model (NEXGEN_VIDEO_INFERENCE_URL).');
    const id = String(req.params.id || '');
    if (!/^[A-Za-z0-9_.:-]{1,120}$/.test(id)) return err(res, 422, 'Invalid video id.');
    try {
      const up = await forward(root + '/v1/videos/generations/' + encodeURIComponent(id), env.NEXGEN_VIDEO_API_KEY, null, { method: 'GET', timeout: 60000 });
      if (up.status === 404) return err(res, 404, 'Video job not found.');
      if (!up.ok) return err(res, 502, 'The video model returned an error (' + up.status + ').', 'api_error');
      res.json(videoOut({ id, ...(await up.json()) }));
    } catch (e) { err(res, 502, 'Could not reach the video model.', 'api_error'); }
  });
}

module.exports = { registerMediaOutput, makeKeyGuard, outputModalities, speechUrl, imageUrl, imageEditUrl, videoUrl };
