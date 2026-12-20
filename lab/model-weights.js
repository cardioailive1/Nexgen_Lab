// Model weights hosting for endpoints: per-organization Hugging Face token (encrypted) and direct weight upload
// to the S3-compatible bucket (browser uploads straight to the bucket using presigned multipart URLs).
'use strict';
const crypto = require('crypto');

const PART_SIZE = 64 * 1024 * 1024;
const MAX_FILES = 200;
const ALLOWED_EXT = new Set(['safetensors', 'json', 'model', 'txt', 'tiktoken', 'jinja']);   // no .bin / .pt / .pkl: those can run code when loaded
const PATH_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,120}(?:\/[A-Za-z0-9][A-Za-z0-9._-]{0,120}){0,2}$/;
const maxOrgBytes = () => (Number(process.env.MODEL_WEIGHTS_MAX_GB) || 150) * 1024 ** 3;

// ── Secrets at rest (AES-256-GCM). Needs SECRETS_ENCRYPTION_KEY on the server. ──
function secretKey() {
  const k = process.env.SECRETS_ENCRYPTION_KEY;
  if (!k || k.length < 16) { const e = new Error('SECRETS_ENCRYPTION_KEY is not set on the server (use a long random string). Tokens cannot be stored without it.'); e.status = 503; throw e; }
  return crypto.createHash('sha256').update(k).digest();
}
function encryptSecret(text) {
  const iv = crypto.randomBytes(12), c = crypto.createCipheriv('aes-256-gcm', secretKey(), iv);
  const ct = Buffer.concat([c.update(String(text), 'utf8'), c.final()]);
  return ['v1', iv.toString('base64'), c.getAuthTag().toString('base64'), ct.toString('base64')].join('.');
}
function decryptSecret(blob) {
  const [v, iv, tag, ct] = String(blob || '').split('.');
  if (v !== 'v1' || !iv || !tag || !ct) throw new Error('bad secret format');
  const d = crypto.createDecipheriv('aes-256-gcm', secretKey(), Buffer.from(iv, 'base64'));
  d.setAuthTag(Buffer.from(tag, 'base64'));
  return Buffer.concat([d.update(Buffer.from(ct, 'base64')), d.final()]).toString('utf8');
}

// Validates the declared file list for an upload. Returns { error } or { files, total }.
function checkFiles(list) {
  if (!Array.isArray(list) || !list.length) return { error: 'Choose the model folder to upload.' };
  if (list.length > MAX_FILES) return { error: `A model can have at most ${MAX_FILES} files.` };
  const seen = new Set(), files = []; let total = 0;
  for (const f of list) {
    const path = String((f && f.path) || '').replace(/^\.?\//, ''), size = Number(f && f.size);
    if (!PATH_RE.test(path) || path.includes('..')) return { error: `Unsupported file name: ${path.slice(0, 80)}` };
    const ext = path.split('.').pop().toLowerCase();
    if (!ALLOWED_EXT.has(ext)) return { error: `"${path}" is not allowed. Use .safetensors weights plus the config and tokenizer files (.bin, .pt and pickle files are not accepted).` };
    if (!Number.isFinite(size) || size < 1) return { error: `"${path}" is empty.` };
    if (seen.has(path)) return { error: `Duplicate file: ${path}` };
    if (Math.ceil(size / PART_SIZE) > 9000) return { error: `"${path}" is too large.` };
    seen.add(path); files.push({ path, size }); total += size;
  }
  if (!seen.has('config.json')) return { error: 'The folder needs a config.json at its top level.' };
  if (!files.some(f => f.path.endsWith('.safetensors'))) return { error: 'The folder needs at least one .safetensors weights file.' };
  return { files, total };
}

// The start script the GPU runs for an endpoint that serves uploaded weights. No JS interpolation: values come in through env vars.
const WEIGHTS_START_SCRIPT = String.raw`set -e
D=/workspace/model
mkdir -p "$D"
if [ ! -f "$D/.nexgen_complete" ]; then
python3 - <<'PY'
import json, os, sys, time, urllib.request, concurrent.futures
m = json.load(urllib.request.urlopen(os.environ["WEIGHTS_MANIFEST_URL"], timeout=60))
D = "/workspace/model"
def get(f):
    p = os.path.join(D, f["path"]); os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p) and os.path.getsize(p) == f["size"]: return
    for a in range(5):
        try:
            with urllib.request.urlopen(f["url"], timeout=120) as r, open(p + ".part", "wb") as o:
                while True:
                    c = r.read(8 << 20)
                    if not c: break
                    o.write(c)
            os.replace(p + ".part", p)
            if os.path.getsize(p) != f["size"]: raise RuntimeError("size mismatch")
            return
        except Exception as e:
            print("retry", f["path"], e, flush=True); time.sleep(3 * (a + 1))
    raise RuntimeError("download failed: " + f["path"])
with concurrent.futures.ThreadPoolExecutor(6) as ex:
    list(ex.map(get, m["files"]))
print("model downloaded", flush=True)
PY
touch "$D/.nexgen_complete"
fi
set --
if [ -n "$ROPE_OVERRIDES" ]; then set -- --hf-overrides "$ROPE_OVERRIDES"; fi
exec python3 -m vllm.entrypoints.openai.api_server --model "$D" --served-model-name "$SERVED_NAME" --api-key "$VLLM_API_KEY" --max-model-len "$MAX_LEN" "$@" --host 0.0.0.0 --port 8000
`;

module.exports = function mount(app, d) {
  const { prisma, authenticateCustomer, requireOrgMembership, roleAtLeast, getS3Client, isS3Configured, logActivity } = d;
  const S3 = () => require('@aws-sdk/client-s3');
  const presign = (...a) => require('@aws-sdk/s3-request-presigner').getSignedUrl(...a);
  const bucket = () => process.env.S3_BUCKET;
  const admin = (req, res) => roleAtLeast(req.orgMembership.role, 'admin') ? true : (res.status(403).json({ error: 'Only admins and owners can manage model weights and tokens.' }), false);
  const fail = (res, e) => res.status(e.status || 500).json({ error: e.message });

  // ── Hugging Face access token (lets endpoints pull private and gated models) ──
  app.get('/api/organizations/:orgId/integrations/huggingface', authenticateCustomer, requireOrgMembership, async (req, res) => {
    const o = await prisma.organization.findUnique({ where: { id: req.params.orgId }, select: { hfTokenEnc: true, hfTokenLast4: true } });
    res.json({ connected: !!(o && o.hfTokenEnc), last4: o && o.hfTokenLast4 || null });
  });
  app.put('/api/organizations/:orgId/integrations/huggingface', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!admin(req, res)) return;
    try {
      const token = String(req.body.token || '').trim();
      if (!/^hf_[A-Za-z0-9]{20,}$/.test(token)) return res.status(400).json({ error: 'That does not look like a Hugging Face access token (it starts with hf_).' });
      let who = null;
      try {
        const r = await fetch('https://huggingface.co/api/whoami-v2', { headers: { Authorization: `Bearer ${token}` }, signal: AbortSignal.timeout(8000) });
        if (r.status === 401 || r.status === 403) return res.status(400).json({ error: 'Hugging Face rejected that token. Check that it is correct and has Read access.' });
        if (r.ok) who = (await r.json().catch(() => ({}))).name || null;
      } catch (_) { /* Hugging Face unreachable: store it anyway, the endpoint will report a bad token */ }
      await prisma.organization.update({ where: { id: req.params.orgId }, data: { hfTokenEnc: encryptSecret(token), hfTokenLast4: token.slice(-4) } });
      await logActivity(req, 'integration.huggingface_connected', req.params.orgId, { org_id: req.params.orgId });
      res.json({ connected: true, last4: token.slice(-4), account: who });
    } catch (e) { fail(res, e); }
  });
  app.delete('/api/organizations/:orgId/integrations/huggingface', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!admin(req, res)) return;
    await prisma.organization.update({ where: { id: req.params.orgId }, data: { hfTokenEnc: null, hfTokenLast4: null } });
    res.json({ connected: false });
  });
  async function getOrgHfToken(orgId) {
    const o = await prisma.organization.findUnique({ where: { id: orgId }, select: { hfTokenEnc: true } });
    if (!o || !o.hfTokenEnc) return null;
    try { return decryptSecret(o.hfTokenEnc); } catch (_) { return null; }
  }

  // ── Model weights (direct upload) ──
  const toWeights = w => ({ id: w.id, name: w.name, status: w.status, size_bytes: w.totalBytes, files: (w.files || []).length, error: w.lastError || null, created_at: w.createdAt, ready_at: w.completedAt });
  const prefixOf = w => w.storagePrefix;
  let corsDone = false;
  async function ensureCors() {
    if (corsDone) return; corsDone = true;
    try {
      const origins = (process.env.MODEL_UPLOAD_ORIGINS || process.env.APP_FRAME_ORIGIN || 'https://nexgenfrontierlab.com').split(',').map(s => s.trim()).filter(Boolean);
      await getS3Client().send(new (S3().PutBucketCorsCommand)({ Bucket: bucket(), CORSConfiguration: { CORSRules: [{ AllowedOrigins: origins, AllowedMethods: ['PUT', 'GET', 'HEAD'], AllowedHeaders: ['*'], ExposeHeaders: ['ETag'], MaxAgeSeconds: 3600 }] } }));
    } catch (e) { console.warn('[weights] could not set bucket CORS automatically (set it in your bucket settings):', e.message); }
  }
  async function loadWeights(req, res) {
    const w = await prisma.modelWeights.findUnique({ where: { id: req.params.id } });
    if (!w || w.organizationId !== req.params.orgId) { res.status(404).json({ error: 'Model not found' }); return null; }
    return w;
  }
  const needStore = res => isS3Configured() ? true : (res.status(503).json({ error: 'Model storage is not set up on this server yet (S3_BUCKET, S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY, and S3_ENDPOINT for Cloudflare R2).' }), false);

  app.get('/api/organizations/:orgId/model-weights', authenticateCustomer, requireOrgMembership, async (req, res) => {
    const rows = await prisma.modelWeights.findMany({ where: { organizationId: req.params.orgId }, orderBy: { createdAt: 'desc' } });
    res.json(rows.map(toWeights));
  });
  app.post('/api/organizations/:orgId/model-weights', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!admin(req, res) || !needStore(res)) return;
    try {
      const name = String(req.body.name || '').trim().slice(0, 80);
      if (!name) return res.status(400).json({ error: 'Give the model a name.' });
      const chk = checkFiles(req.body.files); if (chk.error) return res.status(400).json({ error: chk.error });
      const used = await prisma.modelWeights.aggregate({ where: { organizationId: req.params.orgId, status: { in: ['uploading', 'ready'] } }, _sum: { totalBytes: true } });
      if ((used._sum.totalBytes || 0) + chk.total > maxOrgBytes()) return res.status(413).json({ error: `Storage limit reached (${Math.round(maxOrgBytes() / 1024 ** 3)} GB per organization). Delete a model you no longer use.` });
      await ensureCors();
      const id = 'mw_' + crypto.randomBytes(10).toString('hex');
      const w = await prisma.modelWeights.create({ data: { id, organizationId: req.params.orgId, name, status: 'uploading', files: chk.files, totalBytes: chk.total, storagePrefix: `model-weights/${req.params.orgId}/${id}/`, createdByUserId: req.customerUser.id } });
      res.status(201).json({ ...toWeights(w), part_size: PART_SIZE, file_list: chk.files });
    } catch (e) { fail(res, e); }
  });
  const fileOf = (w, p) => (w.files || []).find(f => f.path === String(p || ''));
  app.post('/api/organizations/:orgId/model-weights/:id/files/start', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!admin(req, res)) return;
    try {
      const w = await loadWeights(req, res); if (!w) return;
      if (w.status !== 'uploading') return res.status(409).json({ error: 'This upload is already finished.' });
      const f = fileOf(w, req.body.path); if (!f) return res.status(400).json({ error: 'Unknown file.' });
      const r = await getS3Client().send(new (S3().CreateMultipartUploadCommand)({ Bucket: bucket(), Key: prefixOf(w) + f.path }));
      res.json({ upload_id: r.UploadId, part_size: PART_SIZE, parts: Math.ceil(f.size / PART_SIZE) });
    } catch (e) { fail(res, e); }
  });
  app.post('/api/organizations/:orgId/model-weights/:id/files/sign', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!admin(req, res)) return;
    try {
      const w = await loadWeights(req, res); if (!w) return;
      const f = fileOf(w, req.body.path); if (!f || w.status !== 'uploading') return res.status(400).json({ error: 'Unknown file.' });
      const max = Math.ceil(f.size / PART_SIZE), nums = [...new Set((req.body.part_numbers || []).map(Number))].filter(n => Number.isInteger(n) && n >= 1 && n <= max).slice(0, 25);
      const out = {};
      for (const n of nums) out[n] = await presign(getS3Client(), new (S3().UploadPartCommand)({ Bucket: bucket(), Key: prefixOf(w) + f.path, UploadId: String(req.body.upload_id), PartNumber: n }), { expiresIn: 3600 });
      res.json({ urls: out });
    } catch (e) { fail(res, e); }
  });
  app.post('/api/organizations/:orgId/model-weights/:id/files/complete', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!admin(req, res)) return;
    try {
      const w = await loadWeights(req, res); if (!w) return;
      const f = fileOf(w, req.body.path); if (!f || w.status !== 'uploading') return res.status(400).json({ error: 'Unknown file.' });
      const parts = (req.body.parts || []).map(p => ({ PartNumber: Number(p.part_number), ETag: String(p.etag) })).sort((a, b) => a.PartNumber - b.PartNumber);
      if (parts.length !== Math.ceil(f.size / PART_SIZE)) return res.status(400).json({ error: 'Some parts are missing.' });
      await getS3Client().send(new (S3().CompleteMultipartUploadCommand)({ Bucket: bucket(), Key: prefixOf(w) + f.path, UploadId: String(req.body.upload_id), MultipartUpload: { Parts: parts } }));
      res.json({ ok: true });
    } catch (e) { fail(res, e); }
  });
  app.post('/api/organizations/:orgId/model-weights/:id/finish', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!admin(req, res)) return;
    try {
      const w = await loadWeights(req, res); if (!w) return;
      if (w.status === 'ready') return res.json(toWeights(w));
      const bad = [];
      for (const f of w.files) {
        try { const h = await getS3Client().send(new (S3().HeadObjectCommand)({ Bucket: bucket(), Key: prefixOf(w) + f.path })); if (Number(h.ContentLength) !== f.size) bad.push(f.path); }
        catch (_) { bad.push(f.path); }
      }
      const upd = await prisma.modelWeights.update({ where: { id: w.id }, data: bad.length ? { status: 'failed', lastError: `Upload incomplete: ${bad.slice(0, 5).join(', ')}${bad.length > 5 ? '…' : ''}` } : { status: 'ready', completedAt: new Date(), lastError: null } });
      await logActivity(req, 'model_weights.' + upd.status, w.id, { org_id: req.params.orgId, bytes: w.totalBytes });
      res.status(bad.length ? 409 : 200).json(toWeights(upd));
    } catch (e) { fail(res, e); }
  });
  app.delete('/api/organizations/:orgId/model-weights/:id', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!admin(req, res)) return;
    try {
      const w = await loadWeights(req, res); if (!w) return;
      const inUse = await prisma.modelEndpoint.count({ where: { weightsId: w.id } });
      if (inUse) return res.status(409).json({ error: 'An endpoint still uses this model. Delete that endpoint first.' });
      if (isS3Configured()) {
        const c = getS3Client(), { ListObjectsV2Command, DeleteObjectsCommand } = S3(); let token;
        do {
          const l = await c.send(new ListObjectsV2Command({ Bucket: bucket(), Prefix: prefixOf(w), ContinuationToken: token }));
          if (l.Contents && l.Contents.length) await c.send(new DeleteObjectsCommand({ Bucket: bucket(), Delete: { Objects: l.Contents.map(o => ({ Key: o.Key })) } }));
          token = l.IsTruncated ? l.NextContinuationToken : undefined;
        } while (token);
      }
      await prisma.modelWeights.delete({ where: { id: w.id } });
      res.json({ deleted: w.id });
    } catch (e) { fail(res, e); }
  });

  // Called when an endpoint starts: writes a manifest of short-lived download links and returns the link to it.
  async function weightsManifestUrl(w) {
    const c = getS3Client(), { GetObjectCommand, PutObjectCommand } = S3(), ttl = 6 * 3600;
    const files = [];
    for (const f of w.files) files.push({ path: f.path, size: f.size, url: await presign(c, new GetObjectCommand({ Bucket: bucket(), Key: prefixOf(w) + f.path }), { expiresIn: ttl }) });
    const key = prefixOf(w) + '.start-manifest.json';
    await c.send(new PutObjectCommand({ Bucket: bucket(), Key: key, Body: JSON.stringify({ files }), ContentType: 'application/json' }));
    return presign(c, new GetObjectCommand({ Bucket: bucket(), Key: key }), { expiresIn: ttl });
  }
  return { getOrgHfToken, weightsManifestUrl };
};
module.exports.checkFiles = checkFiles;
module.exports.encryptSecret = encryptSecret;
module.exports.decryptSecret = decryptSecret;
module.exports.WEIGHTS_START_SCRIPT = WEIGHTS_START_SCRIPT;
module.exports.PART_SIZE = PART_SIZE;
