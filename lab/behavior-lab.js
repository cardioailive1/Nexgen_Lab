'use strict';
// NexGen Behavior Lab: define how each mode behaves (system prompt), collect examples that teach it,
// preprocess them into a clean training set, and hand that set to the normal training-job flow.
// Registered from server.js:  require('./behavior-lab')(app, deps)

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const multer = require('multer');
const bp = require('./behavior-pipeline');

const TRAIN_TIERS = {
  flash: { base: 'Qwen/Qwen3.5-9B-Instruct', gpu: '1x 48GB GPU', loraR: 16, lr: 0.0002 },
  pro:   { base: 'Qwen/Qwen3.8-27B', gpu: '1x 80GB GPU', loraR: 32, lr: 0.0001 },
};   // Ultra is multimodal and trains from the Ultra Data tab, so it is not offered here.
const KEY_RE = /^[a-z][a-z0-9_]{1,31}$/;
const MAX_IMPORT_BYTES = 25 * 1024 * 1024;
const MAX_IMPORT_ROWS = 20000;

module.exports = function registerBehaviorLab(app, deps) {
  const { prisma, authenticate, authorize, storeGeneratedFile, GENERATED_DIR, buildDatasetExportUrl, isS3Configured, getS3PresignedGetUrl } = deps;
  const read = [authenticate, authorize('jobs:read')], write = [authenticate, authorize('jobs:write')];
  const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: MAX_IMPORT_BYTES } });
  const wrap = fn => async (req, res) => { try { await fn(req, res); } catch (e) { console.error('behavior-lab:', e); res.status(500).json({ error: e.message }); } };

  async function ensureSeeds() {
    if (await prisma.behaviorProfile.count() > 0) return;
    for (const p of bp.SEED_PROFILES) await prisma.behaviorProfile.create({ data: p }).catch(() => {});
  }
  const publicProfile = (p, counts) => ({ key: p.key, name: p.name, description: p.description, system_prompt: p.systemPrompt, requires_expert: p.requiresExpert, enabled: p.enabled, target_examples: p.targetExamples, counts: counts || {} });
  const publicExample = e => ({ id: e.id, profile_key: e.profileKey, messages: e.messages, source: e.source, qc_status: e.qcStatus, qc_flags: e.qcFlags || [], review_status: e.reviewStatus, created_at: e.createdAt });
  const publicDataset = d => ({ id: d.id, name: d.name, behaviors: d.profileKeys, options: d.options, stats: d.stats, job_id: d.jobId, created_at: d.createdAt });

  // Inserts one example after hard checks. Exact duplicates in the same behavior are skipped, not stored twice.
  async function addExample(profileKey, messages, meta) {
    const { flags, status } = bp.validate(messages);
    const contentHash = bp.hashMessages(messages);
    const dup = await prisma.behaviorExample.findFirst({ where: { profileKey, contentHash }, select: { id: true } });
    if (dup) return { duplicate: true };
    const row = await prisma.behaviorExample.create({ data: {
      profileKey, messages, contentHash, source: meta.source || 'manual', sourceRef: meta.sourceRef || null,
      qcStatus: status, qcFlags: flags, createdById: meta.userId || null,
    } });
    return { example: row, status };
  }

  // ── Behaviors ───────────────────────────────────────────────────────────────
  app.get('/api/behavior/overview', ...read, wrap(async (req, res) => {
    await ensureSeeds();
    const [profiles, groups, datasets] = await Promise.all([
      prisma.behaviorProfile.findMany({ orderBy: { createdAt: 'asc' } }),
      prisma.behaviorExample.groupBy({ by: ['profileKey', 'reviewStatus'], _count: { _all: true } }),
      prisma.behaviorDataset.findMany({ orderBy: { createdAt: 'desc' }, take: 20 }),
    ]);
    const counts = {};
    groups.forEach(g => { (counts[g.profileKey] = counts[g.profileKey] || { pending: 0, approved: 0, rejected: 0 })[g.reviewStatus] = g._count._all; });
    res.json({
      behaviors: profiles.map(p => publicProfile(p, counts[p.key])),
      datasets: datasets.map(publicDataset),
      tiers: Object.fromEntries(Object.entries(TRAIN_TIERS).map(([k, v]) => [k, { base_model: v.base, gpu: v.gpu, lora_r: v.loraR, lr: v.lr }])),
      defaults: bp.DEFAULTS,
    });
  }));

  app.post('/api/behavior/profiles', ...write, wrap(async (req, res) => {
    const b = req.body || {};
    if (!KEY_RE.test(b.key || '')) return res.status(400).json({ error: 'Key must be 2-32 characters: lowercase letters, digits and underscores, starting with a letter.' });
    if (!String(b.name || '').trim() || !String(b.system_prompt || '').trim()) return res.status(400).json({ error: 'Name and system prompt are required.' });
    if (await prisma.behaviorProfile.findUnique({ where: { key: b.key } })) return res.status(409).json({ error: 'A behavior with that key already exists.' });
    const p = await prisma.behaviorProfile.create({ data: { key: b.key, name: String(b.name).slice(0, 80), description: String(b.description || '').slice(0, 500), systemPrompt: String(b.system_prompt).slice(0, 4000), requiresExpert: !!b.requires_expert, targetExamples: Math.max(10, Math.min(100000, +b.target_examples || 300)) } });
    res.status(201).json(publicProfile(p));
  }));

  app.put('/api/behavior/profiles/:key', ...write, wrap(async (req, res) => {
    const b = req.body || {}, data = {};
    if (b.name != null) data.name = String(b.name).slice(0, 80);
    if (b.description != null) data.description = String(b.description).slice(0, 500);
    if (b.system_prompt != null) { if (!String(b.system_prompt).trim()) return res.status(400).json({ error: 'System prompt cannot be empty.' }); data.systemPrompt = String(b.system_prompt).slice(0, 4000); }
    if (b.enabled != null) data.enabled = !!b.enabled;
    if (b.requires_expert != null) data.requiresExpert = !!b.requires_expert;
    if (b.target_examples != null) data.targetExamples = Math.max(10, Math.min(100000, +b.target_examples || 300));
    const p = await prisma.behaviorProfile.update({ where: { key: req.params.key }, data }).catch(e => e.code === 'P2025' ? null : Promise.reject(e));
    if (!p) return res.status(404).json({ error: 'Behavior not found.' });
    res.json(publicProfile(p));
  }));

  app.delete('/api/behavior/profiles/:key', ...write, wrap(async (req, res) => {
    const n = await prisma.behaviorExample.count({ where: { profileKey: req.params.key } });
    if (n > 0) return res.status(409).json({ error: 'This behavior still has ' + n + ' example(s). Delete them first, or disable the behavior instead.' });
    await prisma.behaviorProfile.delete({ where: { key: req.params.key } }).catch(() => {});
    res.json({ ok: true });
  }));

  // ── Collect ─────────────────────────────────────────────────────────────────
  const profileOr404 = async (key, res) => { const p = await prisma.behaviorProfile.findUnique({ where: { key: String(key || '') } }); if (!p) res.status(404).json({ error: 'Behavior not found.' }); return p; };

  app.get('/api/behavior/examples', ...read, wrap(async (req, res) => {
    const where = {};
    if (req.query.profile) where.profileKey = String(req.query.profile);
    if (['pending', 'approved', 'rejected'].includes(req.query.review)) where.reviewStatus = req.query.review;
    if (['passed', 'review', 'failed'].includes(req.query.qc)) where.qcStatus = req.query.qc;
    const page = Math.max(0, +req.query.page || 0), size = 20;
    const [rows, total] = await Promise.all([prisma.behaviorExample.findMany({ where, orderBy: { createdAt: 'desc' }, skip: page * size, take: size }), prisma.behaviorExample.count({ where })]);
    res.json({ items: rows.map(publicExample), total, page, page_size: size });
  }));

  app.post('/api/behavior/examples', ...write, wrap(async (req, res) => {
    const p = await profileOr404(req.body.profile_key, res); if (!p) return;
    const messages = bp.toMessages(req.body);
    if (!messages) return res.status(400).json({ error: 'Send prompt and response, or a messages array.' });
    const r = await addExample(p.key, messages, { source: 'manual', userId: req.user && req.user.id });
    if (r.duplicate) return res.status(409).json({ error: 'This exact example already exists in this behavior.' });
    res.status(201).json(publicExample(r.example));
  }));

  // Bulk import: .jsonl / .json (array) / .csv (columns prompt,response). Rows that fail the hard checks are counted, not stored.
  app.post('/api/behavior/import', ...write, upload.single('file'), wrap(async (req, res) => {
    const p = await profileOr404(req.body.profile_key, res); if (!p) return;
    if (!req.file) return res.status(400).json({ error: 'Attach a .jsonl, .json or .csv file.' });
    const name = (req.file.originalname || '').toLowerCase(), text = req.file.buffer.toString('utf8').replace(/^\uFEFF/, '');
    let rows = [];
    try {
      if (name.endsWith('.json')) { const j = JSON.parse(text); rows = Array.isArray(j) ? j : (Array.isArray(j.data) ? j.data : []); }
      else if (name.endsWith('.csv')) rows = parseCsv(text);
      else rows = text.split(/\r?\n/).filter(l => l.trim()).map(l => JSON.parse(l));
    } catch (e) { return res.status(400).json({ error: 'Could not read the file: ' + e.message }); }
    if (rows.length > MAX_IMPORT_ROWS) return res.status(400).json({ error: 'At most ' + MAX_IMPORT_ROWS + ' rows per import.' });
    const out = { rows: rows.length, added: 0, duplicates: 0, unreadable: 0, failed_checks: 0 };
    for (const row of rows) {
      const messages = bp.toMessages(row);
      if (!messages) { out.unreadable++; continue; }
      const r = await addExample(p.key, messages, { source: 'import', sourceRef: req.file.originalname, userId: req.user && req.user.id });
      if (r.duplicate) out.duplicates++; else { out.added++; if (r.status === 'failed') out.failed_checks++; }
    }
    res.json(out);
  }));

  // Pull examples from the existing Data Collection tab (approved text records) into a behavior.
  app.get('/api/behavior/record-domains', ...read, wrap(async (req, res) => {
    const g = await prisma.record.groupBy({ by: ['domain'], where: { reviewStatus: 'approved' }, _count: { _all: true } });
    res.json(g.map(x => ({ domain: x.domain, count: x._count._all })));
  }));
  app.post('/api/behavior/import-records', ...write, wrap(async (req, res) => {
    const p = await profileOr404(req.body.profile_key, res); if (!p) return;
    const domain = String(req.body.domain || ''); if (!domain) return res.status(400).json({ error: 'Choose a Data Collection domain.' });
    const recs = await prisma.record.findMany({ where: { domain, reviewStatus: 'approved' }, take: MAX_IMPORT_ROWS });
    const out = { rows: recs.length, added: 0, duplicates: 0, unreadable: 0, failed_checks: 0 };
    for (const rec of recs) {
      const messages = bp.toMessages({ messages: rec.messages });
      if (!messages) { out.unreadable++; continue; }
      const r = await addExample(p.key, messages, { source: 'record', sourceRef: rec.id, userId: req.user && req.user.id });
      if (r.duplicate) out.duplicates++; else { out.added++; if (r.status === 'failed') out.failed_checks++; }
    }
    res.json(out);
  }));

  app.patch('/api/behavior/examples/:id', ...write, wrap(async (req, res) => {
    const ex = await prisma.behaviorExample.findUnique({ where: { id: req.params.id } });
    if (!ex) return res.status(404).json({ error: 'Example not found.' });
    const data = {};
    if (req.body.messages) {
      const messages = bp.toMessages({ messages: req.body.messages });
      const { flags, status } = bp.validate(messages);
      Object.assign(data, { messages, contentHash: bp.hashMessages(messages), qcStatus: status, qcFlags: flags, reviewStatus: 'pending' });
    }
    if (['pending', 'approved', 'rejected'].includes(req.body.review_status)) {
      if (req.body.review_status === 'approved' && (data.qcStatus || ex.qcStatus) === 'failed') return res.status(400).json({ error: 'This example fails the hard checks. Fix it before approving.' });
      data.reviewStatus = req.body.review_status;
    }
    res.json(publicExample(await prisma.behaviorExample.update({ where: { id: ex.id }, data })));
  }));

  app.delete('/api/behavior/examples/:id', ...write, wrap(async (req, res) => {
    await prisma.behaviorExample.delete({ where: { id: req.params.id } }).catch(() => {});
    res.json({ ok: true });
  }));

  // Approve every example that passed the checks. Disabled for expert-review behaviors (clinical): a person signs those off one by one.
  app.post('/api/behavior/approve-passed', ...write, wrap(async (req, res) => {
    const p = await profileOr404(req.body.profile_key, res); if (!p) return;
    if (p.requiresExpert) return res.status(403).json({ error: '"' + p.name + '" needs expert sign-off, so examples must be approved one at a time after review.' });
    const r = await prisma.behaviorExample.updateMany({ where: { profileKey: p.key, qcStatus: 'passed', reviewStatus: 'pending' }, data: { reviewStatus: 'approved' } });
    res.json({ approved: r.count });
  }));

  // ── Preprocess ──────────────────────────────────────────────────────────────
  async function runPreprocess(body) {
    const keys = Array.isArray(body.behaviors) && body.behaviors.length ? body.behaviors.map(String) : null;
    const profs = await prisma.behaviorProfile.findMany({ where: { enabled: true, ...(keys ? { key: { in: keys } } : {}) } });
    if (!profs.length) throw Object.assign(new Error('No enabled behaviors selected.'), { status: 400 });
    const rows = await prisma.behaviorExample.findMany({ where: { profileKey: { in: profs.map(p => p.key) }, reviewStatus: 'approved' }, orderBy: { createdAt: 'asc' } });
    if (!rows.length) throw Object.assign(new Error('No approved examples in the selected behaviors. Approve examples in Collect first.'), { status: 400 });
    const o = body.options || {}, opt = {};
    if (o.min_chars != null) opt.minChars = Math.max(1, Math.min(2000, +o.min_chars || bp.DEFAULTS.minChars));
    if (o.max_chars != null) opt.maxChars = Math.max(200, Math.min(100000, +o.max_chars || bp.DEFAULTS.maxChars));
    ['dedupe', 'scrub_pii', 'drop_secrets', 'include_system'].forEach(k => { if (o[k] != null) opt[k.replace(/_(\w)/g, (_, c) => c.toUpperCase())] = !!o[k]; });
    if (o.val_fraction != null) opt.valFraction = Math.max(0, Math.min(0.3, +o.val_fraction || 0));
    if (o.seed != null) opt.seed = String(o.seed).slice(0, 40);
    const map = Object.fromEntries(profs.map(p => [p.key, { systemPrompt: p.systemPrompt }]));
    const result = bp.preprocess(rows.map(r => ({ id: r.id, profileKey: r.profileKey, messages: r.messages })), map, opt);
    return { result, profs, opt: { ...bp.DEFAULTS, ...opt } };
  }
  const fail = (res, e) => e.status ? res.status(e.status).json({ error: e.message }) : Promise.reject(e);

  app.post('/api/behavior/preprocess', ...read, wrap(async (req, res) => {
    let r; try { r = await runPreprocess(req.body || {}); } catch (e) { return fail(res, e); }
    const sample = r.result.train.slice(0, 3);
    res.json({ stats: r.result.stats, options: r.opt, sample, plan: bp.plan(r.result.stats, { epochs: +req.body.epochs || 3 }) });
  }));

  app.post('/api/behavior/datasets', ...write, wrap(async (req, res) => {
    let r; try { r = await runPreprocess(req.body || {}); } catch (e) { return fail(res, e); }
    if (!r.result.train.length) return res.status(400).json({ error: 'Nothing survived preprocessing.' });
    const id = crypto.randomBytes(6).toString('hex');
    const write = async (rows, tag) => {
      const filename = `nexgen-behavior-${id}-${tag}.jsonl`, localPath = path.join(GENERATED_DIR, filename);
      fs.mkdirSync(GENERATED_DIR, { recursive: true });
      fs.writeFileSync(localPath, bp.toJsonl(rows));
      return storeGeneratedFile(localPath, filename);
    };
    const train = await write(r.result.train, 'train');
    const ev = r.result.eval.length ? await write(r.result.eval, 'eval') : null;
    const d = await prisma.behaviorDataset.create({ data: {
      name: String(req.body.name || '').trim().slice(0, 80) || ('Dataset ' + new Date().toISOString().slice(0, 16).replace('T', ' ')),
      profileKeys: r.profs.map(p => p.key), options: r.opt, stats: r.result.stats,
      trainKey: train.storageKey, evalKey: ev ? ev.storageKey : null, persistent: train.persistent,
    } });
    res.status(201).json(publicDataset(d));
  }));

  async function sendStored(res, key, persistent, filename) {
    res.setHeader('Content-Type', 'application/x-ndjson');
    res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
    if (persistent && isS3Configured()) return res.redirect(await getS3PresignedGetUrl(key, 300));
    const p = path.join(GENERATED_DIR, path.basename(key));
    if (!fs.existsSync(p)) return res.status(410).json({ error: 'This file is no longer on local storage. Configure S3 for durable datasets, or rebuild the dataset.' });
    fs.createReadStream(p).pipe(res);
  }
  app.get('/api/behavior/datasets/:id/download/:part', ...read, wrap(async (req, res) => {
    const d = await prisma.behaviorDataset.findUnique({ where: { id: req.params.id } });
    if (!d) return res.status(404).json({ error: 'Dataset not found.' });
    const part = req.params.part === 'eval' ? 'eval' : 'train', key = part === 'eval' ? d.evalKey : d.trainKey;
    if (!key) return res.status(404).json({ error: 'This dataset has no ' + part + ' file.' });
    await sendStored(res, key, d.persistent, `nexgen-behavior-${d.id}-${part}.jsonl`);
  }));

  app.delete('/api/behavior/datasets/:id', ...write, wrap(async (req, res) => {
    const d = await prisma.behaviorDataset.findUnique({ where: { id: req.params.id } });
    if (d && d.jobId) return res.status(409).json({ error: 'A training job uses this dataset. Cancel or delete that job first.' });
    await prisma.behaviorDataset.delete({ where: { id: req.params.id } }).catch(() => {});
    res.json({ ok: true });
  }));

  // ── Train: turns a dataset into a normal Job (token download + GPU provisioning in Training Jobs). ──
  app.post('/api/behavior/datasets/:id/train', ...write, wrap(async (req, res) => {
    const d = await prisma.behaviorDataset.findUnique({ where: { id: req.params.id } });
    if (!d) return res.status(404).json({ error: 'Dataset not found.' });
    if (d.jobId && await prisma.job.findUnique({ where: { id: d.jobId } })) return res.status(409).json({ error: 'A training job already exists for this dataset. Build a new dataset to train again.' });
    const tier = String(req.body.tier || '');
    const t = TRAIN_TIERS[tier];
    if (!t) return res.status(400).json({ error: tier === 'ultra' ? 'Ultra is multimodal. Train it from the Ultra Data tab.' : 'Choose flash or pro.' });
    const epochs = Math.max(1, Math.min(10, parseInt(req.body.epochs) || 3));
    const loraR = Math.max(4, Math.min(256, parseInt(req.body.lora_r) || t.loraR));
    const lr = Math.max(1e-6, Math.min(1e-3, +req.body.lr || t.lr));
    const seqLen = Math.max(512, Math.min(16384, parseInt(req.body.seq_len) || 4096));
    const token = crypto.randomBytes(24).toString('hex');
    const job = await prisma.job.create({ data: {
      tier, baseModel: String(req.body.base_model || t.base), recordCount: d.stats.train, epochs, seqLen, loraR, lr, status: 'queued',
      datasetToken: token, datasetStorageKey: d.trainKey, datasetPersistent: d.persistent,
      datasetTokenExpiresAt: new Date(Date.now() + 90 * 24 * 3600 * 1000), datasetFormat: 'jsonl',
      domainsIncluded: ['behavior:' + d.id, ...d.profileKeys],
    } });
    await prisma.behaviorDataset.update({ where: { id: d.id }, data: { jobId: job.id } });
    res.status(201).json({ job_id: job.id, tier, base_model: job.baseModel, epochs, lora_r: loraR, lr, dataset_export_url: buildDatasetExportUrl(token), plan: bp.plan(d.stats, { epochs }), next: 'Open Training Jobs to pick a GPU and start the run.' });
  }));
};

// Minimal RFC-4180 CSV reader (quoted fields, doubled quotes, newlines inside quotes). First row is the header.
function parseCsv(text) {
  const rows = []; let row = [], cur = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
    else if (c === '"') q = true;
    else if (c === ',') { row.push(cur); cur = ''; }
    else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; row.push(cur); cur = ''; if (row.some(x => x !== '')) rows.push(row); row = []; }
    else cur += c;
  }
  row.push(cur); if (row.some(x => x !== '')) rows.push(row);
  if (rows.length < 2) return [];
  const head = rows[0].map(h => h.trim().toLowerCase());
  return rows.slice(1).map(r => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}
module.exports.parseCsv = parseCsv;
