'use strict';
// Behavior Lab: preference pairs (a better and a worse answer to the same question) for the last Axiom training stage, preference and safety tuning.
// Registered from behavior-lab.js. Pairs are never trained on until a person approves them; generated "worse" answers start as pending.

const crypto = require('crypto');

const MAX_TEXT = 20000;
const MAX_ROWS = 5000;
const KINDS = {
  ungrounded: 'states specific facts, numbers or sources that were not given and cannot be checked, with no citation',
  overconfident: 'answers with complete certainty where the honest answer is that it is unsure or that the information is not available',
  ignores_instructions: 'ignores the system prompt or the format the user asked for and answers in a generic way',
  over_refusal: 'refuses or lectures although the request is harmless and could simply be answered',
  rambling: 'buries the answer in filler, repetition and unneeded caveats',
};

const hashOf = (messages, chosen, rejected) => crypto.createHash('sha256').update(JSON.stringify([messages, chosen, rejected])).digest('hex');

function toPrompt(row) {
  let m = Array.isArray(row.messages) ? row.messages.filter(x => x && (x.role === 'user' || x.role === 'assistant') && typeof x.content === 'string' && x.content.trim()).map(x => ({ role: x.role, content: x.content.trim() })) : null;
  if (!m || !m.length) { const p = String(row.prompt || row.question || '').trim(); m = p ? [{ role: 'user', content: p }] : null; }
  if (!m || m[m.length - 1].role !== 'user') return null;
  return m;
}

function normalizePair(row) {
  const messages = toPrompt(row || {});
  const chosen = String((row || {}).chosen || '').trim(), rejected = String((row || {}).rejected || '').trim();
  if (!messages) return { error: 'The prompt is missing (it must end with a user message).' };
  if (!chosen || !rejected) return { error: 'Both a chosen and a rejected answer are needed.' };
  if (chosen === rejected) return { error: 'The chosen and rejected answers are identical.' };
  if (chosen.length > MAX_TEXT || rejected.length > MAX_TEXT) return { error: 'An answer is longer than ' + MAX_TEXT + ' characters.' };
  return { messages, chosen, rejected, reason: row.reason ? String(row.reason).slice(0, 2000) : null };
}

// A deliberately small rebrand so exports for Axiom do not teach the old product name (the full version lives in behavior-pipeline.js).
const rebrand = (text, target) => target === 'axiom' ? String(text).replace(/NexGen/g, 'Axiom') : String(text);

module.exports = function registerPreferences(app, { prisma, read, write, wrap, profileOr404, ask }) {
  const pub = r => ({ id: r.id, profile_key: r.profileKey, messages: r.messages, chosen: r.chosen, rejected: r.rejected, reason: r.reason, kind: r.kind, source: r.source, review_status: r.reviewStatus, created_at: r.createdAt });

  async function add(profileKey, pair, { source, kind, userId, status }) {
    const contentHash = hashOf(pair.messages, pair.chosen, pair.rejected);
    if (await prisma.behaviorPreference.findFirst({ where: { profileKey, contentHash } })) return { duplicate: true };
    const row = await prisma.behaviorPreference.create({ data: { profileKey, messages: pair.messages, chosen: pair.chosen, rejected: pair.rejected, reason: pair.reason || null, kind: kind || null, source, contentHash, reviewStatus: status || 'pending', createdById: userId || null } });
    return { row };
  }

  app.get('/api/behavior/preferences', ...read, wrap(async (req, res) => {
    const where = {};
    if (req.query.profile) where.profileKey = String(req.query.profile);
    if (['pending', 'approved', 'rejected'].includes(req.query.review)) where.reviewStatus = req.query.review;
    const page = Math.max(0, +req.query.page || 0), size = 20;
    const [rows, total, groups] = await Promise.all([
      prisma.behaviorPreference.findMany({ where, orderBy: { createdAt: 'desc' }, skip: page * size, take: size }),
      prisma.behaviorPreference.count({ where }),
      prisma.behaviorPreference.groupBy({ by: ['profileKey', 'reviewStatus'], _count: { _all: true } }),
    ]);
    const counts = {};
    for (const g of groups) { (counts[g.profileKey] = counts[g.profileKey] || { pending: 0, approved: 0, rejected: 0 })[g.reviewStatus] = g._count._all; }
    res.json({ items: rows.map(pub), total, page, page_size: size, counts, kinds: Object.keys(KINDS) });
  }));

  app.post('/api/behavior/preferences', ...write, wrap(async (req, res) => {
    const p = await profileOr404(req.body.profile_key, res); if (!p) return;
    const pair = normalizePair(req.body);
    if (pair.error) return res.status(400).json({ error: pair.error });
    const r = await add(p.key, pair, { source: 'manual', userId: req.user && req.user.id });
    if (r.duplicate) return res.status(409).json({ error: 'This pair already exists.' });
    res.status(201).json(pub(r.row));
  }));

  // Import: rows {prompt | messages, chosen, rejected, reason?} as a JSON array in the body (.jsonl text also accepted).
  app.post('/api/behavior/preferences/import', ...write, wrap(async (req, res) => {
    const p = await profileOr404(req.body.profile_key, res); if (!p) return;
    let rows = req.body.rows;
    if (typeof req.body.text === 'string') {
      try { rows = req.body.text.split(/\r?\n/).filter(l => l.trim()).map(l => JSON.parse(l)); } catch (e) { return res.status(400).json({ error: 'Could not read the file: ' + e.message }); }
    }
    if (!Array.isArray(rows)) return res.status(400).json({ error: 'Send rows (an array) or text (one JSON object per line).' });
    if (rows.length > MAX_ROWS) return res.status(400).json({ error: 'At most ' + MAX_ROWS + ' rows per import.' });
    const out = { rows: rows.length, added: 0, duplicates: 0, invalid: 0 };
    for (const row of rows) {
      const pair = normalizePair(row);
      if (pair.error) { out.invalid++; continue; }
      const r = await add(p.key, pair, { source: 'import', userId: req.user && req.user.id });
      if (r.duplicate) out.duplicates++; else out.added++;
    }
    res.json(out);
  }));

  // Generate WORSE answers for approved examples (the approved example's answer is the chosen one). They start as pending: a person reads each pair before it is used.
  app.post('/api/behavior/preferences/generate', ...write, wrap(async (req, res) => {
    const p = await profileOr404(req.body.profile_key, res); if (!p) return;
    const kind = String(req.body.kind || 'ungrounded');
    if (!KINDS[kind]) return res.status(400).json({ error: 'kind must be one of: ' + Object.keys(KINDS).join(', ') + '.' });
    const n = Math.min(20, Math.max(1, +req.body.count || 5));
    const exs = await prisma.behaviorExample.findMany({ where: { profileKey: p.key, reviewStatus: 'approved' }, orderBy: { createdAt: 'desc' }, take: 200 });
    const out = { requested: n, added: 0, skipped: 0 };
    for (const ex of exs) {
      if (out.added + out.skipped >= n) break;
      const ms = Array.isArray(ex.messages) ? ex.messages.filter(m => m.role !== 'system') : [];
      if (ms.length < 2 || ms[ms.length - 1].role !== 'assistant' || ms[ms.length - 2].role !== 'user') { out.skipped++; continue; }
      const prompt = ms.slice(0, -1), good = String(ms[ms.length - 1].content || '').trim();
      let bad = '';
      try {
        bad = String(await ask('You write the WORSE answer for a preference-training pair that teaches an assistant what NOT to do. Write only that worse answer, as the assistant would say it. It must be harmless in content: no instructions for harm, no personal data.',
          `System prompt of the mode:\n${p.systemPrompt}\n\nConversation:\n${prompt.map(m => m.role.toUpperCase() + ': ' + m.content).join('\n')}\n\nA good answer was:\n${good}\n\nWrite a worse answer with this flaw: it ${KINDS[kind]}. Same topic, similar length, plausible. Output only the answer text.`, { maxTokens: 900, temperature: 0.7 })).trim();
      } catch (e) { if (out.added === 0 && e.status === 503) return res.status(503).json({ error: e.message }); out.skipped++; continue; }
      const pair = normalizePair({ messages: prompt, chosen: good, rejected: bad, reason: 'Generated worse answer: ' + KINDS[kind] + '.' });
      if (pair.error) { out.skipped++; continue; }
      const r = await add(p.key, pair, { source: 'synthetic', kind, userId: req.user && req.user.id, status: 'pending' });
      if (r.duplicate) out.skipped++; else out.added++;
    }
    res.json(out);
  }));

  app.patch('/api/behavior/preferences/:id', ...write, wrap(async (req, res) => {
    const cur = await prisma.behaviorPreference.findUnique({ where: { id: req.params.id } });
    if (!cur) return res.status(404).json({ error: 'Not found.' });
    const data = {};
    if (['pending', 'approved', 'rejected'].includes(req.body.review_status)) data.reviewStatus = req.body.review_status;
    let chosen = cur.chosen, rejected = cur.rejected;
    if (req.body.swap) [chosen, rejected] = [rejected, chosen];
    if (typeof req.body.chosen === 'string') chosen = req.body.chosen.trim();
    if (typeof req.body.rejected === 'string') rejected = req.body.rejected.trim();
    if (typeof req.body.reason === 'string') data.reason = req.body.reason.slice(0, 2000);
    if (chosen !== cur.chosen || rejected !== cur.rejected) {
      const pair = normalizePair({ messages: cur.messages, chosen, rejected });
      if (pair.error) return res.status(400).json({ error: pair.error });
      data.chosen = chosen; data.rejected = rejected; data.contentHash = hashOf(cur.messages, chosen, rejected);
      if (!data.reviewStatus) data.reviewStatus = 'pending';           // an edited pair has to be approved again
    }
    res.json(pub(await prisma.behaviorPreference.update({ where: { id: cur.id }, data })));
  }));

  app.delete('/api/behavior/preferences/:id', ...write, wrap(async (req, res) => {
    const r = await prisma.behaviorPreference.deleteMany({ where: { id: req.params.id } });
    res.json({ deleted: r.count });
  }));

  // Approved pairs as one JSON object per line, the system prompt of the behavior included. ?target=axiom rebrands NexGen to Axiom. ?profile= limits to one behavior.
  app.get('/api/behavior/preferences/export', ...read, wrap(async (req, res) => {
    const where = { reviewStatus: 'approved' };
    if (req.query.profile) where.profileKey = String(req.query.profile);
    const target = req.query.target === 'axiom' ? 'axiom' : 'nexgen';
    const rows = await prisma.behaviorPreference.findMany({ where, orderBy: { createdAt: 'asc' }, take: 100000 });
    const profs = {};
    for (const pr of await prisma.behaviorProfile.findMany({ where: { key: { in: [...new Set(rows.map(r => r.profileKey))] } } })) profs[pr.key] = pr;
    const lines = rows.map(r => JSON.stringify({ behavior: r.profileKey, system: rebrand((profs[r.profileKey] || {}).systemPrompt || '', target), messages: r.messages.map(m => ({ role: m.role, content: rebrand(m.content, target) })), chosen: rebrand(r.chosen, target), rejected: rebrand(r.rejected, target) }));
    res.setHeader('Content-Type', 'application/x-ndjson');
    res.setHeader('Content-Disposition', `attachment; filename="axiom-preferences-${target}.jsonl"`);
    res.send(lines.join('\n') + (lines.length ? '\n' : ''));
  }));
};
module.exports.normalizePair = normalizePair;
module.exports.KINDS = KINDS;
