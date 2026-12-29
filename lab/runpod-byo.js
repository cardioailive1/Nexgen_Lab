'use strict';
// Bring your own RunPod account for the Workbench.
//
// Training GPUs and dedicated endpoints are created in the customer's own RunPod account, so RunPod bills the customer
// directly and NexGen does not front the cost, add a markup, or draw GPU time from the organization's credit balance.
// The customer pastes a RunPod API key in the Workbench; it is checked against RunPod, encrypted at rest (AES-256-GCM,
// SECRETS_ENCRYPTION_KEY, the same as the Hugging Face token) and never returned by the API (only its last four characters).
//
// Pods that were created earlier on NexGen's own RunPod account keep working and are still billed from credit (job.byoRunpod
// and endpoint.byoRunpod are false for them). Every new pod is created with the customer's key.

const RUNPOD_GRAPHQL = 'https://api.runpod.io/graphql';
const KEY_RE = /^[A-Za-z0-9_-]{20,200}$/;

class RunpodKeyError extends Error { constructor(m, status = 409, code = 'runpod_not_connected') { super(m); this.status = status; this.code = code; } }

// Asks RunPod who the key belongs to. 'invalid' = RunPod said no. 'unknown' = could not tell (RunPod unreachable or an unexpected reply).
async function verifyKey(key, fetchImpl = fetch) {
  try {
    const r = await fetchImpl(`${RUNPOD_GRAPHQL}?api_key=${encodeURIComponent(key)}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'query { myself { id email } }' }), signal: AbortSignal.timeout(10000),
    });
    if (r.status === 401 || r.status === 403) return { status: 'invalid' };
    const j = await r.json().catch(() => null);
    const errs = j && Array.isArray(j.errors) ? j.errors.map(e => String(e && e.message)).join(' ') : '';
    if (/unauthori[sz]ed|invalid.*(api|key)|api key|forbidden|not authenticated/i.test(errs)) return { status: 'invalid' };
    const me = j && j.data && j.data.myself;
    if (me && me.id) return { status: 'ok', account: me.email || null };
    return { status: 'unknown' };
  } catch (_) { return { status: 'unknown' }; }
}

function register(app, { prisma, authenticateCustomer, requireOrgMembership, roleAtLeast, logActivity, secrets, fetchImpl }) {
  const admin = (req, res) => roleAtLeast(req.orgMembership.role, 'admin') ? true : (res.status(403).json({ error: 'Only admins and owners can connect a RunPod account.' }), false);
  const fail = (res, e) => res.status(e.status || 500).json({ error: e.message, ...(e.code ? { code: e.code } : {}) });

  async function getKey(orgId) {
    const o = await prisma.organization.findUnique({ where: { id: orgId }, select: { runpodKeyEnc: true } });
    if (!o || !o.runpodKeyEnc) return null;
    try { return secrets.decryptSecret(o.runpodKeyEnc); } catch (_) { return null; }
  }
  // The key a pod must be managed with. byo=false means an older pod on NexGen's own account (undefined = use the server key).
  async function keyFor(orgId, byo = true) {
    if (!byo) return undefined;
    const k = await getKey(orgId);
    if (!k) throw new RunpodKeyError('Connect your RunPod account first (Workbench > Your RunPod account). GPUs run in your account, and RunPod bills you directly.');
    return k;
  }

  app.get('/api/organizations/:orgId/integrations/runpod', authenticateCustomer, requireOrgMembership, async (req, res) => {
    const o = await prisma.organization.findUnique({ where: { id: req.params.orgId }, select: { runpodKeyEnc: true, runpodKeyLast4: true, runpodAccount: true } });
    res.json({ connected: !!(o && o.runpodKeyEnc), last4: o && o.runpodKeyLast4 || null, account: o && o.runpodAccount || null, billed_by: 'runpod' });
  });

  app.put('/api/organizations/:orgId/integrations/runpod', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!admin(req, res)) return;
    try {
      const key = String(req.body.api_key || '').trim();
      if (!KEY_RE.test(key)) return res.status(400).json({ error: 'That does not look like a RunPod API key. Create one in RunPod under Settings > API Keys.' });
      const v = await verifyKey(key, fetchImpl);
      if (v.status === 'invalid') return res.status(400).json({ error: 'RunPod rejected that key. Check that it is correct and has not been deleted.' });
      await prisma.organization.update({ where: { id: req.params.orgId }, data: { runpodKeyEnc: secrets.encryptSecret(key), runpodKeyLast4: key.slice(-4), runpodAccount: v.account || null } });
      if (logActivity) await logActivity(req, 'integration.runpod_connected', req.params.orgId, { org_id: req.params.orgId });
      res.json({ connected: true, last4: key.slice(-4), account: v.account || null, verified: v.status === 'ok' });
    } catch (e) { fail(res, e); }
  });

  app.delete('/api/organizations/:orgId/integrations/runpod', authenticateCustomer, requireOrgMembership, async (req, res) => {
    if (!admin(req, res)) return;
    try {
      // Without the key NexGen could no longer stop a running GPU, which would leave it running on the customer's bill.
      const [jobs, eps] = await Promise.all([
        prisma.customerTrainingJob.count({ where: { organizationId: req.params.orgId, byoRunpod: true, runpodPodId: { not: null }, gpuTerminatedAt: null } }),
        prisma.modelEndpoint.count({ where: { organizationId: req.params.orgId, byoRunpod: true, runpodPodId: { not: null } } }),
      ]);
      if (jobs + eps > 0) return res.status(409).json({ error: `Stop the ${jobs + eps} GPU${jobs + eps === 1 ? '' : 's'} running in your RunPod account first (training jobs and endpoints). Disconnecting now would leave them running and billing you.` });
      await prisma.organization.update({ where: { id: req.params.orgId }, data: { runpodKeyEnc: null, runpodKeyLast4: null, runpodAccount: null } });
      if (logActivity) await logActivity(req, 'integration.runpod_disconnected', req.params.orgId, { org_id: req.params.orgId });
      res.json({ connected: false });
    } catch (e) { fail(res, e); }
  });

  return { getKey, keyFor, RunpodKeyError };
}

module.exports = { register, verifyKey, RunpodKeyError, KEY_RE };
