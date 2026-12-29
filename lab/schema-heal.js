'use strict';
// Adds database columns the code needs, if the build's `prisma db push` did not get to run. On Render a failed step earlier in the
// build command (a read-only global npm install) skipped db push, so new columns were missing and Stripe checkout failed with 500.
// Only ADD ... IF NOT EXISTS: nothing is ever dropped or changed, and running it again does nothing. Types match schema.prisma.
const STATEMENTS = [
  // Stripe plans (#170) and the optional trial (#175) on organizations
  'ALTER TABLE "organizations" ADD COLUMN IF NOT EXISTS "stripe_customer_id" TEXT',
  'CREATE UNIQUE INDEX IF NOT EXISTS "organizations_stripe_customer_id_key" ON "organizations"("stripe_customer_id")',
  'ALTER TABLE "organizations" ADD COLUMN IF NOT EXISTS "stripe_subscription_id" TEXT',
  'ALTER TABLE "organizations" ADD COLUMN IF NOT EXISTS "plan_renews_at" TIMESTAMP(3)',
  'ALTER TABLE "organizations" ADD COLUMN IF NOT EXISTS "plan_cancel_at_period_end" BOOLEAN NOT NULL DEFAULT false',
  'ALTER TABLE "organizations" ADD COLUMN IF NOT EXISTS "trial_started_at" TIMESTAMP(3)',
  // The organization's own RunPod account (#169)
  'ALTER TABLE "organizations" ADD COLUMN IF NOT EXISTS "runpod_key_enc" TEXT',
  'ALTER TABLE "organizations" ADD COLUMN IF NOT EXISTS "runpod_key_last4" TEXT',
  'ALTER TABLE "organizations" ADD COLUMN IF NOT EXISTS "runpod_account" TEXT',
  'ALTER TABLE "customer_training_jobs" ADD COLUMN IF NOT EXISTS "byo_runpod" BOOLEAN NOT NULL DEFAULT false',
  'ALTER TABLE "model_endpoints" ADD COLUMN IF NOT EXISTS "byo_runpod" BOOLEAN NOT NULL DEFAULT false',
];

/** Runs each statement on its own, so one that cannot run (for example a table that does not exist yet) does not stop the rest. */
async function ensureColumns(prisma, log = console) {
  let ok = 0; const failed = [];
  for (const sql of STATEMENTS) {
    try { await prisma.$executeRawUnsafe(sql); ok++; }
    catch (e) { failed.push(sql); log.warn('[schema-heal] could not run:', sql, '-', String(e && e.message || e).split('\n')[0]); }
  }
  log.log(`[schema-heal] ${ok}/${STATEMENTS.length} column checks done${failed.length ? `, ${failed.length} failed` : ''}`);
  return { ok, failed };
}

module.exports = { ensureColumns, STATEMENTS };
