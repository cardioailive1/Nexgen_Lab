// schema-heal: adds the columns the code needs when the build's prisma db push was skipped. Only ever adds.
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { ensureColumns, STATEMENTS } = require('../schema-heal');
const schema = fs.readFileSync(path.join(__dirname, '..', 'schema.prisma'), 'utf8');

for (const s of STATEMENTS) assert.ok(/^(ALTER TABLE "\w+" ADD COLUMN IF NOT EXISTS|CREATE UNIQUE INDEX IF NOT EXISTS)/.test(s), `only adds: ${s}`);
assert.ok(!STATEMENTS.some((s) => /\b(DROP|DELETE|TRUNCATE|RENAME|ALTER COLUMN)\b/i.test(s)), 'never drops or changes');
// every column it adds is one schema.prisma declares
for (const s of STATEMENTS.filter((x) => x.startsWith('ALTER'))) {
  const col = s.match(/ADD COLUMN IF NOT EXISTS "(\w+)"/)[1];
  assert.ok(schema.includes(`@map("${col}")`), `${col} is in schema.prisma`);
}
for (const col of ['stripe_customer_id', 'stripe_subscription_id', 'plan_renews_at', 'plan_cancel_at_period_end', 'trial_started_at']) assert.ok(STATEMENTS.some((s) => s.includes(`"${col}"`)), `checks ${col}`);

(async () => {
  const ran = [];
  const fake = { $executeRawUnsafe: async (sql) => { ran.push(sql); if (sql.includes('model_endpoints')) throw new Error('relation "model_endpoints" does not exist'); } };
  const quiet = { warn() {}, log() {} };
  const r = await ensureColumns(fake, quiet);
  assert.strictEqual(ran.length, STATEMENTS.length, 'one failing statement does not stop the rest');
  assert.strictEqual(r.failed.length, 1); assert.strictEqual(r.ok, STATEMENTS.length - 1);
  assert.ok(require('../package.json').scripts.postinstall === 'prisma generate', 'the database client is generated on every install');
  console.log('schema-heal: all checks passed');
})().catch((e) => { console.error(e); process.exit(1); });
