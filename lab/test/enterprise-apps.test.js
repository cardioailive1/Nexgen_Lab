// The product page's application list: every Console card, plus home products the Console lacks, no duplicates, no unverified claims.
const assert = require('assert'), fs = require('fs'), path = require('path');
const { buildApps, blurb } = require('../enterprise-apps');
const apps = buildApps(fs.readFileSync(path.join(__dirname, '../static/console.html'), 'utf8'), fs.readFileSync(path.join(__dirname, '../static/corverxis-home.html'), 'utf8'));
const names = apps.map(a => a.name);
for (const n of ['NexChat Enterprise', 'NexAgent Studio', 'NexCloud', 'NexGenLife', 'CliniqAI', 'NexGen Study', 'NexGenLegal', 'NexGen Finance']) assert(names.includes(n), 'Console app missing: ' + n);
for (const n of ['NexAgent', 'NexGen Chat', 'Ghana Digital Health', 'NexGen Social', 'MedCRM', 'NexGen Sense']) assert(names.includes(n), 'Home app missing: ' + n);
assert.strictEqual(new Set(names).size, names.length, 'no duplicates');
assert(!names.includes('NexGen Legal') && !names.includes('NexGen Life') && names.filter(n => /study/i.test(n)).length === 1, 'same product in both pages listed once');
assert(apps.every(a => a.name && a.tag && /^https?:/.test(a.url || 'https://x') ), 'fields');
assert(apps.filter(a => a.source === 'console').length >= 10 && apps.filter(a => a.source === 'home').length === 6);
assert(/reviewed by a qualified/.test(apps.find(a => a.name === 'NexGen Finance').desc), 'finance keeps its review note');
assert(!apps.some(a => /compliance|accurate|\d+%|SOC ?2|HIPAA/i.test(a.desc)), 'no unverified claims in blurbs');
assert.strictEqual(blurb('One. Meets GDPR compliance. Two.'), 'One. Two.');
console.log('enterprise-apps ok,', apps.length, 'apps');
