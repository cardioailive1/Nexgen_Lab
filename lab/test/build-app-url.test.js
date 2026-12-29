// buildAppUrl: absolute links back to the app. Defined in server.js, which needs a database to load, so the function is read from it.
const assert = require('assert');
const fs = require('fs');
const src = fs.readFileSync(require.resolve('../server.js'), 'utf8');
const m = src.match(/function buildAppUrl\(path = '\/'\) \{[\s\S]*?\n\}/);
assert.ok(m, 'server.js defines buildAppUrl');
const buildAppUrl = new Function(`${m[0]}; return buildAppUrl;`)();

const env = (o) => { delete process.env.APP_URL; delete process.env.CONSOLE_HOSTS; Object.assign(process.env, o); };
env({});
assert.equal(buildAppUrl('/api/x'), 'https://nexgen-frontier-lab.onrender.com/api/x', 'falls back to the Render address');
env({ APP_URL: 'https://lab.example.com/' });
assert.equal(buildAppUrl('/api/ml/datasets/1/raw/t'), 'https://lab.example.com/api/ml/datasets/1/raw/t');
assert.equal(buildAppUrl('console'), 'https://lab.example.com/console', 'adds the slash');
env({ APP_URL: 'https://lab.example.com', CONSOLE_HOSTS: 'nexgenaiconsole.com, www.nexgenaiconsole.com' });
assert.equal(buildAppUrl('/console'), 'https://nexgenaiconsole.com/console', 'customers return to the Console address');
assert.equal(buildAppUrl('/console?billing=success'.split('?')[0]) + '?billing=success', 'https://nexgenaiconsole.com/console?billing=success');
assert.equal(buildAppUrl('/consoles'), 'https://lab.example.com/consoles', 'only the Console itself');
assert.equal(buildAppUrl('/api/organizations/o/training-jobs/download/t'), 'https://lab.example.com/api/organizations/o/training-jobs/download/t', 'downloads stay on the app address');
console.log('build-app-url: all checks passed');
