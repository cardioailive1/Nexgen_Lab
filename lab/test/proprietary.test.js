const assert = require('assert'), fs = require('fs'), path = require('path');
const rd = f => fs.readFileSync(path.join(__dirname, '..', '..', f), 'utf8');
const home = rd('lab/static/corverxis-home.html'), product = rd('product/index.html');
// Only Axiom is labelled Corverxis proprietary; Flash, Pro and Ultra never are.
{
  const files = ['lab/static/corverxis-home.html', 'product/index.html', 'lab/static/console.html', 'lab/kb/nexgenbot-kb.md', 'lab/kb/corverxis-services.md', 'lab/kb/console-help.md'].map(rd);
  for (const t of files) for (const m of t.matchAll(/[^.<>\n]{0,120}proprietary[^.<>\n]{0,120}/gi)) {
    const c = m[0];
    if (/nexgen|flash|\bpro\b|ultra/i.test(c) && !/axiom|not proprietary|company knowledge|IP\b/i.test(c)) assert.fail('NexGen tier labelled proprietary: ' + c);
  }
  assert(/Corverxis proprietary/.test(product) && /Corverxis proprietary/.test(home), 'Axiom labelled proprietary');
}
console.log('proprietary labels ok');
