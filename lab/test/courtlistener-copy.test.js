// The words we use about the case-law connector must match what it does.
const assert = require('assert'), fs = require('fs'), path = require('path');
const rd = f => fs.readFileSync(path.join(__dirname, '..', '..', f), 'utf8');
const product = rd('product/index.html'), kb = rd('lab/kb/console-help.md');
const sec = product.slice(product.indexOf('<section id="caselaw">'), product.indexOf('</section>', product.indexOf('<section id="caselaw">')));
const faq = (product.match(/Can NexGen models look up case law\?[\s\S]*?<\/p>/) || [''])[0];
const kbSec = kb.slice(kb.indexOf('## Case law (CourtListener)'));
for (const [name, text] of [['product section', sec], ['product FAQ', faq], ['knowledge base', kbSec]]) {
  assert(text.length > 200, name + ' exists');
  assert(!/\bfree\b(?! Law Project)/i.test(text), name + ' must not call it free');
  assert(!/your (own )?(api|courtlistener) (access|key|token)|uses your/i.test(text.replace(/you do not need[^.]*\./i, '').replace(/customers do not need[^.]*\./i, '')), name + ' must not say it uses the customer\'s own access');
  assert(/paid plans/i.test(text), name + ' says paid plans');
  assert(/PACER/.test(text) && /transcripts/i.test(text), name + ' states what is not included');
  assert(!/(includes|search(es)?|covers) (PACER|judge|alerts|memos|transcripts)/i.test(text), name + ' does not claim the missing features');
}
console.log('courtlistener-copy ok');
