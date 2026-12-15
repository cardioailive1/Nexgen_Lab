// Knowledge bases: turn an uploaded text document into chunks the agent can search.
'use strict';
const TEXT_EXT = ['.txt', '.md', '.markdown', '.csv', '.tsv', '.json', '.jsonl', '.html', '.htm', '.log', '.yaml', '.yml', '.xml'];
const KB_LIMITS = {   // per organization; characters of text stored across all documents
  free:       { bases: 1,  chars: 200e3 },
  flash:      { bases: 1,  chars: 200e3 },
  pro:        { bases: 5,  chars: 5e6 },
  max:        { bases: 25, chars: 50e6 },
  ultra:      { bases: 25, chars: 50e6 },
  team:       { bases: 25, chars: 50e6 },
  enterprise: { bases: 100, chars: 500e6 },
};
const kbLimitsFor = plan => KB_LIMITS[plan] || KB_LIMITS.free;
const MAX_DOC_CHARS = 2e6;

function isTextName(name) { const m = /\.[a-z0-9]+$/i.exec(String(name || '')); return !!m && TEXT_EXT.includes(m[0].toLowerCase()); }

function toPlainText(name, buf) {
  let t = Buffer.isBuffer(buf) ? buf.toString('utf8') : String(buf || '');
  if (/\.html?$/i.test(name)) t = t.replace(/<(script|style)[\s\S]*?<\/\1>/gi, ' ').replace(/<[^>]+>/g, ' ').replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>');
  return t.replace(/\u0000/g, '').replace(/\r\n?/g, '\n').replace(/[ \t]+/g, ' ').replace(/\n{3,}/g, '\n\n').trim();
}

// Splits on paragraph boundaries into chunks of about `size` characters, with a small overlap so an answer that
// straddles two chunks is still found.
function chunkText(text, size = 1200, overlap = 150) {
  const paras = String(text || '').split(/\n\s*\n/).map(p => p.trim()).filter(Boolean), out = [];
  let cur = '';
  const push = () => { if (cur.trim()) out.push(cur.trim()); cur = ''; };
  for (const p of paras) {
    if (p.length > size) {                       // a very long paragraph: cut it by sentences/length
      push();
      for (let i = 0; i < p.length; i += size - overlap) out.push(p.slice(i, i + size).trim());
      continue;
    }
    if (cur && cur.length + p.length + 2 > size) { const tail = cur.slice(-overlap); push(); cur = tail + '\n\n' + p; }
    else cur = cur ? cur + '\n\n' + p : p;
  }
  push();
  return out.filter(Boolean);
}

module.exports = { KB_LIMITS, kbLimitsFor, MAX_DOC_CHARS, isTextName, toPlainText, chunkText, TEXT_EXT };
