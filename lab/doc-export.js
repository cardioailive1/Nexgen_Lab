// Turns Markdown (the text of a Console artifact) into a Word (.docx) or PowerPoint (.pptx) file, in memory.
'use strict';
const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType } = require('docx');
const PptxGenJS = require('pptxgenjs');

// Blocks: { t:'h', level, text } | { t:'p', text } | { t:'ul'|'ol', text } | { t:'code', text } | { t:'table', rows:[[cell]] }
function parseMarkdown(md) {
  const lines = String(md || '').replace(/\r/g, '').split('\n'), out = [];
  const isSep = l => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l) && l.includes('-');
  const cells = l => l.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(x => x.trim());
  let para = [];
  const flush = () => { if (para.length) { out.push({ t: 'p', text: para.join(' ') }); para = []; } };
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    if (/^\s*```/.test(ln)) {
      flush(); const code = []; i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i++]);
      out.push({ t: 'code', text: code.join('\n') }); continue;
    }
    if (ln.includes('|') && i + 1 < lines.length && isSep(lines[i + 1])) {
      flush(); const rows = [cells(ln)]; i += 2;
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) rows.push(cells(lines[i++]));
      i--; out.push({ t: 'table', rows }); continue;
    }
    let m;
    if ((m = /^(#{1,6})\s+(.+?)\s*#*$/.exec(ln))) { flush(); out.push({ t: 'h', level: m[1].length, text: m[2] }); }
    else if ((m = /^\s*[-*+]\s+(.+)$/.exec(ln))) { flush(); out.push({ t: 'ul', text: m[1] }); }
    else if ((m = /^\s*\d+[.)]\s+(.+)$/.exec(ln))) { flush(); out.push({ t: 'ol', text: m[1] }); }
    else if (/^\s*$/.test(ln)) flush();
    else if (/^\s*([-*_])\1{2,}\s*$/.test(ln)) flush();
    else para.push(ln.trim());
  }
  flush(); return out;
}

// **bold**, *italic*, `code`, [text](url) -> segments
function inline(text) {
  const segs = []; let rest = String(text);
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))/;
  while (rest) {
    const m = re.exec(rest); if (!m) { segs.push({ text: rest }); break; }
    if (m.index) segs.push({ text: rest.slice(0, m.index) });
    const tok = m[0];
    if (tok.startsWith('**')) segs.push({ text: tok.slice(2, -2), bold: true });
    else if (tok.startsWith('`')) segs.push({ text: tok.slice(1, -1), code: true });
    else if (tok.startsWith('[')) segs.push({ text: tok.slice(1, tok.indexOf(']')) });
    else segs.push({ text: tok.slice(1, -1), italics: true });
    rest = rest.slice(m.index + tok.length);
  }
  return segs;
}
const plain = t => inline(t).map(s => s.text).join('');

async function toDocx(title, md) {
  const runs = (t, extra = {}) => inline(t).map(s => new TextRun({ text: s.text, bold: s.bold || extra.bold, italics: s.italics, font: s.code ? 'Consolas' : undefined, size: extra.size }));
  const H = [null, HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3, HeadingLevel.HEADING_4, HeadingLevel.HEADING_5, HeadingLevel.HEADING_6];
  const blocks = parseMarkdown(md), children = [];
  let first = blocks[0] && blocks[0].t === 'h' && blocks[0].level === 1 ? blocks.shift() : null;
  children.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun({ text: plain(first ? first.text : title), bold: true })] }));
  let num = 0, prev = '';
  for (const b of blocks) {
    if (b.t !== 'ol') num = 0;
    if (b.t === 'h') children.push(new Paragraph({ heading: H[b.level], spacing: { before: 280, after: 100 }, children: runs(b.text, { bold: true }) }));
    else if (b.t === 'p') children.push(new Paragraph({ spacing: { after: 160 }, children: runs(b.text) }));
    else if (b.t === 'ul') children.push(new Paragraph({ bullet: { level: 0 }, children: runs(b.text) }));
    else if (b.t === 'ol') { num++; children.push(new Paragraph({ indent: { left: 360 }, children: [new TextRun({ text: num + '. ' }), ...runs(b.text)] })); }
    else if (b.t === 'code') b.text.split('\n').forEach(l => children.push(new Paragraph({ children: [new TextRun({ text: l || ' ', font: 'Consolas', size: 20 })] })));
    else if (b.t === 'table') {
      const w = Math.max(...b.rows.map(r => r.length));
      children.push(new Table({ width: { size: 100, type: WidthType.PERCENTAGE }, rows: b.rows.map((r, ri) => new TableRow({
        children: Array.from({ length: w }, (_, c) => new TableCell({ children: [new Paragraph({ children: runs(r[c] || '', { bold: ri === 0 }) })] })) })) }));
      children.push(new Paragraph({ children: [] }));
    }
    prev = b.t;
  }
  return Packer.toBuffer(new Document({ creator: 'NexGen', title, sections: [{ children }] }));
}

// Slides: a "# Title" (or the artifact title) opens the deck; each ## (or # after the first) starts a slide.
// Bullets, numbered lines and paragraphs become the slide's lines; more than 7 lines continue on another slide.
async function toPptx(title, md) {
  const blocks = parseMarkdown(md), slides = [];
  let deckTitle = title, sub = '', cur = null;
  if (blocks[0] && blocks[0].t === 'h' && blocks[0].level === 1) { deckTitle = plain(blocks.shift().text); if (blocks[0] && blocks[0].t === 'p') sub = plain(blocks.shift().text); }
  const start = t => { cur = { title: plain(t), lines: [] }; slides.push(cur); };
  for (const b of blocks) {
    if (b.t === 'h') { start(b.text); continue; }
    if (!cur) start('Overview');
    if (b.t === 'ul') cur.lines.push({ text: plain(b.text), bullet: true });
    else if (b.t === 'ol') cur.lines.push({ text: plain(b.text), bullet: { type: 'number' } });
    else if (b.t === 'p') cur.lines.push({ text: plain(b.text), bullet: false });
    else if (b.t === 'code') cur.lines.push({ text: b.text.slice(0, 600), code: true });
    else if (b.t === 'table') b.rows.forEach(r => cur.lines.push({ text: r.map(plain).join('  |  '), bullet: true }));
  }
  const pres = new PptxGenJS(); pres.layout = 'LAYOUT_WIDE'; pres.title = deckTitle;
  const cover = pres.addSlide(); cover.background = { color: '0A1628' };
  cover.addText(deckTitle, { x: 0.7, y: 2.3, w: 11.9, h: 1.3, fontSize: 38, bold: true, color: 'FFFFFF', align: 'center' });
  cover.addText(sub || 'Generated by NexGen — Corverxis Technologies', { x: 0.7, y: 3.7, w: 11.9, h: 0.6, fontSize: 16, color: '7A9CC4', align: 'center' });
  let count = 0;
  for (const s of slides) {
    for (let i = 0; i < Math.max(1, s.lines.length); i += 7) {
      if (++count > 60) break;
      const sl = pres.addSlide();
      sl.addText(s.title + (i ? ' (cont.)' : ''), { x: 0.6, y: 0.4, w: 12.1, h: 0.8, fontSize: 28, bold: true, color: '0A1628' });
      const items = s.lines.slice(i, i + 7).map(l => ({ text: l.text, options: { bullet: l.bullet === undefined ? false : l.bullet, breakLine: true, fontSize: l.code ? 12 : 20, fontFace: l.code ? 'Consolas' : undefined, color: '1A1A1A', paraSpaceAfter: 8 } }));
      if (items.length) sl.addText(items, { x: 0.7, y: 1.4, w: 11.9, h: 5.4, valign: 'top' });
    }
  }
  return pres.write({ outputType: 'nodebuffer' });
}

module.exports = { parseMarkdown, toDocx, toPptx };
