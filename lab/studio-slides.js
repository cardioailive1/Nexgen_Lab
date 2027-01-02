'use strict';
// Designed slide decks for Studio. The model writes a structured deck (JSON); this file checks it and draws it with
// themes and layouts (title, bullets, two columns, big number, chart, quote, table, closing). It does not invent
// images: a slide has text, numbers and charts only.
const PptxGenJS = require('pptxgenjs');

const THEMES = {
  midnight: { bg: '0A1628', card: '12233D', text: 'FFFFFF', muted: '8FB0D8', accent: '00CFFF', accent2: 'F5B841', font: 'Calibri' },
  light:    { bg: 'FFFFFF', card: 'F1F5F9', text: '0F172A', muted: '64748B', accent: '2563EB', accent2: 'EA580C', font: 'Calibri' },
  corporate:{ bg: 'F8FAFC', card: 'E2E8F0', text: '1E293B', muted: '475569', accent: '0F766E', accent2: 'B45309', font: 'Calibri' },
  bold:     { bg: '111111', card: '1F1F1F', text: 'FFFFFF', muted: 'A3A3A3', accent: 'FACC15', accent2: 'FB7185', font: 'Arial' },
};
const LAYOUTS = ['title', 'bullets', 'two_column', 'stat', 'chart', 'quote', 'table', 'closing'];
const CHARTS = ['bar', 'line', 'pie', 'doughnut'];
const MAX_SLIDES = 30, MAX_BULLETS = 6;

const s = (v, n) => String(v == null ? '' : v).replace(/\s+/g, ' ').trim().slice(0, n);
const list = (v, n, each) => (Array.isArray(v) ? v : []).map(x => s(x, each)).filter(Boolean).slice(0, n);

// Returns { deck } (cleaned) or { error }.
function validateDeck(input) {
  const d = input && typeof input === 'object' ? input : null;
  if (!d || !Array.isArray(d.slides) || !d.slides.length) return { error: 'The deck has no slides.' };
  if (d.slides.length > MAX_SLIDES) return { error: `A deck is limited to ${MAX_SLIDES} slides.` };
  const out = { title: s(d.title, 120) || 'Presentation', subtitle: s(d.subtitle, 200), slides: [] };
  for (let i = 0; i < d.slides.length; i++) {
    const x = d.slides[i] || {}, layout = LAYOUTS.includes(x.layout) ? x.layout : 'bullets';
    const sl = { layout, title: s(x.title, 100), notes: s(x.notes, 800) };
    if (layout === 'bullets') sl.bullets = list(x.bullets, MAX_BULLETS, 200);
    else if (layout === 'two_column') { sl.left_title = s(x.left_title, 60); sl.left = list(x.left, 5, 160); sl.right_title = s(x.right_title, 60); sl.right = list(x.right, 5, 160); }
    else if (layout === 'stat') { sl.value = s(x.value, 24); sl.label = s(x.label, 120); sl.bullets = list(x.bullets, 3, 160); if (!sl.value) return { error: `Slide ${i + 1}: a stat slide needs a value.` }; }
    else if (layout === 'chart') {
      const c = x.chart || {}, labels = list(c.labels, 12, 30), values = (Array.isArray(c.values) ? c.values : []).map(Number).slice(0, 12);
      if (!labels.length || labels.length !== values.length || values.some(v => !Number.isFinite(v))) return { error: `Slide ${i + 1}: a chart needs the same number of labels and numeric values.` };
      sl.chart = { type: CHARTS.includes(c.type) ? c.type : 'bar', name: s(c.name, 40) || 'Series', labels, values };
      sl.bullets = list(x.bullets, 3, 160);
    } else if (layout === 'quote') { sl.quote = s(x.quote, 300); sl.attribution = s(x.attribution, 80); if (!sl.quote) return { error: `Slide ${i + 1}: a quote slide needs a quote.` }; }
    else if (layout === 'table') {
      const rows = (Array.isArray(x.rows) ? x.rows : []).slice(0, 9).map(r => (Array.isArray(r) ? r : []).slice(0, 5).map(c => s(c, 60)));
      if (rows.length < 2) return { error: `Slide ${i + 1}: a table needs a header row and at least one row.` };
      sl.rows = rows;
    } else if (layout === 'closing') sl.bullets = list(x.bullets, 3, 160);
    else if (layout === 'title') sl.subtitle = s(x.subtitle, 200);
    if (layout !== 'title' && layout !== 'quote' && !sl.title) sl.title = 'Slide ' + (i + 1);
    out.slides.push(sl);
  }
  return { deck: out };
}

async function buildDeck(deckIn, themeName) {
  const v = validateDeck(deckIn); if (v.error) throw new Error(v.error);
  const deck = v.deck, T = THEMES[themeName] || THEMES.midnight;
  const pres = new PptxGenJS(); pres.layout = 'LAYOUT_WIDE'; pres.title = deck.title;
  const W = 13.33, font = T.font;
  const base = (title, n) => {
    const sl = pres.addSlide(); sl.background = { color: T.bg };
    sl.addShape(pres.ShapeType.rect, { x: 0, y: 0, w: 0.25, h: 7.5, fill: { color: T.accent }, line: { color: T.accent, width: 0 } });
    if (title) sl.addText(title, { x: 0.8, y: 0.45, w: W - 1.6, h: 0.9, fontFace: font, fontSize: 30, bold: true, color: T.text, valign: 'middle', fit: 'shrink' });
    sl.addText(String(n), { x: W - 1.0, y: 6.95, w: 0.6, h: 0.3, fontFace: font, fontSize: 10, color: T.muted, align: 'right' });
    return sl;
  };
  const bullets = (sl, items, box) => items.length && sl.addText(items.map(t => ({ text: t, options: { bullet: { code: '25CF' }, breakLine: true, paraSpaceAfter: 10 } })), Object.assign({ x: 0.9, y: 1.6, w: W - 1.8, h: 5, fontFace: font, fontSize: 22, color: T.text, valign: 'top', fit: 'shrink' }, box || {}));
  deck.slides.forEach((x, i) => {
    const n = i + 1; let sl;
    if (x.layout === 'title') {
      sl = pres.addSlide(); sl.background = { color: T.bg };
      sl.addShape(pres.ShapeType.rect, { x: 0, y: 0, w: W, h: 0.35, fill: { color: T.accent }, line: { color: T.accent, width: 0 } });
      sl.addText(x.title || deck.title, { x: 0.9, y: 2.3, w: W - 1.8, h: 1.6, fontFace: font, fontSize: 44, bold: true, color: T.text, align: 'left', valign: 'bottom', fit: 'shrink' });
      const sub = x.subtitle || deck.subtitle; if (sub) sl.addText(sub, { x: 0.9, y: 4.05, w: W - 1.8, h: 0.9, fontFace: font, fontSize: 20, color: T.muted, valign: 'top', fit: 'shrink' });
    } else if (x.layout === 'bullets') { sl = base(x.title, n); bullets(sl, x.bullets); }
    else if (x.layout === 'two_column') {
      sl = base(x.title, n);
      [[x.left_title, x.left, 0.8], [x.right_title, x.right, W / 2 + 0.2]].forEach(([t, items, cx]) => {
        sl.addShape(pres.ShapeType.roundRect, { x: cx, y: 1.6, w: W / 2 - 1.0, h: 5, fill: { color: T.card }, line: { color: T.card, width: 0 }, rectRadius: 0.1 });
        if (t) sl.addText(t, { x: cx + 0.3, y: 1.75, w: W / 2 - 1.6, h: 0.6, fontFace: font, fontSize: 20, bold: true, color: T.accent, fit: 'shrink' });
        bullets(sl, items, { x: cx + 0.3, y: t ? 2.4 : 1.9, w: W / 2 - 1.6, h: 4, fontSize: 18 });
      });
    } else if (x.layout === 'stat') {
      sl = base(x.title, n);
      sl.addText(x.value, { x: 0.8, y: 1.7, w: 6.2, h: 2.4, fontFace: font, fontSize: 88, bold: true, color: T.accent, valign: 'middle', fit: 'shrink' });
      sl.addText(x.label || '', { x: 0.8, y: 4.1, w: 6.2, h: 1.2, fontFace: font, fontSize: 22, color: T.muted, valign: 'top', fit: 'shrink' });
      bullets(sl, x.bullets, { x: 7.4, y: 1.9, w: 5.2, h: 4.4, fontSize: 20 });
    } else if (x.layout === 'chart') {
      sl = base(x.title, n);
      const ty = { bar: pres.charts.BAR, line: pres.charts.LINE, pie: pres.charts.PIE, doughnut: pres.charts.DOUGHNUT }[x.chart.type];
      const round = x.chart.type === 'pie' || x.chart.type === 'doughnut';
      sl.addChart(ty, [{ name: x.chart.name, labels: x.chart.labels, values: x.chart.values }], Object.assign({ x: 0.8, y: 1.5, w: x.bullets.length ? 7.6 : W - 1.6, h: 5.3, chartColors: round ? [T.accent, T.accent2, '8B5CF6', '22C55E', 'EF4444', '06B6D4', 'F97316', 'A3A3A3', 'EAB308', 'EC4899', '14B8A6', '6366F1'] : [T.accent], showLegend: round, legendColor: T.text, legendFontSize: 12, catAxisLabelColor: T.muted, valAxisLabelColor: T.muted, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, valGridLine: { color: T.card, size: 0.5 }, showValue: x.chart.type !== 'line', dataLabelColor: round ? 'FFFFFF' : T.text, dataLabelFontSize: 11 }, round ? { dataLabelPosition: 'bestFit' } : {}));
      bullets(sl, x.bullets, { x: 8.7, y: 1.9, w: 4.0, h: 4.6, fontSize: 18 });
    } else if (x.layout === 'quote') {
      sl = base(x.title || '', n);
      sl.addText('\u201C', { x: 0.8, y: 0.9, w: 1.5, h: 1.5, fontFace: font, fontSize: 120, bold: true, color: T.accent });
      sl.addText(x.quote, { x: 1.4, y: 2.2, w: W - 2.8, h: 3, fontFace: font, fontSize: 32, italic: true, color: T.text, valign: 'middle', fit: 'shrink' });
      if (x.attribution) sl.addText('\u2014 ' + x.attribution, { x: 1.4, y: 5.4, w: W - 2.8, h: 0.6, fontFace: font, fontSize: 18, color: T.muted });
    } else if (x.layout === 'table') {
      sl = base(x.title, n);
      const cols = Math.max(...x.rows.map(r => r.length));
      const rows = x.rows.map((r, ri) => Array.from({ length: cols }, (_, c) => ({ text: r[c] || '', options: { bold: ri === 0, color: ri === 0 ? T.bg : T.text, fill: { color: ri === 0 ? T.accent : (ri % 2 ? T.card : T.bg) }, fontFace: font, fontSize: 16, valign: 'middle' } })));
      sl.addTable(rows, { x: 0.8, y: 1.6, w: W - 1.6, colW: Array(cols).fill((W - 1.6) / cols), rowH: 0.55, border: { type: 'solid', pt: 0.5, color: T.card } });
    } else {   // closing
      sl = pres.addSlide(); sl.background = { color: T.bg };
      sl.addShape(pres.ShapeType.rect, { x: 0, y: 7.15, w: W, h: 0.35, fill: { color: T.accent }, line: { color: T.accent, width: 0 } });
      sl.addText(x.title || 'Thank you', { x: 0.9, y: 2.4, w: W - 1.8, h: 1.4, fontFace: font, fontSize: 44, bold: true, color: T.text, fit: 'shrink' });
      bullets(sl, x.bullets, { y: 4, h: 2.5, fontSize: 20, color: T.muted });
    }
    if (x.notes) sl.addNotes(x.notes);
  });
  return pres.write({ outputType: 'nodebuffer' });
}

module.exports = { validateDeck, buildDeck, THEMES, LAYOUTS, CHARTS, MAX_SLIDES };
