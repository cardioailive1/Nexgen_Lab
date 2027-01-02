'use strict';
// Designed slide decks for Studio. The model writes a structured deck (JSON); this file checks it and draws it with
// themes and layouts (title, bullets, two columns, big number, chart, quote, table, closing). It does not invent
// images: a slide has text, numbers and charts only, and the only decoration is one short accent line per slide.
const PptxGenJS = require('pptxgenjs');

const THEMES = {
  midnight: { bg: '0A1628', card: '12233D', text: 'FFFFFF', muted: '8FB0D8', accent: '00CFFF', accent2: 'F5B841', font: 'Calibri' },
  light:    { bg: 'FFFFFF', card: 'F1F5F9', text: '0F172A', muted: '64748B', accent: '2563EB', accent2: 'EA580C', font: 'Calibri' },
  corporate:{ bg: 'F8FAFC', card: 'E2E8F0', text: '1E293B', muted: '475569', accent: '0F766E', accent2: 'B45309', font: 'Calibri' },
  bold:     { bg: '111111', card: '1F1F1F', text: 'FFFFFF', muted: 'A3A3A3', accent: 'FACC15', accent2: 'FB7185', font: 'Arial' },
};
const LAYOUTS = ['title', 'bullets', 'two_column', 'stat', 'chart', 'quote', 'table', 'closing'];
const CHARTS = ['bar', 'line', 'pie', 'doughnut'];
const MAX_SLIDES = 30, MAX_BULLETS = 6, UNITS = ['$', '\u20ac', '\u00a3', '%'];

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
    else if (layout === 'stat') {
      // up to three big numbers side by side; the older single value/label form still works
      const raw = Array.isArray(x.stats) && x.stats.length ? x.stats : [{ value: x.value, label: x.label }];
      sl.stats = raw.slice(0, 3).map(t => ({ value: s(t && t.value, 24), label: s(t && t.label, 120) })).filter(t => t.value);
      if (!sl.stats.length) return { error: `Slide ${i + 1}: a stat slide needs a value.` };
      sl.value = sl.stats[0].value; sl.label = sl.stats[0].label; sl.bullets = list(x.bullets, 3, 160);
    }
    else if (layout === 'chart') {
      const c = x.chart || {}, labels = list(c.labels, 12, 30), values = (Array.isArray(c.values) ? c.values : []).map(Number).slice(0, 12);
      if (!labels.length || labels.length !== values.length || values.some(v => !Number.isFinite(v))) return { error: `Slide ${i + 1}: a chart needs the same number of labels and numeric values.` };
      sl.chart = { type: CHARTS.includes(c.type) ? c.type : 'bar', name: s(c.name, 40) || 'Series', unit: UNITS.includes(s(c.unit, 3)) ? s(c.unit, 3) : '', labels, values };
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

// Number format for chart axes and labels: 1100000 with unit "$" shows as $1.10M, 780000 as $780k.
function numberFormat(unit, values) {
  const max = Math.max(...values.map(v => Math.abs(v)), 0);
  if (unit === '%') return '0"%"';
  const cur = unit ? '"' + unit + '"' : '';
  if (max >= 1e6) return cur + '#,##0.00,,"M"';
  if (max >= 1e4) return cur + '#,##0,"k"';
  return cur + '#,##0';
}
// Largest font size (from `max` down to `min`) at which the text should fit a box: a rough estimate from line length, not a measurement.
function fitSize(items, w, h, max, min) {
  for (let size = max; size > min; size -= 2) {
    const perLine = Math.max(8, Math.floor(w * 72 / (size * 0.52)));
    const lines = items.reduce((n, t) => n + Math.max(1, Math.ceil(String(t).length / perLine)), 0);
    if (lines * size * 1.2 / 72 + items.length * 0.2 <= h) return size;
  }
  return min;
}

async function buildDeck(deckIn, themeName) {
  const v = validateDeck(deckIn); if (v.error) throw new Error(v.error);
  const deck = v.deck, T = THEMES[themeName] || THEMES.midnight;
  const pres = new PptxGenJS(); pres.layout = 'LAYOUT_WIDE'; pres.title = deck.title;
  const W = 13.33, font = T.font;
  const base = (title, n) => {
    const sl = pres.addSlide(); sl.background = { color: T.bg };
    if (title) { sl.addShape(pres.ShapeType.rect, { x: 0.8, y: 1.42, w: 1.1, h: 0.07, fill: { color: T.accent }, line: { color: T.accent, width: 0 } }); }   // the only decoration
    if (title) sl.addText(title, { x: 0.8, y: 0.4, w: W - 1.6, h: 0.95, fontFace: font, fontSize: 32, bold: true, color: T.text, valign: 'middle', fit: 'shrink' });
    sl.addText(String(n), { x: W - 1.0, y: 6.95, w: 0.6, h: 0.3, fontFace: font, fontSize: 10, color: T.muted, align: 'right' });
    return sl;
  };
  // Bullets sized to fill the box: the largest text that should fit (up to box.maxSize), with the spare height spread between the points.
  const bullets = (sl, items, box) => {
    if (!items.length) return;
    const o = Object.assign({ x: 0.9, y: 1.8, w: W - 1.8, h: 4.9, maxSize: 30, color: T.text }, box || {});
    const size = fitSize(items, o.w - 0.4, o.h, o.maxSize, 14);
    const perLine = Math.max(8, Math.floor((o.w - 0.4) * 72 / (size * 0.52)));
    const lines = items.reduce((n, t) => n + Math.max(1, Math.ceil(String(t).length / perLine)), 0);
    const spare = Math.max(0, o.h - lines * size * 1.2 / 72);
    const gap = items.length > 1 ? Math.round(Math.min(44, Math.max(8, spare * 72 / items.length * 0.6))) : 0;
    sl.addText(items.map(t => ({ text: t, options: { bullet: { code: '25CF' }, breakLine: true, paraSpaceAfter: gap } })), { x: o.x, y: o.y, w: o.w, h: o.h, fontFace: font, fontSize: size, color: o.color, valign: 'top', fit: 'shrink' });
  };
  deck.slides.forEach((x, i) => {
    const n = i + 1; let sl;
    if (x.layout === 'title') {
      sl = pres.addSlide(); sl.background = { color: T.bg };
      sl.addShape(pres.ShapeType.rect, { x: 0.9, y: 2.2, w: 1.4, h: 0.08, fill: { color: T.accent }, line: { color: T.accent, width: 0 } });   // the only decoration
      sl.addText(x.title || deck.title, { x: 0.9, y: 2.4, w: W - 1.8, h: 1.6, fontFace: font, fontSize: 48, bold: true, color: T.text, align: 'left', valign: 'bottom', fit: 'shrink' });
      const sub = x.subtitle || deck.subtitle; if (sub) sl.addText(sub, { x: 0.9, y: 4.2, w: W - 1.8, h: 1.0, fontFace: font, fontSize: 24, color: T.muted, valign: 'top', fit: 'shrink' });
    } else if (x.layout === 'bullets') { sl = base(x.title, n); bullets(sl, x.bullets); }
    else if (x.layout === 'two_column') {
      sl = base(x.title, n);
      [[x.left_title, x.left, 0.8], [x.right_title, x.right, W / 2 + 0.2]].forEach(([t, items, cx]) => {
        sl.addShape(pres.ShapeType.roundRect, { x: cx, y: 1.8, w: W / 2 - 1.0, h: 4.9, fill: { color: T.card }, line: { color: T.card, width: 0 }, rectRadius: 0.1 });
        if (t) sl.addText(t, { x: cx + 0.3, y: 1.95, w: W / 2 - 1.6, h: 0.6, fontFace: font, fontSize: 24, bold: true, color: T.accent, fit: 'shrink' });
        bullets(sl, items, { x: cx + 0.3, y: t ? 2.5 : 2.0, w: W / 2 - 1.6, h: t ? 3.9 : 4.4, maxSize: 24 });
      });
    } else if (x.layout === 'stat') {
      sl = base(x.title, n);
      const k = x.stats.length;
      if (k === 1) {
        sl.addText(x.stats[0].value, { x: 0.8, y: 1.9, w: 6.2, h: 2.4, fontFace: font, fontSize: 96, bold: true, color: T.accent, valign: 'middle', fit: 'shrink' });
        sl.addText(x.stats[0].label || '', { x: 0.8, y: 4.3, w: 6.2, h: 1.6, fontFace: font, fontSize: 26, color: T.muted, valign: 'top', fit: 'shrink' });
        bullets(sl, x.bullets, { x: 7.4, y: 2.0, w: 5.2, h: 4.4, maxSize: 26 });
      } else {
        const cw = (W - 1.6) / k, longest = Math.max(...x.stats.map(t => t.value.length));
        const vs = Math.min(88, Math.floor((cw - 0.3) * 72 / (longest * 0.62)));
        x.stats.forEach((t, c) => {
          sl.addText(t.value, { x: 0.8 + c * cw, y: 2.0, w: cw - 0.3, h: 1.7, fontFace: font, fontSize: vs, bold: true, color: T.accent, valign: 'middle', fit: 'shrink' });
          sl.addText(t.label || '', { x: 0.8 + c * cw, y: 3.75, w: cw - 0.3, h: 1.2, fontFace: font, fontSize: 22, color: T.muted, valign: 'top', fit: 'shrink' });
        });
        bullets(sl, x.bullets, { x: 0.9, y: 5.1, w: W - 1.8, h: 1.7, maxSize: 22 });
      }
    } else if (x.layout === 'chart') {
      sl = base(x.title, n);
      const ty = { bar: pres.charts.BAR, line: pres.charts.LINE, pie: pres.charts.PIE, doughnut: pres.charts.DOUGHNUT }[x.chart.type];
      const round = x.chart.type === 'pie' || x.chart.type === 'doughnut';
      const nf = numberFormat(x.chart.unit, x.chart.values);
      sl.addChart(ty, [{ name: x.chart.name, labels: x.chart.labels, values: x.chart.values }], Object.assign({ x: 0.8, y: 1.7, w: x.bullets.length ? 7.6 : W - 1.6, h: 5.1, valAxisLabelFormatCode: nf, dataLabelFormatCode: nf, chartColors: round ? [T.accent, T.accent2, '8B5CF6', '22C55E', 'EF4444', '06B6D4', 'F97316', 'A3A3A3', 'EAB308', 'EC4899', '14B8A6', '6366F1'] : [T.accent], showLegend: round, legendColor: T.text, legendFontSize: 14, catAxisLabelColor: T.muted, valAxisLabelColor: T.muted, catAxisLabelFontSize: 14, valAxisLabelFontSize: 14, valGridLine: { color: T.card, size: 0.5 }, showValue: x.chart.type !== 'line', dataLabelColor: round ? 'FFFFFF' : T.text, dataLabelFontSize: 14 }, round ? { dataLabelPosition: 'bestFit' } : {}));
      bullets(sl, x.bullets, { x: 8.7, y: 2.0, w: 4.0, h: 4.6, maxSize: 22 });
    } else if (x.layout === 'quote') {
      sl = base(x.title || '', n);
      sl.addText('\u201C' + x.quote + '\u201D', { x: 1.4, y: x.title ? 2.0 : 1.8, w: W - 2.8, h: 3.4, fontFace: font, fontSize: 34, italic: true, color: T.text, valign: 'middle', fit: 'shrink' });
      if (x.attribution) sl.addText('\u2014 ' + x.attribution, { x: 1.4, y: 5.6, w: W - 2.8, h: 0.6, fontFace: font, fontSize: 20, color: T.muted });
    } else if (x.layout === 'table') {
      sl = base(x.title, n);
      const cols = Math.max(...x.rows.map(r => r.length)), tf = x.rows.length <= 5 ? 22 : x.rows.length <= 7 ? 20 : 18, rh = Math.min(0.95, 5 / x.rows.length);
      const rows = x.rows.map((r, ri) => Array.from({ length: cols }, (_, c) => ({ text: r[c] || '', options: { bold: ri === 0, color: ri === 0 ? T.bg : T.text, fill: { color: ri === 0 ? T.accent : (ri % 2 ? T.card : T.bg) }, fontFace: font, fontSize: tf, valign: 'middle' } })));
      sl.addTable(rows, { x: 0.8, y: 1.8, w: W - 1.6, colW: Array(cols).fill((W - 1.6) / cols), rowH: rh, border: { type: 'solid', pt: 0.5, color: T.card } });
    } else {   // closing
      sl = pres.addSlide(); sl.background = { color: T.bg };
      sl.addShape(pres.ShapeType.rect, { x: 0.9, y: 2.0, w: 1.4, h: 0.08, fill: { color: T.accent }, line: { color: T.accent, width: 0 } });   // the only decoration
      sl.addText(x.title || 'Thank you', { x: 0.9, y: 2.2, w: W - 1.8, h: 1.4, fontFace: font, fontSize: 48, bold: true, color: T.text, fit: 'shrink' });
      bullets(sl, x.bullets, { y: 3.9, h: 2.6, maxSize: 28, color: T.muted });
    }
    if (x.notes) sl.addNotes(x.notes);
  });
  return pres.write({ outputType: 'nodebuffer' });
}

module.exports = { validateDeck, buildDeck, numberFormat, fitSize, THEMES, LAYOUTS, CHARTS, MAX_SLIDES };
