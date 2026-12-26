// Tell Bing (and so Copilot) now that the public pages changed. Run in the Render shell:  node scripts/indexnow.js
const ai = require('../aisearch');
const key = process.env.INDEXNOW_KEY, origin = (process.env.SITE_ORIGIN || 'https://corverxis.com').replace(/\/$/, '');
if (!ai.indexNowKeyOk(key)) { console.error('Set INDEXNOW_KEY (8 to 128 letters, digits or dashes) first.'); process.exit(1); }
ai.indexNow(new URL(origin).host, key, ai.PAGES.map(p => origin + (p.path === '/' ? '/' : p.path))).then(r => { console.log(JSON.stringify(r)); process.exit(r.ok ? 0 : 1); });
