'use strict';
// The NexGen Console's front page on its own address (nexgenaiconsole.com): what the Console does, every plan and price,
// and buttons that open sign-up. Plans are read from the Console's own NX_PLANS list, so the prices here always match it.
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const esc = (t) => String(t ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

/** The plan list from console.html (var NX_PLANS = [...]). It is our own file, read in a sandbox with nothing in reach. */
function plansFrom(consoleHtml) {
  const ps = consoleHtml.indexOf('var NX_PLANS = ['); if (ps < 0) return [];
  const pe = consoleHtml.indexOf('];', ps); if (pe < 0) return [];
  try {
    const list = vm.runInNewContext(`(${consoleHtml.slice(ps + 'var NX_PLANS = '.length, pe + 1)})`, Object.create(null), { timeout: 200 });
    return Array.isArray(list) ? JSON.parse(JSON.stringify(list)).filter((p) => p && p.id && p.name) : []; // plain objects, not the sandbox's
  } catch { return []; }
}

/** Where each plan's button goes: the Console's sign-up form, carrying the paid plan so the Console can finish the upgrade. */
const signupHref = (id) => `/console?signup=1${['pro', 'max', 'ultra'].includes(id) ? `&plan=${id}` : ''}`;
const buttonText = (p) => (p.id === 'free' ? 'Start free' : `Choose ${p.name}`);

function planCards(plans) {
  return plans.map((p) => `
      <article class="plan${p.id === 'max' ? ' pick' : ''}" style="--c:${/^#[0-9a-f]{3,8}$/i.test(p.color || '') ? p.color : '#05D2FD'}">
        <h3>${esc(p.name)}</h3>
        <p class="price">${esc(p.price)}<span>${esc(p.per || '')}</span></p>
        <p class="sub">${p.sub ? esc(p.sub) : '&nbsp;'}</p>
        <p class="tag">${esc(p.tag || '')}</p>
        <ul>${(p.items || []).map((i) => `<li>${esc(i)}</li>`).join('')}</ul>
        <a class="btn ${p.id === 'free' ? 'btn-g' : 'btn-p'}" href="${signupHref(p.id)}">${esc(buttonText(p))}</a>
      </article>`).join('');
}

/** Pricing data for search engines and AI search, from the same plans. */
function offersLd(plans) {
  const offers = plans.map((p) => { const n = Number(String(p.price).replace(/[^0-9.]/g, '')); return Number.isFinite(n) ? { '@type': 'Offer', name: p.name, price: n.toFixed(2), priceCurrency: 'USD', ...(p.per ? { description: `${p.price}${p.per}${p.sub ? `; ${p.sub}` : ''}` } : {}) } : null; }).filter(Boolean);
  return JSON.stringify({ '@context': 'https://schema.org', '@type': 'SoftwareApplication', name: 'NexGen Console', applicationCategory: 'DeveloperApplication', operatingSystem: 'Web', publisher: { '@type': 'Organization', name: 'Corverxis Technologies', url: 'https://corverxis.com' }, offers }).replace(/</g, '\\u003c');
}

/** The finished page. */
function render({ staticDir }) {
  const tpl = fs.readFileSync(path.join(__dirname, 'pages', 'console-home.html'), 'utf8');
  const plans = plansFrom(fs.readFileSync(path.join(staticDir, 'console.html'), 'utf8'));
  return tpl.replace('<!--NX_PLAN_CARDS-->', plans.length ? planCards(plans) : '<p class="note">See the plans after you sign in.</p>').replace('<!--NX_OFFERS_LD-->', offersLd(plans));
}

module.exports = { plansFrom, planCards, signupHref, offersLd, render };
