// Company financial data for agents (e.g. the Financial Analyst): SEC EDGAR "company facts".
// Free, no API key. EDGAR asks every client to identify itself in the User-Agent (set SEC_USER_AGENT on the server).
'use strict';

const UA = () => process.env.SEC_USER_AGENT || 'Corverxis NexGen Console (support@corverxis.com)';
const TICKERS_URL = 'https://www.sec.gov/files/company_tickers.json';
const FACTS_URL = cik => `https://data.sec.gov/api/xbrl/companyfacts/CIK${String(cik).padStart(10, '0')}.json`;

// metric -> candidate us-gaap concepts (first with the most recent annual data wins), and how to read it.
const METRICS = [
  { key: 'Revenue',              concepts: ['Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax', 'RevenueFromContractWithCustomerIncludingAssessedTax', 'SalesRevenueNet'], flow: true },
  { key: 'Operating income',     concepts: ['OperatingIncomeLoss'], flow: true },
  { key: 'Net income',           concepts: ['NetIncomeLoss', 'ProfitLoss'], flow: true },
  { key: 'Diluted EPS (USD)',    concepts: ['EarningsPerShareDiluted'], flow: true, unit: 'USD/shares', raw: true },
  { key: 'Operating cash flow',  concepts: ['NetCashProvidedByUsedInOperatingActivities'], flow: true },
  { key: 'Capital expenditure',  concepts: ['PaymentsToAcquirePropertyPlantAndEquipment'], flow: true },
  { key: 'Total assets',         concepts: ['Assets'], flow: false },
  { key: 'Total liabilities',    concepts: ['Liabilities'], flow: false },
  { key: "Shareholders' equity", concepts: ['StockholdersEquity', 'StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest'], flow: false },
  { key: 'Cash and equivalents', concepts: ['CashAndCashEquivalentsAtCarryingValue'], flow: false },
  { key: 'Long-term debt',       concepts: ['LongTermDebtNoncurrent', 'LongTermDebt'], flow: false },
];

const DAY = 86400000;
function annualSeries(facts, metric, years) {
  const gaap = (facts && facts.facts && facts.facts['us-gaap']) || {};
  const unitName = metric.unit || 'USD';
  let best = null;
  for (const concept of metric.concepts) {
    const rows = gaap[concept] && gaap[concept].units && gaap[concept].units[unitName];
    if (!Array.isArray(rows)) continue;
    const byEnd = new Map();
    for (const r of rows) {
      if (!r || !r.end || typeof r.val !== 'number') continue;
      if (!/^10-K/.test(r.form || '') || r.fp !== 'FY') continue;
      if (metric.flow) {                      // flow items must cover about one year
        if (!r.start) continue;
        const days = (Date.parse(r.end) - Date.parse(r.start)) / DAY;
        if (!(days >= 340 && days <= 380)) continue;
      }
      const prev = byEnd.get(r.end);
      if (!prev || (r.filed || '') > (prev.filed || '')) byEnd.set(r.end, r);   // latest filing wins (restatements)
    }
    if (!byEnd.size) continue;
    const series = [...byEnd.values()].sort((a, b) => a.end < b.end ? 1 : -1).slice(0, years);
    if (!best || series[0].end > best[0].end) best = series;
  }
  return best;
}

const fmt = (v, raw) => raw ? v.toFixed(2) : (v / 1e6).toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const pct = (a, b) => (b && isFinite(a / b)) ? ((a / b) * 100).toFixed(1) + '%' : null;

// Pure: EDGAR company-facts JSON -> compact text the model can use. Tested with fixtures.
function summarizeFacts(facts, ticker, opts = {}) {
  const years = opts.years || 4;
  const lines = [];
  const by = {};
  for (const m of METRICS) {
    const s = annualSeries(facts, m, years);
    if (!s) continue;
    by[m.key] = s;
    lines.push(`${m.key}: ` + s.map(r => `FYE ${r.end} ${fmt(r.val, m.raw)}`).join('; '));
  }
  if (!lines.length) return null;
  const derived = [];
  const rev = by['Revenue'], ni = by['Net income'], oi = by['Operating income'], ocf = by['Operating cash flow'], capex = by['Capital expenditure'];
  const liab = by['Total liabilities'], eq = by["Shareholders' equity"];
  if (rev && rev.length > 1 && rev[1].val) derived.push(`Revenue growth (latest year): ${pct(rev[0].val - rev[1].val, rev[1].val)}`);
  if (rev && ni && rev[0].end === ni[0].end) derived.push(`Net margin (latest): ${pct(ni[0].val, rev[0].val)}`);
  if (rev && oi && rev[0].end === oi[0].end) derived.push(`Operating margin (latest): ${pct(oi[0].val, rev[0].val)}`);
  if (ocf && capex && ocf[0].end === capex[0].end) derived.push(`Free cash flow (latest, operating cash flow minus capex): ${fmt(ocf[0].val - capex[0].val)}`);
  if (liab && eq && liab[0].end === eq[0].end && eq[0].val) derived.push(`Liabilities to equity (latest): ${(liab[0].val / eq[0].val).toFixed(2)}x`);
  const name = facts.entityName || ticker;
  const head = `SEC EDGAR annual (10-K) data for ${name} (${String(ticker).toUpperCase()}, CIK ${String(facts.cik).padStart(10, '0')}). Amounts in USD millions unless stated; latest year first.`;
  const foot = `Source: SEC EDGAR company facts, retrieved ${opts.today || new Date().toISOString().slice(0, 10)}. As reported by the company; verify before relying on it.`;
  return [head, ...lines, ...(derived.length ? ['Derived: ' + derived.join('; ')] : []), foot].join('\n');
}

let tickerCache = { at: 0, map: null };
async function cikForTicker(ticker, fetchImpl = fetch) {
  if (!tickerCache.map || Date.now() - tickerCache.at > 24 * 3600 * 1000) {
    const r = await fetchImpl(TICKERS_URL, { headers: { 'User-Agent': UA(), 'Accept': 'application/json' } });
    if (!r.ok) throw new Error(`SEC ticker list unavailable (HTTP ${r.status})`);
    const j = await r.json();
    const map = new Map();
    for (const k of Object.keys(j)) map.set(String(j[k].ticker).toUpperCase(), { cik: j[k].cik_str, title: j[k].title });
    tickerCache = { at: Date.now(), map };
  }
  return tickerCache.map.get(String(ticker).toUpperCase()) || null;
}

async function buildSecSummary(ticker, fetchImpl = fetch) {
  const hit = await cikForTicker(ticker, fetchImpl);
  if (!hit) return { error: `No SEC-registered company found for ticker "${ticker}". Only US-listed companies that file with the SEC are covered.` };
  const r = await fetchImpl(FACTS_URL(hit.cik), { headers: { 'User-Agent': UA(), 'Accept': 'application/json' } });
  if (!r.ok) return { error: `SEC returned HTTP ${r.status} for ${ticker}.` };
  const facts = await r.json();
  const text = summarizeFacts(facts, ticker);
  if (!text) return { error: `${hit.title} has no annual 10-K financial data in SEC EDGAR (it may be a foreign filer or a new registrant).` };
  return { text, company: hit.title, cik: hit.cik };
}

module.exports = { summarizeFacts, buildSecSummary, cikForTicker, annualSeries, METRICS };
