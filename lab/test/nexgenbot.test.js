// NexgenBOT: the index finds the right passage, and says "I don't know" when there is none.
const assert = require('assert');
const path = require('path');
const bot = require('../nexgenbot').create({
  staticDir: path.join(__dirname, '..', 'static'), productDir: path.join(__dirname, '..', '..', 'product'), kbDir: path.join(__dirname, '..', 'kb'),
  callModel: null, log: { log() {}, warn() {} },
});
(async () => {
  const st = bot.stats(); assert(st.passages > 30, 'indexed ' + st.passages); assert(st.sources.includes('kb'));
  const top = (q) => { const r = bot.search(q, 1)[0]; return r ? r.c.text : ''; };
  assert(/\$20/.test(top('how much is the Pro plan')), 'pro price');
  assert(/\$100/.test(top('what does the Max plan cost')), 'max price');
  assert(/x-api-key|API Keys/i.test(top('how do I get an API key')), 'api key');
  assert(/coming soon|hosting/i.test(top('is NexGen Ultra available')), 'ultra');
  assert(/not been trained|1B proof/i.test(top('has Axiom Core been trained')), 'axiom');
  let r = await bot.ask('how much is the Pro plan'); assert(r.answered && /\$20/.test(r.answer) && r.sources.length, 'answered');
  r = await bot.ask('what is the weather in paris tomorrow'); assert(!r.answered && /support@corverxis\.com/.test(r.answer), 'unanswered');
  assert(bot.stats().unanswered === 1);
  r = await bot.ask('x'); assert(!r.ok);
  console.log('nexgenbot ok,', st.passages, 'passages');
})().catch(e => { console.error(e); process.exit(1); });
