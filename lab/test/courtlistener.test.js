// CourtListener connector: tools, MCP endpoint, tool loop. CourtListener itself is mocked; nothing here uses the network.
const assert = require('assert');
process.env.COURTLISTENER_TOKEN = 'test-token-not-real';
const cl = require('../courtlistener');
const agentTools = require('../agent-tools');
const structured = require('../structured');

const calls = [];
const http = async (req) => {
  calls.push(req);
  const u = new URL(req.url);
  assert.strictEqual(u.hostname, 'www.courtlistener.com', 'host is fixed');
  assert.strictEqual(req.headers.Authorization, 'Token test-token-not-real');
  const reply = j => ({ status: 200, type: 'application/json', text: JSON.stringify(j) });
  if (u.pathname === '/api/rest/v4/search/') return reply({ count: 2, results: [
    { caseName: 'Obergefell v. Hodges', court: 'Supreme Court', court_id: 'scotus', dateFiled: '2015-06-26', docketNumber: '14-556', citation: ['576 U.S. 644'], citeCount: 9999, cluster_id: 2812209, absolute_url: '/opinion/2812209/obergefell-v-hodges/', opinions: [{ snippet: 'the <mark>right</mark> to marry' }] },
    { caseName: 'Second', court_id: 'ca9', absolute_url: '/opinion/2/x/', opinions: [] }] });
  if (u.pathname === '/api/rest/v4/citation-lookup/') {
    const b = JSON.parse(req.body);
    if (b.text && /999 U\.S\. 999/.test(b.text)) return reply([{ citation: '999 U.S. 999', status: 404, error_message: 'Citation not found', clusters: [] }]);
    return reply([{ citation: '576 U.S. 644', status: 200, clusters: [{ id: 2812209, case_name: 'Obergefell v. Hodges', date_filed: '2015-06-26', absolute_url: '/opinion/2812209/o/', citations: [{ volume: 576, reporter: 'U.S.', page: '644' }] }] }]);
  }
  if (u.pathname === '/api/rest/v4/clusters/2812209/') return reply({ case_name: 'Obergefell v. Hodges', date_filed: '2015-06-26', citation_count: 5, citations: [{ volume: 576, reporter: 'U.S.', page: '644' }], sub_opinions: ['https://www.courtlistener.com/api/rest/v4/opinions/2812209/'], absolute_url: '/opinion/2812209/o/' });
  if (u.pathname === '/api/rest/v4/opinions/2812209/') return reply({ plain_text: 'A'.repeat(20000) });
  return { status: 404, type: '', text: '' };
};
const deps = { http };

(async () => {
  // search
  const s = await cl.runTool('courtlistener_search', { query: 'same-sex marriage', court: 'scotus', filed_after: '2015-01-01', order_by: 'most_cited', limit: 1 }, deps);
  assert.strictEqual(s.results.length, 1);
  assert.strictEqual(s.results[0].case_name, 'Obergefell v. Hodges');
  assert.strictEqual(s.results[0].url, 'https://www.courtlistener.com/opinion/2812209/obergefell-v-hodges/');
  assert.strictEqual(s.results[0].snippet, 'the right to marry', 'html is stripped');
  const su = new URL(calls[0].url);
  assert.strictEqual(su.searchParams.get('type'), 'o'); assert.strictEqual(su.searchParams.get('court'), 'scotus');
  assert.strictEqual(su.searchParams.get('order_by'), 'citeCount desc'); assert.strictEqual(su.searchParams.get('filed_after'), '2015-01-01');
  await assert.rejects(cl.runTool('courtlistener_search', { query: 'x', court: '../etc' }, deps), /court must be/);
  await assert.rejects(cl.runTool('courtlistener_search', { query: 'x', filed_after: 'yesterday' }, deps), /filed_after/);
  await assert.rejects(cl.runTool('courtlistener_search', { query: 'x', type: 'judges' }, deps), /type must be/);
  await assert.rejects(cl.runTool('courtlistener_search', {}, deps), /query is required/);

  // citation lookup
  const c = await cl.runTool('courtlistener_citation_lookup', { text: 'See Obergefell, 576 U.S. 644.' }, deps);
  assert.strictEqual(c.citations[0].status, 'found'); assert.strictEqual(c.citations[0].cases[0].citations[0], '576 U.S. 644');
  const bad = await cl.runTool('courtlistener_citation_lookup', { text: 'Fake v. Case, 999 U.S. 999' }, deps);
  assert.strictEqual(bad.citations[0].status, 'not_found');
  await assert.rejects(cl.runTool('courtlistener_citation_lookup', {}, deps), /either text/);

  // case + opinion text cap
  const k = await cl.runTool('courtlistener_get_case', { cluster_id: 2812209, max_chars: 600 }, deps);
  assert.strictEqual(k.opinion_text.length, 600); assert.strictEqual(k.opinion_text_truncated, true);
  const k2 = await cl.runTool('courtlistener_get_case', { cluster_id: 2812209, include_text: false }, deps);
  assert.strictEqual(k2.opinion_text, undefined);
  await assert.rejects(cl.runTool('courtlistener_get_case', { cluster_id: 'abc' }, deps), /cluster_id/);
  await assert.rejects(cl.runTool('courtlistener_get_case', { cluster_id: 5 }, deps), /Not found/);
  await assert.rejects(cl.runTool('nope', {}, deps), /Unknown tool/);

  // MCP
  const init = await cl.handleRpc({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-03-26' } }, deps);
  assert.strictEqual(init.result.protocolVersion, '2025-03-26'); assert(init.result.capabilities.tools);
  assert.strictEqual(await cl.handleRpc({ jsonrpc: '2.0', method: 'notifications/initialized' }, deps), null);
  const list = await cl.handleRpc({ jsonrpc: '2.0', id: 2, method: 'tools/list' }, deps);
  assert.deepStrictEqual(list.result.tools.map(t => t.name), ['courtlistener_search', 'courtlistener_citation_lookup', 'courtlistener_get_case']);
  assert(list.result.tools.every(t => t.inputSchema && t.inputSchema.type === 'object'));
  const call = await cl.handleRpc({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'courtlistener_search', arguments: { query: 'marriage' } } }, deps);
  assert.strictEqual(call.result.isError, false); assert(JSON.parse(call.result.content[0].text).results.length === 2);
  const err = await cl.handleRpc({ jsonrpc: '2.0', id: 4, method: 'tools/call', params: { name: 'courtlistener_get_case', arguments: { cluster_id: 'x' } } }, deps);
  assert.strictEqual(err.result.isError, true, 'tool failures come back as results');
  assert.strictEqual((await cl.handleRpc({ jsonrpc: '2.0', id: 5, method: 'tools/call', params: { name: 'zzz' } }, deps)).error.code, -32602);
  assert.strictEqual((await cl.handleRpc({ jsonrpc: '2.0', id: 6, method: 'bogus' }, deps)).error.code, -32601);
  assert.strictEqual((await cl.handleRpc({ nope: 1 }, deps)).error.code, -32600);

  // tool loop: the model asks for a search, gets the result, then answers
  const seen = [];
  let turn = 0;
  const callModel = async body => {
    seen.push(body); turn++;
    const text = turn === 1 ? '{"tool_calls":[{"name":"courtlistener_citation_lookup","arguments":{"text":"576 U.S. 644"}}]}' : 'Verified: Obergefell v. Hodges, 576 U.S. 644.';
    return { ok: true, status: 200, data: { content: [{ type: 'text', text }], usage: { input_tokens: 10, output_tokens: 5 } } };
  };
  const audit = [];
  const r = await agentTools.runToolLoop({ structured, tools: [], webSearch: false, extra: cl.loopTools(), requestBody: { messages: [{ role: 'user', content: 'Is 576 U.S. 644 real?' }], system: cl.INSTRUCTIONS }, call: callModel, deps, audit });
  assert.strictEqual(r.data.finish_reason, 'stop'); assert(/Verified/.test(r.data.content[0].text));
  assert.strictEqual(audit[0].tool, 'courtlistener_citation_lookup'); assert.strictEqual(audit[0].ok, true);
  assert(/courtlistener_search/.test(seen[0].system), 'tools are offered to the model');
  assert(JSON.stringify(seen[1].messages).includes('<tool_data>'), 'result is wrapped as untrusted data');

  // no token: clear error, no request made
  delete process.env.COURTLISTENER_TOKEN;
  const n = calls.length;
  await assert.rejects(cl.runTool('courtlistener_search', { query: 'x' }, deps), /COURTLISTENER_TOKEN/);
  assert.strictEqual(calls.length, n); assert.strictEqual(cl.configured(), false);
  console.log('courtlistener ok');
})().catch(e => { console.error(e); process.exit(1); });
