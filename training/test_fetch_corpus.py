"""CPU test for fetch_corpus.py using a local mirror instead of Hugging Face."""
import gzip, json, os, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data_plan as dp
import fetch_corpus as fc


def write_jsonl(path, docs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        for d in docs:
            fh.write(json.dumps(d) + '\n')


class T(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.mirror = os.path.join(self.td.name, 'mirror')
        self.out = os.path.join(self.td.name, 'out')
        # 4 files of 100 docs; each doc 400 chars = 100 estimated tokens; 10,000 tokens per file
        for i in range(4):
            write_jsonl(os.path.join(self.mirror, 'x/web', 'data/f%d.jsonl' % i),
                        [{'text': 'a' * 400, 'license': 'cc-by-4.0' if j % 10 else 'cc-by-nc-4.0', 'language': 'English' if j % 2 else 'French'} for j in range(100)])
        self.plan, _ = dp.load_plan()
        self.spec = {'slice': 'general_text', 'source': 'TestSrc', 'repo': 'x/web', 'include': ['data/*.jsonl'], 'tokens_b': 15000 / 1e9,
                     'text_field': 'text', 'licence_field': 'license'}
        self.fetcher = fc.LocalFetcher(self.mirror)

    def tearDown(self):
        self.td.cleanup()

    def test_quota_drops_blocked_and_resume(self):
        os.makedirs(self.out)
        have = fc.fetch_source(self.spec, self.plan, self.fetcher, self.out, 4.0, log=lambda *_: None)
        # each file keeps 90 docs = 9,000 tokens; quota 15,000 is reached after the 2nd file
        self.assertEqual(have, 18000)
        st = fc.load_state(self.out)
        self.assertEqual(len(st['done']), 2)
        recs = [json.loads(l) for l in open(os.path.join(self.out, 'records', 'TestSrc.jsonl'))]
        self.assertTrue(any(r.get('dropped') and r['licence'] == 'cc-by-nc-4.0' for r in recs))
        part = os.path.join(self.out, 'text', 'TestSrc', 'part-00000.jsonl.gz')
        docs = [json.loads(l) for l in gzip.open(part, 'rt')]
        self.assertEqual(len(docs), 90)
        self.assertTrue(all(d['licence'] == 'cc-by-4.0' for d in docs))
        # running again does nothing more
        self.assertEqual(fc.fetch_source(self.spec, self.plan, self.fetcher, self.out, 4.0, log=lambda *_: None), 18000)
        self.assertEqual(len(fc.load_state(self.out)['done']), 2)
        # a larger quota resumes with the next files only
        spec2 = dict(self.spec, tokens_b=40000 / 1e9)
        self.assertEqual(fc.fetch_source(spec2, self.plan, self.fetcher, self.out, 4.0, log=lambda *_: None), 36000)
        self.assertEqual(len(fc.load_state(self.out)['done']), 4)
        # the audit sees the kept tokens and reports dropped ones without failing
        files = [os.path.join(self.out, 'records', 'TestSrc.jsonl')]
        n, got, cls, bad = dp.audit(files, self.plan)
        self.assertEqual(got['general_text'], 36000)
        self.assertEqual(sum(bad.values()), 0)
        self.assertGreater(sum(dp.audit.dropped.values()), 0)

    def test_where_filter(self):
        spec = dict(self.spec, where={'field': 'language', 'not_in': ['English']}, source='TestFr')
        os.makedirs(self.out)
        have = fc.fetch_source(spec, self.plan, self.fetcher, self.out, 4.0, log=lambda *_: None)
        self.assertTrue(0 < have < 18000)

    def test_cleared_source_keeps_blocked_licence(self):
        spec = dict(self.spec, source='GigaSpeech')
        os.makedirs(self.out)
        fc.fetch_source(spec, self.plan, self.fetcher, self.out, 4.0, log=lambda *_: None)
        recs = [json.loads(l) for l in open(os.path.join(self.out, 'records', 'GigaSpeech.jsonl'))]
        self.assertFalse(any(r.get('dropped') for r in recs))

    def test_missing_pattern_message(self):
        spec = dict(self.spec, include=['nope/*.parquet'])
        os.makedirs(self.out)
        with self.assertRaises(SystemExit) as c:
            fc.fetch_source(spec, self.plan, self.fetcher, self.out, 4.0, log=lambda *_: None)
        self.assertIn('no file in x/web matches', str(c.exception))

    def test_plan_quotas_add_up(self):
        self.assertEqual(fc.check_quotas(self.plan), [])
        self.assertEqual(fc.main(['plan']), 0)


if __name__ == '__main__':
    unittest.main()
