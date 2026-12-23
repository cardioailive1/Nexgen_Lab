"""CPU test for data_plan.py: the plan adds up, licence classes, and an audit that counts only allowed records."""
import json, os, subprocess, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data_plan as dp


class T(unittest.TestCase):
    def test_plan_adds_up(self):
        plan, problems = dp.load_plan()
        self.assertEqual(problems, [])
        self.assertEqual(sum(s['tokens_b'] for s in plan['slices']), 110)
        self.assertEqual(plan['status'], 'plan_only')

    def test_licence_classes(self):
        plan, _ = dp.load_plan()
        for lic, want in [('CC0-1.0', 'allowed'), (' MIT ', 'allowed'), ('cc-by-sa-4.0', 'needs_decision'), ('cc-by-nc-4.0', 'blocked'),
                          ('cc-by-nd-4.0', 'blocked'), ('', 'blocked'), (None, 'blocked'), ('some-custom', 'blocked')]:
            self.assertEqual(dp.licence_class(lic, plan), want, lic)
        self.assertEqual(dp.licence_class('cc-by-nc-4.0', plan, 'Emilia'), 'cleared')

    def test_audit_counts_only_allowed(self):
        plan, _ = dp.load_plan()
        recs = [dict(slice='code', source='a', licence='mit', tokens=1000), dict(slice='code', source='b', licence='gpl-3.0', tokens=500),
                dict(slice='speech', source='c', licence='cc-by-nc-4.0', tokens=70), dict(slice='speech', source='GigaSpeech', licence='cc-by-nc-4.0', tokens=30), dict(slice='nope', source='d', licence='mit', tokens=5)]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.jsonl')
            with open(p, 'w') as fh:
                fh.write('\n'.join(json.dumps(r) for r in recs) + '\n')
            n, got, cls, bad = dp.audit([p], plan)
            self.assertEqual(n, 5)
            self.assertEqual(got['code'], 1000)
            self.assertEqual(got['speech'], 30)
            self.assertEqual(sum(bad.values()), 570)
            r = subprocess.run([sys.executable, os.path.join(HERE, 'data_plan.py'), 'audit', p], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1)
            self.assertIn('BLOCKED', r.stdout)
            self.assertIn('NEEDS_DECISION', r.stdout)

    def test_lab_card_matches_plan(self):
        plan, _ = dp.load_plan()
        src = open(os.path.join(HERE, '..', 'lab', 'static', 'behavior-lab-ui.js'), encoding='utf-8').read()
        blob = src.split('// DATA_PLAN_BEGIN')[1].split('// DATA_PLAN_END')[0]
        card = json.loads(blob[blob.index('{'):blob.rindex('}') + 1])
        self.assertEqual(card['total'], plan['total_tokens_b'])
        self.assertEqual([(x[0], x[1]) for x in card['slices']], [(s['name'], s['tokens_b']) for s in plan['slices']])

    def test_cli_check(self):
        r = subprocess.run([sys.executable, os.path.join(HERE, 'data_plan.py'), 'check'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('OK', r.stdout)
        self.assertIn('11.7 M pictures', r.stdout)


if __name__ == '__main__':
    unittest.main()
