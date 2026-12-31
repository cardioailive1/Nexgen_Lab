"""CPU test for clean_corpus.py on a small synthetic corpus. Run: python3 test_clean_corpus.py
Proves each rule does what it says on examples built to trigger it. Says nothing about quality on real web text or about speed at scale."""
import gzip
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import clean_corpus as cc

H = Path(__file__).parent
random.seed(4)
WORDS = ('the river carried small boats past the old stone bridge while people on the shore watched and talked about the weather and the harvest of the year '
         'that had been good for most of the farmers in the valley and their families who gathered every evening to share bread and stories').split()


def prose(n, seed):
    r = random.Random(seed)
    return ' '.join(r.choice(WORDS) + ('.' if r.random() < 0.08 else '') for _ in range(n))


def write(path, docs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for d in docs:
            f.write(json.dumps(d) + '\n')


def test_units():
    t, n = cc.scrub_pii('mail bob.smith@example.com or call (415) 555-0134, host 192.168.1.20, card 4111 1111 1111 1111, id 123-45-6789, not a card 1234 5678 9012 3456.')
    assert '[EMAIL]' in t and '[PHONE]' in t and '[IP]' in t and '[CARD]' in t and '[SSN]' in t and '1234 5678 9012 3456' in t, t
    assert n['email'] == 1 and n['card'] == 1 and n['ssn'] == 1
    nd = cc.NearDup(seed=2)
    a = prose(400, 1)
    b = a.replace('river', 'stream', 3)                                   # a few words changed
    assert not nd.seen_or_add(a) and nd.seen_or_add(b) and not nd.seen_or_add(prose(400, 2))
    print('ok personal data patterns (card numbers are Luhn-checked) and MinHash near-duplicate detection')


def test_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, lic = 'Demo Web', 'odc-by'
        base = prose(300, 10)
        docs = {
            'good1': prose(300, 11),
            'good2': prose(300, 12),
            'exact': None,                                                 # copy of good1
            'near': None,                                                  # good2 with 2 words changed
            'short': 'too short to keep.',
            'junk': ' '.join(['#$%&*'] * 300),
            'spanish': ' '.join(['el rapido zorro marron salta sobre el perro perezoso en la casa grande'] * 30),
            'loop': '\n'.join(['click here to subscribe to our newsletter today'] * 20) + '\n' + prose(100, 13),
            'pii': prose(200, 14) + ' write to jane.doe@example.com now.',
            'pii_heavy': ' '.join('user%d@example.org' % i for i in range(60)) + ' ' + prose(200, 15),
            'evalhit': prose(150, 16) + ' the eval sentence that must never appear inside any training document at all ' + prose(150, 17),
        }
        docs['exact'] = docs['good1']
        docs['near'] = docs['good2'].replace('river', 'stream', 2)
        write(tmp / 'in/text/Demo_Web/part-00000.jsonl.gz', [{'text': v, 'source': src, 'licence': lic} for v in docs.values()])
        (tmp / 'in/records').mkdir(parents=True)
        (tmp / 'in/records/Demo_Web.jsonl').write_text(json.dumps({'slice': 'web_text', 'source': src, 'licence': lic, 'tokens': 1000, 'file': 'x'}) + '\n')
        write(tmp / 'in/text/Code_Src/part-00000.jsonl.gz', [{'text': 'def f(x):\n    return x * 2\n' * 12, 'source': 'Code Src', 'licence': 'mit'}])
        (tmp / 'in/records/Code_Src.jsonl').write_text(json.dumps({'slice': 'code', 'source': 'Code Src', 'licence': 'mit', 'tokens': 100, 'file': 'x'}) + '\n')
        (tmp / 'evals').mkdir()
        (tmp / 'evals/test.jsonl').write_text(json.dumps({'question': 'Is it true that the eval sentence that must never appear inside any training document at all?'}) + '\n')
        r = subprocess.run([sys.executable, 'clean_corpus.py', 'run', '--in', str(tmp / 'in'), '--out', str(tmp / 'out'), '--eval-sets', str(tmp / 'evals/*.jsonl'), '--contam-n', '10'],
                           cwd=H, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        rep = json.load(open(tmp / 'out/report.json'))['sources']
        w = rep['Demo_Web']
        d = w['dropped']
        assert w['docs_in'] == 11 and w['docs_out'] == 3, (w, r.stdout)
        for reason in ('exact_duplicate', 'near_duplicate', 'too_short', 'not_text', 'not_english', 'repeated_lines', 'too_much_personal_data', 'shares_text_with_eval_set'):
            assert d.get(reason, 0) == 1, (reason, d)
        assert w['pii_replaced'] == {'email': 1}, w['pii_replaced']
        out_docs = [json.loads(x) for x in gzip.open(tmp / 'out/text/Demo_Web/part-00000.jsonl.gz', 'rt')]
        assert len(out_docs) == 3 and any('[EMAIL]' in x['text'] for x in out_docs) and not any('@' in x['text'] for x in out_docs)
        assert rep['Code_Src']['docs_out'] == 1 and not rep['Code_Src']['dropped']          # code is not judged as prose or English
        recs = [json.loads(x) for x in open(tmp / 'out/records/Demo_Web.jsonl')]
        assert recs and recs[0]['slice'] == 'web_text' and recs[0]['source'] == src and recs[0]['licence'] == lic and recs[0]['tokens'] > 0
        # the cleaned records feed the existing audit
        a = subprocess.run([sys.executable, 'data_plan.py', 'audit', str(tmp / 'out/records/Demo_Web.jsonl'), str(tmp / 'out/records/Code_Src.jsonl')], cwd=H, capture_output=True, text=True)
        assert '2 records' in a.stdout and 'NEEDS_DECISION: source \'Demo Web\'' in a.stdout, a.stdout + a.stderr      # a source that is not in the plan is flagged, not silently accepted
        s = subprocess.run([sys.executable, 'clean_corpus.py', 'status', '--out', str(tmp / 'out')], cwd=H, capture_output=True, text=True)
        assert s.returncode == 0 and 'Demo_Web' in s.stdout
        # without eval sets the tool says so
        r2 = subprocess.run([sys.executable, 'clean_corpus.py', 'run', '--in', str(tmp / 'in'), '--out', str(tmp / 'out2')], cwd=H, capture_output=True, text=True)
        assert 'NO test-set removal' in r2.stdout
        r3 = subprocess.run([sys.executable, 'clean_corpus.py', 'run', '--in', str(tmp / 'in'), '--out', str(tmp / 'out3'), '--eval-sets', str(tmp / 'nope/*.jsonl')], cwd=H, capture_output=True, text=True)
        assert r3.returncode != 0 and 'matched no file' in (r3.stdout + r3.stderr)
    print('ok clean_corpus run: exact and near duplicates, short, junk, non-English, looping, personal data, test-set overlap all dropped or scrubbed; code left alone; records feed data_plan audit')


if __name__ == '__main__':
    test_units()
    test_end_to_end()
    print('ALL PASS')
