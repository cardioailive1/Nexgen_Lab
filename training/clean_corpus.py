"""Clean, deduplicate and decontaminate the text that fetch_corpus.py downloaded. This is the step fetch_corpus.py says is NOT DONE.

  python clean_corpus.py run --in corpus --out corpus_clean [--eval-sets 'evals/*.jsonl'] [--limit-files N]
  python clean_corpus.py status --out corpus_clean

Reads <in>/text/<source>/part-*.jsonl.gz (documents {"text", "source", "licence"}) and <in>/records/*.jsonl (to learn each source's slice), and writes
<out>/text/<source>/part-*.jsonl.gz, <out>/records/<source>.jsonl (the same record format, so `python data_plan.py audit <out>/records/*.jsonl` works
on the CLEANED corpus) and <out>/report.json (per source: documents in and out, tokens in and out, why documents were dropped, personal data replaced).

What it does, in this order, for every document:
  1. normalise (Unicode NFC, control characters removed, line endings unified).
  2. quality filters on prose slices (general_text, web_text, math_science, instructions; change with --prose-slices): length, mean word length, share of
     alphabetic words, symbol density, repeated lines, repeated word n-grams, and an English check by common-word share (--english-slices). Slices that are
     not prose (code, multilingual, ...) only get the length limits.
  3. personal data: e-mail addresses, phone numbers, IPv4 addresses, card numbers (Luhn-checked) and US social security numbers are replaced by placeholders;
     a document with more than --max-pii of them is dropped.
  4. exact duplicates (SHA-1 of the normalised text).
  5. near duplicates (MinHash over word 5-grams with banded lookup, then an estimated-similarity check against --dup-threshold).
  6. test-set removal: a document that shares a word 13-gram with any file given in --eval-sets is dropped.
Run with --seed to keep the hashing reproducible.

LIMITS, stated plainly:
  - The dedup tables live in this process's memory (about 100 bytes per kept document for the near-dup index). That is fine for hundreds of millions of
    documents per machine, not for a trillion tokens in one process: split the corpus by source or by hash range and run several processes, or use a
    distributed deduper. Duplicates BETWEEN such runs are not found.
  - The English check is a crude common-word test, not language identification. The personal-data rules are regular expressions: they find the patterns
    above and nothing else (no names, street addresses or free-text secrets). The quality thresholds are generic defaults, never tuned on this corpus.
  - Safety / toxicity filtering is not done here. Test-set removal only covers the files you pass in.
  - Tested on small synthetic data on a CPU. Speed at scale is unmeasured.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROSE = ('general_text', 'web_text', 'math_science', 'instructions')
STOP = set('the of and to in is that for it as with was on be by this are at from or an have not but they which you were their has one all we can her there been if more when will would who so no'.split())
_CTRL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
_EMAIL = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')
_PHONE = re.compile(r'(?<![\w.])(?:\+?\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?!\w)')
_IPV4 = re.compile(r'\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b')
_CARD = re.compile(r'\b(?:\d[ -]?){13,19}\b')
_SSN = re.compile(r'\b\d{3}-\d{2}-\d{4}\b')
_WORD = re.compile(r"[A-Za-z0-9']+|[^\sA-Za-z0-9']")


def normalise(text):
    text = unicodedata.normalize('NFC', text).replace('\r\n', '\n').replace('\r', '\n')
    return _CTRL.sub('', text)


def _luhn(digits):
    s, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            d = d - 9 if d > 9 else d
        s += d
        alt = not alt
    return s % 10 == 0


def scrub_pii(text):
    """Return (text with placeholders, Counter of what was replaced)."""
    n = Counter()

    def card(m):
        digits = re.sub(r'\D', '', m.group(0))
        if 13 <= len(digits) <= 19 and _luhn(digits):
            n['card'] += 1
            return '[CARD]'
        return m.group(0)
    text = _CARD.sub(card, text)
    for name, rx, ph in (('email', _EMAIL, '[EMAIL]'), ('ssn', _SSN, '[SSN]'), ('phone', _PHONE, '[PHONE]'), ('ip', _IPV4, '[IP]')):
        text, k = rx.subn(ph, text)
        if k:
            n[name] += k
    return text, n


def quality_problem(text, prose, english, a):
    """The reason a document fails the quality rules, or None."""
    n = len(text)
    if n < a.min_chars:
        return 'too_short'
    if n > a.max_chars:
        return 'too_long'
    if not prose:
        return None
    words = text.split()
    if len(words) < a.min_words:
        return 'too_few_words'
    mean = sum(len(w) for w in words) / len(words)
    if not (3 <= mean <= 10):
        return 'word_length'
    alpha = sum(1 for w in words if any(c.isalpha() for c in w)) / len(words)
    if alpha < a.min_alpha_words:
        return 'not_text'
    if (text.count('#') + text.count('...') + text.count('\u2026')) / len(words) > 0.1:
        return 'symbols'
    lines = [x.strip() for x in text.split('\n') if x.strip()]
    if len(lines) >= 5:
        c = Counter(lines)
        if sum(v for v in c.values() if v > 1) / len(lines) > a.max_repeated_lines:
            return 'repeated_lines'
    low = [w.lower() for w in words]
    if len(low) >= 20:
        grams = Counter(zip(low, low[1:]))
        if max(grams.values()) * 2 / len(low) > a.max_top_bigram:
            return 'repeated_ngrams'
    if english:
        if sum(1 for w in low if w.strip('.,;:!?"()') in STOP) / len(low) < a.min_stop_share:
            return 'not_english'
    return None


def shingles(text, k):
    w = [x.lower() for x in _WORD.findall(text) if x[0].isalnum()]
    return [' '.join(w[i:i + k]) for i in range(max(0, len(w) - k + 1))] or [' '.join(w)]


def _h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode('utf-8'), digest_size=8).digest(), 'little')


class NearDup:
    """MinHash signatures (numpy, universal hashing mod a Mersenne prime) with banded lookup; a candidate counts as a duplicate only if the estimated
    Jaccard similarity of the signatures is at least `threshold`."""
    P = (1 << 61) - 1

    def __init__(self, bands=14, rows=9, k=5, threshold=0.8, seed=1):
        rng = np.random.default_rng(seed)
        self.n = bands * rows
        self.a = rng.integers(1, 1 << 31, size=self.n, dtype=np.uint64)
        self.b = rng.integers(0, 1 << 31, size=self.n, dtype=np.uint64)
        self.bands, self.rows, self.k, self.threshold = bands, rows, k, threshold
        self.tables = [defaultdict(list) for _ in range(bands)]
        self.sigs = []

    def signature(self, text):
        h = np.array([_h64(s) & 0xFFFFFFFF for s in shingles(text, self.k)], dtype=np.uint64)
        return ((h[:, None] * self.a[None, :] + self.b[None, :]) % np.uint64(4294967291)).min(axis=0)

    def seen_or_add(self, text):
        sig = self.signature(text)
        keys = [hash(sig[i * self.rows:(i + 1) * self.rows].tobytes()) for i in range(self.bands)]
        cand = set()
        for t, key in zip(self.tables, keys):
            cand.update(t.get(key, ()))
        for c in cand:
            if float((self.sigs[c] == sig).mean()) >= self.threshold:
                return True
        idx = len(self.sigs)
        self.sigs.append(sig)
        for t, key in zip(self.tables, keys):
            t[key].append(idx)
        return False


def load_eval_grams(patterns, n, fields):
    grams, files = set(), 0
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            files += 1
            op = gzip.open if f.endswith('.gz') else open
            with op(f, 'rt', encoding='utf-8') as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        r = {'text': line}
                    for fld in fields:
                        v = r.get(fld) if isinstance(r, dict) else None
                        if isinstance(v, str):
                            grams.update(_h64(s) for s in shingles(v, n) if s.count(' ') + 1 >= n)
    return grams, files


def contaminated(text, grams, n):
    return bool(grams) and any(_h64(s) in grams for s in shingles(text, n) if s.count(' ') + 1 >= n)


def read_docs(path):
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'rt', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def source_slices(indir):
    m = {}
    for f in glob.glob(str(Path(indir) / 'records' / '*.jsonl')):
        for line in open(f, encoding='utf-8'):
            if line.strip():
                r = json.loads(line)
                m[r.get('source')] = r.get('slice')
    return m


def run(a):
    indir, out = Path(a.indir), Path(a.out)
    slices = source_slices(indir)
    prose_slices, english_slices = set(a.prose_slices.split(',')), set(a.english_slices.split(','))
    grams, nfiles = load_eval_grams(a.eval_sets or [], a.contam_n, a.eval_fields.split(','))
    if a.eval_sets and not nfiles:
        raise SystemExit('--eval-sets matched no file: ' + ', '.join(a.eval_sets))
    exact, near = set(), NearDup(a.bands, a.rows, a.shingle, a.dup_threshold, a.seed)
    report = {'sources': {}, 'eval_files': nfiles, 'eval_grams': len(grams), 'settings': {k: v for k, v in vars(a).items() if k not in ('cmd',)}}
    srcs = sorted(p for p in (indir / 'text').iterdir() if p.is_dir())
    for sd in srcs:
        files = sorted(sd.glob('part-*.jsonl*'))
        if a.limit_files:
            files = files[:a.limit_files]
        rep = {'docs_in': 0, 'docs_out': 0, 'tokens_in': 0, 'tokens_out': 0, 'dropped': Counter(), 'pii_replaced': Counter(), 'files': 0}
        (out / 'text' / sd.name).mkdir(parents=True, exist_ok=True)
        (out / 'records').mkdir(parents=True, exist_ok=True)
        recs, src_name = [], None
        for fi, f in enumerate(files):
            kept = Counter()                                           # licence -> tokens kept from this file
            dest = out / 'text' / sd.name / ('part-%05d.jsonl.gz' % fi)
            n_out = 0
            with gzip.open(dest, 'wt', encoding='utf-8') as w:
                for d in read_docs(f):
                    rep['docs_in'] += 1
                    src_name = src_name or d.get('source')
                    raw = d.get('text') or ''
                    rep['tokens_in'] += len(raw) / a.chars_per_token
                    sl = slices.get(d.get('source'), None)
                    prose = sl in prose_slices if sl else True
                    text = normalise(raw).strip()
                    why = quality_problem(text, prose, sl in english_slices if sl else prose, a)
                    if why:
                        rep['dropped'][why] += 1
                        continue
                    text, pii = scrub_pii(text)
                    if sum(pii.values()) > a.max_pii:
                        rep['dropped']['too_much_personal_data'] += 1
                        continue
                    key = hashlib.sha1(' '.join(text.lower().split()).encode('utf-8')).digest()
                    if key in exact:
                        rep['dropped']['exact_duplicate'] += 1
                        continue
                    if contaminated(text, grams, a.contam_n):
                        rep['dropped']['shares_text_with_eval_set'] += 1
                        continue
                    if near.seen_or_add(text):
                        rep['dropped']['near_duplicate'] += 1
                        continue
                    exact.add(key)
                    rep['pii_replaced'].update(pii)
                    d = dict(d, text=text)
                    w.write(json.dumps(d, ensure_ascii=False) + '\n')
                    n_out += 1
                    rep['docs_out'] += 1
                    t = len(text) / a.chars_per_token
                    rep['tokens_out'] += t
                    kept[d.get('licence') or '(none)'] += t
            rep['files'] += 1
            if n_out == 0:
                dest.unlink()
            for lic, t in kept.items():                                # one record per (file, licence): what `data_plan.py audit` reads
                recs.append({'slice': slices.get(src_name), 'source': src_name or sd.name, 'licence': lic, 'tokens': int(t), 'file': f.name})
        with open(out / 'records' / (sd.name + '.jsonl'), 'w', encoding='utf-8') as rf:
            for r in recs:
                rf.write(json.dumps(r) + '\n')
        rep['dropped'], rep['pii_replaced'] = dict(rep['dropped']), dict(rep['pii_replaced'])
        rep['tokens_in'], rep['tokens_out'] = int(rep['tokens_in']), int(rep['tokens_out'])
        report['sources'][sd.name] = rep
    json.dump(report, open(out / 'report.json', 'w'), indent=1)
    show(report)
    return report


def show(report):
    print('cleaned corpus (tokens are characters / chars-per-token estimates, not tokenizer counts)')
    tin = tout = 0
    for name, r in report['sources'].items():
        tin += r['tokens_in']; tout += r['tokens_out']
        why = ', '.join('%s %d' % kv for kv in sorted(r['dropped'].items(), key=lambda kv: -kv[1])) or 'nothing dropped'
        print('  %-28s %8d -> %-8d docs   %.4f B -> %.4f B tokens   dropped: %s%s' % (
            name, r['docs_in'], r['docs_out'], r['tokens_in'] / 1e9, r['tokens_out'] / 1e9, why,
            ('   personal data replaced: ' + ', '.join('%s %d' % kv for kv in r['pii_replaced'].items())) if r['pii_replaced'] else ''))
    print('  total: %.4f B -> %.4f B tokens kept' % (tin / 1e9, tout / 1e9))
    if not report.get('eval_files'):
        print('  NOTE: no --eval-sets were given, so NO test-set removal was done.')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'status'])
    ap.add_argument('--in', dest='indir', default='corpus')
    ap.add_argument('--out', default='corpus_clean')
    ap.add_argument('--eval-sets', nargs='*', help='jsonl files (globs) whose text must not appear in the corpus')
    ap.add_argument('--eval-fields', default='text,prompt,question,answer,input,output,context,target')
    ap.add_argument('--contam-n', type=int, default=13, help='word n-gram length for test-set removal')
    ap.add_argument('--prose-slices', default=','.join(PROSE))
    ap.add_argument('--english-slices', default=','.join(PROSE))
    ap.add_argument('--min-chars', type=int, default=200)
    ap.add_argument('--max-chars', type=int, default=2_000_000)
    ap.add_argument('--min-words', type=int, default=30)
    ap.add_argument('--min-alpha-words', type=float, default=0.8)
    ap.add_argument('--min-stop-share', type=float, default=0.08)
    ap.add_argument('--max-repeated-lines', type=float, default=0.3)
    ap.add_argument('--max-top-bigram', type=float, default=0.2)
    ap.add_argument('--max-pii', type=int, default=20)
    ap.add_argument('--dup-threshold', type=float, default=0.8)
    ap.add_argument('--bands', type=int, default=14)
    ap.add_argument('--rows', type=int, default=9)
    ap.add_argument('--shingle', type=int, default=5)
    ap.add_argument('--chars-per-token', type=float, default=4.0)
    ap.add_argument('--limit-files', type=int, default=0)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == 'status':
        p = Path(a.out) / 'report.json'
        if not p.exists():
            raise SystemExit('no report in %s: run `clean_corpus.py run` first' % a.out)
        show(json.load(open(p)))
        return
    if not (Path(a.indir) / 'text').is_dir():
        raise SystemExit('%s/text does not exist: run fetch_corpus.py first' % a.indir)
    run(a)


if __name__ == '__main__':
    main()
