"""Check the Axiom Core data plan and audit a built corpus against it.

  python data_plan.py check                       # the plan adds up to its total; lists slices, sources, licence rules
  python data_plan.py audit records/*.jsonl       # per-slice tokens vs target, and any document whose licence is not allowed

A record file has one JSON object per line: {"slice": "code", "source": "Common Pile code", "licence": "mit", "tokens": 1234}.
Write one record per document (or per batch of documents with the same source and licence) while preparing data; the same records
feed the public training-content summary the EU AI Act asks of general-purpose models. Licence names are lower-cased and trimmed.
Anything not on the allowed list is counted as blocked or as needing a decision, never silently accepted, except records whose source is listed in cleared_by_counsel in the plan. This script reads records; it
does not download or check the data itself, and it is not legal advice.
"""
import argparse
import glob
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

PLAN = Path(__file__).with_name('data_plan_ax100b.yaml')


def load_plan(path=PLAN):
    plan = yaml.safe_load(open(path, encoding='utf-8'))
    problems = []
    names = [s['name'] for s in plan['slices']]
    total = sum(s['tokens_b'] for s in plan['slices'])
    if abs(total - plan['total_tokens_b']) > 1e-9:
        problems.append('slices add up to %s B, plan says %s B' % (total, plan['total_tokens_b']))
    if len(set(names)) != len(names):
        problems.append('duplicate slice names')
    for s in plan['sources']:
        if s['slice'] not in names:
            problems.append('source %r points at unknown slice %r' % (s['name'], s['slice']))
    for s in names:
        if not any(x['slice'] == s for x in plan['sources']):
            problems.append('slice %r has no source' % s)
    return plan, problems


def licence_class(licence, plan, source=None):
    """'cleared' (source cleared by counsel), 'allowed', 'needs_decision' or 'blocked' for one record."""
    if source and source.strip().lower() in {x.lower() for x in plan.get('cleared_by_counsel') or []}:
        return 'cleared'
    lic = (licence or '').strip().lower()
    if not lic:
        return 'blocked'
    if lic in plan['licences']['allowed']:
        return 'allowed'
    if lic in plan['licences']['needs_decision']:
        return 'needs_decision'
    return 'blocked'


def _open(p):
    return gzip.open(p, 'rt', encoding='utf-8') if str(p).endswith('.gz') else open(p, encoding='utf-8')


def audit(files, plan):
    got = defaultdict(float)
    cls = defaultdict(lambda: defaultdict(float))
    bad = defaultdict(float)
    dropped = defaultdict(float)
    n = 0
    for f in files:
        with _open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                n += 1
                t = float(r.get('tokens', 0))
                if r.get('dropped'):          # written by fetch_corpus.py for documents it did NOT keep: informational, not in the corpus
                    dropped[(r.get('source', '?'), (r.get('licence') or '(none)'))] += t
                    continue
                c = licence_class(r.get('licence'), plan, r.get('source'))
                cls[r.get('slice', '?')][c] += t
                if c in ('allowed', 'cleared'):
                    got[r.get('slice', '?')] += t
                else:
                    bad[(r.get('source', '?'), (r.get('licence') or '(none)'), c)] += t
    audit.dropped = dropped
    return n, got, cls, bad


def cmd_check(plan, problems):
    print('Axiom Core data plan (%s): %s B tokens, status %s' % (plan['model'], plan['total_tokens_b'], plan['status']))
    for s in plan['slices']:
        print('  %-14s %5.1f B  %5.1f%%' % (s['name'], s['tokens_b'], 100 * s['tokens_b'] / plan['total_tokens_b']))
    a = plan['assumptions']
    img = [s for s in plan['slices'] if s['name'] == 'images'][0]['tokens_b'] * 1e9 / a['image_tokens_each']
    sp = [s for s in plan['slices'] if s['name'] == 'speech'][0]['tokens_b'] * 1e9 / a['speech_positions_per_second'] / 3600
    print('  images: about %.1f M pictures at %d tokens each; speech: about %.0f hours at %s positions/s (assumptions, confirm in the model code)'
          % (img / 1e6, a['image_tokens_each'], sp, a['speech_positions_per_second']))
    print('  sources: %d planned; cleared by counsel (per the user, clearance not seen): %s' % (len(plan['sources']), ', '.join(plan.get('cleared_by_counsel') or ['none'])))
    print('  allowed licences: ' + ', '.join(plan['licences']['allowed']))
    print('  need a decision: ' + ', '.join(plan['licences']['needs_decision']))
    for p in problems:
        print('PROBLEM: ' + p)
    print('OK' if not problems else 'FAILED')
    return 0 if not problems else 1


def cmd_audit(files, plan):
    n, got, cls, bad = audit(files, plan)
    print('%d records' % n)
    worst = 0
    for s in plan['slices']:
        tgt = s['tokens_b'] * 1e9
        g = got.get(s['name'], 0.0)
        extra = {k: v for k, v in cls.get(s['name'], {}).items() if k not in ('allowed', 'cleared')}
        print('  %-14s allowed %8.3f B of %5.1f B (%5.1f%%)%s' % (s['name'], g / 1e9, s['tokens_b'], 100 * g / tgt,
              ('   NOT COUNTED: ' + ', '.join('%s %.3f B' % (k, v / 1e9) for k, v in sorted(extra.items()))) if extra else ''))
    unknown = [k for k in cls if k not in {s['name'] for s in plan['slices']}]
    for k in unknown:
        print('  unknown slice %r: %.3f B tokens not counted' % (k, sum(cls[k].values()) / 1e9))
    for (src, lic, c), v in sorted(bad.items(), key=lambda x: -x[1]):
        print('  %s: source %r licence %r, %.3f B tokens' % (c.upper(), src, lic, v / 1e9))
        worst = 1
    for (src, lic), v in sorted(audit.dropped.items(), key=lambda x: -x[1]):
        print('  dropped before the corpus: source %r licence %r, %.3f B tokens (not counted, no action needed)' % (src, lic, v / 1e9))
    print('RESULT: ' + ('every counted record has an allowed licence' if not worst else 'some records are blocked or need a decision (listed above); they are not counted'))
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['check', 'audit'])
    ap.add_argument('files', nargs='*')
    ap.add_argument('--plan', default=str(PLAN))
    a = ap.parse_args(argv)
    plan, problems = load_plan(a.plan)
    if a.cmd == 'check':
        return cmd_check(plan, problems)
    files = sorted({f for g in a.files for f in (glob.glob(g) or [g])})
    if not files:
        print('give at least one record file, for example: python data_plan.py audit records/*.jsonl')
        return 2
    return cmd_audit(files, plan)


if __name__ == '__main__':
    sys.exit(main())
