"""Fetch the text part of the Axiom Core corpus from the sources in data_plan_ax100b.yaml, with a licence record for every file.

  python fetch_corpus.py plan                         # what would be fetched, quotas, and what must be done by hand
  python fetch_corpus.py run --out corpus [--only FineWeb-Edu] [--tokenizer-bytes 4]
  python fetch_corpus.py status --out corpus          # tokens fetched per source against quota

Run it on the pod (it needs the network and a lot of disk), not on the web server. For each source it lists the repo files on Hugging Face,
downloads matching files one at a time, reads the documents, DROPS any document whose licence is not allowed by the plan (sources cleared by counsel
are kept), writes the kept text to <out>/text/<source>/part-NNNNN.jsonl.gz, and appends one record per file and licence to <out>/records/<source>.jsonl:
{"slice", "source", "licence", "tokens", "dropped_tokens"?}. Those records are what `data_plan.py audit` reads.
Tokens are estimated as characters / --chars-per-token (default 4); the real count comes later from prepare_tokens_sharded.py.
It stops a source when its quota is reached, remembers finished files in <out>/state.json, and resumes after a crash. Downloaded raw files are deleted
after they are converted (use --keep-raw to keep them).
NOT DONE here: cleaning, deduplication and test-set removal. Run `clean_corpus.py` on the output before tokenising (it does quality filters, personal-data scrubbing, exact and near-duplicate removal and test-set removal; safety filtering is still not done).
Images, speech, code, maths and Dolma are listed under `manual` in the plan; this script prints what to do for them.
Repo ids and file patterns in the plan are untested against the real servers: this script lists the files first and says so if a pattern matches nothing.
"""
import argparse
import fnmatch
import gzip
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_plan as dp


class HFFetcher:
    """Real downloads through huggingface_hub (dataset repos)."""
    def __init__(self):
        from huggingface_hub import HfApi, hf_hub_download
        self.api, self._dl = HfApi(), hf_hub_download

    def list_files(self, repo):
        return sorted(self.api.list_repo_files(repo, repo_type='dataset'))

    def download(self, repo, path, dest_dir):
        return self._dl(repo_id=repo, repo_type='dataset', filename=path, local_dir=dest_dir)


class LocalFetcher:
    """For tests and offline mirrors: files live in <mirror>/<repo>/<path>."""
    def __init__(self, mirror):
        self.root = Path(mirror)

    def list_files(self, repo):
        base = self.root / repo
        if not base.is_dir():
            raise FileNotFoundError('no mirror folder for ' + repo)
        return sorted(str(p.relative_to(base)) for p in base.rglob('*') if p.is_file())

    def download(self, repo, path, dest_dir):
        out = Path(dest_dir) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.root / repo / path, out)
        return str(out)


def read_docs(path):
    """Yield dicts from .jsonl, .jsonl.gz or .parquet."""
    p = str(path)
    if p.endswith('.parquet'):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=1000):
            for row in batch.to_pylist():
                yield row
        return
    op = gzip.open if p.endswith('.gz') else open
    with op(p, 'rt', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def keep_doc(doc, spec):
    w = spec.get('where')
    if not w:
        return True
    v = doc.get(w['field'])
    if 'in' in w and v not in w['in']:
        return False
    if 'not_in' in w and v in w['not_in']:
        return False
    return True


def process_file(path, spec, plan, out_text, cpt):
    """Convert one downloaded file. Returns (tokens_by_licence_kept, tokens_by_licence_dropped, kept_tokens)."""
    kept, dropped = {}, {}
    tf = spec.get('text_field', 'text')
    n_kept = 0
    with gzip.open(out_text, 'wt', encoding='utf-8') as out:
        for doc in read_docs(path):
            if not keep_doc(doc, spec):
                continue
            text = doc.get(tf)
            if not text:
                continue
            lic = str(doc.get(spec.get('licence_field', '')) or spec.get('licence_default') or '').strip().lower()
            tok = max(1, int(len(text) / cpt))
            cls = dp.licence_class(lic, plan, spec['source'])
            if cls in ('allowed', 'cleared'):
                out.write(json.dumps({'text': text, 'source': spec['source'], 'licence': lic}, ensure_ascii=False) + '\n')
                kept[lic] = kept.get(lic, 0) + tok
                n_kept += tok
            else:
                dropped[lic] = dropped.get(lic, 0) + tok
    return kept, dropped, n_kept


def load_state(out):
    p = Path(out) / 'state.json'
    return json.load(open(p)) if p.exists() else {'done': {}, 'tokens': {}}


def save_state(out, st):
    p = Path(out) / 'state.json'
    tmp = str(p) + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(st, fh, indent=1)
    os.replace(tmp, p)


def key_of(spec):
    return spec['slice'] + '::' + spec['source']


def fetch_source(spec, plan, fetcher, out, cpt, keep_raw=False, log=print):
    out = Path(out)
    st = load_state(out)
    k = key_of(spec)
    quota = spec['tokens_b'] * 1e9
    have = st['tokens'].get(k, 0)
    if have >= quota:
        log('  %s: quota already reached' % k)
        return have
    files = fetcher.list_files(spec['repo'])
    pats = spec['include']
    match = [f for f in files if any(fnmatch.fnmatch(f, pat) for pat in pats)]
    if not match:
        raise SystemExit('%s: no file in %s matches %s (the plan patterns are untested; open the dataset page, check the file names, and fix data_plan_ax100b.yaml). First files: %s'
                         % (k, spec['repo'], pats, files[:8]))
    safe = spec['source'].replace(' ', '_').replace('/', '_')
    (out / 'text' / safe).mkdir(parents=True, exist_ok=True)
    (out / 'records').mkdir(exist_ok=True)
    raw_dir = out / 'raw' / safe
    for f in match:
        if have >= quota:
            break
        fid = k + '::' + f
        if fid in st['done']:
            continue
        local = fetcher.download(spec['repo'], f, str(raw_dir))
        idx = len(st['done'])
        dest = out / 'text' / safe / ('part-%05d.jsonl.gz' % idx)
        kept, dropped, n = process_file(local, spec, plan, dest, cpt)
        with open(out / 'records' / (safe + '.jsonl'), 'a') as rec:
            for lic, t in kept.items():
                rec.write(json.dumps({'slice': spec['slice'], 'source': spec['source'], 'licence': lic, 'tokens': t, 'file': f}) + '\n')
            for lic, t in dropped.items():
                rec.write(json.dumps({'slice': spec['slice'], 'source': spec['source'], 'licence': lic or '(none)', 'tokens': t, 'file': f, 'dropped': True}) + '\n')
        have += n
        st['tokens'][k] = have
        st['done'][fid] = {'part': dest.name, 'tokens': n, 'dropped': sum(dropped.values())}
        save_state(out, st)
        if not keep_raw:
            try:
                os.remove(local)
            except OSError:
                pass
        log('  %s: %s -> %.3f B / %.1f B tokens (dropped %.3f B)' % (k, f, have / 1e9, spec['tokens_b'], sum(dropped.values()) / 1e9))
    return have


def check_quotas(plan):
    by = {}
    for s in plan.get('fetch', []):
        by[s['slice']] = by.get(s['slice'], 0) + s['tokens_b']
    probs = []
    for sl in plan['slices']:
        if sl['name'] in by and sl['tokens_b'] != by[sl['name']]:
            probs.append('slice %s: fetch quotas add up to %s B but the slice is %s B (the rest must come from the manual sources)' % (sl['name'], by[sl['name']], sl['tokens_b']))
    return probs


def cmd_plan(plan):
    print('Fetchable text sources (run on a pod):')
    for s in plan.get('fetch', []):
        print('  %-14s %-16s %5.1f B  %s  %s' % (s['slice'], s['source'], s['tokens_b'], s['repo'], s['include']))
    print('By hand:')
    for m in plan.get('manual', []):
        print('  %-14s %s: %s' % (m['slice'], m['source'], m['why']))
    for p in check_quotas(plan):
        print('NOTE: ' + p)
    return 0


def cmd_status(plan, out):
    st = load_state(out)
    for s in plan.get('fetch', []):
        have = st['tokens'].get(key_of(s), 0)
        print('  %-14s %-16s %8.3f B of %5.1f B (%5.1f%%)' % (s['slice'], s['source'], have / 1e9, s['tokens_b'], 100 * have / (s['tokens_b'] * 1e9)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['plan', 'run', 'status'])
    ap.add_argument('--out', default='corpus')
    ap.add_argument('--plan', default=str(dp.PLAN))
    ap.add_argument('--only', help='fetch only this source name')
    ap.add_argument('--mirror', help='read from a local mirror folder instead of Hugging Face (tests)')
    ap.add_argument('--chars-per-token', type=float, default=4.0)
    ap.add_argument('--keep-raw', action='store_true')
    a = ap.parse_args(argv)
    plan, problems = dp.load_plan(a.plan)
    if problems:
        print('plan problems: ' + '; '.join(problems))
        return 1
    if a.cmd == 'plan':
        return cmd_plan(plan)
    if a.cmd == 'status':
        return cmd_status(plan, a.out)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    fetcher = LocalFetcher(a.mirror) if a.mirror else HFFetcher()
    specs = [s for s in plan.get('fetch', []) if not a.only or s['source'] == a.only]
    if not specs:
        print('no source named %r in the plan' % a.only)
        return 2
    for s in specs:
        print('Fetching %s / %s ...' % (s['slice'], s['source']))
        fetch_source(s, plan, fetcher, a.out, a.chars_per_token, a.keep_raw)
    print('Done. Next: clean and deduplicate, then:  python data_plan.py audit %s/records/*.jsonl  and  python prepare_tokens_sharded.py --input \'%s/text/*/*.jsonl.gz\' ...' % (a.out, a.out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
