"""Needle-in-a-haystack test for a served model (any OpenAI-compatible endpoint: a Console endpoint, vLLM, the NexGen API).

Hides one fact (a locker code) at a chosen depth in a long made-up document, with two decoy facts, and asks for it. Reports recall per
context length and depth, and the longest length that reaches the recall bar. Measure BEFORE you claim a context length.

  export NEEDLE_API_KEY=...            # never put a key on the command line
  python needle_test.py --url https://YOUR-ENDPOINT/v1 --model your-served-name --lengths 8192,32768,65536,131072

Lengths are PROMPT tokens, calibrated against the server's own token count (usage.prompt_tokens), so it works with any tokenizer.
A length the endpoint cannot hold (max context too small) is reported as 'error', not as a failure of the model.
Needle-in-a-haystack is the easiest long-context test: passing it does not prove the model reasons well over long text.
Standard library only.
"""
import argparse
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request

FILLER = ('the committee reviewed the schedule and noted that the work continued as planned while the team compared options for the next quarter '
          'and recorded the discussion in the usual format before moving on to the remaining items on the list').split()
NAMES = ['Harlow', 'Brindle', 'Castor', 'Verity', 'Quillon', 'Maren', 'Tolliver', 'Ashgrove', 'Pennick', 'Dorsey']


def build(words, depth, rng):
    """A document of about `words` words with the needle at `depth` (0 = start, 1 = end). Returns (text, question, answer)."""
    who = rng.sample(NAMES, 3)
    codes = [str(rng.randint(100000, 999999)) for _ in range(3)]
    body = []
    while len(body) < words:
        body += [rng.choice(FILLER) for _ in range(rng.randint(8, 18))] + ['.']
    body = body[:words]
    facts = [f'The access code for locker {who[i]} is {codes[i]} .'.split() for i in range(3)]
    real_at = int(depth * (words - 1))
    at = {real_at: 0}
    for i in (1, 2):                                                          # decoys at other places
        p = rng.randint(0, words - 1)
        while p in at:
            p = rng.randint(0, words - 1)
        at[p] = i
    out, last = [], 0
    for pos in sorted(at):
        out += body[last:pos] + facts[at[pos]]
        last = pos
    out += body[last:]
    text = ' '.join(out).replace(' .', '.')
    return text, f'What is the access code for locker {who[0]}? Answer with the code only.', codes[0]


def chat(url, model, key, prompt, max_tokens, timeout):
    req = urllib.request.Request(url.rstrip('/') + '/chat/completions', method='POST', headers={'Content-Type': 'application/json', **({'Authorization': 'Bearer ' + key} if key else {})},
                                 data=json.dumps({'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': max_tokens, 'temperature': 0}).encode())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.load(r)
    except urllib.error.HTTPError as e:
        return None, None, f'HTTP {e.code}: ' + e.read().decode('utf-8', 'replace')[:160]
    except Exception as e:                                                     # connection problems, timeouts
        return None, None, f'{type(e).__name__}: {e}'
    try:
        text = j['choices'][0]['message']['content'] or ''
    except (KeyError, IndexError, TypeError):
        return None, None, 'unexpected response: ' + json.dumps(j)[:160]
    return text, (j.get('usage') or {}).get('prompt_tokens'), None


def calibrate(url, model, key, timeout):
    """Tokens per word on this server's tokenizer, from one small request. Falls back to 1.4 if the server does not report usage."""
    prompt = build(1500, 0.5, random.Random(0))[0] + '\nSay OK.'
    text, used, err = chat(url, model, key, prompt, 1, timeout)
    if err:
        raise SystemExit('Could not reach the endpoint: ' + err)
    return (used / len(prompt.split())) if used else 1.4


def run(url, model, key, lengths, depths, trials, bar, max_tokens, timeout, seed=1, log=print):
    ratio = calibrate(url, model, key, timeout)
    rng = random.Random(seed)
    rows = []
    for L in lengths:
        words = max(200, int((L - 120) / ratio))                                 # leave room for the question and the answer
        for d in depths:
            ok = err = 0
            msg = ''
            for t in range(trials):
                text, q, ans = build(words, d, rng)
                reply, used, e = chat(url, model, key, text + '\n\n' + q, max_tokens, timeout)
                if e:
                    err += 1; msg = e
                elif ans in re.sub(r'(?<=\d)[,\s](?=\d)', '', reply):
                    ok += 1
            n = trials - err
            rows.append({'length': L, 'depth': d, 'trials': trials, 'correct': ok, 'errors': err, 'recall': (ok / n) if n else None, 'error': msg})
            log(f'  {L:>7} tokens, depth {int(d * 100):>3}%: ' + (f'{ok}/{n} correct' if n else 'error ' + msg[:90]))
    best = 0
    for L in lengths:
        rs = [r for r in rows if r['length'] == L]
        if rs and all(r['recall'] is not None and r['recall'] >= bar for r in rs):
            best = L
        else:
            break
    return {'tokens_per_word': ratio, 'bar': bar, 'rows': rows, 'longest_length_at_bar': best}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--url', required=True, help='base URL ending in /v1')
    ap.add_argument('--model', required=True)
    ap.add_argument('--lengths', default='8192,32768,65536,131072')
    ap.add_argument('--depths', default='0.1,0.5,0.9')
    ap.add_argument('--trials', type=int, default=3)
    ap.add_argument('--bar', type=float, default=0.9, help='recall needed at every depth to count a length as passed')
    ap.add_argument('--max-tokens', type=int, default=48)
    ap.add_argument('--timeout', type=int, default=900)
    ap.add_argument('--out', default='needle_results.json')
    a = ap.parse_args()
    res = run(a.url, a.model, os.environ.get('NEEDLE_API_KEY', ''), [int(x) for x in a.lengths.split(',')], [float(x) for x in a.depths.split(',')], a.trials, a.bar, a.max_tokens, a.timeout)
    json.dump(res, open(a.out, 'w'), indent=2)
    best = res['longest_length_at_bar']
    print(f"\nLongest length with recall >= {int(a.bar * 100)}% at every depth: " + (f'{best:,} tokens' if best else 'none of the lengths tested') + f'. Details in {a.out}.')
    print('Only claim a context length this test supports, and say it is a retrieval test.')


if __name__ == '__main__':
    sys.exit(main())
