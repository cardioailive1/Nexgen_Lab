"""Make synthetic long-context training examples (needle-in-a-haystack, multi-fact, and 'not in the text'), as chat JSONL.

Each example is a long made-up document with facts placed at random depths; the question asks for one of them, two of them, or one that is absent.
This teaches finding and combining far-apart facts and saying "not in the text". It does NOT teach general long-document skills by itself:
mix it with real long documents. Facts are invented (fake names and numbers), so nothing here is real information.

  python make_long_context_data.py --n 200 --words 3000 --out long_context.jsonl
Words are not tokens: about 0.75 words per token for English, so --words 3000 is roughly 4,000 tokens.
"""
import argparse
import json
import random

FILLER = ('the committee reviewed the schedule and noted that the work continued as planned while the team compared options for the next quarter '
          'and recorded the discussion in the usual format before moving on to the remaining items on the list').split()
NAMES = ['Harlow', 'Brindle', 'Castor', 'Verity', 'Quillon', 'Maren', 'Tolliver', 'Ashgrove', 'Pennick', 'Dorsey']
THINGS = ['storage tank', 'pump station', 'survey', 'license renewal', 'pilot study', 'bridge inspection', 'audit', 'trial batch']
SYS = 'You are NexGen, an assistant for long documents. Answer only from the text, say where the answer is, and say so if it is not in the text.'


def haystack(rng, words):
    out = []
    while len(out) < words:
        out += [rng.choice(FILLER) for _ in range(rng.randint(8, 18))] + ['.']
    return out


def make(rng, words, kind):
    facts, used = [], set()
    for _ in range(3):
        while True:
            who, thing = rng.choice(NAMES), rng.choice(THINGS)
            if (who, thing) not in used:
                used.add((who, thing)); break
        facts.append((who, thing, rng.randint(11, 989)))
    body = haystack(rng, words)
    spots = sorted(rng.sample(range(5, len(body) - 5), 3))
    for off, (who, thing, n) in enumerate(facts):
        sent = f'Note: the {thing} for {who} is number {n} .'.split()
        body[spots[off] + off * len(sent): spots[off] + off * len(sent)] = sent
    text = ' '.join(body).replace(' .', '.')
    who, thing, n = facts[0]
    if kind == 'one':
        q, a = f'What is the number of the {thing} for {who}?', f'The {thing} for {who} is number {n}. It appears in a note in the text.'
    elif kind == 'two':
        w2, t2, n2 = facts[1]
        q = f'What is the sum of the number for the {thing} for {who} and the number for the {t2} for {w2}?'
        a = f'The {thing} for {who} is {n} and the {t2} for {w2} is {n2}, so the sum is {n + n2}. Both come from notes in the text.'
    else:
        miss = next(t for t in THINGS if (who, t) not in used)
        q, a = f'What is the number of the {miss} for {who}?', f'The text does not say. It gives numbers for other items, but nothing for the {miss} for {who}.'
    return {'messages': [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': f'{text}\n\nQuestion: {q}'}, {'role': 'assistant', 'content': a}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--words', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='long_context.jsonl')
    a = ap.parse_args()
    rng = random.Random(a.seed)
    with open(a.out, 'w', encoding='utf-8') as f:
        for i in range(a.n):
            f.write(json.dumps(make(rng, a.words, ('one', 'two', 'absent')[i % 3])) + '\n')
    print(f'wrote {a.n} examples of about {a.words} words to {a.out}')


if __name__ == '__main__':
    main()
