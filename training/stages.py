"""Which stage has each Axiom checkpoint reached, and which stage may start from it.

Order:  pretrain -> midtrain -> sft -> preference.   (midtrain is optional; sft may start from pretrain or midtrain.)
Every checkpoint's meta.json records: stage, completed (the stage's planned steps all ran), tokens (total tokens seen, summed over the lineage),
parent (path of the checkpoint it started from) and stage_history. The training scripts refuse to start a later stage from a checkpoint that
has not finished the stage before it, or that saw too few tokens to know the subject. `python stages.py lineage <checkpoint>` prints the chain.
"""
import json
import sys
from pathlib import Path

ORDER = ['pretrain', 'midtrain', 'sft', 'preference']
ALLOWED_PARENT = {
    'pretrain': [],                              # from scratch
    'midtrain': ['pretrain'],
    'sft': ['pretrain', 'midtrain'],
    'preference': ['sft'],
}
DEFAULT_MIN_BASE_TOKENS = 1_000_000_000          # a base that saw under ~1B tokens has not learned enough for modes to sit on


def resolve(path):
    """A step directory, or an output directory with a `latest` file, -> the step directory."""
    p = Path(path)
    if (p / 'meta.json').exists():
        return p
    if (p / 'latest').exists():
        d = p / f'step_{(p / "latest").read_text().strip()}'
        if (d / 'meta.json').exists():
            return d
    raise SystemExit(f'{path} is not a checkpoint: expected a step_N folder or an output folder with a `latest` file and meta.json.')


def read_meta(path):
    d = resolve(path)
    m = json.load(open(d / 'meta.json'))
    m.setdefault('stage', 'pretrain')            # checkpoints from before stages were recorded were all pretraining
    m.setdefault('completed', False)             # unknown -> cannot be shown to be finished
    m.setdefault('tokens', 0)
    return d, m


def check_parent(stage, parent_path, min_base_tokens=DEFAULT_MIN_BASE_TOKENS, allow_weak_base=False):
    """Raise SystemExit with a plain reason if `stage` may not start from the checkpoint at parent_path. Returns (dir, meta) if it may."""
    if stage not in ORDER:
        raise SystemExit(f'unknown stage "{stage}". Stages: {", ".join(ORDER)}.')
    allowed = ALLOWED_PARENT[stage]
    if not allowed:
        return None, None
    if not parent_path:
        raise SystemExit(f'Stage "{stage}" starts from a checkpoint of stage {" or ".join(allowed)}; none was given.')
    d, m = read_meta(parent_path)
    if m['stage'] not in allowed:
        raise SystemExit(f'Stage "{stage}" cannot start from a "{m["stage"]}" checkpoint ({d}). It needs a checkpoint that finished: {" or ".join(allowed)}.')
    if not m['completed']:
        raise SystemExit(f'The "{m["stage"]}" checkpoint at {d} did not finish its planned steps (step {m.get("step")}). '
                         f'Finish that stage first; fine-tuning an unfinished base teaches modes on top of a model that is still learning the subject.')
    if stage in ('sft', 'midtrain') and int(m['tokens']) < min_base_tokens and not allow_weak_base:
        raise SystemExit(f'The base saw only {int(m["tokens"]):,} tokens (needs at least {min_base_tokens:,}). A weakly pretrained base cannot follow modes: '
                         f'it has no knowledge for the behaviors to work on. Pretrain longer, or pass --allow-weak-base for a pipeline test (not a model you would ship).')
    return d, m


def child_meta(stage, parent_dir, parent_meta, step, planned_steps, tokens_this_stage):
    """The stage fields for a checkpoint written during `stage`."""
    hist = list(parent_meta.get('stage_history', [])) if parent_meta else []
    base = int(parent_meta['tokens']) if parent_meta else 0
    done = step >= planned_steps
    out = {'stage': stage, 'completed': bool(done), 'tokens': base + int(tokens_this_stage), 'tokens_this_stage': int(tokens_this_stage),
           'parent': str(parent_dir) if parent_dir else None}
    out['stage_history'] = hist + ([{'stage': stage, 'tokens': int(tokens_this_stage), 'step': int(step)}] if done else [])
    return out


def lineage(path):
    chain, p = [], path
    while p:
        d, m = read_meta(p)
        chain.append((d, m))
        p = m.get('parent')
    return chain


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'lineage':
        for d, m in lineage(sys.argv[2]):
            print(f'{m["stage"]:<10} {"done" if m["completed"] else "UNFINISHED":<10} {int(m["tokens"]):>16,} tokens  step {m.get("step")}  {d}')
    else:
        raise SystemExit('usage: python stages.py lineage <checkpoint folder>')
