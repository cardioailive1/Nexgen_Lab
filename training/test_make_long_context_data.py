import random
import re
from make_long_context_data import make

rng = random.Random(1)
for kind in ('one', 'two', 'absent'):
    ex = make(rng, 800, kind)
    user, ans = ex['messages'][1]['content'], ex['messages'][2]['content']
    assert len(user.split()) > 700
    notes = re.findall(r'the (.+?) for (\w+) is number (\d+)', user)
    assert len(notes) == 3, notes
    if kind == 'one':
        who = re.search(r'for (\w+)\?', user).group(1)
        n = [x for x in notes if x[1] == who][0][2]
        assert f'number {n}.' in ans
    if kind == 'two':
        nums = [int(x) for x in re.findall(r'is (\d+)', ans)]
        assert f"sum is {sum(nums[:2])}" in ans
    if kind == 'absent':
        q = re.search(r'Question: What is the number of the (.+?) for (\w+)\?', user)
        assert (q.group(1), q.group(2)) not in [(x[0], x[1]) for x in notes] and 'does not say' in ans
print('long-context data generator tests passed')
