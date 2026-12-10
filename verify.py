"""Integrity and alignment checks, using only the Python standard library."""
from common import *
from collections import Counter

def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
p=RESULTS/'cpu_pilot'
refs=read_data('reference_pairs.csv')
assert len({r['prompt_id'] for r in refs})==len(refs)==973
assert len({r['prompt'] for r in refs})==973
held={r['prompt'] for r in refs if r['split']!='adapter_train'}
for ratio in (0,50,100):
    mix=read_data(f'mix_{ratio:03}.jsonl')
    assert len(mix)==800 and not held.intersection(r['prompt'] for r in mix)
gen=table(p/'generations.csv')
assert len(gen)==len({r['response_id'] for r in gen})==20
assert all(len(json.loads(r['token_ids']))==int(r['n_tokens']) for r in gen)
assert set(r['arm'] for r in gen)==set(ARMS)
assert {r['response_id'] for r in gen}=={r['response_id'] for r in table(p/'pilot_annotations.csv')}
assert len(table(p/'training.csv'))==96
keys=Counter((r['prompt_id'],r['label'],r['k']) for r in table(p/'activation_index.csv'))
assert all(v==5 for v in keys.values())
assert len(table(p/'metrics.csv'))==4*5*3
assert len(table(p/'fixed_text_contrasts.csv'))==4*2*3*4
print('Verified prompt isolation, mixture sizes, token counts, unique IDs, five-way replay alignment and reported contrasts.')
