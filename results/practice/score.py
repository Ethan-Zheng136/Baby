"""Recompute the retrospective three-way admission test from the practice ledger."""
from pathlib import Path
import json

data = json.loads(Path(__file__).with_name('memory.json').read_text())
records = data['records']
assert len(records) == 36 and all(not x['deployed'] for x in records)
print('Aggregated changes in pp: target / transfer / old / keep')
for tag in 'BCDF':
    for rd in (1,2,3):
        group = [r for r in records if r['tag']==tag and r['round']==rd]
        assert sorted(r['seed'] for r in group)==[17,43,71]
        def change(key):
            vs = [r['observed'][key] for r in group]
            return 100*sum(v['after']-v['before'] for v in vs)/sum(v['n'] for v in vs)
        t,x,o = map(change, ('target_dev','cross_task_dev','standard_old_dev'))
        print(tag,rd,round(t,2),round(x,2),round(o,2),t>=3 and x>=-2 and o>=-2)
print(data['physical_cost'])
