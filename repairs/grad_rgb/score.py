"""Recompute the paired development tables. No simulator or policy is loaded."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def load():
    with (ROOT / "paired.csv").open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    assert len(records) == len({(r['origin'], r['seed'], r['view']) for r in records}) == 648
    for r in records:
        for k, v in r.items():
            if k not in ('split', 'task') and not k.endswith('_d') and v:
                r[k] = int(v)
        aligned = r['aligned_sign'] * r['GradRGB_used']
        r['MinusOnly'] = r['GradRGB'] if aligned < 0 else r['B5k']
        r['PlusOnly'] = r['GradRGB'] if aligned > 0 else r['B5k']
        if not aligned:
            assert r['GradRGB'] == r['B5k']
    return records


def score(rows, method='GradRGB', ref='B5k', boot=True):
    d = np.array([r[method] - r[ref] for r in rows])
    data = [len(d), sum(r[method] for r in rows), int((d > 0).sum()), int((d < 0).sum()), round(float(100 * d.mean()), 2)]
    if boot:
        # Repeated angles and seeds stay in one cluster. Each start has the same weight.
        ids = np.array([r['origin'] for r in rows])
        groups = [d[ids == i] for i in np.unique(ids)]
        assert len(set(map(len, groups))) == 1
        draw = np.random.default_rng(191219).integers(len(groups), size=(5000, len(groups)))
        ci = np.percentile(100 * np.array(groups).sum(1)[draw].sum(1) / len(rows), [2.5, 97.5])
        data += np.round(ci, 2).tolist()
    return data


def main():
    rows = load()
    hard = [r for r in rows if r['view']]
    assert len(hard) == 312 and len({r['origin'] for r in hard}) == 52
    print("n / successes / rescued / harmed / net pp / cluster CI (when shown)")
    for m in ('B5k','Balance','Projected8','Sep4Oracle','CondOracle','SepRGB','CondRGB',
              'RandomRGB','GradRGB','MinusOnly','PlusOnly'):
        print(m, score(hard, m))
    for m in ('Balance','RandomRGB','SepRGB','MinusOnly'):
        print('GradRGB vs', m, score(hard, ref=m))
    for subset in ('monitor','transfer_dev',-60,60,0):
        a = [r for r in (hard if isinstance(subset,str) else rows)
             if r['split'] == subset or r['view'] == subset]
        print(subset, score(a), 'active', sum(bool(r['GradRGB_used']) for r in a))
    print('Cross-task calls, outcomes on active, abstention parent successes / abstentions')
    for task in ('libero_10/0','libero_10/6'):
        for m in ('SepRGB','GradRGB'):
            a = [r for r in hard if r['task']==task]
            b = [r for r in a if r[m+'_used']]
            print(task,m,score(b,m,boot=False),sum(r['B5k'] for r in a if not r[m+'_used']),len(a)-len(b))
    print('Joint usage: GradRGB / SepRGB. Net vs SepRGB')
    for task in ('libero_10/0','libero_10/6','all'):
        for g,s in ((1,1),(1,0),(0,1),(0,0)):
            a = [r for r in hard if (task=='all' or r['task']==task)
                 and bool(r['GradRGB_used'])==g and bool(r['SepRGB_used'])==s]
            if a:
                print(task,g,s,score(a,ref='SepRGB',boot=False))
    for group in ('aligned','opposite','abstain'):
        a = [r for r in hard if np.sign(r['GradRGB_used']*r['aligned_sign']*r['view'])==
             {'aligned':1,'opposite':-1,'abstain':0}[group]]
        if a:
            print(group,score(a,ref='SepRGB',boot=False))
    print('Raw direction mismatches / outcome mismatches vs oracle',
          sum(r['Raw_raw']!=r['view'] for r in hard),
          sum(r['route_Sep4']!=r['route_Raw'] for r in hard))
    print('6x6 net successes. Columns: Long 1-,1+,4-,4+,7-,7+. Each cell has 12 pairs.')
    for m in ('X1m','X1p','X4m','X4p','X7m','X7p'):
        cells = [[r for r in hard if r['task']=='libero_10/'+str(t) and r['view']==a]
                 for t in (1,4,7) for a in (-60,60)]
        assert all(len(c)==12 for c in cells)
        print(m,[sum(r[m]-r['B5k'] for r in c) for c in cells])


if __name__ == '__main__':
    main()
