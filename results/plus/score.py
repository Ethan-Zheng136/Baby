"""Compute catalogue-weighted results and offline gates from fixed episode outcomes."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUITES = ('libero_spatial','libero_object','libero_goal','libero_10')


def main():
    src = ROOT / 'full.csv.gz'
    spec = json.loads((ROOT / 'full.json').read_text())
    assert spec['complete'] and hashlib.sha256(src.read_bytes()).hexdigest() == spec['csv_sha256']
    with gzip.open(src,'rt',encoding='utf8',newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({(r['suite'],r['index']) for r in rows}) == 10030
    for r in rows:
        for m in ('pi05','atomic','bank','b5','select_mlp4','select_binary'):
            assert r[m] in ('0','1')
            r[m] = int(r[m])
        r['long'] = r['b5'] if r['suite']=='libero_10' else r['bank']
        for m in ('mlp4','binary'):
            r[m] = r['b5'] if r['select_'+m] else r['bank']
    sets = [[r for r in rows if r['suite']==s] for s in SUITES]
    assert list(map(len,sets)) == [2402,2518,2591,2519]
    for m in ('pi05','atomic','bank','b5','long','mlp4','binary'):
        cells = []
        for part in sets+[rows]:
            n = sum(r[m] for r in part)
            cells.append(f'{n} ({100*n/len(part):.2f}%)')
        print(m, *cells, sep=' | ')
        if m in ('b5','long','mlp4','binary'):
            print('rescues / harms vs bank',sum(r[m]>r['bank'] for r in rows),
                  sum(r[m]<r['bank'] for r in rows))


if __name__ == '__main__':
    main()
