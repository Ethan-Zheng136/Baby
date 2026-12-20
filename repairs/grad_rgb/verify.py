"""Fetch pinned repair weights and check all 414 reference decisions."""
import argparse
import csv
import json
from pathlib import Path
from inference import Repair

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((HERE/'weights.json').read_text())
    with (HERE/'checks.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    for filename in manifest['files']:
        if args.download:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(manifest['repo'], filename, subfolder=manifest['subfolder'],
                                   revision=manifest['revision'], local_dir=args.directory)
        else:
            path = args.directory / filename
        model = Repair(path)
        d = model.state
        subset = [x for x in rows if int(x['seed']) == int(d['seed'])]
        assert len(subset) == 138
        for row in subset:
            query = d['centers'][int(row['idx'])] + d['mean']
            expected = dict(raw=int(row['raw']), used=int(row['used']), d=float(row['d']))
            assert model.decide(query) == expected
        print(filename, 'digest OK, 138 reference decisions OK')


if __name__ == '__main__':
    main()
