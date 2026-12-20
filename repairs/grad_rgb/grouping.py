"""Recompute all 276 training-side cluster labels from aggregated gradient inner products."""
import csv
from pathlib import Path
import numpy as np

DIR = Path(__file__).resolve().parent


def assign(gram):
    scales = np.sqrt(np.diag(gram))
    if np.any(scales <= 0):
        raise ValueError('Gradient with zero norm')
    h = np.eye(len(gram)) - 1 / len(gram)
    centered = h @ (gram / np.outer(scales, scales)) @ h
    scores = np.linalg.eigh(centered)[1][:,-1]
    scores *= np.sign(scores[np.argmax(np.abs(scores))])
    return np.where(scores > np.median(scores), 1, -1)


def main():
    with (DIR/'fit_groups.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    n = 46
    swaps = np.random.default_rng(48273).choice([-1,1], size=(50000,n)).astype(np.int32)
    with np.load(DIR/'train_gram.npz',allow_pickle=False) as z:
        for s in ('17','43','71'):
            g = z[s]
            tags = assign(g)
            expected = [int(a[k])//60 for k in ('negative','positive') for a in rows if a['seed']==s]
            np.testing.assert_array_equal(tags, expected)
            # At initialization B=0. Scaling A by c multiplies all gradient products by c^2.
            for c in (.125,.5,2.,8.):
                np.testing.assert_array_equal(assign(c*c*g), tags)
            diff = (tags[n:]-tags[:n]).astype(np.int32)
            obs = .5 + abs(diff.sum()) / (4*n)
            null = .5 + np.abs(swaps @ diff) / (4*n)
            print(s, 'aligned', round(float(obs),4), 'paired null',round(float(null.mean()),4),
                  'null p95',round(float(np.quantile(null,.95)),4),
                  'same-cluster pairs',int((diff==0).sum()))


if __name__ == '__main__':
    main()
