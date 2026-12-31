"""Minimal R4 switching rule for the discrete push experiment. NumPy only.

Initialize counts using pairs actually executed after a failed first action.
Call step() only after a failed first action, with the index j in the whole
160-episode round. Observe the returned action, then update the learner.
"""
import math
import numpy as np

MERGE = np.tile(np.arange(10), (10, 1))
for (a, b), tag in {(0,3):10,(1,3):11,(0,4):12,(1,4):13,(3,4):14,(4,8):15}.items():
    MERGE[a,b] = MERGE[b,a] = tag

class Switch:
    def __init__(self, counts, rule='roll20'):
        assert rule in ('roll20', 'low05', 'rollWide20', 'marginal20')
        self.counts = np.array(counts, dtype=np.int64, copy=True)
        assert self.counts.shape == (10,10) and (self.counts >= 0).all()
        self.rule = rule
        self.seen = []
        self.left = 20 if rule != 'low05' else None
        self.last = -1

    def step(self, j, first, proposal, score, u):
        """score is the best remaining logit. u is a uniform tie-breaker in [0,1)."""
        assert self.last < j < 160 and math.isfinite(score) and 0 <= u < 1
        assert 0 <= first < 10 and 0 <= proposal < 10 and first != proposal
        self.last = j
        if self.rule == 'low05':
            swap = score < math.log(0.05/0.95)
        else:
            rank = (0.5 + sum(v < score for v in self.seen)
                    + 0.5*sum(v == score for v in self.seen))/(len(self.seen)+1)
            swap = rank < self.left/(160-j)
            self.left -= int(swap)
        self.seen.append(float(score))
        second = proposal
        if swap:
            pool = [a for a in range(10) if a not in (first, proposal)]
            if self.rule != 'rollWide20':
                pool = [a for a in pool if MERGE[first,a] >= 10] or pool
            n = self.counts.sum(0) if self.rule == 'marginal20' else self.counts[first]
            low = min(n[a] for a in pool)
            ties = [a for a in pool if n[a] == low]
            second = ties[int(u*len(ties))]
        self.counts[first,second] += 1
        return second, int(MERGE[first,second]), bool(swap)
