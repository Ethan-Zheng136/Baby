"""Read complete ten-action windows from the already prepared Plus demonstration split."""
import bisect
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from author_offline import decode_jpeg


class PlusWindows:
    def __init__(self, projects, split):
        bank = projects / "pi05_plus_experts40_20261125"
        screen_bytes = (bank / "audit/start_screen.json").read_bytes()
        coverage = json.loads((projects / "pi_atomic_plus_20261129/coverage.json").read_bytes())
        screen = json.loads(screen_bytes)
        assert screen["official_count"] == 10030 and split in ("train", "val")
        digest = hashlib.sha256(screen_bytes + split.encode())
        self.rows, self.ends = [], []
        total = 0
        paths = sorted((bank / "prepared").glob("*/*/episodes.json"))
        if len(paths) != 40:
            raise ValueError("Missing Plus task manifests")
        for path in paths:
            task = path.parent.relative_to(bank / "prepared").as_posix()
            data = path.read_bytes()
            digest.update(task.encode() + data)
            before = total
            for row in json.loads(data):
                if row["split"] != split or row["length"] < 10:
                    continue
                demo = row["original_demo"]
                allowed = range(40) if split == "train" else range(40, 45)
                assert demo in allowed and demo not in screen["exclude"][task]
                self.rows.append((path.parent / row["stem"], row["prompt"], row["length"]))
                total += row["length"] - 9
                self.ends.append(total)
            assert total - before == coverage[task][split + "_eligible_windows"]
        self.fingerprint = digest.hexdigest()

    def __len__(self):
        return self.ends[-1]

    @staticmethod
    @lru_cache(maxsize=32)
    def arrays(stem):
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as f:
            return f["actions"], f["states"], f["offsets"]

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        ep = bisect.bisect_right(self.ends, i)
        t = i - (self.ends[ep - 1] if ep else 0)
        stem, prompt, length = self.rows[ep]
        act, state, offsets = self.arrays(stem)
        assert act.shape == (length, 7) and state.shape == (length, 8)
        images = []
        with stem.with_suffix(".images").open("rb") as f:
            for camera in offsets:
                begin, end = map(int, camera[t:t + 2])
                f.seek(begin)
                images.append(decode_jpeg(f.read(end - begin)))
        previous = act[t - 1] if t else np.zeros(7, np.float32)
        history = np.concatenate([state[t], state[max(0, t - 5)], previous])
        return dict(image=images[0], wrist_image=images[1], prompt=prompt,
                    actions=act[t:t + 10], state=state[t], history=history)
