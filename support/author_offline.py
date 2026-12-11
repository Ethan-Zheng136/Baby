"""Direct random access to the four author-specified RLDS training suites."""
import ctypes
from functools import lru_cache
import hashlib
import json
import operator
import os
from pathlib import Path

import numpy as np


REVISION = "6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551"
FRAMES = 273465
EPISODES = 1693
HORIZON = 10


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=1)
def _decoder():
    lib = ctypes.CDLL(str(Path(__file__).resolve().with_name("atomic_jpeg.so")))
    lib.atomic_decode_rgb.argtypes = (ctypes.c_char_p, ctypes.c_ulong, ctypes.c_void_p)
    lib.atomic_decode_rgb.restype = ctypes.c_int
    return lib.atomic_decode_rgb


def decode_jpeg(payload):
    rgb = np.empty((256, 256, 3), np.uint8)
    status = _decoder()(payload, len(payload), rgb.ctypes.data)
    if status:
        raise ValueError(f"Invalid canonical RGB JPEG (decoder status {status})")
    return rgb


class AuthorOfflineDataset:
    """Global index order matches the author annotation episode numbering.

    The two cameras are returned in training orientation and resolution. The
    caller applies the Atomic policy input transforms exactly once. No rendered
    images, evaluation trajectories, or benchmark resets enter this class.
    """
    def __init__(self, root, index_dir=None):
        root = Path(root).resolve()
        index = Path(index_dir) if index_dir else root / "offline_index"
        path = index / "index.json"
        self.fingerprint = digest(path)
        self.meta = json.loads(path.read_bytes())
        if (self.meta["revision"] != REVISION or self.meta["split"] != "train" or
                self.meta["episodes"] != EPISODES or self.meta["frames"] != FRAMES):
            raise ValueError("Incomplete or foreign Atomic training index")
        if self.meta["origins_sha256"] != digest(root / "training_origins.json"):
            raise ValueError("Training-origin manifest differs from indexed version")
        if self.meta["decoder_sha256"] != digest(Path(__file__).resolve().with_name("atomic_jpeg.so")):
            raise ValueError("Training image decoder differs from the one verified against source RGB")
        for name, sha in self.meta["arrays"].items():
            if digest(index / name) != sha:
                raise ValueError(f"Index data changed: {name}")
        self.episode_offsets = np.asarray(self.meta["episode_offsets"], dtype=np.int64)
        self._episodes = self.meta["episode_info"]
        self._shards = [root / "author_rlds" / name for name in self.meta["shards"]]
        self._state = np.load(index / "state.npy", mmap_mode="r")
        self._actions = np.load(index / "actions.npy", mmap_mode="r")
        self._rgb_ranges = np.load(index / "rgb_ranges.npy", mmap_mode="r")
        self._files = {}

    def __len__(self):
        return FRAMES

    def sample(self, index):
        i = operator.index(index)
        if not 0 <= i < len(self):
            raise IndexError(i)
        ep = int(self.episode_offsets.searchsorted(i, side="right") - 1)
        start, stop = self.episode_offsets[ep:ep + 2]
        frame = int(i - start)
        sample = self._episodes[ep]
        shard = sample["shard"]
        if shard not in self._files:
            self._files[shard] = os.open(self._shards[shard], os.O_RDONLY)
        images = []
        for offset, size in self._rgb_ranges[i]:
            payload = os.pread(self._files[shard], int(size), int(offset))
            if len(payload) != size:
                raise OSError(f"Short read for {ep}/{frame} in shard {shard}")
            images.append(decode_jpeg(payload))
        state = self._state[i].copy()
        indices = i + np.arange(HORIZON)
        # LeRobot._get_query_indices clips to the last action of this episode.
        actions = self._actions[np.minimum(indices, stop - 1)]
        previous_state = self._state[max(int(start), i - HORIZON)]
        previous_action = self._actions[i - 1] if frame else np.zeros(7, np.float32)
        history = np.concatenate((state, previous_state, previous_action))
        return dict(image=images[0], wrist_image=images[1], state=state,
                    prompt=sample["prompt"], actions=actions, actions_is_pad=indices >= stop,
                    history=history, episode_index=ep, frame_index=frame)

    __getitem__ = sample

    def close(self):
        for fd in self._files.values():
            os.close(fd)
        self._files.clear()
