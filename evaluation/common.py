from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent
PLUS = ROOT.parent / 'pi05_libero_plus_20261110'
BANK = ROOT.parent / 'pi05_transformer_router_20261112'
SUITES = {'libero_goal':2591, 'libero_10':2519}
ARMS = ('base','mix','main')
MOKA = 'KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it'

def read(path):
    return json.loads(path.read_text())

def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, separators=(',',':'), allow_nan=False))
    tmp.replace(path)

def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()
