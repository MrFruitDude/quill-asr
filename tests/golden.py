"""golden.py GOLDEN.safetensors OURS.safetensors: relative error of every value both files hold.

OURS is written by `quill --trace OURS.safetensors --model FOLDER --language en CLIP.wav`. On ARM set QUILL_ATTENTION=f32 for it:
attention works in half precision there otherwise.
Run with: uv run --no-project --with numpy python3 -I golden.py ...
"""
import json
import struct
import sys

import numpy as np


def load(path):
    with open(path, "rb") as f:
        head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        data = f.read()
    head.pop("__metadata__", None)
    return {
        name: np.frombuffer(data[slice(*t["data_offsets"])], "<f4").reshape(t["shape"])
        for name, t in head.items()
        if t["dtype"] == "F32"
    }


golden, ours = load(sys.argv[1]), load(sys.argv[2])
tolerance = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
rows = []
for name, want in golden.items():
    if name.startswith("dec.step"):
        # The reference stores one tensor per step. Here all positions are in one: 0 to 5 are the prompt.
        step, part = name[len("dec.step") :].split(".", 1)
        got, step = ours.get("dec." + part), int(step)
        if got is None:
            continue
        got = got[:6] if step == 0 else got[5 + step : 6 + step]
        if part == "logits" and step == 0:
            want, got = want[-1:], got[-1:]
    else:
        got = ours.get(name)
        if got is None:
            continue
    want = want.reshape(len(want), -1)
    if want.shape != got.shape:
        sys.exit(f"{name}: shape {got.shape}, not {want.shape}")
    error = np.linalg.norm(want.astype("f8") - got) / np.linalg.norm(want.astype("f8"))
    rows.append((name, error))
    print(f"{name:24} {want.shape!s:>14} {error:10.2e}{'   <-- off' if not error < tolerance else ''}")
if not rows:
    sys.exit("nothing to compare")
bad = [name for name, error in rows if not error < tolerance]
print(f"{len(rows)} compared, worst {max(e for _, e in rows):.2e}, {len(bad)} above {tolerance:g}")
sys.exit(bool(bad))
