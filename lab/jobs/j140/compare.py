"""compare.py REFERENCE.safetensors OURS.safetensors [TOLERANCE]: relative error of all values that both hold. The reference keeps one
tensor per step of the decoder, the program one for all positions.   compare.py --tokens A.json B.json [MOST]: whether two lists of tokens
are the same. Exit code 1 if not."""
import json
import struct
import sys

import numpy as np


def tokens(path):
    if path.endswith(".safetensors"):
        with open(path, "rb") as f:
            return json.loads(json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))["__metadata__"]["tokens"])
    got = json.loads(open(path).read().splitlines()[0])
    return [t for piece in got["tokens"] for t in piece] if isinstance(got, dict) else got


def load(path):
    with open(path, "rb") as f:
        head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        data = f.read()
    head.pop("__metadata__", None)
    return {n: np.frombuffer(data[slice(*t["data_offsets"])], "<f4").reshape(t["shape"]) for n, t in head.items() if t["dtype"] == "F32"}


if sys.argv[1] == "--tokens":
    a, b = tokens(sys.argv[2]), tokens(sys.argv[3])
    n = min(len(a), len(b))
    if len(sys.argv) > 4:
        n = min(n, int(sys.argv[4]))
        a, b = a[:n], b[:n]
    first = next((i for i in range(n) if a[i] != b[i]), n)
    print(f"tokens: {len(a)} and {len(b)}, the first {first} are the same{'' if a == b else '   <-- DIFFERENT'}")
    sys.exit(a != b)

want, ours = load(sys.argv[1]), load(sys.argv[2])
limit = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
errors = []
for name, w in want.items():
    if name.startswith("dec.step"):
        step, part = name[len("dec.step"):].split(".", 1)
        g, step = ours.get("dec." + part), int(step)
        if g is None:
            continue
        g = g[:6] if step == 0 else g[5 + step:6 + step]
        if part == "logits" and step == 0:
            w = w[-1:]
            g = g[-1:]
    else:
        g = ours.get("dec.logits")[5:6] if name == "dec.first" else ours.get(name)
        if g is None:
            continue
    w = w.reshape(len(w), -1).astype("f8")
    if w.shape != g.shape:
        sys.exit(f"{name}: {g.shape}, not {w.shape}")
    errors.append((np.linalg.norm(w - g) / np.linalg.norm(w), name))
errors.sort(reverse=True)
for error, name in errors[:6]:
    print(f"  {name:24} {error:.2e}{'' if error < limit else '   <-- OFF'}")
print(f"{len(errors)} tensors compared, largest relative error {errors[0][0]:.2e}, limit {limit:g}")
sys.exit(not (len(errors) > 1 and errors[0][0] < limit))
