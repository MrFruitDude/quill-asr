"""Runs the rounding model of tools/quantize on a clip with the weights of a portable file, and writes what comes out of the encoder and the
first tokens: simulate.py TOOLS MODEL PORTABLE CLIP.wav LANGUAGE OUT.safetensors [MOST]"""
import json
import struct
import sys
import wave

tools, model, portable, clip, lang, out = sys.argv[1:7]
most = int(sys.argv[7]) if len(sys.argv) > 7 else 40
sys.path.insert(0, tools)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import convert  # noqa: E402
import qsim  # noqa: E402
from tok import Tok  # noqa: E402

torch.set_grad_enabled(False)
m = qsim.Model(f"{model}/model.safetensors", "cpu")
_, get = convert.read(portable)
for name, (parts, factor) in convert.matrices(m.size.enc, m.size.dec).items():
    w = torch.from_numpy(np.array(get(name)))
    for n, part in zip(parts, w.split([len(m.mat[n]) for n in parts])):
        m.mat[n].copy_(part / factor)
m.act = (8, 128)
with wave.open(clip) as w:
    x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("f4") / 32768
mel = qsim.features(torch.from_numpy(x))
start = m.subsample(mel)
enc = m.encode(mel)
# Rounding is a decision: a change in the last digits of the features turns some of them, and after a few layers all roundings are other ones.
# How far apart two such runs are is what any two right programs may differ by.
def far(a, b):
    return float((a - b).norm() / a.norm())


for size in (1e-7, 1e-5, 1e-6):
    noisy = mel * (1 + size * torch.randn(mel.shape, generator=torch.Generator().manual_seed(1)))
    name = "NOISE" if size == 1e-6 else f"features changed by {size}:"
    print(name, f"{far(enc, m.encode(noisy)):.6f} at the end, {far(start, m.subsample(noisy)):.6f} after the subsampling")
tok = Tok(f"{model}/tokenizer.json")
cross = m.cross(enc)
prompt = tok.prompt(lang)
tokens = prompt + m.greedy(cross, prompt, len(prompt) * 2 + most)
first = m.logits(m.decode(prompt, cross)[-1:])
index, data = {}, b""
for name, x in (("sub.out", start), ("enc.final", enc), ("dec.first", first)):
    x = x.numpy().astype("<f4")
    index[name] = {"dtype": "F32", "shape": list(x.shape), "data_offsets": [len(data), len(data) + x.nbytes]}
    data += x.tobytes()
index["__metadata__"] = {"tokens": json.dumps(tokens)}
text = json.dumps(index).encode()
open(out, "wb").write(struct.pack("<Q", len(text)) + text + data)
print("rounding model:", len(enc), "frames,", len(tokens), "tokens")
