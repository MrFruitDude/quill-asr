"""What the engine is compared with: values.py MODEL_DIR OUT_DIR CLIP.wav ... [--weights FIT.pt --tag TAG]

OUT_DIR/model.safetensors is the checkpoint in f32 with its own names. For every clip OUT_DIR/<clip>.safetensors: mel, sub.out, 0.out to 5.out, enc.out, the tokens of
greedy search and of four paths with their steps; for the first clip also every step inside layer 0.0. <clip>.txt holds both texts.
With --weights the same for rounded weights and inputs, as <clip>-TAG; the checkpoint is not written again.
"""
import os
import sys

import soundfile as sf
import torch
from safetensors.torch import save_file

import zipformer as Z

given = {k: sys.argv[sys.argv.index(k) + 1] for k in ("--weights", "--tag") if k in sys.argv}
folder, out, *clips = [a for a in sys.argv[1:] if a not in given and a not in given.values()]
tag = "-" + given["--tag"] if given else ""
os.makedirs(out, exist_ok=True)
if not given:
    v = torch.load(f"{folder}/pretrained.pt", map_location="cpu", weights_only=True)["model"]
    save_file({k: x.float().contiguous().clone() for k, x in v.items()}, f"{out}/model.safetensors")
    print(len(v), "tensors,", sum(x.numel() for x in v.values()), "numbers")
with torch.inference_mode():
    z = Z.Zipformer(folder)
    if given:
        import fit
        fit.put(z, given["--weights"])
    for i, f in enumerate(clips):
        x, rate = sf.read(f, dtype="float32")
        assert rate == 16000 and x.ndim == 1 and len(x) <= 30 * rate
        z.tap = {}
        e, n = z.encode([Z.features(Z.pieces(torch.from_numpy(x))[0])])
        t, z.tap = z.tap, None
        r = {"mel": t["features"][0], "sub.out": t["subsampled"][0], "enc.out": t["encoded"][0]}
        r.update({f"{k}.out": t[f"stack{k}"][0] for k in range(6)})
        if i == 0:
            p = "encoder.encoders.0.layers.0."
            r.update({f"0.0.{k[len(p):]}": y[0] for k, y in t.items() if k.startswith(p)})
        name = os.path.splitext(os.path.basename(f))[0] + tag
        with open(f"{out}/{name}.txt", "w", encoding="utf-8") as h:
            for word, beam in (("greedy", 1), ("beam4", 4)):
                s = z.search(e, n, beam)[0]
                r[word + ".tokens"], r[word + ".steps"] = (torch.tensor([q[c] for q in s], dtype=torch.int32) for c in (0, 1))
                h.write(f"{word}: {z.text([q for q, _ in s])}\n")
        save_file({k: y.contiguous().clone() for k, y in r.items()}, f"{out}/{name}.safetensors")
        print(name, f"{len(x) / rate:.2f} s,", {k: list(y.shape) for k, y in r.items() if i == 0 or not k.startswith("0.0")})
