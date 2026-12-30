"""Writes the small network for sounds into the file that `quill --sounds` reads: export.py RUN.pt RULES.json OUT.safetensors

RULES.json: {kind: [on, off, least frames, gap frames]}. Kinds without a rule are left out. The mean and the spread of the inputs are folded into the first
matrix. All tensors are F32 and lie as the program wants them: rows are inputs, columns are outputs.
"""
import json
import struct
import sys

import torch

TAGS = {"laugh": "laughs", "cough": "coughs", "breath": "breathes", "throat": "clears throat", "sniff": "sniffs", "mouth": "smacks lips", "sigh": "sighs", "cry": "cries",
        "sneeze": "sneezes", "applause": "applause", "music": "music", "singing": "singing", "whisper": "whispers", "shout": "shouts", "laughing-speech": "laughing"}


def main(run, rules, out):
    saved, rules = torch.load(run, weights_only=False, map_location="cpu"), json.load(open(rules))
    s = {k: v.double() for k, v in saved["state"].items()}
    keep = [i for i, k in enumerate(saved["kinds"]) if k in rules]
    w = s["inp.weight"] / s["spread"].flatten()
    tensors = {"first": w.T, "first.bias": s["inp.bias"] - w @ s["mean"].flatten(), "last": s["out.weight"][keep].T, "last.bias": s["out.bias"][keep]}
    convolutions = []
    for i, d in enumerate(saved["dilations"]):
        c = s[f"conv.{i}.weight"]  # outputs x inputs x taps, the oldest frame first
        tensors |= {f"conv.{i}": c.permute(2, 1, 0).flatten(0, 1), f"conv.{i}.bias": s[f"conv.{i}.bias"]}
        convolutions.append(dict(taps=c.shape[2], dilation=d))
    kinds = []
    for i in keep:
        k = saved["kinds"][i]
        on, off, least, gap = rules[k]
        kinds.append(dict(name=k, tag=TAGS[k], on=on, off=off, least=least, gap=gap))
    about = dict(layers=list(saved["layers"]), inputs=768, width=saved["width"], convolutions=convolutions, kinds=kinds)
    header, data = {"__metadata__": {"sounds": json.dumps(about)}}, b""
    for name, x in tensors.items():
        b = x.contiguous().float().numpy().astype("<f4").tobytes()
        header[name] = dict(dtype="F32", shape=list(x.shape), data_offsets=[len(data), len(data) + len(b)])
        data += b
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + data)
    print(f"{out}: {(8 + len(head) + len(data)) / 1e6:.2f} MB, layers {about['layers']}, {len(kinds)} kinds")


if __name__ == "__main__":
    main(*sys.argv[1:])
