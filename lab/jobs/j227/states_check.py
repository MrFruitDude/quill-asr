"""The states that the program writes are what its own second network reads: states_check.py SOUNDS.safetensors STATES.jsonl FOLDER HEARD.jsonl

The network is computed here once more from the written states, and has to find the sounds that the program found.
"""
import json
import os
import sys

import numpy as np

raw = open(sys.argv[1], "rb").read()
n = int.from_bytes(raw[:8], "little")
head = json.loads(raw[8:8 + n])
about = json.loads(head.pop("__metadata__")["sounds"])
T = {k: np.frombuffer(raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]], "<f4") for k, v in head.items()}
W, D, L = about["width"], about["inputs"], len(about["layers"])
silu = lambda x: x / (1 + np.exp(-x))


def read(x):
    h = silu(x.reshape(len(x), -1) @ T["first"].reshape(L * D, W) + T["first.bias"])
    for i, c in enumerate(about["convolutions"]):
        w, d, k = T[f"conv.{i}"].reshape(c["taps"], W, W), c["dilation"], c["taps"]
        y = np.tile(T[f"conv.{i}.bias"], (len(h), 1))
        for tap in range(k):
            shift = (tap - k // 2) * d
            at = np.arange(len(h)) + shift
            ok = (at >= 0) & (at < len(h))
            y[ok] += h[at[ok]] @ w[tap]
        h = h + silu(y)
    return 1 / (1 + np.exp(-(h @ T["last"].reshape(W, -1) + T["last.bias"])))


def events(p, k):
    out, i = [], 0
    while i < len(p):
        if p[i] < k["on"]:
            i += 1
            continue
        a, b = i, i + 1
        while a > (out[-1][1] if out else 0) and p[a - 1] >= k["off"]:
            a -= 1
        while b < len(p) and p[b] >= k["off"]:
            b += 1
        if out and a - out[-1][1] <= k["gap"]:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
        i = b
    return [e for e in out if e[1] - e[0] >= k["least"]]


states, heard = [json.loads(x) for x in open(sys.argv[2])], [json.loads(x) for x in open(sys.argv[4])]
same = near = total = 0
for s, o in zip(states, heard):
    assert s["file"] == o["file"] and s["layers"] == about["layers"] and s["width"] == D
    x = np.fromfile(os.path.join(sys.argv[3], os.path.basename(s["file"])[:-4] + ".states"), "<f2").astype(np.float32)
    assert x.size == sum(p[1] for p in s["pieces"]) * L * D, "the size of the file"
    mine, at = [], 0
    for start, frames in s["pieces"]:
        y = x[at:at + L * frames * D].reshape(L, frames, D).transpose(1, 0, 2)
        at += L * frames * D
        p = read(y)
        for i, k in enumerate(about["kinds"]):
            mine += [(k["name"], round(start + a * 0.08, 2), round(start + b * 0.08, 2)) for a, b in events(p[:, i], k)]
    theirs = [(e["kind"], e["start"], e["end"]) for e in o["sounds"]]
    total += len(theirs)
    for e in theirs:  # half precision can move an end by a frame
        same += e in mine
        near += any(e[0] == m[0] and abs(e[1] - m[1]) < 0.17 and abs(e[2] - m[2]) < 0.17 for m in mine)
    assert abs(len(mine) - len(theirs)) <= 1 + len(theirs) // 50, (len(mine), len(theirs))
print(f"{len(states)} clips, {total} sounds: {same} the same from the written states, {near} within two frames")
sys.exit(near < 0.98 * total or total < 50)
