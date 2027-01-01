"""Do padded batches explain the clips where our beam-4 text differs from the published one? theirs.py MODEL_DIR SETS_DIR PUBLISHED.jsonl SET EVERY

Encodes every Nth clip as the maker's batches do: 40 frames of artificial silence (log 1e-10) behind the clip, seen by the first stage and by the averaging over steps.
PUBLISHED.jsonl: {"n", "text"} (score.py). Prints how many texts are the same with and without that padding.
"""
import json
import multiprocessing
import os
import sys

import numpy as np
import torch

import zipformer as Z

folder, sets, published, s, every = *sys.argv[1:5], int(sys.argv[5])


class Theirs(Z.Zipformer):
    def subsample(self, x, n):
        whole = torch.full_like(n, x.shape[1])
        x, there = super().subsample(x, whole)  # nothing is cut before the 7x7 convolution
        return x, torch.arange(x.shape[1])[None] < ((n - 7) // 2)[:, None]

    @staticmethod
    def fewer(x, n, w):
        return Z.Zipformer.fewer(x, torch.full_like(n, x.shape[1]), w)  # frames beyond the end count in the last average

    def run(self, x, n):
        x, there = self.subsample(x, n)
        n = (n - 7) // 2
        outs = []
        for i, k in enumerate(self.steps):
            w = self.widths[i]
            x = x[..., :w] if x.shape[-1] >= w else torch.nn.functional.pad(x, (0, w - x.shape[-1]))
            whole, m = x, there
            if k > 1:
                x, m = self.fewer(x, n, self.v[f"encoder.encoders.{i}.downsample.bias"].softmax(0)), there[:, ::k]
            for j in range(self.layers[i]):
                x = self.layer(f"{self.prefix(i)}layers.{j}.", x, m, self.heads[i])
            if k > 1:
                x = x.repeat_interleave(k, 1)[:, :whole.shape[1]]
                x = whole + (x - whole) * self.v[f"encoder.encoders.{i}.out_combiner.bypass_scale"]
            outs.append(x)
        x = torch.cat([outs[5], outs[4][..., 256:384], outs[3][..., 384:512]], -1)
        return self.fewer(x, n, self.v["encoder.downsample_output.bias"].softmax(0)), (n + 1) // 2


rows = [json.loads(v) for v in open(f"{sets}/{s}.jsonl", encoding="utf-8")]
text = {d["n"]: d["text"] for d in map(json.loads, open(published, encoding="utf-8"))}
rows = [(i, r) for i, r in enumerate(rows) if 16000 <= r["size"] <= 480000][::every]
sound = np.load(f"{sets}/{s}.npy", mmap_mode="r")
z = Theirs(folder)


@torch.inference_mode()
def one(job):
    torch.set_num_threads(1)
    i, r = job
    f = Z.features(torch.from_numpy(sound[r["start"]:r["start"] + r["size"]].astype(np.float32) / 32768))
    out = []
    for e, n in (Z.Zipformer.encode(plain, [f]), z.run(torch.cat([f, torch.full((40, 80), float(np.log(1e-10)))])[None], torch.tensor([len(f)]))):
        out.append(z.text([t for t, _ in z.search(e, n, 4)[0]]) == text[r.get("n", i)])
    return out


plain = Z.Zipformer(folder)
with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:
    got = pool.map(one, rows, 8)
print(f"{s}: {len(got)} clips; the published text exactly: alone {sum(a for a, _ in got)}, padded as in the maker's batches {sum(b for _, b in got)}")
