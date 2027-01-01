"""How far rounded weights move the probabilities on clips that were not used for fitting: distance.py MODEL_DIR CLIPS.jsonl OUT.jsonl NAME=FILE.pt ... [plain] [inputs]

The original's greedy tokens are forced. For every step of 40 ms the divergence (KL) between the original's and the rounded model's probabilities is taken; the sum over
a clip counts per token. plain: 4 bits by plain rounding; inputs: original weights, only the inputs rounded to 8 bits.
"""
import json
import os
import sys
import time

import torch

import fit
import zipformer as Z


def joint(z, x, n, paths):
    """Log probabilities at every step along the given paths, all clips one after the other."""
    e, out = z.lin("joiner.encoder_proj", x), []
    for i, v in enumerate(paths):
        m = int(n[i])
        ctx, last, at = torch.zeros(m, 3, dtype=torch.long), [-1, -1, 0], 0
        for tok, t in v + [(0, m)]:
            ctx[at:t + 1] = torch.tensor(last)
            last, at = last[1:] + [tok], t + 1
        out.append(z.join(e[i, :m], z.predict(ctx)).log_softmax(-1))
    return out


def plain(z):
    for n in z.names:
        w = z.mat[n]
        if n.endswith("linear_pos"):
            continue
        if fit.re.search(fit.PLAN[0][0], n):
            z.mat[n] = fit.whole(*fit.eight_bits(w), 32)
            continue
        full = -(-w.shape[1] // 128) * 128
        g = torch.nn.functional.pad(w, (0, full - w.shape[1])).view(len(w), -1, 128)
        lv, im = fit.fewer.Levels("4"), torch.ones(128)
        s = torch.cat([fit.fewer.search(g[:, k], im, lv) for k in range(g.shape[1])], 1)
        z.mat[n] = fit.whole(lv.near(g / s[..., None]).view(len(w), full)[:, :w.shape[1]], s, 128)
    z.v[fit.EMB + ".weight"] = fit.whole(*fit.eight_bits(z.v[fit.EMB + ".weight"]), 32)
    z.round_x = Z.round_x


@torch.inference_mode()
def main():
    folder, meta, out, *what = sys.argv[1:]
    torch.set_num_threads(os.cpu_count())
    clips = fit.sounds(meta)
    feats = [Z.features(Z.pieces(c["wav"])[0]) for c in clips]
    groups = Z.batches([len(x) for x in feats], 9000, 32)
    z, ref = Z.Zipformer(folder), []
    for g in groups:
        x, n = z.encode([feats[i] for i in g])
        paths = z.search(x, n, 1)
        ref.append((g, n, paths, joint(z, x, n, paths)))
    print(f"{len(clips)} clips, {sum(map(len, feats)) / 6000:.1f} min, {sum(len(p) for r in ref for p in r[2])} tokens", flush=True)
    for w in what:
        t = time.time()
        name, _, path = w.partition("=")
        z = Z.Zipformer(folder)
        if path:
            fit.put(z, path)
        elif name == "plain":
            plain(z)
        else:
            z.round_x = Z.round_x
        per, kinds = {}, {}
        for g, n, paths, lp in ref:
            x, m = z.encode([feats[i] for i in g])
            for i, v, a, b in zip(g, paths, lp, joint(z, x, m, paths)):
                kl = float((a.exp() * (a - b)).sum())
                flip = int((a.argmax(-1) != b.argmax(-1)).sum())
                per[clips[i]["name"]] = [round(kl, 5), len(v), flip]
                for k in (clips[i].get("kind", "clip"), "all"):
                    r = kinds.setdefault(k, [0.0, 0, 0])
                    r[0], r[1], r[2] = r[0] + kl, r[1] + len(v), r[2] + flip
        with open(out, "a") as f:
            f.write(json.dumps(dict(what=name, kinds=kinds, per=per)) + "\n")
        print(f"{name}: " + "  ".join(f"{k} {a / max(b, 1):.4f} ({c} steps of {b} tokens)" for k, (a, b, c) in sorted(kinds.items())) + f"  {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
