"""Few-bit weights for the small model, fitted on a CPU: fit.py MODEL_DIR CLIPS.jsonl OUT.pt [--plan PLAN.json] [--floats OUT2.pt] [--moments OUT3.pt]

Matrix after matrix in the order in which the sound passes them, each behind the already rounded ones, with inputs rounded to 8 bits as in the engine. Columns are
rounded one after another and the error is pushed into the columns still to come (GPTQ), then levels and scales are improved in turns (fewer.py). One scale (f16) for
128 inputs of a row, the last group may be shorter; or one for a whole row. Errors of matrices that write into the stream count relative to the size of the frame. Nothing is trained.

PLAN.json: [[regex, levels, group], ...], the first that matches counts; levels "8" or a name in fewer.LEVELS, group 0 for one scale per row. Without a plan: 4 bits,
but 8 for the first stage, the joiner and the embedding. The first stage and the joiner are rounded without sound (least squares). The table of places and all vectors
stay f32. OUT.pt: name -> (levels, codes int8, scales, inputs per scale). --floats: name -> the rounded matrix itself.
--moments: name -> (correlation of the inputs f16, mean squares f32), as this fit saw them: H[i, j] = c[i, j] * sqrt(d[i] * d[j]).
"""
import json
import os
import re
import sys
import time

import soundfile as sf
import torch

import fewer
import zipformer as Z
from noisy import spoil

GROUP = 128
PLAN = [["^encoder_embed|^joiner|embedding", "8", 32], [".*", "4", GROUP]]
EMB = "decoder.embedding"


def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


# ---------------------------------------------------------------- rounded weights

def eight_bits(w):
    """One scale for 32 inputs and the rule of FORMAT.md that lets AVX2 add two products in 16 bits."""
    rows, cols = w.shape
    assert cols % 32 == 0
    g = w.view(rows, -1, 32)
    s = (g.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    for _ in range(200):
        q = torch.round(g / s).clamp(-127, 127)
        p = q.reshape(rows, -1, 4, 2, 2, 2).transpose(3, 4).reshape(rows, q.shape[1], 8, 4)
        m = torch.maximum(p.clamp_min(0).sum(-1), (-p).clamp_min(0).sum(-1)).amax(-1, keepdim=True)
        if not bool((m > 128).any()):
            return q.reshape(rows, cols).to(torch.int8), s[..., 0]
        s = torch.where(m > 128, s * (m / 128).clamp_min(1.002), s)
    raise RuntimeError("the rule was not reached")


def few_bits(w, h, level, group, damp, big_first, rounds=2):
    """w: rows x cols, h: second moments of the inputs. Zero columns fill the last group; they are cut off again."""
    cols = w.shape[1]
    full = -(-cols // (group or GROUP)) * (group or GROUP)
    group = group or full
    lv, mean = fewer.Levels(level), float(h.diagonal().mean())
    hd = torch.eye(full, dtype=torch.float64) * mean
    hd[:cols, :cols] = h.double()
    hd[:cols, :cols].diagonal().add_(damp * mean)
    wp = torch.zeros(len(w), full)
    wp[:, :cols] = w
    order = torch.argsort(hd.diagonal(), descending=True) if big_first else None
    u, hf = fewer.upper(hd if order is None else hd[order][:, order]), hd.float()
    q, s = fewer.gptq(wp, group, u, hf.diagonal(), lv, order)
    q, s = fewer.polish(wp, q, s, hf, lv, rounds)
    return q[:, :cols].to(torch.int8), s


def whole(q, s, group):
    """Codes and scales back to a matrix."""
    return q.float() * s.float().repeat_interleave(group, 1)[:, :q.shape[1]]


def put(z, path):
    for n, (_, q, s, group) in torch.load(path).items():
        if n == EMB:
            z.v[EMB + ".weight"] = whole(q, s, group)
        else:
            assert q.shape == z.mat[n].shape, n
            z.mat[n] = whole(q, s, group)
    z.round_x = Z.round_x


# ---------------------------------------------------------------- the fit

class Fitter:
    def __init__(self, z, plan):
        self.z, self.plan, self.out, self.log, self.moments = z, [(re.compile(r), v, g) for r, v, g in plan], {}, [], None

    def alone(self, n, w):
        """Rounding without sound."""
        level, group = self.how(n)
        q, s = eight_bits(w) if level == "8" else few_bits(w, torch.eye(w.shape[1]), level, group, 0.01, False)
        self.out[n] = (level, q, s if level == "8" else s.half(), group or w.shape[1])
        return whole(*self.out[n][1:])

    def how(self, n):
        return next((v, g) for r, v, g in self.plan if r.search(n))

    def fit(self, n, inputs, masks, stream=None):
        """inputs: per batch the matrix' inputs, masks: which frames are there, stream: per batch what the result is added to."""
        z, w = self.z, self.z.mat[n]
        level, group = self.how(n)
        if level == "8":
            z.mat[n] = self.alone(n, w)
            return
        c = w.shape[1]
        h, total = torch.zeros(c, c), 0.0
        for i, (x, m) in enumerate(zip(inputs, masks)):
            x = Z.round_x(x[m])
            u = 1 / (stream[i][m] ** 2).mean(-1, keepdim=True).clamp_min(1e-6) if stream is not None else torch.ones(len(x), 1)
            h.addmm_((x * u).T, x)
            total += float(u.sum())
        h /= total
        if self.moments is not None:
            d = h.diagonal().clamp_min(1e-20)
            self.moments[n] = ((h / (d[:, None] * d).sqrt()).half(), d.clone())
        q, s = few_bits(w, h, level, group, 0.1 if stream is not None else 0.03, stream is not None)
        self.out[n] = (level, q, s.half(), group or c)
        z.mat[n] = whole(*self.out[n][1:])
        self.log.append(fewer.error(w, z.mat[n], h))

    def through(self, n, inputs):
        return [self.z.lin(n, x) for x in inputs]

    def pair(self, p, xs, masks, middle):
        """A step of a layer: in_proj, something without weights to fit, out_proj, added to the stream."""
        self.fit(p + "in_proj", xs, masks)
        hs = [middle(i, y) for i, y in enumerate(self.through(p + "in_proj", xs))]
        self.fit(p + "out_proj", hs, masks, xs)
        return [x + y for x, y in zip(xs, self.through(p + "out_proj", hs))]

    def layer(self, p, xs, masks, heads):
        z = self.z
        first = xs
        self.fit(p + "self_attn_weights.in_proj", xs, masks)
        a = [z.attention(p + "self_attn_weights.", x, m, heads) for x, m in zip(xs, masks)]

        def look(i, y):
            b, t, _ = y.shape
            return (a[i] @ y.view(b, t, heads, -1).transpose(1, 2)).transpose(1, 2).reshape(b, t, -1)

        def mix(i, y):
            s, v, f = y.chunk(3, -1)
            return (a[i][:, 0] @ (v * s.tanh())) * f

        def conv(c):
            w = z.v[p + c + "depthwise_conv.weight"]

            def go(i, y):
                v, s = y.chunk(2, -1)
                v = (v * s.sigmoid() * masks[i][..., None]).transpose(1, 2)
                return Z.swoosh_r(torch.nn.functional.conv1d(v, w, z.v[p + c + "depthwise_conv.bias"], 1, w.shape[2] // 2, groups=len(w)).transpose(1, 2))
            return go

        ff = lambda i, y: Z.swoosh_l(y)
        for name, middle in (("feed_forward1.", ff), ("nonlin_attention.", mix), ("self_attn1.", look), ("conv_module1.", conv("conv_module1.")), ("feed_forward2.", ff)):
            xs = self.pair(p + name, xs, masks, middle)
        xs = [f + (x - f) * z.v[p + "bypass_mid.bypass_scale"] for f, x in zip(first, xs)]
        for name, middle in (("self_attn2.", look), ("conv_module2.", conv("conv_module2.")), ("feed_forward3.", ff)):
            xs = self.pair(p + name, xs, masks, middle)
        return [f + (z.norm(p + "norm", x) - f) * z.v[p + "bypass.bypass_scale"] for f, x in zip(first, xs)]


def sounds(meta):
    """Samples of all clips; those marked are spoiled as in meetings and phone calls, always in the same way."""
    clips = [json.loads(x) for x in open(meta, encoding="utf-8")]
    raw = [sf.read(c["file"], dtype="float32")[0] for c in clips]
    marked = [i for i, c in enumerate(clips) if c.get("spoil")]
    for k, i in enumerate(marked):
        clips[i]["wav"] = torch.from_numpy(spoil(raw[i], k, raw[marked[(k + 7) % len(marked)]]).astype("float32"))
    for i, c in enumerate(clips):
        c.setdefault("wav", torch.from_numpy(raw[i]))
    return clips


@torch.inference_mode()
def main():
    folder, meta, path = sys.argv[1:4]
    t0 = time.time()
    torch.set_num_threads(os.cpu_count())
    z = Z.Zipformer(folder)
    clips = sounds(meta)
    feats = [Z.features(Z.pieces(c["wav"])[0]) for c in clips]
    f = Fitter(z, json.load(open(opt("--plan"))) if opt("--plan") else PLAN)
    f.moments = {} if opt("--moments") else None
    z.v[EMB + ".weight"] = f.alone(EMB, z.v[EMB + ".weight"])
    z.round_x = Z.round_x
    groups = Z.batches([len(x) for x in feats], 9000, 32)
    print(f"{len(clips)} clips, {sum(map(len, feats)) / 6000:.0f} min, {len(groups)} batches", flush=True)
    for n in z.names:
        if n.startswith(("encoder_embed", "joiner")):
            z.mat[n] = f.alone(n, z.mat[n])
    xs, ns, there = [], [], []
    for g in groups:
        n = torch.tensor([len(feats[i]) for i in g])
        x = torch.zeros(len(g), int(n.max()), 80)
        for k, i in enumerate(g):
            x[k, :len(feats[i])] = feats[i]
        x, m = z.subsample(x, n)
        xs.append(x), ns.append((n - 7) // 2), there.append(m)
    outs = []
    for i, k in enumerate(z.steps):
        w, t = z.widths[i], time.time()
        xs = [x[..., :w] if x.shape[-1] >= w else torch.nn.functional.pad(x, (0, w - x.shape[-1])) for x in xs]
        before, masks = xs, there
        if k > 1:
            s = z.v[f"encoder.encoders.{i}.downsample.bias"].softmax(0)
            xs, masks = [z.fewer(x, n, s) for x, n in zip(xs, ns)], [m[:, ::k] for m in there]
        for j in range(z.layers[i]):
            xs = f.layer(f"{z.prefix(i)}layers.{j}.", xs, masks, z.heads[i])
        z.table.clear()
        if k > 1:
            s = z.v[f"encoder.encoders.{i}.out_combiner.bypass_scale"]
            xs = [b + (x.repeat_interleave(k, 1)[:, :b.shape[1]] - b) * s for b, x in zip(before, xs)]
        outs.append(xs)
        print(f"stack {i}: {time.time() - t:.0f} s, error of the outputs {min(f.log):.4f} to {max(f.log):.4f}, middle {sorted(f.log)[len(f.log) // 2]:.4f}", flush=True)
        f.log.clear()
    torch.save(f.out, path)
    if opt("--floats"):
        torch.save({n: whole(*v[1:]) for n, v in f.out.items()}, opt("--floats"))
    if opt("--moments"):
        torch.save(f.moments, opt("--moments"))
    kinds = {}
    for level, q, *_ in f.out.values():
        kinds[level] = kinds.get(level, 0) + q.numel()
    print(f"FIT DONE {opt('--plan', '4 bits')}: {len(f.out)} matrices, weights by levels {kinds}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
