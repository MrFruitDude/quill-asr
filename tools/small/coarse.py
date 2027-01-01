"""Weights for an entropy coder: coarse.py MODEL_DIR CLIPS.jsonl OUT.pt --matter MATTER.pt --c C|--bits B [--plan PLAN.json] [--moments MOMENTS.pt] [options]

As fit.py, but with one step for a whole row, chosen by how much the row matters, instead of one for 128 inputs that lets their largest weight sit on -8. If a coder
stores the codes in as many bits as they carry, even steps are the best there is, and a bit is well spent where importance * what is left of the inputs * step^2 is
the same for all rows: c^2. So one number c moves the whole model along the curve of size against error. Codes stay within -8 to 7.

Steps are kept in f16 with 4 bits behind the first one, so they cost a byte per row at most.

--bits B     with --moments: finds the c that makes the matrices need about B bits a weight
--power P    how far the importances are believed: 0 all rows alike, 1 (default) fully
--center     what the rounding does to the mean of an output goes into its bias, and only the rest counts as an error (not with --moments)
--thrift T   round towards zero where that saves bits: 1 = as much as a bit is worth on the curve, 0 (default) = to the nearest
--rest       the first stage and the joiner, which bear few bits badly, by the same rule, but with codes up to 127 instead of plain 8 bits
--slim K,O   numbers outside of the large matrices with fewer digits: K bits behind the first one for small convolutions and places, O for biases, norms and mixing
             factors. They stay f32, but with lower bytes of zero, which the small form of the file stores for nothing
--moments    every matrix by itself, from the inputs' statistics of an earlier fit. Fast; otherwise layer behind layer

PLAN.json as in fit.py; matrices whose levels are not "4" are rounded as there. OUT.pt also holds these numbers, so read it with own.py.
"""
import json
import math
import os
import sys
import time

import torch

import fewer
import fit
import zipformer as Z

GROUP = 128


def shorter(x, bits):
    """With so many bits behind the first."""
    m, e = torch.frexp(x)
    return torch.ldexp(torch.round(m * 2 ** (bits + 1)) / 2 ** (bits + 1), e)


def rough(s):
    """To f16 with 4 bits behind the first."""
    return shorter(s, 4).half().float().clamp_min(1e-7)


def slim(z, kernels, others):
    """All numbers that no fit touches, shorter: name -> tensor, for own.py."""
    out = {n: shorter(w, kernels) for n, w in z.mat.items() if n.endswith("linear_pos")}
    for k, x in z.v.items():
        if not k.startswith(fit.EMB) and not k.endswith("log_scale"):
            out[k] = shorter(x, kernels if x.dim() > 2 else others)
    return out | {n + ".bias": shorter(b, others) for n, b in z.bias.items()}


class Thrifty(fewer.Levels):
    """To the nearest code, or a little below it: for a normal distribution of size d (in steps) one more bit is worth as much as rounding x (1 - 1 / 12 d^2)."""

    def __init__(self, keep, low, high):
        super().__init__("4")
        self.keep, self.low, self.high = keep, low, high  # keep: rows

    def near(self, x):
        return torch.round(x * (self.keep if x.dim() == 1 else self.keep[:, None])).clamp_(self.low, self.high)


def gptq(w, s, u, lv):
    """Codes for given steps (rows x 1); each error is pushed into the columns still to come."""
    cols, w, q = w.shape[1], w.clone(), torch.empty_like(w)
    for j in range(0, cols, 128):
        e = min(j + 128, cols)
        g, err = w[:, j:e], w.new_empty(len(w), e - j)
        for i in range(e - j):
            c = j + i
            q[:, c] = lv.near(g[:, i] / s[:, 0])
            err[:, i] = (g[:, i] - q[:, c] * s[:, 0]) / u[c, c]
            if c + 1 < e:
                g[:, i + 1:].addr_(err[:, i], u[c, c + 1:e], alpha=-1)
        if e < cols:
            w[:, e:] -= err @ u[j:e, e:]
    return q


def ready(w, h, matter, damp, big_first, high=7):
    """What the steps depend on, except for c."""
    hd = fewer.damped(h, damp)
    order = torch.argsort(hd.diagonal(), descending=True) if big_first else torch.arange(len(hd))
    u, hf = fewer.upper(hd[order][:, order]), hd.float()
    left = float((1 / u.diagonal() ** 2).mean())
    finest = fewer.search(w, hf.diagonal(), fewer.Levels("4")).abs() if high == 7 else w.abs().amax(1, keepdim=True) / high
    matter = 0.97 * matter + 0.03 * matter.mean()
    size = (w ** 2).mean(1, keepdim=True).sqrt()
    return order, u, hf, 1 / (matter[:, None] * left).sqrt(), finest, size


def steps(c, wide, finest, size):
    return rough(torch.maximum(torch.minimum(c * wide, 4 * size), finest))  # beyond 4 times its size nothing is left of a row anyway


def coarse(w, h, matter, c, damp, big_first, thrift, high=7):
    order, u, hf, *what = ready(w, h, matter, damp, big_first, high)
    s, size = steps(c, *what), what[2]
    lv = Thrifty((1 - thrift / (12 * (size / s)[:, 0] ** 2)).clamp_min(0.5), -8 if high == 7 else -high, high)
    q = torch.empty_like(w)
    q[:, order] = gptq(w[:, order], s, u, lv)
    for _ in range(2):
        new = fewer.rescale(w, q, s, hf)
        s = rough(torch.where((new > 0.7 * s) & (new < 1.5 * s), new, s))
        fewer.descend(w, q, s, hf, lv)
    new = fewer.rescale(w, q, s, hf)
    s = rough(torch.where((new > 0.7 * s) & (new < 1.5 * s), new, s))
    return q.to(torch.int8), s


def bits(v, cols):
    """About what a coder needs: every row a discrete normal distribution with the mean square v."""
    v = v.clamp_min(1e-4)
    x = torch.arange(-140, 141).float()
    a = torch.logspace(-4, 3, 300)  # 1 / (2 sigma^2) to try, and the mean square and bits that belong to it
    p = torch.exp(-a[:, None] * x ** 2)
    p = p / p.sum(1, keepdim=True)
    have, cost = (p * x ** 2).sum(1), -(p * p.clamp_min(1e-30).log2()).sum(1)
    at = torch.searchsorted(-have, -v).clamp(1, len(a) - 1)
    t = ((have[at - 1] - v) / (have[at - 1] - have[at]).clamp_min(1e-12)).clamp(0, 1)
    return float((cost[at - 1] * (1 - t) + cost[at] * t).sum() * cols)


def matrix(moments):
    r, d = moments
    d = d.float().sqrt()
    return r.float() * d[:, None] * d


class Fitter(fit.Fitter):
    def __init__(self, z, plan, matter, c, more):
        super().__init__(z, plan)
        self.matter, self.c, self.more, self.kl, self.size, self.count, self.biases, self.rest = matter, c, more, 0.0, 0.0, 0, {}, (0.0, 0)
        self.center, self.thrift = "--center" in sys.argv, float(fit.opt("--thrift", "0"))

    def alone(self, n, w):
        """The first stage and the joiner: with the inputs the original gives them, if the plan wants few bits."""
        rest = "--rest" in sys.argv
        if n not in self.more or self.how(n)[0] != "4" and not rest:
            return super().alone(n, w)
        self.finish(n, matrix(self.more[n]), False, None, 127 if rest else 7)
        return self.z.mat[n]

    def fit(self, n, inputs, masks, stream=None):
        if self.how(n)[0] != "4":
            return super().fit(n, inputs, masks, stream)
        w = self.z.mat[n]
        h, total, mean = torch.zeros(w.shape[1], w.shape[1]), 0.0, torch.zeros(w.shape[1])
        for i, (x, m) in enumerate(zip(inputs, masks)):
            x = Z.round_x(x[m])
            u = 1 / (stream[i][m] ** 2).mean(-1, keepdim=True).clamp_min(1e-6) if stream is not None else torch.ones(len(x), 1)
            h.addmm_((x * u).T, x)
            mean += (x * u).sum(0)
            total += float(u.sum())
        h, mean = h / total, mean / total
        if self.center and n in self.z.bias:
            h -= mean[:, None] * mean
            self.finish(n, h, stream is not None, mean)
        else:
            self.finish(n, h, stream is not None)

    def finish(self, n, h, writes, mean=None, high=7):
        z, w = self.z, self.z.mat[n]
        q, s = coarse(w, h, self.matter[n], self.c, 0.1 if writes else 0.03, writes, self.thrift, high)
        level, group = ("4", GROUP) if high == 7 else ("8", 32)
        s = s.half() if high == 7 else s
        self.out[n] = (level, q, s.repeat(1, -(-w.shape[1] // group)), group)
        z.mat[n] = fit.whole(*self.out[n][1:])
        if mean is not None:
            self.biases[n] = z.bias[n] = z.bias[n] + (w - z.mat[n]) @ mean
        self.log.append(fewer.error(w, z.mat[n], h))
        self.kl += 0.5 * float((self.matter[n] * fewer.row_errors(w, z.mat[n], h)).sum())
        need = bits((q.float() ** 2).mean(1), q.shape[1])
        if high == 7:
            self.size, self.count = self.size + need, self.count + q.numel()
        else:
            self.rest = (self.rest[0] + need, self.rest[1] + q.numel())


@torch.inference_mode()
def by_themselves(f, moments):
    z = f.z
    if fit.opt("--bits"):
        few = [n for n in z.names if f.how(n)[0] == "4" and n in moments]
        writes = lambda n: n.endswith("out_proj")
        what = [(z.mat[n].shape[1], *ready(z.mat[n], matrix(moments[n]), f.matter[n], 0.1 if writes(n) else 0.03, writes(n))[3:]) for n in few]
        count, low, high = sum(cols * len(size) for cols, _, _, size in what), 1e-7, 1.0
        for _ in range(30):
            f.c = math.sqrt(low * high)
            need = sum(bits((size / steps(f.c, wide, finest, size))[:, 0] ** 2 + 1 / 12, cols) for cols, wide, finest, size in what) / count
            low, high = (f.c, high) if need > float(fit.opt("--bits")) else (low, f.c)
    z.v[fit.EMB + ".weight"] = f.alone(fit.EMB, z.v[fit.EMB + ".weight"])
    for n in z.names:
        if n.endswith("linear_pos"):
            continue
        if f.how(n)[0] == "4" and n in moments:
            f.finish(n, matrix(moments[n]), n.endswith("out_proj"))
        else:
            z.mat[n] = f.alone(n, z.mat[n])


@torch.inference_mode()
def main():
    c, t0, made = float(fit.opt("--c", "1")), time.time(), []
    more = torch.load(fit.opt("--matter"))
    power, matter = float(fit.opt("--power", "1")), more["matter"]
    mean = math.exp(float(torch.cat(list(matter.values())).clamp_min(1e-30).log().mean()))
    matter = {n: mean * (v / mean) ** power for n, v in matter.items()}

    def make(z, plan):
        made.append(Fitter(z, plan, matter, c, more["moments"]))
        return made[0]

    if fit.opt("--moments"):
        torch.set_num_threads(os.cpu_count())
        plan = json.load(open(fit.opt("--plan"))) if fit.opt("--plan") else fit.PLAN
        by_themselves(make(Z.Zipformer(sys.argv[1]), plan), torch.load(fit.opt("--moments")))
    else:
        real, fit.Fitter = fit.Fitter, make  # fit.main does everything else
        fit.main()
        fit.Fitter = real
    f = made[0]
    other = {n + ".bias": b for n, b in f.biases.items()}
    if fit.opt("--slim"):
        other = slim(f.z, *map(int, fit.opt("--slim").split(",")))
    torch.save(f.out | {"other": other}, sys.argv[3])
    print(f"COARSE DONE c {f.c:.3g} {' '.join(sys.argv[4:])}: {f.count / 1e6:.1f} M weights, about {f.size / f.count:.3f} bits, rest {f.rest[0] / max(f.rest[1], 1):.2f}, KL per token {f.kl:.4f} (calculated), {time.time() - t0:.0f} s")
    with open(sys.argv[3] + ".json", "w") as g:
        json.dump(dict(c=f.c, options=sys.argv[4:], bits=f.size / f.count, count=f.count, kl=f.kl), g)


if __name__ == "__main__":
    main()
