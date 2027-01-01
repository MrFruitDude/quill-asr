"""Better rounding at the same number of bits, and fewer bits. Used by fit.py and coarse.py; nothing here is trained.

The error of a rounded matrix is tr(D H D^T), D = W - W_rounded, H = the inputs' second moments. A rounded weight is
level * scale; the levels are a short list of whole numbers of at most 8 in size (so that the 4-bit kernels can multiply
them), the scale belongs to a row and a group of inputs.

  gptq       round column after column and push each error into the columns still to come
  descend    afterwards go over the columns again: with all others fixed, take the best level (never makes it worse)
  rescale    with the levels fixed, the best scales of a row all together (least squares)
  stretch    factors per input that even out the work; they are folded into whatever makes the input
"""
import torch

LEVELS = {
    "ternary": (-1, 0, 1),
    "2-zero": (-2, -1, 0, 1),
    "4": tuple(range(-8, 8)),
    "3": tuple(range(-4, 4)),
    "3-odd": (-7, -5, -3, -1, 1, 3, 5, 7),
    "3-wide": (-8, -5, -3, -1, 1, 3, 5, 8),
    "3-zero": (-8, -5, -3, -1, 0, 2, 4, 7),
    "2-odd": (-3, -1, 1, 3),
    "2-wide": (-7, -2, 2, 7),
    "3.5": (-7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 5),  # 11 levels: two weights in 7 bits
    "3.32": tuple(range(-5, 5)),  # 10 levels: three weights in 10 bits
    "2.5": (-5, -2, 0, 2, 5),  # 5 levels: three weights in 7 bits
}


class Levels:
    def __init__(self, name):
        self.v = torch.tensor(LEVELS[name], dtype=torch.float32)
        self.mid = (self.v[1:] + self.v[:-1]) / 2
        self.lo, self.hi = float(self.v[0]), float(self.v[-1])
        self.even = bool(((self.v[1:] - self.v[:-1]) == 1).all())

    def near(self, x):
        if self.even:
            return torch.round(x).clamp_(self.lo, self.hi)
        if self.v.device != x.device:
            self.v, self.mid = self.v.to(x.device), self.mid.to(x.device)
        return self.v[torch.bucketize(x.contiguous(), self.mid)]


def half(s):
    s = s.half().float()
    return torch.where(s == 0, torch.full_like(s, 1e-7), s)


def search(g, im, lv, steps=16, low=0.35):
    """Best scale for each row of g (rows x group), inputs weighted by im. Returns rows x 1."""
    if len(lv.v) <= 4:  # few levels: the best scale is far below the largest weight, most of all for a whole row
        steps, low = 40, 0.06
    mx = g.gather(-1, g.abs().argmax(-1, keepdim=True))
    mx = torch.where(mx.abs() < 1e-12, torch.full_like(mx, 1e-12), mx)
    best = bs = None
    for f in torch.linspace(low, 1.0, steps).tolist():
        for lim in {lv.lo, lv.hi} if abs(lv.lo) != lv.hi else (lv.hi,):
            s = mx * f / lim
            q = lv.near(g / s)
            qi = q * im
            s = (g * qi).sum(-1, keepdim=True) / (q * qi).sum(-1, keepdim=True).clamp_min(1e-20)
            e = ((g - q * s) ** 2 * im).sum(-1, keepdim=True)
            if best is None:
                best, bs = e, s
            else:
                m = e < best
                best, bs = torch.where(m, e, best), torch.where(m, s, bs)
    return half(bs)


def damped(h, damp):
    d = h.double().clone()
    d.diagonal().add_(damp * float(h.diagonal().mean()))
    return d


def upper(hd):
    """Upper Cholesky factor of the inverse; 1 / diagonal^2 is what is left of an input once later ones made up for it."""
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(hd)), upper=True).float()


def spread(s, cols):
    return s.repeat_interleave(cols // s.shape[1], 1)


def gptq(w, group, u, im, lv, order=None):
    """Codes and scales. order: the columns' turn; scales are then fixed beforehand, because groups fill up in any order."""
    rows, cols = w.shape
    w = w.clone()
    q, s = torch.empty_like(w), w.new_empty(rows, cols // group)
    if order is None:
        block = min(group, 128)
        for j in range(0, cols, block):
            e = j + block
            if j % group == 0:
                sc = search(w[:, j:j + group], im[j:j + group], lv)
                s[:, j // group] = sc[:, 0]
            g, err = w[:, j:e], w.new_empty(rows, block)
            for i in range(block):
                c = j + i
                q[:, c] = lv.near(g[:, i] / sc[:, 0])
                err[:, i] = (g[:, i] - q[:, c] * sc[:, 0]) / u[c, c]
                if i + 1 < block:
                    g[:, i + 1:].addr_(err[:, i], u[c, c + 1:e], alpha=-1)
            if e < cols:
                w[:, e:] -= err @ u[j:e, e:]
        return q, s
    for j in range(0, cols, group):
        s[:, j // group] = search(w[:, j:j + group], im[j:j + group], lv)[:, 0]
    sc = spread(s, cols)[:, order]
    w, block = w[:, order], 128
    p = torch.empty_like(w)
    for j in range(0, cols, block):
        e = min(j + block, cols)
        g, err = w[:, j:e], w.new_empty(rows, e - j)
        for i in range(e - j):
            c = j + i
            p[:, c] = lv.near(g[:, i] / sc[:, c])
            err[:, i] = (g[:, i] - p[:, c] * sc[:, c]) / u[c, c]
            if c + 1 < e:
                g[:, i + 1:].addr_(err[:, i], u[c, c + 1:e], alpha=-1)
        if e < cols:
            w[:, e:] -= err @ u[j:e, e:]
    q[:, order] = p
    return q, s


def descend(w, q, s, h, lv, sweeps=1):
    """In place on q. h: damped moments, f32."""
    cols = w.shape[1]
    sc = spread(s, cols)
    now = q * sc
    g = (w - now) @ h
    d = h.diagonal()
    for _ in range(sweeps):
        for j in range(0, cols, 128):
            e = min(j + 128, cols)
            hb, gb, old = h[j:e, j:e], g[:, j:e].clone(), now[:, j:e].clone()
            for i in range(e - j):
                c = j + i
                q[:, c] = lv.near((now[:, c] + gb[:, i] / d[c]) / sc[:, c])
                new = q[:, c] * sc[:, c]
                gb.addr_(new - now[:, c], hb[i], alpha=-1)
                now[:, c] = new
            g -= (now[:, j:e] - old) @ h[j:e]
    return q


def rescale(w, q, s, h):
    rows, cols = w.shape
    n = s.shape[1]
    b = cols // n
    a, r = w.new_empty(rows, n, n), w.new_empty(rows, n)
    hw = w @ h
    for i in range(n):
        p = q[:, i * b:(i + 1) * b] @ h[i * b:(i + 1) * b]
        a[:, i] = (p * q).reshape(rows, n, b).sum(-1)
        r[:, i] = (hw[:, i * b:(i + 1) * b] * q[:, i * b:(i + 1) * b]).sum(-1)
    a.diagonal(dim1=1, dim2=2).add_(1e-6 * a.diagonal(dim1=1, dim2=2).mean(-1, keepdim=True) + 1e-20)
    new = torch.linalg.solve(a.double().cpu(), r.double().cpu()).float().to(w.device)  # many small systems: some cards have no code for that
    ok = new.isfinite().all(-1, keepdim=True)
    return half(torch.where(ok, new, s))


def polish(w, q, s, h, lv, rounds=3):
    for _ in range(rounds):
        s = rescale(w, q, s, h)
        descend(w, q, s, h, lv)
    return q, rescale(w, q, s, h)


def stretch(w, left, power=1.0):
    """Factor per input, applied as (w / a) and (x * a). Minimizes size(w)^2 * sum(left) under one scale per group:
    a^4 = mean(w^2) / left, left = what remains of an input's square (1 / u_cc^2, or its mean square)."""
    a = ((w ** 2).mean(0).clamp_min(1e-12) / left.clamp_min(1e-20)) ** (power / 4)
    a = a / a.log().mean().exp()
    return a.clamp(1 / 16, 16)


def error(w, new, h):
    d = w - new
    return float(((d @ h) * d).sum()) / float(((w @ h) * w).sum())


def row_errors(w, new, h):
    d = w - new
    return ((d @ h) * d).sum(-1)
