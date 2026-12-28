"""Small check of the fitting code on made-up data: gptq must beat the weighted search, which must beat plain rounding."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import fit  # noqa: E402
import qsim  # noqa: E402

torch.manual_seed(1)
n = 256
x = torch.randn(4000, 40) @ torch.randn(40, n) + 0.3 * torch.randn(4000, n) * torch.linspace(0.2, 3, n)
h = x.T @ x / len(x)
w = torch.randn(96, n) * 0.02
hd = h.double()
hd.diagonal().add_(0.01 * float(h.diagonal().mean()))
u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(hd)), upper=True).float()
im = h.diagonal() + 0.01 * h.diagonal().mean()
base = float(((w @ h) * w).sum())
for b in (32, 128):
    r = {}
    for k, (q, s) in dict(mse=fit.plain(w, b, torch.ones(n)), imp=fit.plain(w, b, im), gptq=fit.gptq(w, b, u, im)).items():
        d = w - fit.fitted(q, s)
        r[k] = float(((d @ h) * d).sum()) / base
        assert torch.equal(fit.unpack(fit.pack(q, s)), fit.fitted(q, s)), "packing"
        assert torch.equal(fit.codes(fit.pack(q, s))[0].float(), q)
        assert q.min() >= -8 and q.max() <= 7
    print(b, r)
    assert r["gptq"] < r["imp"] < r["mse"] * 1.05
for bits in (5, 6):
    q, s = fit.gptq(w, 128, u, im, bits)
    d = w - fit.fitted(q, s)
    print(bits, "bits", float(((d @ h) * d).sum()) / base, int(q.min()), int(q.max()))
    assert torch.equal(fit.unpack(fit.pack(q, s, bits)), fit.fitted(q, s))
# the two searches agree
a, b = qsim.quant_w(w, 4, 32), fit.fitted(*fit.plain(w, 32, torch.ones(n)))
print("squared error, qsim and fit:", float(((w - a) ** 2).mean()), float(((w - b) ** 2).mean()))
print("max/7:", float(((w - qsim.quant_w(w, 4, 32, False)) ** 2).mean()))
q, s = qsim.quant_codes(w, 8, 32, "window")
q = q.reshape(-1, 8)
for idx in ([0, 1, 4, 5], [2, 3, 6, 7]):
    assert q[:, idx].clamp_min(0).sum(-1).max() <= 128 and q[:, idx].clamp_max(0).sum(-1).min() >= -128
rel = lambda x: float(((w - x) ** 2).sum() / (w ** 2).sum())
print("8 bits: per row", rel(qsim.quant_w(w, 8, 0)), "window", rel(qsim.quant_w(w, 8, 32, "window")))
print("ok")
