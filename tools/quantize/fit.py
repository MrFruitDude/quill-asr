"""Fit 4-bit weights to calibration audio: fit.py MODEL_DIR AUDIO_META OUT_DIR [--blocks 32,64,128]

For every matrix the inputs' second moments H = sum x x^T are collected over the calibration clips (f32 model, inputs
rounded to 8 bits as in the kernels). Then two fits, neither of which trains anything:
  imp   scale search with every input weighted by its mean square (the diagonal of H)
  gptq  columns are rounded one after another and the error made so far is pushed into the columns still to come
OUT_DIR/<method>-b<block>/<matrix>.pt holds {"q": 4-bit pairs, "s": f16 scales}; errors.jsonl holds the relative
squared error of every matrix's output, tr(D H D^T) / tr(W H W^T), also for the plain least-squares search ("mse").
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from tok import Tok  # noqa: E402

import qsim  # noqa: E402
import turn  # noqa: E402

T0 = time.time()


def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def same_input(n):
    """Matrices that read the same vector share one H."""
    for a, b in (("up_proj", "gate_proj"), ("linear_k", "linear_q"), ("linear_v", "linear_q"),
                 ("cross_attention.v_proj", "cross_attention.k_proj"), ("self_attention.k_proj", "self_attention.q_proj"),
                 ("self_attention.v_proj", "self_attention.q_proj")):
        if n.endswith(a):
            return n[: -len(a)] + b
    if n.endswith("cross_attention.k_proj"):
        return qsim.D + "layers.0.cross_attention.k_proj"
    return n


def search(g, im):
    """Best f16 scale for each row of g (rows x block), 4 bits, inputs weighted by im. Returns rows x 1."""
    mx = g.gather(-1, g.abs().argmax(-1, keepdim=True))
    best = bs = None
    for f in torch.linspace(0.55, 1.0, 12).tolist():
        for lim in (-8, 7):
            s = mx * f / lim
            s = torch.where(s.abs() < 1e-12, torch.full_like(s, 1e-12), s)
            q = torch.round(g / s).clamp(-8, 7)
            qi = q * im
            s = (g * qi).sum(-1, keepdim=True) / (q * qi).sum(-1, keepdim=True).clamp_min(1e-12)
            e = ((g - q * s) ** 2 * im).sum(-1, keepdim=True)
            if best is None:
                best, bs = e, s
            else:
                m = e < best
                best, bs = torch.where(m, e, best), torch.where(m, s, bs)
    bs = bs.half().float()
    return torch.where(bs == 0, torch.full_like(bs, 1e-7), bs)


def plain(w, block, im):
    q, s = torch.empty_like(w), torch.empty(w.shape[0], w.shape[1] // block)
    for j in range(0, w.shape[1], block):
        g = w[:, j:j + block]
        sc = search(g, im[j:j + block])
        q[:, j:j + block] = torch.round(g / sc).clamp(-8, 7)
        s[:, j // block] = sc[:, 0]
    return q, s


def gptq(w, block, u, im):
    """u: upper Cholesky factor of the inverse of H."""
    w = w.clone()
    q, s = torch.empty_like(w), torch.empty(w.shape[0], w.shape[1] // block)
    for j in range(0, w.shape[1], block):
        e = j + block
        g = w[:, j:e]
        sc = search(g, im[j:e])
        err = torch.empty_like(g)
        for i in range(block):
            c = j + i
            q[:, c] = torch.round(g[:, i] / sc[:, 0]).clamp(-8, 7)
            err[:, i] = (g[:, i] - q[:, c] * sc[:, 0]) / u[c, c]
            if i + 1 < block:
                g[:, i + 1:].addr_(err[:, i], u[c, c + 1:e], alpha=-1)
        if e < w.shape[1]:
            w[:, e:] -= err @ u[j:e, e:]
        s[:, j // block] = sc[:, 0]
    return q, s


def pack(q, s):
    p = (q.to(torch.int8) & 15).to(torch.uint8)
    return dict(q=p[:, 0::2] | (p[:, 1::2] << 4), s=s.half())


def unpack(d):
    p = d["q"]
    q = torch.stack([p & 15, p >> 4], -1).reshape(p.shape[0], -1).to(torch.int8)
    q = torch.where(q > 7, q - 16, q).float()
    s = d["s"].float()
    return q * s.repeat_interleave(q.shape[1] // s.shape[1], 1)


def fitted(q, s):
    return q * s.repeat_interleave(q.shape[1] // s.shape[1], 1)


@torch.inference_mode()
def main():
    model_dir, meta, out = sys.argv[1:4]
    blocks = [int(b) for b in opt("--blocks", "32,64,128").split(",")]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = Tok(f"{model_dir}/tokenizer.json")
    m = qsim.Model(f"{model_dir}/model.safetensors", dev)
    root = os.path.dirname(meta)
    clips = [c for c in map(json.loads, open(meta)) if c["split"] == "calib"]
    mels = []
    for c in clips:
        x, _ = sf.read(f"{root}/wav/{c['name']}.wav", dtype="float32")
        mels.append(qsim.features(torch.from_numpy(x)))
    os.makedirs(out, exist_ok=True)
    log = f"{out}/errors.jsonl"
    done = {json.loads(line)["matrix"] for line in open(log)} if os.path.exists(log) else set()
    ref_path = f"{out}/tokens.json"
    ref = json.load(open(ref_path)) if os.path.exists(ref_path) else {}
    groups = {}
    for n in qsim.NAMES:
        groups.setdefault(same_input(n), []).append(n)
    # six passes over the audio keep the moments of only a part of the matrices in memory
    order = list(groups)
    enc = [k for k in order if k.startswith("encoder")]
    dec = [k for k in order if not k.startswith("encoder")]
    step = -(-len(enc) // 5)
    parts = [enc[i:i + step] for i in range(0, len(enc), step)] + [dec]
    m.act = (8, 128)
    fit_s = 0.0
    for part in parts:
        part = [k for k in part if not all(n in done for n in groups[k])]
        if not part:
            continue
        turn.check(60)
        H, mean, cnt = {}, {}, {}

        def hook(n, x):
            if n in H:
                H[n].addmm_(x.T, x)
                mean[n] += x.sum(0)
                cnt[n] += x.shape[0]

        for k in part:
            c = m.mat[k].shape[1]
            H[k], mean[k], cnt[k] = torch.zeros(c, c, device=dev), torch.zeros(c, device=dev), 0
        need_dec = part[0] in dec
        t = time.time()
        for c, mel in zip(clips, mels):
            m.hook = hook
            e = m.encode(mel)
            if need_dec:
                cr = m.cross(e)
                p = tok.prompt(c["lang"])
                m.hook = None
                if c["name"] not in ref:
                    ref[c["name"]] = m.greedy(cr, p)
                m.hook = hook
                m.logits(m.decode(p + ref[c["name"]], cr)[len(p) - 1:])
        m.hook = None
        if need_dec:
            json.dump(ref, open(ref_path + ".tmp", "w"))
            os.replace(ref_path + ".tmp", ref_path)
        turn.memory(torch, "with the moments")
        print(f"moments of {len(part)} inputs, {time.time() - t:.0f} s, {cnt[part[0]]} vectors", flush=True)
        t = time.time()
        for k in part:
            turn.check(10)
            h = H.pop(k).cpu() / cnt[k]
            mu = mean.pop(k).cpu() / cnt[k]
            im = h.diagonal().clone()
            im = im + 0.01 * im.mean()
            hd = h.double()
            hd.diagonal().add_(0.01 * float(h.diagonal().mean()))
            u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(hd)), upper=True).float()
            for n in groups[k]:
                if n in done:
                    continue
                w = m.raw(n)
                base = float(((w @ h) * w).sum())
                rec = dict(matrix=n, rows=w.shape[0], cols=w.shape[1], vectors=cnt[k])
                for b in blocks:
                    if w.shape[1] % b:
                        continue
                    for method, (q, s) in (("mse", plain(w, b, torch.ones_like(im))), ("imp", plain(w, b, im)),
                                           ("gptq", gptq(w, b, u, im))):
                        d = w - fitted(q, s)
                        rec[f"{method}-b{b}"] = float(((d @ h) * d).sum()) / base
                        if method == "gptq":
                            os.makedirs(f"{out}/gptq-b{b}", exist_ok=True)
                            turn.save(torch, pack(q, s), f"{out}/gptq-b{b}/{n}.pt")
                            if n in m.bias:
                                turn.save(torch, d @ mu, f"{out}/gptq-b{b}/{n}.bias.pt")
                                e2 = d @ mu
                                rec[f"gptq-b{b}-bias"] = (float(((d @ h) * d).sum()) - float((e2 * e2).sum())) / base
                q8 = qsim.quant_w(w, 8, 0)
                rec["w8"] = float((((w - q8) @ h) * (w - q8)).sum()) / base
                turn.append(log, [rec])
                done.add(n)
        fit_s += time.time() - t
        print(f"fitted {sum(len(groups[k]) for k in part)} matrices, {time.time() - t:.0f} s; total {time.time() - T0:.0f} s",
              flush=True)
        if dev == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
