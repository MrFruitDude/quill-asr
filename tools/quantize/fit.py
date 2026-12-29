"""Fit 4- to 6-bit weights to calibration audio: fit.py MODEL_DIR AUDIO_META OUT_DIR [--fits 4:128,5:128]

For every matrix the inputs' second moments H = sum x x^T are collected over the calibration clips (f32 model, inputs
rounded to 8 bits as in the kernels). Then the columns are rounded one after another, and the
error made so far is pushed into the columns still to come (GPTQ). Scales come from a search in which every input counts
by its mean square. Nothing is trained. OUT_DIR/g<bits>-b<group>/<matrix>.pt holds the codes and f16 scales;
errors.jsonl the relative squared error of every matrix's output, tr(D H D^T) / tr(W H W^T), on this same audio.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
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


def search(g, im, bits=4):
    """Best f16 scale for each row of g (rows x block), inputs weighted by im. Returns rows x 1."""
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    mx = g.gather(-1, g.abs().argmax(-1, keepdim=True))
    best = bs = None
    for f in torch.linspace(0.55, 1.0, 12).tolist():
        for lim in (lo, hi):
            s = mx * f / lim
            s = torch.where(s.abs() < 1e-12, torch.full_like(s, 1e-12), s)
            q = torch.round(g / s).clamp(lo, hi)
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


def gptq(w, block, u, im, bits=4):
    """u: upper Cholesky factor of the inverse of H."""
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    w = w.clone()
    q, s = torch.empty_like(w), torch.empty(w.shape[0], w.shape[1] // block)
    for j in range(0, w.shape[1], block):
        e = j + block
        g = w[:, j:e]
        sc = search(g, im[j:e], bits)
        err = torch.empty_like(g)
        for i in range(block):
            c = j + i
            q[:, c] = torch.round(g[:, i] / sc[:, 0]).clamp(lo, hi)
            err[:, i] = (g[:, i] - q[:, c] * sc[:, 0]) / u[c, c]
            if i + 1 < block:
                g[:, i + 1:].addr_(err[:, i], u[c, c + 1:e], alpha=-1)
        if e < w.shape[1]:
            w[:, e:] -= err @ u[j:e, e:]
        s[:, j // block] = sc[:, 0]
    return q, s


def pack(q, s, bits=4):
    """Codes in two's complement, `bits` bits each, lowest bit first."""
    u = q.to(torch.int8).numpy().view("uint8")
    planes = np.stack([(u >> b) & 1 for b in range(bits)], -1).reshape(len(u), -1)
    return dict(bits=bits, cols=q.shape[1], q=torch.from_numpy(np.packbits(planes, axis=1, bitorder="little")), s=s.half())


def codes(d):
    """Whole numbers (rows x cols, int8) and scales (rows x blocks, f32)."""
    b = d["bits"]
    planes = np.unpackbits(d["q"].numpy(), axis=1, bitorder="little", count=b * d["cols"]).reshape(-1, d["cols"], b)
    q = (planes * (1 << np.arange(b, dtype=np.uint8))).sum(-1, dtype=np.uint8).astype(np.int16)
    q = np.where(q >= 1 << (b - 1), q - (1 << b), q).astype(np.int8)
    return torch.from_numpy(q), d["s"].float()


def unpack(d):
    q, s = codes(d)
    q = q.float()
    return q * s.repeat_interleave(q.shape[1] // s.shape[1], 1)


def fitted(q, s):
    return q * s.repeat_interleave(q.shape[1] // s.shape[1], 1)


@torch.inference_mode()
def main():
    model_dir, meta, out = sys.argv[1:4]
    fits = [tuple(map(int, f.split(":"))) for f in opt("--fits", "4:128,5:128").split(",")]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = Tok(f"{model_dir}/tokenizer.json")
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
    size = qsim.Sizes(f"{model_dir}/model.safetensors")
    for n in qsim.matrix_names(size.enc, size.dec):
        groups.setdefault(same_input(n), []).append(n)
    # six passes over the audio keep the moments of only a part of the matrices in memory
    order = list(groups)
    enc = [k for k in order if k.startswith("encoder")]
    dec = [k for k in order if not k.startswith("encoder")]
    step = -(-len(enc) // 5)
    parts = [enc[i:i + step] for i in range(0, len(enc), step)] + [dec]
    m = None
    fit_s = 0.0
    for part in parts:
        part = [k for k in part if not all(n in done for n in groups[k])]
        if not part:
            continue
        turn.check(60)
        if m is None or part[0] in dec:  # the decoder's matrices are only loaded for its own part
            m = None
            m = qsim.Model(f"{model_dir}/model.safetensors", dev, decoder=part[0] in dec)
            m.act = (8, 128)
        H, cnt = {}, {}

        def hook(n, x):
            if n in H:
                H[n].addmm_(x.T, x)
                cnt[n] += x.shape[0]

        for k in part:
            c = m.mat[k].shape[1]
            H[k], cnt[k] = torch.zeros(c, c, device=dev), 0
        need_dec = part[0] in dec
        t = time.time()
        for i, (c, mel) in enumerate(zip(clips, mels)):
            if dev == "mps" and i % 8 == 0:
                torch.mps.empty_cache()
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
                for bits, b in fits:
                    q, sc = gptq(w, b, u, im, bits)
                    d = w - fitted(q, sc)
                    rec[f"g{bits}-b{b}"] = float(((d @ h) * d).sum()) / base
                    os.makedirs(f"{out}/g{bits}-b{b}", exist_ok=True)
                    turn.save(torch, pack(q, sc, bits), f"{out}/g{bits}-b{b}/{n}.pt")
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
