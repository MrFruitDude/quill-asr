"""Cohere Transcribe 2, any size, forward pass of one clip, with the exact rounding that the integer kernels will do.

Every matrix product goes through Model.lin. Weights are replaced by q * scale, inputs by round(x / s) * s with one
scale per row and block of 128. An integer kernel computes sum(q_w * q_x) exactly and multiplies the scales in f32, so
the only difference between this and the Rust kernels is f32 rounding (about 1e-7).
"""
import json
import math
import os
import re
import struct

import numpy as np
import torch
import torch.nn.functional as F

EPS = 2.44140625e-10
D = "transf_decoder._decoder."


# ---------------------------------------------------------------- front end (dither off)

def mel_filters(n_mels=128, n_fft=512, sr=16000):
    def to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        return np.where(m >= 15.0, 1000.0 * np.exp(math.log(6.4) / 27.0 * (m - 15.0)), 200.0 * m / 3.0)

    top = 15.0 + math.log(sr / 2 / 1000.0) * 27.0 / math.log(6.4)
    hz = to_hz(np.linspace(0.0, top, n_mels + 2))
    fft = np.linspace(0, sr / 2, n_fft // 2 + 1)
    diff = np.diff(hz)
    slopes = hz[None, :] - fft[:, None]
    fb = np.maximum(0, np.minimum(-slopes[:, :-2] / diff[:-1], slopes[:, 2:] / diff[1:]))
    return torch.from_numpy((fb * (2.0 / (hz[2:] - hz[:-2]))[None]).T.astype(np.float32))


FB = mel_filters()
WIN = torch.hann_window(400, periodic=False)


def features(x):
    """x: 1-d float32 samples at 16 kHz. Returns frames x 128 (only the valid frames)."""
    n = len(x) // 160
    x = torch.cat([x[:1], x[1:] - 0.97 * x[:-1]])
    s = torch.stft(x, 512, hop_length=160, win_length=400, window=WIN, return_complex=True, pad_mode="constant")
    m = torch.log(FB @ (s.real ** 2 + s.imag ** 2) + 2.0 ** -24).T[:n]
    mean = m.mean(0)
    return (m - mean) / (((m - mean) ** 2).sum(0).div(n - 1).sqrt() + 1e-5)


def chunks(x):
    """The reference's split of audio over 30 s: windows of 35 s, cut at the quietest 100 ms of the last 5 s."""
    if len(x) <= 30 * 16000 or len(x) <= 35 * 16000:
        return [x]
    out, i = [], 0
    while i < len(x):
        if i + 35 * 16000 >= len(x):
            out.append(x[i:])
            break
        a, b = i + 30 * 16000, i + 35 * 16000
        e = [float((x[j:j + 1600] ** 2).mean()) for j in range(a, b - 1600, 1600)]
        cut = a + 1600 * int(np.argmin(e))
        out.append(x[i:cut])
        i = cut
    return out


# ---------------------------------------------------------------- quantization

def quant_w(w, bits, block, search=True, imp=None):
    q, s = quant_codes(w, bits, block, search, imp)
    return q.mul_(s.repeat_interleave(w.shape[1] // s.shape[1], 1))


def quant_codes(w, bits, block, search=True, imp=None):
    """Whole numbers (rows x cols, as f32) and scales (rows x blocks). Symmetric, with one scale per row (block=0) or per row and block of inputs.

    search: pick the scale with the least squared error (weighted by `imp`, one value per input) instead of max/qmax.
    4 bits use -8..7 and the scale may be negative, so the largest value of a block can sit on -8. Free in a kernel.
    """
    rows, cols = w.shape
    b = block or cols
    if bits == 8:
        lo, hi = -127, 127
    else:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    g = w.reshape(rows, cols // b, b)
    if search == "window":
        assert bits == 8 and b == 32
        return window_codes(g)
    if not search:
        s = (g.abs().amax(-1, keepdim=True) / hi).clamp_min(1e-12)
        return torch.round(g / s).clamp(lo, hi).reshape(rows, cols), s[..., 0]
    im = None if imp is None else imp.reshape(1, cols // b, b)
    mx = g.gather(-1, g.abs().argmax(-1, keepdim=True))  # signed value of the largest magnitude
    best, bs = None, None
    fs = torch.linspace(0.55, 1.0, 16).tolist() if bits < 8 else torch.linspace(0.8, 1.0, 9).tolist()
    for f in fs:
        for lim in ((lo, hi) if bits < 8 else (hi,)):
            s = mx * f / lim
            s = torch.where(s.abs() < 1e-12, torch.full_like(s, 1e-12), s)
            q = torch.round(g / s).clamp(lo, hi)
            # least-squares scale for these integers
            qi = q if im is None else q * im
            s = (g * qi).sum(-1, keepdim=True) / (q * qi).sum(-1, keepdim=True).clamp_min(1e-12)
            e = (g - q * s) ** 2
            e = (e if im is None else e * im).sum(-1, keepdim=True)
            if best is None:
                best, bs = e, s
            else:
                m = e < best
                best, bs = torch.where(m, e, best), torch.where(m, s, bs)
    if bits < 8:
        bs = bs.half().float()  # stored as f16
    bs = torch.where(bs == 0, torch.full_like(bs, 1e-7), bs)
    return torch.round(g / bs).clamp(lo, hi).reshape(rows, cols), bs[..., 0]


def window_codes(g):
    """8 bits, one scale per 32 inputs, with the rule that lets AVX2 add two steps in 16 bits: in every 8 inputs, the
    weights at 0, 1, 4, 5 of one sign sum to at most 128, and so do those at 2, 3, 6, 7. Groups that break it get a
    larger scale. Same rule and same search as in the x86 packer."""
    rows, groups, _ = g.shape
    s = (g.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    for _ in range(200):
        q = torch.round(g / s).clamp(-127, 127)
        p = q.reshape(rows, groups, 4, 2, 2, 2).transpose(3, 4).reshape(rows, groups, 8, 4)
        m = torch.maximum(p.clamp_min(0).sum(-1), (-p).clamp_min(0).sum(-1)).amax(-1, keepdim=True)
        bad = m > 128
        if not bool(bad.any()):
            break
        s = torch.where(bad, s * (m / 128).clamp_min(1.002), s)
    else:
        raise RuntimeError("the window rule was not reached")
    return q.reshape(rows, -1), s[..., 0]


def quant_x(x, bits, block):
    n, cols = x.shape
    b = block if block and cols % block == 0 else cols
    hi = (1 << (bits - 1)) - 1
    g = x.reshape(n, cols // b, b)
    s = (g.abs().amax(-1, keepdim=True) / hi).clamp_min(1e-20)
    return (torch.round(g / s) * s).reshape(n, cols)


def size_of(rows, cols, spec):
    if spec is None:
        return rows * cols * 4
    bits, block = spec[0], spec[1]
    if bits == 8 and not block:
        return rows * cols + 4 * rows
    return rows * cols * bits // 8 + 2 * rows * (cols // (block or cols))


# ---------------------------------------------------------------- weights

class Weights:
    """The checkpoint, read tensor by tensor. Everything comes out as f32."""

    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.h = json.loads(self.f.read(n))
        self.h.pop("__metadata__", None)
        self.base = 8 + n

    def __getitem__(self, k):
        t = self.h[k]
        assert t["dtype"] == "BF16", (k, t)
        a, b = t["data_offsets"]
        self.f.seek(self.base + a)
        return torch.frombuffer(bytearray(self.f.read(b - a)), dtype=torch.bfloat16).reshape(t["shape"]).float()


class Sizes:
    """What `config.json` beside the weights says."""

    def __init__(self, weights):
        with open(os.path.join(os.path.dirname(weights), "config.json"), encoding="utf-8") as f:
            c = json.load(f)
        e, d = c["encoder_config"], c["decoder_config"]
        self.enc, self.dec = e["num_hidden_layers"], d["num_hidden_layers"]
        self.width, self.heads = e["hidden_size"], e["num_attention_heads"]
        self.head = self.width // self.heads
        self.d_heads, self.d_kv, self.d_head = d["num_attention_heads"], d["num_key_value_heads"], d["head_dim"]
        self.channels = e["subsampling_conv_channels"]
        self.flat = self.channels * e["num_mel_bins"] // e["subsampling_factor"]


def matrix_names(enc, dec):
    out = ["encoder.pre_encode.conv.3", "encoder.pre_encode.conv.6", "encoder.pre_encode.out"]
    for i in range(enc):
        p = f"encoder.layers.{i}."
        for k in ("feed_forward1", "feed_forward2"):
            out += [f"{p}{k}.{m}_proj" for m in ("gate", "up", "down")]
        out += [f"{p}self_attn.linear_{m}" for m in ("q", "k", "v", "out")]
        out += [f"{p}conv.pointwise_conv{m}" for m in (1, 2)]
    for i in range(dec):
        p = f"{D}layers.{i}."
        for k in ("self_attention", "cross_attention"):
            out += [f"{p}{k}.{m}_proj" for m in "qkvo"]
        out += [f"{p}ffn.{m}_proj" for m in ("gate", "up", "down")]
    return out + [D + "embedding.token_embedding"]


EMB = D + "embedding.token_embedding"
FOLDED = re.compile(r"cross_attention\.[kv]_proj$")


class Model:
    def __init__(self, path, device, decoder=True):
        self.w, self.dev, self.size = Weights(path), device, Sizes(path)
        self.names = matrix_names(self.size.enc, self.size.dec)
        self.mat, self.spec, self.bias, self.v = {}, {}, {}, {}
        self.act = None      # (bits, block) of the inputs, or None
        self.act_skip = None  # regex of matrices that keep f32 inputs
        self.hook = None
        self.override = {}   # name -> f32 matrix that replaces the checkpoint's (fitted weights)
        for n in self.names:
            if not decoder and n.startswith(D):
                continue
            self.mat[n] = self.raw(n).to(device)
            self.spec[n] = None
            if n + ".bias" in self.w.h:
                self.bias[n] = self.w[n + ".bias"].to(device)
        for k in self.w.h:
            if k.startswith("aux_ctc") or k.startswith("preprocessor") or k.endswith("num_batches_tracked"):
                continue
            n = k.rsplit(".", 1)[0]
            if n not in self.names and "encoder_bridge" not in k and (decoder or not k.startswith(D)):
                self.v[k] = self.w[k].to(device)
        self.rope_e = self.rope(self.size.head, 1024)
        self.rope_d = self.rope(self.size.d_head, 1024)

    def rope(self, d, n):
        f = torch.outer(torch.arange(n).float(), 1.0 / 10000.0 ** (torch.arange(0, d, 2).float() / d))
        return f.cos().to(self.dev), f.sin().to(self.dev)

    def raw(self, n):
        w = self.w[n + ".weight"]
        w = w.reshape(w.shape[0], w.shape[1])
        if FOLDED.search(n):  # keys and values straight from the encoder's frames, without the bridge
            w = w @ self.w[D + "encoder_bridge.weight"]
        if n == "encoder.pre_encode.out":  # the engine's column order: frequency outer, channel inner
            w = w.reshape(len(w), self.size.channels, -1).transpose(1, 2).reshape(len(w), -1)
        return w

    def set(self, spec_of, imp=None):
        """spec_of(name) -> None, (bits, block, search) or a tuple with a tag for fitted weights. Only changes are redone."""
        size = 0
        for n in self.names:
            s = spec_of(n)
            if s != self.spec[n]:
                if s is not None and len(s) > 3:
                    w = self.fitted(n, s)
                else:
                    w = self.raw(n)
                    if s is not None:
                        w = quant_w(w, s[0], s[1], s[2], None if imp is None else imp.get(n))
                self.mat[n].copy_(w)  # rounded on the CPU and written in place, or the GPU's memory gets full of holes
                self.spec[n] = s
            size += size_of(*self.mat[n].shape, s)
        return size

    def fitted(self, n, s):
        raise NotImplementedError

    def lin(self, n, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        if self.act and not (self.act_skip and self.act_skip.search(n)):
            x = quant_x(x, *self.act)
        if self.hook:
            self.hook(n, x)
        return F.linear(x, self.mat[n], self.bias.get(n)).reshape(*shape[:-1], -1)

    def norm(self, k, x):
        return self.v[k + ".weight"] * x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)

    @staticmethod
    def rot(x, cs, start=0):
        c, s = cs[0][start:start + x.shape[-2]], cs[1][start:start + x.shape[-2]]
        a, b = x.chunk(2, -1)
        return torch.cat([a * c - b * s, b * c + a * s], -1)

    # The encoder in parts. An incremental encoder overrides `attention` and `depthwise` (the only two steps that look at
    # other frames, besides `subsample`) and keeps everything else. Inputs are rounded frame by frame, so rounding does
    # not depend on how the frames are grouped.

    def subsample(self, mel):
        v = self.v
        c = "encoder.pre_encode.conv."
        x = mel.to(self.dev)[None, None]
        x = F.silu(F.conv2d(x, v[c + "0.weight"], v[c + "0.bias"], 2, 1))
        for dw, pw in ((2, 3), (5, 6)):
            x = F.conv2d(x, v[f"{c}{dw}.weight"], v[f"{c}{dw}.bias"], 2, 1, groups=self.size.channels)
            x = F.silu(self.lin(f"{c}{pw}", x[0].permute(1, 2, 0))).permute(2, 0, 1)[None]
        return self.lin("encoder.pre_encode.out", x[0].permute(1, 2, 0).reshape(x.shape[2], self.size.flat))

    def encode(self, mel):
        x = self.subsample(mel)
        for i in range(self.size.enc):
            x = self.block(i, x)
        return self.norm("encoder.final_norm", x)

    def ff(self, p, x):
        return self.lin(p + ".down_proj", F.silu(self.lin(p + ".gate_proj", x)) * self.lin(p + ".up_proj", x))

    def block(self, i, x):
        p, t = f"encoder.layers.{i}.", x.shape[0]
        x = x + 0.5 * self.ff(p + "feed_forward1", self.norm(p + "norm_feed_forward1", x))
        h = self.norm(p + "norm_self_att", x)
        z = self.size
        q, k, u = (self.lin(f"{p}self_attn.linear_{m}", h).view(t, z.heads, z.head).transpose(0, 1) for m in "qkv")
        h = self.attention(i, self.norm(p + "self_attn.q_norm", q), self.norm(p + "self_attn.k_norm", k), u)
        x = x + self.lin(p + "self_attn.linear_out", h.transpose(0, 1).reshape(t, z.width))
        h = F.glu(self.lin(p + "conv.pointwise_conv1", self.norm(p + "norm_conv", x)), -1)
        x = x + self.lin(p + "conv.pointwise_conv2", F.silu(self.depthwise(i, h)))
        return x + 0.5 * self.ff(p + "feed_forward2", self.norm(p + "norm_feed_forward2", x))

    def attention(self, i, q, k, u):
        """q, k (normed, not yet rotated) and u (values): heads x frames x head. Returns the same."""
        return F.scaled_dot_product_attention(self.rot(q, self.rope_e)[None], self.rot(k, self.rope_e)[None], u[None])[0]

    def depthwise(self, i, h):
        """The convolution over time with its BatchNorm. h: frames x width, after the GLU."""
        v, p = self.v, f"encoder.layers.{i}.conv."
        b = p + "batch_norm."
        w, bias = v[p + "depthwise_conv.weight"], v[p + "depthwise_conv.bias"]
        h = F.conv1d(h.T[None], w, bias, 1, 4, groups=self.size.width)[0].T
        return (h - v[b + "running_mean"]) * torch.rsqrt(v[b + "running_var"] + 1e-5) * v[b + "weight"] + v[b + "bias"]

    def cross(self, enc):
        out, t, z = [], enc.shape[0], self.size
        for i in range(z.dec):
            p = f"{D}layers.{i}.cross_attention."
            k = self.norm(p + "k_norm", self.lin(p + "k_proj", enc).view(t, z.d_heads, z.d_head).transpose(0, 1))
            out.append((k, self.lin(p + "v_proj", enc).view(t, z.d_heads, z.d_head).transpose(0, 1)))
        return out

    def decode(self, tokens, cross, cache=None):
        """tokens: list of ids after what is in the cache. Returns the last hidden states, one per token."""
        x = self.mat[EMB][torch.tensor(tokens, device=self.dev)]
        n, heads, kv, head = len(tokens), self.size.d_heads, self.size.d_kv, self.size.d_head
        for i in range(self.size.dec):
            p = f"{D}layers.{i}."
            h = self.norm(p + "self_norm", x)
            a = p + "self_attention."
            past = cache[i] if cache is not None and cache[i] is not None else None
            st = past[0].shape[1] if past is not None else 0
            q = self.rot(self.norm(a + "q_norm", self.lin(a + "q_proj", h).view(n, heads, head).transpose(0, 1)), self.rope_d, st)
            k = self.rot(self.norm(a + "k_norm", self.lin(a + "k_proj", h).view(n, kv, head).transpose(0, 1)), self.rope_d, st)
            u = self.lin(a + "v_proj", h).view(n, kv, head).transpose(0, 1)
            if past is not None:
                k, u = torch.cat([past[0], k], 1), torch.cat([past[1], u], 1)
            if cache is not None:
                cache[i] = (k, u)
            k, u = (x.repeat_interleave(heads // kv, 0) for x in (k, u))
            h = F.scaled_dot_product_attention(q[None], k[None], u[None], is_causal=n > 1)[0]
            x = x + self.lin(a + "o_proj", h.transpose(0, 1).reshape(n, heads * head))
            h = self.norm(p + "cross_norm", x)
            a = p + "cross_attention."
            q = self.norm(a + "q_norm", self.lin(a + "q_proj", h).view(n, heads, head).transpose(0, 1))
            h = F.scaled_dot_product_attention(q[None], cross[i][0][None], cross[i][1][None])[0]
            x = x + self.lin(a + "o_proj", h.transpose(0, 1).reshape(n, heads * head))
            x = x + self.ff(p + "ffn", self.norm(p + "ffn_norm", x))
        return self.norm(D + "final_norm", x)

    def logits(self, h):
        return self.lin(EMB, h)

    def greedy(self, cross, prompt, limit=512):
        cache, out, step = [None] * self.size.dec, [], list(prompt)
        while len(out) + len(prompt) < limit:
            t = int(self.logits(self.decode(step, cross, cache)[-1:]).argmax())
            if t == 3:
                break
            out.append(t)
            step = [t]
        return out
