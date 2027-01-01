"""SpeedASR-v1-65M (an offline Zipformer transducer), forward pass and search, in plain PyTorch: no k2, no kaldifeat, nothing of the training.

Written from the published model code (Apache 2.0). Several clips can go through at once, and each gives what it gives alone: whatever lies beyond a clip's end is
zero before every step that looks at other frames, and averaging over steps repeats the clip's own last frame.

Every matrix product goes through Zipformer.lin, so weights and inputs can be replaced by rounded ones there.
"""
import json
import math
import os
import re

import torch
import torch.nn.functional as F

RATE = 16000


# ---------------------------------------------------------------- log-mel features as Kaldi makes them

def mel_filters(bands=80, size=512, low=20.0, high=RATE / 2 - 400):
    mel = lambda f: 1127.0 * math.log(1.0 + f / 700.0)
    step = (mel(high) - mel(low)) / (bands + 1)
    w = torch.zeros(bands, size // 2, dtype=torch.float64)
    for b in range(bands):
        left, center, right = (mel(low) + (b + k) * step for k in range(3))
        for i in range(size // 2):  # the highest bin of the transform is not used
            m = mel(i * RATE / size)
            if left < m < right:
                w[b, i] = (m - left) / (center - left) if m <= center else (right - m) / (right - center)
    return w.float()


WINDOW = (0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(400, dtype=torch.float64) / 399)).pow(0.85).float()
MEL = mel_filters()
SILENCE = 1.1920928955078125e-07


def features(x):
    """x: samples from -1 to 1, f32. Returns frames x 80. One frame for 10 ms, windows of 25 ms, the ends mirrored."""
    n = (len(x) + 80) // 160
    at = torch.arange(n)[:, None] * 160 - 120 + torch.arange(400)[None]
    at = torch.where(at < 0, -at - 1, at)
    at = torch.where(at >= len(x), 2 * len(x) - 1 - at, at)
    f = x[at]
    f = f - f.mean(1, keepdim=True)
    f = torch.cat([f[:, :1] * (1 - 0.97), f[:, 1:] - 0.97 * f[:, :-1]], 1) * WINDOW
    s = torch.fft.rfft(f, 512)
    p = (s.real ** 2 + s.imag ** 2)[:, :256]
    return (p @ MEL.T).clamp_min(SILENCE).log()


def pieces(x):
    """Clips under a second get zeros at the end; longer ones than 30 s are cut every 30 s, without looking for a pause (as the maker does it)."""
    x = [x[i:i + 30 * RATE] for i in range(0, len(x), 30 * RATE)]
    return [F.pad(p, (0, RATE - len(p))) if len(p) < RATE else p for p in x]


# ---------------------------------------------------------------- small functions

def swoosh_l(x):
    return F.softplus(x - 4.0) - 0.08 * x - 0.035


def swoosh_r(x):
    return F.softplus(x - 1.0) - 0.08 * x - 0.313261687


def positions(n, dim=48):
    """Relative places -(n-1) .. n-1 as rows of `dim` numbers."""
    x = torch.arange(-(n - 1), n).float()[:, None]
    c = dim ** 0.5
    x = c * x.sign() * ((x.abs() + c).log() - math.log(c))
    x = (x / (dim / (2.0 * math.pi))).atan() * (1 + torch.arange(dim // 2))
    p = torch.zeros(2 * n - 1, dim)
    p[:, 0::2], p[:, 1::2] = x.cos(), x.sin()
    p[:, -1] = 1.0
    return p


class Zipformer:
    def __init__(self, folder, device="cpu"):
        a = json.load(open(f"{folder}/model_config.json"))["model_args"]
        ints = lambda k: [int(v) for v in str(a[k]).split(",")]
        self.layers, self.steps, self.widths, self.heads = (ints(k) for k in ("num_encoder_layers", "downsampling_factor", "encoder_dim", "num_heads"))
        self.kernels = ints("cnn_module_kernel")
        self.query, self.value, self.place = 32, 12, 4
        assert [a[k] for k in ("query_head_dim", "value_head_dim", "pos_head_dim", "pos_dim", "context_size")] == ["32", "12", "4", 48, 3]
        self.dev = device
        if os.path.exists(f"{folder}/pretrained.pt"):
            v = torch.load(f"{folder}/pretrained.pt", map_location="cpu", weights_only=True)["model"]
        else:  # the same tensors, bit for bit
            from safetensors.torch import load_file
            v = load_file(f"{folder}/model.safetensors")
        self.v = {k: x.float().to(device) for k, x in v.items() if not k.startswith("simple_")}
        self.mat, self.bias = {}, {}
        for k in list(self.v):
            n = k[:-7]
            if k.endswith(".weight") and (self.v[k].dim() == 2 and "embedding" not in k or "pointwise_conv" in k):
                w = self.v.pop(k)
                self.mat[n] = w.reshape(w.shape[0], w.shape[1])
                if n + ".bias" in self.v:
                    self.bias[n] = self.v.pop(n + ".bias")
        w = self.mat["encoder_embed.out"]
        self.mat["encoder_embed.out"] = w.view(len(w), 128, 19).transpose(1, 2).reshape(len(w), -1)
        self.names = list(self.mat)
        self.round_x = self.hook = self.tap = None
        self.table = {}
        t = [x.rsplit(" ", 1) for x in open(f"{folder}/tokens.txt", encoding="utf-8").read().splitlines()]
        self.tokens = {int(i): p for p, i in t}

    def lin(self, n, x):
        if self.round_x:
            x = self.round_x(x)
        if self.hook:
            self.hook(n, x)
        return F.linear(x, self.mat[n], self.bias.get(n))

    def note(self, name, x):
        if self.tap is not None:
            self.tap[name] = x.detach().cpu().clone()

    # ---------------------------------------------------------------- encoder

    def norm(self, p, x):
        """BiasNorm: the size is measured from a learned point, one learned factor for all channels."""
        return x * ((x - self.v[p + ".bias"]) ** 2).mean(-1, keepdim=True) ** -0.5 * self.v[p + ".log_scale"].exp()

    def subsample(self, x, n):
        """x: clips x frames x 80, n: frames of each. Returns clips x steps of 20 ms x 192."""
        v, p = self.v, "encoder_embed."
        conv = lambda k, x, s, pad: swoosh_r(F.conv2d(x, v[f"{p}conv.{k}.weight"], v[f"{p}conv.{k}.bias"], s, pad))
        x = conv(7, conv(4, conv(0, x[:, None], 1, (0, 1)), 2, 0), (1, 2), 0)
        n = (n - 7) // 2
        there = torch.arange(x.shape[2], device=x.device)[None] < n[:, None]
        x = x * there[:, None, :, None]
        c = p + "convnext."
        h = F.conv2d(x, v[c + "depthwise_conv.weight"], v[c + "depthwise_conv.bias"], 1, 3, groups=x.shape[1]).permute(0, 2, 3, 1)
        h = self.lin(c + "pointwise_conv2", swoosh_l(self.lin(c + "pointwise_conv1", h)))
        x = x + h.permute(0, 3, 1, 2)
        x = self.lin(p + "out", x.permute(0, 2, 3, 1).flatten(2))  # band outer, channel inner: the engine's order, see __init__
        return self.norm(p + "out_norm", x), there

    def attention(self, p, x, there, heads):
        """The weights only: clips x heads x to x from. Used five times in a layer."""
        b, t, _ = x.shape
        q, k, o = self.lin(p + "in_proj", x).split([heads * self.query, heads * self.query, heads * self.place], -1)
        q, k, o = (y.view(b, t, heads, -1).transpose(1, 2) for y in (q, k, o))
        if t not in self.table:
            self.table[t] = positions(t).to(x.device)
        e = F.linear(self.table[t], self.mat[p + "linear_pos"]).view(2 * t - 1, heads, self.place)
        at = (t - 1) - torch.arange(t, device=x.device)[:, None] + torch.arange(t, device=x.device)[None]  # from - to, from 0 on
        s = q @ k.transpose(2, 3) + torch.gather(torch.einsum("bhtd,shd->bhts", o, e), 3, at.expand(b, heads, t, t))
        return s.masked_fill(~there[:, None, None], -1000.0).softmax(-1)

    def attend(self, p, x, a):
        b, t, _ = x.shape
        y = a @ self.lin(p + "in_proj", x).view(b, t, a.shape[1], self.value).transpose(1, 2)
        return self.lin(p + "out_proj", y.transpose(1, 2).reshape(b, t, -1))

    def gated(self, p, x, a):
        s, y, z = self.lin(p + "in_proj", x).chunk(3, -1)
        return self.lin(p + "out_proj", (a[:, 0] @ (y * s.tanh())) * z)

    def feed_forward(self, p, x):
        return self.lin(p + "out_proj", swoosh_l(self.lin(p + "in_proj", x)))

    def convolution(self, p, x, there):
        y, s = self.lin(p + "in_proj", x).chunk(2, -1)
        y = (y * s.sigmoid() * there[..., None]).transpose(1, 2)
        w = self.v[p + "depthwise_conv.weight"]
        y = F.conv1d(y, w, self.v[p + "depthwise_conv.bias"], 1, w.shape[2] // 2, groups=len(w)).transpose(1, 2)
        return self.lin(p + "out_proj", swoosh_r(y))

    def layer(self, p, x, there, heads):
        def step(name, y):
            self.note(p + name, y)
            return y

        first = x
        a = step("att", self.attention(p + "self_attn_weights.", x, there, heads))
        x = step("ff1", x + self.feed_forward(p + "feed_forward1.", x))
        x = step("mix", x + self.gated(p + "nonlin_attention.", x, a))
        x = step("look1", x + self.attend(p + "self_attn1.", x, a))
        x = step("conv1", x + self.convolution(p + "conv_module1.", x, there))
        x = step("ff2", x + self.feed_forward(p + "feed_forward2.", x))
        x = step("middle", first + (x - first) * self.v[p + "bypass_mid.bypass_scale"])
        x = step("look2", x + self.attend(p + "self_attn2.", x, a))
        x = step("conv2", x + self.convolution(p + "conv_module2.", x, there))
        x = step("ff3", x + self.feed_forward(p + "feed_forward3.", x))
        return step("out", first + (self.norm(p + "norm", x) - first) * self.v[p + "bypass.bypass_scale"])

    @staticmethod
    def fewer(x, n, w):
        """Every len(w) steps become one, by a weighted sum. A clip's last step stands in for missing ones."""
        k = len(w)
        t = -(-x.shape[1] // k) * k
        at = torch.minimum(torch.arange(t, device=x.device)[None], n[:, None] - 1)
        x = torch.gather(x, 1, at[..., None].expand(-1, -1, x.shape[2]))
        return torch.einsum("btkc,k->btc", x.view(len(x), t // k, k, -1), w)

    def prefix(self, i):
        return f"encoder.encoders.{i}." + ("" if self.steps[i] == 1 else "encoder.")

    def encode(self, feats):
        """feats: list of frames x 80. Returns clips x steps of 40 ms x 512 and the number of steps of each."""
        n = torch.tensor([len(f) for f in feats], device=self.dev)
        x = torch.zeros(len(feats), int(n.max()), 80, device=self.dev)
        for i, f in enumerate(feats):
            x[i, :len(f)] = f.to(self.dev)
        self.note("features", x)
        x, there = self.subsample(x, n)
        n = (n - 7) // 2
        self.note("subsampled", x)
        outs = []
        for i, k in enumerate(self.steps):
            w = self.widths[i]
            x = x[..., :w] if x.shape[-1] >= w else F.pad(x, (0, w - x.shape[-1]))
            whole, m = x, there
            if k > 1:
                x, m = self.fewer(x, n, self.v[f"encoder.encoders.{i}.downsample.bias"].softmax(0)), there[:, ::k]
            for j in range(self.layers[i]):
                x = self.layer(f"{self.prefix(i)}layers.{j}.", x, m, self.heads[i])
            if k > 1:
                x = x.repeat_interleave(k, 1)[:, :whole.shape[1]]
                x = whole + (x - whole) * self.v[f"encoder.encoders.{i}.out_combiner.bypass_scale"]
            self.note(f"stack{i}", x)
            outs.append(x)
        x = torch.cat([outs[5], outs[4][..., 256:384], outs[3][..., 384:512]], -1)
        x = self.fewer(x, n, self.v["encoder.downsample_output.bias"].softmax(0))
        self.note("encoded", x)
        return x, (n + 1) // 2

    # ---------------------------------------------------------------- transducer

    def predict(self, last):
        """last: ... x 3 tokens, -1 where there is none yet. Returns ... x 512, already in the joiner's space."""
        e = self.v["decoder.embedding.weight"][last.clamp_min(0)] * (last >= 0)[..., None]
        s = e.shape[:-2]
        h = F.relu(F.conv1d(e.reshape(-1, 3, 512).transpose(1, 2), self.v["decoder.conv.weight"], groups=128)[..., 0])
        return self.lin("joiner.decoder_proj", h).reshape(*s, 512)

    def join(self, e, d):
        return self.lin("joiner.output_linear", torch.tanh(e + d))

    def search(self, x, n, beam=1):
        """The maker's beam search (at most one token for a step of 40 ms; paths with the same tokens are added up; the best by mean log probability counts), for all
        clips at once. beam = 1 is greedy. Returns [(token, step), ...] for each clip."""
        e = self.lin("joiner.encoder_proj", x)
        order = torch.argsort(n, descending=True, stable=True)
        e, m = e[order], n[order].tolist()
        b, big = len(m), 1 << 61
        last = torch.full((b, beam, 3), -1, device=x.device)
        last[..., 2] = 0
        score = torch.full((b, beam), -math.inf, device=x.device)
        score[:, 0] = 0
        size, name = torch.zeros(b, beam, dtype=torch.long, device=x.device), torch.zeros(b, beam, dtype=torch.long, device=x.device)
        d = self.predict(last)
        back, toks = [], []
        for t in range(m[0]):
            c = sum(v > t for v in m) if t >= m[-1] else b
            lp = self.join(e[:c, t, None], d[:c]).log_softmax(-1) + score[:c, :, None]
            top, at = lp.flatten(1).topk(beam, -1)
            who, tok = at // lp.shape[-1], at % lp.shape[-1]
            new = tok != 0
            pick = lambda y: torch.gather(y[:c], 1, who)
            nm, sz = pick(name), pick(size) + new
            nm = torch.where(new, (nm * 1000003 + tok + 1) % big, nm)
            for i in range(1, beam):  # the same tokens by another way: add up, keep the first
                same = (nm[:, i:i + 1] == nm[:, :i]) & (sz[:, i:i + 1] == sz[:, :i]) & (top[:, :i] > -math.inf)
                hit = same.any(1) & (top[:, i] > -math.inf)
                if bool(hit.any()):
                    j = same.float().argmax(1)
                    r = hit.nonzero()[:, 0]
                    top[r, j[r]] = torch.logaddexp(top[r, j[r]], top[r, i])
                    top[r, i] = -math.inf
            old = torch.gather(last[:c], 1, who[..., None].expand(-1, -1, 3))
            nl = torch.where(new[..., None], torch.cat([old[..., 1:], tok[..., None]], -1), old)
            nd = torch.gather(d[:c], 1, who[..., None].expand(-1, -1, 512))
            if bool(new.any()):
                nd[new] = self.predict(nl[new])
            last[:c], score[:c], size[:c], name[:c] = nl, top, sz, nm
            d = torch.cat([nd, d[c:]]) if c < b else nd
            back.append(who.cpu())
            toks.append(tok.cpu())
        best = (score / (size + 3)).argmax(1).tolist()
        out = [None] * b
        for i, k in enumerate(best):
            v = []
            for t in range(m[i] - 1, -1, -1):
                q = int(toks[t][i, k])
                if q:
                    v.append((q, t))
                k = int(back[t][i, k])
            out[int(order[i])] = v[::-1]
        return out

    def text(self, ids):
        """Pieces to text: <cap> and <upp> change the word before them."""
        s = "".join(self.tokens[i] for i in ids).replace("\u2581", " ").strip()
        for a, b in (("<,>", ","), ("<.>", "."), ("<?>", "?"), ("<unk>", "")):
            s = s.replace(a, b)
        w, out = s.split(), []
        for k, x in enumerate(w):
            if x in ("<cap>", "<upp>"):
                continue
            after = w[k + 1] if k + 1 < len(w) else ""
            out.append(x.capitalize() if after == "<cap>" else x.upper() if after == "<upp>" else x)
        return " ".join(re.sub(r"<[^>]+>", "", " ".join(out)).split())


def round_x(x, bits=8, block=128):
    """Inputs of a product as the engine rounds them: whole numbers with one scale for every frame and 128 inputs, the last block may be shorter."""
    hi = (1 << (bits - 1)) - 1
    out = []
    for g in x.split(block, -1):
        s = (g.abs().amax(-1, keepdim=True) / hi).clamp_min(1e-20)
        out.append(torch.round(g / s) * s)
    return torch.cat(out, -1)


def batches(sizes, budget, many):
    """Clips of like length together: lists of places, each at most `budget` with padding."""
    out, now = [], []
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        if now and ((len(now) + 1) * sizes[now[0]] > budget or len(now) == many):
            out.append(now)
            now = []
        now.append(i)
    return out + [now] if now else out


FOLDER = os.environ.get("SMALL_MODEL", "model")
