"""Write a portable weights file (see FORMAT.md): convert.py MODEL_DIR PLAN.json MIX OUT.quill [--fit DIR]

PLAN.json and MIX are those of run.py, so a mix that was measured is converted by the same rules. Fitted weights are
taken from DIR as they are. After writing, the file is read back and compared with the weights that run.py measures.
"""
import hashlib
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import fit  # noqa: E402
import qsim  # noqa: E402

D = qsim.D


def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def matrices(enc, dec):
    """Engine name -> (checkpoint matrices from top to bottom, factor)."""
    out = {"sub.point1": (["encoder.pre_encode.conv.3"], 1.0), "sub.point2": (["encoder.pre_encode.conv.6"], 1.0),
           "sub.out": (["encoder.pre_encode.out"], 1.0)}
    for i in range(enc):
        p, e = f"encoder.layers.{i}.", f"enc.{i}."
        for k in (1, 2):
            f = f"{p}feed_forward{k}."
            out[f"{e}ff{k}.in"] = ([f + "gate_proj", f + "up_proj"], 1.0)
            out[f"{e}ff{k}.out"] = ([f + "down_proj"], 0.5)
        out[e + "att.in"] = ([p + "self_attn.linear_" + m for m in "qkv"], 1.0)
        out[e + "att.out"] = ([p + "self_attn.linear_out"], 1.0)
        out[e + "conv.in"] = ([p + "conv.pointwise_conv1"], 1.0)
        out[e + "conv.out"] = ([p + "conv.pointwise_conv2"], 1.0)
    for i in range(dec):
        p, e = f"{D}layers.{i}.", f"dec.{i}."
        out[e + "self.in"] = ([p + f"self_attention.{m}_proj" for m in "qkv"], 1.0)
        out[e + "self.out"] = ([p + "self_attention.o_proj"], 1.0)
        out[e + "cross.q"] = ([p + "cross_attention.q_proj"], 1.0)
        out[e + "cross.memory"] = ([p + f"cross_attention.{m}_proj" for m in "kv"], 1.0)
        out[e + "cross.out"] = ([p + "cross_attention.o_proj"], 1.0)
        out[e + "ffn.in"] = ([p + "ffn.gate_proj", p + "ffn.up_proj"], 1.0)
        out[e + "ffn.out"] = ([p + "ffn.down_proj"], 1.0)
    out["dec.output"] = ([qsim.EMB], 1.0)
    return out


def vectors(w, enc, dec):
    """Engine name -> f32 values, for everything that is not a matrix or the bias of one."""
    def taps_first(x):
        return x.reshape(x.shape[0], -1).T.reshape(-1)

    c = "encoder.pre_encode.conv."
    yield "sub.conv.bias", w[c + "0.bias"]
    for k, n in ((1, 2), (2, 5)):
        yield f"sub.depth{k}", taps_first(w[f"{c}{n}.weight"])
        yield f"sub.depth{k}.bias", w[f"{c}{n}.bias"]
    for i in range(enc):
        p, e = f"encoder.layers.{i}.", f"enc.{i}."
        yield e + "ff1.norm", w[p + "norm_feed_forward1.weight"]
        yield e + "ff2.norm", w[p + "norm_feed_forward2.weight"]
        yield e + "att.norm", w[p + "norm_self_att.weight"]
        q = w[p + "self_attn.q_norm.weight"]
        yield e + "att.q_norm", q * (1.0 / math.sqrt(len(q)))
        yield e + "att.k_norm", w[p + "self_attn.k_norm.weight"]
        yield e + "conv.norm", w[p + "norm_conv.weight"]
        b = p + "conv.batch_norm."
        s = w[b + "weight"] / torch.sqrt(w[b + "running_var"] + 1e-5)
        yield e + "conv.depth", taps_first(w[p + "conv.depthwise_conv.weight"] * s[:, None, None])
        yield e + "conv.depth.bias", (w[p + "conv.depthwise_conv.bias"] - w[b + "running_mean"]) * s + w[b + "bias"]
    yield "enc.norm", w["encoder.final_norm.weight"]
    for i in range(dec):
        p, e = f"{D}layers.{i}.", f"dec.{i}."
        for ours, theirs, norm in (("self", "self_attention", "self_norm"), ("cross", "cross_attention", "cross_norm")):
            yield f"{e}{ours}.norm", w[f"{p}{norm}.weight"]
            q = w[f"{p}{theirs}.q_norm.weight"]
            yield f"{e}{ours}.q_norm", q * (1.0 / math.sqrt(len(q)))
            yield f"{e}{ours}.k_norm", w[f"{p}{theirs}.k_norm.weight"]
        yield e + "ffn.norm", w[p + "ffn_norm.weight"]
    yield "dec.norm", w[D + "final_norm.weight"]


def nibbles(q):
    u = (q.astype(np.int8) & 15).astype(np.uint8)
    return u[:, 0::2] | (u[:, 1::2] << 4)


def codes(m, n, spec, fit_dir):
    """Codes, scales and bias correction of one checkpoint matrix, as measured by run.py."""
    if len(spec) > 3:
        d = torch.load(f"{fit_dir}/{spec[3]}/{n}.pt", map_location="cpu")
        p = d["q"]
        q = torch.stack([p & 15, p >> 4], -1).reshape(p.shape[0], -1).to(torch.int8)
        return torch.where(q > 7, q - 16, q), d["s"].float()
    return qsim.quant_codes(m.raw(n), spec[0], spec[1], spec[2])


def main():
    model_dir, plan, mix_name, out = sys.argv[1:5]
    fit_dir = opt("--fit")
    mix = next(x for x in json.load(open(plan)) if x["name"] == mix_name)
    rules = [(re.compile(r), tuple(s) if s else None) for r, s in mix["rules"]]
    cfg_text = open(f"{model_dir}/config.json", encoding="utf-8").read()
    cfg = json.loads(cfg_text)
    enc, dec = cfg["encoder_config"]["num_hidden_layers"], cfg["decoder_config"]["num_hidden_layers"]
    sha = hashlib.sha256()
    with open(f"{model_dir}/model.safetensors", "rb") as f:
        while b := f.read(1 << 24):
            sha.update(b)

    class Raw(qsim.Model):
        def __init__(self):
            self.w = qsim.Weights(f"{model_dir}/model.safetensors")

    m = Raw()
    tmp = out + ".part"
    f = open(tmp, "wb+")
    # The header's place comes first, so that offsets are known while writing. It is filled in at the end.
    room = 1 << 17
    f.write(b"\0" * room)
    tensors = {}

    def put(b):
        at = f.tell()
        pad = -at % 64
        f.write(b"\0" * pad)
        f.write(b)
        return dict(offset=at + pad, length=len(b))

    def floats(name, x):
        tensors[name] = dict(type="f32", **put(np.asarray(x, dtype="<f4").tobytes()))

    for name, (parts, factor) in matrices(enc, dec).items():
        specs = {next((s for r, s in rules if r.search(n)), None) for n in parts}
        assert len(specs) == 1, f"{name}: its parts {parts} have different formats {specs}; the engine runs them as one"
        spec = specs.pop()
        assert spec is not None and spec[0] in (4, 8), (name, spec)
        got = [codes(m, n, spec, fit_dir) for n in parts]
        q = torch.cat([g[0] for g in got]).numpy().astype(np.int8)
        s = (torch.cat([g[1] for g in got]) * factor).numpy()
        small = spec[0] == 4  # their scales were rounded to f16 when they were fitted; half of an f16 is exact
        rec = dict(type=f"Q{spec[0]}", rows=q.shape[0], cols=q.shape[1], group=spec[1] or q.shape[1])
        rec.update(put(nibbles(q).tobytes() if small else q.tobytes()))
        stored = s.astype("<f2" if small else "<f4")
        rec["scales"] = dict(type="f16" if small else "f32", **put(stored.tobytes()))
        assert not small or np.abs(stored.astype(np.float32) - s).max() <= 1e-7, f"{name}: scales do not fit f16"
        tensors[name] = rec
        if parts[0] + ".bias" in m.w.h:
            b = []
            for n in parts:
                x = m.w[n + ".bias"]
                if mix.get("bias") and len(spec) > 3:
                    x = x + torch.load(f"{fit_dir}/{spec[3]}/{n}.bias.pt", map_location="cpu")
                b.append(x * factor)
            floats(name + ".bias", torch.cat(b))
    conv = m.w["encoder.pre_encode.conv.0.weight"].reshape(-1, 9)
    tensors["sub.conv"] = dict(type="F32", rows=conv.shape[0], cols=9, **put(conv.numpy().astype("<f4").tobytes()))
    for name, x in vectors(m.w, enc, dec):
        floats(name, x)
    tok = json.load(open(f"{model_dir}/tokenizer.json", encoding="utf-8"))
    vocab = sorted(tok["model"]["vocab"].items(), key=lambda kv: kv[1])
    assert [i for _, i in vocab] == list(range(cfg["vocab_size"]))
    assert [t["id"] for t in tok["added_tokens"]] == list(range(len(tok["added_tokens"])))
    pieces = [p.encode() for p, _ in vocab]
    tensors["vocab.text"] = dict(type="bytes", **put(b"".join(pieces)))
    tensors["vocab.ends"] = dict(type="u32", **put(np.cumsum([len(p) for p in pieces]).astype("<u4").tobytes()))
    head = json.dumps(dict(layout="portable", config=cfg, special=len(tok["added_tokens"]),
                           source=dict(model="CohereLabs/" + os.path.basename(os.path.normpath(model_dir)),
                                       sha256=sha.hexdigest(), mix=mix_name, inputs=mix.get("act")),
                           tensors=tensors), separators=(",", ":")).encode()
    assert 16 + len(head) <= room, len(head)
    f.seek(0)
    f.write(b"QUILL\0\0\x01" + len(head).to_bytes(8, "little") + head)
    f.close()
    check(tmp, m, rules, fit_dir, enc, dec)
    os.replace(tmp, out)
    print(f"{out}: {os.path.getsize(out) / 1e6:.1f} MB, {len(tensors)} tensors, read back and equal")


def read(path):
    """A small reader, written against FORMAT.md. Returns the header and a function name -> f32 matrix or vector."""
    a = np.memmap(path, dtype=np.uint8, mode="r")
    assert bytes(a[:8]) == b"QUILL\0\0\x01"
    h = json.loads(bytes(a[16:16 + int(a[8:16].view("<u8")[0])]))

    def part(t):
        assert t["offset"] % 64 == 0 and t["offset"] + t["length"] <= len(a)
        return a[t["offset"]:t["offset"] + t["length"]]

    def get(name):
        t = h["tensors"][name]
        b = part(t)
        if t["type"] in ("f32", "F32"):
            return np.asarray(b.view("<f4"))
        s = part(t["scales"]).view("<f2" if t["scales"]["type"] == "f16" else "<f4").astype(np.float32)
        if t["type"] == "Q8":
            q = b.view(np.int8)
        else:
            q = np.stack([(b << 4).view(np.int8) >> 4, b.view(np.int8) >> 4], -1)
        q = q.reshape(t["rows"], -1, t["group"]).astype(np.float32)
        return (q * s.reshape(t["rows"], -1, 1)).reshape(t["rows"], t["cols"])

    return h, get


def check(path, m, rules, fit_dir, enc, dec):
    _, get = read(path)
    for name, (parts, factor) in matrices(enc, dec).items():
        want = []
        for n in parts:
            spec = next(s for r, s in rules if r.search(n))
            if len(spec) > 3:
                want.append(fit.unpack(torch.load(f"{fit_dir}/{spec[3]}/{n}.pt", map_location="cpu")))
            else:
                want.append(qsim.quant_w(m.raw(n), *spec[:3]))
        d = np.abs(get(name) - torch.cat(want).numpy() * factor).max()
        assert d <= 1e-7, (name, d)


if __name__ == "__main__":
    main()
