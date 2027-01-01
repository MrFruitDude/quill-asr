"""The small model as a portable .quill file: convert.py MODEL_DIR FIT.pt OUT.quill [--name NAME]

Container as in FORMAT.md, with one addition: the last group of a row may be shorter, so `scales` holds rows * ceil(cols / group) values. Names and orders are those
the engine reads (see the table below). Every tensor starts at a multiple of 64. After writing, everything is read back and compared.
"""
import hashlib
import json
import os
import re
import sys

import numpy as np
import torch

import fit
import zipformer as Z

LAYER = {"self_attn_weights.in_proj": "att.in", "self_attn_weights.linear_pos": "att.pos", "nonlin_attention.in_proj": "mix.in", "nonlin_attention.out_proj": "mix.out",
         **{f"feed_forward{i}.{a}_proj": f"ff{i}.{a}" for i in (1, 2, 3) for a in ("in", "out")},
         **{f"self_attn{i}.{a}_proj": f"look{i}.{a}" for i in (1, 2) for a in ("in", "out")},
         **{f"conv_module{i}.{a}_proj": f"conv{i}.{a}" for i in (1, 2) for a in ("in", "out")}}
OTHER = {"encoder_embed.convnext.pointwise_conv1": "sub.point1", "encoder_embed.convnext.pointwise_conv2": "sub.point2", "encoder_embed.out": "sub.out",
         "joiner.encoder_proj": "join.enc", "joiner.decoder_proj": "join.dec", "joiner.output_linear": "join.out"}


def place(n):
    """Checkpoint name of a matrix -> the engine's name."""
    if n in OTHER:
        return OTHER[n]
    s, l, rest = re.fullmatch(r"encoder\.encoders\.(\d)\.(?:encoder\.)?layers\.(\d)\.(.*)", n).groups()
    return f"{s}.{l}.{LAYER[rest]}"


def vectors(z):
    """Engine name -> f32 values of everything that is not a matrix for the kernels or the bias of one."""
    v = z.v
    for i, k in ((1, 0), (2, 4), (3, 7)):
        w = v[f"encoder_embed.conv.{k}.weight"]  # out, in, time, band -> columns in the order time, band, in
        yield f"sub.conv{i}", w.permute(0, 2, 3, 1).reshape(len(w), -1), True
        yield f"sub.conv{i}.bias", v[f"encoder_embed.conv.{k}.bias"], False
    c = "encoder_embed.convnext.depthwise_conv."
    yield "sub.depth", v[c + "weight"].reshape(128, 49).T, False
    yield "sub.depth.bias", v[c + "bias"], False
    yield "sub.norm", v["encoder_embed.out_norm.bias"], False
    yield "sub.norm.scale", v["encoder_embed.out_norm.log_scale"].exp().view(1), False
    for i, k in enumerate(z.steps):
        for j in range(z.layers[i]):
            p, e = f"{z.prefix(i)}layers.{j}.", f"{i}.{j}."
            for a in (1, 2):
                yield f"{e}conv{a}.depth", v[f"{p}conv_module{a}.depthwise_conv.weight"][:, 0].T, False
                yield f"{e}conv{a}.depth.bias", v[f"{p}conv_module{a}.depthwise_conv.bias"], False
            yield e + "middle", v[p + "bypass_mid.bypass_scale"], False
            yield e + "bypass", v[p + "bypass.bypass_scale"], False
            yield e + "norm", v[p + "norm.bias"], False
            yield e + "norm.scale", v[p + "norm.log_scale"].exp().view(1), False
        if k > 1:
            yield f"{i}.down", v[f"encoder.encoders.{i}.downsample.bias"].softmax(0), False
            yield f"{i}.join", v[f"encoder.encoders.{i}.out_combiner.bypass_scale"], False
    yield "down", v["encoder.downsample_output.bias"].softmax(0), False
    yield "dec.conv", v["decoder.conv.weight"].permute(2, 0, 1), False  # oldest token first, then output, then its four inputs


def nibbles(q):
    q = np.pad(q, ((0, 0), (0, q.shape[1] % 2)))
    u = (q & 15).astype(np.uint8)
    return u[:, 0::2] | (u[:, 1::2] << 4)


def main():
    folder, fitted, out = sys.argv[1:4]
    z, rounded = Z.Zipformer(folder), torch.load(fitted)
    room = 1 << 17
    f = open(out + ".part", "wb+")
    f.write(b"\0" * room)
    tensors, want = {}, {}

    def write(b):
        at = f.tell()
        pad = -at % 64
        f.write(b"\0" * pad + b)
        return dict(offset=at + pad, length=len(b))

    def floats(name, x, matrix=False):
        x = x.contiguous()
        tensors[name] = dict(type="F32", rows=x.shape[0], cols=x.shape[1], **write(x.numpy().astype("<f4").tobytes())) if matrix else dict(type="f32", **write(x.numpy().astype("<f4").tobytes()))
        want[name] = x.numpy()

    for n in z.names + [fit.EMB]:
        name = "dec.embedding" if n == fit.EMB else place(n)
        if n not in rounded:
            floats(name, z.mat[n], True)
        else:
            level, q, s, group = rounded[n]
            kind, group = "Q8" if level == "8" else "Q4", min(group, q.shape[1])
            rec = dict(type=kind, rows=q.shape[0], cols=q.shape[1], group=group)
            rec.update(write(nibbles(q.numpy()).tobytes() if kind == "Q4" else q.numpy().tobytes()))
            rec["scales"] = dict(type="f16" if kind == "Q4" else "f32", **write(s.numpy().astype("<f2" if kind == "Q4" else "<f4").tobytes()))
            tensors[name] = rec
            want[name] = fit.whole(q, s, group).numpy()
        if n in z.bias:
            floats(name + ".bias", z.bias[n])
    for name, x, matrix in vectors(z):
        floats(name, x, matrix)
    text = [z.tokens[i].encode() for i in range(len(z.tokens))]
    tensors["vocab.text"] = dict(type="bytes", **write(b"".join(text)))
    tensors["vocab.ends"] = dict(type="u32", **write(np.cumsum([len(t) for t in text]).astype("<u4").tobytes()))
    sha = hashlib.sha256(open(f"{folder}/pretrained.pt", "rb").read()).hexdigest()
    name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else os.path.basename(fitted)
    head = json.dumps(dict(layout="portable", config=json.load(open(f"{folder}/model_config.json")), special=2,
                           source=dict(model="SpeedAudio261119/SpeedASR-v1-65M", revision="276f8857aecf2667740567c73c83d681501eb534", sha256=sha, mix=name, inputs=[8, 128]),
                           tensors=tensors), separators=(",", ":")).encode()
    assert 16 + len(head) <= room, len(head)
    f.seek(0)
    f.write(b"QUILL\0\0\x01" + len(head).to_bytes(8, "little") + head)
    f.close()
    a = np.fromfile(out + ".part", dtype=np.uint8)
    for name, w in want.items():
        t = tensors[name]
        b = a[t["offset"]:t["offset"] + t["length"]]
        if t["type"] in ("f32", "F32"):
            got = b.view("<f4").reshape(w.shape)
        else:
            q = b.view(np.int8) if t["type"] == "Q8" else np.stack([(b << 4).view(np.int8) >> 4, b.view(np.int8) >> 4], -1)
            s = t["scales"]
            s = a[s["offset"]:s["offset"] + s["length"]].view("<f2" if s["type"] == "f16" else "<f4").astype(np.float32).reshape(t["rows"], -1)
            got = q.reshape(t["rows"], -1)[:, :t["cols"]].astype(np.float32) * np.repeat(s, t["group"], 1)[:, :t["cols"]]
        assert np.array_equal(got, w), name
    os.replace(out + ".part", out)
    size = {k: sum(t["length"] + t.get("scales", {}).get("length", 0) for t in tensors.values() if t["type"] == k) / 1e6 for k in ("Q4", "Q8", "F32", "f32")}
    print(f"{out}: {os.path.getsize(out)} bytes, {len(tensors)} tensors, read back and equal; MB by kind {({k: round(v, 2) for k, v in size.items()})}")


if __name__ == "__main__":
    main()
