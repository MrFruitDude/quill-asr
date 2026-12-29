"""tiny.py OUT.quill OUT.wav [seconds] [seed]: a portable file with a small random network, and noise to listen to.

The sizes keep what matters about the real ones: heads of 96 and 128, panels of 24 that end with 8 or 16 outputs, 256 channels.
"""
import array
import json
import math
import random
import struct
import sys

out, wav = sys.argv[1:3]
seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
R = random.Random(seed)
ENC = dict(hidden_size=384, intermediate_size=384, num_attention_heads=4, num_hidden_layers=2)
DEC = dict(hidden_size=256, intermediate_size=384, num_attention_heads=2, num_key_value_heads=1, head_dim=128, num_hidden_layers=2)
MELS, C, VOCAB, SPECIAL = 16, 256, 64, 16
rope = {"rope_type": "default", "rope_theta": 10000.0}
config = {
    "encoder_config": dict(ENC, hidden_act="silu", rms_norm_eps=2.44140625e-10, rope_parameters=rope, conv_kernel_size=9, subsampling_factor=8,
                           subsampling_conv_channels=C, subsampling_conv_kernel_size=3, subsampling_conv_stride=2, num_mel_bins=MELS),
    "decoder_config": dict(DEC, hidden_act="silu", rms_norm_eps=2.44140625e-10, rope_parameters=rope, vocab_size=VOCAB, eos_token_id=3),
}
blobs, tensors, at = [], {}, 0


def put(data):
    global at
    place = {"offset": at, "length": len(data)}
    data += bytes(-len(data) % 64)
    blobs.append(data)
    at += len(data)
    return place


def f32(values):
    return array.array("f", values).tobytes()


def matrix(name, rows, cols, size=1.0):
    per_row = cols // 128
    codes = R.randbytes(rows * cols // 2)
    entry = {"type": "Q4", "rows": rows, "cols": cols, "group": 128, **put(codes)}
    scale = size / (4.6 * math.sqrt(cols))
    scales = [scale * R.uniform(0.5, 1.5) * R.choice((1, 1, 1, -1)) for _ in range(rows * per_row)]
    entry["scales"] = {"type": "f32", **put(f32(scales))}
    tensors[name] = entry


def vector(name, n, mean=0.0, spread=0.1):
    tensors[name] = {"type": "f32", **put(f32([R.gauss(mean, spread) for _ in range(n)]))}


D, F, H = ENC["hidden_size"], ENC["intermediate_size"], 96
DD, DF, DH = DEC["hidden_size"], DEC["intermediate_size"], DEC["head_dim"]
Q, KV = DH * DEC["num_attention_heads"], DH * DEC["num_key_value_heads"]
tensors["sub.conv"] = {"type": "F32", "rows": C, "cols": 9, **put(f32([R.gauss(0, 0.4) for _ in range(9 * C)]))}
vector("sub.conv.bias", C)
for i in (1, 2):
    vector(f"sub.depth{i}", 9 * C, 0, 0.5)
    vector(f"sub.depth{i}.bias", C)
    matrix(f"sub.point{i}", C, C, 1.5)
    vector(f"sub.point{i}.bias", C)
matrix("sub.out", D, C * MELS // 8, 1.5)
vector("sub.out.bias", D)
for i in range(ENC["num_hidden_layers"]):
    n = f"enc.{i}."
    for ff in ("ff1", "ff2"):
        vector(n + ff + ".norm", D, 1)
        matrix(n + ff + ".in", 2 * F, D, 2)
        vector(n + ff + ".in.bias", 2 * F)
        matrix(n + ff + ".out", D, F)
        vector(n + ff + ".out.bias", D)
    vector(n + "att.norm", D, 1)
    matrix(n + "att.in", 3 * D, D)
    vector(n + "att.q_norm", H, 0.3)
    vector(n + "att.k_norm", H, 1)
    matrix(n + "att.out", D, D)
    vector(n + "att.out.bias", D)
    vector(n + "conv.norm", D, 1)
    matrix(n + "conv.in", 2 * D, D, 2)
    vector(n + "conv.in.bias", 2 * D)
    vector(n + "conv.depth", 9 * D, 0, 0.4)
    vector(n + "conv.depth.bias", D)
    matrix(n + "conv.out", D, D)
    vector(n + "conv.out.bias", D)
vector("enc.norm", D, 1)
for i in range(DEC["num_hidden_layers"]):
    n = f"dec.{i}."
    vector(n + "self.norm", DD, 1)
    matrix(n + "self.in", Q + 2 * KV, DD)
    vector(n + "self.q_norm", DH, 0.3)
    vector(n + "self.k_norm", DH, 1)
    matrix(n + "self.out", DD, Q)
    vector(n + "cross.norm", DD, 1)
    matrix(n + "cross.q", Q, DD)
    vector(n + "cross.q_norm", DH, 0.3)
    vector(n + "cross.k_norm", DH, 1)
    matrix(n + "cross.memory", 2 * Q, D)
    matrix(n + "cross.out", DD, Q)
    vector(n + "ffn.norm", DD, 1)
    matrix(n + "ffn.in", 2 * DF, DD, 2)
    matrix(n + "ffn.out", DD, DF)
vector("dec.norm", DD, 1)
matrix("dec.output", VOCAB, DD, 3)
pieces = ["▁", "<|pad|>", "<|a|>", "<|end|>", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|clean|>",
          "<|unklang|>", "<|en|>"] + [f"<|s{i}|>" for i in range(5)]
pieces += ["▁", "▁the", "ing", "é", "東", ".", "<0xE2>", "<0x82>", "<0xAC>", "<0xFF>"]
pieces += [("▁" if i % 3 == 0 else "") + f"w{i}" for i in range(VOCAB - len(pieces))]
text, ends = b"", []
for p in pieces:
    text += p.encode()
    ends.append(len(text))
tensors["vocab.text"] = {"type": "bytes", **put(text)}
tensors["vocab.ends"] = {"type": "u32", **put(struct.pack(f"<{VOCAB}I", *ends))}
HEAD = 65536
for t in tensors.values():
    t["offset"] += HEAD
    if "scales" in t:
        t["scales"]["offset"] += HEAD
index = json.dumps({"layout": "portable", "config": config, "special": SPECIAL, "tensors": tensors}).encode()
with open(out, "wb") as f:
    f.write(b"QUILL\0\0\x01" + struct.pack("<Q", HEAD - 16) + index.ljust(HEAD - 16))
    f.writelines(blobs)
n = int(seconds * 16000)
s = [int(9000 * math.sin(0.03 * i + 3 * math.sin(i / 900)) * abs(math.sin(i / 3000)) + R.gauss(0, 400)) for i in range(n)]
data = struct.pack(f"<{n}h", *s)
with open(wav, "wb") as f:
    f.write(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) + b"data" + struct.pack("<I", len(data)) + data)
print("ok", at)
