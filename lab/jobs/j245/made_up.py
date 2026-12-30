"""A file for sounds with random weights, to test everything around the network: made_up.py OUT LAYER,LAYER... SEED"""
import json
import random
import struct
import sys

out, layers, seed = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3])
r, width, inputs = random.Random(seed), 16, 768
names = ["laugh", "cough", "breath"]
convolutions = [dict(taps=5, dilation=d) for d in (1, 2, 4)]
tensors = {"first": len(layers) * inputs * width, "first.bias": width, "last": width * 3, "last.bias": 3}
for i in range(3):
    tensors |= {f"conv.{i}": 5 * width * width, f"conv.{i}.bias": width}
about = dict(layers=layers, inputs=inputs, width=width, convolutions=convolutions,
             kinds=[dict(name=n, tag=n + "s", on=0.6, off=0.4, least=1, gap=6) for n in names])
header, at, data = {"__metadata__": {"sounds": json.dumps(about)}}, 0, b""
for name, n in tensors.items():
    scale = {"first": 0.1, "last": 1.0}.get(name, 0.05)
    data += struct.pack(f"<{n}f", *(r.gauss(0, scale) for _ in range(n)))
    header[name] = dict(dtype="F32", shape=[n], data_offsets=[at, len(data)])
    at = len(data)
head = json.dumps(header).encode()
open(out, "wb").write(struct.pack("<Q", len(head)) + head + data)
