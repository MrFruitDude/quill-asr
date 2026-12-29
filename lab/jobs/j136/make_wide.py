"""A random model with the widths of the 2B model and only a few layers: make_wide.py SMALL_MODEL OUT [ENCODER_LAYERS DECODER_LAYERS]

Names and kinds of tensors are those of the small model's file, the sizes those of the large one. The numbers are drawn so that values
stay near one everywhere, as in a trained model."""
import json
import os
import re
import shutil
import struct
import sys

import numpy as np

small, out = sys.argv[1:3]
layers = {"encoder.layers": int((sys.argv[3:] or [3])[0]), "transf_decoder._decoder.layers": int((sys.argv[4:] or [2])[0])}
SIZES = {768: 1280, 1536: 2560, 2304: 3840, 96: 160}

os.makedirs(out, exist_ok=True)
for name in os.listdir(small):
    if name.endswith((".json", ".jinja")) and name != "config.json":
        shutil.copy(f"{small}/{name}", out)
config = json.load(open(f"{small}/config.json"))
config["encoder_config"].update(hidden_size=1280, intermediate_size=3840, num_hidden_layers=layers["encoder.layers"])
config["decoder_config"].update(encoder_hidden_size=1280, num_hidden_layers=layers["transf_decoder._decoder.layers"])
config["alignment_head_config"].update(word_timestamp_layer=0, word_boundary_layer=1)
json.dump(config, open(f"{out}/config.json", "w"), indent=1)

with open(f"{small}/model.safetensors", "rb") as f:
    head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
meta = head.pop("__metadata__", None)
rng = np.random.default_rng(1)
index, at = {}, 0
with open(f"{out}/tensors", "wb") as f:
    for name, t in sorted(head.items()):
        number = re.match(r"(.*layers)\.(\d+)\.", name)
        if number and int(number[2]) >= layers[number[1]]:
            continue
        shape = [SIZES.get(n, n) for n in t["shape"]]
        if t["dtype"] != "BF16":
            data = np.zeros(shape, {"I64": "<i8", "F32": "<f4"}[t["dtype"]]).tobytes()
        else:
            if "norm" in name:
                x = rng.uniform(0.7, 1.3, shape)
                if name.endswith((".bias", "running_mean")):
                    x -= 1
            elif len(shape) == 1:
                x = rng.normal(0, 0.1, shape)
            else:
                x = rng.normal(0, 1 / np.sqrt(np.prod(shape[1:])), shape)
            data = (x.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
        name = name.replace("aux_ctc.heads.8.", "aux_ctc.heads.0.")
        index[name] = {"dtype": t["dtype"], "shape": shape, "data_offsets": [at, at + len(data)]}
        at += len(data)
        f.write(data)
if meta:
    index["__metadata__"] = {**meta, "format": "pt"}
text = json.dumps(index).encode()
text += b" " * (-len(text) % 8)
with open(f"{out}/model.safetensors", "wb") as f, open(f"{out}/tensors", "rb") as t:
    f.write(struct.pack("<Q", len(text)) + text)
    shutil.copyfileobj(t, f)
os.remove(f"{out}/tensors")
print(f"random model: {layers}, {at / 1e6:.0f} MB")
