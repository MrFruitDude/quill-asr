"""pretrained.pt to model.safetensors without PyTorch: only tensors are read, nothing of the pickle is executed. to_safetensors.py IN.pt OUT.safetensors"""
import collections
import json
import pickle
import sys
import zipfile

z = zipfile.ZipFile(sys.argv[1])
root = next(n for n in z.namelist() if n.endswith("data.pkl"))[:-8]
TYPES = {"FloatStorage": ("F32", 4), "LongStorage": ("I64", 8)}


class Reader(pickle.Unpickler):
    def persistent_load(self, p):
        kind, storage, key, place, size = p
        assert kind == "storage"
        return storage, key, size

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda s, at, shape, step, *_: (s, at, tuple(shape), tuple(step))
        if module == "torch" and name in TYPES:
            return name
        raise pickle.UnpicklingError(f"not allowed: {module}.{name}")


top = Reader(z.open(root + "data.pkl")).load()
head, body, at = {}, [], 0
for k, ((storage, key, size), first, shape, step) in top["model"].items():
    dtype, width = TYPES[storage]
    n, want = 1, []
    for d in reversed(shape):
        want.insert(0, n)
        n *= d
    assert all(a == b or d == 1 for a, b, d in zip(step, want, shape)), (k, shape, step)
    b = z.read(f"{root}data/{key}")[first * width:(first + n) * width]
    assert len(b) == n * width, k
    head[k] = dict(dtype=dtype, shape=list(shape), data_offsets=[at, at + len(b)])
    body.append(b)
    at += len(b)
h = json.dumps(head, separators=(",", ":")).encode()
h += b" " * (-len(h) % 8)
with open(sys.argv[2], "wb") as f:
    f.write(len(h).to_bytes(8, "little") + h)
    f.writelines(body)
print(len(head), "tensors,", at / 4e6, "million numbers;", {k for k in top if k != "model"})
