"""distance.py, texts.py or convert.py with the weights of coarse.py: own.py distance|texts|convert ARGS...  A fit can also bring other numbers than those of the
large matrices (biases, small convolutions), which those programs do not know."""
import importlib
import os
import sys

import torch

import fit
import zipformer as Z


def others(z, d):
    for k, x in (d.pop("other", {}) | {n + ".bias": b for n, b in d.pop("biases", {}).items()}).items():
        if k in z.mat:
            z.mat[k] = x
        elif k in z.v:
            z.v[k] = x
        else:
            assert k[:-5] in z.bias, k
            z.bias[k[:-5]] = x


def put(z, path):
    d = torch.load(path)
    others(z, d)
    for n, (_, q, s, group) in d.items():
        if n == fit.EMB:
            z.v[n + ".weight"] = fit.whole(q, s, group)
        else:
            assert q.shape == z.mat[n].shape, n
            z.mat[n] = fit.whole(q, s, group)
    z.round_x = Z.round_x


def main():
    name = sys.argv.pop(1)
    fit.put = put
    if name == "convert":  # it takes the matrices from the fit and everything else from the model
        d = torch.load(sys.argv[2])
        more = {k: d.pop(k) for k in ("other", "biases") if k in d}
        torch.save(d, sys.argv[2] + ".plain")
        if "--name" not in sys.argv:
            sys.argv += ["--name", os.path.basename(sys.argv[2])]
        sys.argv[2] += ".plain"
        plain = Z.Zipformer

        def changed(folder):
            z = plain(folder)
            others(z, more)
            return z

        Z.Zipformer = changed
    importlib.import_module(name).main()
    if name == "convert":
        os.remove(sys.argv[2])


if __name__ == "__main__":
    main()
