"""How much every output of every matrix matters for the words: matter.py MODEL_DIR CLIPS.jsonl OUT.pt [--minutes N] [--around FIT.pt]

A small error e in an output moves the token probabilities by KL = 1/2 g^2 e^2, with g the gradient of log p(token) for tokens drawn from the model's own
probabilities. At every step of 40 ms along the greedy path one token is drawn. No labels, no training. OUT.pt: matrix -> per output the sum of g^2 over all
frames, for one token of text, so that all matrices can be compared, however many frames they see. Under "moments": what the first stage and the joiner get as
inputs, in the form of fit.py --moments, because fit.py rounds those without sound.

--around: the same for a model that is already rounded: how much a further error in it moves its probabilities away from those of the original, whose words and tokens
are used. Errors make each other larger, so this says more about few bits than the gradients of the exact model.
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

import distance
import fit
import own
import zipformer as Z


class Model(Z.Zipformer):
    take = None

    def lin(self, n, x):
        y = F.linear(x, self.mat[n], self.bias.get(n))
        if self.take is not None:
            self.hook(n, x)
            if not y.requires_grad:
                y.requires_grad_()
            y.register_hook(lambda g: self.take(n, g))
        return y


def main():
    folder, meta, out = sys.argv[1:4]
    torch.set_num_threads(os.cpu_count())
    torch.manual_seed(5)
    t0, z, exact = time.time(), Model(folder), None
    if fit.opt("--around"):
        exact = Z.Zipformer(folder)
        own.put(z, fit.opt("--around"))
        z.round_x = None  # rounded inputs have no gradient
    clips = fit.sounds(meta)
    order = torch.randperm(len(clips), generator=torch.Generator().manual_seed(1)).tolist()
    limit, some = float(fit.opt("--minutes", "60")) * 60, []
    for i in order:
        limit -= len(clips[i]["wav"]) / Z.RATE
        if limit < 0:
            break
        some.append(i)
    feats = {i: Z.features(Z.pieces(clips[i]["wav"])[0]) for i in some}
    groups = [[some[k] for k in g] for g in Z.batches([len(feats[i]) for i in some], 6000, 24)]
    total, tokens, seen = {}, 0, {}

    def take(n, g):
        s = (g.reshape(-1, g.shape[-1]) ** 2).sum(0)
        total[n] = total[n] + s if n in total else s

    def look(n, x):
        if n.startswith(("encoder_embed", "joiner")):
            x = x.detach().reshape(-1, x.shape[-1])
            h, m = seen.get(n, (0, 0))
            seen[n] = (h + x.T @ x, m + len(x))

    for k, g in enumerate(groups):
        with torch.no_grad():
            x, n = (exact or z).encode([feats[i] for i in g])
            paths = (exact or z).search(x, n, 1)
            true = torch.cat(distance.joint(exact, x, n, paths)) if exact else None
        z.take, z.hook = take, look
        x, n = z.encode([feats[i] for i in g])
        lp = torch.cat(distance.joint(z, x, n, paths))
        pick = torch.multinomial((lp.detach() if true is None else true).exp(), 1)
        lp.gather(-1, pick).sum().backward()
        z.take = None
        tokens += sum(map(len, paths))
        if k % 10 == 0:
            print(f"{k + 1} of {len(groups)} batches, {time.time() - t0:.0f} s", flush=True)
    total = {n: v / tokens for n, v in total.items()}
    moments = {}
    for n, (h, m) in seen.items():
        h = h / m
        d = h.diagonal().clamp_min(1e-20)
        moments[n] = ((h / (d[:, None] * d).sqrt()).half(), d.clone())
    torch.save(dict(matter=total, moments=moments), out)
    uneven = lambda v: float(v.mean() / v.clamp_min(1e-30).log().mean().exp())
    print(f"MATTER DONE: {len(some)} clips, {tokens} tokens, {len(total)} matrices, outputs uneven {uneven(torch.cat(list(total.values()))):.1f}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
