"""The texts of whole test sets on a CPU: texts.py MODEL_DIR SETS_DIR OUT_DIR NAME WEIGHTS SET ... [--beams 1,4] [--every N]

WEIGHTS: original (f32), or a file of fit.py (rounded matrices, inputs rounded to 8 bits as the engine does). SETS_DIR as leaderboard.py writes it.
Writes OUT_DIR/NAME-<greedy or beam4>-<set>.jsonl: {"n", "id", "text"}; finished sets are skipped. One process per core. --every: only every Nth clip, for a look.
"""
import json
import multiprocessing
import os
import sys
import time

import numpy as np
import torch

import zipformer as Z


def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def load(folder, weights):
    z = Z.Zipformer(folder)
    if weights != "original":
        import fit
        fit.put(z, weights)
    return z


@torch.inference_mode()
def work(job):
    torch.set_num_threads(1)
    parts, beams = job
    x, n = z.encode([Z.features(torch.from_numpy(sound[a:a + k].astype(np.float32) / 32768) if k >= 16000 else
                                Z.pieces(torch.from_numpy(sound[a:a + k].astype(np.float32) / 32768))[0]) for _, _, a, k in parts])
    out = []
    for b in beams:
        out += [(b, r, q, z.text([t for t, _ in v])) for (r, q, _, _), v in zip(parts, z.search(x, n, b))]
    return out


def main():
    global z, sound
    folder, sets, out, name, weights, *names = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and not sys.argv[i - 1].startswith("--")]
    beams, every = [int(b) for b in opt("--beams", "1,4").split(",")], int(opt("--every", "1"))
    kind = {1: "greedy", 4: "beam4"}
    os.makedirs(out, exist_ok=True)
    z = load(folder, weights)
    for s in names:
        todo = [b for b in beams if not os.path.exists(f"{out}/{name}-{kind[b]}-{s}.jsonl")]
        if not todo:
            continue
        t = time.time()
        rows = [json.loads(v) for v in open(f"{sets}/{s}.jsonl", encoding="utf-8")]
        rows = [(r, g) for r, g in enumerate(rows) if g.get("language", "en") == "en"][::every]
        if os.path.exists(f"{sets}/{s}.npy"):
            sound = np.load(f"{sets}/{s}.npy", mmap_mode="r")
        else:
            import soundfile as sf
            sound = sf.read(f"{sets}/{s}.flac", dtype="int16")[0]
        parts = [(r, q, g["start"] + a, min(480000, g["size"] - a)) for r, g in rows for q, a in enumerate(range(0, g["size"], 480000))]
        jobs = [([parts[i] for i in b], todo) for b in Z.batches([max(16000, p[3]) for p in parts], 100 * 16000, 24)]
        got = {b: {} for b in todo}
        with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:
            for v in pool.imap_unordered(work, jobs):
                for b, r, q, text in v:
                    got[b].setdefault(r, {})[q] = text
        for b in todo:
            p = f"{out}/{name}-{kind[b]}-{s}.jsonl"
            with open(p + ".part", "w", encoding="utf-8") as f:
                for r, g in rows:
                    text = " ".join(" ".join(got[b][r][q] for q in sorted(got[b][r])).split())
                    f.write(json.dumps(dict(n=g.get("n", r), id=g["id"], text=text), ensure_ascii=False) + "\n")
            os.replace(p + ".part", p)
        hours = sum(p[3] for p in parts) / 57.6e6
        print(f"{name} {s}: {len(rows)} clips, {hours:.2f} hours in {time.time() - t:.0f} s with {os.cpu_count()} processes, paths {todo}", flush=True)
        if os.path.exists("stop"):
            sys.exit(3)


if __name__ == "__main__":
    main()
