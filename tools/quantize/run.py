"""Measure quantization mixes: run.py MODEL_DIR AUDIO_META OUT.jsonl PLAN [--split a,b] [--budget SECONDS] [--fit DIR]

PLAN is a json list of mixes: {"name", "act": [bits, block] or null, "rules": [[regex, [bits, block, search]], ...]}.
The first rule that matches a matrix wins; no match = f32. A mix that already is in OUT is skipped, so a job that ran
out of its time budget goes on where it stopped.

For every clip the fp32 model's own greedy tokens are forced on the decoder. If the best token is the same at every
step, greedy decoding would give the same text, so only clips with a flip are decoded again.
"""
import json
import os
import re
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from tok import Tok  # noqa: E402

import fit  # noqa: E402
import qsim  # noqa: E402

T0 = time.time()


def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def load_clips(meta, splits):
    root = os.path.dirname(meta)
    out = []
    for line in open(meta):
        m = json.loads(line)
        if splits and m["split"] not in splits:
            continue
        if "id" in m:  # a manifest of bench
            m.update(name=m["id"], lang=m["language"])
        x, sr = sf.read(f"{root}/{m['file']}" if "file" in m else f"{root}/wav/{m['name']}.wav", dtype="float32")
        assert sr == 16000 and x.ndim == 1
        out.append((m, torch.from_numpy(x)))
    return out


class Fitted(qsim.Model):
    fit_dir = None

    def fitted(self, n, s):
        return fit.unpack(torch.load(f"{self.fit_dir}/{s[3]}/{n}.pt", map_location="cpu")).to(self.dev)


@torch.inference_mode()
def main():
    model_dir, meta, out, plan = sys.argv[1:5]
    dev = opt("--device", "mps" if torch.backends.mps.is_available() else "cpu")
    budget = float(opt("--budget", "1500"))
    splits = opt("--split", "").split(",") if opt("--split") else None
    tok = Tok(f"{model_dir}/tokenizer.json")
    Fitted.fit_dir = opt("--fit")
    m = Fitted(f"{model_dir}/model.safetensors", dev)
    print("loaded", round(time.time() - T0, 1), "s on", dev, flush=True)
    clips = load_clips(meta, splits)
    # reference: fp32, greedy
    ref_path = opt("--ref", out + ".ref.pt")
    ref = torch.load(ref_path) if os.path.exists(ref_path) else {}
    t = time.time()
    for c, x in clips:
        if c["name"] in ref:
            continue
        parts = []
        for part in qsim.chunks(x):
            mel = qsim.features(part)
            enc = m.encode(mel)
            cr = m.cross(enc)
            p = tok.prompt(c["lang"])
            ids = m.greedy(cr, p)
            h = m.decode(p + ids, cr)[len(p) - 1:]
            parts.append(dict(ids=ids, enc=enc.half().cpu(), h=h.cpu()))
        ref[c["name"]] = parts
    torch.save(ref, ref_path)
    secs = sum(c["seconds"] for c, _ in clips)
    print(f"reference: {len(clips)} clips, {secs:.0f} s of audio, {time.time() - t:.1f} s", flush=True)
    mels = {c["name"]: [qsim.features(p) for p in qsim.chunks(x)] for c, x in clips}
    if not os.path.exists(out):
        with open(out, "a") as f:
            for c, _ in clips:
                txt = " ".join(tok.decode(p["ids"]) for p in ref[c["name"]])
                f.write(json.dumps(dict(mix="fp32", clip=c["name"], text=txt), ensure_ascii=False) + "\n")
    done = set()
    for line in open(out):
        r = json.loads(line)
        if "summary" in r:
            done.add(r["summary"])
    emb = m.raw(qsim.EMB).to(dev)
    for mix in json.load(open(plan)):
        if mix["name"] in done:
            continue
        if time.time() - T0 > budget:
            print("time budget used up; run again to go on")
            break
        t = time.time()
        rules = [(re.compile(r), tuple(s) if s else None) for r, s in mix["rules"]]
        size = m.set(lambda n: next((s for r, s in rules if r.search(n)), None))
        m.act = tuple(mix["act"]) if mix.get("act") else None
        m.act_skip = re.compile(mix["act_skip"]) if mix.get("act_skip") else None
        m.bias_add = {}
        if mix.get("bias"):
            for n, sp in m.spec.items():
                if sp is not None and len(sp) > 3 and n in m.bias:
                    m.bias_add[n] = torch.load(f"{Fitted.fit_dir}/{sp[3]}/{n}.bias.pt").to(dev)
        tq = time.time() - t
        rows, tot = [], dict(kl=0.0, n=0, flips=0, enc=0.0, same=0)
        for c, _ in clips:
            text, row = [], dict(mix=mix["name"], clip=c["name"], kl=0.0, n=0, flips=0, enc=0.0)
            for mel, r in zip(mels[c["name"]], ref[c["name"]]):
                enc = m.encode(mel)
                e0 = r["enc"].to(dev).float()
                row["enc"] = max(row["enc"], float((enc - e0).norm() / e0.norm()))
                cr = m.cross(enc)
                p = tok.prompt(c["lang"])
                h = m.decode(p + r["ids"], cr)[len(p) - 1:]
                lp = m.logits(h).log_softmax(-1)
                l0 = (r["h"].to(dev) @ emb.T).log_softmax(-1)
                row["kl"] += float((l0.exp() * (l0 - lp)).sum())
                row["n"] += len(h)
                target = torch.tensor(r["ids"] + [3], device=dev)
                fl = int((lp.argmax(-1) != target).sum())
                row["flips"] += fl
                text.append(tok.decode(m.greedy(cr, p) if fl else r["ids"]))
            if row["flips"]:
                row["text"] = " ".join(text)
            rows.append(row)
            for k in ("kl", "n", "flips"):
                tot[k] += row[k]
            tot["enc"] += row["enc"] / len(clips)
            tot["same"] += row["flips"] == 0
        s = dict(summary=mix["name"], mb=round(size / 1e6, 1), kl=tot["kl"] / tot["n"], flips=tot["flips"], tokens=tot["n"],
                 enc=tot["enc"], same=tot["same"], clips=len(clips), quant_s=round(tq, 1), s=round(time.time() - t, 1))
        with open(out, "a") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.write(json.dumps(s) + "\n")
        print(f"{s['summary']:34} {s['mb']:7.1f} MB  kl {s['kl']:.5f}  enc {s['enc']:.4f}  flips {s['flips']:4}/{s['tokens']}"
              f"  same {s['same']}/{s['clips']}  ({s['quant_s']} + {s['s'] - s['quant_s']:.1f} s)", flush=True)
    print("peak memory MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3),
          "total s", round(time.time() - T0), flush=True)


main()
