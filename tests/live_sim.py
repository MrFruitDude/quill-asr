"""live_sim.py QUILL MODEL_FOLDER SIM_FOLDER LANGUAGE CLIP.wav ... [--quiet BEFORE AFTER] [--four PACKED FIT_FOLDER]

Plays clips through live mode and through a simulator in PyTorch, both at full precision with the 8-bit cache. The design was
measured with the simulator. It is not in this repository: SIM_FOLDER holds its nano.py and sim.py. Compares what the lower half
gave for every frame, what the upper half made of it, and the text.
--four takes the fitted 4-bit weights on both sides: PACKED is quill's file, FIT_FOLDER holds the matrices from tools/quantize.
Inputs are then rounded to 8 bits, where the smallest difference can decide between two steps. So the simulator also runs with
its input changed by about a millionth, three times: quill may be twice as far off as that, and say what one of these runs says.
--quiet puts that many seconds of very quiet noise around each clip, as a real turn has it.

Needs torch, numpy, safetensors and tokenizers, and about 4 GB of memory in two processes, one after the other:
  uv run --no-project --with torch --with numpy --with safetensors --with 'tokenizers<1' python3 -I live_sim.py ...
"""
import gc
import json
import os
import struct
import subprocess
import sys
import tempfile
import wave

import numpy as np

args = sys.argv[1:]
quiet = (0.0, 0.0)
if "--quiet" in args:
    i = args.index("--quiet")
    quiet = float(args[i + 1]), float(args[i + 2])
    del args[i : i + 3]
packed = fit = None
if "--four" in args:
    i = args.index("--four")
    packed, fit = args[i + 1 : i + 3]
    del args[i : i + 3]
quill, model, sim_folder, language, *clips = args
sys.path.insert(0, os.path.abspath(sim_folder))


def load(path):
    with open(path, "rb") as f:
        head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        data = f.read()
    return {k: np.frombuffer(data[slice(*t["data_offsets"])], "<f4").reshape(t["shape"]) for k, t in head.items()}


def padded(path, folder):
    """A copy of the clip with quiet noise around it, about -72 dB."""
    with wave.open(path) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), path
        sound = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    noise = np.random.default_rng(7)
    before, after = (np.round(noise.standard_normal(int(s * 16000)) * 8).astype("<i2") for s in quiet)
    out = os.path.join(folder, os.path.basename(path))
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(np.concatenate([before, sound, after]).tobytes())
    return out


def ours(clip, folder):
    trace = os.path.join(folder, "trace.safetensors")
    weights = [packed] if packed else [model, "--bits", "32"]
    command = [quill, "--model", *weights, "--language", language, "--json", "--trace", trace]
    # The final text after the last sample, so that both sides see the same frames.
    command += ["--live", "--wait", "--early", "off", clip]
    # The simulator does not know the half precision that attention uses on ARM.
    exact = {**os.environ, "QUILL_ATTENTION": "f32"}
    line = subprocess.run(command, stdout=subprocess.PIPE, check=True, text=True, env=exact).stdout.splitlines()[-1]
    tensors = load(trace)
    os.remove(trace)
    return tensors["live.middle"], tensors["live.encoded"], json.loads(line)


def fitted(name):
    """One matrix with 4 bits: whole numbers times one scale per row and 128 inputs."""
    d = torch.load(f"{fit}/{name}.pt", map_location="cpu", weights_only=True)
    assert d["bits"] == 4, name
    bits = np.unpackbits(d["q"].numpy(), axis=1, bitorder="little", count=4 * d["cols"]).reshape(-1, d["cols"], 4)
    q = (bits * (1 << np.arange(4))).sum(-1)
    q, scale = torch.from_numpy(np.where(q >= 8, q - 16, q).astype("f4")), d["s"].float()
    return q * scale.repeat_interleave(q.shape[1] // scale.shape[1], 1)


with tempfile.TemporaryDirectory() as folder:
    clips = [padded(c, folder) for c in clips]
    # One after the other, so that the weights are never in memory twice.
    got = [ours(c, folder) for c in clips]

    import nano
    import torch
    from nano import Nano, read_wav
    from sim import RunningNorm, Sim, frames_of, live_plan

    torch.set_grad_enabled(False)
    M = Nano(model, "cpu")
    if fit:
        M.refit(fitted)
        nano.BITS["inputs"] = True
    S = Sim(M)
    S.cache = "q8"
    split = S.n_enc // 2
    bad = 0

    def simulate(raw, plan, T):
        low, _ = S.live(raw, RunningNorm(raw), plan, split, 125, lambda z: 0, lambda *a: None)
        top = S.final(S.layers(low, [T], start=split))
        ids, _ = S.greedy(top, [T], [M.prompt(language)], [500])
        return low[0].numpy(), top[0].numpy(), M.text(ids[0])

    def apart(want, have):
        return np.linalg.norm(want - have) / np.linalg.norm(want)

    torch.manual_seed(5)
    for clip, (middle, encoded, line) in zip(clips, got):
        x = read_wav(clip)
        raw = M.mel_raw(x)
        T = frames_of(len(raw))
        plan = live_plan(x, T)
        plan = [p for q, p in enumerate(plan) if p[0] > (plan[q - 1][0] if q else 0)]
        low, top, text = simulate(raw, plan, T)
        limits, texts = [0.001, 0.005], {text}
        if fit:
            shift = [simulate(raw * (1 + 1e-6 * torch.randn_like(raw)), plan, T) for _ in range(3)]
            limits = [2 * max(apart(want, s[i]) for s in shift) for i, want in enumerate((low, top))]
            texts |= {s[2] for s in shift}
        print(f"{os.path.basename(clip)}: {T} frames, blocks end at {[c for c, _ in plan]}")
        halves = [("lower half", low, middle, limits[0]), ("upper half", top, encoded, limits[1])]
        alarm = line.get("alarms")
        for name, want, have, most in halves[: 1 if alarm else 2]:
            if want.shape != have.shape:
                print(f"  {name}: {have.shape[0]} frames, not {want.shape[0]}")
                bad += 1
                continue
            size = np.linalg.norm(want, axis=1)
            error = np.linalg.norm(want - have, axis=1) / size
            whole = apart(want, have)
            off = whole > most
            bad += off
            print(f"  {name}: relative error {whole:.2e}, at most {most:.2e} allowed, worst frame {error.max():.2e} at {error.argmax()}{'   <-- off' if off else ''}")
        if alarm:
            print(f"  an alarm: a full pass gave the text\n    simulator {text}\n    quill     {line['text']}")
            continue
        same = text == line["text"]
        bad += line["text"] not in texts
        what = "the same" if same else "that of a changed input" if line["text"] in texts else "DIFFERENT"
        print(f"  text: {what}" + (f", {len(texts)} texts from the simulator" if fit else ""))
        if not same:
            print(f"    simulator {text}\n    quill     {line['text']}")
        gc.collect()
bits = 4 if fit else 32
print(f"{len(clips)} clips, {bits} bits: live mode does what the simulator does" if not bad else f"{bad} differences")
sys.exit(bool(bad))
