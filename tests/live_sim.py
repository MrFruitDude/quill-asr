"""live_sim.py QUILL MODEL_FOLDER SIM_FOLDER LANGUAGE CLIP.wav ... [--quiet BEFORE AFTER]

Plays clips through live mode and through the simulator that the design was measured with (research/live/sim.py), both at full
precision with the 8-bit cache. Compares what the lower half gave for every frame, what the upper half made of it, and the text.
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
    command = [quill, "--model", model, "--bits", "32", "--language", language, "--json", "--trace", trace]
    # The final text after the last sample, so that both sides see the same frames.
    command += ["--live", "--wait", "--early", "off", clip]
    # The simulator does not know the half precision that attention uses on ARM.
    exact = {**os.environ, "QUILL_ATTENTION": "f32"}
    line = subprocess.run(command, stdout=subprocess.PIPE, check=True, text=True, env=exact).stdout.splitlines()[-1]
    tensors = load(trace)
    os.remove(trace)
    return tensors["live.middle"], tensors["live.encoded"], json.loads(line)


with tempfile.TemporaryDirectory() as folder:
    clips = [padded(c, folder) for c in clips]
    # One after the other, so that the weights are never in memory twice.
    got = [ours(c, folder) for c in clips]

    import torch
    from nano import Nano, read_wav
    from sim import RunningNorm, Sim, frames_of, live_plan

    torch.set_grad_enabled(False)
    M = Nano(model, "cpu")
    S = Sim(M)
    S.cache = "q8"
    split = S.n_enc // 2
    bad = 0
    for clip, (middle, encoded, line) in zip(clips, got):
        x = read_wav(clip)
        raw = M.mel_raw(x)
        T = frames_of(len(raw))
        plan = live_plan(x, T)
        plan = [p for q, p in enumerate(plan) if p[0] > (plan[q - 1][0] if q else 0)]
        low, _ = S.live(raw, RunningNorm(raw), plan, split, 125, lambda z: 0, lambda *a: None)
        top = S.final(S.layers(low, [T], start=split))
        ids, _ = S.greedy(top, [T], [M.prompt(language)], [500])
        text = M.text(ids[0])
        print(f"{os.path.basename(clip)}: {T} frames, blocks end at {[c for c, _ in plan]}")
        for name, want, have, most in (("lower half", low[0], middle, 0.02), ("upper half", top[0], encoded, 0.05)):
            want = want.numpy()
            if want.shape != have.shape:
                print(f"  {name}: {have.shape[0]} frames, not {want.shape[0]}")
                bad += 1
                continue
            size = np.linalg.norm(want, axis=1)
            error = np.linalg.norm(want - have, axis=1) / size
            whole = np.linalg.norm(want - have) / np.linalg.norm(want)
            off = whole > most
            bad += off
            print(f"  {name}: relative error {whole:.2e}, worst frame {error.max():.2e} at {error.argmax()}{'   <-- off' if off else ''}")
        same = text == line["text"]
        bad += not same
        print(f"  text: {'the same' if same else 'DIFFERENT'}, alarms {line.get('alarms')}")
        if not same:
            print(f"    simulator {text}\n    quill     {line['text']}")
        gc.collect()
print("live mode does what the simulator does" if not bad else f"{bad} differences")
sys.exit(bool(bad))
