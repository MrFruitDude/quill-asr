"""live_sim.py QUILL MODEL_FOLDER SIM_FOLDER LANGUAGE CLIP.wav ... [--quiet BEFORE AFTER] [--four PACKED FIT_FOLDER] [--trim]

Plays clips through live mode and through a simulator in PyTorch, both at full precision with the 8-bit cache. The design was
measured with the simulator. It is not in this repository: SIM_FOLDER holds its nano.py and sim.py. Compares what the lower half
gave for every frame, what the upper half made of it, and the text.
--four takes the fitted 4-bit weights on both sides: PACKED is quill's file, FIT_FOLDER holds the matrices from tools/quantize.
Inputs are then rounded to 8 bits, where the smallest difference can decide between two steps. So the simulator also runs with
its input changed by about a millionth, three times: quill may be twice as far off as that, and say what one of these runs says.
--quiet puts that many seconds of very quiet noise around each clip, as a real turn has it.
--trim: a turn begins with its first sound and ends with the last speech, and a clip without any text is run again with the quiet. The
simulator follows the same steps.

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
trim = "--trim" in args
if trim:
    args.remove("--trim")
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
    command += ["--live", "--wait", "--early", "off", *["--trim"] * trim, clip]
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
    from nano import Nano, read_wav, rope
    from sim import RunningNorm, Sim, State, frames_of, live_plan, quiet_steps, trim_start

    torch.set_grad_enabled(False)
    M = Nano(model, "cpu")
    if fit:
        M.refit(fitted)
        nano.BITS["inputs"] = True
    S = Sim(M)
    S.cache = "q8"
    split = S.n_enc // 2
    bad = 0

    def write(top):
        ids, _ = S.greedy(top, [top.shape[1]], [M.prompt(language)], [500])
        return M.text(ids[0])

    def simulate(raw, final, blocks):
        """raw: mel of the turn as it came in, final: of the turn up to its last speech. Blocks become final as they come in, even
        if they reach into the quiet behind the speech. The last step ends where the speech does."""
        T = frames_of(len(final))
        steps = [(c, 8 * z, raw) for c, z in blocks]
        if not blocks or blocks[-1][0] < T:
            steps.append((T, len(final), final))
        state, low, done = State(S.n_enc), [], 0
        for end, rows, mel in steps:
            before = min(2, done)
            mean, deviation = RunningNorm(mel).at(rows)
            part = (mel[8 * (done - before) : rows] - mean) / (deviation + 1e-5)
            x = S.subsample(part[None], [len(part)])[:, before:]
            n = x.shape[1]
            for i in range(split):
                x = S.layer(i, x, S.valid([n]), rope(done, n, 96, S.dev), state, end - done, 125)
            low.append(x[:, : end - done])
            done = end
        low = torch.cat(low, 1)[:, :T]
        top = S.final(S.layers(low, [T], start=split))
        return low[0].numpy(), top[0].numpy(), write(top)

    def apart(want, have):
        return np.linalg.norm(want - have) / np.linalg.norm(want)

    torch.manual_seed(5)
    for clip, (middle, encoded, line) in zip(clips, got):
        x = read_wav(clip)
        turn = trim_start(x, 0) if trim else x
        loud = np.flatnonzero(~quiet_steps(turn))
        end = (int(loud[-1]) + 1) * 160 if trim and len(loud) else len(turn)
        raw, final = M.mel_raw(turn), M.mel_raw(turn[:end])
        # A block is there once the windows of all its rows are.
        blocks = [(c, z) for c, z in live_plan(turn, frames_of(len(raw))) if c < z and 8 * z <= (len(turn) - 40) // 160]
        blocks = [b for q, b in enumerate(blocks) if b[0] > (blocks[q - 1][0] if q else 0)]
        low, top, text = simulate(raw, final, blocks)
        limits, texts = [0.001, 0.005], {text}
        if fit:
            shifts = [1 + 1e-6 * torch.randn_like(raw) for _ in range(3)]
            shift = [simulate(raw * s, final * s[: len(final)], blocks) for s in shifts]
            limits = [2 * max(apart(want, s[i]) for s in shift) for i, want in enumerate((low, top))]
            texts |= {s[2] for s in shift}
        cut = (len(x) - len(turn)) / 16000, (len(turn) - end) / 16000
        print(f"{os.path.basename(clip)}: {len(low)} frames without {cut[0]:.2f} s before and {cut[1]:.2f} s after, blocks end at {[c for c, _ in blocks]}")
        halves = [("lower half", low, middle, limits[0]), ("upper half", top, encoded, limits[1])]
        alarm = line.get("alarms") or line.get("empty")
        if trim and text == "" and end < len(x) and (~quiet_steps(x)).any():
            whole, frames = S.whole([M.mel_raw(x)])
            text = write(S.final(S.layers(whole, frames)))
            bad += not line.get("empty")
            print("  no text without the quiet, so once more with it")
        elif line.get("empty"):
            bad += 1
            print("  only quill found no text without the quiet   <-- off")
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
            print(f"  a full pass gave the text\n    simulator {text}\n    quill     {line['text']}")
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
