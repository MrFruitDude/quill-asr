"""Hard sound from clean speech: noise, rooms, telephone lines, all computed here, always the same for the same name. For fitting, and for held-out clips that show what a
smaller model loses first.

hard.py fit  CLIPS.jsonl OUT_DIR           the clips of a fit (tools/small/fit.py) in a harder mix: OUT_DIR/fit.jsonl and OUT_DIR/sound
hard.py held SET_DIR OUT_DIR               held-out clips with their true words (meta.jsonl and audio): OUT_DIR/hard.jsonl, hard.npy and hard-meta.jsonl

far    a room (echo that dies away in 0.25 to 0.9 s, often louder than the voice itself), the noise of the room, a quiet microphone
noise  steady, swelling, humming, knocking, or other voices, 0 to 12 dB below the voice
phone  300 to 3400 Hz, 8 bits with the usual curve, lost packets, some noise at the caller's end
rough  too loud and cut off, nothing above 4 kHz, some noise. ONLY in the held-out clips: a fit that gets better there has not just learned these four recipes

No recording of noise is used, so nothing can overlap with a test set; other voices come from the clips themselves.
"""
import json
import os
import sys
import zlib

import numpy as np
import soundfile as sf

RATE = 16000


def filtered(x, gain):
    f = np.fft.rfft(x)
    return np.fft.irfft(f * gain(np.arange(len(f)) * RATE / len(x)), len(x))


def size(x):
    return np.sqrt((x ** 2).mean()) + 1e-9


def noise(rng, n, voices):
    kind = rng.integers(5)
    slope = rng.uniform(0, 1.2)
    x = filtered(rng.standard_normal(n), lambda hz: (hz + 60) ** -slope)
    if kind == 1:  # swells and fades: traffic, wind, a machine that turns on
        at = np.linspace(0, 1, max(3, n // RATE * 2 + 3))
        x *= np.interp(np.linspace(0, 1, n), at, rng.uniform(0.05, 1, len(at)) ** 2)
    elif kind == 2:  # hum
        t, base = np.arange(n) / RATE, rng.choice([50.0, 60.0, rng.uniform(80, 400)])
        x = x / size(x) * 0.5 + sum(rng.uniform(0.2, 1) / k * np.sin(2 * np.pi * base * k * t + rng.uniform(0, 6)) for k in range(1, 9))
    elif kind == 3:  # knocks, dishes, keys
        y = np.zeros(n)
        for at in rng.integers(0, n, max(1, int(n / RATE * rng.uniform(1, 5)))):
            k = min(n - at, int(rng.uniform(0.01, 0.15) * RATE))
            y[at:at + k] += rng.standard_normal(k) * np.exp(-np.arange(k) / k * 6) * rng.uniform(0.3, 1)
        x = x / size(x) * 0.1 + y / size(y)
    elif kind == 4:  # other voices
        x = np.zeros(n)
        for i in rng.integers(0, len(voices), rng.integers(2, 6)):
            v = voices[i]
            x += np.roll(np.resize(v, n), rng.integers(n)) / size(v) * rng.uniform(0.4, 1)
    return x / size(x)


def add(rng, x, voices, low, high):
    return x + noise(rng, len(x), voices) * size(x) * 10 ** (-rng.uniform(low, high) / 20)


def room(rng, x):
    n = int(rng.uniform(0.25, 0.9) * RATE)
    h = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    h[: int(0.004 * RATE)] = 0
    for at in rng.integers(int(0.004 * RATE), int(0.06 * RATE), 6):  # the walls close by
        h[at] += rng.uniform(1, 4) * rng.choice([-1, 1])
    h *= 10 ** (-rng.uniform(-5, 6) / 20) / np.sqrt((h ** 2).sum())
    h[0] = 1
    m = len(x) + n
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(h, m), m)[: len(x)]


def spoil(x, kind, name, voices):
    """x: f64 samples. The random numbers follow from the clip's name and the kind alone."""
    rng = np.random.default_rng(zlib.crc32(f"{kind} {name}".encode()))
    x = x.astype(np.float64)
    if kind == "far":
        x = add(rng, room(rng, x), voices, 4, 16) * rng.uniform(0.05, 0.4)
    elif kind == "noise":
        x = add(rng, x, voices, 0, 12)
    elif kind == "phone":
        x = add(rng, x, voices, 8, 22)
        x = filtered(x, lambda hz: 1 / (1 + (280 / (hz + 1e-3)) ** 8) / (1 + (hz / 3450) ** 20))
        x /= np.abs(x).max() + 1e-9
        y = np.sign(x) * np.log1p(255 * np.abs(x)) / np.log(256)
        x = np.round(y * 127) / 127
        x = np.sign(x) * (256 ** np.abs(x) - 1) / 255
        k, lost = RATE // 50, rng.uniform(0, 0.04)
        for at in range(0, len(x), k):  # packets of 20 ms
            if rng.random() < lost:
                x[at:at + k] = 0
        x *= rng.uniform(0.2, 0.9)
    elif kind == "rough":
        x = add(rng, x, voices, 8, 20)
        x = filtered(x, lambda hz: 1 / (1 + (hz / rng.uniform(3500, 4500)) ** 16)) if rng.random() < 0.7 else x
        top = np.quantile(np.abs(x), rng.uniform(0.9, 0.985))
        x = np.clip(x, -top, top) / (top + 1e-9) * rng.uniform(0.4, 0.95)
    return (x / max(1.0, np.abs(x).max() / 0.99)).astype(np.float32)


def read(path):
    x, rate = sf.read(path, dtype="float32")
    assert rate == RATE and x.ndim == 1, path
    return x


def for_fit(meta, out):
    clips = [json.loads(x) for x in open(meta, encoding="utf-8")]
    root = os.path.dirname(os.path.abspath(meta))
    os.makedirs(f"{out}/sound", exist_ok=True)
    part = {}
    for c in clips:
        c["file"] = os.path.join(root, c["file"])
        k = "ami-far" if c["corpus"] == "ami" and c["name"].endswith("far") else c["corpus"]
        part.setdefault("read" if k in ("ls", "fleurs") else k, []).append(c)
    print({k: (len(v), round(sum(c["seconds"] for c in v) / 60)) for k, v in part.items()})
    plan = [("ami-far", None, 1), ("ami", None, 3), ("harper", None, 2), ("ami", "noise", 3), ("harper", "noise", 4), ("read", "far", 1), ("read", "noise", 1), ("read", "phone", 1)]
    voices, rows, start = [read(c["file"]) for c in part["read"]], [], 0
    for k, kind, every in plan:
        for c in part.get(k, [])[start % every::every]:
            r = dict(c, spoil=False, kind=kind or k)
            if kind:
                r["name"], r["file"] = f"{c['name']}+{kind}", f"{os.path.abspath(out)}/sound/{c['name']}+{kind}.flac"
                sf.write(r["file"], spoil(read(c["file"]), kind, c["name"], voices), RATE, subtype="PCM_16")
            rows.append(r)
        start += 1
    with open(f"{out}/fit.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(len(rows), "clips,", round(sum(r["seconds"] for r in rows) / 60), "min:", {k: sum(r["kind"] == k for r in rows) for k in sorted({r["kind"] for r in rows})})


def for_held(folder, out):
    rows = [json.loads(x) for x in open(f"{folder}/meta.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["language"] == "en"]
    some = np.random.default_rng(31)
    pick = lambda test, n: [v[i] for v in [[r for r in rows if test(r["kind"]) and r["seconds"] > 2]] for i in sorted(some.permutation(len(v))[:n])]
    voices = [read(f"{folder}/audio/{r['name']}.flac") for r in pick(lambda k: k.startswith("read"), 60)]
    kinds, out_rows, metas, sound, at = ("far", "noise", "phone", "rough"), [], [], [], 0
    chosen = [(r, kinds[i % 4]) for part in (pick(lambda k: k == "calls", 520), pick(lambda k: k.startswith("talks"), 320), pick(lambda k: k.startswith("read"), 160)) for i, r in enumerate(part)]
    chosen += [(r, "table") for r in rows if r["kind"] == "dipco-table"]  # a real table microphone, as it is
    for n, (r, kind) in enumerate(chosen):
        x = read(f"{folder}/audio/{r['name']}.flac")
        x = x if kind == "table" else spoil(x, kind, r["name"], voices)
        x = np.round(x * 32767).astype(np.int16)
        out_rows.append(dict(n=n, id=r["id"], language="en", start=at, size=len(x)))
        metas.append(dict(r, damage=kind))
        sound.append(x)
        at += len(x)
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/hard.npy", np.concatenate(sound))
    for name, v in (("hard", out_rows), ("hard-meta", metas)):
        with open(f"{out}/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in v)
    print(len(chosen), "clips,", round(at / RATE / 3600, 2), "hours, checksum of the sound", f"{zlib.crc32(np.concatenate(sound).tobytes()):08x}", {k: sum(m["damage"] == k for m in metas) for k in (*kinds, "table")})


if __name__ == "__main__":
    {"fit": for_fit, "held": for_held}[sys.argv[1]](*sys.argv[2:])
