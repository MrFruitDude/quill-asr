"""Sounds and delivery: do they keep their promises? Numbers only, never a text.

usage: tags.py OLD NEW WEIGHTS CLIPS_FOLDER PART ...   [--reader FILE]   (without a reader one with made-up weights is written)
off     without the options every line is that of OLD, finished and live
same    with them the words are the same: threads, --memory, --share, several clips in one run and alone; and the sounds and values do not depend on that
sense   times inside the recording and in order, words that give the text, tags that can be taken out again, phrases that hold every word once
odd     nothing, one sample, silence, clipping, 35 s and a little more
broken  hundreds of damaged weights files: a message or a result, never a crash
hard    the least --memory with both options under a hard limit of that size, weights not cached (Linux, root scope through sudo)
"""
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

args = sys.argv[1:]
reader = args.pop(args.index("--reader") + 1) if "--reader" in args else None
if "--reader" in args:
    args.remove("--reader")
old, new, weights, folder, *parts = args
rng, found, began = random.Random(5), 0, time.monotonic()
WORK = Path(tempfile.mkdtemp(prefix="tags-", dir=Path(weights).resolve().parent))


def made_up(path, layers=(3, 6), width=24, on=0.6, seed=1, inputs=768, scale=1.0):
    """A small network of random numbers that hears something every few seconds."""
    r = random.Random(seed)
    convolutions = [dict(taps=5, dilation=d) for d in (1, 2, 4)]
    kinds = [dict(name=n, tag=t, on=on, off=on - 0.1, least=1, gap=2) for n, t in (("laugh", "laughs"), ("cough", "coughs"))]
    sizes = {"first": len(layers) * inputs * width, "first.bias": width, "last": width * 2, "last.bias": 2}
    for i in range(3):
        sizes |= {f"conv.{i}": 5 * width * width, f"conv.{i}.bias": width}
    header, data = {"__metadata__": {"sounds": json.dumps(dict(layers=list(layers), inputs=inputs, width=width, convolutions=convolutions, kinds=kinds))}}, b""
    for name, n in sizes.items():
        size = scale * {"f": 0.02, "c": 0.08, "l": 0.6}[name[0]]
        b = struct.pack(f"<{n}f", *(r.gauss(0, size) for _ in range(n)))
        header[name] = dict(dtype="F32", shape=[n], data_offsets=[len(data), len(data) + len(b)])
        data += b
    head = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + data)
    return str(path)


def run(program, files, *options, limit=0, timeout=300):
    command = [program, "--model", weights, "--json", *options, *map(str, files)]
    if limit:
        with open(weights, "rb") as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        command = ["sudo", "systemd-run", "--scope", "-q", f"--uid={os.getuid()}", "-p", f"MemoryMax={limit}M", "-p", "MemorySwapMax=0", "--", *command]
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)


def rows(r):
    return [json.loads(x) for x in r.stdout.split("\n") if x.startswith("{")]


def say(good, text):
    global found
    found += not good
    print(f"{'' if good else 'FOUND '}{text}", flush=True)


clips = sorted(Path(folder).glob("*.wav"), key=lambda p: p.stat().st_size)
few = clips[::9] + clips[-2:]
# As large as a real one where memory counts.
reader = reader or made_up(WORK / "reader.safetensors", width=96 if "hard" in parts else 24)
both = ["--sounds", reader, "--delivery"]
plain = lambda x: {k: v for k, v in x.items() if k not in ("tagged", "sounds", "words", "phrases")}

if "off" in parts:
    for options in ([], ["--threads", "4"], ["--live"], ["--live", "--early", "off"]):
        some = clips if "--threads" in options else few
        a, b = (run(p, some, *options) for p in (old, new))
        say(a.stdout == b.stdout and a.returncode == b.returncode == 0, f"off, {' '.join(options) or 'plain'}: {len(some)} clips, output {'the same to the byte' if a.stdout == b.stdout else 'DIFFERS'}")

if "same" in parts:
    want = rows(run(new, clips, "--threads", "4"))
    whole = rows(run(new, clips, "--threads", "4", *both))
    say([plain(x) for x in whole] == want, f"words with both options: {sum(plain(x) == y for x, y in zip(whole, want))} of {len(want)} the same; {sum(len(x['sounds']) for x in whole)} sounds, {sum(len(x['phrases']) for x in whole)} phrases, "
        f"{sum(len(p['manner']) for x in whole for p in x['phrases'])} manners")
    by = {x["file"]: x for x in whole}
    for options in (["--threads", "1"], ["--threads", "3"], ["--memory", "32"], ["--memory", "64"], ["--memory", "120", "--threads", "2"], ["--guesses", "0"]):
        r = run(new, few, *options, *both)
        got = rows(r)
        say(len(got) == len(few) and all(x == by[x["file"]] for x in got), f"  {' '.join(options)}: {sum(x == by[x['file']] for x in got)} of {len(few)} with every value the same {r.stderr.strip()[-90:]}")
    alone = [rows(run(new, [f], *both))[0] for f in few]
    say(all(x == by[x["file"]] for x in alone), f"  each clip in a run of its own: {sum(x == by[x['file']] for x in alone)} of {len(few)} the same")
    back = rows(run(new, few[::-1], *both))
    say(all(x == by[x["file"]] for x in back), f"  in the other order: {sum(x == by[x['file']] for x in back)} of {len(few)} the same")
    a, b = rows(run(new, few, "--share", "0.8")), rows(run(new, few, "--share", "0.8", *both))
    say(a == [plain(x) for x in b], f"  --share 0.8: words {'the same' if a == [plain(x) for x in b] else 'NOT the same'}")
    for one in (["--sounds", reader], ["--delivery"]):
        got = rows(run(new, few, *one))
        keys = [k for k in ("sounds", "phrases") if k in got[0] and (k == "sounds") == (one[0] == "--sounds")]
        say(all(plain(x) == plain(by[x["file"]]) and all(x[k] == by[x["file"]][k] for k in keys) for x in got), f"  {one[0]} alone gives what both together give: {keys}")


def sense(x, name):
    """What must hold for any recording."""
    wrong = []
    end = x["seconds"] + 0.11
    last = 0.0
    for w in x["words"]:
        if not (0 <= w["start"] <= w["end"] <= end + 0.1):
            wrong.append(f"word at {w['start']} to {w['end']} of {x['seconds']:.2f}")
        if not w["text"]:
            wrong.append("empty word")
    glue = lambda t: re.sub(r"\s", "", t)
    if glue("".join(w["text"] for w in x["words"])) != glue(x["text"]):
        wrong.append("words do not give the text")
    for s in x["sounds"]:
        if not (0 <= s["start"] < s["end"] <= end) or s["start"] + 1e-9 < last or not 0 <= (s["confidence"] or -1) <= 1:
            wrong.append(f"sound {s['kind']} at {s['start']} to {s['end']}, sure {s['confidence']}, of {x['seconds']:.2f}, after one at {last}")
        last = s["start"]
    bare = re.sub(r"\[(laughs|coughs|whispers|raises voice|louder|quietly|faster|slower)\]", "", x["tagged"])
    if glue(bare) != glue(x["text"]):
        wrong.append("text with tags is another text")
    if "  " in x["tagged"] or x["tagged"] != x["tagged"].strip():
        wrong.append("double or outer spaces in the text with tags")
    at = 0
    for p in x.get("phrases", []):
        if p["words"][0] != at or p["words"][1] <= at:
            wrong.append(f"phrase holds words {p['words']}, expected from {at}")
        at = p["words"][1]
        if any(v is None for v in p.values()) or p["end"] < p["start"]:
            wrong.append(f"phrase without a number, or backwards: {p['start']} to {p['end']}, words {p['words']}, starts {[w['start'] for w in x['words'][p['words'][0]:p['words'][1]]][-4:]}, level {p['level']}, before {p['before']}")
    if "phrases" in x and x["words"] and at != len(x["words"]):
        wrong.append(f"{len(x['words']) - at} words in no phrase")
    late = sum(b["start"] < a["start"] - 0.081 for a, b in zip(x["words"], x["words"][1:]))
    return wrong, late


if "sense" in parts:
    whole = rows(run(new, clips, "--threads", "4", *both))
    bad, back, words = 0, 0, 0
    for x in whole:
        wrong, late = sense(x, x["file"])
        back += late
        words += len(x["words"])
        if wrong:
            bad += 1
            if bad <= 12:
                print(f"   {Path(x['file']).name}, {x['seconds']:.1f} s: {len(wrong)} times, first: {wrong[0]}")
    say(bad == 0, f"sense: {bad} of {len(whole)} clips break a rule; {back} of {words} words begin more than a frame before the word in front of them")


def write(name, samples, rate=16000):
    with wave.open(str(WORK / name), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return WORK / name


if "odd" in parts:
    with wave.open(str(few[len(few) // 2])) as w:
        speech = list(struct.unpack(f"<{w.getnframes()}h", w.readframes(w.getnframes())))
    noise = lambda n, size=60: [int(rng.gauss(0, size)) for _ in range(n)]
    loud = [max(-32768, min(32767, 40 * s)) for s in speech]
    long = (speech * 12)[: 36 * 16000]
    cases = {"nothing": [], "one": [5], "a step": noise(160), "two steps": noise(320), "a frame": noise(1280), "a second of silence": [0] * 16000, "40 s of silence": [0] * 640000, "clipped": loud,
             "35 s": long[:560000], "35 s and one": long[:560001], "35 s and 100": long[:560100], "36 s": long, "noise": noise(80000, 3000), "speech, silence, speech": speech + [0] * 480000 + speech,
             "one after the other": speech + noise(700000) + speech}
    for name, samples in cases.items():
        f = write(name.replace(" ", "-").replace(",", "") + ".wav", samples)
        a, b = run(old, [f]), run(new, [f], *both)
        x, y = rows(a), rows(b)
        fine = a.returncode == b.returncode and [plain(v) for v in y] == x and b.returncode in (0, 1) and "panicked" not in b.stderr
        wrong = [w for v in y for w in sense(v, name)[0]]
        say(fine and not wrong, f"odd, {name}: exit {a.returncode} and {b.returncode}, words {'the same' if [plain(v) for v in y] == x else 'NOT the same'}{', ' + wrong[0] if wrong else ''} {b.stderr.strip()[-100:]}")

if "broken" in parts:
    good = Path(made_up(WORK / "small.safetensors", width=8)).read_bytes()
    n = struct.unpack("<Q", good[:8])[0]
    head, short = good[8:8 + n].decode(), min(clips, key=lambda p: p.stat().st_size)
    spoiled = {"empty": b"", "8 bytes": good[:8], "half of the index": good[: 8 + n // 2], "no weights": good[: 8 + n], "one value short": good[:-4], "one byte short": good[:-1], "text": b"hello, this is no table at all" * 40}
    spoiled |= {f"length {v}": struct.pack("<Q", v) + good[8:] for v in (0, 1, n - 1, n + 1, 1 << 31, 1 << 62, (1 << 64) - 1, (1 << 64) - 9)}
    swap = lambda a, b: (lambda h: struct.pack("<Q", len(h)) + h + good[8 + n:])(head.replace(a, b, 1).encode())
    for a, bs in {'\\"width\\": 8': ("0", "-8", "1e300", "8.5", "9223372036854775808", '\\"8\\"', "null", "4"), '\\"inputs\\": 768': ("0", "-1", "767", "1e18"), '\\"dilation\\": 4': ("0", "-1", "1e18", "1000000"),
                  '\\"taps\\": 5': ("0", "1", "4", "-5", "1e19"), '\\"layers\\": [3, 6]': ("[]", "[6, 3]", "[3, 3]", "[0, 6]", "[3, 25]", "[3, 1e9]", "3", "[24, 3]"), '\\"on\\": 0.6': ("0", "-1", "2", "null", "1e999"),
                  '\\"off\\": 0.5': ("0", "-5", "0.9", "3"), '\\"least\\": 1': ("0", "-1", "1e18"), '\\"gap\\": 2': ("0", "-1", "1e18"), '\\"tag\\": \\"laughs\\"': ('\\"\\"', '\\"a]b[c\\"', "7")}.items():
        for b in bs:
            key = a.split(":")[0]
            spoiled[f"{key} {b}".replace("\\", "")] = swap(a, f"{key}: {b}")
    spoiled |= {"offsets turned round": swap('"data_offsets": [0, ', '"data_offsets": [99999999, '), "offset beyond": swap('"data_offsets": [0, ', '"data_offsets": [18446744073709551615, '), "F16": swap('"F32"', '"F16"')}
    values = {"not a number": float("nan"), "infinite": float("inf"), "huge": 3e38}
    for name, v in values.items():
        b = bytearray(good)
        for at in range(8 + n, len(b) - 3, 4 * 997):
            b[at:at + 4] = struct.pack("<f", v)
        spoiled[f"weights {name}"] = bytes(b)
    for i in range(int(os.environ.get("BROKEN", "250"))):
        b = bytearray(good)
        for _ in range(rng.choice((1, 1, 2, 5, 40))):
            b[rng.randrange(8 + n if i % 3 else len(b))] = rng.randrange(256)
        spoiled[f"random {i}"] = bytes(b)
    want = plain(rows(run(old, [short]))[0])
    message = result = 0
    for name, data in spoiled.items():
        p = WORK / "broken.safetensors"
        p.write_bytes(data)
        try:
            r = run(new, [short], "--sounds", str(p), timeout=20)
        except subprocess.TimeoutExpired:
            say(False, f"broken, {name}: does not end within 20 s")
            continue
        x = rows(r)
        if r.returncode == 1 and r.stderr.strip() and not x and "panicked" not in r.stderr:
            message += 1
        elif r.returncode == 0 and len(x) == 1 and plain(x[0]) == want:
            result += 1
        else:
            say(False, f"broken, {name}: exit {r.returncode}, {len(x)} lines, {'words changed' if x and plain(x[0]) != want else ''} {r.stderr.strip()[-160:]!r}")
    print(f"broken: {len(spoiled)} files, {message} refused with a message, {result} still gave the same words")

if "hard" in parts:
    some = clips[::3]
    for limit, threads in ((32, 1), (36, 1), (44, 4), (64, 1)):
        for what, options in (("without", []), ("with both", both)):
            r = run(new, some, "--memory", str(limit), "--threads", str(threads), *options, limit=limit, timeout=600)
            got = rows(r)
            say(r.returncode == 0 and len(got) == len(some), f"hard limit {limit}, {threads} threads, {what}: exit {r.returncode}, {len(got)} of {len(some)} clips {r.stderr.strip()[-90:]}")
subprocess.run(["rm", "-rf", str(WORK)], check=False)
print(f"tags: {found or 'nothing'} found, after {time.monotonic() - began:.0f} s")
sys.exit(found > 0)
