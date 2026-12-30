"""Sounds in live calls: do they keep their promises? Numbers only, never a text.

usage: live_sounds.py OLD NEW WEIGHTS CLIPS_FOLDER PART ... [--reader FILE]     (without a reader, one with made-up weights is written)
off    without --sounds every line is that of OLD: clips and the server, with every way to run a call
text   with --sounds the texts and their order are the same as without
turns  several turns, turns without any sound, quiet before a turn, packets of odd sizes, two calls at once: times and sounds
cut    turns of more than 35 s against the finished recording
wrong  networks that read other layers: a message, or the same texts
real   with the trained network (--reader): live against the finished recording, and how late a sound is known
cost   processor time of live calls: OLD, NEW without, NEW with sounds
"""
import array
import json
import random
import resource
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

args = sys.argv[1:]
reader = None
if "--reader" in args:
    i = args.index("--reader")
    reader = args[i + 1]
    del args[i : i + 2]
old, new, weights, folder, *parts = args
R, rng, found, began = 16000, random.Random(9), 0, time.monotonic()
WORK = Path(tempfile.mkdtemp(prefix="live-", dir=Path(weights).resolve().parent))


def made_up(path, layers=(3, 6), width=24, on=0.6, seed=1, inputs=768):
    """A small network of random numbers that hears something every few seconds."""
    r = random.Random(seed)
    convolutions = [dict(taps=5, dilation=d) for d in (1, 2, 4)]
    kinds = [dict(name=n, tag=t, on=on, off=on - 0.1, least=1, gap=2) for n, t in (("laugh", "laughs"), ("cough", "coughs"))]
    sizes = {"first": len(layers) * inputs * width, "first.bias": width, "last": width * 2, "last.bias": 2}
    for i in range(3):
        sizes |= {f"conv.{i}": 5 * width * width, f"conv.{i}.bias": width}
    about = dict(layers=list(layers), inputs=inputs, width=width, convolutions=convolutions, kinds=kinds)
    header, data = {"__metadata__": {"sounds": json.dumps(about)}}, b""
    for name, n in sizes.items():
        b = struct.pack(f"<{n}f", *(r.gauss(0, {"f": 0.02, "c": 0.08, "l": 0.6}[name[0]]) for _ in range(n)))
        header[name] = dict(dtype="F32", shape=[n], data_offsets=[len(data), len(data) + len(b)])
        data += b
    head = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + data)
    return str(path)


def say(good, text):
    global found
    found += not good
    print(f"{'' if good else 'FOUND '}{text}", flush=True)


def pcm(path):
    with wave.open(str(path)) as w:
        return array.array("h", w.readframes(w.getnframes()))


def write(name, x):
    with wave.open(str(WORK / name), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(R)
        w.writeframes(x.tobytes())
    return WORK / name


def run(program, options, data=None):
    r = subprocess.run([program, "--model", weights, *map(str, options)], input=data, capture_output=True, timeout=600)
    return r.returncode, r.stdout, r.stderr[-200:].decode(errors="replace")


def call(number, turns, packet=1600):
    """A call as the frames of the server: every turn is a list of samples."""
    for x in turns:
        for at in range(0, len(x), packet):
            b = x[at : at + packet].tobytes()
            yield struct.pack("<III", number, 0, len(b)) + b
        yield struct.pack("<III", number, 1, 0)
    yield struct.pack("<III", number, 2, 0)


def serve(program, calls, *options, packet=1600):
    calls = [list(call(i, turns, packet)) for i, turns in enumerate(calls)]
    data = b"".join(f for i in range(max(map(len, calls))) for c in calls for f in c[i : i + 1])
    code, out, err = run(program, ["--live", "--steady", *options], data)
    if code:
        say(False, f"the server ends with {code}: {err}")
    return out


events = lambda out: [json.loads(x) for x in out.splitlines()][1:]
finals = lambda out: {(e["call"], e["turn"]): e for e in events(out) if e["kind"] == "final"}
clips = sorted(Path(folder).rglob("*.wav"), key=lambda p: (p.stat().st_size, p.name))
clips = [p for p in clips if p.stat().st_size > 3 * 32000]
some = clips[:: max(1, len(clips) // 12)][:12]
sound = [pcm(p) for p in some]
WAYS = [[], ["--early", "off"], ["--whole"], ["--trim"], ["--trim", "--early", "off"], ["--whole", "--trim"]]
reader = reader or made_up(WORK / "reader.safetensors")
ears = ["--sounds", reader]
key = lambda s: (s["kind"], s["start"], s["end"])
quiet = lambda seconds, size=4: array.array("h", [int(rng.gauss(0, size)) for _ in range(int(seconds * R))])

if "off" in parts:
    for way in WAYS:
        a, b = (run(p, ["--live", "--json", *way, *some]) for p in (old, new))
        c, d = (serve(p, [sound[:4], sound[4:8]], *way) for p in (old, new))
        say(a[:2] == b[:2] and c == d, f"off, {' '.join(way) or 'plain'}: clips {'the same to the byte' if a[:2] == b[:2] else 'DIFFER'}, server {'the same to the byte' if c == d else 'DIFFERS'}, exit {b[0]}")


def texts(out):
    """The texts without the sounds, and without lines that only say something new about sounds."""
    rows, last = [], {}
    for e in events(out):
        e.pop("sounds", None)
        # Without sounds a text is only sent if it is another one than before, and nothing was before the first of a turn.
        if e["kind"] == "partial" and last.get(e["call"], "") == e["text"]:
            continue
        last[e["call"]] = e["text"] if e["kind"] == "partial" else ""
        rows.append(e)
    return rows


if "text" in parts:
    for way in WAYS:
        a, b = (run(new, ["--live", "--json", *way, *more, *some]) for more in ([], ears))
        rows = [[json.loads(x) for x in r[1].splitlines()] for r in (a, b)]
        count = sum(len(x.pop("sounds", [])) for x in rows[1])
        c, d = (serve(new, [sound[:4], sound[4:8]], *way, *more) for more in ([], ears))
        lines = d.splitlines()
        again = sum(x == y and b'"partial"' in x for x, y in zip(lines, lines[1:]))
        only = len(events(d)) - len(events(c))
        say(rows[0] == rows[1] and texts(c) == texts(d) and a[0] == b[0] == 0,
            f"text, {' '.join(way) or 'plain'}: clips {'the same' if rows[0] == rows[1] else 'DIFFER'} ({count} sounds in all lines), server {'the same' if texts(c) == texts(d) else 'DIFFERS'}, {only} more lines, {again} of them say nothing new")

if "turns" in parts:
    for way in WAYS:
        name = " ".join(way) or "plain"
        alone = [finals(serve(new, [[x]], *way, *ears))[0, 0]["sounds"] for x in sound[:6]]
        got = finals(serve(new, [sound[:6], sound[5::-1]], *way, *ears))
        same = sum(got[0, i]["sounds"] == alone[i] for i in range(6)) + sum(got[1, i]["sounds"] == alone[5 - i] for i in range(6))
        say(same == 12, f"turns, {name}: {same} of 12 turns in two calls at once have the sounds of the turn alone ({sum(map(len, alone))} sounds)")
        # Turns without any sound, before, between and after others.
        none = array.array("h")
        got = finals(serve(new, [[none, sound[0], none, none, sound[1], none]], *way, *ears))
        left = [i for i in (0, 2, 3, 5) if got[0, i]["sounds"]]
        say(not left and got[0, 1]["sounds"] == alone[0] and got[0, 4]["sounds"] == alone[1], f"turns, {name}: empty turns with sounds: {left}")
        got = finals(serve(new, [[sound[0], quiet(2), array.array("h", [0] * 2 * R), sound[1]]], *way, *ears))
        print(f"   {name}: sounds in a turn of quiet {len(got[0, 1]['sounds'])}, of digital silence {len(got[0, 2]['sounds'])}, after them the same as alone: {got[0, 3]['sounds'] == alone[1]}")
        # The same turn with more quiet in front: everything has to move by that much.
        near = total = 0
        moved = []
        for x in sound[:6]:
            lead, more = quiet(1.6), quiet(4.8)
            a, b = (finals(serve(new, [[y]], *way, *ears))[0, 0]["sounds"] for y in (lead + x, more + lead + x))
            total += len(a)
            for s in a:
                d = [t["start"] - s["start"] for t in b if t["kind"] == s["kind"] and abs(t["start"] - s["start"] - 4.8) < 1]
                if d:
                    best = min(d, key=lambda v: abs(v - 4.8))
                    moved.append(best - 4.8)
                    near += abs(best - 4.8) < 0.17
        say(total == 0 or near >= (0.8 if "--trim" in way else 0) * total, f"turns, {name}: with 4.8 s more quiet in front {near} of {total} sounds move by that much, largest difference of the found ones {max(map(abs, moved), default=0):.2f} s")
        base = finals(serve(new, [sound[:6]], *way, *ears))
        for packet in (160, 517, 8000):
            other = finals(serve(new, [sound[:6]], *way, *ears, packet=packet))
            calm = lambda e, x: [key(s) for s in e["sounds"] if s["end"] < len(x) / R - 4.8]
            same = sum(calm(base[0, i], sound[i]) == calm(other[0, i], sound[i]) for i in range(6))
            whole = sum(base[0, i]["sounds"] == other[0, i]["sounds"] for i in range(6))
            say(same == 6 and all(base[0, i]["text"] == other[0, i]["text"] for i in range(6)), f"turns, {name}, packets of {packet}: {same} of 6 the same up to 4.8 s before the end, {whole} to the end")

if "cut" in parts:
    long = array.array("h")
    joins = []
    for x in (sound * 3):
        if len(long) > 110 * R:
            break
        long += x + quiet(0.5)
        joins.append(len(long) / R)
    f = write("long.wav", long)
    seconds = len(long) / R
    whole = json.loads(run(new, ["--json", *ears, f])[1])["sounds"]
    for way in WAYS:
        name = " ".join(way) or "plain"
        out = serve(new, [[long, sound[0]]], *way, *ears)
        got = finals(out)
        s = got[0, 0]["sounds"]
        inside = all(0 <= x["start"] < x["end"] <= seconds + 0.1 for x in s)
        order = all(a["start"] <= b["start"] + 1e-9 for a, b in zip(s, s[1:]))
        over = sum(a["kind"] == b["kind"] and b["start"] < a["end"] - 0.011 for i, a in enumerate(s) for b in s[i + 1 :])
        diffs = []
        for x in whole:
            near = [y["start"] - x["start"] for y in s if y["kind"] == x["kind"] and abs(y["start"] - x["start"]) < 1]
            if near:
                diffs.append(min(near, key=abs))
        late = sorted(diffs[len(diffs) // 2 :])
        after = got[0, 1]["sounds"] == finals(serve(new, [[sound[0]]], *way, *ears))[0, 0]["sounds"]
        clip = json.loads(run(new, ["--live", "--json", *way, *ears, f])[1].splitlines()[-1])["sounds"]
        say(inside and order and over == 0 and after and clip == s, f"cut, {name}: {seconds:.0f} s, {len(s)} sounds, {len(whole)} in the finished recording, {len(diffs)} of these within 1 s (middle difference {sorted(diffs)[len(diffs) // 2] if diffs else 0:+.2f} s, "
            f"in the second half {late[len(late) // 2] if late else 0:+.2f} s); inside {inside}, in order {order}, {over} on top of each other, next turn as alone {after}, --live the same as the server {clip == s}")
        # What was said on the way must not go back in time before the last 5 s.
        lost = kept = 0
        before = []
        for e in events(out):
            if e["turn"] == 0 and "sounds" in e:
                for x in before:
                    if e["sounds"] and x["end"] < e["sounds"][-1]["end"] - 5:
                        kept += 1
                        lost += not any(y["kind"] == x["kind"] and abs(y["start"] - x["start"]) < 0.25 for y in e["sounds"])
                before = e["sounds"]
        print(f"   {name}: of {kept} sounds that were more than 5 s old, {lost} were gone in the next line")

if "real" in parts:
    # Joined to recordings of about 100 s, so that turns are cut too. Packets come one after the other, each line says when it was written.
    recordings, x = [], array.array("h")
    rng.shuffle(clips)
    clips = clips[int(next((p[5:] for p in parts if p.startswith("half=")), 0)) :: 2]
    limit = float(next((p[8:] for p in parts if p.startswith("seconds=")), 900))
    for p in clips:
        x += pcm(p) + quiet(0.7)
        if len(x) > 100 * R:
            recordings.append(write(f"real-{len(recordings)}.wav", x))
            x = array.array("h")
        if len(recordings) * 100 >= limit:
            break
    done = [json.loads(v) for v in run(new, ["--json", "--language", "en", *ears, *recordings])[1].splitlines()]
    rows = [json.loads(v) for v in run(new, ["--live", "--json", "--language", "en", *ears, *recordings])[1].splitlines()]
    plain = [json.loads(v) for v in run(new, ["--live", "--json", "--language", "en", *recordings])[1].splitlines()]
    say([{k: v for k, v in x.items() if k != "sounds"} for x in rows] == plain, f"real: {len(recordings)} recordings, {sum(x['seconds'] for x in done):.0f} s, the live texts with and without sounds are {'the same' if [{k: v for k, v in x.items() if k != 'sounds'} for x in rows] == plain else 'DIFFERENT'}")
    touch = lambda a, b: a["kind"] == b["kind"] and a["start"] < b["end"] + 0.5 and b["start"] < a["end"] + 0.5
    for kind in ("laugh", "cough"):
        one = two = both = back = shown = 0
        delays = []
        for f in done:
            a = [s for s in f["sounds"] if s["kind"] == kind]
            mine = [v for v in rows if v["file"] == f["file"]]
            b = [s for s in mine[-1]["sounds"] if s["kind"] == kind]
            one, two, both = one + len(a), two + len(b), both + sum(any(touch(s, t) for t in b) for s in a)
            for s in b:
                first = next((v["at"] for v in mine if "at" in v and any(touch(s, t) for t in v["sounds"])), f["seconds"])
                delays.append(first - s["start"])
            seen = []
            for v in mine[:-1]:
                for s in v["sounds"]:
                    if s["kind"] == kind and not any(touch(s, t) for t in seen):
                        seen.append(s)
            shown += len(seen)
            back += sum(not any(touch(s, t) for t in b) for s in seen)
        delays.sort()
        print(f"real, {kind}: {one} in the finished recordings, {two} live, {both} in both; {shown} shown on the way, {back} of them gone at the end; known "
              + (f"{delays[len(delays) // 2]:.1f} s after its start in the middle, {delays[-1]:.1f} s at most" if delays else "-"))

if "wrong" in parts:
    x = some[0]
    want = run(new, ["--live", "--json", x])[1]
    for layers in ([1], [2, 3], [1, 2, 3, 4, 5, 6], [6], [11], [12], [13], [3, 16], [24]):
        r = made_up(WORK / "layers.safetensors", layers=layers, width=8)
        code, out, err = run(new, ["--live", "--json", "--sounds", r, x])
        rows = [json.loads(v) for v in out.splitlines()]
        for v in rows:
            v.pop("sounds", None)
        same = rows == [json.loads(v) for v in want.splitlines()]
        code2, out2, _ = run(new, ["--live", "--steady", "--sounds", r], b"".join(call(0, [sound[0]])))
        good = (code == 0 and same and code2 == 0) or (code == 1 and not rows and "panicked" not in err and err.strip() and code2 == 1)
        say(bool(good), f"wrong, layers {layers}: exit {code} and {code2}, {'the same texts' if same else 'no text' if not rows else 'OTHER TEXTS'} {err.strip()[-80:] if code else ''}")

if "cost" in parts:
    given = lambda name, usual: int(next((p.split("=")[1] for p in parts if p.startswith(name + "=")), usual))
    rounds, span = given("rounds", 14), given("span", 60)
    big = ears if "--reader" in sys.argv else ["--sounds", made_up(WORK / "big.safetensors", width=96)]
    x = array.array("h")
    for y in sound[::-1]:
        x += y
        if len(x) > span * R:
            break
    f = write("cost.wav", x[: span * R])
    for way in ([], ["--early", "off"])[: given("ways", 2)]:
        kinds = {"old": (old, []), "off": (new, []), "on": (new, big), "old again": (old, [])}
        times = {k: [] for k in kinds}
        for i in range(rounds):
            for k in list(kinds)[:: 1 if i % 2 else -1]:
                before = resource.getrusage(resource.RUSAGE_CHILDREN)
                code, _, err = run(kinds[k][0], ["--live", *way, *kinds[k][1], f])
                after = resource.getrusage(resource.RUSAGE_CHILDREN)
                assert code == 0, err
                times[k].append(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime)
        times = {k: v[2:] for k, v in times.items()}
        base = times["old"]
        print(f"cost, live {' '.join(way) or 'with early words'}, {span} s: old {min(base):.3f} s at best; " + "; ".join(
            f"{k} {100 * (sorted(a / b for a, b in zip(v, base))[len(v) // 2] - 1):+.2f}% in the middle, {100 * (min(v) / min(base) - 1):+.2f}% best against best" for k, v in times.items() if k != "old"))
subprocess.run(["rm", "-rf", str(WORK)], check=False)
print(f"live sounds: {found or 'nothing'} found, after {time.monotonic() - began:.0f} s")
sys.exit(found > 0)
