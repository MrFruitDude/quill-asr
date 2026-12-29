"""Does the generated program write what the Rust program writes, and how fast is each?

    same.py PROGRAM PACKED.quill QUILL LIST.json FOLDER [rounds [CLIP.wav ...]]

LIST.json: [{"file": "a.wav", "lang": "en", "clean": false}, ...], with "auto" for a language that is not given. Every clip must give the same tokens and
the same text. Then both programs take turns on the CLIPs, one thread each, the Rust program twice per round to show the noise.
"""

import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

if len(sys.argv) < 6:
    sys.exit(__doc__)
program, packed, quill, listing, folder = sys.argv[1:6]
rounds, timed = int(sys.argv[6]) if len(sys.argv) > 6 else 0, sys.argv[7:]
clips = json.loads(Path(listing).read_text())

command = [quill, "--model", packed, "--json"]
for q in clips:
    command += ["--language", q["lang"], "--clean" if q.get("clean") else "--verbatim", f"{folder}/{q['file']}"]
done = subprocess.run(command, capture_output=True, text=True)
want = [json.loads(line) for line in done.stdout.splitlines()]
if len(want) != len(clips):
    sys.exit(f"the Rust program gave {len(want)} texts for {len(clips)} clips: {done.stderr[-2000:]}")
same_tokens = same_text = count = 0
for q, w in zip(clips, want):
    options = [q["lang"], "tokens"] + (["clean"] if q.get("clean") else [])
    with open(f"{folder}/{q['file']}", "rb") as sound:
        done = subprocess.run([program, packed, *options], stdin=sound, capture_output=True)
    lines = done.stdout.decode(errors="replace").split("\n")
    tokens, text = [list(map(int, line.split())) for line in lines[:-2]], lines[-2] if len(lines) > 1 else None
    count += sum(map(len, w["tokens"]))
    same_tokens += tokens == w["tokens"]
    same_text += text == w["text"]
    if tokens != w["tokens"] or text != w["text"]:
        a, b = sum(tokens, []), sum(w["tokens"], [])
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        print(f"  {q['file']}: exit {done.returncode}, {len(a)} tokens against {len(b)}, first difference at {at}, text {'same' if text == w['text'] else 'differs'} {done.stderr.decode()[:200]}", flush=True)
print(f"{len(clips)} clips, {count} tokens: {same_tokens} with the same tokens, {same_text} with the same text", flush=True)


def once(command, sound):
    """CPU seconds and peak memory in MB of one run."""
    if shutil.which("taskset"):
        command = ["taskset", "-c", "2", *command]
    with open(sound, "rb") as f, tempfile.TemporaryFile() as nothing:
        child = subprocess.Popen(command, stdin=f, stdout=nothing)
        _, code, usage = os.wait4(child.pid, 0)
        child.returncode = code
    if code:
        sys.exit(f"{command} ended with {code}")
    return usage.ru_utime + usage.ru_stime, usage.ru_maxrss / 1000


for sound in timed if rounds else []:
    seconds = (os.path.getsize(sound) - 44) / 32000
    rust, own = [quill, "--model", packed, "--language", "en", sound], [program, packed, "en"]
    runs = {"Rust": rust, "generated": own, "Rust again": rust}
    got = {name: [] for name in runs}
    for r in range(rounds + 1):
        for name in sorted(runs, key=lambda n: (list(runs).index(n) + r) % 3):
            result = once(runs[name], sound)
            if r:
                got[name].append(result)
    print(f"{Path(sound).name}, {seconds:.1f} s of sound, {rounds} rounds, whole process")
    for name, all_ in got.items():
        cpu = [a for a, _ in all_]
        ratio = statistics.median(a / b for (a, _), (b, _) in zip(all_, got["Rust"]))
        print(f"  {name:<12} {min(cpu):.3f} s best, {statistics.median(cpu):.3f} median, {seconds / statistics.median(cpu):5.1f} x real time, {ratio:.3f} of Rust, peak {min(m for _, m in all_):.0f} MB", flush=True)
sys.exit(not same_tokens == same_text == len(clips))
