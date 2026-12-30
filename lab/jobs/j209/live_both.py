"""Live calls and limits with both model sizes: the changed program against the public one. Counts only, never a text.

usage: live_both.py OLD NEW CLIPS_FOLDER CLIPS.json SMALL.quill LARGE.quill
1. Every line of live calls, early words too, and the tokens of finished clips have to be the same.
2. --live with --memory has to end with a message, before anything is written, with clips and as a server.
3. The least --memory for each size: what the message names has to run under a hard limit of that size, and one less has to be refused.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

old, new, folder, listing, small, large = sys.argv[1:]
clips = json.loads(Path(listing).read_text())
# The longest recordings need most memory, so they are always among them.
clips.sort(key=lambda c: os.path.getsize(f"{folder}/{c['file']}"))
some_of = lambda step: clips[:-2:step] + clips[-2:]
sizes = {"small": (small, some_of(6)), "large": (large, some_of(9))}
found = 0


def run(program, model, options, some=(), limit=0):
    command = [program, "--model", model, *options]
    for clip in some:
        command += ["--language", clip["lang"], f"{folder}/{clip['file']}"]
    if limit:
        with open(model, "rb") as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        command = ["sudo", "systemd-run", "--scope", "-q", f"--uid={os.getuid()}", "-p", f"MemoryMax={limit}M", "-p", "MemorySwapMax=0", "--", *command]
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


def say(good, text):
    global found
    found += not good
    print(f"{'' if good else 'FOUND '}{text}", flush=True)


for size, (model, some) in sizes.items():
    for what, options in (("live, with early words", ["--live", "--json"]), ("live, final texts only", ["--live", "--json", "--early", "off"]), ("finished", ["--json", "--threads", "4"])):
        began = time.monotonic()
        a, b = (run(p, model, options, some) for p in (old, new))
        same = a.returncode == b.returncode == 0 and a.stdout == b.stdout
        say(same and a.stdout.count("\n") >= len(some), f"{size}, {what}: {len(some)} clips, {b.stdout.count(chr(10))} lines, {'all the same' if same else 'NOT the same'}, exit {a.returncode} and {b.returncode}, {time.monotonic() - began:.0f} s")
    for what, part in (("with clips", some[:2]), ("as a server", [])):
        r = run(new, model, ["--live", "--memory", "100"], part)
        say(r.returncode == 1 and not r.stdout and "--memory" in r.stderr, f"{size}, --live --memory 100 {what}: exit {r.returncode}, {len(r.stdout)} characters written, said: {r.stderr.strip()[-160:]}")
    want = run(old, model, ["--json"], some)
    tokens = lambda r: [json.loads(x).get("tokens") for x in r.stdout.splitlines()]
    for threads in (1, 4):
        r = run(new, model, ["--memory", "1", "--threads", str(threads)], some[:1])
        numbers = re.findall(r"at least (\d+)", r.stderr)
        say(r.returncode == 1 and bool(numbers), f"{size}, --memory 1 --threads {threads}: exit {r.returncode}, said: {r.stderr.strip()[-160:]}")
        if not numbers:
            continue
        least = int(numbers[-1])
        r = run(new, model, ["--memory", str(least - 1), "--threads", str(threads)], some[:1])
        say(r.returncode == 1, f"{size}, --memory {least - 1} --threads {threads}: exit {r.returncode}")
        for limit in (least,):
            began = time.monotonic()
            r = run(new, model, ["--json", "--memory", str(limit), "--threads", str(threads)], some, limit)
            good = r.returncode == 0 and tokens(r) == tokens(want)
            say(good, f"{size}, --memory {limit} --threads {threads}, hard limit {limit}: exit {r.returncode}, {'the same tokens' if good else 'NOT the same'} for {len(some)} clips, {time.monotonic() - began:.0f} s {r.stderr.strip()[-120:]}")
print(f"both sizes: {found or 'nothing'} found")
sys.exit(found > 0)
