"""Speed of one program with several settings, in turns: variants.py PROGRAM MODEL SECONDS CLIP[,CLIP] "NAME: X=1 Y=2" ...

One thread on one CPU. The first setting is the base, and it runs once more at the end of every round to show the noise. Prints medians of
paired ratios of CPU time, below 1 is faster, in all and for the feed-forward steps."""
import os
import re
import statistics
import subprocess
import sys
import time

program, model, budget, clips, *settings = sys.argv[1:]
settings = [(name, dict(x.split("=", 1) for x in rest.split())) for name, _, rest in (s.partition(":") for s in settings)]
settings.append((settings[0][0] + " again", settings[0][1]))
command = ["taskset", "-c", "2", program, "--model", model, "--profile", "--language", "en", *clips.split(",")]
if sys.platform == "darwin":
    command = command[3:]


def once(env):
    done = subprocess.run(command, env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if done.returncode:
        sys.exit(done.stderr[-2000:])
    parts = {n: float(s) for n, s in re.findall(r"^\s+(\S+)\s+([\d.]+) s", done.stderr, re.M)}
    return parts, done.stdout, float(re.search(r"CPU time for ([\d.]+) s", done.stderr)[1])


_, text, seconds = once(settings[0][1])
samples, began, n = [[] for _ in settings], time.monotonic(), 0
while n < 3 or time.monotonic() - began < float(budget):
    for i in range(len(settings)):
        k = (i + n) % len(settings)
        parts, got, _ = once(settings[k][1])
        samples[k].append(parts)
        if got != text:
            print(f"{settings[k][0]}: ANOTHER TEXT")
    n += 1
print(f"{n} rounds, {seconds:.1f} s of sound")
for (name, _), got in zip(settings, samples):
    line = f"{name:<18} {seconds / statistics.median(p['all'] for p in got):6.2f} times real time (median)"
    for part in ("all", "FeedForward", "AttentionIn", "Convolution"):
        line += f"  {part} {statistics.median(a[part] / b[part] for a, b in zip(got, samples[0])):.3f}"
    print(line)
print("parts of the base, median s: " + ", ".join(f"{p} {statistics.median(s[p] for s in samples[0]):.3f}" for p in samples[0][0]), flush=True)
