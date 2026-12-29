"""turns.py PACKED CLIP ROUNDS [NAME=]PROGRAM ... : CPU time of whole runs, all programs in turns. The first one is what the others are compared with."""
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

packed, clip, rounds, *programs = sys.argv[1:]
runs = {}
for p in programs:
    name, _, path = p.rpartition("=")
    path = Path(path)
    rust = path.name == "quill"
    name = name or (path.parents[2].name if rust else path.name)
    runs[name] = [str(path), "--model", packed, "--language", "en", clip] if rust else [str(path), packed, "en"]
got, said, names = {n: [] for n in runs}, {}, list(runs)
for r in range(int(rounds) + 1):
    for k in range(len(names)):
        name = names[(k + r) % len(names)]
        with open(clip, "rb") as f, tempfile.TemporaryFile() as out:
            child = subprocess.Popen(["taskset", "-c", "2", *runs[name]], stdin=f, stdout=out)
            _, code, usage = os.wait4(child.pid, 0)
            child.returncode = code
            assert code == 0, (name, code)
            out.seek(0)
            said[name] = out.read()
        if r:
            got[name].append((usage.ru_utime + usage.ru_stime, usage.ru_utime, usage.ru_maxrss / 1000))
seconds = (os.path.getsize(clip) - 44) / 32000
print(f"{Path(clip).name}, {seconds:.1f} s of sound, {rounds} rounds, whole process, CPU s best / median / of it in the program itself / median of paired ratios / peak MB")
first = names[0]
for n in names:
    cpu = [a for a, _, _ in got[n]]
    ratio = statistics.median(a[0] / b[0] for a, b in zip(got[n], got[first]))
    print(f"  {n:<16} {min(cpu):.3f} {statistics.median(cpu):.3f} {statistics.median(u for _, u, _ in got[n]):.3f}  {ratio:.3f}  {min(m for *_, m in got[n]):.0f}  text {'same' if said[n] == said[first] else 'DIFFERS'}")
