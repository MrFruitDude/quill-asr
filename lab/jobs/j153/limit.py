"""What a hard memory limit costs: runs a program in a control group of its own, without swap, and prints CPU, wall time and disk reads.

usage: systemd-run --user --scope -q -p Delegate=yes python3 -I limit.py CACHE LIMITS CLIPS ROUNDS NAME=PROGRAM=MODEL[=options] ...

CACHE   cold: the weights, the program and the clips leave the system's cache before every run, so every page is counted
        warm: they are in the cache already, and belong to somebody else
LIMITS  MB of 2^20 bytes, separated by commas; 0 = no limit. {limit} in the options becomes the limit
CLIPS   recordings, separated by commas
Texts are compared with the first run of a clip and never printed.
"""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

cache, limits, clips, rounds, *builds = sys.argv[1:]
limits, clips, rounds = [int(x) for x in limits.split(",")], clips.split(","), int(rounds)
builds = [(b.split("=", 3) + [""])[:4] for b in builds]
HERE = Path("/sys/fs/cgroup" + Path("/proc/self/cgroup").read_text().strip().split("::")[1])
(HERE / "main").mkdir(exist_ok=True)
(HERE / "main/cgroup.procs").write_text(str(os.getpid()))
(HERE / "cgroup.subtree_control").write_text("+memory")
SLOWEST = 90


def drop(path):
    with open(path, "rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def load(path):
    with open(path, "rb") as f:
        while f.read(1 << 22):
            pass


def cached(path):
    if not shutil.which("fincore"):
        return -1
    out = subprocess.run(["fincore", "-bnro", "RES", path], capture_output=True, text=True).stdout
    return int(out.split()[0]) if out.split() else -1


def join(group):
    (group / "cgroup.procs").write_text("0")
    # Started by root: run the program as somebody who does not own the weights.
    if "LIMIT_UID" in os.environ:
        os.setgroups([])
        os.setgid(int(os.environ["LIMIT_UID"]))
        os.setuid(int(os.environ["LIMIT_UID"]))


def run(build, limit, clip, number):
    name, program, model, options = build
    # NAME@64 has a limit of its own.
    limit = int(name.split("@")[1]) if "@" in name else limit
    options = options.replace("{limit}", str(limit)).replace("{limit+1}", str(limit + 1)).replace("{limit+2}", str(limit + 2)).split()
    settings = dict(o.split("=", 1) for o in options if o[0].isupper())
    options = [o for o in options if not o[0].isupper()]
    for path in (model, program, clip):
        (drop if cache == "cold" else load)(path)
    before = cached(model)
    group = HERE / f"run-{number}"
    group.mkdir()
    (group / "memory.max").write_text(str(limit << 20) if limit else "max")
    (group / "memory.swap.max").write_text("0")
    command = [program, "--model", model, "--language", "en", "--json", *options, clip]
    out = open("/dev/shm/floor-out.txt", "w+")
    began = time.monotonic()
    child = subprocess.Popen(command, stdout=out, stderr=subprocess.DEVNULL, env={**os.environ, **settings},
                             preexec_fn=lambda: join(group))
    late, most = False, {"anon": 0, "kernel": 0, "file": 0}
    looked = 0
    while True:
        pid, code, use = os.wait4(child.pid, os.WNOHANG)
        if pid:
            break
        if time.monotonic() - began > SLOWEST:
            child.kill()
            late = True
        if time.monotonic() - looked > 0.02:
            looked = time.monotonic()
            now = dict(line.split() for line in (group / "memory.stat").read_text().splitlines())
            most = {k: max(v, int(now.get(k, 0))) for k, v in most.items()}
        time.sleep(0.002)
    wall = time.monotonic() - began
    child.returncode = code
    stat = dict(line.split() for line in (group / "memory.stat").read_text().splitlines())
    peak = int((group / "memory.peak").read_text())
    events = dict(line.split() for line in (group / "memory.events").read_text().splitlines())
    group.rmdir()
    out.seek(0)
    text = out.read()
    tokens = json.loads(text)["tokens"] if code == 0 and text else None
    return {"build": name, "limit": limit, "clip": Path(clip).stem, "cache": cache, "wall": wall, "cpu": use.ru_utime + use.ru_stime, "sys": use.ru_stime,
            "read": use.ru_inblock * 512 / 1e6, "peak": peak / (1 << 20), "refault": int(stat.get("workingset_refault_file", 0)),
            "major": use.ru_majflt, "anon": most["anon"] / (1 << 20), "kernel": most["kernel"] / (1 << 20), "code": "late" if late else code, "oom": int(events["oom_kill"]), "tokens": tokens, "before": before / 1e6}


print(f"{cache}, load {os.getloadavg()[0]:.1f}; limits in MiB, peak = highest charge in MiB, best CPU of {rounds}")
print(f"{'build':<16} {'clip':<6} {'limit':>5} {'CPU s':>7} {'sys s':>6} {'wall s':>7} {'read MB':>8} {'peak':>6} {'anon':>5} {'kern':>5} {'refaults':>8}  tokens")
begin, first, number, log = {}, {}, 0, open(Path(__file__).with_name("runs.jsonl"), "a")
for clip in clips:
    for limit in limits:
        got = {b[0]: [] for b in builds}
        for i in range(rounds):
            for b in builds:
                number += 1
                r = run(b, limit, clip, number)
                begin.setdefault((clip, i), r["cpu"])
                r["ratio"] = r["cpu"] / begin[clip, i]
                same = r["tokens"] is not None and first.setdefault(clip, r["tokens"]) == r["tokens"]
                r["same"] = same
                log.write(json.dumps({k: v for k, v in r.items() if k != "tokens"} | {"at": time.time(), "options": b[3]}) + "\n")
                log.flush()
                got[b[0]].append(r)
                if r["code"] != 0:
                    break
        for name, runs in got.items():
            if not runs:
                continue
            r = min(runs, key=lambda r: r["cpu"])
            bad = [x for x in runs if x["code"] != 0]
            state = f"stopped ({bad[0]['code']}, oom {bad[0]['oom']})" if bad else "same" if all(x["same"] for x in runs) else "DIFFERENT"
            wall = sorted(x["wall"] for x in runs)[len(runs) // 2]
            print(f"{name:<16} {r['clip']:<6} {r['limit']:>5} {r['cpu']:>7.3f} {r['sys']:>6.3f} {wall:>7.2f} {r['read']:>8.0f} {max(x['peak'] for x in runs):>6.1f} {r['anon']:>5.1f} {r['kernel']:>5.1f} {r['refault']:>8}  {state}; paired with the first {sorted(x['ratio'] for x in runs)[len(runs) // 2]:.3f}", flush=True)
