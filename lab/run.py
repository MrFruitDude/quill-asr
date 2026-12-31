"""Builds several versions of the program on one machine and compares each with the base.

usage: run.py REQUEST_FOLDER BASE_COMMIT DATA_FOLDER WORK_FOLDER OUT_FOLDER

Nothing printed here contains a transcript. Exit code: 0 all passed and nothing differs, 1 a test failed or an output
differs, 2 something could not be built or run.
"""

import hashlib
import json
import math
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

request_dir, base_commit, data, work, out = (Path(a).resolve() if i != 1 else a for i, a in enumerate(sys.argv[1:6]))
repo = Path.cwd()
request = json.loads((request_dir / "request.json").read_text())
steps = request.get("steps", ["tests", "tokens"])
work.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
results = open(out / "results.txt", "w")
linux = platform.system() == "Linux"
start = time.monotonic()
status = 0


def say(line=""):
    print(line, flush=True)
    results.write(line + "\n")
    results.flush()


def fail(code, line):
    global status
    status = max(status, code)
    say("FAILED: " + line)


def left(seconds_of_the_job=1100):
    return seconds_of_the_job - (time.monotonic() - start)


def capture(command, **more):
    return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", **more)


def pinned(command):
    return ["taskset", "-c", "2", *command] if linux else command


def cpu():
    say(f"machine: {platform.system()} {platform.machine()}, {os.cpu_count()} CPUs")
    if linux:
        text = Path("/proc/cpuinfo").read_text()
        flags = set()
        for line in text.splitlines():
            if line.startswith(("flags", "Features")):
                flags = set(line.split(":", 1)[1].split())
                break
        for line in capture(["lscpu"]).stdout.splitlines():
            if line.split(":")[0].strip() in ("Model name", "L1d cache", "L2 cache", "L3 cache", "Thread(s) per core"):
                say("  " + " ".join(line.split()))
        wanted = "avx2 f16c avx512f avx512bw avx512_vnni avx_vnni amx_int8 asimddp asimdhp i8mm sve sve2 bf16".split()
        say("  features: " + " ".join(f for f in wanted if f in flags))
    else:
        say("  " + capture(["sysctl", "-n", "machdep.cpu.brand_string"]).stdout.strip() + " (virtual)")


# ------------------------------------------------------------------------------------------------------------------------
# Versions

versions = request["versions"]
names = [v["name"] for v in versions]
base_name = request.get("base", names[0] if names else "")
builds = {}  # (patch, rustflags) -> folder, or None when it did not build


def compiler_env(flags):
    """RUSTFLAGS only when asked for: once set, even to nothing, it switches off a version's own .cargo/config.toml."""
    env = dict(os.environ)
    env.pop("RUSTFLAGS", None)
    if flags:
        env["RUSTFLAGS"] = flags
    return env


def build(version):
    key = (version.get("patch", ""), version.get("rustflags", ""))
    if key in builds:
        return builds[key]
    builds[key] = None
    folder = work / f"src{len(builds)}"
    folder.mkdir()
    archive = subprocess.run(["git", "archive", base_commit], cwd=repo, stdout=subprocess.PIPE, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(folder)], input=archive, check=True)
    if key[0]:
        done = capture(["git", "apply", "--whitespace=nowarn", str(request_dir / key[0])], cwd=folder)
        if done.returncode:
            fail(2, f"{version['name']}: the patch does not apply\n{done.stdout[-3000:]}")
            return None
    bench = folder / "examples/kernel_bench.rs"
    if bench.exists():
        # More digits for the rates: with one, slow lines move in steps of several percent.
        bench.write_text(bench.read_text().replace("{:>9.1} {:>9.1}", "{:>9.3} {:>9.3}"))
    env = compiler_env(key[1])
    for extra in (["--bin", "quill"], ["--example", "kernel_bench"]):
        done = capture(["cargo", "build", "--release", "--locked", *extra], cwd=folder, env=env)
        if done.returncode:
            fail(2, f"{version['name']}: build {extra[1]} failed\n{done.stdout[-6000:]}")
            if extra[1] == "quill":
                return None
    builds[key] = folder
    return folder


def environment(version):
    return dict(os.environ, **version.get("env", {}))


def program(version):
    return str(version["folder"] / "target/release/quill")


unable = []  # versions that this CPU cannot run


def usable(version):
    """Builds it and says which kernels it uses. False when this CPU cannot run what was asked for."""
    version["folder"] = build(version)
    if version["folder"] is None:
        return False
    bench = version["folder"] / "target/release/examples/kernel_bench"
    if not bench.exists():
        return True
    seen = capture([str(bench), "no such line", "1"], env=environment(version), timeout=120).stdout
    found = re.search(r"^backend (\S+?),", seen, re.M)
    backend = found.group(1) if found else "?"
    wanted = version.get("env", {}).get("QUILL_KERNELS")
    if wanted and wanted != backend:
        say(f"version {version['name']}: skipped, this CPU cannot run the {wanted} kernels")
        unable.append(version["name"])
        return False
    say(f"version {version['name']}: kernels {backend}, patch {version.get('patch') or 'none'}, env {version.get('env', {})}"
        + (f", rustflags {version['rustflags']}" if version.get("rustflags") else ""))
    return True


# ------------------------------------------------------------------------------------------------------------------------
# Unit tests

def tests(ready):
    say("\n== unit tests")
    seen = set()
    for v in ready:
        if v["folder"] in seen:
            continue
        seen.add(v["folder"])
        began = time.monotonic()
        env = compiler_env(v.get("rustflags", ""))
        done = capture(["cargo", "test", "--release", "--locked"], cwd=v["folder"], env=env, timeout=max(left(), 60))
        passed = sum(map(int, re.findall(r"test result: \w+\. (\d+) passed", done.stdout)))
        failed = sum(map(int, re.findall(r"(\d+) failed;", done.stdout)))
        say(f"{v['name']}: {passed} passed, {failed} failed, exit {done.returncode}, {time.monotonic() - began:.0f} s")
        if done.returncode:
            fail(1, f"unit tests of {v['name']}\n{done.stdout[-8000:]}")


def lint(ready):
    say("\n== format and lints")
    subprocess.run(["rustup", "component", "add", "clippy", "rustfmt"], check=False)
    seen = set()
    for v in ready:
        if v["folder"] in seen:
            continue
        seen.add(v["folder"])
        for command in (["cargo", "fmt", "--check"], ["cargo", "clippy", "--locked", "--all-targets"]):
            done = capture(command, cwd=v["folder"], timeout=max(left(), 60))
            warnings = len(re.findall(r"^warning", done.stdout, re.M))
            say(f"{v['name']}: {command[1]} exit {done.returncode}, {warnings} warning lines")
            if done.returncode or warnings:
                fail(1, f"{command[1]} of {v['name']}\n{done.stdout[-4000:]}")


# ------------------------------------------------------------------------------------------------------------------------
# Right answers

def pack(v):
    v["packed"] = work / f"{v['number']}.quill"
    bits = str(request.get("bits", 4))
    done = capture([program(v), "--model", str(data / "model"), "--bits", bits, "--pack", str(v["packed"])],
                   env=environment(v), timeout=max(left(), 60))
    if done.returncode:
        fail(2, f"{v['name']}: packing failed\n{done.stdout[-3000:]}")
        return False
    say(f"{v['name']}: packed file {v['packed'].stat().st_size / 1e6:.1f} MB")
    return True


def transcribe(v, clips, live):
    # Four threads: a result does not depend on the number of them, and it is three times sooner.
    command = [program(v), "--model", str(v["packed"]), "--json", "--threads", str(request.get("threads", 4))]
    command += ["--live"] if live else []
    for clip in clips:
        command += ["--language", clip["lang"], str(data / "clips" / clip["file"])]
    done = subprocess.run(command, env=environment(v), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          errors="replace", timeout=max(left(), 60))
    lines = {}
    for line in done.stdout.splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        lines.setdefault(Path(item.pop("file")).name, []).append(item)
    if done.returncode:
        fail(2, f"{v['name']}: exit {done.returncode}\n{done.stderr[-3000:]}")
    return lines


def flat(item):
    """All tokens of a clip: the program gives one list for every piece of at most 35 s."""
    return [t for piece in item.get("tokens") or [] for t in piece]


def answers(ready, live):
    say("\n== " + ("live calls: early words and final texts" if live else "finished clips: tokens and texts"))
    clips = json.loads((data / "clips.json").read_text())
    if live:
        clips = clips[::3]
    base = None
    for v in ready:
        began = time.monotonic()
        got = transcribe(v, clips, live)
        total = sum(len(flat(i)) for items in got.values() for i in items)
        note = f"{len(got)} of {len(clips)} clips, {total} tokens, " if not live else f"{len(got)} of {len(clips)} clips, "
        if base is None:
            base = got
            say(f"{v['name']} (base): {note}{time.monotonic() - began:.0f} s")
            continue
        differ = [c["file"] for c in clips if got.get(c["file"]) != base.get(c["file"])]
        say(f"{v['name']}: {note}{len(clips) - len(differ)} identical to base, {len(differ)} differ,"
            f" {time.monotonic() - began:.0f} s")
        for file in differ[:15]:
            a, b = base.get(file) or [{}], got.get(file) or [{}]
            x, y = flat(a[-1]), flat(b[-1])
            at = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            say(f"  {file}: {len(x)} against {len(y)} tokens, first difference at {at};"
                f" text {'same' if a[-1].get('text') == b[-1].get('text') else 'differs'}")
        if differ:
            fail(1, f"{v['name']}: output differs from base")


# ------------------------------------------------------------------------------------------------------------------------
# Speed

def quartiles(values):
    if len(values) < 3:
        return min(values), max(values)
    q = statistics.quantiles(values, n=4)
    return q[0], q[2]


def turns(ready, rounds, budget, one):
    """Base, every version, then base again as a control, in an order that rotates. `one(v)` measures once."""
    entries = list(ready) + [dict(ready[0], name="base again")]
    for v in ready:
        one(v)
    samples = [[] for _ in entries]
    began = time.monotonic()
    for round_ in range(rounds):
        if round_ >= 3 and (time.monotonic() - began > budget or left() < 60):
            break
        for i in range(len(entries)):
            k = (i + round_) % len(entries)
            samples[k].append(one(entries[k]))
    return entries, samples


def run_once(v):
    command = [program(v), "--model", str(v["packed"]), "--profile"]
    for clip in ("long25.wav", "mid11.wav"):
        command += ["--language", "en", str(data / "clips" / clip)]
    with tempfile.TemporaryFile("w+") as err:
        child = subprocess.Popen(pinned(command), env=environment(v), stdout=subprocess.DEVNULL, stderr=err)
        _, code, usage = os.wait4(child.pid, 0)
        child.returncode = code
        err.seek(0)
        text = err.read()
    if code:
        raise RuntimeError(f"{v['name']}: the program failed\n{text[-3000:]}")
    parts = {name: float(s) for name, s in re.findall(r"^\s+(\S+)\s+([\d.]+) s", text, re.M)}
    audio = re.search(r"CPU time for ([\d.]+) s of audio", text)
    rss = usage.ru_maxrss / (1e3 if linux else 1e6)
    return {"cpu": usage.ru_utime + usage.ru_stime, "parts": parts, "audio": float(audio.group(1)), "rss": rss}


def speed(ready):
    say("\n== whole program, 4 bits, one thread, 36 s of speech in two clips; ratios are CPU time, below 1 is faster")
    entries, samples = turns(ready, request.get("rounds", 16), 240, run_once)
    base = samples[0]
    n = len(base)
    say(f"rounds: {n}; 'base again' is the same program as base and shows the noise")
    for v, got in zip(entries, samples):
        cpu_best = min(s["cpu"] for s in got)
        parts_best = min(s["parts"]["all"] for s in got)
        line = (f"{v['name']:<14} CPU {cpu_best:6.3f} s best, {statistics.median(s['cpu'] for s in got):6.3f} median;"
                f" {got[0]['audio'] / parts_best:5.1f} times real time without loading;"
                f" peak {min(s['rss'] for s in got):.0f} MB")
        say(line)
        if got is base:
            continue
        for what, pick in (("process", lambda s: s["cpu"]), ("without loading", lambda s: s["parts"]["all"])):
            ratios = [pick(a) / pick(b) for a, b in zip(got, base)]
            low, high = quartiles(ratios)
            say(f"    {what:<16} median of {n} paired ratios {statistics.median(ratios):.4f} (half of them"
                f" {low:.4f} to {high:.4f}), best against best {min(map(pick, got)) / min(map(pick, base)):.4f}")
    say("\nper part: seconds of base (best), then for every other column best against best / median of paired ratios")
    say(f"{'part':<20} {'base s':>7} " + " ".join(f"{v['name'][:19]:>19}" for v in entries[1:]))
    for part in base[0]["parts"]:
        floor = min(s["parts"].get(part, 0) for s in base)
        if floor < 0.01:
            continue
        cells = []
        for got in samples[1:]:
            if any(part not in s["parts"] for s in got):
                cells.append(f"{'-':>19}")
                continue
            best = min(s["parts"][part] for s in got) / floor
            paired = statistics.median(a["parts"][part] / max(b["parts"][part], 1e-9) for a, b in zip(got, base))
            cells.append(f"{best:>9.3f} / {paired:>7.3f}")
        say(f"{part:<20} {floor:7.3f} " + " ".join(cells))


LINE = re.compile(r"^(.{42}) +(\S+) +(\S+) +(\S+) +(\S+) +(\d+)\s*$")


def kernels(ready):
    ready = [v for v in ready if (v["folder"] / "target/release/examples/kernel_bench").exists()]
    if not ready:
        return
    which = request.get("kernel_filter", "Q4")
    ms = str(request.get("kernel_ms", 60))
    say(f"\n== kernels, lines matching '{which}', {ms} ms each; ratios are rates, above 1 is faster")

    def one(v):
        bench = str(v["folder"] / "target/release/examples/kernel_bench")
        done = capture(pinned([bench, which, ms]), env=environment(v), timeout=max(left(), 120))
        if done.returncode:
            raise RuntimeError(f"{v['name']}: kernel_bench failed\n{done.stdout[-3000:]}")
        rates = {}
        for line in done.stdout.splitlines():
            found = LINE.match(line)
            if found:
                rate = float(found.group(4))
                if math.isfinite(rate) and rate > 0:
                    rates[found.group(1).strip()] = rate
        return rates

    entries, samples = turns(ready, request.get("kernel_rounds", 7), 300, one)
    base = samples[0]
    say(f"rounds: {len(base)}; per version: median of paired ratios / best against best")
    say(f"{'line':<42} {'base G/s':>9} " + " ".join(f"{v['name'][:17]:>17}" for v in entries[1:]))
    for name in base[0]:
        top = max(s.get(name, 0) for s in base)
        cells = []
        for got in samples[1:]:
            if any(name not in s for s in got):
                cells.append(f"{'-':>17}")
                continue
            paired = statistics.median(a[name] / b[name] for a, b in zip(got, base))
            cells.append(f"{paired:>8.3f} / {max(s[name] for s in got) / top:>6.3f}")
        say(f"{name:<42} {top:9.2f} " + " ".join(cells))
    for v, got in zip(ready[1:], samples[1:]):
        new = [n for n in got[0] if n not in base[0]]
        if new:
            say(f"lines only {v['name']} has, best G/s:")
            for name in new:
                say(f"  {name:<42} {max(s.get(name, 0) for s in got):9.2f}")


def script(ready):
    if request.get("blood") and "BLOOD" not in os.environ:
        raise RuntimeError("no Blood compiler, the script is not run")
    say("\n== script")
    listing = "".join(f"{v['name']} {v['folder']}\n" for v in ready)
    env = dict(os.environ, LAB_DIRS=listing, LAB_MODEL=str(data / "model"), LAB_CLIPS=str(data / "clips"),
               LAB_OUT=str(out))
    # Into a file, so that what was printed is kept when the script runs out of time. Its whole process group ends then.
    printed = work / "script.txt"
    with open(printed, "w") as to:
        child = subprocess.Popen(["bash", str(request_dir / request["script"])], cwd=work, env=env, stdout=to,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=max(left(), 60))
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            code = "no end, out of time"
    say(printed.read_text(errors="replace")[-60000:])
    if code:
        fail(1, f"the script ended with {code}")


BLOOD = "0.0.26"
BLOOD_ARCHIVES = {
    ("Linux", "x86_64"): ("linux-x86_64", "48d8559540831112ae35d5699db990eec5176566eee8e3ac29505fd34e62c1e6"),
    ("Linux", "aarch64"): ("linux-arm64", "5dfb7513c951b806aa32caf6c2bfedefd07e509571634624f5f27062ad219870"),
    ("Darwin", "arm64"): ("macos-arm64", "d057a989731a975d68da322a5cee546b72dff5a0553ae9a7df0bf3cdbe2bf028"),
}


def blood():
    """The Blood compiler (MIT, github.com/anomalyco/blood) for scripts: `$BLOOD`, and on the PATH."""
    target, digest = BLOOD_ARCHIVES[(platform.system(), platform.machine())]
    folder = work / "blood"
    folder.mkdir()
    name = f"blood-{BLOOD}-{target}.tar.gz"
    for file in ("SHA256SUMS.txt", name):
        url = f"https://github.com/anomalyco/blood/releases/download/v{BLOOD}/{file}"
        subprocess.run(["curl", "-L", "--fail", "--silent", "--show-error", "--retry", "5", "-o", str(folder / file), url],
                       check=True)
    listed = [line.split()[0] for line in (folder / "SHA256SUMS.txt").read_text().splitlines() if line.endswith(name)]
    found = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    if listed != [found] or found != digest:
        raise RuntimeError(f"{name}: sha256 {found}, listed {listed}, expected {digest}")
    unpacked = folder / "unpacked"
    unpacked.mkdir()
    subprocess.run(["tar", "-xzf", str(folder / name), "-C", str(unpacked)], check=True)
    found_in = [p for p in (unpacked / "blood", *sorted(unpacked.glob("*/blood"))) if p.is_file()]
    if not found_in:
        raise RuntimeError(f"no program `blood` in {name}: {sorted(p.name for p in unpacked.iterdir())}")
    program = found_in[0]
    os.environ["BLOOD"] = str(program)
    os.environ["PATH"] = f"{program.parent}{os.pathsep}{os.environ['PATH']}"
    say(f"Blood {BLOOD} ({target}), sha256 checked")


def guarded(step, *args):
    try:
        step(*args)
    except Exception as error:  # one step that breaks must not hide the others
        fail(2, f"{step.__name__}: {type(error).__name__}: {str(error)[-6000:]}")


say(f"base commit {base_commit[:7]}, steps: {', '.join(steps)}")
cpu()
if request.get("blood"):
    guarded(blood)
ready = []
if not request.get("build", True):
    guarded(script, [])
    versions = []
for number, v in enumerate(versions):
    v["number"] = number
    try:
        if usable(v):
            ready.append(v)
    except Exception as error:
        fail(2, f"{v['name']}: {str(error)[-3000:]}")
ready.sort(key=lambda v: v["name"] != base_name)
if not request.get("build", True):
    pass
elif base_name in unable or (unable and len(unable) == len(versions) - 1):
    say("this CPU can run none of the versions asked for: nothing to compare, stopping here")
elif not ready or ready[0]["name"] != base_name:
    fail(2, "the base is not there, nothing to compare with")
else:
    say(f"built in {time.monotonic() - start:.0f} s")
    if "tests" in steps:
        guarded(tests, ready)
    if "lint" in steps:
        guarded(lint, ready)
    if {"tokens", "live", "speed"} & set(steps) or request.get("script"):
        say("")
        ready_packed = [v for v in ready if pack(v)]
        if ready_packed and ready_packed[0]["name"] == base_name:
            if "tokens" in steps:
                guarded(answers, ready_packed, False)
            if "live" in steps:
                guarded(answers, ready_packed, True)
            if "speed" in steps:
                guarded(speed, ready_packed)
    if "kernels" in steps:
        guarded(kernels, ready)
    if request.get("script"):
        guarded(script, ready)

say(f"\nexit {status} after {time.monotonic() - start:.0f} s")
(out / "status").write_text(f"{status}\n")
sys.exit(status)
