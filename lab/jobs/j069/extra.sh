# CPU time of live calls with early words, the version before and the changed one in turns. No transcript is printed.
cat > live.py <<'LIVE_PY'
import json
import os
import struct
import subprocess
import wave
from pathlib import Path

folders = dict(line.split(" ", 1) for line in os.environ["LAB_DIRS"].splitlines() if line)
sound = Path(os.environ["LAB_CLIPS"])


def pcm(name):
    with wave.open(str(sound / name)) as w:
        return w.readframes(w.getnframes())


parts = [pcm("mid11.wav"), pcm("long25.wav"), pcm("long40.wav")]


def packets(call):
    for turn in range(3):
        data = parts[(call + turn) % 3] + bytes(32000)
        for at in range(0, len(data), 3200):
            piece = data[at:at + 3200]
            yield struct.pack("<III", call, 0, len(piece)) + piece
        yield struct.pack("<III", call, 1, 0)
    yield struct.pack("<III", call, 2, 0)


def stream(calls):
    rows = [list(packets(c)) for c in range(calls)]
    return b"".join(r[i] for i in range(max(map(len, rows))) for r in rows if i < len(r))


def run(version, data):
    """--steady does all work that is due after every packet, so every run does the same work however fast the packets come."""
    command = [folders[version] + "/target/release/quill", "--model", "packed.quill", "--language", "en", "--live", "--steady"]
    before = os.times()
    out = subprocess.run(["taskset", "-c", "2", *command], input=data, stdout=subprocess.PIPE, check=True).stdout
    after = os.times()
    user, system = after.children_user - before.children_user, after.children_system - before.children_system
    return user + system, system, out


subprocess.run([folders["v2"] + "/target/release/quill", "--model", os.environ["LAB_MODEL"], "--bits", "4", "--pack", "packed.quill"], check=True)
bad = 0
for calls, rounds in ((1, 7), (4, 2)):
    data = stream(calls)
    names = ["before", "changed", "before again"]
    versions = {"before": "v1", "changed": "v2", "before again": "v1"}
    want = run("v1", data)[2]
    got = {n: [] for n in names}
    for i in range(rounds):
        for n in names[i % 3:] + names[:i % 3]:
            cpu, system, out = run(versions[n], data)
            got[n].append((cpu, system))
            bad += out != want
    print(f"{calls} calls of {sum(map(len, parts)) / 32000 + 3:.0f} s, {rounds} rounds, {want.count(b'partial')} early texts, all events the same: {'yes' if not bad else 'NO'}")
    for n in names:
        ratios = sorted(a[0] / b[0] for a, b in zip(got[n], got["before"]))
        half = len(ratios) // 2
        middle = (ratios[half] + ratios[-1 - half]) / 2
        print(f"  {n:<13} CPU best {min(x[0] for x in got[n]):7.3f} s, of it in the system {min(x[1] for x in got[n]):5.3f} s,"
              f" median of paired ratios {middle:.4f} ({ratios[0]:.4f} to {ratios[-1]:.4f})", flush=True)
raise SystemExit(bool(bad))
LIVE_PY
python3 -I live.py
bad=$?
cat > memory.py <<'MEMORY_PY'
"""Memory of one or more builds of the program: finished clips, live calls, start-up, and a hard limit.

usage: memory.py WHAT SOURCE.wav FOLDER NAME=PROGRAM=MODEL[=options] ...

WHAT is a comma-separated list of: clips, long, detail, start, live, limit, pages, turns. clips:1/25 takes only these lengths, live:1/4
only these numbers of calls.
SOURCE is any recording of 25 s or more, 16 kHz, mono, 16 bits. FOLDER gets the clips that are cut from it. All numbers in MB (10^6).
No transcript is ever printed, only whether it is the same as that of the first build.
"""
import json
import mmap
import os
import platform
import re
import struct
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

LINUX = platform.system() == "Linux"
what, source, folder, *builds = sys.argv[1:]
what, folder = dict((w.split(":") + [""])[:2] for w in what.split(",")), Path(folder)
folder.mkdir(parents=True, exist_ok=True)
builds = [(b.split("=", 3) + [""])[:4] for b in builds]
with wave.open(source) as w:
    assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
    SOUND = w.readframes(w.getnframes())


def sound(seconds, start=0):
    """That many seconds, from the source again and again."""
    size, start = int(seconds * 16000) * 2, int(start * 16000) * 2 % len(SOUND)
    return (SOUND * (2 + (start + size) // len(SOUND)))[start:start + size]


def clip(seconds):
    path = folder / f"clip-{seconds}.wav"
    if not path.exists():
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(sound(seconds))
    return str(path)


KEYS = ("RssAnon", "RssShmem", "RssFile", "VmHWM", "VmPTE")


def status(pid):
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    got = {k: int(m[1]) * 1024 for k in KEYS if (m := re.search(rf"^{k}:\s+(\d+)", text, re.M))}
    return got if len(got) == len(KEYS) else None


def maps(pid):
    """Resident bytes by mapping."""
    out, name = {}, ""
    try:
        text = Path(f"/proc/{pid}/smaps").read_text()
    except OSError:
        return None
    for line in text.splitlines():
        head = re.match(r"^[0-9a-f]+-[0-9a-f]+ (\S+) \S+ \S+ (\d+)\s*(.*)$", line)
        if head:
            name = Path(head[3]).name if head[2] != "0" else head[3] or "anonymous"
            continue
        m = re.match(r"^(Rss|Private_Dirty|AnonHugePages|FilePmdMapped|Size):\s+(\d+)", line)
        if m:
            row = out.setdefault(name, {})
            row[m[1]] = row.get(m[1], 0) + int(m[2]) * 1024
    return out


class Watch(threading.Thread):
    """Follows a process. Peaks of single values, and all mappings close to the highest total."""

    def __init__(self, pid, detail=False):
        super().__init__(daemon=True)
        self.pid, self.detail, self.end, self.peak, self.maps, self.last, self.top = pid, detail, False, {}, None, {}, 0
        self.start()

    def run(self):
        while not self.end:
            got = status(self.pid)
            if got is None:
                return
            self.last = got
            got["private"] = got["RssAnon"] + got["RssShmem"]
            total = got["private"] + got["RssFile"]
            for k, v in got.items():
                self.peak[k] = max(self.peak.get(k, 0), v)
            if self.detail and total > 1.003 * self.top:
                self.top, self.maps = total, maps(self.pid) or self.maps
            time.sleep(0.001)


def run(command, detail=False):
    if not LINUX:
        done = subprocess.run(["/usr/bin/time", "-l", *command], capture_output=True, text=True)
        number = lambda pattern: float(re.search(pattern, done.stderr)[1])
        return {"code": done.returncode, "out": done.stdout, "all": number(r"(\d+)\s+maximum resident"),
                "private": number(r"(\d+)\s+peak memory footprint"), "cpu": number(r"([\d.]+) user") + number(r"([\d.]+) sys"),
                "sys": number(r"([\d.]+) sys"), "minor": int(number(r"(\d+)\s+page reclaims")), "major": int(number(r"(\d+)\s+page faults")),
                "wall": number(r"([\d.]+) real"), "tables": 0}
    began = time.monotonic()
    with open(folder / "out.txt", "w+") as out:
        child = subprocess.Popen(command, stdout=out, stderr=subprocess.DEVNULL)
        watch = Watch(child.pid, detail)
        _, code, use = os.wait4(child.pid, 0)
        child.returncode = code
        watch.end = True
        watch.join()
        out.seek(0)
        text = out.read()
    peak = watch.peak
    return {"code": code, "out": text, "all": max(use.ru_maxrss * 1024, peak.get("VmHWM", 0)), "private": peak.get("private", 0),
            "cpu": use.ru_utime + use.ru_stime, "sys": use.ru_stime, "minor": use.ru_minflt, "major": use.ru_majflt,
            "wall": time.monotonic() - began, "tables": peak.get("VmPTE", 0), "maps": watch.maps}


def command(build, *clips):
    _, program, model, options = build
    settings = [o for o in options.split() if re.match(r"[A-Z_]+=", o)]
    options = [o for o in options.split() if o not in settings]
    return [*(["env", *settings] if settings else []), program, "--model", model, "--language", "en", *options, *clips]


MB = 1e6
# Also those of earlier calls with the same folder.
seen = folder / "texts.json"
texts = json.loads(seen.read_text()) if seen.exists() else {}


def compare(key, text):
    same = texts.setdefault(str(key), text) == text
    seen.write_text(json.dumps(texts))
    return "same" if same else "DIFFERS"


def row(build, seconds, times=1, detail=False):
    """The best CPU time and the highest memory of several runs."""
    runs = [run(command(build, clip(seconds)), detail) for _ in range(times)]
    r = min(runs, key=lambda r: r["cpu"])
    r["all"], r["private"] = max(x["all"] for x in runs), max(x["private"] for x in runs)
    same = compare(seconds, r["out"])
    if any(x["code"] for x in runs):
        same = f"exit {r['code']}"
    print(f"{build[0]:<22} {seconds:>6} {r['all'] / MB:>7.1f} {r['private'] / MB:>8.1f} {(r['all'] - r['private']) / MB:>8.1f}"
          f" {r['tables'] / MB:>7.2f} {r['cpu']:>8.3f} {r['sys']:>7.3f} {r['minor']:>8} {r['major']:>6}  {same}", flush=True)
    return r


def heading():
    print(f"{'build':<22} {'clip s':>6} {'all':>7} {'private':>8} {'mapped':>8} {'tables':>7} {'CPU s':>8} {'sys s':>7} {'faults':>8} {'disk':>6}  text")


def live(build, calls, speed, seconds):
    """Calls at `speed` times the speed of speech: turns of 12, 25 and 20 s with a second of quiet, each call at another place."""
    child = subprocess.Popen(command(build, "--live"), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    ready = json.loads(child.stdout.readline())
    assert ready == {"ready": True}
    finals = []

    def listen():
        for line in child.stdout:
            event = json.loads(line)
            if event["kind"] == "final":
                finals.append((event["call"], event["turn"], event["text"]))

    reader = threading.Thread(target=listen, daemon=True)
    reader.start()
    watch = Watch(child.pid)
    packets = []
    for call in range(calls):
        parts, at = [], 7.3 * call
        for turn in (12, 25, 20):
            data = sound(turn, at) + bytes(32000)
            parts += [(0, data[i:i + 3200]) for i in range(0, len(data), 3200)] + [(1, b"")]
            at += turn
        packets.append(parts)
    began, turns = time.monotonic(), 0
    for i in range(int(seconds * 10)):
        for call, parts in enumerate(packets):
            if i < len(parts):
                kind, data = parts[i]
                turns += kind == 1
                child.stdin.write(struct.pack("<III", call, kind, len(data)) + data)
        child.stdin.flush()
        time.sleep(max(0, began + (i + 1) / 10 / speed - time.monotonic()))
    # Until every turn that ended has its text, with all calls still open.
    limit = time.monotonic() + 30
    while len(finals) < turns and time.monotonic() < limit:
        time.sleep(0.05)
    time.sleep(0.3)
    waiting = dict(watch.last)
    child.stdin.close()
    _, code, use = os.wait4(child.pid, 0)
    child.returncode = code
    watch.end = True
    reader.join(5)
    return {"private": watch.peak["private"], "waiting": waiting["private"], "cpu": use.ru_utime + use.ru_stime, "finals": sorted(finals),
            "code": code, "turns": turns}


def drop(path):
    """Takes a file out of the system's cache, as far as nobody else has it mapped."""
    with open(path, "rb") as f:
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


print(f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, page size {os.sysconf('SC_PAGE_SIZE')}, load {os.getloadavg()[0]:.1f}")
if LINUX:
    print("2 MB pages for private memory:", Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text().strip())

if "clips" in what:
    print("\n== finished clips")
    heading()
    for seconds in map(int, (what["clips"] or "1/11/25/35/310").split("/")):
        for build in builds:
            row(build, seconds, 1 if seconds > 100 else 3)

if "long" in what:
    print("\n== a longer recording: does memory grow with length?")
    heading()
    for build in builds:
        row(build, 900)

if "detail" in what and LINUX:
    for build in builds:
        r = row(build, 25, 1, True)
        print(f"\n== {build[0]}: resident memory by mapping at the peak of a 25 s clip, in kB")
        for name, m in sorted((r["maps"] or {}).items(), key=lambda x: -x[1].get("Rss", 0))[:12]:
            print(f"  {name[:28]:<28} resident {m.get('Rss', 0) // 1000:>8}  of {m.get('Size', 0) // 1000:>8}, written {m.get('Private_Dirty', 0) // 1000:>7},"
                  f" in 2 MB pages {(m.get('AnonHugePages', 0) + m.get('FilePmdMapped', 0)) // 1000:>7}")

if "start" in what:
    print("\n== start-up: a clip of 10 ms, 40 runs in turns, medians")
    got = {b[0]: [] for b in builds}
    for _ in range(40):
        for b in builds:
            got[b[0]].append(run(command(b, clip(0.01))))
    for name, runs in got.items():
        middle = lambda key: sorted(r[key] for r in runs)[len(runs) // 2]
        print(f"{name:<22} wall {middle('wall') * 1e3:5.1f} ms (with 1 ms of watching), CPU {middle('cpu') * 1e3:5.1f} ms, faults {middle('minor')},"
              f" private {middle('private') / MB:.2f}, all {middle('all') / MB:.2f}")

if "live" in what:
    print("\n== live calls, early words every 1.92 s, turns of 12, 25 and 20 s, at the speed of speech times 4 / number of calls")
    want = {}
    for build in builds:
        peaks = {}
        for calls in map(int, (what["live"] or "1/2/4").split("/")):
            r = live(build, calls, 4 / calls, 61)
            peaks[calls] = r["private"]
            # The moment at which a pause is noticed decides how much of it a text covers, so texts can differ between runs of one build.
            same = all(want.setdefault((c, t), x) == x for c, t, x in r["finals"])
            print(f"{build[0]:<22} {calls} calls: private at the peak {r['private'] / MB:6.1f}, after the last turn {r['waiting'] / MB:6.1f}, CPU {r['cpu']:6.2f} s,"
                  f" {len(r['finals'])} of {r['turns']} final texts, {'as in the first run' if same else 'not all as in the first run'}, exit {r['code']}", flush=True)
        print(f"{build[0]:<22} per further call: {(peaks[max(peaks)] - peaks[1]) / (max(peaks) - 1) / MB:.1f}")

if "limit" in what and LINUX:
    print("\n== a hard limit for the program and its share of the system's cache, no swap; four clips of 25 s, the file not in the cache")
    print(f"{'build':<22} {'limit':>6} {'wall s':>8} {'CPU s':>8} {'from disk':>10}  result")
    for limit in (400, 200, 120, 90, 70, 50):
        for build in builds:
            drop(build[2])
            scope = ["sudo", "systemd-run", "--quiet", "--scope", "-p", f"MemoryMax={limit}M", "-p", "MemorySwapMax=0", "--"]
            stats = folder / "stats.json"
            inner = ("import json,resource,subprocess,sys,time;t=time.monotonic();"
                     "r=subprocess.run(sys.argv[2:],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL);u=resource.getrusage(resource.RUSAGE_CHILDREN);"
                     "json.dump([time.monotonic()-t,u.ru_utime+u.ru_stime,u.ru_inblock*512,r.returncode,r.stdout.decode()],open(sys.argv[1],'w'))")
            stats.unlink(missing_ok=True)
            subprocess.run([*scope, "timeout", "60", sys.executable, "-c", inner, str(stats), *command(build, *[clip(25)] * 4)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not stats.exists():
                print(f"{build[0]:<22} {limit:>6} {'-':>8} {'-':>8} {'-':>10}  more than 60 s, or stopped by the system")
                continue
            wall, cpu, read, code, text = json.loads(stats.read_text())
            same = compare("four", text)
            print(f"{build[0]:<22} {limit:>6} {wall:>8.2f} {cpu:>8.2f} {read / MB:>10.0f}  {same if code == 0 else f'exit {code}'}", flush=True)

if "pages" in what and LINUX:
    print("\n== can the file be mapped with 2 MB pages? Read once in order, not in the cache before")
    path = builds[0][2]
    size = os.path.getsize(path)
    for name, advice in (("as it is", None), ("with MADV_HUGEPAGE", getattr(mmap, "MADV_HUGEPAGE", 14))):
        drop(path)
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            if advice is not None:
                try:
                    m.madvise(advice)
                except OSError as e:
                    print(f"{name}: refused, {e.strerror}")
                    continue
            before, began = status("self")["VmPTE"], time.monotonic()
            step = os.sysconf("SC_PAGE_SIZE")
            sum(m[i] for i in range(0, size, step))
            spent = time.monotonic() - began
            huge = sum(x.get("FilePmdMapped", 0) for x in maps("self").values())
            print(f"{name}: {huge / MB:.0f} of {size / MB:.0f} MB in 2 MB pages, page tables {(status('self')['VmPTE'] - before) / MB:.2f} MB, {spent:.2f} s")

if "turns" in what:
    rounds = int(what["turns"] or 12)
    print(f"\n== CPU time of a 25 s clip, all builds in turns, {rounds} rounds; ratios to the first, paired")
    for path in {b[2] for b in builds if LINUX}:
        drop(path)
    for b in builds:
        run(command(b, clip(25)))
    got = {b[0]: [] for b in builds}
    for i in range(rounds):
        for b in builds[i % len(builds):] + builds[:i % len(builds)]:
            got[b[0]].append(run(command(b, clip(25))))
    first = got[builds[0][0]]
    for name, runs in got.items():
        ratios = sorted(a["cpu"] / b["cpu"] for a, b in zip(runs, first))
        print(f"{name:<22} best {min(r['cpu'] for r in runs):.3f} s, median ratio {ratios[len(ratios) // 2]:.4f} (middle half {ratios[len(ratios) // 4]:.4f} to"
              f" {ratios[-1 - len(ratios) // 4]:.4f}), page tables {runs[-1]['tables'] / MB:.2f}, faults {runs[-1]['minor']}, private {max(r['private'] for r in runs) / MB:.1f}")
MEMORY_PY
folder() { echo "$LAB_DIRS" | sed -n "s/^$1 //p"; }
program=target/release/quill
p=$PWD/packed.quill
o="next=$(folder v1)/$program=$p"
n="next and memory=$(folder v2)/$program=$p"
python3 -I memory.py clips:25/310 "$LAB_CLIPS/long40.wav" clips "$o" "$n" "small=$(folder v2)/$program=$p=--small"
exit $bad
