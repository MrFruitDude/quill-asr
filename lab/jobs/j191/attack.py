"""Tries to make a program that works in little memory fail, or write other words than without a limit.

usage: sudo systemd-run --scope -q -p Delegate=yes python3 -I attack.py OLD NEW MODEL CLIPS_FOLDER USER_ID PART ...

Runs as root, because it makes groups with hard limits, file systems and files of another owner. The programs themselves run as USER_ID.
Parts: owner, edges, reads, disks, cut, values. Tokens are compared with OLD without any limit. Texts are never printed.
A line that starts with FOUND is a mistake: other tokens, or a crash where there should be a text or a message.
"""
import collections
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

old, new, model, folder, user, *parts = sys.argv[1:]
user = int(user)
HERE = Path("/sys/fs/cgroup" + Path("/proc/self/cgroup").read_text().strip().split("::")[1])
(HERE / "main").mkdir(exist_ok=True)
(HERE / "main/cgroup.procs").write_text(str(os.getpid()))
(HERE / "cgroup.subtree_control").write_text("+memory")
BESIDE = Path(__file__).resolve().parent
WORK = Path(tempfile.mkdtemp(prefix="attack-", dir=Path(model).parent))
WORK.chmod(0o755)
clips = sorted(Path(folder).rglob("*.wav"), key=lambda p: p.stat().st_size)
seconds = {str(c): c.stat().st_size / 32000 for c in clips}
clips = [str(c) for c in clips]
found, number = 0, 0
Run = collections.namedtuple("Run", "code late oom cpu wall read peak anon refault out err")


def drop(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError:
        pass  # a file system that is only read
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def start(program, file, options, sound, limit=0, env=None, blind=False):
    """A program in a group of its own with a hard limit in MiB and no swap."""
    global number
    number += 1
    group = HERE / f"run-{number}"
    group.mkdir()
    (group / "memory.max").write_text(str(limit << 20) if limit else "max")
    (group / "memory.swap.max").write_text("0")
    out, err = (tempfile.TemporaryFile("w+", dir="/dev/shm") for _ in range(2))

    def become():
        (group / "cgroup.procs").write_text("0")
        if not blind:
            os.setgroups([])
            os.setgid(user)
            os.setuid(user)

    command = [program, "--model", file, "--language", "en", "--json", *options, *sound]
    if blind:
        hide = 'mount -t tmpfs none /proc && [ ! -e /proc/self ] && exec setpriv --reuid "$0" --regid "$0" --clear-groups "$@"'
        command = ["unshare", "-m", "sh", "-c", hide, str(user), *command]
    child = subprocess.Popen(command, stdout=out, stderr=err, env={**os.environ, **(env or {})}, preexec_fn=become, cwd="/")
    return child, group, out, err, time.monotonic()


def finish(job, slowest=100):
    child, group, out, err, began = job
    late, anon, looked = False, 0, 0
    while True:
        pid, status, use = os.wait4(child.pid, os.WNOHANG)
        if pid:
            break
        if time.monotonic() - began > slowest and not late:
            child.kill()
            late = True
        if time.monotonic() - looked > 0.02:
            looked = time.monotonic()
            anon = max(anon, int((group / "memory.stat").read_text().split()[1]))
        time.sleep(0.002)
    wall = time.monotonic() - began
    child.returncode = code = os.waitstatus_to_exitcode(status)
    stat = dict(line.split() for line in (group / "memory.stat").read_text().splitlines())
    events = dict(line.split() for line in (group / "memory.events").read_text().splitlines())
    peak = int((group / "memory.peak").read_text()) / (1 << 20)
    for _ in range(100):
        try:
            group.rmdir()
            break
        except OSError:
            time.sleep(0.01)
    out.seek(0), err.seek(0)
    return Run(code, late, int(events["oom_kill"]), use.ru_utime + use.ru_stime, wall, use.ru_inblock * 512 / 1e6, peak, anon / (1 << 20),
               int(stat.get("workingset_refault_file", 0)), out.read(), err.read())


def tokens(run):
    return [(x["tokens"], x["text"]) for x in map(json.loads, filter(None, run.out.split("\n"))) if "tokens" in x]


def lines(run):
    """Live output without its times."""
    skip = {"ms", "seconds", "late", "cpu", "time", "wall", "took", "delay"}
    clean = lambda x: {k: clean(v) for k, v in x.items() if k not in skip} if isinstance(x, dict) else x
    return [clean(json.loads(x)) for x in run.out.split("\n") if x.startswith("{")]


reference = {}


def want(sound, options=(), read=tokens):
    key = (tuple(sound), tuple(options), read.__name__)
    if key not in reference:
        run = finish(start(old, model, [*options], sound), 300)
        assert run.code == 0, run.err[-300:]
        reference[key] = read(run)
    return reference[key]


def judge(name, run, right, read=tokens, may_fail=False, may_die=False):
    global found
    got = read(run)
    if run.code == 0:
        state = f"same ({len(got)})" if got == right else "OTHER WORDS"
    elif run.late:
        state = "too slow, stopped by this script"
    elif run.oom:
        state = "KILLED BY THE LIMIT"
    elif run.code < 0:
        state = f"crashed ({signal.Signals(-run.code).name})"
    else:
        state = f"message, exit {run.code}"
    # What was written before the end must be right too.
    part = got == right[: len(got)]
    wrong = not part or (run.code == 0 and got != right) or (run.code < 0 and not may_die) or (run.code > 0 and not may_fail)
    found += wrong
    words = [x for x in run.err.strip().split("\n") if x]
    note = " | ".join(words[-2:])[-230:]
    print(f"{'FOUND ' if wrong else ''}{name:<44} cpu {run.cpu:6.2f} wall {run.wall:6.2f} read {run.read:6.0f} MB peak {run.peak:5.1f} anon {run.anon:5.1f} "
          f"refaults {run.refault:>7}  {state}{'  << ' + note if note else ''}", flush=True)


def title(text):
    print(f"\n== {text} (after {time.monotonic() - BEGAN:.0f} s)", flush=True)


BEGAN = time.monotonic()
os.chown(model, user, user)
os.chmod(model, 0o644)
long = max(clips, key=seconds.get)
middle = max((c for c in clips if seconds[c] < 34), key=seconds.get)
few = [c for c in clips if seconds[c] < 34][::9] + [long]
print(f"{len(clips)} clips, {sum(seconds.values()):.0f} s; the long one {seconds[long]:.0f} s, the middle one {seconds[middle]:.0f} s, few: {len(few)}")

if "owner" in parts:
    title("weights that belong to the user, and to somebody else; not in the system's cache; hard limits")
    foreign = str(WORK / "foreign.quill")
    shutil.copyfile(model, foreign)
    os.chmod(foreign, 0o644)
    for sound in (middle, long):
        for limit in (0, 64, 48, 40):
            options = ["--memory", str(limit)] if limit else ["--memory", "64"]
            for name, file in (("own", model), ("foreign", foreign)):
                drop(file)
                run = finish(start(new, file, options, [sound], limit), 60)
                judge(f"{name}, {seconds[sound]:.0f} s, {' '.join(options)}, hard limit {limit or 'none'}", run, want([sound]), may_die=True)
            if limit:
                drop(model)
                judge(f"old program, {seconds[sound]:.0f} s, hard limit {limit}", finish(start(old, model, [], [sound], limit), 60), want([sound]), may_die=True)
    os.unlink(foreign)

if "edges" in parts:
    title("all clips in one run, under a hard limit of the same size as the option")
    for limit, options in ((64, ["--threads", "4"]), (41, ["--threads", "4"]), (32, []), (50, ["--threads", "4"])):
        drop(model)
        judge(f"--memory {limit} {' '.join(options)}", finish(start(new, model, ["--memory", str(limit), *options], clips, limit), 400), want(clips))
if "small" in parts:
    title("the longest and the shortest clip in turns, so that room is given back and taken again")
    turns = [long, clips[0], middle, clips[1], long, clips[2]]
    for limit in (64, 40):
        drop(model)
        judge(f"--memory {limit} --threads 2", finish(start(new, model, ["--memory", str(limit), "--threads", "2"], turns, limit)), want(turns))
    title("with shared feed-forwards")
    for limit in (64, 40):
        drop(model)
        judge(f"--memory {limit} --share 0.8", finish(start(new, model, ["--memory", str(limit), "--share", "0.8"], few, limit)), want(few, ["--share", "0.8"]))
    title("live calls")
    for limit in (64, 40):
        drop(model)
        run = finish(start(new, model, ["--memory", str(limit), "--live"], few, limit), 170)
        judge(f"--live --memory {limit}, must be refused", run, [], lines, may_fail=True)
        if run.code != 1 or "--memory" not in run.err:
            found += 1
            print("FOUND not refused with a message")
    title("three programs at once, each with its own limit, one file")
    drop(model)
    jobs = [start(new, model, ["--memory", "40"], few, 40) for _ in range(3)]
    for i, job in enumerate(jobs):
        judge(f"program {i + 1} of 3, --memory 40", finish(job, 170), want(few))

if "live" in parts:
    title("live calls: how much memory of its own (anon) a call takes, and which hard limit it survives")
    for sound in ([clips[0]], [middle], [long], [middle, middle, middle]):
        name = f"live, {' + '.join(f'{seconds[c]:.0f}' for c in sound)} s"
        drop(model)
        judge(f"{name}, old, no limit", finish(start(old, model, ["--live"], sound)), want(sound, ["--live"], lines), lines)
        for limit, hard in ((64, 0), (40, 0), (96, 96), (80, 80), (64, 64), (48, 48), (40, 40)):
            drop(model)
            judge(f"{name}, --memory {limit}, hard limit {hard or 'none'}", finish(start(new, model, ["--live", "--memory", str(limit)], sound, hard), 60),
                  want(sound, ["--live"], lines), lines)

if "threads" in parts:
    title("limits and threads")
    for limit, threads in ((32, 1), (35, 2), (41, 4), (44, 4), (48, 1), (48, 4), (50, 1), (50, 4), (52, 4), (56, 4), (64, 1), (64, 4)):
        drop(model)
        judge(f"--memory {limit} --threads {threads}", finish(start(new, model, ["--memory", str(limit), "--threads", str(threads)], few, limit), 60), want(few))

if "grow" in parts:
    title("does own memory grow with the number of clips in one run, or is it one length? --memory 41 --threads 4, no hard limit")
    over = [c for c in clips if seconds[c] > 20]
    print("lengths over 20 s:", ", ".join(f"{seconds[c]:.1f}" for c in over))
    rows = [(f"{n} x {seconds[middle]:.0f} s", [middle] * n) for n in (1, 5, 20, 60)]
    rows += [("first half of all", clips[: len(clips) // 2]), ("all but those over 30 s", [c for c in clips if seconds[c] <= 30]), ("all", clips)]
    rows += [(f"alone, {seconds[c]:.1f} s", [c]) for c in over if seconds[c] > 30]
    for name, sound in rows:
        drop(model)
        judge(name, finish(start(new, model, ["--memory", "41", "--threads", "4"], sound), 200), want(sound))
    for name, sound in rows[1:4:2]:
        judge(f"{name}, old program", finish(start(old, model, ["--threads", "4"], sound), 200), want(sound))

if "heaps" in parts:
    title("one heap for all threads (MALLOC_ARENA_MAX=1) against the usual several; --memory 41 --threads 4")
    for name, sound, limit in ((f"60 x {seconds[middle]:.0f} s", [middle] * 60, 0), ("all", clips, 0), ("all", clips, 41)):
        for heaps, env in (("several heaps", {}), ("one heap", {"MALLOC_ARENA_MAX": "1"})):
            drop(model)
            judge(f"{name}, hard limit {limit or 'none'}, {heaps}", finish(start(new, model, ["--memory", "41", "--threads", "4"], sound, limit, env), 200), want(sound))

if "forty" in parts:
    title("the clip of 40 s, which only the runs with all clips had; and the last clips of that run")
    forty = min(clips, key=lambda c: abs(seconds[c] - 40))
    for threads in (4, 8, 12, 16):
        judge(f"{seconds[forty]:.0f} s, --memory 41 or least, --threads {threads}, no hard limit",
              finish(start(new, model, ["--memory", str(max(41, 29 + 3 * threads)), "--threads", str(threads)], [forty]), 60), want([forty]))
    for limit in (41, 42, 43, 44, 46):
        for i in range(3):
            drop(model)
            judge(f"{seconds[forty]:.0f} s, --memory {limit} --threads 4, hard limit, run {i + 1}",
                  finish(start(new, model, ["--memory", str(limit), "--threads", "4"], [forty], limit), 60), want([forty]))
    for name, sound in (("the last 6 clips", clips[-6:]), ("the last 6 without 40 s", [c for c in clips[-7:] if c != forty]), ("75 s alone", [long])):
        for heaps, env in (("several heaps", {}), ("one heap", {"MALLOC_ARENA_MAX": "1"})):
            drop(model)
            judge(f"{name}, --memory 41 --threads 4, hard limit, {heaps}", finish(start(new, model, ["--memory", "41", "--threads", "4"], sound, 41, env), 90), want(sound))

# One long run each: "least-44-8" is all clips at 44 with 8 threads.
for part in parts:
    if part.startswith("least-"):
        _, limit, threads = part.split("-")
        title("all clips in one run at the least limit")
        drop(model)
        judge(f"--memory {limit} --threads {threads}", finish(start(new, model, ["--memory", limit, "--threads", threads], clips, int(limit)), 420), want(clips))

if "short" in parts:
    title("the final commit: a short version of everything")
    foreign = str(WORK / "foreign.quill")
    shutil.copyfile(model, foreign)
    os.chmod(foreign, 0o644)
    drop(foreign)
    judge("foreign file, 75 s, 40", finish(start(new, foreign, ["--memory", "40"], [long], 40), 90), want([long]))
    os.unlink(foreign)
    for limit, threads in ((64, 1), (64, 4), (48, 4), (64, 12), (48, 1)):
        drop(model)
        judge(f"ten clips, --memory {limit} --threads {threads}", finish(start(new, model, ["--memory", str(limit), "--threads", str(threads)], few, limit), 120), want(few))
    for how in ("some", "all", "end", "dirty", "plain"):
        drop(model)
        run = finish(start(new, model, ["--memory", "64", "--threads", "4"], few, 0, {"LD_PRELOAD": str(BESIDE / "shim.so"), "HARD": how}), 120)
        judge(f"{how}, --memory 64 --threads 4", run, want(few))
    for options in (["--live", "--memory", "64"], ["--memory", "31"], ["--memory", "43", "--threads", "4"], ["--memory", "17592186044480"]):
        run = finish(start(new, model, options, [middle]), 60)
        judge(f"{' '.join(options)}, must be refused", run, [], lines, may_fail=True)
        if run.code != 1 or "--memory" not in run.err:
            found += 1
            print("FOUND not refused with a message")

if "sizes" in parts:
    title("own memory by number of threads: no hard limit, three layers always fit; the plan is 2.46 million bytes a thread, 20 x 768 for each 80 ms, three layers")
    layer = float(os.environ.get("LAYER_MIB", "7.4"))
    for sound in (min(clips, key=lambda c: abs(seconds[c] - 12)), middle):
        for threads in (1, 2, 4, 8, 12, 16):
            own = []
            for _ in range(3):
                drop(model)
                run = finish(start(new, model, ["--memory", "1000", "--threads", str(threads)], [sound]), 60)
                own.append(run.anon)
            judge(f"{seconds[sound]:.1f} s, --threads {threads}", run, want([sound]))
            plan = (threads * 2.46e6 + 20 * 768 * seconds[sound] / 0.08) / (1 << 20) + 3 * layer
            print(f"    own memory, highest of 3 runs {max(own):.1f} MiB (all: {', '.join(f'{x:.1f}' for x in own)}), plan {plan:.1f}, difference {max(own) - plan:+.1f}")

if "brink" in parts:
    title("from the least limit upwards, clips of many lengths in one run: is there a limit at which one buffer too many just fits on paper?")
    lengths = [min(clips, key=lambda c: abs(seconds[c] - want_s)) for want_s in (2, 5, 8, 11, 14, 17, 20, 23, 26)] + [long]
    for threads, limits in ((4, (41, 42, 43, 44, 45, 46, 48)), (8, (53, 54, 55, 56, 58)), (12, (65, 67)), (2, (35, 36, 37, 38, 39)), (1, (32, 33, 34, 35, 36))):
        for limit in limits:
            drop(model)
            judge(f"--memory {limit} --threads {threads}", finish(start(new, model, ["--memory", str(limit), "--threads", str(threads)], lengths, limit), 100), want(lengths))

if "learn" in parts:
    title("the system takes pages away for a while, for no fault of the program: does it recover? eight times the middle clip in one run")
    sound = [middle] * 8
    for limit in (64, 128):
        for how in ("left alone", "disturbed for 3 s"):
            drop(model)
            job = start(new, model, ["--memory", str(limit)], sound)
            began = time.monotonic()
            while how != "left alone" and time.monotonic() - began < 3:
                try:
                    (job[1] / "memory.reclaim").write_text("40M")
                except OSError:
                    pass  # not that much could be taken
                time.sleep(0.05)
            judge(f"--memory {limit}, {how}, no hard limit", finish(job, 170), want(sound))
    title("another program fills the memory that both share, then ends")
    for limit in (64,):
        for how in ("left alone", "disturbed for 3 s"):
            drop(model)
            job = start(new, model, ["--memory", str(limit)], sound, limit)
            began = time.monotonic()
            while how != "left alone" and time.monotonic() - began < 3:
                (job[1] / "memory.max").write_text(str(44 << 20))
                time.sleep(0.2)
                (job[1] / "memory.max").write_text(str(limit << 20))
                time.sleep(0.2)
            judge(f"--memory {limit}, {how}, hard limit {limit} (44 at times)", finish(job, 170), want(sound))
    title("no /proc")
    for limit, hard in ((64, 64), (40, 40), (40, 0)):
        drop(model)
        judge(f"--memory {limit}, hard limit {hard or 'none'}, no /proc", finish(start(new, model, ["--memory", str(limit)], [long], hard, blind=True), 90), want([long]))

if "reads" in parts:
    title("reading made harder, no hard limit")
    for how in "none short odd again some all end dirty plain".split():
        for limit, threads in ((40, 1), (64, 4)):
            drop(model)
            run = finish(start(new, model, ["--memory", str(limit), "--threads", str(threads)], few, 0, {"LD_PRELOAD": str(BESIDE / "shim.so"), "HARD": how}), 120)
            judge(f"{how}, --memory {limit} --threads {threads}", run, want(few), may_fail=how in ("all", "some", "end"))
    title("the same under a hard limit of 40")
    for how in ("none", "all", "plain"):
        drop(model)
        run = finish(start(new, model, ["--memory", "40"], [long], 40, {"LD_PRELOAD": str(BESIDE / "shim.so"), "HARD": how}), 60)
        judge(f"{how}, --memory 40, hard limit 40", run, want([long]), may_fail=how == "all", may_die=how == "all")


def shell(command):
    r = subprocess.run(command, shell=True, capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()[-200:]


if "disks" in parts or "direct" in parts:
    title("file systems, hard limits of 64 and 40, file not in the cache")
    print(os.uname().release, shell(f"findmnt -no FSTYPE,OPTIONS -T {WORK}")[1])
    size = 700
    image, at = WORK / "image", WORK / "at"
    at.mkdir()
    kinds = {"ext4": "mkfs.ext4 -q -b 4096", "xfs": "mkfs.xfs -q", "btrfs": "mkfs.btrfs -q", "btrfs, compressed": "mkfs.btrfs -q",
             "overlay": None, "squashfs": None}
    if "direct" in parts:
        kinds = {k: v for k, v in kinds.items() if v and "sectors" not in k}
    for kind, make in kinds.items():
        device = None
        if kind == "tmpfs":
            ok, why = shell(f"mount -t tmpfs -o size={size}m none {at}")
        elif kind == "overlay":
            for d in ("lower", "upper", "between"):
                (WORK / d).mkdir()
            shutil.copyfile(model, WORK / "lower/m.quill")
            ok, why = shell(f"mount -t overlay overlay -o lowerdir={WORK}/lower,upperdir={WORK}/upper,workdir={WORK}/between {at}")
        elif kind == "squashfs":
            (WORK / "pack").mkdir()
            shutil.copyfile(model, WORK / "pack/m.quill")
            ok, why = shell(f"mksquashfs {WORK}/pack {image} -quiet -no-progress && mount -o loop {image} {at}")
        else:
            sector = "--sector-size 4096" if "sectors" in kind else "--direct-io=on"
            ok, why = shell(f"truncate -s {size}M {image} && losetup {sector} --find --show {image}")
            device = why if ok else None
            if ok:
                option = "-o compress-force=zstd" if "compressed" in kind else ""
                ok, why = shell(f"{make} {device} && mount {option} {device} {at}")
        if ok:
            file = str(at / "m.quill")
            if not os.path.exists(file):
                shutil.copyfile(model, file)
            if kind not in ("squashfs", "vfat"):
                os.chown(file, user, user)
            os.sync()
            try:
                os.close(os.open(file, os.O_RDONLY | os.O_DIRECT))
                direct = "direct reading"
            except OSError:
                direct = "no direct reading"
            for limit in (64, 40):
                options = ["--memory", str(limit)]
                for name, program, options, env in (("old", old, [], {}), ("new", new, options, {})):
                    drop(file)
                    judge(f"{kind}, {limit}, {name}", finish(start(program, file, options, [long], limit, env), 60), want([long]), may_die=True)
            print(f"  {kind}: {direct}; loop device: {shell(f'losetup -nO DIO,LOG-SEC {device}')[1] if device else 'none'}")
        else:
            print(f"{kind}: not possible here: {why}")
        shell(f"umount {at}")
        if device:
            shell(f"losetup -d {device}")
        image.unlink(missing_ok=True)

if "cut" in parts:
    title("the file is cut while it is used, or replaced by another one of the same name")
    for name, program, options in (("old", old, []), ("new", new, ["--memory", "40"]), ("new", new, ["--memory", "64"])):
        for how in ("cut to half", "replaced"):
            copy = str(WORK / "copy.quill")
            shutil.copyfile(model, copy)
            os.chown(copy, user, user)
            job = start(program, copy, options, [long, middle])
            time.sleep(1.2)
            if how == "replaced":
                shutil.copyfile(clips[0], copy + ".next")
                os.rename(copy + ".next", copy)
            else:
                os.truncate(copy, os.path.getsize(copy) // 2)
            judge(f"{name} {' '.join(options)}, {how} after 1.2 s", finish(job, 60), want([long, middle]), may_fail=True, may_die=how != "replaced")
            os.unlink(copy)

if "values" in parts:
    title("values of the option")
    for value in ("0", "1", "31", "-5", "64.5", "1000000", "17592186044416", "17592186044480", "99999999999999999999"):
        judge(f"--memory {value}", finish(start(new, model, ["--memory", value], [middle]), 60), want([middle]), may_fail=True)
    for value, threads in (("40", "4"), ("41", "4"), ("34", "2"), ("64", "0")):
        judge(f"--memory {value} --threads {threads}", finish(start(new, model, ["--threads", threads, "--memory", value], [middle]), 60), want([middle]), may_fail=True)

shutil.rmtree(WORK, ignore_errors=True)
print(f"\nattack: {found or 'nothing'} found, after {time.monotonic() - BEGAN:.0f} s")
sys.exit(found > 0)
