# CPU time of live calls with early words, the version before and the changed one in turns. No transcript is printed.
cat > live.py <<'LIVE_PY'
import os
import statistics
import struct
import subprocess
import time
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
bad, began = 0, time.monotonic()
data = stream(1)
versions = {"before": "v1", "changed": "v2", "fallback": "v3", "before again": "v1"}
names = list(versions)
want = run("v1", data)[2]
got = {n: [] for n in names}
for i in range(14):
    if i > 3 and time.monotonic() - began > 680:
        break
    for n in names[i % 4:] + names[:i % 4]:
        cpu, system, out = run(versions[n], data)
        got[n].append((cpu, system))
        bad += out != want
print(f"1 call of {sum(map(len, parts)) / 32000 + 3:.0f} s, {len(got['before'])} rounds, {want.count(b'partial')} early texts, all events the same: {'yes' if not bad else 'NO'}")
print("ratios: CPU of a run by the mean of both runs of the version before in the same round")
for n in names:
    ratios = [x[0] / ((a[0] + b[0]) / 2) for x, a, b in zip(got[n], got["before"], got["before again"])]
    print(f"  {n:<13} CPU median {statistics.median(x[0] for x in got[n]):7.3f} s, in the system {statistics.median(x[1] for x in got[n]):5.3f} s,"
          f" ratio median {statistics.median(ratios):.4f}, mean {statistics.mean(ratios):.4f}; all: " + " ".join(f"{r:.4f}" for r in ratios))
raise SystemExit(bool(bad))
LIVE_PY
python3 -I live.py
bad=$?
exit $bad
