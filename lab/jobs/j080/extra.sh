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
for calls, rounds in ((1, 9),):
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
exit $bad
