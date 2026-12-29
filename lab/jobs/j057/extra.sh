# Several live calls in one process, their packets interleaved, every event compared with the base. No transcript is printed.
cat > steady.py <<'STEADY_PY'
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
    """Three turns, for every call in another order, with a pause of a second before the end of each."""
    for turn in range(3):
        data = parts[(call + turn) % 3] + bytes(32000)
        for at in range(0, len(data), 3200):
            piece = data[at:at + 3200]
            yield struct.pack("<III", call, 0, len(piece)) + piece
        yield struct.pack("<III", call, 1, 0)
    yield struct.pack("<III", call, 2, 0)


def events(version, calls, *options):
    rows = [list(packets(c)) for c in range(calls)]
    data = b"".join(r[i] for i in range(max(map(len, rows))) for r in rows if i < len(r))
    command = [folders[version] + "/target/release/quill", "--model", "packed.quill", "--language", "en", "--live", "--steady", *options]
    out = subprocess.run(command, input=data, stdout=subprocess.PIPE, check=True).stdout
    return [json.loads(line) for line in out.splitlines()]


subprocess.run([folders["base"] + "/target/release/quill", "--model", os.environ["LAB_MODEL"], "--bits", "4", "--pack", "packed.quill"], check=True)
bad = 0
for calls in (1, 2, 4):
    want = events("base", calls)
    count = lambda kind: sum(e.get("kind") == kind for e in want)
    print(f"base, {calls} calls: {count('partial')} early texts, {count('final')} final texts")
    for version, *options in (("v1",), ("v2",), ("v1", "--small")):
        if version in folders:
            same = events(version, calls, *options) == want
            bad += not same
            print(f"  {version} {' '.join(options)}: {'every event the same' if same else 'DIFFERENT'}", flush=True)
raise SystemExit(bool(bad))
STEADY_PY
python3 -I steady.py
