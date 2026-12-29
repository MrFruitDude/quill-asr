"""What one live call costs: sound arrives in packets of 0.1 s at the speed of speech, one thread.

usage: live_cost.py MODEL CLIPS ROUNDS NAME=FOLDER ...

Three turns of read speech with quiet after each. The mark for the end of a turn comes 0.6 s after its last sound. CPU time counts
from the moment the model is loaded.
"""
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

model, clips, rounds = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
programs = [a.split("=", 1) for a in sys.argv[4:]]
PACKET = 3200  # bytes in 0.1 s
MARK, PAUSE = 6, 12  # packets


def sound(name):
    with wave.open(str(clips / name)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        return w.readframes(w.getnframes())


def cpu(pid):
    f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


hush = random.Random(1)
packets, spoken = [], 0.0
for name in ["mid11.wav", "long25.wav", "mid11.wav"]:
    data = sound(name)
    spoken += len(data) / 32000
    data += b"\0" * (-len(data) % PACKET)
    for i in range(0, len(data), PACKET):
        packets.append((0, data[i:i + PACKET]))
    for i in range(PAUSE):
        packets.append((0, b"".join(struct.pack("<h", round(hush.gauss(0, 8))) for _ in range(PACKET // 2))))
        if i + 1 == MARK:
            packets.append((1, b""))
packets.append((2, b""))
total = sum(kind == 0 for kind, _ in packets) / 10


def call(program, packed, early):
    p = subprocess.Popen(["taskset", "-c", "1", program, "--model", packed, "--live", "--json", "--threads", "1", "--language", "en",
                          "--early", early], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    ready, finals, texts = threading.Event(), [], []

    def read():
        for line in p.stdout:
            e = json.loads(line)
            if e.get("ready"):
                ready.set()
            elif e["kind"] == "final":
                finals.append(time.perf_counter())
                texts.append(e["text"])
        ready.set()

    reader = threading.Thread(target=read)
    reader.start()
    assert ready.wait(120) and p.poll() is None, "the program did not start"
    before, start, n, late, marks = cpu(p.pid), time.perf_counter(), 0, 0.0, []
    for kind, data in packets:
        n += kind == 0
        wait = start + n / 10 - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        late = max(late, -wait)
        if kind == 1:
            marks.append(time.perf_counter())
        p.stdin.write(struct.pack("<III", 0, kind, len(data)) + data)
    p.stdin.close()
    reader.join(60)
    _, status, used = os.wait4(p.pid, 0)
    assert status == 0 and len(finals) == len(marks), "a turn without its text"
    seconds = used.ru_utime + used.ru_stime - before
    return seconds, max(a - b for a, b in zip(finals, marks)), late, texts


packed = {}
for name, folder in programs:
    packed[name] = str(Path(f"live-{name}.quill").resolve())
    subprocess.run([f"{folder}/target/release/quill", "--model", model, "--bits", "4", "--pack", packed[name]], check=True)
print(f"one call: {spoken:.1f} s of speech in {total:.1f} s")
print(f"{'early words':<12} {'version':<8} {'CPU s':>7} {'of a core, speech':>18} {'pauses counted':>15} {'last text after mark':>21} {'test late':>10}")
said = {}
for _ in range(rounds):
    for early in ["1.92", "off"]:
        for name, folder in programs:
            seconds, delay, late, texts = call(f"{folder}/target/release/quill", packed[name], early)
            said.setdefault(early, texts)
            same = "" if said[early] == texts else "  OTHER TEXT"
            print(f"{early:<12} {name:<8} {seconds:7.2f} {seconds / spoken:17.1%} {seconds / total:15.1%} {delay:19.2f} s {late * 1000:7.0f} ms{same}",
                  flush=True)
