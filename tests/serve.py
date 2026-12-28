"""serve.py QUILL MODEL LANGUAGE A.wav B.wav [quill options]: plays two calls at once over standard input, as fast as possible.

Call 0 says A, then B, as two turns. Call 1 says B, then A. Checks that every turn gets exactly one final text, that both
calls get the same texts, and shows where they differ from those of finished clips, which is allowed: the lower half of the
encoder does not wait for the end of a turn.
"""
import json
import struct
import subprocess
import sys
import wave

quill, model, language, a, b, *options = sys.argv[1:]
common = [quill, "--model", model, "--language", language]


def pcm(path):
    with wave.open(path) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), path
        return w.readframes(w.getnframes())


def frames(call, clips):
    for clip in clips:
        for at in range(0, len(clip), 3200):
            packet = clip[at : at + 3200]
            yield struct.pack("<III", call, 0, len(packet)) + packet
        yield struct.pack("<III", call, 1, 0)
    yield struct.pack("<III", call, 2, 0)


sound = [pcm(a), pcm(b)]
calls = [list(frames(0, sound)), list(frames(1, sound[::-1]))]
data = b"".join(f for i in range(max(map(len, calls))) for c in calls for f in c[i : i + 1])
out = subprocess.run([*common, "--live", "--steady", *options], input=data, stdout=subprocess.PIPE, check=True).stdout
events = [json.loads(line) for line in out.splitlines()]
assert events[0] == {"ready": True}, events[0]
finals = {(e["call"], e["turn"]): e["text"] for e in events[1:] if e["kind"] == "final"}
partials = [e for e in events[1:] if e["kind"] == "partial"]
assert sum(e.get("kind") == "final" for e in events) == 4 and set(finals) == {(0, 0), (0, 1), (1, 0), (1, 1)}, finals
clips = subprocess.run([*common, a, b], stdout=subprocess.PIPE, check=True, text=True).stdout.splitlines()
print(len(partials), "early texts, 4 final texts")
bad = 0
for (call, turn), text in sorted(finals.items()):
    want = clips[(call + turn) % 2]
    print(f"call {call} turn {turn}: {'same as the finished clip' if text == want else 'DIFFERENT'}")
    if text != want:
        bad += 1
        print(f"  clip {want}\n  live {text}")
assert finals[0, 0] == finals[1, 1] and finals[0, 1] == finals[1, 0], "the two calls differ"
print("both calls agree;", 4 - bad, "of 4 as the finished clips")
