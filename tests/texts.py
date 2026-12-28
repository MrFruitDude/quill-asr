"""texts.py QUILL MODEL TEXTS.jsonl AUDIO_FOLDER OUT.jsonl [quill options]: are our texts and tokens those of the reference?

TEXTS holds one line of JSON per clip and mode: id, language, mode, text, tokens. OUT gets what quill prints, line by line.
"""
import json
import subprocess
import sys

quill, model, texts, audio, out, *options = sys.argv[1:]
with open(texts) as f:
    rows = [json.loads(line) for line in f]
command = [quill, "--model", model, "--json", *options]
for row in rows:
    command += ["--language", row["language"] or "auto", f"--{row['mode']}", f"{audio}/{row['id']}.wav"]
with open(out, "w") as f:
    status = subprocess.run(command, stdout=f).returncode
with open(out) as f:
    # With --live there are also early words, which have no "text".
    lines = [line for line in map(json.loads, f) if "text" in line]
same_text = same_tokens = 0
for row, line in zip(rows, lines):
    assert row["id"] in line["file"], (row["id"], line["file"])
    same_text += line["text"] == row["text"]
    same_tokens += line["tokens"] == row["tokens"]
    if line["text"] != row["text"]:
        print(f"{row['id']} {row['mode']}\n  want {row['text']}\n  got  {line['text']}")
print(f"{len(lines)} of {len(rows)} transcripts: {same_text} with the same text, {same_tokens} with the same tokens")
sys.exit(status or same_text != len(rows))
