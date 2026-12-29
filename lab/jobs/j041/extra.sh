# Do the memory options leave every token as it is? No transcript is printed.
cat > same.py <<'SAME_PY'
import json
import os
import subprocess
from pathlib import Path

folders = dict(line.split(" ", 1) for line in os.environ["LAB_DIRS"].splitlines() if line)
clips = json.loads((Path(os.environ["LAB_CLIPS"]).parent / "clips.json").read_text())


def tokens(version, *options):
    command = [folders[version] + "/target/release/quill", "--model", "packed.quill", "--json", *options]
    for clip in clips:
        command += ["--language", clip["lang"], os.environ["LAB_CLIPS"] + "/" + clip["file"]]
    done = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
    return [json.loads(line)["tokens"] for line in done.stdout.splitlines()]


subprocess.run([folders["base"] + "/target/release/quill", "--model", os.environ["LAB_MODEL"], "--bits", "4", "--pack", "packed.quill"], check=True)
want, bad = tokens("base"), 0
print(f"base: {len(want)} clips, {sum(map(len, want))} tokens")
for options in ("", "--small", "--together 1", "--small --together 2", "--small --threads 4"):
    got = tokens("v1", *options.split())
    same = sum(a == b for a, b in zip(want, got))
    bad += same != len(want) or len(got) != len(want)
    print(f"changed version with '{options}': {same} of {len(want)} clips with the same tokens", flush=True)
raise SystemExit(bool(bad))
SAME_PY
python3 -I same.py
