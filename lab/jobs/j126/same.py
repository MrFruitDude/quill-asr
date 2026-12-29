"""Does a limit for the memory leave every token and every live text as it is? No transcript is printed."""
import json
import os
import subprocess
from pathlib import Path

folders = dict(line.split(" ", 1) for line in os.environ["LAB_DIRS"].splitlines() if line)
clips = json.loads((Path(os.environ["LAB_CLIPS"]).parent / "clips.json").read_text())
FILE = "packed.quill"


def lines(version, clips, *options):
    # Out of the system's cache, or the program would use it from there and read nothing.
    with open(FILE, "rb") as f:
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    command = [folders[version] + "/target/release/quill", "--model", FILE, "--json", *options]
    for clip in clips:
        command += ["--language", clip["lang"], os.environ["LAB_CLIPS"] + "/" + clip["file"]]
    done = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
    return [json.loads(line) for line in done.stdout.splitlines()]


subprocess.run([folders["base"] + "/target/release/quill", "--model", os.environ["LAB_MODEL"], "--bits", "4", "--pack", FILE], check=True)
bad = 0
want = [r["tokens"] for r in lines("base", clips)]
print(f"finished clips: {len(want)}")
for options in ("", "--memory 64", "--memory 40", "--memory 1", "--memory 90 --threads 4", "--memory 400"):
    got = [r["tokens"] for r in lines("v1", clips, *options.split())]
    same = sum(a == b for a, b in zip(want, got))
    bad += same != len(want) or len(got) != len(want)
    print(f"changed version with '{options}': {same} of {len(want)} with the same tokens", flush=True)
few = clips[::6]
want = lines("base", few, "--live")
for options in ("", "--memory 64", "--memory 1"):
    got = lines("v1", few, "--live", *options.split())
    bad += got != want
    print(f"live, {len(few)} clips, {len(want)} events, with '{options}': {'all the same' if got == want else 'DIFFERENT'}", flush=True)
raise SystemExit(bool(bad))
