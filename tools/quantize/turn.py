"""Saving safely, and limits for a machine that others use too.

Set MEMORY_GB and FREE_GB to stop above that much memory or below that much free disk. On a machine with a job queue (the
command `fleet slot`) a turn lasts at most 15 minutes while somebody waits, counted from TURN_START in seconds. Without the
queue there is no time limit, and no other limit unless it is set.

As a program: exit code 3 if the turn is over, so a script under `set -e` stops there.
"""
import json
import os
import shutil
import subprocess
import sys
import time

START = float(os.environ.get("TURN_START") or time.time())
LIMIT = 900
QUEUE = shutil.which("fleet") is not None
MEMORY_GB = float(os.environ.get("MEMORY_GB") or (3 if QUEUE else "inf"))
FREE_GB = float(os.environ.get("FREE_GB") or (6 if QUEUE else 0))


def others_wait():
    if not QUEUE:
        return False
    try:
        r = subprocess.run(["fleet", "slot"], capture_output=True, text=True, timeout=30)
        return r.returncode != 0 or any(x.strip().startswith("waiting") for x in r.stdout.splitlines())
    except (OSError, subprocess.TimeoutExpired):
        return True


def check(next_s=0.0):
    """Call between steps, with everything saved. Leaves the program if the next step would not fit into the turn."""
    free = shutil.disk_usage(".").free / 1e9
    if free < FREE_GB:
        print(f"only {free:.1f} GB of disk free, the limit is {FREE_GB}; stopping", flush=True)
        sys.exit(5)
    if time.time() - START + next_s > LIMIT and others_wait():
        print(f"TURN OVER after {time.time() - START:.0f} s; everything so far is saved, run again to go on", flush=True)
        sys.exit(3)


def memory(torch, where):
    """GPU buffers and the process's own peak, in GB. MEMORY_GB is the limit for both together."""
    import resource
    gpu = torch.mps.driver_allocated_memory() / 1e9 if torch.backends.mps.is_available() else 0.0
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
    print(f"memory {where}: GPU {gpu:.2f} GB, process peak {own:.2f} GB", flush=True)
    if gpu + own > MEMORY_GB:
        print(f"over {MEMORY_GB} GB: emptying the GPU cache", flush=True)
        torch.mps.empty_cache()
        if torch.mps.driver_allocated_memory() / 1e9 + own > MEMORY_GB + 0.3:
            print("still over the limit; stopping", flush=True)
            sys.exit(4)


def append(path, records):
    """Add json lines so that the file is always whole: write a copy, read it back, rename it over the old one."""
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    text = old + "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    with open(path + ".tmp", encoding="utf-8") as f:
        assert sum(1 for x in f if json.loads(x)) == text.count("\n")
    os.replace(path + ".tmp", path)


def save(torch, obj, path):
    torch.save(obj, path + ".tmp")
    torch.load(path + ".tmp", map_location="cpu")
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    check(float(sys.argv[1]) if len(sys.argv) > 1 else 0.0)
