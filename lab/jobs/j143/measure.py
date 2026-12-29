"""measure.py OUT COMMAND...: runs it with its output in OUT and says how long it took and how much memory was resident at most."""
import os
import subprocess
import sys
import time

began = time.monotonic()
with open(sys.argv[1], "w") as out:
    child = subprocess.Popen(sys.argv[2:], stdout=out)
    _, status, usage = os.wait4(child.pid, 0)
print(f"{time.monotonic() - began:.1f} s, {usage.ru_utime:.1f} s of user CPU and {usage.ru_stime:.1f} of the system, at most "
      f"{usage.ru_maxrss / 1024:.0f} MiB resident, exit {os.waitstatus_to_exitcode(status)}", flush=True)
sys.exit(status != 0)
