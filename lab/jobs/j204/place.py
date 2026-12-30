"""Where the parts of the 4-bit kernel lie relative to a cache line, in every version. Prints addresses only."""
import os
import re
import subprocess

for line in os.environ["LAB_DIRS"].splitlines():
    if not line:
        continue
    name, folder = line.split(" ", 1)
    program = folder + "/target/release/quill"
    symbols = subprocess.run(["nm", "-CS", "--defined-only", program], capture_output=True, text=True, check=True).stdout
    row = []
    for part in ("panel", "feed_forward", "product"):
        found = [s.split(None, 3) for s in symbols.splitlines() if s.endswith("avx2_blocks::" + part)]
        if not found:
            row.append(f"{part}: not there")
            continue
        start, size = int(found[0][0], 16), int(found[0][1], 16)
        code = subprocess.run(["objdump", "-d", "--no-show-raw-insn", "-M", "intel", f"--start-address={start}", f"--stop-address={start + size}", program],
                              capture_output=True, text=True, check=True).stdout
        lines = [(int(m[1], 16), m[2]) for text in code.splitlines() if (m := re.match(r"\s*([0-9a-f]+):\s+(.*)", text))]
        loops = []
        for at, text in lines:
            m = re.match(r"j\w+\s+(?:0x)?([0-9a-f]+)", text)
            if m and start <= int(m[1], 16) < at:
                loops.append((at - int(m[1], 16), int(m[1], 16) % 64))
        largest = [x for x in loops if 1380 < x[0] < 1460]
        row.append(f"{part} at {start % 64} mod 64, {size} bytes, loops (bytes, start mod 64): {largest}")
    print(f"{name}: " + "; ".join(row))
