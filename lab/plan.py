"""Turns lab/batch.json into the job matrix of the workflow."""

import json
from pathlib import Path

RUNNERS = {"x86": "ubuntu-24.04", "arm": "ubuntu-24.04-arm", "mac": "macos-15"}

batch = json.loads(Path("lab/batch.json").read_text())
matrix = []
for job in batch["jobs"]:
    request = json.loads(Path("lab/jobs", job, "request.json").read_text())
    for arch in request.get("arch", ["x86"]):
        for copy in range(1, request.get("copies", 1) + 1):
            matrix.append({"job": job, "arch": arch, "copy": copy, "runner": RUNNERS[arch]})
print("matrix=" + json.dumps(matrix))
print("base=" + batch["base"])
