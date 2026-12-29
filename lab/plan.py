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
# Group after group, if the batch has them. Within one, a first machine for every request before anybody gets a second one.
group = {job: number for number, jobs in enumerate(batch.get("groups", [])) for job in jobs}
matrix.sort(key=lambda m: (group.get(m["job"], 0), m["copy"]))
print("matrix=" + json.dumps(matrix))
print("base=" + batch["base"])
print("parallel=" + str(batch.get("parallel", 8)))
