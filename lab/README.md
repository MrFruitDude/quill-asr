# Comparisons on hosted runners

This branch builds changed versions of the program next to a base version, on x86-64 and ARM machines, and compares unit
tests, tokens and CPU time. A push that changes `lab/batch.json` starts it (`.github/workflows/lab.yml`).

- `batch.json`: the base commit and the requests of this run.
- `jobs/<id>/`: one request (`request.json`) and its patches against the base.
- `run.py`: what happens on each machine. `fetch.py`: the public model and clips.

CPU time on shared virtual machines is noisy. Every speed result therefore also compares the base with itself; a
difference smaller than that control means nothing. The 4-bit weights here come from plain rounding, so these runs say
nothing about accuracy, only whether two versions give the same output and how fast they are.
