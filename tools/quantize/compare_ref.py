"""Our fp32 texts against those of the original model: compare_ref.py OUT.jsonl practice_texts.jsonl. Also prints run.py's summaries."""
import json
import sys

ours, summaries = {}, []
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    if "summary" in r:
        summaries.append(r)
    elif r["mix"] == "fp32":
        ours[r["clip"]] = " ".join(r["text"].split())
theirs = {}
for line in open(sys.argv[2], encoding="utf-8"):
    r = json.loads(line)
    if r["mode"] == "verbatim":
        theirs[r["id"]] = " ".join(r["text"].split())
both = sorted(set(ours) & set(theirs))
bad = [k for k in both if ours[k] != theirs[k]]
print(f"{len(both)} clips in both, {len(both) - len(bad)} identical")
for k in bad[:8]:
    print(k, "\n  ours  ", ours[k], "\n  theirs", theirs[k])
for s in summaries:
    print({k: v for k, v in s.items()})
