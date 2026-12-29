"""Turn run.py's output into one text file per mix, for a separate scoring script: export.py OUT.jsonl DIR"""
import json
import os
import re
import sys

src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
base, mixes, whole = {}, {}, {"fp32"}
for line in open(src, encoding="utf-8"):
    r = json.loads(line)
    if "summary" in r:
        whole.add(r["summary"])
    elif r["mix"] == "fp32":
        base[r["clip"]] = r["text"]
    else:
        # a clip without a changed token has the reference's text
        mixes.setdefault(r["mix"], {})[r["clip"]] = r.get("text", base[r["clip"]])
mixes["fp32"] = base
for name, texts in mixes.items():
    assert name in whole and len(texts) == len(base), name
    with open(f"{out}/{re.sub('[^A-Za-z0-9]+', '-', name)}.jsonl", "w", encoding="utf-8") as f:
        for k, t in texts.items():
            f.write(json.dumps(dict(id=k, text=t), ensure_ascii=False) + "\n")
print(len(mixes), "files,", len(base), "clips")
