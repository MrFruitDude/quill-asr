"""Prompt ids and detokenization, after reference/SPEC.md sections 6 and 8. No tokenizer library needed."""
import json

LANG = dict(ar=28, de=76, el=77, en=62, es=169, fr=69, it=97, ja=98, ko=110, nl=60, pl=148, pt=149, vi=194, zh=50)


class Tok:
    def __init__(self, path):
        j = json.load(open(path, encoding="utf-8"))
        v = j["model"]["vocab"]
        self.piece = {i: p for p, i in v.items()} if isinstance(v, dict) else {i: p[0] for i, p in enumerate(v)}
        assert self.piece[13764] == "▁" and self.piece[255] == "<0x00>" and self.piece[510] == "<0xFF>"
        names = {t["content"]: t["id"] for t in j["added_tokens"]}
        assert all(names[f"<|{k}|>"] == i for k, i in LANG.items())
        assert [names[f"<|{k}|>"] for k in ("startofcontext", "startoftranscript", "pnc", "verbatim")] == [7, 4, 5, 221]
        assert names["<|endoftext|>"] == 3

    def prompt(self, lang):
        return [13764, 7, 4, 5, 221, LANG[lang]]

    def decode(self, ids):
        out, run = "", bytearray()
        for i in ids:
            if i < 255:
                continue
            if i <= 510:
                run.append(i - 255)
                continue
            out += run.decode("utf-8", "replace") + self.piece[i].replace("▁", " ")
            run.clear()
        return (out + run.decode("utf-8", "replace")).removeprefix(" ").strip()


if __name__ == "__main__":
    import sys
    t = Tok(sys.argv[1])
    print(t.prompt("en"), repr(t.decode([13764, 7, 4, 5, 221, 62, 500, 1000, 2000, 3000, 3])))
