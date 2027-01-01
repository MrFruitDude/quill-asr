"""The sound for the fit of the small model, from its public sources: get_clips.py OUT_DIR

Reads clips.tsv beside this file and writes OUT_DIR/sound/*.flac (16 kHz, 16 bits) and OUT_DIR/fit.jsonl, the list for fit.py and matter.py. Reads about 2 GB from the net
and writes 80 MB. Finished clips are kept, so it can be started again. Every clip has to have exactly the samples of the list; the last line says whether all do.
Only the calls may differ from it in the last digit: their conversion to 16 kHz rounds a little differently on ARM. Their samples in 8 kHz are checked instead.

  ami     AMI Meeting Corpus, training part, from the copy at huggingface.co/datasets/edinburghcstr/ami (the corpus's own server is often busy)
  ls      LibriSpeech, train-clean-100 and -360, from the copy at huggingface.co/datasets/openslr/librispeech_asr
  fleurs  FLEURS, US English, training part, huggingface.co/datasets/google/fleurs: the start of one archive
  harper  Gridspace-Stanford Harper Valley, github.com/cricketclub/gridspace-stanford-harper-valley: calls in 8 kHz, brought to 16 kHz here
All four are under CC BY 4.0. Every source is asked for in exactly one version.
"""
import hashlib
import io
import json
import os
import sys
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import soxr

TABLES = {"ami": "datasets/edinburghcstr/ami@46f28f2503e2ec48f8867a84eef356c70476beab", "ls": "datasets/openslr/librispeech_asr@71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"}
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/en_us/audio/train.tar.gz"
HARPER = "https://raw.githubusercontent.com/cricketclub/gridspace-stanford-harper-valley/0bd721e877c4a85d8c13ff837e68661ea6200a98/data/audio"


def get(url):
    for wait in (2, 5, 10, 20, 40, 60, None):
        try:
            with urllib.request.urlopen(url, timeout=60) as f:
                return f.read()
        except OSError as e:
            if wait is None or isinstance(e, urllib.error.HTTPError) and e.code == 404:
                raise
        time.sleep(wait)


def checksum(x):
    return hashlib.sha256(x.astype("<i2").tobytes()).hexdigest()


def whole(b):
    """16-bit samples of a file, as they are."""
    x, rate = sf.read(io.BytesIO(b), dtype="float64", always_2d=True)
    assert rate == 16000
    return np.clip(np.round(x.mean(1) * 32768), -32768, 32767).astype(np.int16)


def harper(place, clips, keep):
    b = get(f"{HARPER}/{place}.wav")
    (x, rate), (exact, _) = (sf.read(io.BytesIO(b), dtype=t) for t in ("float32", "int16"))
    assert rate == 8000
    for c in clips:
        if checksum(exact[c["first"]:c["first"] + c["count"]]) != c["call_sha256"]:
            raise OSError(f"{c['name']} has other samples than in the list")
        y = soxr.resample(x[c["first"]:c["first"] + c["count"]], rate, 16000, quality="HQ")
        keep(c, np.clip(np.round(y * 32768), -32768, 32767).astype(np.int16))


def table(corpus, place, clips, keep):
    """place: file and group of rows; first: the row in it."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    name, group = place.split("#")
    with HfFileSystem(token=False).open(f"{TABLES[corpus]}/{name}", block_size=4 << 20) as f:
        t = pq.ParquetFile(f).read_row_group(int(group), columns=["audio"])["audio"]
    for c in clips:
        keep(c, whole(t[c["first"]]["bytes"].as_py()))


def fleurs(_, clips, keep):
    want = {c["place"]: c for c in clips}
    with urllib.request.urlopen(FLEURS, timeout=60) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:
            c = want.pop(os.path.basename(m.name), None)
            if c:
                keep(c, whole(t.extractfile(m).read()))
            if not want:
                return


def main():
    out = os.path.abspath(sys.argv[1])
    os.makedirs(f"{out}/sound", exist_ok=True)
    clips = []
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "clips.tsv"), encoding="utf-8") as f:
        names, *lines = [x.rstrip("\n").split("\t") for x in f if not x.startswith("#")]
    for v in lines:
        c = dict(zip(names, v, strict=True))
        clips.append(dict(c, first=int(c["first"]), count=int(c["count"]), spoil=c["spoil"] == "1", file=f"{out}/sound/{c['name']}.flac"))

    def keep(c, x):
        sf.write(c["file"] + ".part", x, 16000, format="FLAC", subtype="PCM_16")
        os.replace(c["file"] + ".part", c["file"])

    jobs = {}
    for c in clips:
        if not os.path.exists(c["file"]):
            jobs.setdefault((c["corpus"], "" if c["corpus"] == "fleurs" else c["place"]), []).append(c)

    def one(job):
        (corpus, place), v = job
        try:
            if corpus in TABLES:
                table(corpus, place, v, keep)
            else:
                {"fleurs": fleurs, "harper": harper}[corpus](place, v, keep)
        except (OSError, EOFError, tarfile.TarError) as e:
            print(f"{corpus} {place}: {e}", flush=True)

    with ThreadPoolExecutor(4) as pool:
        for k, _ in enumerate(pool.map(one, jobs.items())):
            if k % 25 == 24:
                print(f"{k + 1} of {len(jobs)} places", flush=True)
    missing = [c["name"] for c in clips if not os.path.exists(c["file"])]
    if missing:
        sys.exit(f"{len(missing)} of {len(clips)} clips are missing, start it again: {missing[:3]}")
    other = [c for c in clips if checksum(sf.read(c["file"], dtype="int16")[0]) != c["sha256"]]
    calls, other = ([c["name"] for c in other if (c["corpus"] == "harper") == k] for k in (True, False))
    with open(f"{out}/fit.jsonl", "w", encoding="utf-8") as f:
        for c in clips:
            f.write(json.dumps(dict(name=c["name"], corpus=c["corpus"], seconds=round(len(sf.read(c["file"], dtype="int16")[0]) / 16000, 3), file=c["file"], spoil=c["spoil"])) + "\n")
    if other:
        sys.exit(f"{len(other)} of {len(clips)} clips have OTHER samples than in the list: {other[:5]}")
    print(f"{len(clips)} clips, all with the samples of the list" + (f". {len(calls)} calls differ in the last digit after the conversion to 16 kHz, as usual on ARM; that does no harm" if calls else ""))


if __name__ == "__main__":
    main()
