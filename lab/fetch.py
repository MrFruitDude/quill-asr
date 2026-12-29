"""Gets the public model and public clips into one folder, which the workflow keeps in its cache.

usage: fetch.py FOLDER

The model is Cohere Transcribe 2 Nano from Hugging Face (Apache 2.0). The clips are the 28 test clips that come with it and
a fixed pick from LibriSpeech dev-clean (CC BY 4.0, openslr.org/12).
"""

import json
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import wave
from pathlib import Path

REPO = "CohereLabs/cohere-transcribe-2.0-nano"
REVISION = "d99838e261282b5198596c33d7a106ca66230ff0"
LIBRI = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
LANGUAGES = {"cmn": "zh"}

folder = Path(sys.argv[1]).resolve()
model, clips = folder / "model", folder / "clips"
if (folder / "READY").exists():
    sys.exit(0)
model.mkdir(parents=True, exist_ok=True)
clips.mkdir(exist_ok=True)


def get(url, to):
    subprocess.run(["curl", "-L", "--fail", "--silent", "--show-error", "--retry", "5", "--retry-all-errors", "-o",
                    str(to), url], check=True)


def hub(path, to):
    get(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{path}", to)


for name in ("config.json", "processor_config.json", "tokenizer.json", "model.safetensors"):
    hub(name, model / name)

listing = []
with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}/tests/audio", timeout=60) as r:
    tests = sorted(Path(item["path"]).name for item in json.load(r) if item["path"].endswith(".wav"))
for name in tests:
    hub(f"tests/audio/{name}", clips / name)
    start = name.split("_")[0]
    listing.append({"file": name, "lang": LANGUAGES.get(start, start)})
# A few of them again with the language left to the model.
for name in tests[::5]:
    shutil.copy(clips / name, clips / f"auto-{name}")
    listing.append({"file": f"auto-{name}", "lang": "auto"})

mac = platform.system() == "Darwin"
if not mac and not shutil.which("flac"):
    subprocess.run("sudo apt-get update -qq && sudo apt-get install -y -qq flac", shell=True, check=True)
tarball = folder / "dev-clean.tar.gz"
get(LIBRI, tarball)
with tarfile.open(tarball) as tar:
    names = sorted(m.name for m in tar.getmembers() if m.isfile() and m.name.endswith(".flac"))
single = names[:: len(names) // 40][:40]


def speaker(name):
    return Path(name).name.split("-")[0]


# Consecutive utterances of one speaker each, for longer clips.
runs = {}
for name in names:
    runs.setdefault(speaker(name), []).append(name)
speakers = sorted(runs)
long = {"mid11": (speakers[3], 11), "long25": (speakers[7], 25), "long40": (speakers[11], 40), "long75": (speakers[19], 75)}
wanted = set(single)
for who, _ in long.values():
    wanted.update(runs[who])

raw = folder / "raw"
raw.mkdir(exist_ok=True)
with tarfile.open(tarball, "r|gz") as tar:
    for member in tar:
        if member.name not in wanted:
            continue
        flac = raw / Path(member.name).name
        flac.write_bytes(tar.extractfile(member).read())
        wav = flac.with_suffix(".wav")
        if mac:
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", str(flac), str(wav)], check=True)
        else:
            subprocess.run(["flac", "-d", "--silent", "-f", "-o", str(wav), str(flac)], check=True)
tarball.unlink()


def samples(name):
    with wave.open(str(raw / (Path(name).stem + ".wav"))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        return w.readframes(w.getnframes())


def write(file, data):
    with wave.open(str(clips / file), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(data)


for name in single:
    file = Path(name).stem + ".wav"
    write(file, samples(name))
    listing.append({"file": file, "lang": "en"})
for file, (who, seconds) in long.items():
    data = b""
    for name in runs[who]:
        data += samples(name)
        if len(data) >= seconds * 32000:
            break
    data = data[: seconds * 32000]
    assert len(data) == seconds * 32000, (file, len(data))
    write(f"{file}.wav", data)
    listing.append({"file": f"{file}.wav", "lang": "en"})

shutil.rmtree(raw)
(folder / "clips.json").write_text(json.dumps(listing, indent=1))
(folder / "READY").write_text("")
print(f"{len(listing)} clips")
