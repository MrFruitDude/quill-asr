"""Checks what the program says about delivery against something true: truth.py QUILL MODEL PART ...

words    AMI meetings (CC BY 4.0), hand-corrected word times: when words were said, pauses, speed, sounds of thinking
pitch    Berlin EmoDB 2.0 (CC BY 4.0): the pitch of the vocal cords, recorded at the throat
raised   Lombard speech database for German (CC BY 4.0): the same sentences spoken in quiet and against noise of 55 and 70 dB
whisper  ICSI meetings (CC BY 4.0): turns with the remark "whispered" against other turns of the same people
Prints numbers only.
"""
import collections
import difflib
import io
import json
import re
import subprocess
import sys
import urllib.request
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

quill, model = sys.argv[1:3]
RATE = 16000
# Unchanged copies of the two corpora.
AMI = "https://huggingface.co/datasets/ggfox00000/dia-AMICorpus-all/resolve/main/"
ICSI = "https://huggingface.co/datasets/ggfox00000/dia-ICSIMeetingCorpus-all/resolve/main/"


def get(url, first=None, last=None):
    for i in range(6):
        try:
            h = {"User-Agent": "curl/8", **({"Range": f"bytes={first}-{last}"} if first is not None else {})}
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as f:
                return f.read()
        except OSError as e:
            error = e
    raise error


def save(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE), w.writeframes(np.asarray(x, "<i2").tobytes())


def read(raw):
    with wave.open(io.BytesIO(raw)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels())
        x, r = x.mean(1), w.getframerate()
    if r != RATE:  # only whole steps down, or by lines between the samples after a short mean
        k = max(1, r // RATE)
        x = np.convolve(x, np.ones(k) / k, "same")
        x = np.interp(np.arange(0, len(x), r / RATE), np.arange(len(x)), x)
    return x


def run(paths, *more):
    r = subprocess.run([quill, "--model", model, "--threads", "4", "--json", "--delivery", *more, *paths], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-300:]
    return [json.loads(x) for x in r.stdout.splitlines()]


def q(v, *p):
    return [round(float(x), 3) for x in np.percentile(v, p)] if len(v) else None


def rank(a, b):
    """The chance that a value of `a` is above one of `b`."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None]
    return round(float((a > b).mean() + 0.5 * (a == b).mean()), 3)


def words():
    meetings = ["ES2005a", "ES2005b", "ES2012a", "TS3012a"]

    def fetch(m):
        open(f"{m}.wav", "wb").write(get(f"{AMI}amicorpus/{m}/audio/{m}.Mix-Headset.wav"))

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, meetings))
    out = run([f"{m}.wav" for m in meetings], "--language", "en")
    clean = lambda w: re.sub(r"[^a-z0-9']", "", w.lower())
    starts, ends, speed, hesit, breaks, clear, lengths = [], [], [], [0, 0, 0], [0, 0, 0, 0], [], []
    for m, o in zip(meetings, out):
        true, noises = [], []
        for n in "ABCD":
            if n:
                text = get(f"{AMI}ami_public_manual_1.6.2/words/{m}.{n}.words.xml").decode("latin-1")
                for x in re.findall(r"<vocalsound [^>]*>", text):
                    k = dict(re.findall(r'(\w+)="([^"]*)"', x))
                    if "starttime" in k and "endtime" in k:
                        noises.append((float(k["starttime"]), float(k["endtime"])))
                for a, w in re.findall(r"<w ([^>]*)>([^<]*)</w>", text):
                    k = dict(re.findall(r'(\w+)="([^"]*)"', a))
                    if k.get("punc") != "true" and "starttime" in k and "endtime" in k and clean(w):
                        true.append((float(k["starttime"]), float(k["endtime"]), clean(w), n))
        true.sort()
        ours = [(w["start"], w["end"], clean(w["text"])) for w in o["words"]]
        pairs = []
        for a, b, n in difflib.SequenceMatcher(None, [t[2] for t in true], [t[2] for t in ours], autojunk=False).get_matching_blocks():
            pairs += [(true[a + i], ours[b + i]) for i in range(n)]
        pairs = [(t, u) for t, u in pairs if abs(t[0] - u[0]) < 3 and t[1] > t[0]]
        starts += [u[0] - t[0] for t, u in pairs]
        ends += [u[1] - t[1] for t, u in pairs]
        end = max(t[1] for t in true)
        # Pauses: everybody quiet for 0.6 s or more, by the true words, against the places where our phrases end.
        speech, true_gaps = 0.0, []
        for a, b, *_ in true:
            if speech and a - speech >= 0.6:
                true_gaps.append((speech, a))
            speech = max(speech, b)
        p = o["phrases"]
        our_gaps = [(x["end"], y["start"]) for x, y in zip(p, p[1:])]
        true_gaps = [(a, b) for a, b in true_gaps if not any(u < b + 0.5 and v > a - 0.5 for u, v in noises)]
        our_gaps = [(a, b) for a, b in our_gaps if not any(u < b + 0.5 and v > a - 0.5 for u, v in noises)]
        lengths += [b - a for a, b in our_gaps if not any(a < d + 0.2 and b > c - 0.2 for c, d in true_gaps)]
        touch = lambda g, v: any(g[0] < b + 0.2 and g[1] > a - 0.2 for a, b in v)
        breaks[0] += len(true_gaps)
        breaks[1] += sum(touch(g, our_gaps) for g in true_gaps)
        breaks[2] += len(our_gaps)
        breaks[3] += sum(touch(g, true_gaps) for g in our_gaps)
        clear += [touch(g, our_gaps) for g in true_gaps if g[1] - g[0] >= 1.5]
        # Speed: phrases of one person, five true words or more.
        for x in p:
            t = [w for w in true if x["start"] - 0.2 <= (w[0] + w[1]) / 2 <= x["end"] + 0.2]
            if len(t) >= 5 and len({w[3] for w in t}) == 1:
                vowels = sum(max(1, len(re.findall(r"[aeiouy]+", w[2]))) for w in t)
                talk = sum(w[1] - w[0] for w in t)
                speed.append((vowels / max(talk, 0.3), x["speed"]))
        sounds = {"um", "uh", "hmm", "mm", "erm", "er", "uhm"}
        hesit[0] += sum(t[2] in sounds for t in true)
        hesit[1] += sum(u[2] in sounds for u in ours)
        hesit[2] += sum(t[2] in sounds for t, _ in pairs)
        assert end > 60
    s, e = np.array(starts), np.array(ends)
    print("words matched:", len(s), "start, ours minus true, s: 5, 50, 95%", q(s, 5, 50, 95), "within 0.2 s of the middle one", round(float((abs(s - np.median(s)) < 0.2).mean()), 3), "within 0.5 s", round(float((abs(s - np.median(s)) < 0.5).mean()), 3))
    print("end, ours minus true, s: 5, 50, 95%", q(e, 5, 50, 95))
    print("pauses of 0.6 s or more, all quiet:", breaks[0], "found", round(breaks[1] / breaks[0], 3), "| our breaks", breaks[2], "of them true", round(breaks[3] / max(1, breaks[2]), 3), "| pauses of 1.5 s or more found", round(float(np.mean(clear)), 3), len(clear), "| length of our wrong ones, s, 10, 50, 90%", q(lengths, 10, 50, 90))
    v = np.array(speed)
    ranks = v.argsort(0).argsort(0)
    print("speed, syllables a second:", len(v), "phrases, true and ours, middle", q(v[:, 0], 50), q(v[:, 1], 50), "correlation", round(float(np.corrcoef(v.T)[0, 1]), 3), "of ranks", round(float(np.corrcoef(ranks.T)[0, 1]), 3))
    print("um, uh and so on: true", hesit[0], "written", hesit[1], "matched", hesit[2])


def larynx(x):
    """The pitch of a recording from the throat: middle of the periods between the steepest closings, from the similarity of the slope to itself."""
    d = np.diff(x, prepend=x[0])
    out = []
    for at in range(0, len(d) - 1200, 320):
        w = d[at:at + 1200]
        if np.abs(w).max() < 0.1 * np.abs(d).max():
            continue
        w = w - w.mean()
        a = np.correlate(w, w, "full")[1199:]
        a = a / (a[0] * (1 - np.arange(1200) / 1200) + 1e-9)
        v = a[40:267]
        if v.max() > 0.6:
            i = 40 + int(np.argmax(v > 0.9 * v.max()))
            while i + 1 < 267 and a[i + 1] > a[i]:
                i += 1
            out.append((at / RATE, RATE / i))
    return np.array(out).reshape(-1, 2)


def pitch():
    z = zipfile.ZipFile(io.BytesIO(get("https://zenodo.org/api/records/17651657/files/emodb_2.0.zip/content")))
    names = sorted(n.split("/")[-1] for n in z.namelist() if "/wav/" in n and n.endswith(".wav") and n.replace("/wav/", "/laryngo/") in z.namelist())
    by = collections.defaultdict(list)
    for n in names:
        by[n[:2]].append(n)
    paths, plan, true = [], [], []
    for who, v in sorted(by.items()):
        x, at = [], 0
        for n in v[::4][:14]:
            s, t = read(z.read(f"emodb_2.0/wav/{n}")), larynx(read(z.read(f"emodb_2.0/laryngo/{n}")))
            if len(t) < 15:
                continue
            plan.append((len(paths), at / RATE, (at + len(s)) / RATE))
            true.append(t + [at / RATE, 0])
            x += [s, np.random.default_rng(at).normal(0, 3, RATE)]
            at += len(s) + RATE
        save(f"emo-{who}.wav", np.concatenate(x))
        paths.append(f"emo-{who}.wav")
    out = run(paths, "--language", "de")
    err = []
    for (i, a, b), t in zip(plan, true):
        p = [x for x in out[i]["phrases"] if x["start"] < b and x["end"] > a and x["pitch"] > 0]
        if p:
            p = max(p, key=lambda x: min(b, x["end"]) - max(a, x["start"]))
            t = t[(t[:, 0] >= p["start"] - 0.05) & (t[:, 0] <= p["end"]), 1]
            if len(t) >= 10:
                err.append(12 * np.log2(p["pitch"] / np.median(t)))
    err = np.array(err)
    print("pitch of a sentence against the larynx:", len(err), "of", len(true), "sentences, ten people; semitones off, 5, 50, 95%", q(err, 5, 50, 95), "within 1 semitone", round(float((abs(err) < 1).mean()), 3), "an octave off", round(float((abs(err) > 9).mean()), 3))


def raised():
    z = zipfile.ZipFile(io.BytesIO(get("https://zenodo.org/api/records/48713/files/Lombard_Speech_Database_German.zip/content")))
    by = collections.defaultdict(dict)
    for n in z.namelist():
        k = re.search(r"/normal/(\w\d)/l(\d\d)/\w\d_s(\d\d)_l\d\d\.wav$", n)
        if k:
            by[k[1]][k[2], k[3]] = n
    paths, plan = [], []
    for who, v in sorted(by.items()):
        for level in ("00", "55", "70"):
            for part in range(3):
                use = [("00", f"{s:02}") for s in range(1 + part * 13, 7 + part * 13)] + [(level, f"{s:02}") for s in range(7 + part * 13, 11 + part * 13)]
                x, at = [], 0
                for i, k in enumerate(use):
                    if k not in v:
                        continue
                    s = read(z.read(v[k]))
                    if i >= 6:
                        plan.append((len(paths), level, at / RATE, (at + len(s)) / RATE))
                    x += [s, np.random.default_rng(at).normal(0, 2, RATE)]
                    at += len(s) + RATE
                save(f"lom-{who}-{level}-{part}.wav", np.concatenate(x))
                paths.append(f"lom-{who}-{level}-{part}.wav")
    out = run(paths, "--language", "de")
    got, kept = collections.defaultdict(list), []
    for i, level, a, b in plan:
        p = [x for x in out[i]["phrases"] if x["start"] < b and x["end"] > a]
        if p:
            got[level].append(max(p, key=lambda x: min(b, x["end"]) - max(a, x["start"])))
            kept.append(((i, level, a, b), got[level][-1]))
    for level, v in sorted(got.items()):
        print(f"raised voice, noise {level} dB:", len(v), "sentences of", len(by), "people; dB louder", q([x["louder"] for x in v], 10, 50, 90), "semitones higher", q([x["higher"] for x in v], 10, 50, 90), "dB brighter", q([x["brighter"] for x in v], 10, 50, 90),
              "tags", dict(collections.Counter(m for x in v for m in x["manner"] or ["none"])))
    for level in ("55", "70"):
        print("told apart from quiet:", level, "dB, by loudness", rank([x["louder"] for x in got[level]], [x["louder"] for x in got["00"]]), "by pitch", rank([x["higher"] for x in got[level]], [x["higher"] for x in got["00"]]), "by brightness", rank([x["brighter"] for x in got[level]], [x["brighter"] for x in got["00"]]),
              "by both", rank([x["higher"] + x["brighter"] for x in got[level]], [x["higher"] + x["brighter"] for x in got["00"]]))
    for half, who in (("first four people", (0, 1, 2, 3)), ("other four", (4, 5, 6, 7))):
        v = {k: [x["higher"] + x["brighter"] for (i, l, *_), x in kept if l == k and i // 9 in who] for k in ("00", "55", "70")}
        print("  pitch and brightness added,", half, {t: {k: round(float(np.mean(np.array(z) >= t)), 3) for k, z in v.items()} for t in (2, 3, 4, 5, 6)})


def whisper():
    names = [f"Bmr{i:03}" for i in range(1, 32) if i not in (4, 17)] + [f"Bro{i:03}" for i in range(3, 29) if i not in (6, 9, 20)] + ["Bns001", "Bns002", "Bns003", "Buw001", "Bsr001"]
    with ThreadPoolExecutor(8) as pool:
        texts = list(pool.map(lambda m: get(f"{ICSI}ICSI_original_transcripts/transcripts/{m}.mrt").decode("latin-1"), names))
    want, other = [], collections.defaultdict(list)
    for m, text in zip(names, texts):
        for a, b, rest, body in re.findall(r'<Segment StartTime="([\d.]+)" EndTime="([\d.]+)"([^>]*)>(.*?)</Segment>', text, re.S):
            who = re.search(r'Participant="(\w+)"', rest)
            a, b = float(a), float(b)
            if who and 1.2 <= b - a <= 12 and len(re.sub(r"<[^>]*>", "", body).split()) >= 4:
                (want if '"whispered"' in body else other[who[1], m] if "Comment" not in body and "VocalSound" not in body else []).append((m, a, b, who[1]))
    rng = np.random.default_rng(0)
    pairs = []
    for w in want:
        v = other[w[3], w[0]]
        if v:
            pairs.append((w, v[rng.integers(len(v))]))
    pairs = pairs[:140]

    def cut(j):
        name, (m, a, b, _) = j
        x = np.frombuffer(get(f"{ICSI}Signals/{m}/{m}.interaction.wav", 44 + 2 * round(a * RATE), 43 + 2 * round(b * RATE)), "<i2")
        save(name, x)

    jobs = [(f"w{k}-{i}.wav", p[k]) for i, p in enumerate(pairs) for k in (0, 1)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(cut, jobs))
    out = dict(zip([j[0] for j in jobs], run([j[0] for j in jobs], "--language", "en")))
    v = [[], []]
    for name, o in out.items():
        for x in sorted(o["phrases"], key=lambda x: x["start"] - x["end"])[:1]:
            v[int(name[1])].append(x)
    print("whispered turns:", len(v[0]), "others:", len(v[1]), "| share with a vibrating voice, 10, 50, 90%:", q([x["voiced"] for x in v[0]], 10, 50, 90), q([x["voiced"] for x in v[1]], 10, 50, 90),
          "| told apart", rank([-x["voiced"] for x in v[0]], [-x["voiced"] for x in v[1]]))
    for limit in (0.08, 0.12, 0.2, 0.3):
        print(f"  below {limit}: whispered {np.mean([x['voiced'] < limit for x in v[0]]):.3f}, others {np.mean([x['voiced'] < limit for x in v[1]]):.3f}")


def tags_of(phrases, hours):
    c = collections.Counter(m for x in phrases for m in x["manner"])
    return {k: round(n / hours / 6, 2) for k, n in sorted(c.items())}


def curves(name, outs):
    """For several limits: how often each tag would come in 10 minutes. And how far the pitch of neighbouring phrases lies apart, which tells one voice from several."""
    hours = sum(o["seconds"] for o in outs) / 3600
    long = [x for o in outs for x in o["phrases"] if x["end"] - x["start"] - x["paused"] >= 0.8]
    rate = lambda f: round(sum(map(f, long)) / hours / 6, 2)
    effort = {t: rate(lambda x: x["higher"] > 0 and x["brighter"] > 0 and x["higher"] + x["brighter"] >= t) for t in (3, 3.5, 4, 4.5, 5, 6, 7)}
    print(f"  {name}: raised from", effort)
    for least in (4, 8, 12):
        words = lambda x: x["words"][1] - x["words"][0] >= least
        print(f"  {name}: {least} words or more, faster from", {t: rate(lambda x: words(x) and x["faster"] >= t) for t in (1.4, 1.5, 1.6, 1.8)}, "slower from", {t: rate(lambda x: words(x) and x["faster"] <= t) for t in (0.7, 0.65, 0.6, 0.5)})
    spread = []
    for o in outs:
        v = [12 * np.log2(x["pitch"]) for x in o["phrases"] if x["pitch"] > 0 and x["end"] - x["start"] - x["paused"] >= 0.8]
        spread += [float(np.subtract(*np.percentile(v[max(0, i - 12):i], [90, 10]))) for i in range(6, len(v))]
    print(f"  {name}: spread of the pitch over the last 12 phrases, semitones, 5, 25, 50, 75, 95%", q(spread, 5, 25, 50, 75, 95), {t: round(float(np.mean(np.array(spread) < t)), 2) for t in (3, 4, 5, 6, 7)})


def turns():
    """Several people on one microphone: how often is a phrase called unusual only because somebody else speaks?"""
    # Four meetings, so that a slow machine can do it in time.
    meetings = ["ES2005a", "ES2005b", "ES2012a", "TS3012a"]

    def fetch(m):
        open(f"{m}.wav", "wb").write(get(f"{AMI}amicorpus/{m}/audio/{m}.Mix-Headset.wav"))

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, meetings))
    every, other, same, hours = [], collections.Counter(), collections.Counter(), 0
    outs = run([f"{m}.wav" for m in meetings], "--language", "en")
    curves("meetings", outs)
    for m, o in zip(meetings, outs):
        true = []
        for n in "ABCD":
            for a, _ in re.findall(r"<w ([^>]*)>([^<]*)</w>", get(f"{AMI}ami_public_manual_1.6.2/words/{m}.{n}.words.xml").decode("latin-1")):
                k = dict(re.findall(r'(\w+)="([^"]*)"', a))
                if "starttime" in k and "endtime" in k:
                    true.append((float(k["starttime"]), float(k["endtime"]), n))
        hours += o["seconds"] / 3600
        every += o["phrases"]
        who = []
        for x in o["phrases"]:
            t = collections.Counter()
            for a, b, n in true:
                t[n] += max(0, min(b, x["end"]) - max(a, x["start"]))
            who.append(t.most_common(1)[0][0] if t and max(t.values()) > 0 else None)
        for i, x in enumerate(o["phrases"]):
            before = [w for w in who[max(0, i - 12):i] if w]
            if len(before) >= 6 and who[i]:
                most = collections.Counter(before).most_common(1)[0][0]
                for tag in x["manner"] or ["none"]:
                    (same if who[i] == most else other)[tag] += 1
    print("meetings, four people on one track:", round(hours, 1), "hours, tags per 10 minutes", tags_of(every, hours))
    for tag in ("raises voice", "louder", "quietly", "faster", "slower", "none"):
        print(f"  {tag}: {same[tag]} by the one who spoke most before, {other[tag]} by somebody else")


def alone():
    """One reader for a few minutes (LibriSpeech dev-clean, CC BY 4.0): nobody shouts or whispers, so tags should be rare."""
    import tarfile
    subprocess.run(["curl", "-sfL", "--retry", "5", "-o", "dev.tar.gz", "https://www.openslr.org/resources/12/dev-clean.tar.gz"], check=True)
    subprocess.run(["tar", "-xzf", "dev.tar.gz"], check=True)
    import glob
    import os
    by = collections.defaultdict(list)
    for p in sorted(glob.glob("LibriSpeech/dev-clean/*/*/*.flac")):
        by["-".join(os.path.basename(p).split("-")[:2])].append(p)
    paths = []
    for who, v in sorted(by.items())[::2]:
        name = f"alone-{who}.wav"
        open("list.txt", "w").write("".join(f"file '{p}'\n" for p in v[:16]))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "list.txt", "-ar", "16000", "-ac", "1", name], check=True)
        paths.append(name)
    out = run(paths, "--language", "en")
    curves("readers, half for choosing", out[::2])
    curves("readers, half for checking", out[1::2])
    hours = sum(o["seconds"] for o in out) / 3600
    print("one reader at a time:", len(out), "readings,", round(hours, 2), "hours, tags per 10 minutes", tags_of([x for o in out for x in o["phrases"]], hours))


bad = 0
for part in sys.argv[3:]:
    try:
        globals()[part]()
    except Exception as e:
        bad = 1
        print(part, "FAILED:", repr(e)[:300])
    sys.stdout.flush()
sys.exit(bad)
