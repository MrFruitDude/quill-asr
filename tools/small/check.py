"""Is zipformer.py right? check.py MODEL_DIR AUDIO_DIR     (needs kaldi-native-fbank and onnxruntime; AUDIO_DIR holds a few 16 kHz files)

Features against kaldi-native-fbank; encoder, prediction network and joiner against the published ONNX files; clips in a batch against clips alone; the search
for many clips at once against a plain one written after the maker's, with a dictionary of paths.
"""
import glob
import math
import sys

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

import zipformer as Z


def kaldi(x):
    o = knf.FbankOptions()
    o.frame_opts.dither, o.frame_opts.snip_edges, o.frame_opts.samp_freq = 0, False, 16000
    o.mel_opts.num_bins, o.mel_opts.high_freq = 80, -400
    f = knf.OnlineFbank(o)
    f.accept_waveform(16000, x.tolist())
    f.input_finished()
    return torch.from_numpy(np.stack([f.get_frame(i) for i in range(f.num_frames_ready)]))


def plain_search(z, x, beam):
    """One clip. x: steps x 512."""
    e = z.lin("joiner.encoder_proj", x)
    paths = {(): 0.0}
    for t in range(len(e)):
        keys = list(paths)
        last = torch.tensor([([-1, -1, 0] + list(k))[-3:] for k in keys])
        lp = z.join(e[t][None], z.predict(last)).log_softmax(-1) + torch.tensor([paths[k] for k in keys])[:, None]
        top, at = lp.flatten().topk(beam)
        new = {}
        for v, a in zip(top.tolist(), at.tolist()):
            k, q = keys[a // lp.shape[1]], a % lp.shape[1]
            k = k + (q,) if q else k
            new[k] = float(np.logaddexp(new[k], v)) if k in new else v
        paths = new
    return list(max(paths, key=lambda k: paths[k] / (len(k) + 3)))


@torch.inference_mode()
def main():
    folder, audio = sys.argv[1:3]
    torch.set_num_threads(4)
    z = Z.Zipformer(folder)
    clips = [torch.from_numpy(sf.read(f, dtype="float32")[0]) for f in sorted(glob.glob(f"{audio}/*.wav") + glob.glob(f"{audio}/*.flac"))[:8]]
    clips = [Z.pieces(x)[0] for x in clips]
    feats = [Z.features(x) for x in clips]
    off = max(float((a - kaldi(x)).abs().max()) for a, x in zip(feats, clips))
    mid = float(np.median([float((a - kaldi(x)).abs().median()) for a, x in zip(feats, clips)]))
    print(f"features against kaldi-native-fbank: {len(clips)} clips, largest difference {off:.1e}, median {mid:.1e} (natural logarithms)")
    run = lambda n: ort.InferenceSession(f"{folder}/onnx/{n}-epoch-99-avg-1.onnx", providers=["CPUExecutionProvider"])
    enc, dec, joi = run("encoder"), run("decoder"), run("joiner")
    print("onnx inputs:", [[(i.name, i.shape) for i in s.get_inputs()] for s in (enc, dec, joi)], [o.name for o in enc.get_outputs()])
    x, n = z.encode(feats)
    alone = worst = published = 0.0
    for i, f in enumerate(feats):
        y, m = z.encode([f])
        assert int(m[0]) == int(n[i]) == y.shape[1]
        alone = max(alone, float((x[i, :n[i]] - y[0]).norm() / y.norm()))
        o = enc.run(None, {enc.get_inputs()[0].name: f[None].numpy(), enc.get_inputs()[1].name: np.array([len(f)], np.int64)})
        o = torch.from_numpy(o[0])[0]
        mine = z.lin("joiner.encoder_proj", y[0]) if o.shape[-1] == 512 else y[0]  # these files hold the projection as well
        cand = min(float((o - q).norm() / o.norm()) for q in (mine, y[0]))
        published = max(published, cand)
    print(f"encoder: batch against alone, off by at most {alone:.1e}; against the published ONNX file at most {published:.1e}")
    last = torch.randint(1, 500, (16, 3))
    d = torch.from_numpy(dec.run(None, {dec.get_inputs()[0].name: last.numpy().astype(np.int64)})[0])
    p = z.predict(last)
    e = z.lin("joiner.encoder_proj", x[0, :16]) if n[0] >= 16 else torch.randn(16, 512)
    j = torch.from_numpy(joi.run(None, {i.name: v.numpy() for i, v in zip(joi.get_inputs(), (e[:len(p)], p[:len(e)]))})[0])
    q = z.join(e, p[:len(e)])
    print(f"prediction network off by {float((d - p).norm() / d.norm()):.1e}, joiner by {float((j - q).norm() / j.norm()):.1e}")
    for beam in (1, 4):
        many = z.search(x, n, beam)
        same = sum([t for t, _ in v] == plain_search(z, x[i, :n[i]], beam) for i, v in enumerate(many))
        print(f"search with {beam} path(s), all clips at once against one by one: {same} of {len(many)} the same")
    for v in z.search(x, n, 4)[:3]:
        print("  ", z.text([t for t, _ in v])[:160])
    


if __name__ == "__main__":
    main()
