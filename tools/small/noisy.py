"""Spoil clean speech in the ways of meetings and phone calls, always the same way for the same number. Only for fitting."""
import numpy as np


def spoil(x, i, other):
    """x: samples, i: number of the clip, other: another clip (for voices in the background). i % 4 = 0 leaves x as it is."""
    kind, rng = i % 4, np.random.default_rng(1000 + i)
    if kind == 0:
        return x
    x = x.astype(np.float64)
    size = np.sqrt((x ** 2).mean()) + 1e-9
    if kind == 1:  # a room: echo that dies away, a hum of voices, a quiet far microphone
        t = np.arange(int(0.4 * 16000)) / 16000
        room = rng.standard_normal(len(t)) * np.exp(-t * 6.9 / rng.uniform(0.25, 0.6))
        room *= rng.uniform(0.4, 0.9) / np.sqrt((room ** 2).sum())
        room[0] += 1
        n = len(x) + len(room)
        x = np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(room, n), n)[: len(x)]
        v = np.resize(other.astype(np.float64), len(x))
        x += v * size / (np.sqrt((v ** 2).mean()) + 1e-9) * 10 ** (-rng.uniform(12, 20) / 20)
        x *= rng.uniform(0.1, 0.5)
    elif kind == 2:  # a phone line: 300 to 3400 Hz, 8 bits with the usual curve
        f = np.fft.rfft(x)
        hz = np.arange(len(f)) * 16000 / len(x)
        x = np.fft.irfft(f / (1 + (250 / (hz + 1e-3)) ** 6) / (1 + (hz / 3500) ** 16), len(x))
        x /= np.abs(x).max() + 1e-9
        y = np.sign(x) * np.log1p(255 * np.abs(x)) / np.log(256)
        y = np.round(y * 127) / 127
        x = np.sign(y) * (256 ** np.abs(y) - 1) / 255 * 0.5
    else:  # noise that gets weaker towards high tones
        f = np.fft.rfft(rng.standard_normal(len(x)))
        v = np.fft.irfft(f / np.sqrt(np.arange(len(f)) + 20), len(x))
        x += v * size / np.sqrt((v ** 2).mean()) * 10 ** (-rng.uniform(5, 18) / 20)
    top = np.abs(x).max()
    return (x / max(1.0, top / 0.99)).astype(np.float32)
