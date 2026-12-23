"""How alike do two renders of the same note sound? 0..100.

Level is normalised away (a converter should not be punished for being 3 dB quieter), so the
score is made of timbre over time (log-mel spectrogram distance), loudness contour
(envelope correlation and error) and stereo width.
"""

from __future__ import annotations

import functools

import numpy as np

SR = 44100
_FFT = 2048
_HOP = 512
_BANDS = 64
_FLOOR_DB = -60.0


@functools.lru_cache(maxsize=4)
def _mel_bank(rate: int) -> np.ndarray:
    def mel(f):
        return 2595 * np.log10(1 + f / 700.0)

    def inv(m):
        return 700 * (10 ** (m / 2595.0) - 1)

    freqs = np.fft.rfftfreq(_FFT, 1.0 / rate)
    edges = inv(np.linspace(mel(30.0), mel(min(18000.0, rate / 2)), _BANDS + 2))
    bank = np.zeros((_BANDS, len(freqs)))
    for i in range(_BANDS):
        lo, mid, hi = edges[i:i + 3]
        up = (freqs - lo) / max(mid - lo, 1e-9)
        down = (hi - freqs) / max(hi - mid, 1e-9)
        bank[i] = np.clip(np.minimum(up, down), 0, None)
        if not bank[i].any():
            bank[i, int(np.argmin(np.abs(freqs - mid)))] = 1.0
    return bank


def _spectrogram(mono: np.ndarray, rate: int) -> np.ndarray:
    if len(mono) < _FFT:
        mono = np.pad(mono, (0, _FFT - len(mono)))
    n = 1 + (len(mono) - _FFT) // _HOP
    idx = np.arange(_FFT)[None, :] + _HOP * np.arange(n)[:, None]
    mag = np.abs(np.fft.rfft(mono[idx] * np.hanning(_FFT), axis=1))
    return (mag ** 2) @ _mel_bank(rate).T


def features(audio: np.ndarray, rate: int = SR) -> dict:
    a = np.atleast_2d(np.nan_to_num(audio)).astype(np.float64)
    mono = a.mean(axis=0)
    spec = _spectrogram(mono, rate)
    peak = float(spec.max())
    width = 0.0
    if a.shape[0] > 1:
        side = a[0] - a[1]
        total = np.sqrt((a[0] ** 2 + a[1] ** 2).mean()) or 1.0
        width = float(np.clip(np.sqrt((side ** 2).mean()) / total, 0, 1.4))
    db = 10 * np.log10(np.maximum(spec / (peak or 1.0), 1e-12))
    env = np.sqrt(spec.sum(axis=1))
    env = env / (env.max() or 1.0)
    return {"db": np.maximum(db, _FLOOR_DB), "env": env, "width": width,
            "silent": float(np.abs(a).max(initial=0.0)) < 1e-4}


def compare(ref: dict, out: dict) -> float:
    if ref["silent"] or out["silent"]:
        return 100.0 if ref["silent"] and out["silent"] else 0.0
    n = max(len(ref["env"]), len(out["env"]))

    def pad(x, fill):
        width = ((0, n - len(x)),) + (((0, 0),) if x.ndim == 2 else ())
        return np.pad(x, width, constant_values=fill)

    d1, d2 = pad(ref["db"], _FLOOR_DB), pad(out["db"], _FLOOR_DB)
    e1, e2 = pad(ref["env"], 0.0), pad(out["env"], 0.0)
    # Only cells where either side is audible count: agreeing on silence is not a match.
    weight = np.clip((np.maximum(d1, d2) - _FLOOR_DB) / -_FLOOR_DB, 0, 1)
    dist = float((np.abs(d1 - d2) * weight).sum() / (weight.sum() or 1.0))    # dB per audible cell
    spectral = max(0.0, 1.0 - dist / 30.0)
    env_err = max(0.0, 1.0 - 2.5 * float(np.abs(e1 - e2).mean()))
    width = max(0.0, 1.0 - abs(ref["width"] - out["width"]))
    return round(100.0 * (0.65 * spectral + 0.28 * env_err + 0.07 * width), 1)


def similarity(ref_audio: np.ndarray, out_audio: np.ndarray, rate: int = SR) -> float:
    return compare(features(ref_audio, rate), features(out_audio, rate))
