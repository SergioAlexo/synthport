"""Re-create a sound in Vital from audio alone.

This is the path that works for *any* synth: whatever made the sound, we only need a recording
of it. Two candidate families are built and the one that sounds closer wins:

  wavetable  harmonic resynthesis: one wavetable frame per moment of the note (timbre and
             loudness movement are baked into the frames), played once by an envelope-mode LFO.
             A real synth patch: playable over the whole keyboard, editable.
  sampler    the recording itself in Vital's sample slot, keytracked. Near-exact on the
             recorded note, the usual sampler artefacts away from it. Covers bells, noise,
             drums and FX that are not harmonic.

Candidates are rendered in Vital's own engine and scored against the recording.
"""

from __future__ import annotations

import base64
import copy
import json
import math
from dataclasses import dataclass

import numpy as np

from . import score
from .upm import Envelope, Osc, Patch
from .vital_writer import WAVE_SIZE, build_vital

SR = 44100
N_FRAMES = 96
REGISTER_FRAMES = 64      # per register; three registers fit in Vital's 256
SAMPLER_BELOW = 65.0      # resynthesis worse than this is worth replacing with the recording itself


class MatchError(RuntimeError):
    pass


@dataclass
class Target:
    audio: np.ndarray          # channels x samples at SR
    note: int                  # MIDI note that was played
    hold: float                # seconds the key was held
    velocity: int = 100

    @property
    def total(self) -> float:
        return self.audio.shape[1] / SR


def prepare(audio: np.ndarray, rate: int) -> np.ndarray:
    """2 x n float at SR, leading silence trimmed (a converter has no business copying it)."""
    a = np.atleast_2d(np.nan_to_num(np.asarray(audio, dtype=np.float64)))
    if a.shape[0] == 1:
        a = np.vstack([a, a])
    a = a[:2]
    if rate != SR:
        n = int(round(a.shape[1] * SR / rate))
        x = np.linspace(0, a.shape[1] - 1, n)
        a = np.vstack([np.interp(x, np.arange(a.shape[1]), ch) for ch in a])
    loud = np.flatnonzero(np.abs(a).max(axis=0) > 1e-3 * max(np.abs(a).max(), 1e-9))
    if len(loud) == 0:
        raise MatchError("the audio is silent")
    return a[:, max(0, loud[0] - 64):]


def note_hz(note: float) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


def _loudest_slice(mono: np.ndarray, size: int) -> np.ndarray:
    if len(mono) <= size:
        return np.pad(mono, (0, size - len(mono)))
    hop = size // 4
    starts = range(0, len(mono) - size, hop)
    best = max(starts, key=lambda s: float((mono[s:s + size] ** 2).sum()))
    return mono[best:best + size]


def detect_note(audio: np.ndarray) -> int:
    """Autocorrelation pitch of the loudest part, for recordings whose note was not stated."""
    seg = _loudest_slice(audio.mean(axis=0), 16384)
    spec = np.fft.rfft(seg * np.hanning(len(seg)), 32768)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:16384]
    ac /= ac[0] or 1.0
    lo, hi = int(SR / 2100), int(SR / 30)
    peaks = [i for i in range(lo, hi) if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1]]
    if not peaks:
        return 60
    top = max(ac[i] for i in peaks)
    lag = next(i for i in peaks if ac[i] >= 0.9 * top)     # shortest near-best period
    return int(round(69 + 12 * math.log2((SR / lag) / 440.0)))


def _fundamental(mono: np.ndarray, note: int) -> float:
    """The frequency the harmonic series is built on. A preset played at `note` may sound one or
    two octaves away (oscillator transpose) and slightly detuned."""
    seg = _loudest_slice(mono, 32768)
    mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 131072))
    bin_hz = SR / 131072

    def energy_at(freqs):
        idx = np.round(freqs / bin_hz).astype(int)
        idx = idx[(idx > 2) & (idx < len(mag) - 3)]
        return np.array([mag[i - 2:i + 3].max() ** 2 for i in idx])

    f_key = note_hz(note)
    total = float((mag ** 2).sum()) or 1.0
    scored = []
    for octave in (-3, -2, -1, 0, 1, 2):
        f = f_key * 2 ** octave
        if f < 20 or f > 4000:
            continue
        k = np.arange(1, min(64, int(0.45 * SR / f)) + 1)
        harm = energy_at(k * f)
        odd = harm[0::2].sum() / (harm.sum() or 1.0)
        # A candidate an octave too low has nearly nothing on its odd harmonics.
        scored.append((f, float(harm.sum() / total), float(odd)))
    good = [s for s in scored if s[2] > 0.08]
    if not good:
        good = scored or [(f_key, 0.0, 0.0)]
    best = max(s[1] for s in good)
    f0 = max((s for s in good if s[1] >= 0.85 * best), key=lambda s: s[0])[0]
    cents = np.arange(-60, 61, 2)
    k = np.arange(1, 13)
    fine = [float(energy_at(k * f0 * 2 ** (c / 1200)).sum()) for c in cents]
    return float(f0 * 2 ** (cents[int(np.argmax(fine))] / 1200))


def harmonic_frames(mono: np.ndarray, f0: float, seconds: float, count: int = N_FRAMES,
                    stretch: int = 1) -> tuple[list[np.ndarray], float]:
    """`count` single cycles (`stretch` > 1 writes each cycle for a fundamental that many times
    lower, so registers that sound in different octaves can share one oscillator transpose) spread over [0, seconds], amplitudes as recorded.
    Returns (frames, share of energy the harmonics explain)."""
    period = SR / f0
    size = int(max(1024, min(8192, 4 * period)))
    n_harm = max(1, min(WAVE_SIZE // 2 - 1, int(0.45 * SR / f0)))
    win = np.hanning(size)
    n_harm = min(n_harm, (WAVE_SIZE // 2 - 1) // stretch)
    k = np.arange(1, n_harm + 1)
    basis = np.exp(-2j * np.pi * np.outer(k, np.arange(size)) * f0 / SR)
    padded = np.pad(mono, (size, size))
    end = min(len(mono), int(seconds * SR))
    frames, explained, energy = [], 0.0, 0.0
    for t in np.linspace(0, max(end - 1, 0), count):
        start = int(t) + size // 2
        seg = padded[start:start + size]
        coef = basis @ (seg * win) * 2 / win.sum()
        amp, phase = np.abs(coef), np.angle(coef)
        # Rotate every frame so the fundamental sits at the same phase: neighbouring frames are
        # interpolated by Vital and would cancel otherwise. The rotation is relative to each
        # frame's own start, so relative harmonic phases (the wave shape) are preserved.
        phase = phase - k * phase[0]
        spec = np.zeros(WAVE_SIZE // 2 + 1, dtype=complex)
        spec[k * stretch] = amp * np.exp(1j * phase) * WAVE_SIZE / 2
        frames.append(np.fft.irfft(spec, WAVE_SIZE))
        rms2 = float((seg ** 2 * win).sum() / win.sum())
        explained += min(rms2, float((amp ** 2).sum() / 2))
        energy += rms2
    return frames, explained / (energy or 1.0)


def _b64(a: np.ndarray, dtype: str) -> str:
    return base64.b64encode(a.astype(dtype).tobytes()).decode("ascii")


def _release_seconds(mono: np.ndarray, hold: float) -> float:
    hop = 512
    env = np.sqrt(np.convolve(mono ** 2, np.ones(hop) / hop, "same"))
    off = min(len(env) - 1, int(hold * SR))
    level = env[max(0, off - hop):off + 1].max(initial=0.0)
    if level < 1e-5:
        return 0.05
    below = np.flatnonzero(env[off:] < level * 0.03)
    return float(below[0] / SR) if len(below) else float((len(env) - off) / SR)


def _wavetable_doc(targets: list[Target], name: str) -> tuple[dict, float]:
    """One oscillator, one wavetable. With several targets (one per register, lowest first) the
    table holds a section for each and the played note picks the section, so a fixed filter or
    formant stays roughly where it was instead of sliding with the keyboard."""
    count = N_FRAMES if len(targets) == 1 else REGISTER_FRAMES
    monos = [t.audio.mean(axis=0) for t in targets]
    f0s = [_fundamental(m, t.note) for m, t in zip(monos, targets)]
    semis = [12 * math.log2(f / note_hz(t.note)) for f, t in zip(f0s, targets)]
    base = min(semis)
    frames: list[np.ndarray] = []
    shares = []
    for mono, t, f0, s in zip(monos, targets, f0s, semis):
        stretch = 2 ** max(0, int(round((s - base) / 12)))
        got, explained = harmonic_frames(mono, f0, t.hold, count, stretch)
        frames += got
        shares.append(explained)
    peak = max(float(np.abs(f).max()) for f in frames) or 1.0
    frames = [f / peak for f in frames]

    mid = targets[len(targets) // 2]
    patch = Patch()
    patch.meta.name = name
    patch.oscillators = [Osc(shape="sine", transpose=0.0, level=0.5, random_phase=False)]
    release = _release_seconds(monos[len(targets) // 2], mid.hold)
    patch.envelopes = [Envelope(attack=0.001, decay=0.5, sustain=1.0, release=max(0.01, release))]
    doc = build_vital(patch)
    st = doc["settings"]

    wt = st["wavetables"][0]
    wt["name"] = name
    wt["full_normalize"] = False      # the frames' relative loudness *is* the amplitude envelope
    wt["remove_all_dc"] = True
    spread = 255 / (count - 1) if len(targets) == 1 else 1.0
    wt["groups"][0]["components"][0] = {
        "type": "Wave Source", "interpolation": 1, "interpolation_style": 1,
        "keyframes": [{"position": int(round(i * spread)), "wave_data": _b64(f, "<f4")}
                      for i, f in enumerate(frames)],
    }
    whole = int(round(base))
    st["osc_1_transpose"] = float(max(-48, min(48, whole)))
    st["osc_1_tune"] = max(-1.0, min(1.0, base - whole))
    st["osc_1_wave_frame"] = 0.0
    st["lfos"][0].update({"name": "Time", "num_points": 2, "points": [0, 1, 1, 0], "powers": [0, 0], "smooth": False})
    st["lfo_1_sync"] = 0.0
    st["lfo_1_sync_type"] = 2.0       # "Envelope": runs once per note, then holds the last frame
    st["lfo_1_frequency"] = max(-7.0, min(9.0, math.log2(1.0 / max(mid.hold, 0.05))))
    st["modulations"][0] = {"source": "lfo_1", "destination": "osc_1_wave_frame"}
    st["modulation_1_amount"] = (255.0 if len(targets) == 1 else count - 1) / 256.0
    if len(targets) > 1:
        # A staircase over the keyboard (x = note / 127; Vital stores y upside down).
        last = (len(targets) - 1) * count
        points = [0.0, 1.0]
        for i in range(1, len(targets)):
            edge = (targets[i - 1].note + targets[i].note) / 2 / 127
            points += [edge, 1.0 - (i - 1) * count / last, edge + 1e-4, 1.0 - i * count / last]
        points += [1.0, 0.0]
        st["modulations"][1] = {"source": "note", "destination": "osc_1_wave_frame", "line_mapping": {
            "name": "Registers", "num_points": len(points) // 2, "points": points,
            "powers": [0.0] * (len(points) // 2), "smooth": False}}
        st["modulation_2_amount"] = last / 256.0
    return doc, float(np.mean(shares))


def _sampler_doc(t: Target, name: str) -> dict:
    patch = Patch()
    patch.meta.name = name
    total = t.total
    patch.envelopes = [Envelope(attack=0.001, decay=0.5, sustain=1.0,
                                release=max(0.05, min(total - t.hold, 8.0)))]
    doc = build_vital(patch)
    st = doc["settings"]
    audio = t.audio / (np.abs(t.audio).max() or 1.0) * 0.98
    pcm = np.clip(audio * 32767, -32768, 32767)
    st["sample"] = {"name": name, "length": int(audio.shape[1]), "sample_rate": SR,
                    "samples": _b64(pcm[0], "<i2"), "samples_stereo": _b64(pcm[1], "<i2")}
    st["sample_on"] = 1.0
    st["sample_keytrack"] = 1.0
    st["sample_loop"] = 0.0
    st["sample_random_phase"] = 0.0
    st["sample_level"] = 0.7
    st["sample_transpose"] = float(max(-48, min(48, 60 - t.note)))   # Vital's sample root is note 60
    st["osc_1_on"] = 0.0
    return doc


class Renderer:
    def __init__(self):
        try:
            import vita
        except ImportError as exc:
            raise MatchError("matching needs the 'vita' package") from exc
        self.synth = vita.Synth()
        self.synth.set_sample_rate(SR)

    def render(self, doc: dict, note: int, velocity: int, hold: float, total: float) -> np.ndarray:
        if not self.synth.load_json(json.dumps(doc)):
            raise MatchError("Vital rejected a generated preset")
        return np.nan_to_num(self.synth.render(note, velocity / 127, hold, total))


def _fit_volume(doc: dict, renderer: Renderer, t: Target) -> None:
    """Match loudness with the master volume. The score ignores level, so this is only done once,
    for the candidate that won (each render costs a noticeable fraction of a second)."""
    ref = float(np.sqrt((t.audio ** 2).mean()))
    out = renderer.render(doc, t.note, t.velocity, t.hold, t.total)
    got = float(np.sqrt((out ** 2).mean()))
    if got < 1e-7 or ref < 1e-7:
        return
    # Vital's volume maps to dB as sqrt(value) - 80.
    db = math.sqrt(doc["settings"]["volume"]) - 80 + 20 * math.log10(ref / got)
    doc["settings"]["volume"] = float(max(0.0, min(6.0, db)) + 80) ** 2


def _variants(doc: dict, noisy: float, width: float):
    """Small moves a sound designer would try by ear: unison for width/beating, noise for hiss."""
    for voices, detune in ((3, 2.0), (5, 2.8), (7, 3.5), (7, 4.5)):
        d = copy.deepcopy(doc)
        d["settings"].update({"osc_1_unison_voices": float(voices), "osc_1_unison_detune": detune,
                              "osc_1_stereo_spread": 1.0 if width > 0.1 else 0.0,
                              "osc_1_random_phase": 1.0})
        yield f"unison {voices}", d
    if noisy > 0.1:
        for level in (0.15, 0.35, 0.6):
            d = copy.deepcopy(doc)
            d["settings"].update({"sample_on": 1.0, "sample_level": level * min(1.0, noisy * 2),
                                  "sample_loop": 1.0, "sample_keytrack": 0.0})
            yield f"noise {level}", d


@dataclass
class MatchResult:
    doc: dict
    method: str            # "wavetable" | "sampler"
    score: float
    notes: list[str]


def match(t: Target, name: str, mode: str = "auto", renderer: Renderer | None = None,
          others: list[Target] | None = None) -> MatchResult:
    """mode: auto | wavetable | sampler. `others` are the same preset played in other registers;
    the wavetable then changes with the key and is scored on all of them."""
    renderer = renderer or Renderer()
    ref = score.features(t.audio, SR)
    registers = sorted([t, *(others or [])], key=lambda x: x.note)
    refs = [ref if x is t else score.features(x.audio, SR) for x in registers]

    def rate(doc, targets=None, features=None) -> float:
        return float(np.mean([
            score.compare(f, score.features(renderer.render(doc, x.note, x.velocity, x.hold, x.total), SR))
            for x, f in zip(targets or registers, features or refs)]))

    wt = sm = None
    if mode in ("auto", "wavetable"):
        doc, explained = _wavetable_doc(registers, name)
        best, best_score, used = doc, rate(doc), []
        width = ref["width"]
        # A mono, purely harmonic sound that already matches has nothing left to try.
        if best_score < 95 or width > 0.05 or explained < 0.95:
            for label, cand in _variants(doc, 1.0 - explained, width):
                s = rate(cand)
                if s > best_score + 0.5:
                    best, best_score, used = cand, s, [label]
        notes = [f"harmonic resynthesis explains {explained:.0%} of the signal"]
        if used:
            notes.append(f"added {used[0]} by ear")
        wt = MatchResult(best, "wavetable", best_score, notes)
    if mode == "sampler" or (mode == "auto" and wt.score < SAMPLER_BELOW):
        doc = _sampler_doc(t, name)
        sm = MatchResult(doc, "sampler", 0.0,
                         ["the recording is played by Vital's sampler; most faithful near the recorded note"])
        sm.score = rate(doc)
    if wt is None and sm is None:
        raise MatchError(f"unknown match mode {mode!r}")
    # A sampler copy scores almost perfectly on its own note by construction, so in auto mode it
    # only wins when resynthesis clearly fails.
    found = wt or sm
    if wt and sm and wt.score < sm.score - 25.0:
        found = sm
    _fit_volume(found.doc, renderer, t)
    return found
