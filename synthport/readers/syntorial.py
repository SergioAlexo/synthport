"""Syntorial / Primer preset reader (experimental).

The file is XML: one <Syntorial .../> element whose attributes are the knobs. There is no public
description of it. Menu numbers and units were worked out by comparing two presets with the
recipes Syntorial publishes for the same sounds:
  stated there    osc wave 1 = saw, filter 3 = high pass, times in ms, distortion 9.86 = 65 %,
                  oscMix 0 = oscillator 1 only, LFO at destination 1 / amount 1 = no modulation
  inferred        the other waves and filters (order of Syntorial's feature list), and the
                  cutoff, detune, reverb and filter envelope scales
Inferred values that matter to a preset are reported as estimates; settings whose meaning is
unknown are reported as dropped, never guessed silently.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

from ..upm import Envelope, Filter, Fx, ModRoute, Osc, Patch

MAX_SIZE = 1 << 20
WAVES = {1: "saw", 2: "square", 3: "triangle", 4: "sine"}
FILTERS = {1: "lp", 2: "bp", 3: "hp"}
SILENT_DB = -80.0            # the level knobs stop at -82, which is off
CUTOFF_SEMITONES = 12 * math.log2(1000)     # 20 Hz .. 20 kHz


class SyntorialError(ValueError):
    pass


def looks_like_syntorial(head: bytes) -> bool:
    """`head`: the first few hundred bytes."""
    text = head.removeprefix(b"\xef\xbb\xbf").lstrip()
    return text.startswith((b"<?xml", b"<Syntorial")) and b"<Syntorial " in text


def is_syntorial_file(path: Path) -> bool:
    """For folder scans: these presets are usually saved without any extension."""
    if path.suffix:
        return False
    try:
        with open(path, "rb") as fh:
            return looks_like_syntorial(fh.read(512))
    except OSError:
        return False


def parse(data: bytes) -> dict[str, str]:
    if len(data) > MAX_SIZE or b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise SyntorialError("not a plain Syntorial preset")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise SyntorialError(f"damaged Syntorial preset: {exc}") from exc
    if root.tag != "Syntorial":
        raise SyntorialError("not a Syntorial preset")
    return dict(root.attrib)


def _gain(db: float) -> float:
    return 0.0 if db <= SILENT_DB else 10 ** (db / 20)


def _pulse(width: float) -> list[float]:
    high = max(1, min(2047, round(width * 2048)))
    return [1.0] * high + [-1.0] * (2048 - high)


def to_patch(params: dict[str, str], name: str) -> Patch:
    def f(key: str, default: float = 0.0) -> float:
        try:
            v = float(params.get(key, default))
        except ValueError:
            return default
        return v if math.isfinite(v) else default

    def on(key: str) -> bool:
        return f(key) >= 0.5

    def unit(key: str, default: float = 0.0) -> float:
        return max(0.0, min(1.0, f(key, default)))

    p = Patch()
    rep = p.report
    p.meta.name = name
    p.meta.source = {"synth": "syntorial", "version": params.get("version", ""), "file": ""}
    p.foreign = dict(params)

    def osc(label: str, wave_key: str, width: float, **kw) -> Osc:
        number = int(f(wave_key, 1))
        shape = WAVES.get(number)
        if shape is None:
            rep.approx(label, f"unknown waveform number {number}; a saw is used")
            shape = "saw"
        elif number != 1:
            rep.approx(label, f"waveform {number} is taken to be {'pulse' if number == 2 else shape}")
        o = Osc(shape=shape, **kw)
        if shape == "square" and abs(width - 0.5) > 0.005:
            o.frames, o.wt_name = [_pulse(width)], "Pulse"
        return o

    # --- oscillators
    voices = 1
    detune = 0.0
    if on("unisonOn"):
        voices = max(2, min(16, int(f("unisonVoice", 1)) + 1))
        detune = 100.0 * max(0.0, f("unisonDetune"))
        rep.approx("unison", f"voice count ({voices}) and detune ({detune:.1f} cents) are estimates")
    unison = {"unison_voices": voices, "unison_detune_cents": detune}
    mix = unit("oscMix")
    if on("osc1On") and mix < 1.0:
        p.oscillators.append(osc("oscillator 1", "osc1Wave", unit("osc1PW", 0.5), level=1.0 - mix,
                                 transpose=f("osc1Fine"), **unison))
    if on("osc2On") and mix > 0.0:
        p.oscillators.append(osc("oscillator 2", "osc2Wave", unit("osc2PW", 0.5), level=mix,
                                 transpose=f("osc2Semi") + f("osc2Fine"), **unison))
    if any(abs(f(k)) > 1e-6 for k in ("osc1Fine", "osc2Fine")):
        rep.approx("fine tune", "read as semitones; the unit is an estimate")
    sub = _gain(f("subVol", -82))
    if sub > 0:
        p.oscillators.append(osc("sub oscillator", "subWave", 0.5, level=min(1.0, sub), transpose=-12))
        rep.approx("sub oscillator", "assumed to play one octave down")
    p.noise = min(1.0, _gain(f("noise", -82)))
    if not p.oscillators and p.noise == 0:
        raise SyntorialError("no audible oscillator")

    # --- filter and envelopes
    def envelope(kind: str) -> Envelope:
        return Envelope(attack=f(f"a{kind}Env") / 1000, decay=f(f"d{kind}Env", 1000) / 1000,
                        sustain=unit(f"s{kind}Env", 1.0), release=f(f"r{kind}Env", 15) / 1000)

    p.envelopes = [envelope("Amp"), envelope("Fil")]
    number = int(f("filterType", 1))
    mode = FILTERS.get(number)
    if mode is None:
        rep.drop("filter", f"unknown filter type number {number}")
    else:
        cutoff = 20.0 * 1000.0 ** unit("cutoff", 1.0)
        p.filters = [Filter(mode=mode, cutoff_hz=cutoff, resonance=unit("res"), keytrack=unit("key"))]
        rep.approx("filter", f"cutoff {cutoff:.0f} Hz and the slope are estimates; the knob scale is not published")
        amount = f("fEnvAmt")
        if abs(amount) > 1e-6:
            p.mod_matrix.append(ModRoute("env_2", "filter_1_cutoff", semitones=amount * CUTOFF_SEMITONES))
            rep.approx("filter envelope", "amount is an estimate")

    # --- effects
    if f("distAmt") > 0.01:
        p.fx.append(Fx("distortion", 1.0, {"type": "soft clip", "drive_db": f("distAmt")}))
        rep.approx("distortion", "Syntorial's distortion curve is not known; soft clipping is used")
    if unit("chorusMix") > 0:
        p.fx.append(Fx("chorus", unit("chorusMix"), {"rate_hz": max(0.01, f("chorusRate", 1.0))}))
        rep.approx("chorus", "rate is an estimate")
    if unit("phaserMix") > 0:
        p.fx.append(Fx("phaser", unit("phaserMix"), {"feedback": unit("phaserFeed")}))
        rep.approx("phaser", "Vital's phaser rate is used")
    if unit("delayMix") > 0:
        p.fx.append(Fx("delay", unit("delayMix"), {"feedback": unit("delayFeed", 0.5)}))
        rep.approx("delay", "the time setting is not decoded; Vital's default time is used")
    if unit("reverbMix") > 0:
        size = unit("reverbSize", 0.5)
        p.fx.append(Fx("reverb", unit("reverbMix"), {"size": size, "decay_s": 0.3 * 20 ** size}))
        rep.approx("reverb", "decay time is estimated from the size knob")

    # --- voice
    p.voice.glide_s = max(0.0, f("porta")) / 1000
    if on("mono") or on("legato"):
        p.voice.polyphony = 1
        p.voice.legato = on("legato")

    # --- settings that are audible but not understood
    if int(f("lfoDest", 1)) != 1 or abs(f("lfoAmt", 1.0) - 1.0) > 1e-3:
        rep.drop("lfo", "LFO destinations are not decoded")
    if f("aModEnv") > 0 or f("dModEnv") > 0:
        rep.drop("mod envelope", "its destinations are not decoded")
    for key, label in (("velAmt", "velocity"), ("mwAmt", "mod wheel"), ("fm", "fm"),
                       ("ring", "ring modulation"), ("sync", "oscillator sync")):
        if abs(f(key)) > 1e-6:
            rep.drop(label, "not converted")
    if abs(f("mainVol")) > 0.05:
        rep.drop("main volume", f"{f('mainVol'):+.1f} dB; set the level in Vital")
    return p


def patches_from_file(path: str) -> tuple[list[Patch], list[str]]:
    p = Path(path)
    return [to_patch(parse(p.read_bytes()), preset_name(p))], []


def preset_name(path: Path) -> str:
    """The file holds no name, and downloads arrive as Artist_Song_ without an extension."""
    return " ".join(path.stem.replace("_", " ").split()) or path.stem
