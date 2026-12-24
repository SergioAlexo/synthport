"""Parawave Rapid .fxp reader (experimental).

Rapid's chunk is a 4-byte tag followed by a zlib stream of "name,value,name,value,..." with only
the changed parameters, all normalised 0..1. The names are self-explanatory; the value scales
are NOT known (no Rapid install to calibrate against), so every mapping here is an estimate and
is reported as one. With Rapid installed, `--method match` is far more faithful.
"""

from __future__ import annotations

import struct
import zlib

from ..upm import Envelope, Filter, Fx, Osc, Patch

RAPID_ID = b"PW_R"


class RapidError(ValueError):
    pass


def looks_like_rapid(head: bytes) -> bool:
    return head[:4] == b"CcnK" and head[8:12] == b"FPCh" and head[16:20] == RAPID_ID


def parse(data: bytes) -> dict[str, str]:
    if not looks_like_rapid(data):
        raise RapidError("not a Rapid .fxp")
    size = struct.unpack(">i", data[56:60])[0]
    chunk = data[60:60 + size]
    start = chunk.find(b"\x78", 0, 32)
    if start < 0:
        raise RapidError("no compressed parameter list in the chunk")
    try:
        text = zlib.decompressobj().decompress(chunk[start:], 16 << 20).decode("latin-1")
    except zlib.error as exc:
        raise RapidError(f"parameter list is damaged: {exc}") from exc
    parts = text.split(",")
    return {parts[i]: parts[i + 1] for i in range(0, len(parts) - 1, 2)}


def to_patch(params: dict[str, str], name: str) -> Patch:
    def f(key: str, default: float) -> float:
        try:
            return float(params.get(key, default))
        except ValueError:
            return default

    p = Patch()
    rep = p.report
    p.meta.name = name
    p.meta.source = {"synth": "rapid", "version": params.get("PluginVersion", ""), "file": ""}
    for letter in "ABC":
        pre = f"1-Osc{letter}-"
        if f(pre + "Enabled", 1.0 if letter == "A" else 0.0) < 0.5:
            continue
        voices = 1 + int(round(f(pre + "Unison", 0.0) * 15))
        p.oscillators.append(Osc(
            shape="saw", level=max(0.0, min(1.0, f(pre + "Volume", 0.5))),
            transpose=round((f(pre + "Semitone", 0.5) - 0.5) * 48) + (f(pre + "Cent", 0.5) - 0.5) * 2.0,
            unison_voices=voices, unison_detune_cents=60.0 * f(pre + "Detune", 0.2) if voices > 1 else 0.0))
    if not p.oscillators:
        raise RapidError("no enabled oscillator")
    total = sum(o.level for o in p.oscillators)
    if total > 1.0:
        for o in p.oscillators:
            o.level /= total
    rep.approx("oscillators", "Rapid stores wavetables by package number; saw waves are used")

    env = "1-EnvA-"
    p.envelopes = [Envelope(attack=8 * f(env + "A-Time", 0.0) ** 3, decay=8 * f(env + "D-Time", 0.5) ** 3,
                            sustain=f(env + "S-Level", 1.0), release=8 * f(env + "R-Time", 0.2) ** 3)]
    if "1-Flt-Cutoff" in params or "1-Flt-Type" in params:
        p.filters = [Filter(cutoff_hz=20.0 * 1000.0 ** f("1-Flt-Cutoff", 1.0),
                            resonance=f("1-Flt-Resonance", 0.0))]
    for kind, key in (("chorus", "1-Chorus-Mix"), ("flanger", "1-Flanger-Mix"), ("delay", "1-Delay-Mix"),
                      ("reverb", "1-Reverb-Mix")):
        if f(key, 0.0) > 0.01:
            p.fx.append(Fx(kind, f(key, 0.0)))
    rep.approx("values", "Rapid's knob scales are unknown: pitch, times, detune and mixes are estimates")
    if any(k.startswith("1-Routing-") for k in params):
        rep.drop("modulation", "Rapid's modulation routing table is not decoded")
    if any(k.startswith(("2-", "3-", "4-")) for k in params):
        rep.drop("layers", "only the first of Rapid's layers is converted")
    return p


def patches_from_file(path: str) -> tuple[list[Patch], list[str]]:
    from pathlib import Path

    data = Path(path).read_bytes()
    name = data[28:56].split(b"\0", 1)[0].decode("latin-1").strip()
    stem = Path(path).stem
    return [to_patch(parse(data), stem if len(name) < 2 else name)], []
