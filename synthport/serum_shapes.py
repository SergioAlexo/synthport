"""Stand-ins for Serum's own wavetables when Serum's folder is not available.

A Serum preset names its wavetables but does not contain them. The two most common ones are
plain waveforms, so they can be generated instead of falling back to a sine:
  Analog/Basic Shapes   sine, saw, triangle, square. The order follows published tutorials, not
                        a measurement. Shapes switch halfway between frames and do not blend.
  Default Shapes        what an empty table name means; its first frame is a saw
Any other missing table keeps serum2vital's sine placeholder and is named in the report.
"""

from __future__ import annotations

from pathlib import Path

from serum2vital.wavetables import builtin_wavetable

BASIC_SHAPES = ("sine", "saw", "triangle", "square")
_SINE_NOTE = "oscillators use a placeholder sine wavetable"


def _stem(reference: str) -> str:
    return Path(reference.replace("\\", "/")).stem.strip()


def basic_shapes() -> dict:
    tables = [builtin_wavetable(f"{shape}.wav") for shape in BASIC_SHAPES]
    out = tables[0]
    last = len(tables) - 1
    frames = []
    for i, table in enumerate(tables):
        frame = table["groups"][0]["components"][0]["keyframes"][0]
        frame["position"] = 0 if i == 0 else round((i - 0.5) * 256 / last)
        frames.append(frame)
    component = out["groups"][0]["components"][0]
    component["keyframes"] = frames
    component["interpolation_style"] = 0        # none: hold each shape until the next one
    out["name"] = "Basic Shapes (stand-in)"
    return out


def stand_in(reference: str) -> dict | None:
    name = _stem(reference).lower()
    if name == "basic shapes":
        return basic_shapes()
    return builtin_wavetable("saw.wav" if name == "default shapes" else reference)


def fill_missing(conv) -> None:
    """Give every oscillator without a wavetable its stand-in, and say in the notes what was done."""
    conv.notes = [n for n in conv.notes if _SINE_NOTE not in n and not (
        "Basic Shapes" in n and "not found under" in n)]
    for slot, reference in enumerate(conv.wavetable_refs):
        if not reference or conv.wavetables[slot] is not None:
            continue
        table = stand_in(reference)
        conv.wavetables[slot] = table
        if table is None:
            if not any(repr(reference) in n for n in conv.notes):
                conv.note(f"wavetable {_stem(reference)!r} is missing (pass --serum-root); a plain sine is used")
        elif _stem(reference).lower() == "basic shapes":
            conv.note("wavetable 'Basic Shapes' replaced by a generated stand-in")
    if conv.sample_ref and conv.sample is None and conv.settings.get("sample_on", 0) > 0.5:
        if not any(repr(conv.sample_ref) in n for n in conv.notes):
            conv.note(f"noise sample {_stem(conv.sample_ref)!r} is missing (pass --serum-root); white noise is used")
