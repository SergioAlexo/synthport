"""Generated replacements for Serum's built-in wavetables."""

import json

import numpy as np
import pytest

pytest.importorskip("serum2vital")
from serum2vital.mapping import Conversion  # noqa: E402

from synthport import serum_shapes  # noqa: E402


def conversion(*refs, **kw):
    kw.setdefault("notes", ["no --serum-root given; oscillators use a placeholder sine wavetable"])
    kw.setdefault("wavetables", [None] * len(refs))
    return Conversion(name="t", wavetable_refs=list(refs), **kw)


def test_known_tables_are_generated_and_unknown_ones_named():
    conv = conversion("\\Analog\\Basic Shapes.wav", "S2 Tables/Default Shapes.wav", "User/Growl.wav")
    serum_shapes.fill_missing(conv)
    assert conv.wavetables[0]["name"].startswith("Basic Shapes") and conv.wavetables[1] and conv.wavetables[2] is None
    text = " | ".join(conv.notes)
    assert "Basic Shapes" in text and "'Growl' is missing" in text and "no --serum-root given" not in text


def test_real_tables_are_kept():
    real = {"name": "real"}
    conv = conversion("Analog/Basic Shapes.wav", wavetables=[real], notes=[])
    serum_shapes.fill_missing(conv)
    assert conv.wavetables == [real] and not conv.notes


def test_missing_noise_is_reported_only_when_audible():
    for on, expected in ((0.0, 0), (1.0, 1)):
        conv = conversion(sample_ref="Organics/AC hum1.wav", settings={"sample_on": on}, notes=[])
        serum_shapes.fill_missing(conv)
        assert len(conv.notes) == expected


@pytest.mark.parametrize("frame,shape", [(0, "sine"), (54, "saw"), (72, "saw"), (150, "triangle"), (240, "square")])
def test_each_position_plays_one_clean_shape(frame, shape):
    vita = pytest.importorskip("vita")
    synth = vita.Synth()
    synth.set_sample_rate(44100)
    synth.load_init_preset()
    doc = json.loads(synth.to_json())
    doc["settings"]["wavetables"][0] = serum_shapes.basic_shapes()
    doc["settings"].update(osc_1_on=1.0, osc_1_wave_frame=float(frame), filter_1_on=0.0)
    assert synth.load_json(json.dumps(doc))
    x = np.asarray(synth.render(45, 1.0, 1.5, 1.5))[0][11025:55125]          # 110 Hz, 1 s
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    h = [spectrum[110 * k - 3:110 * k + 4].max() for k in range(1, 5)]
    second, third = h[1] / h[0], h[2] / h[0]
    want = {"sine": (0, 0), "saw": (1 / 2, 1 / 3), "triangle": (0, 1 / 9), "square": (0, 1 / 3)}[shape]
    assert (second, third) == pytest.approx(want, abs=0.04)
