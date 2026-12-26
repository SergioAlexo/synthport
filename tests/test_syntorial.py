"""Syntorial / Primer presets."""

import json

import numpy as np
import pytest

from synthport.cli import collect
from synthport.detect import detect
from synthport.engine import Context, Options, convert_file
from synthport.readers import syntorial
from synthport.scan import expand

BASE = {
    "osc1Fine": "0", "osc1PW": "0.5", "osc2Fine": "0", "osc2Semi": "0", "osc2PW": "0.5", "oscMix": "0",
    "subVol": "-82", "noise": "-82", "fm": "0", "key": "0", "cutoff": "0.58", "res": "0", "fEnvAmt": "0",
    "aFilEnv": "0", "dFilEnv": "1890", "sFilEnv": "1", "rFilEnv": "10000", "aAmpEnv": "0", "dAmpEnv": "1890",
    "sAmpEnv": "1", "rAmpEnv": "15", "aModEnv": "0", "dModEnv": "0", "lfoRate": "1", "lfoAmt": "1",
    "mainVol": "0", "porta": "117", "velAmt": "0", "mwAmt": "0", "unisonSpread": "1", "unisonDetune": "0.1",
    "distAmt": "9.86", "chorusMix": "0", "phaserMix": "0", "delayMix": "0", "reverbMix": "0.29",
    "reverbSize": "0.69", "osc1Wave": "1", "osc2Wave": "1", "subWave": "2", "filterType": "3", "lfoDest": "1",
    "unisonVoice": "1", "osc1On": "1", "osc2On": "1", "ring": "0", "sync": "0", "unisonOn": "0", "mono": "1",
    "legato": "0", "poly": "0", "version": "2"}


def xml(**changes) -> bytes:
    attrs = "\r\n           ".join(f'{k}="{v}"' for k, v in {**BASE, **changes}.items())
    return f'<?xml version="1.0" encoding="UTF-8"?>\r\n\r\n<Syntorial {attrs}/>\r\n'.encode()


def patch(**changes):
    return syntorial.to_patch(syntorial.parse(xml(**changes)), "t")


def test_detected_without_an_extension_and_found_in_folders(tmp_path):
    f = tmp_path / "Benny_Benassi_Satisfaction_"
    f.write_bytes(xml())
    (tmp_path / "README").write_text("<?xml version='1.0'?><other/>")
    d = detect(f)
    assert (d.synth, d.name, d.supported) == ("syntorial", "Benny Benassi Satisfaction", True)
    assert expand([str(tmp_path)])[0] == [f]
    assert collect([str(tmp_path)], False)[0] == [(f, "")]
    assert detect(tmp_path / "README").synth == "unknown"


def test_known_settings():
    p = patch()
    assert [(o.shape, o.level) for o in p.oscillators] == [("saw", 1.0)]    # mix 0: oscillator 1 only
    assert p.filters[0].mode == "hp" and 1000 < p.filters[0].cutoff_hz < 1200
    assert p.envelopes[0].release == pytest.approx(0.015) and p.voice.glide_s == pytest.approx(0.117)
    assert p.voice.polyphony == 1 and not p.voice.legato and p.noise == 0
    assert [(x.kind, x.mix) for x in p.fx] == [("distortion", 1.0), ("reverb", 0.29)]
    assert not p.report.dropped


def test_optional_parts():
    p = patch(oscMix="0.25", osc2Semi="7", osc2Wave="2", osc2PW="0.12", subVol="-6", noise="-20",
              fEnvAmt="0.5", unisonOn="1", unisonVoice="3", poly="1", mono="0")
    a, b, sub = p.oscillators
    assert a.level == 0.75 and a.unison_voices == 4 and b.transpose == 7
    assert np.mean(np.array(b.frames[0]) > 0) == pytest.approx(0.12, abs=0.01)
    assert sub.transpose == -12 and sub.level == pytest.approx(0.501, abs=0.01)
    assert p.noise == pytest.approx(0.1) and p.voice.polyphony is None
    assert p.mod_matrix[0].source == "env_2" and p.mod_matrix[0].semitones > 0
    assert patch(mono="0", legato="1").voice.legato


def test_undecoded_settings_are_reported():
    p = patch(lfoDest="3", dModEnv="200", velAmt="0.5", fm="0.2", mainVol="3.5")
    assert {d["field"] for d in p.report.dropped} == {"lfo", "mod envelope", "velocity", "fm", "main volume"}


@pytest.mark.parametrize("data", [b"<?xml version='1.0'?><Syntorial a='1'", b"<Other/>",
                                  b"<!DOCTYPE x [<!ENTITY a 'b'>]><Syntorial a='&a;'/>"])
def test_bad_files_are_refused(data):
    with pytest.raises(syntorial.SyntorialError):
        syntorial.parse(data)


def test_converts_to_a_playable_preset(tmp_path):
    vita = pytest.importorskip("vita")
    f = tmp_path / "Lead_"
    f.write_bytes(xml(legato="1", mono="0"))
    (res,) = convert_file(f, Options(), Context())
    assert res.status == "approx" and res.method == "native" and not res.error
    doc = json.loads(res.doc)
    assert doc["synth_version"] == "1.0.7" and doc["preset_name"] == "Lead" and doc["settings"]["legato"] == 1
    synth = vita.Synth()
    assert synth.load_json(res.doc)
    audio = synth.render(60, 0.8, 0.5, 1.0)
    assert not np.isnan(audio).any() and np.abs(audio).max() > 0.01
