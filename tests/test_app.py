"""The standalone app: containers, sound matching, DX7 rendering, the command line."""

import io
import json
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest

from synthport import cli, containers
from synthport.detect import detect
from synthport.engine import note_from_name

from dexed_fixtures import eplano, six_op_stack
from synthport.readers import dexed, rapid

vita = pytest.importorskip("vita")
from synthport import match, score  # noqa: E402

SR = match.SR


def saw(note=48, seconds=2.0):
    t = np.arange(int(SR * seconds)) / SR
    f = match.note_hz(note)
    x = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 20)) * 0.3 * np.exp(-t)
    return np.vstack([x, x])


def rapid_fxp(params: dict) -> bytes:
    text = ",".join(f"{k},{v}" for k, v in params.items()).encode()
    return containers.make_fxp(b"PW_R", b"PW_R" + zlib.compress(text), "Test Rapid")


def test_note_from_file_name():
    assert note_from_name("Bass_C2") == 36
    assert note_from_name("lead F#4") == 66
    assert note_from_name("pad-Bb3-soft") == 58
    assert note_from_name("Vintage Pad 01") is None


def test_resynthesis_sounds_like_the_source():
    target = match.Target(match.prepare(saw(), SR), 48, 2.0)
    found = match.match(target, "saw", "wavetable")
    assert found.method == "wavetable" and found.score > 85
    # and it is playable elsewhere: an octave up should still be a saw an octave up
    r = match.Renderer()
    up = r.render(found.doc, 60, 100, 2.0, 2.0)
    assert match.detect_note(up) == 60


def test_octave_below_the_key_is_found():
    target = match.Target(match.prepare(saw(36), SR), 48, 2.0)
    found = match.match(target, "sub", "wavetable")
    assert found.doc["settings"]["osc_1_transpose"] == -12


def test_registers_follow_the_keyboard():
    """A sine low down and a saw higher up: one preset has to play both."""
    t = np.arange(SR * 2) / SR
    low = np.sin(2 * np.pi * match.note_hz(36) * t) * 0.3
    low = match.Target(np.vstack([low, low]), 36, 2.0)
    high = match.Target(match.prepare(saw(72), SR), 72, 2.0)
    found = match.match(high, "two", "wavetable", others=[low])
    renderer = match.Renderer()
    for target in (low, high):
        out = renderer.render(found.doc, target.note, 100, 2.0, 2.0)
        assert score.similarity(target.audio, out) > 80


def test_silence_is_refused():
    with pytest.raises(match.MatchError):
        match.prepare(np.zeros((2, 1000)), SR)


def test_dx7_renderer_is_audible_and_pitched():
    voice = dexed.parse_syx(dexed.single_dump(eplano()))[0][0]
    audio = dexed.render(voice, 60, 100, 0.5, 1.0)
    assert np.isfinite(audio).all() and 0.05 < np.abs(audio).max() <= 1.0
    assert dexed.render(dexed.parse_syx(dexed.single_dump(six_op_stack()))[0][0], 48).any()


def test_score_is_100_for_itself_and_low_for_something_else():
    a = saw()
    noise = np.random.default_rng(1).normal(0, 0.1, a.shape)
    assert score.similarity(a, a) == 100
    assert score.similarity(a, noise) < 50


def test_fxb_bank_is_split(tmp_path):
    programs = [containers.make_fxp(b"cjs3", b"sub3" + bytes(40), f"P{i}") for i in range(3)]
    header = b"CcnK" + struct.pack(">i", 0) + b"FxBk" + struct.pack(">I", 2) + b"cjs3" + bytes(136)
    bank = tmp_path / "bank.fxb"
    bank.write_bytes(header + b"".join(programs))
    assert [m.name for m in containers.unpack(bank, {".fxp"})] == ["P0.fxp", "P1.fxp", "P2.fxp"]


def test_zip_paths_cannot_escape(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../../evil.fxp", b"x")
        z.writestr("readme.txt", b"x")
    assert [m.name for m in containers.unpack(archive, {".fxp"})] == ["evil.fxp"]


def test_nks_state_becomes_a_preset(tmp_path):
    state = b"XferJson" + bytes(20)
    pchk = struct.pack("<I", 1) + state
    body = b"NIKS" + b"PCHK" + struct.pack("<I", len(pchk)) + pchk
    path = tmp_path / "x.nksf"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    (member,) = containers.unpack(path, set())
    assert member.name == "x.SerumPreset" and member.data == state


def test_rapid_is_detected_and_read(tmp_path):
    path = tmp_path / "r.fxp"
    path.write_bytes(rapid_fxp({"PluginName": "Rapid", "1-OscA-Enabled": 1, "1-OscA-Unison": 0.2}))
    assert detect(path).synth == "rapid"
    patch = rapid.patches_from_file(str(path))[0][0]
    assert patch.oscillators[0].unison_voices == 4
    assert patch.report.status == "approx"


def test_unknown_plugin_says_what_to_do(tmp_path):
    path = tmp_path / "u.fxp"
    path.write_bytes(containers.make_fxp(b"ZZZZ", bytes(8), "Mystery"))
    found = detect(path)
    assert not found.native and "--plugin" in found.reason


def test_template_cannot_leave_the_output_folder():
    got = cli.render_template(cli.DEFAULT_TEMPLATE, {"name": "..\\..\\x", "synth": "..", "folder": "../up/CON",
                                                     "ext": "vital"})
    assert ".." not in got.parts and not got.is_absolute() and "_CON" in got.parts


def test_command_line_end_to_end(tmp_path, capsys):
    source = tmp_path / "in" / "Keys"
    source.mkdir(parents=True)
    (source / "piano.syx").write_bytes(dexed.single_dump(eplano()))
    args = [str(tmp_path / "in"), "-P", str(tmp_path / "out"), "--report", str(tmp_path / "r.json"),
            "--ignore-config"]
    assert cli.main(args) == 0
    made = tmp_path / "out" / "dexed" / "Keys" / "E.PIANO 1.vital"
    assert json.loads(made.read_text(encoding="utf-8"))["settings"]
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))[0]["status"] == "approx"
    assert cli.main(args) == 0                      # same content: not duplicated
    assert [p.name for p in made.parent.iterdir()] == ["E.PIANO 1.vital"]
    made.write_text("mine", encoding="utf-8")       # different content: never overwritten
    assert cli.main(args) == 0
    assert made.read_text(encoding="utf-8") == "mine"
    assert (made.parent / "E.PIANO 1 (2).vital").exists()


def test_a_bad_file_does_not_stop_the_batch(tmp_path):
    (tmp_path / "bad.fxp").write_bytes(b"not a preset")
    (tmp_path / "good.syx").write_bytes(dexed.single_dump(eplano()))
    assert cli.main([str(tmp_path), "-P", str(tmp_path / "out"), "--ignore-config", "-q"]) == 1
    assert list((tmp_path / "out").rglob("*.vital"))
