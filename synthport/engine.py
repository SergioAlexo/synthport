"""One input file in, converted presets out: pick the best route for each.

Routes, best first:
  native   a reader decodes the file into a real, editable Vital patch
  match    the sound is rendered (by the installed plugin, the built-in DX7 renderer, or it
           already is audio) and re-created in Vital (see match.py)
When both are possible the two are scored against the same reference and the better one is kept.

Nothing here writes to the output folder: results carry the preset as a string, so worker
processes stay side-effect free and one place decides names.
"""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from . import containers
from .detect import AUDIO_EXTENSIONS, VST2_PLUGINS, Detected, detect

NATIVE_GOOD = 80.0       # above this a native patch is not worth second-guessing
NATIVE_BIAS = 8.0        # an editable native patch wins unless a match is clearly closer
HOLD, TOTAL = 2.0, 3.0     # reference note: held, and held plus release tail
REGISTERS = (36, 55, 72)   # where a preset is sampled when it can be played at will
PRESET_EXTENSIONS = {".fxp", ".serumpreset", ".vital", ".syx"}
_SERUM_NAMES = {"serum2": "Serum2"}


@dataclass
class Options:
    method: str = "auto"              # auto | native | match | wavetable | sampler
    plugin: str | None = None         # force this plugin for every input
    use_plugins: bool = True
    note: int | None = None
    registers: int = 3                # 1: match a single note (smaller files, faster)
    serum_root: str | None = None
    max_frames: int | None = None
    preview: bool = False


@dataclass
class Result:
    source: str
    name: str
    synth: str
    status: str = "failed"            # ok | approx | failed
    method: str = ""
    score: float | None = None
    category: str = ""
    author: str = ""
    error: str = ""
    doc: str = ""                     # the .vital file contents
    preview: bytes = b""
    approximated: list = None         # type: ignore[assignment]
    dropped: list = None              # type: ignore[assignment]

    def __post_init__(self):
        self.approximated = self.approximated or []
        self.dropped = self.dropped or []


class Context:
    """Things worth keeping between files: the Vital renderer and loaded plugins."""

    def __init__(self):
        self._renderer = None
        self._plugins: dict[str, object] = {}
        self.serum_cache: dict = {}

    @property
    def renderer(self):
        if self._renderer is None:
            from .match import Renderer
            self._renderer = Renderer()
        return self._renderer

    def plugin(self, name: str):
        """A loaded plugin, or None if it is not installed. Load errors are remembered."""
        if name not in self._plugins:
            from . import host
            path = host.find_plugin(name)
            try:
                self._plugins[name] = host.Plugin(path) if path else None
            except host.HostError as exc:
                self._plugins[name] = exc
        got = self._plugins[name]
        if isinstance(got, Exception):
            raise got
        return got


# --------------------------------------------------------------------------- reading

def _native_patches(path: Path, d: Detected) -> list:
    """[(patch | None, error | None, dx_voice | None)] for the UPM-based readers."""
    if d.synth == "surge":
        from .readers import surge
        data = path.read_bytes()
        sf = surge.parse_fxp(data)
        try:
            return [(surge.to_patch(sf, str(path)), None, None)]
        except surge.SurgeError as exc:
            return [(None, str(exc), None)]
    if d.synth == "rapid":
        from .readers import rapid
        patches, _ = rapid.patches_from_file(str(path))
        return [(patches[0], None, None)]
    if d.synth == "syntorial":
        from .readers import syntorial
        patches, _ = syntorial.patches_from_file(str(path))
        return [(patches[0], None, None)]
    from .readers import dexed
    voices, warnings = dexed.parse_syx(path.read_bytes())
    out = []
    for voice in voices:
        try:
            patch = dexed.to_patch(voice, str(path))
            for w in warnings:
                patch.report.approx("file", w)
            out.append((patch, None, voice))
        except Exception as exc:
            out.append((None, str(exc), voice))
    return out


def _serum(path: Path, d: Detected, opts: Options, ctx: Context) -> Result:
    from serum2vital.convert import convert_file
    from serum2vital.writer import write

    from .convert import classify_notes, make_options
    from .serum_shapes import fill_missing

    res = Result(str(path), d.name, d.synth, method="native")
    conv = convert_file(path, make_options(opts.serum_root, opts.max_frames), ctx.serum_cache)
    fill_missing(conv)
    res.approximated, res.dropped = classify_notes(list(conv.notes))
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "preset.vital"
        write(conv, target)
        res.doc = target.read_text(encoding="utf-8")
    res.status = "approx" if (res.approximated or res.dropped) else "ok"
    return res


# --------------------------------------------------------------------------- references

def _notes(opts: Options) -> tuple[int, ...]:
    """A stated note means "compare here"; otherwise low, middle and high."""
    if opts.note is not None or opts.registers < 3:
        return (opts.note if opts.note is not None else 48,)
    return REGISTERS


def _audible(renders: dict) -> dict | None:
    """Split patches and drums are silent in some registers; match the ones that sound."""
    import numpy as np

    kept = {n: a for n, a in renders.items() if float(np.abs(a).max()) > 1e-3}
    return kept or None

def _plugin_reference(path: Path, d: Detected, opts: Options, ctx: Context):
    """The preset as its own plugin plays it (channels x samples), or None if not installed."""
    name = opts.plugin or d.plugin or next((p for k, p in VST2_PLUGINS.values() if k == d.synth), None)
    if d.synth == "serum2":
        name = opts.plugin or _SERUM_NAMES["serum2"]
    if not name or not (opts.use_plugins or opts.plugin):
        return None
    plugin = ctx.plugin(name)
    if plugin is None:
        if opts.plugin:
            raise RuntimeError(f"plugin not found: {opts.plugin}")
        return None
    data = path.read_bytes()
    chunk = containers.fxp_chunk(data)
    if chunk is None:
        chunk = data
    plugin.load_chunk(chunk)
    return _audible({n: plugin.render(n, 100, HOLD, TOTAL) for n in _notes(opts)})


def _match(reference: dict, name: str, mode: str, ctx: Context):
    from . import match

    targets = [match.Target(match.prepare(a, match.SR), n, HOLD) for n, a in sorted(reference.items())]
    middle = targets.pop(len(targets) // 2)
    return match.match(middle, name, mode, ctx.renderer, others=targets)


def _rate(doc: dict, reference: dict, ctx: Context) -> float:
    """Mean similarity over every reference note."""
    from . import score

    return round(sum(score.similarity(a, ctx.renderer.render(doc, n, 100, HOLD, TOTAL))
                     for n, a in reference.items()) / len(reference), 1)


def _preview(doc: str, note: int, ctx: Context) -> bytes:
    from . import host

    audio = ctx.renderer.render(json.loads(doc), note, 100, 1.5, 2.5)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "p.wav"
        host.write_wav(target, audio)
        return target.read_bytes()


def _choose(res: Result, patch, reference, opts: Options, ctx: Context) -> Result:
    """Fill res.doc from the native patch, a sound match, or whichever of the two is closer."""
    from .vital_writer import build_vital

    native_doc = None
    if patch is not None and patch.meta.name:
        res.name = patch.meta.name        # the .fxp header garbles non-English names
    if patch is not None and opts.method in ("auto", "native"):
        native_doc = build_vital(patch)
        res.approximated, res.dropped = patch.report.approximated, patch.report.dropped
        res.category, res.author = patch.meta.category, patch.meta.author

    native_score = None
    if native_doc is not None and reference is not None:
        native_score = _rate(native_doc, reference, ctx)

    wants_match = opts.method in ("match", "wavetable", "sampler") or (
        opts.method == "auto" and (native_doc is None or (native_score is not None and native_score < NATIVE_GOOD)))
    if wants_match and reference is not None:
        mode = opts.method if opts.method in ("wavetable", "sampler") else "auto"
        found = _match(reference, res.name, mode, ctx)
        if native_doc is None or found.score > native_score + NATIVE_BIAS:
            if native_score is not None:
                found.notes.append(f"chosen over the parameter translation ({native_score:.0f})")
            found.doc["author"] = res.author
            found.doc["preset_style"] = res.category
            found.doc["comments"] = f"Sound-alike of a {res.synth} preset (synthport {found.method} match)"
            res.doc = json.dumps(found.doc, separators=(",", ":"))
            res.method, res.score, res.status = found.method, found.score, "approx"
            res.approximated = [{"field": "sound", "note": n} for n in found.notes]
            res.dropped = [{"field": "parameters", "note": "sound-alike, not a parameter translation"}]
            return res

    if native_doc is None:
        raise RuntimeError("nothing can read or render this preset: install its plugin (--plugin NAME) "
                           "or record it to a .wav and convert that")
    res.doc = json.dumps(native_doc, separators=(",", ":"))
    res.method, res.score = "native", native_score
    res.status = "approx" if (res.approximated or res.dropped) else "ok"
    return res


# --------------------------------------------------------------------------- audio input

_NOTE_RE = re.compile(r"(?<![A-Za-z])([A-G])(#|b)?(-?\d)(?![A-Za-z0-9])")


def note_from_name(stem: str) -> int | None:
    """"Bass_C2.wav" -> 36 (C4 = 60)."""
    m = None
    for m in _NOTE_RE.finditer(stem):
        pass
    if not m:
        return None
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1)]
    base += {"#": 1, "b": -1, None: 0}[m.group(2)]
    midi = base + 12 * (int(m.group(3)) + 1)
    return midi if 0 <= midi <= 127 else None


def _audio(path: Path, opts: Options, ctx: Context) -> Result:
    from . import host, match

    audio, rate = host.read_wav(path)
    a = match.prepare(audio, rate)
    note = opts.note if opts.note is not None else note_from_name(path.stem)
    res = Result(str(path), path.stem, "audio")
    if note is None:
        note = match.detect_note(a)
        res.approximated.append({"field": "note", "note": f"played note detected as MIDI {note}; "
                                 "pass --note if the preset sounds transposed"})
    total = a.shape[1] / match.SR
    loud = [i for i in range(0, a.shape[1], 2048) if abs(a[:, i:i + 2048]).max() > 0.1 * abs(a).max()]
    hold = min(total, (loud[-1] + 2048) / match.SR if loud else total)
    mode = opts.method if opts.method in ("wavetable", "sampler") else "auto"
    found = match.match(match.Target(a, note, max(0.1, hold)), path.stem, mode, ctx.renderer)
    found.doc["comments"] = f"Sound-alike made from audio (synthport {found.method} match)"
    res.doc = json.dumps(found.doc, separators=(",", ":"))
    res.method, res.score, res.status = found.method, found.score, "approx"
    res.approximated += [{"field": "sound", "note": n} for n in found.notes]
    return res


# --------------------------------------------------------------------------- entry point

def _fail(source: str, name: str, synth: str, exc: Exception | str) -> Result:
    text = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
    return Result(source, name, synth, error=text)


def convert_file(path: Path, opts: Options, ctx: Context) -> list[Result]:
    """Every preset found in `path`. Failures come back as results, never as exceptions."""
    try:
        members = containers.unpack(path, PRESET_EXTENSIONS | AUDIO_EXTENSIONS)
    except Exception as exc:
        return [_fail(str(path), path.stem, "unknown", exc)]
    if members is not None:
        out: list[Result] = []
        with tempfile.TemporaryDirectory() as tmp:
            for i, m in enumerate(members):
                sub = Path(tmp) / str(i)
                sub.mkdir()
                safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", m.name)[-120:] or "preset"
                (sub / safe).write_bytes(m.data)
                for r in convert_file(sub / safe, opts, ctx):
                    r.source = f"{path}!{safe}"
                    out.append(r)
        return out

    try:
        d = detect(path)
    except Exception as exc:
        return [_fail(str(path), path.stem, "unknown", exc)]
    src = str(path)
    note = opts.note or 48
    try:
        if d.synth == "audio":
            results = [_audio(path, opts, ctx)]
        elif d.synth == "vital":
            text = path.read_text(encoding="utf-8")
            results = [Result(src, d.name, "vital", "ok", "copy", doc=text)]
        elif d.synth in ("serum1", "serum2") and opts.method in ("auto", "native"):
            results = [_serum(path, d, opts, ctx)]
            reference = None
            try:
                reference = _plugin_reference(path, d, opts, ctx)
            except Exception as exc:
                results[0].approximated.append({"field": "plugin", "note": f"not verified: {exc}"})
            if reference is not None:
                res = results[0]
                res.score = _rate(json.loads(res.doc), reference, ctx)
                if res.score < NATIVE_GOOD and opts.method == "auto":
                    found = _match(reference, res.name, "auto", ctx)
                    if found.score > res.score + NATIVE_BIAS:
                        res.doc = json.dumps(found.doc, separators=(",", ":"))
                        res.method, res.score, res.status = found.method, found.score, "approx"
                        res.approximated = [{"field": "sound", "note": n} for n in found.notes]
                        res.dropped = [{"field": "parameters", "note": "sound-alike, not a parameter translation"}]
        elif d.synth == "dexed":
            results = _dexed(path, d, opts, ctx)
        elif not d.supported:
            results = [_fail(src, d.name, d.synth, d.reason or "unsupported")]
        else:
            patch, read_error = None, None
            if d.native and d.synth in ("surge", "rapid", "syntorial"):
                patch, read_error, _ = _native_patches(path, d)[0]
            res = Result(src, d.name, d.synth)
            reference = None
            if opts.method != "native":
                try:
                    reference = _plugin_reference(path, d, opts, ctx)
                except Exception as exc:
                    if patch is None:
                        raise
                    patch.report.approx("plugin", f"not verified: {exc}")
            if patch is None and reference is None:
                raise RuntimeError(read_error or d.reason or "no reader and no plugin for this preset")
            results = [_choose(res, patch, reference, opts, ctx)]
    except Exception as exc:
        results = [_fail(src, d.name, d.synth, exc)]

    if opts.preview:
        for r in results:
            if r.doc:
                try:
                    r.preview = _preview(r.doc, note, ctx)
                except Exception as exc:
                    r.approximated.append({"field": "preview", "note": str(exc)})
    return results


def _dexed(path: Path, d: Detected, opts: Options, ctx: Context) -> list[Result]:
    """DX7 voices are checked against the built-in six-operator renderer; no plugin needed."""
    import numpy as np

    from .readers import dexed

    out: list[Result] = []
    seen: dict[str, Result] = {}           # banks often repeat a voice (INIT VOICE especially)
    for patch, error, voice in _native_patches(path, d):
        name = (voice.name if voice else "") or d.name
        res = Result(str(path), name, "dexed")
        key = repr(voice)                  # includes the name, so only true duplicates match
        if key in seen:
            out.append(replace(seen[key]))
            continue
        try:
            reference = None
            lossy = patch is None or any(x["field"].startswith(("operator", "lfo", "pitch"))
                                         for x in patch.report.dropped) or any(
                "feedback" in x["field"] for x in patch.report.approximated)
            if opts.method != "native" and (lossy or opts.method != "auto"):
                renders = {n: dexed.render(voice, n, 100, HOLD, TOTAL) for n in _notes(opts)}
                reference = _audible({n: np.vstack([m, m]) for n, m in renders.items()})
            if patch is None and reference is None:
                raise RuntimeError(error or "unreadable voice")
            seen[key] = _choose(res, patch, reference, opts, ctx)
            out.append(seen[key])
        except Exception as exc:
            out.append(_fail(str(path), name, "dexed", exc))
    return out
