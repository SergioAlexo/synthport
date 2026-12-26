"""synthport [OPTIONS] INPUT... — the human command line (yt-dlp style).

`synthport version|scan|convert|verify ...` is the separate JSON-lines interface that other
programs drive (protocol_cli.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
from pathlib import Path

from . import __version__

PROTOCOL_COMMANDS = ("version", "scan", "convert", "verify")
DEFAULT_TEMPLATE = "%(synth)s/%(folder)s/%(name)s.%(ext)s"

SUPPORT = """\
Read directly from the file (no plugin needed)
  Serum 1       .fxp
  Serum 2       .SerumPreset
  Surge XT      .fxp
  DX7 / Dexed   .syx  (single voices and 32-voice banks)
  Rapid         .fxp  (experimental estimate)
  Vital         .vital, .vitalbank (copied / unpacked)

Any other synth, by its sound
  installed VST3 plugin   .fxp .vstpreset .nksf .aupreset   (use --plugin NAME if not detected)
  a recording             .wav .flac .mp3 .aiff .ogg        (name it like Bass_C2.wav, or --note)

Containers, opened automatically
  .fxb .vstpreset .nksf .aupreset .vitalbank .zip
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="synthport", usage="synthport [OPTIONS] INPUT [INPUT...]",
        description="Convert synth presets (or recordings of any synth) to Vital presets. "
                    "Inputs are files or folders. Source files are never modified.")
    p.add_argument("inputs", nargs="*", metavar="INPUT")
    p.add_argument("--version", action="version", version=__version__)

    g = p.add_argument_group("output")
    g.add_argument("-P", "--paths", metavar="DIR", default="synthport-out", help="output folder (default: %(default)s)")
    g.add_argument("-o", "--output", metavar="TEMPLATE", default=DEFAULT_TEMPLATE,
                   help="name template; fields: name, synth, folder, category, author, method, source, ext "
                        "(default: %(default)s)")
    g.add_argument("--install", action="store_true", help="write into your Vital preset folder instead of -P")
    g.add_argument("--force-overwrites", action="store_true", help="replace existing files (default: number them)")
    g.add_argument("--preview", action="store_true", help="also render each result to a .wav")
    g.add_argument("--report", metavar="FILE", help="write what was exact, estimated and lost as JSON")
    g.add_argument("--archive", metavar="FILE", help="remember converted presets and skip them next time")

    g = p.add_argument_group("conversion")
    g.add_argument("-m", "--method", default="auto", choices=("auto", "native", "match", "wavetable", "sampler"),
                   help="auto: translate parameters, check by ear when the plugin is installed, and "
                        "re-create the sound when that is closer (default)")
    g.add_argument("--plugin", metavar="NAME|PATH", help="VST3 that loads these presets")
    g.add_argument("--no-plugins", action="store_true", help="never load installed plugins")
    g.add_argument("--audio", action="store_true", help="also convert audio files found inside folders")
    g.add_argument("--note", type=int, metavar="MIDI", help="note played on recordings / used to compare (C4=60)")
    g.add_argument("--registers", type=int, default=3, choices=(1, 3),
                   help="notes a sound match samples: 3 follows the keyboard better (default), "
                        "1 is faster with smaller files")
    g.add_argument("--serum-root", metavar="DIR", help="Serum preset folder (for its wavetables)")
    g.add_argument("--max-frames", type=int, metavar="N", help="limit Serum wavetable frames")

    g = p.add_argument_group("run")
    g.add_argument("-s", "--simulate", action="store_true", help="list what would be converted, write nothing")
    g.add_argument("-j", "--jobs", type=int, default=0, metavar="N",
                   help="parallel workers (default: half the processors, at most 4)")
    g.add_argument("--timeout", type=float, default=600, metavar="SEC", help="per input file (default: 600)")
    g.add_argument("--abort-on-error", action="store_true", help="stop at the first failure")
    g.add_argument("-q", "--quiet", action="store_true")
    g.add_argument("-J", "--json", action="store_true", help="print one JSON object per preset on stdout")
    g.add_argument("--list-synths", action="store_true", help="what can be converted, and how")
    g.add_argument("--list-plugins", action="store_true", help="VST3 plugins found on this machine")
    g.add_argument("--config-location", metavar="FILE", help="file of options, one or more per line")
    g.add_argument("--ignore-config", action="store_true")
    return p


def _config_args(argv: list[str]) -> list[str]:
    """Options from a config file, placed first so the command line wins."""
    if "--ignore-config" in argv:
        return []
    path = None
    for i, a in enumerate(argv):
        if a == "--config-location" and i + 1 < len(argv):
            path = Path(argv[i + 1])
        elif a.startswith("--config-location="):
            path = Path(a.split("=", 1)[1])
    if path is None:
        base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
        default = Path(base) / "synthport" / "config"
        beside = Path(sys.executable).with_name("synthport.conf") if getattr(sys, "frozen", False) else None
        path = next((p for p in (beside, default) if p and p.is_file()), None)
    if path is None:
        return []
    out: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            # posix=False keeps Windows backslashes; quotes are then stripped by hand.
            out += [t[1:-1] if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'" else t
                    for t in shlex.split(line, posix=False)]
    return out


def collect(inputs: list[str], audio_in_folders: bool) -> tuple[list[tuple[Path, str]], list[str]]:
    """[(file, folder relative to the input it came from)], missing inputs."""
    from .containers import CONTAINER_EXTENSIONS
    from .detect import AUDIO_EXTENSIONS
    from .engine import PRESET_EXTENSIONS
    from .readers.syntorial import is_syntorial_file

    wanted = PRESET_EXTENSIONS | CONTAINER_EXTENSIONS
    if audio_in_folders:
        wanted = wanted | AUDIO_EXTENSIONS
    files: list[tuple[Path, str]] = []
    missing: list[str] = []
    seen: set[str] = set()

    def add(f: Path, rel: str) -> None:
        key = os.path.normcase(os.path.abspath(f))
        if key not in seen:
            seen.add(key)
            files.append((f, rel))

    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for root, dirs, names in os.walk(p):
                dirs.sort()
                rel = os.path.relpath(root, p)
                for n in sorted(names):
                    if not n.startswith("._") and (
                            Path(n).suffix.lower() in wanted or is_syntorial_file(Path(root) / n)):
                        add(Path(root) / n, "" if rel == "." else rel)
        elif p.is_file():
            add(p, "")
        else:
            missing.append(raw)
    return files, missing


_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\.|$)", re.IGNORECASE)


def safe_part(text: str) -> str:
    """One path component that is legal everywhere and cannot climb out of the output folder."""
    text = _BAD.sub("_", str(text)).strip(" .")[:150]
    return "_" + text if _RESERVED.match(text) else text


def render_template(template: str, fields: dict[str, str]) -> Path:
    parts = []
    for segment in template.replace("\\", "/").split("/"):
        if segment == "%(folder)s":
            parts += [s for s in (safe_part(x) for x in fields.get("folder", "").replace("\\", "/").split("/")) if s]
            continue
        value = re.sub(r"%\((\w+)\)s", lambda m: safe_part(fields.get(m.group(1), "")), segment)
        value = safe_part(value)
        if value:
            parts.append(value)
    return Path(*parts) if parts else Path("preset.vital")


class Writer:
    """Puts results on disk without ever replacing a file it was not told to."""

    def __init__(self, base: Path, template: str, overwrite: bool):
        self.base, self.template, self.overwrite = base, template, overwrite
        self.claimed: set[str] = set()

    def write(self, result, rel: str, source: Path) -> tuple[Path, bool]:
        """(path, written). Not written when an identical file is already there."""
        fields = {"name": result.name or source.stem, "synth": result.synth, "folder": rel,
                  "category": result.category, "author": result.author, "method": result.method,
                  "source": source.stem, "ext": "vital"}
        target = self.base / render_template(self.template, fields)
        if target.suffix.lower() != ".vital":
            target = target.with_name(target.name + ".vital")
        data = result.doc.encode("utf-8")
        n, candidate = 1, target
        while True:
            key = os.path.normcase(os.path.abspath(candidate))
            is_source = candidate.exists() and source.exists() and os.path.samefile(candidate, source)
            if key in self.claimed and candidate.is_file() and candidate.read_bytes() == data:
                return candidate, False          # a bank with the same voice twice
            if key not in self.claimed and not is_source:
                if not candidate.exists() or self.overwrite:
                    break
                if candidate.read_bytes() == data:
                    self.claimed.add(key)
                    return candidate, False
            n += 1
            candidate = target.with_name(f"{target.stem} ({n}){target.suffix}")
        self.claimed.add(key)
        candidate.parent.mkdir(parents=True, exist_ok=True)
        part = candidate.with_name(candidate.name + ".part")
        part.write_bytes(data)
        part.replace(candidate)
        if result.preview:
            candidate.with_suffix(".wav").write_bytes(result.preview)
        return candidate, True


def vital_preset_folder() -> Path:
    return Path.home() / "Documents" / "Vital" / "User" / "Presets" / "synthport"


def _digest(path: Path, method: str) -> str:
    h = hashlib.sha1(method.encode())     # "method" also carries the register count
    h.update(path.read_bytes())
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in PROTOCOL_COMMANDS:
        from .protocol_cli import main as protocol_main
        return protocol_main(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = build_parser()
    try:
        args = parser.parse_args(_config_args(argv) + argv)
    except (OSError, ValueError) as exc:
        print(f"ERROR: config file: {exc}", file=sys.stderr)
        return 2

    def say(text: str) -> None:
        if not args.quiet:
            print(text, file=sys.stderr if args.json else sys.stdout, flush=True)

    if args.list_synths:
        print(SUPPORT, end="")
        return 0
    if args.list_plugins:
        from .host import installed_plugins
        for plugin in installed_plugins():
            print(f"{plugin.stem:40} {plugin}")
        return 0
    if not args.inputs:
        parser.print_usage(sys.stderr)
        print("synthport: error: give at least one INPUT (or --list-synths)", file=sys.stderr)
        return 2
    if args.serum_root and not Path(args.serum_root).is_dir():
        print(f"ERROR: --serum-root {args.serum_root} is not a folder", file=sys.stderr)
        return 2

    files, missing = collect(args.inputs, args.audio)
    for m in missing:
        print(f"ERROR: not found: {m}", file=sys.stderr)
    if not files:
        print("ERROR: no presets found", file=sys.stderr)
        return 1
    say(f"[synthport] {len(files)} file(s) to convert")

    if args.simulate:
        from .containers import CONTAINER_EXTENSIONS
        from .detect import detect
        for f, _ in files:
            if f.suffix.lower() in CONTAINER_EXTENSIONS:
                line = {"file": str(f), "synth": "container", "name": f.stem}
            else:
                d = detect(f)
                line = {"file": str(f), "synth": d.synth, "name": d.name,
                        "needs": "" if d.native else "plugin or recording"}
            if args.json:
                print(json.dumps(line, ensure_ascii=False))
            else:
                print(f"{line['synth']:10} {line['name'][:40]:40} {line.get('needs', '')}  {f}")
        return 1 if missing else 0

    archive: set[str] = set()
    archive_path = Path(args.archive) if args.archive else None
    if archive_path and archive_path.is_file():
        archive = set(archive_path.read_text(encoding="utf-8").split())
    digests: dict[str, str] = {}
    if archive_path:
        keep = []
        for f, rel in files:
            key = _digest(f, args.method if args.registers == 1 else f"{args.method}/{args.registers}")
            if key in archive:
                continue
            digests[str(f)] = key
            keep.append((f, rel))
        if len(keep) < len(files):
            say(f"[synthport] {len(files) - len(keep)} already in the archive, skipped")
        files = keep

    from .engine import Options
    from .pool import run

    opts = Options(method=args.method, plugin=args.plugin, use_plugins=not args.no_plugins, note=args.note,
                   registers=args.registers,
                   serum_root=args.serum_root, max_frames=args.max_frames, preview=args.preview)
    base = vital_preset_folder() if args.install else Path(args.paths)
    writer = Writer(base, args.output, args.force_overwrites)
    rels = {i: rel for i, (_, rel) in enumerate(files)}
    report, ok, failed, done = [], 0, 0, 0
    try:
        for index, path, results in run([str(f) for f, _ in files], opts,
                                        args.jobs or max(1, min(4, (os.cpu_count() or 2) // 2)), args.timeout):
            done += 1
            source = Path(path)
            clean = True
            for r in results:
                entry = {"source": r.source, "name": r.name, "synth": r.synth, "status": r.status,
                         "method": r.method, "score": r.score, "output": None, "error": r.error or None,
                         "approximated": r.approximated, "dropped": r.dropped}
                where = f"[{done}/{len(files)}] [{r.synth}] {r.name}"
                if r.doc:
                    try:
                        target, written = writer.write(r, rels[index], source)
                        entry["output"] = str(target)
                        ok += 1
                        score = "" if r.score is None else f", similarity {r.score:.0f}/100"
                        say(f"{where}: {r.method}{score}{'' if written else ' (already there)'} -> {target}")
                    except OSError as exc:
                        entry.update(status="failed", error=f"cannot write: {exc}")
                if not entry["output"]:
                    failed += 1
                    clean = False
                    print(f"ERROR: {where}: {entry['error']}", file=sys.stderr, flush=True)
                report.append(entry)
                if args.json:
                    print(json.dumps(entry, ensure_ascii=False), flush=True)
            if archive_path and clean:
                with archive_path.open("a", encoding="utf-8") as fh:
                    fh.write(digests[path] + "\n")
            if failed and args.abort_on_error:
                break
    except KeyboardInterrupt:
        print("\nERROR: interrupted", file=sys.stderr)
        return 130
    finally:
        if args.report:
            Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"[synthport] {ok} converted, {failed} failed -> {base.resolve()}")
    return 1 if (failed or missing) else 0
