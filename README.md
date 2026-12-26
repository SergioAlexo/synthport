# synthport

Turn synth presets into [Vital](https://vital.audio) presets from the command line.

```
synthport "D:\Presets\Serum" --install
synthport bass.fxp bank.syx pack.zip -P converted
synthport Reese_C2.wav
```

Source files are never modified, and existing files are never replaced (unless you pass
`--force-overwrites`).

## What it can convert

| Input | Needs | How |
|---|---|---|
| Serum 1 `.fxp`, Serum 2 `.SerumPreset` | nothing (`--serum-root` for wavetables) | parameters translated |
| Surge XT `.fxp` | nothing; Surge XT installed gives much closer results | translated, or re-created by sound |
| DX7 / Dexed `.syx` | nothing | translated, or re-created from a built-in six-operator render |
| Parawave Rapid `.fxp` | nothing | experimental estimate |
| Syntorial / Primer preset (XML, usually no extension) | nothing | experimental: main knobs translated, LFO and mod envelope are not |
| Another synth with a VST3 | that plugin (`--plugin NAME`) | re-created by sound |
| Any synth at all | a recording of one note | re-created by sound |
| `.fxb` `.vstpreset` `.nksf` `.aupreset` `.vitalbank` `.zip` | | opened, contents converted |

There are two different kinds of conversion:

- **Translated** (`native`): knobs, envelopes and modulation are read from the file. Editable, but
  whatever Vital has no equivalent for is lost. Every loss is listed in `--report`.
- **Re-created by sound** (`wavetable` / `sampler`): the preset is played once and rebuilt in Vital
  from the audio. It is a sound-alike: the original knobs are not there.

Recording a preset: play one note, hold it about 2 seconds, export the audio and put the note in
the file name (`Lead_C3.wav`, C4 = middle C).

Plugin hosting has only been tried with Surge XT. A plugin that keeps its state in an unusual way
may ignore the preset or reject it; a recording always works.

## How close is it?

Measured against the real Surge XT on random factory and third-party patches. The score (0-100)
compares spectrum over time, loudness contour and stereo width.

| Route | Similarity |
|---|---|
| Parameters translated only (120 patches, one note) | median 43 |
| Matched on one note, scored on seven notes (40 patches) | median 68 |
| Matched on three registers (default), same seven notes | median 74 |

So: keep the plugin installed when you convert, expect a good starting point and not a clone, and
expect sounds with heavy modulation or effects to drift furthest.

Serum conversion is [serum2vital](https://github.com/btesser/serum2vital); it has not been scored
here because Serum is not installed. Without `--serum-root`, Serum's "Basic Shapes" and
default tables are replaced by generated waveforms; any other wavetable becomes a placeholder sine
and will not sound right. `--report` names the missing ones.

## Options

`synthport --help` lists everything.

| | |
|---|---|
| `-P DIR` | output folder (default `synthport-out`) |
| `-o TEMPLATE` | names, e.g. `"%(category)s/%(name)s.%(ext)s"` |
| `--install` | write into `Documents\Vital\User\Presets\synthport` |
| `-m auto\|native\|match\|wavetable\|sampler` | force a route |
| `-s` | list what would happen, write nothing |
| `--registers 1\|3` | notes a sound match samples (default 3: low, middle, high) |
| `-j N` | parallel workers |
| `--archive FILE` | skip presets converted on an earlier run |
| `--report FILE.json` | what was exact, estimated and lost |
| `--preview` | also write a `.wav` of each result |
| `-J` | one JSON object per preset on stdout |
| `--list-synths`, `--list-plugins` | what is supported, what is installed |

Defaults can go in `%APPDATA%\synthport\config` (or `synthport.conf` beside the exe), one
option per line.

## Build

```
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\python -m pytest
.venv\Scripts\python build.py        # dist\synthport.exe
```

Python 3.11 or newer. Only the Windows build has been tried.

## For other programs

`synthport version|scan|convert|verify --json` is a JSON-lines interface (one event per line,
ending in `result` or `error`) used by Music Tag Cleaner. It converts file to file only: no plugin
hosting or sound matching.

## Licence

GPL-3.0-or-later (serum2vital, vita and pedalboard are GPL-3). Do not redistribute vendor presets,
wavetables or recordings of them.
