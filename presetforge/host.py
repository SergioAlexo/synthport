"""Host an installed synth plugin (VST3) headlessly, via pedalboard.

This is what makes "any synth" possible: a preset whose format nobody has decoded can still
be loaded by the plugin that wrote it, rendered, and re-created from its sound.

State is injected through the JUCE host wrapper: pedalboard's `raw_state` is an XML document
whose <IComponent> is the plugin's own state chunk in JUCE's base64 dialect. For Surge XT
(and every JUCE plugin with VST2 compatibility) that chunk is byte-for-byte the VST2 program
chunk, so an .fxp loads straight into the VST3.
"""

from __future__ import annotations

import io
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100
_B64 = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"


class HostError(RuntimeError):
    pass


def juce_b64encode(data: bytes) -> str:
    """JUCE MemoryBlock::toBase64Encoding: '<size>.' then 6-bit groups, least significant first."""
    n_chars = (len(data) * 8 + 5) // 6
    bits = int.from_bytes(data, "little")
    return f"{len(data)}." + "".join(_B64[(bits >> (6 * i)) & 63] for i in range(n_chars))


def _wrap_state(template: bytes, component: bytes) -> bytes:
    xml = template[8:].rstrip(b"\0")
    body = juce_b64encode(component).encode("ascii")
    new, n = re.subn(rb"<IComponent>.*?</IComponent>", b"<IComponent>" + body + b"</IComponent>", xml, flags=re.S)
    if not n:
        raise HostError("this plugin does not expose a component state to load into")
    new = re.sub(rb"<IEditController>.*?</IEditController>", b"", new, flags=re.S)
    return b"VC2!" + struct.pack("<I", len(new)) + new + b"\0"


def vst3_dirs() -> list[Path]:
    env = os.environ
    if sys.platform == "win32":
        raw = [Path(env.get("COMMONPROGRAMFILES", r"C:\Program Files\Common Files")) / "VST3",
               Path(env.get("LOCALAPPDATA", "")) / "Programs" / "Common" / "VST3"]
    elif sys.platform == "darwin":
        raw = [Path("/Library/Audio/Plug-Ins/VST3"), Path.home() / "Library/Audio/Plug-Ins/VST3"]
    else:
        raw = [Path.home() / ".vst3", Path("/usr/lib/vst3"), Path("/usr/local/lib/vst3")]
    extra = env.get("PRESETFORGE_PLUGIN_PATH")
    if extra:
        raw += [Path(p) for p in extra.split(os.pathsep) if p]
    return [p for p in raw if str(p) and p.is_dir()]


def installed_plugins() -> list[Path]:
    found: list[Path] = []
    for root in vst3_dirs():
        for dirpath, dirs, files in os.walk(root, followlinks=False):
            for d in list(dirs):
                if d.lower().endswith(".vst3"):
                    found.append(Path(dirpath) / d)
                    dirs.remove(d)
            found.extend(Path(dirpath) / f for f in files if f.lower().endswith(".vst3"))
    return sorted(found, key=lambda p: p.name.lower())


def find_plugin(name: str) -> Path | None:
    """A path, or a (partial) plugin name such as "surge xt"."""
    if Path(name).exists():
        return Path(name)
    want = name.lower().removesuffix(".vst3")
    plugins = installed_plugins()
    for p in plugins:
        if p.stem.lower() == want:
            return p
    return next((p for p in plugins if want in p.stem.lower() and "effect" not in p.stem.lower()), None)


def _binary(path: Path) -> Path:
    """A .vst3 bundle folder -> the module inside it (pedalboard rejects some bundles)."""
    if path.is_dir():
        arch = {"win32": "x86_64-win", "darwin": "MacOS"}.get(sys.platform, "x86_64-linux")
        folder = path / "Contents" / arch
        if folder.is_dir() and sys.platform == "win32":
            inner = sorted(folder.glob("*.vst3"))
            if inner:
                return inner[0]
    return path


class Plugin:
    def __init__(self, path: str | Path):
        try:
            import pedalboard
        except ImportError as exc:
            raise HostError("plugin hosting needs the 'pedalboard' package") from exc
        path = Path(path)
        try:
            try:
                self.plugin = pedalboard.load_plugin(str(_binary(path)))
            except ImportError:
                self.plugin = pedalboard.load_plugin(str(path))
        except ValueError as exc:   # multi-plugin modules need a name; take the first
            names = pedalboard.VST3Plugin.get_plugin_names_for_file(str(_binary(path)))
            if not names:
                raise HostError(f"cannot load plugin {path.name}: {exc}") from exc
            self.plugin = pedalboard.load_plugin(str(_binary(path)), plugin_name=names[0])
        except Exception as exc:
            raise HostError(f"cannot load plugin {path.name}: {exc}") from exc
        if not self.plugin.is_instrument:
            raise HostError(f"{path.name} is an effect, not an instrument")
        self.name = self.plugin.name
        self._template = self.plugin.raw_state

    def load_chunk(self, chunk: bytes) -> None:
        """Load a plugin state chunk (the payload of an .fxp / .vstpreset / NKS PCHK)."""
        # No read-back check: some plugins apply state on the next audio block, so raw_state
        # still shows the previous preset here.
        self.plugin.raw_state = _wrap_state(self._template, chunk)

    def load_vstpreset(self, path: str | Path) -> None:
        try:
            self.plugin.load_preset(str(path))
        except Exception as exc:
            raise HostError(f"{self.name} rejected the .vstpreset: {exc}") from exc

    def parameters(self) -> dict[str, tuple[float, str]]:
        """{name: (normalised value, display text)} — what calibration and mapping read."""
        out = {}
        for key, p in self.plugin.parameters.items():
            try:
                out[key] = (float(p.raw_value), str(p))
            except Exception:
                continue
        return out

    def render(self, note: int, velocity: int = 100, hold: float = 1.5, total: float = 2.5) -> np.ndarray:
        midi = [(bytes([0x90, note, velocity]), 0.0), (bytes([0x80, note, 0]), hold)]
        # A short silent pass lets the plugin settle after a state change (smoothed parameters
        # and wavetable loads would otherwise colour the first note).
        self.plugin([], duration=0.25, sample_rate=SAMPLE_RATE, reset=True)
        audio = self.plugin(midi, duration=total, sample_rate=SAMPLE_RATE, reset=False)
        return np.nan_to_num(np.asarray(audio, dtype=np.float32))


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Any audio file pedalboard can open -> (channels x samples float32, sample rate)."""
    from pedalboard.io import AudioFile

    with AudioFile(str(path)) as f:
        rate = int(f.samplerate)
        audio = f.read(min(f.frames, rate * 30))
    return np.asarray(audio, dtype=np.float32), rate


def write_wav(path: str | Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    from pedalboard.io import AudioFile

    buf = np.clip(np.atleast_2d(audio), -1.0, 1.0)
    with AudioFile(str(path), "w", samplerate=rate, num_channels=buf.shape[0]) as f:
        f.write(buf)


__all__ = ["Plugin", "HostError", "installed_plugins", "find_plugin", "read_wav", "write_wav",
           "SAMPLE_RATE", "juce_b64encode", "io"]
