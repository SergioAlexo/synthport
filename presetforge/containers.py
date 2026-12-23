"""Wrappers around presets: banks, DAW/host preset files and archives.

`unpack` turns one of these into the plain presets inside it, so every reader and the plugin
host only ever deal with the synth's own bytes.
"""

from __future__ import annotations

import io
import plistlib
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

CONTAINER_EXTENSIONS = {".fxb", ".vstpreset", ".nksf", ".nkspreset", ".aupreset", ".vitalbank", ".zip"}
_MAX_MEMBER = 64 * 1024 * 1024
_MAX_MEMBERS = 20000


class ContainerError(ValueError):
    pass


@dataclass
class Member:
    name: str      # file name to use, with an extension detection understands
    data: bytes


def make_fxp(plugin_id: bytes, chunk: bytes, name: str = "") -> bytes:
    """A VST2 opaque-chunk program file around a raw plugin state."""
    body = (b"FPCh" + struct.pack(">I", 1) + plugin_id + struct.pack(">II", 1, 1)
            + name.encode("latin-1", "replace")[:27].ljust(28, b"\0") + struct.pack(">i", len(chunk)) + chunk)
    return b"CcnK" + struct.pack(">i", len(body)) + body


def fxp_chunk(data: bytes) -> bytes | None:
    """The opaque state of an FPCh .fxp, or None."""
    if len(data) < 60 or data[:4] != b"CcnK" or data[8:12] != b"FPCh":
        return None
    size = struct.unpack(">i", data[56:60])[0]
    return data[60:60 + size] if 0 < size <= len(data) - 60 else data[60:]


def _from_state(state: bytes, name: str) -> Member:
    """A bare plugin state -> the file that synth would have written."""
    if state[:4] == b"CcnK":
        return Member(name + ".fxp", state)
    at = state.find(b"CcnK", 0, 256)          # JUCE's 'VstW' wrapper around a VST2 program
    if at > 0:
        return Member(name + ".fxp", state[at:])
    if state[:8] == b"XferJson":
        return Member(name + ".SerumPreset", state)
    if state[:4] == b"sub3":
        return Member(name + ".fxp", make_fxp(b"cjs3", state, name))
    return Member(name + ".state", state)


def _split_fxb(data: bytes, stem: str) -> list[Member]:
    if len(data) < 160 or data[:4] != b"CcnK":
        raise ContainerError("not a VST2 bank")
    kind, plugin_id = data[8:12], data[16:20]
    if kind == b"FBCh":                        # one opaque blob for the whole bank
        size = struct.unpack(">i", data[156:160])[0]
        return [Member(f"{stem}.fxp", make_fxp(plugin_id, data[160:160 + size], stem))]
    if kind != b"FxBk":
        raise ContainerError("unknown VST2 bank type")
    out, pos = [], 156
    while pos + 8 <= len(data) and data[pos:pos + 4] == b"CcnK" and len(out) < _MAX_MEMBERS:
        size = struct.unpack(">i", data[pos + 4:pos + 8])[0] + 8
        if size <= 8:
            break
        program = data[pos:pos + size]
        name = program[28:56].split(b"\0", 1)[0].decode("latin-1").strip() or f"{stem} {len(out) + 1:03d}"
        out.append(Member(f"{name}.fxp", program))
        pos += size
    if not out:
        raise ContainerError("the bank holds no programs")
    return out


def _vstpreset(data: bytes, stem: str) -> list[Member]:
    if data[:4] != b"VST3" or len(data) < 48:
        raise ContainerError("not a .vstpreset")
    table = struct.unpack("<q", data[40:48])[0]
    if data[table:table + 4] != b"List":
        raise ContainerError("corrupt .vstpreset (no chunk list)")
    count = struct.unpack("<I", data[table + 4:table + 8])[0]
    for i in range(min(count, 32)):
        at = table + 8 + i * 20
        cid = data[at:at + 4]
        offset, size = struct.unpack("<qq", data[at + 4:at + 20])
        if cid == b"Comp":
            return [_from_state(data[offset:offset + size], stem)]
    raise ContainerError(".vstpreset has no component state")


def _nksf(data: bytes, stem: str) -> list[Member]:
    if data[:4] != b"RIFF" or data[8:12] != b"NIKS":
        raise ContainerError("not an NKS preset")
    pos = 12
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        if cid == b"PCHK":
            return [_from_state(data[pos + 12:pos + 8 + size], stem)]   # skip the 4-byte version
        pos += 8 + size + (size & 1)
    raise ContainerError("NKS preset has no plugin state chunk")


def _aupreset(data: bytes, stem: str) -> list[Member]:
    try:
        doc = plistlib.loads(data)
    except Exception as exc:
        raise ContainerError(f"not a property list: {exc}") from exc
    for key in ("jucePluginState", "vstdata", "data"):
        blob = doc.get(key)
        if isinstance(blob, bytes) and len(blob) > 8:
            return [_from_state(blob, doc.get("name") or stem)]
    raise ContainerError("Audio Unit preset holds no plugin state")


def _zip(data: bytes, wanted: set[str]) -> list[Member]:
    out: list[Member] = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                # Only the base name is ever used, so a hostile path cannot escape anywhere.
                base = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
                if info.is_dir() or base.startswith("._") or Path(base).suffix.lower() not in wanted:
                    continue
                if info.file_size > _MAX_MEMBER or len(out) >= _MAX_MEMBERS:
                    continue
                out.append(Member(base, z.read(info)))
    except zipfile.BadZipFile as exc:
        raise ContainerError(f"not a readable archive: {exc}") from exc
    if not out:
        raise ContainerError("the archive holds no presets")
    return out


def unpack(path: Path, wanted: set[str]) -> list[Member] | None:
    """The presets inside a container, or None when `path` is not a container."""
    ext = path.suffix.lower()
    if ext not in CONTAINER_EXTENSIONS:
        return None
    data = path.read_bytes()
    stem = path.stem
    if ext == ".fxb":
        return _split_fxb(data, stem)
    if ext == ".vstpreset":
        return _vstpreset(data, stem)
    if ext in (".nksf", ".nkspreset"):
        return _nksf(data, stem)
    if ext == ".aupreset":
        return _aupreset(data, stem)
    return _zip(data, wanted | CONTAINER_EXTENSIONS - {".zip"})
