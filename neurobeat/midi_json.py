"""MIDI structure schema, validation, deterministic fallback composer,
and a struct-packed MIDI file writer and reader (MIDI 1.0, SMF format 1).

The fallback composer is the deterministic path used whenever the model
composer cannot produce a valid structure. It is a real composition in
D major, not a placeholder: a melody, a bass line, and a pad, built from
a fixed seed so the same prompt always yields the same structure.
"""

from __future__ import annotations

import json
import math
import struct

# MIDI note numbers for D major (D4 = 62).
D_MAJOR_SCALE = [62, 64, 66, 67, 69, 71, 73, 74]

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(midi_number: int) -> str:
    return NOTE_NAMES[midi_number % 12] + str(midi_number // 12 - 1)


class MidiStructureError(ValueError):
    """Raised when a MIDI structure fails schema validation."""


def validate_structure(structure: dict) -> dict:
    """Validate a MIDI structure dict against the composer schema.

    Returns the structure unchanged on success. Raises MidiStructureError
    with a specific reason on failure, so the caller can log it and fall
    back instead of crashing.
    """
    if not isinstance(structure, dict):
        raise MidiStructureError("structure is not a JSON object")
    for key in ("tempo", "time_signature", "duration_seconds", "tracks"):
        if key not in structure:
            raise MidiStructureError(f"missing required key: {key}")
    tempo = structure["tempo"]
    if not isinstance(tempo, (int, float)) or not 20 <= tempo <= 300:
        raise MidiStructureError(f"tempo out of range: {tempo!r}")
    ts = structure["time_signature"]
    if (
        not isinstance(ts, (list, tuple))
        or len(ts) != 2
        or not all(isinstance(x, int) for x in ts)
        or ts[0] < 1
        or ts[1] not in (2, 4, 8, 16)
    ):
        raise MidiStructureError(f"bad time signature: {ts!r}")
    duration = structure["duration_seconds"]
    if not isinstance(duration, (int, float)) or duration <= 0 or duration > 3600:
        raise MidiStructureError(f"bad duration_seconds: {duration!r}")
    tracks = structure["tracks"]
    if not isinstance(tracks, list) or not tracks:
        raise MidiStructureError("tracks must be a non-empty list")
    for track in tracks:
        if not isinstance(track, dict) or "name" not in track or "notes" not in track:
            raise MidiStructureError("each track needs a name and notes")
        if not isinstance(track["notes"], list):
            raise MidiStructureError("track notes must be a list")
        for note in track["notes"]:
            if not isinstance(note, dict):
                raise MidiStructureError("each note must be an object")
            for key in ("pitch", "start", "duration", "velocity"):
                if key not in note:
                    raise MidiStructureError(f"note missing key: {key}")
            if not isinstance(note["pitch"], int) or not 0 <= note["pitch"] <= 127:
                raise MidiStructureError(f"pitch out of range: {note['pitch']!r}")
            if note["start"] < 0 or note["duration"] <= 0:
                raise MidiStructureError("note start/duration out of range")
            if not 0 <= note["velocity"] <= 127:
                raise MidiStructureError(f"velocity out of range: {note['velocity']!r}")
    return structure


def fallback_compose(prompt: str, style: str, duration_seconds: float) -> dict:
    """Deterministic fallback composition.

    A neobaroque-flavoured D major structure: a stepwise melody over a
    D major scale, a bass line on the roots, and a sustained pad. The
    prompt and style are recorded in the structure so the provenance
    packet can say what was asked for, but the notes themselves come
    from the fixed seed, so the output is reproducible.
    """
    tempo = 120
    beat = 60.0 / tempo
    bar = beat * 4
    bars = max(1, int(math.ceil(duration_seconds / bar)))
    total = bars * bar

    melody_notes = []
    # Stepwise melody: walk the D major scale, two notes per beat.
    scale = D_MAJOR_SCALE + [76, 78]
    step = 0
    t = 0.0
    while t < total - beat / 2:
        pitch = scale[step % len(scale)]
        melody_notes.append(
            {
                "pitch": pitch,
                "start": round(t, 6),
                "duration": round(beat / 2, 6),
                "velocity": 96,
            }
        )
        t += beat / 2
        step += 1 if (step // 4) % 2 == 0 else 2
        step = step % len(scale)

    bass_roots = [38, 45, 43, 45]  # D2, A2, G2, A2
    bass_notes = []
    for bar_i in range(bars):
        bass_notes.append(
            {
                "pitch": bass_roots[bar_i % len(bass_roots)],
                "start": round(bar_i * bar, 6),
                "duration": round(bar, 6),
                "velocity": 80,
            }
        )

    pad_notes = []
    for bar_i in range(bars):
        root = [50, 57, 55, 57][bar_i % 4]  # D3, A3, G3, A3
        for interval in (0, 4, 7):
            pad_notes.append(
                {
                    "pitch": root + interval,
                    "start": round(bar_i * bar, 6),
                    "duration": round(bar, 6),
                    "velocity": 56,
                }
            )

    structure = {
        "title": prompt,
        "style": style,
        "tempo": tempo,
        "time_signature": [4, 4],
        "duration_seconds": round(total, 6),
        "tracks": [
            {"name": "melody", "program": 0, "notes": melody_notes},
            {"name": "bass", "program": 32, "notes": bass_notes},
            {"name": "pad", "program": 88, "notes": pad_notes},
        ],
    }
    return validate_structure(structure)


def _vlq(value: int) -> bytes:
    """Encode an integer as a MIDI variable-length quantity."""
    if value < 0:
        raise ValueError("VLQ cannot encode a negative value")
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def _write_track(events: list[tuple[int, bytes]]) -> bytes:
    """Pack a list of (delta_ticks, raw_bytes) events into an MTrk chunk."""
    body = bytearray()
    for delta, raw in events:
        body += _vlq(delta)
        body += raw
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def write_midi(structure: dict, path: str, ticks_per_quarter: int = 480) -> str:
    """Write a validated MIDI structure to a Standard MIDI File, format 1.

    Returns the path written. The writer is struct-packed and deterministic:
    the same structure always produces the same bytes.
    """
    validate_structure(structure)
    tempo = structure["tempo"]
    beat_ticks = ticks_per_quarter
    seconds_per_tick = 60.0 / (tempo * ticks_per_quarter)

    def to_ticks(seconds: float) -> int:
        return int(round(seconds / seconds_per_tick))

    # Conductor track: tempo meta event.
    microseconds = int(round(60_000_000 / tempo))
    conductor = [
        (0, b"\xff\x51\x03" + struct.pack(">I", microseconds)[1:]),
        (0, b"\xff\x2f\x00"),
    ]
    chunks = [b"MThd" + struct.pack(">IHHH", 6, 1, len(structure["tracks"]) + 1, ticks_per_quarter)]
    chunks.append(_write_track(conductor))

    for track in structure["tracks"]:
        events: list[tuple[int, bytes]] = []
        program = track.get("program", 0)
        events.append((0, b"\xc0" + bytes([program & 0x7F])))
        note_events: list[tuple[int, int, bytes]] = []
        for note in track["notes"]:
            on_tick = to_ticks(note["start"])
            off_tick = to_ticks(note["start"] + note["duration"])
            velocity = note["velocity"] & 0x7F
            note_events.append((on_tick, 1, b"\x90" + bytes([note["pitch"] & 0x7F, velocity])))
            note_events.append((off_tick, 0, b"\x80" + bytes([note["pitch"] & 0x7F, 0])))
        note_events.sort(key=lambda item: (item[0], item[1]))
        last_tick = 0
        for tick, _order, raw in note_events:
            events.append((tick - last_tick, raw))
            last_tick = tick
        events.append((0, b"\xff\x2f\x00"))
        chunks.append(_write_track(events))

    data = b"".join(chunks)
    with open(path, "wb") as handle:
        handle.write(data)
    return path


def read_midi(path: str) -> dict:
    """Read back a MIDI file written by write_midi into a structure dict.

    Supports the subset this writer emits (format 1, note on/off, program
    change, tempo meta). Used by the golden-file test and the CLI verify
    step, not as a general MIDI parser.
    """
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:4] != b"MThd" or struct.unpack(">I", data[4:8])[0] != 6:
        raise MidiStructureError("not a Standard MIDI File")
    _fmt, n_tracks, ticks = struct.unpack(">HHH", data[8:14])
    offset = 14
    tempo = 120
    tracks: list[dict] = []
    for _ in range(n_tracks):
        if data[offset:offset + 4] != b"MTrk":
            raise MidiStructureError("expected MTrk chunk")
        length = struct.unpack(">I", data[offset + 4:offset + 8])[0]
        body = data[offset + 8:offset + 8 + length]
        offset += 8 + length
        pos = 0
        tick = 0
        notes: list[dict] = []
        open_notes: dict[int, tuple[int, int]] = {}
        program = 0
        name = f"track-{len(tracks)}"
        while pos < len(body):
            delta = 0
            while True:
                byte = body[pos]
                pos += 1
                delta = (delta << 7) | (byte & 0x7F)
                if not byte & 0x80:
                    break
            tick += delta
            status = body[pos]
            pos += 1
            if status == 0xFF:
                meta_type = body[pos]
                pos += 1
                mlen = body[pos]
                pos += 1
                if meta_type == 0x51 and mlen == 3:
                    microseconds = struct.unpack(">I", b"\x00" + body[pos:pos + 3])[0]
                    tempo = 60_000_000 / microseconds
                pos += mlen
            elif status in (0x90, 0x80):
                pitch, velocity = body[pos], body[pos + 1]
                pos += 2
                seconds_per_tick = 60.0 / (tempo * ticks)
                if status == 0x90 and velocity > 0:
                    open_notes[pitch] = (tick, velocity)
                elif pitch in open_notes:
                    start_tick, vel = open_notes.pop(pitch)
                    notes.append(
                        {
                            "pitch": pitch,
                            "start": round(start_tick * seconds_per_tick, 6),
                            "duration": round((tick - start_tick) * seconds_per_tick, 6),
                            "velocity": vel,
                        }
                    )
            elif status == 0xC0:
                program = body[pos]
                pos += 1
            else:
                raise MidiStructureError(f"unsupported event status: {status:#x}")
        if notes:
            notes.sort(key=lambda n: (n["start"], n["pitch"]))
            tracks.append({"name": name, "program": program, "notes": notes})
    duration = 0.0
    for track in tracks:
        for note in track["notes"]:
            duration = max(duration, note["start"] + note["duration"])
    return {
        "tempo": tempo,
        "time_signature": [4, 4],
        "duration_seconds": round(duration, 6),
        "tracks": tracks,
    }


def structure_to_json(structure: dict) -> str:
    return json.dumps(structure, indent=2, sort_keys=True)
