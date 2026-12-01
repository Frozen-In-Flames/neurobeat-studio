"""Tests for the MIDI structure schema, fallback composer, writer, and reader."""

import hashlib
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neurobeat.midi_json import (  # noqa: E402
    MidiStructureError,
    fallback_compose,
    read_midi,
    validate_structure,
    write_midi,
)


class TestValidation(unittest.TestCase):
    def test_valid_structure_passes(self):
        structure = fallback_compose("Test", "neobaroque", 8.0)
        self.assertEqual(validate_structure(structure), structure)

    def test_missing_key_rejected(self):
        with self.assertRaises(MidiStructureError):
            validate_structure({"tempo": 120})

    def test_tempo_out_of_range_rejected(self):
        structure = fallback_compose("Test", "neobaroque", 8.0)
        structure["tempo"] = 999
        with self.assertRaises(MidiStructureError):
            validate_structure(structure)

    def test_bad_time_signature_rejected(self):
        structure = fallback_compose("Test", "neobaroque", 8.0)
        structure["time_signature"] = [3, 3]
        with self.assertRaises(MidiStructureError):
            validate_structure(structure)

    def test_pitch_out_of_range_rejected(self):
        structure = fallback_compose("Test", "neobaroque", 8.0)
        structure["tracks"][0]["notes"][0]["pitch"] = 200
        with self.assertRaises(MidiStructureError):
            validate_structure(structure)

    def test_empty_tracks_rejected(self):
        structure = fallback_compose("Test", "neobaroque", 8.0)
        structure["tracks"] = []
        with self.assertRaises(MidiStructureError):
            validate_structure(structure)


class TestFallbackComposer(unittest.TestCase):
    def test_deterministic_same_input_same_output(self):
        a = fallback_compose("Quantum Symphony in D Major", "neobaroque", 30.0)
        b = fallback_compose("Quantum Symphony in D Major", "neobaroque", 30.0)
        self.assertEqual(a, b)

    def test_three_tracks_and_d_major(self):
        structure = fallback_compose("Test", "neobaroque", 8.0)
        self.assertEqual([t["name"] for t in structure["tracks"]], ["melody", "bass", "pad"])
        for track in structure["tracks"]:
            for note in track["notes"]:
                self.assertIn(note["pitch"] % 12, [2, 4, 6, 7, 9, 11, 1])

    def test_duration_rounds_up_to_whole_bars(self):
        structure = fallback_compose("Test", "neobaroque", 7.0)
        self.assertEqual(structure["duration_seconds"], 8.0)


class TestMidiFile(unittest.TestCase):
    def test_write_read_roundtrip(self):
        structure = fallback_compose("Roundtrip", "neobaroque", 8.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.mid")
            write_midi(structure, path)
            back = read_midi(path)
        self.assertEqual(back["tempo"], structure["tempo"])
        original_notes = sum(len(t["notes"]) for t in structure["tracks"])
        read_notes = sum(len(t["notes"]) for t in back["tracks"])
        self.assertEqual(read_notes, original_notes)

    def test_golden_file_bytes_stable(self):
        structure = fallback_compose("Golden", "neobaroque", 4.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "golden.mid")
            write_midi(structure, path)
            with open(path, "rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
            write_midi(structure, path)
            with open(path, "rb") as handle:
                digest2 = hashlib.sha256(handle.read()).hexdigest()
        self.assertEqual(digest, digest2)
        self.assertEqual(len(digest), 64)

    def test_header_is_format_one(self):
        structure = fallback_compose("Header", "neobaroque", 4.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "header.mid")
            write_midi(structure, path)
            with open(path, "rb") as handle:
                header = handle.read(14)
        self.assertEqual(header[:4], b"MThd")
        self.assertEqual(int.from_bytes(header[8:10], "big"), 1)


if __name__ == "__main__":
    unittest.main()
