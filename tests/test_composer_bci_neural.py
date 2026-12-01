"""Tests for the composer (model adapter plus deterministic fallback),
the BCI layer, and the neural stage."""

import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neurobeat.bci import (  # noqa: E402
    BCIDriver,
    BCISession,
    DRIVERS,
    EmotivDriver,
    HardwareNotAvailableError,
    LSLStream,
    OpenBCIDriver,
    SyntheticEEG,
    UnicornDriver,
    band_power,
    map_to_parameters,
    neural_input_vector,
)
from neurobeat.composer import Composer, extract_json  # noqa: E402
from neurobeat.midi_json import MidiStructureError  # noqa: E402
from neurobeat.neural import NeuralSynthesizer, torch_available  # noqa: E402


class TestExtractJson(unittest.TestCase):
    def test_plain_json(self):
        parsed = extract_json('{"tempo": 120, "tracks": []}')
        self.assertEqual(parsed["tempo"], 120)

    def test_json_inside_prose(self):
        parsed = extract_json('Here is your structure:\n{"tempo": 100}\nEnjoy.')
        self.assertEqual(parsed["tempo"], 100)

    def test_no_json_raises(self):
        with self.assertRaises(MidiStructureError):
            extract_json("no json here at all")

    def test_invalid_json_raises(self):
        with self.assertRaises(MidiStructureError):
            extract_json('{"tempo": }')


class TestComposer(unittest.TestCase):
    def test_fallback_when_model_disabled(self):
        composer = Composer(use_model=False)
        structure, source, _note = composer.compose("Test", "neobaroque", 8.0)
        self.assertEqual(source, "fallback")
        self.assertEqual(structure["tempo"], 120)
        self.assertTrue(structure["tracks"])

    def test_fallback_when_adapter_unreachable(self):
        composer = Composer(use_model=True)
        composer.adapter.url = "http://127.0.0.1:1/v1/chat/completions"
        composer.adapter.timeout_s = 2
        structure, source, note = composer.compose("Test", "neobaroque", 8.0)
        self.assertEqual(source, "fallback")
        self.assertIn("fallback", note.lower())
        self.assertTrue(structure["tracks"])

    def test_invalid_model_json_uses_fallback(self):
        composer = Composer(use_model=True)
        composer.adapter = mock.Mock()
        composer.adapter.complete.return_value = "not json at all"
        structure, source, _note = composer.compose("Test", "neobaroque", 8.0)
        self.assertEqual(source, "fallback")

    def test_valid_model_reply_is_used(self):
        reply = (
            '{"tempo": 100, "time_signature": [3, 4], "duration_seconds": 6.0, '
            '"tracks": [{"name": "melody", "program": 0, "notes": ['
            '{"pitch": 62, "start": 0.0, "duration": 0.5, "velocity": 90}]}]}'
        )
        composer = Composer(use_model=True)
        composer.adapter = mock.Mock()
        composer.adapter.complete.return_value = reply
        structure, source, _note = composer.compose("Test", "waltz", 6.0)
        self.assertEqual(source, "model")
        self.assertEqual(structure["tempo"], 100)
        self.assertEqual(structure["time_signature"], [3, 4])

    def test_model_reply_failing_validation_uses_fallback(self):
        composer = Composer(use_model=True)
        composer.adapter = mock.Mock()
        composer.adapter.complete.return_value = '{"tempo": 9999, "time_signature": [4, 4], "duration_seconds": 6.0, "tracks": []}'
        structure, source, _note = composer.compose("Test", "neobaroque", 8.0)
        self.assertEqual(source, "fallback")


class TestSyntheticEEG(unittest.TestCase):
    def test_shape_and_rate(self):
        eeg = SyntheticEEG(seed=0).generate(1.0)
        self.assertEqual(eeg.shape, (250, 8))

    def test_reproducible_under_fixed_seed(self):
        a = SyntheticEEG(seed=4).generate(1.0)
        b = SyntheticEEG(seed=4).generate(1.0)
        np.testing.assert_array_equal(a, b)

    def test_labeled_simulated(self):
        self.assertTrue(SyntheticEEG(seed=0).simulated)

    def test_alpha_band_dominates(self):
        eeg = SyntheticEEG(seed=0, alpha_power=1.0).generate(4.0)
        alpha = band_power(eeg, (8.0, 12.0))
        beta = band_power(eeg, (13.0, 30.0))
        self.assertGreater(alpha, beta)


class TestNeuralInputVector(unittest.TestCase):
    def test_empty_window_gives_zeros(self):
        vector = neural_input_vector(np.zeros((0, 8)))
        self.assertEqual(vector["attention"], 0.0)

    def test_parameters_at_defaults_with_no_eeg(self):
        params = map_to_parameters({"attention": 0.0})
        self.assertEqual(params["filter_cutoff_hz"], 400.0)
        self.assertEqual(params["reverb_mix"], 0.10)
        self.assertEqual(params["tempo_nudge_bpm"], -2.0)

    def test_parameters_stay_in_bounds(self):
        for attention in (0.0, 0.5, 1.0, 2.0, -1.0):
            params = map_to_parameters({"attention": attention})
            self.assertGreaterEqual(params["filter_cutoff_hz"], 400.0)
            self.assertLessEqual(params["filter_cutoff_hz"], 8000.0)
            self.assertGreaterEqual(params["reverb_mix"], 0.10)
            self.assertLessEqual(params["reverb_mix"], 0.40)
            self.assertGreaterEqual(params["tempo_nudge_bpm"], -2.0)
            self.assertLessEqual(params["tempo_nudge_bpm"], 2.0)


class TestDrivers(unittest.TestCase):
    def test_all_drivers_describe_themselves(self):
        for name, cls in DRIVERS.items():
            driver = cls()
            info = driver.describe()
            self.assertEqual(info["device"], driver.device_name)
            self.assertFalse(info["hardware"])

    def test_open_without_hardware_raises(self):
        for cls in (OpenBCIDriver, EmotivDriver, UnicornDriver, BCIDriver):
            with self.assertRaises(HardwareNotAvailableError):
                cls().open()

    def test_emotiv_channel_count(self):
        self.assertEqual(EmotivDriver().n_channels, 14)


class TestBCISession(unittest.TestCase):
    def test_session_runs_and_returns_parameters(self):
        session = BCISession(source="synthetic", seed=0)
        steps = session.run(seconds=1.0)
        self.assertEqual(len(steps), 4)
        for step in steps:
            self.assertIn("filter_cutoff_hz", step)

    def test_disconnect_degrades_to_defaults_and_continues(self):
        session = BCISession(source="synthetic", seed=0)
        session.disconnect()
        params = session.parameters(0.25)
        self.assertEqual(params["filter_cutoff_hz"], 400.0)
        self.assertEqual(params["reverb_mix"], 0.10)


class TestLSL(unittest.TestCase):
    def test_stream_reports_availability_honestly(self):
        stream = LSLStream()
        self.assertIsInstance(stream.available, bool)
        if not stream.available:
            self.assertFalse(stream.create_outlet())
            self.assertIsNone(stream.resolve_inlet(timeout=0.1))


class TestNeuralStage(unittest.TestCase):
    def test_availability_flag_matches_torch(self):
        synth = NeuralSynthesizer()
        self.assertEqual(synth.available, torch_available())

    def test_without_torch_encode_returns_none(self):
        synth = NeuralSynthesizer()
        if not torch_available():
            self.assertIsNone(synth.encode(np.zeros(1024)))
            audio, note = synth.style_transfer(np.zeros(1024), "neobaroque")
            np.testing.assert_array_equal(audio, np.zeros(1024))
            self.assertIn("unavailable", note)


if __name__ == "__main__":
    unittest.main()
