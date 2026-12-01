"""Tests for classical DSP and the quantum variation stages."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neurobeat import QUANTUM_DEPTH  # noqa: E402
from neurobeat.dsp import band_rms, delay_reverb, fft_filter, peak, render, rms  # noqa: E402
from neurobeat.midi_json import fallback_compose  # noqa: E402
from neurobeat.quantum_dsp import (  # noqa: E402
    GAIN_BOUND,
    GIBBS_DOWN,
    GIBBS_UP,
    REVERB_BOOST,
    QuantumBackend,
    apply_quantum_stages,
    gibbs_variation,
    quantum_filter,
    quantum_reverb,
)

SR = 48000


def _sine(seconds=1.0, freq=440.0):
    t = np.arange(int(seconds * SR)) / SR
    return np.sin(2 * np.pi * freq * t)


class TestDSP(unittest.TestCase):
    def test_render_deterministic(self):
        structure = fallback_compose("Test", "neobaroque", 4.0)
        a = render(structure, SR)
        b = render(structure, SR)
        np.testing.assert_array_equal(a, b)

    def test_render_length_matches_duration(self):
        structure = fallback_compose("Test", "neobaroque", 4.0)
        audio = render(structure, SR)
        self.assertEqual(len(audio), int(4.0 * SR))

    def test_render_bounded(self):
        structure = fallback_compose("Test", "neobaroque", 4.0)
        audio = render(structure, SR)
        self.assertLessEqual(peak(audio), 1.0)

    def test_fft_filter_unity_gains_unchanged(self):
        audio = _sine()
        out = fft_filter(audio, SR, [1.0] * QUANTUM_DEPTH)
        np.testing.assert_allclose(out, audio, atol=1e-9)

    def test_delay_reverb_zero_mix_is_dry(self):
        audio = _sine()
        out = delay_reverb(audio, SR, 0.0, [256, 512])
        np.testing.assert_allclose(out, audio, atol=1e-12)

    def test_band_rms_returns_one_value_per_band(self):
        audio = _sine()
        result = band_rms(audio, SR, QUANTUM_DEPTH)
        self.assertEqual(len(result), QUANTUM_DEPTH)
        self.assertTrue(all(v >= 0 for v in result))


class TestQuantumBackend(unittest.TestCase):
    def test_band_gains_bounded(self):
        backend = QuantumBackend(seed=7)
        gains = backend.band_gains()
        self.assertEqual(len(gains), QUANTUM_DEPTH)
        for gain in gains:
            self.assertGreaterEqual(gain, 1.0 - GAIN_BOUND)
            self.assertLessEqual(gain, 1.0 + GAIN_BOUND)

    def test_band_gains_reproducible_under_fixed_seed(self):
        a = QuantumBackend(seed=3).band_gains()
        b = QuantumBackend(seed=3).band_gains()
        self.assertEqual(a, b)

    def test_different_seeds_can_differ(self):
        gains = {tuple(QuantumBackend(seed=s).band_gains()) for s in range(5)}
        self.assertGreater(len(gains), 1)

    def test_backend_label_is_honest(self):
        backend = QuantumBackend(seed=0)
        self.assertIn(backend.backend, ("qiskit-aer", "seeded-standin"))

    def test_reverb_boost_is_1_or_105(self):
        backend = QuantumBackend(seed=1)
        self.assertIn(backend.reverb_boost(), (1.0, REVERB_BOOST))

    def test_gibbs_scales_are_12_or_08(self):
        backend = QuantumBackend(seed=2)
        scales = backend.gibbs_scales()
        self.assertEqual(len(scales), 8)
        for scale in scales:
            self.assertIn(scale, (GIBBS_UP, GIBBS_DOWN))


class TestQuantumStages(unittest.TestCase):
    def test_quantum_off_is_bit_identical(self):
        audio = _sine()
        backend = QuantumBackend(seed=5)
        out, report = apply_quantum_stages(audio, SR, backend, enabled=False)
        np.testing.assert_array_equal(out, audio)
        self.assertFalse(report["enabled"])

    def test_quantum_on_differs_but_stays_bounded(self):
        audio = _sine()
        backend = QuantumBackend(seed=5)
        out, report = apply_quantum_stages(audio, SR, backend, enabled=True)
        self.assertTrue(report["enabled"])
        self.assertFalse(np.array_equal(out, audio))
        self.assertLessEqual(peak(out), peak(audio) * 1.5 + 0.1)

    def test_quantum_on_reproducible_under_fixed_seed(self):
        audio = _sine()
        out_a, _ = apply_quantum_stages(audio, SR, QuantumBackend(seed=9), enabled=True)
        out_b, _ = apply_quantum_stages(audio, SR, QuantumBackend(seed=9), enabled=True)
        np.testing.assert_array_equal(out_a, out_b)

    def test_quantum_filter_changes_spectrum_within_bound(self):
        audio = _sine()
        backend = QuantumBackend(seed=4)
        out = quantum_filter(audio, SR, backend)
        self.assertFalse(np.array_equal(out, audio))
        self.assertLessEqual(peak(out), peak(audio) * (1.0 + GAIN_BOUND) + 1e-6)

    def test_gibbs_variation_only_touches_first_eight_samples(self):
        t = np.arange(int(1.0 * SR)) / SR
        audio = np.cos(2 * np.pi * 440.0 * t)  # nonzero first samples
        backend = QuantumBackend(seed=6)
        out = gibbs_variation(audio, backend)
        np.testing.assert_array_equal(out[8:], audio[8:])
        scales = backend.gibbs_scales()
        for i in range(8):
            self.assertAlmostEqual(out[i], audio[i] * scales[i], places=9)

    def test_ab_delta_is_measured_and_nonzero(self):
        audio = _sine()
        backend = QuantumBackend(seed=11)
        on, _ = apply_quantum_stages(audio, SR, backend, enabled=True)
        off, _ = apply_quantum_stages(audio, SR, backend, enabled=False)
        delta = rms(on - off)
        self.assertGreater(delta, 0.0)
        self.assertLess(delta, rms(audio))


if __name__ == "__main__":
    unittest.main()
