"""Tests for distributed rendering, the optimizer, registration, and
the real-time engine, including every negative control."""

import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neurobeat.bci import BCISession  # noqa: E402
from neurobeat.distributed import (  # noqa: E402
    chunk_bounds,
    render_distributed,
    verify_chunked_equals_direct,
)
from neurobeat.dsp import render  # noqa: E402
from neurobeat.midi_json import fallback_compose, write_midi  # noqa: E402
from neurobeat.optimizer import (  # noqa: E402
    AzureQuantumAdapter,
    NotConfiguredError,
    optimize_plugin_cluster,
    simulated_annealing,
)
from neurobeat.realtime import BufferPool, OSCListener, RealTimeEngine  # noqa: E402
from neurobeat.registration import (  # noqa: E402
    UNMEASURED_FIELDS,
    build_provenance_packet,
    build_xml_report,
    sha256_bytes,
    verify_provenance_packet,
    write_provenance_packet,
    write_xml_report,
)

SR = 48000


class TestDistributed(unittest.TestCase):
    def test_chunked_equals_direct(self):
        structure = fallback_compose("Test", "neobaroque", 8.0)
        audio, report = render_distributed(structure, SR)
        direct = render(structure, SR)
        np.testing.assert_array_equal(audio, direct)
        self.assertTrue(report["chunked_equals_direct"])

    def test_verify_helper(self):
        structure = fallback_compose("Test", "neobaroque", 4.0)
        self.assertTrue(verify_chunked_equals_direct(structure, SR))

    def test_chunk_bounds_cover_all_samples(self):
        bounds = chunk_bounds(300_000)
        self.assertEqual(bounds[0][0], 0)
        self.assertEqual(bounds[-1][1], 300_000)
        for (a_start, a_end), (b_start, _b_end) in zip(bounds, bounds[1:]):
            self.assertEqual(a_end, b_start)

    def test_dask_requested_without_dask_falls_back_sequential(self):
        structure = fallback_compose("Test", "neobaroque", 4.0)
        audio, report = render_distributed(structure, SR, use_dask=True)
        self.assertEqual(report["engine"], "sequential")
        self.assertTrue(report["chunked_equals_direct"])


class TestOptimizer(unittest.TestCase):
    def test_annealing_improves_over_baseline(self):
        target = np.array([0.6, 0.3, 0.8])
        objective = lambda x: float(np.sum((np.array(x) - target) ** 2))
        baseline = objective([0.0, 0.0, 0.0])
        result = simulated_annealing(objective, [(0.0, 1.0)] * 3, seed=0, max_iterations=1000)
        self.assertLess(result["best_value"], baseline)
        self.assertLess(result["best_value"], 0.01)
        self.assertEqual(result["solver"], "simulated-annealing-local")

    def test_annealing_reproducible_under_fixed_seed(self):
        objective = lambda x: float(np.sum(np.array(x) ** 2))
        a = simulated_annealing(objective, [(0.0, 1.0)] * 2, seed=2)
        b = simulated_annealing(objective, [(0.0, 1.0)] * 2, seed=2)
        self.assertEqual(a["best_point"], b["best_point"])

    def test_timeout_keeps_best_so_far(self):
        objective = lambda x: float(np.sum(np.array(x) ** 2))
        result = simulated_annealing(objective, [(0.0, 1.0)] * 2, seed=0,
                                     max_iterations=100000, timeout_s=0.05)
        self.assertTrue(result["timed_out"])
        self.assertIn("best_value", result)

    def test_azure_stub_never_invoked_by_default(self):
        result = optimize_plugin_cluster(lambda x: sum(v * v for v in x), [(0.0, 1.0)], seed=0)
        self.assertEqual(result["solver"], "simulated-annealing-local")

    def test_azure_request_raises_not_configured(self):
        adapter = AzureQuantumAdapter()
        with self.assertRaises(NotConfiguredError):
            adapter.optimize(lambda x: 0.0, [(0.0, 1.0)])
        with self.assertRaises(NotConfiguredError):
            optimize_plugin_cluster(lambda x: 0.0, [(0.0, 1.0)], solver="azure")


class TestRegistration(unittest.TestCase):
    def test_provenance_packet_hash_matches_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp, "test.wav")
            with open(wav, "wb") as handle:
                handle.write(b"fake audio bytes")
            packet = build_provenance_packet(wav, "Test", ["Aries Hilton"], "qb-0101", {"x": 1})
            self.assertEqual(packet["audio"]["sha256"], sha256_bytes(b"fake audio bytes"))
            self.assertTrue(verify_provenance_packet(packet, wav))
            self.assertEqual(packet["registration"]["status"], "not-filed")

    def test_packet_verification_fails_on_tampered_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp, "test.wav")
            with open(wav, "wb") as handle:
                handle.write(b"original bytes")
            packet = build_provenance_packet(wav, "Test", ["Aries Hilton"], "qb-0101", {})
            with open(wav, "wb") as handle:
                handle.write(b"tampered bytes")
            self.assertFalse(verify_provenance_packet(packet, wav))

    def test_packet_roundtrip_through_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp, "test.wav")
            with open(wav, "wb") as handle:
                handle.write(b"bytes")
            packet = build_provenance_packet(wav, "Test", ["Aries Hilton"], "qb-0", {})
            path = os.path.join(tmp, "provenance.json")
            write_provenance_packet(packet, path)
            import json
            with open(path, encoding="utf-8") as handle:
                loaded = json.load(handle)
            self.assertEqual(loaded["audio"]["sha256"], packet["audio"]["sha256"])

    def test_xml_report_is_well_formed_and_draft(self):
        packet = {
            "title": "Test",
            "creators": ["Aries Hilton"],
            "created_utc": "2026-12-01T00:00:00+00:00",
            "audio": {"sha256": "abc", "bytes": 123},
        }
        xml_text = build_xml_report(packet, {"measured_latency_ms": 5.4}, UNMEASURED_FIELDS)
        root = ET.fromstring(xml_text)
        self.assertEqual(root.get("status"), "draft")
        measured = {item.get("name"): item.text for item in root.find("measured_values")}
        self.assertEqual(measured["measured_latency_ms"], "5.4")
        unmeasured = {item.get("name"): item.text for item in root.find("unmeasured_fields")}
        self.assertEqual(unmeasured["darpa_sbir_phase"], "unmeasured")
        self.assertEqual(unmeasured["uspto_registration_number"], "unmeasured")
        self.assertIn("project_code", unmeasured)
        self.assertIn("technology_readiness_level", unmeasured)

    def test_xml_report_has_no_registration_number(self):
        packet = {
            "title": "Test",
            "creators": ["Aries Hilton"],
            "created_utc": "2026-12-01T00:00:00+00:00",
            "audio": {"sha256": "abc", "bytes": 123},
        }
        xml_text = build_xml_report(packet, {}, UNMEASURED_FIELDS)
        self.assertNotIn("registration_number", xml_text.replace("uspto_registration_number", "").replace("wipo_registration_number", ""))
        root = ET.fromstring(xml_text)
        self.assertEqual(root.find("registration").text, "not-filed")


class TestRealtime(unittest.TestCase):
    def test_buffer_pool_cycles(self):
        pool = BufferPool(n_buffers=4, buffer_size=8)
        buffers = [pool.acquire() for _ in range(5)]
        self.assertEqual(len(buffers[0]), 8)
        self.assertIs(buffers[0], buffers[4])

    def test_engine_runs_and_reports(self):
        engine = RealTimeEngine(sr=SR, seed=0)
        report = engine.run(seconds=0.5)
        self.assertGreater(report["buffers_processed"], 0)
        self.assertGreaterEqual(report["quantum_share"], 0.0)
        self.assertLessEqual(report["quantum_share"], 1.0)
        self.assertGreater(report["mean_process_ms"], 0.0)

    def test_quantum_share_near_five_percent_over_many_buffers(self):
        engine = RealTimeEngine(sr=SR, seed=42)
        report = engine.run(seconds=2.0)
        self.assertEqual(report["buffers_processed"], 375)  # 2.0 s * 48000 / 256
        self.assertLess(abs(report["quantum_share"] - 0.05), 0.03)

    def test_bci_disconnect_keeps_session_running(self):
        session = BCISession(source="synthetic", seed=0)
        session.disconnect()
        steps = session.run(seconds=0.5)
        self.assertEqual(len(steps), 2)
        for step in steps:
            self.assertEqual(step["filter_cutoff_hz"], 400.0)

    def test_osc_listener_binds_and_stops(self):
        listener = OSCListener(port=19001)
        started = listener.start()
        self.assertTrue(started)
        listener.stop()


if __name__ == "__main__":
    unittest.main()
