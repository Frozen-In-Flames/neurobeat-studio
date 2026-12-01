"""End-to-end CLI and demo integration tests (model path disabled, so
the run is fully deterministic and light on compute)."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neurobeat.cli import main, run_demo  # noqa: E402


class TestCLI(unittest.TestCase):
    def test_compose_fallback_writes_midi(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "comp.mid")
            code = main(["compose", "Test Piece", "--style", "neobaroque",
                         "--duration", "4", "--out", out, "--no-model"])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 100)

    def test_render_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            midi = os.path.join(tmp, "comp.mid")
            wav = os.path.join(tmp, "render.wav")
            main(["compose", "Test", "--duration", "4", "--out", midi, "--no-model"])
            code = main(["render", midi, "--out", wav, "--sr", "22050"])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.exists(wav))
            self.assertGreater(os.path.getsize(wav), 1000)

    def test_session_runs(self):
        code = main(["session", "--seconds", "0.5", "--seed", "0"])
        self.assertEqual(code, 0)


class TestDemoIntegration(unittest.TestCase):
    def test_demo_produces_all_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = run_demo(tmp, sr=22050, seed=0, use_model=False)
            for name in ("quantum-symphony-d-major.wav", "quantum-symphony-d-major.mid",
                         "provenance.json", "compliance-report-draft.xml", "demo-report.json"):
                self.assertTrue(os.path.exists(os.path.join(tmp, name)), name)
            self.assertEqual(report["composer"]["source"], "fallback")
            self.assertTrue(report["distributed"]["chunked_equals_direct"])
            self.assertTrue(report["provenance_packet_verified"])
            self.assertGreater(report["quantum_ab"]["rms_delta"], 0.0)
            self.assertGreater(report["measured_latency_ms"], 0.0)
            self.assertLess(report["measured_latency_ms"], 100.0)

    def test_demo_report_json_is_consistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_demo(tmp, sr=22050, seed=0, use_model=False)
            with open(os.path.join(tmp, "demo-report.json"), encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertEqual(report["demo"], "Quantum Symphony in D Major")
            self.assertEqual(report["style"], "neobaroque")


if __name__ == "__main__":
    unittest.main()
