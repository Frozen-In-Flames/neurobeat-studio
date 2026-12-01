"""CLI: `neurobeat compose`, `neurobeat render`, `neurobeat session`,
`neurobeat demo`, `neurobeat report`.

The demo runs the article's own demo end to end: the synthetic EEG
source, the article's prompt ("Quantum Symphony in D Major",
neobaroque, 30 seconds), quantum-on versus quantum-off A/B, the
distributed render proof, and the provenance packet plus draft XML
report. Every number in the report traces to a measurement in the run.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np

from neurobeat import DEFAULT_SAMPLE_RATE
from neurobeat.bci import BCISession, LSLStream, neural_input_vector
from neurobeat.composer import Composer
from neurobeat.distributed import render_distributed
from neurobeat.dsp import peak, render, rms, write_wav
from neurobeat.midi_json import fallback_compose, read_midi, structure_to_json, write_midi
from neurobeat.neural import NeuralSynthesizer
from neurobeat.optimizer import optimize_plugin_cluster
from neurobeat.quantum_dsp import QuantumBackend, apply_quantum_stages
from neurobeat.realtime import RealTimeEngine
from neurobeat.registration import (
    UNMEASURED_FIELDS,
    build_provenance_packet,
    build_xml_report,
    verify_provenance_packet,
    write_provenance_packet,
    write_xml_report,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("neurobeat.cli")

DEMO_PROMPT = "Quantum Symphony in D Major"
DEMO_STYLE = "neobaroque"
DEMO_SECONDS = 30.0
CREATORS = ["Aries Hilton"]


def _quantum_tag(backend: QuantumBackend) -> str:
    bits = backend.measure_bits(32)
    return "qb-" + "".join(str(b) for b in bits)


def run_demo(out_dir: str, sr: int = DEFAULT_SAMPLE_RATE, seed: int = 0, use_model: bool = True) -> dict:
    """Run the end-to-end demo and write all artifacts into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    timings: dict[str, float] = {}
    overall_start = time.monotonic()

    # 1. Synthetic EEG source and LSL round trip.
    step_start = time.monotonic()
    session = BCISession(source="synthetic", seed=seed)
    eeg = session.window(1.0)
    vector = neural_input_vector(eeg)
    parameters = session.parameters(1.0)
    lsl = LSLStream()
    lsl_outlet = lsl.create_outlet()
    timings["eeg_seconds"] = round(time.monotonic() - step_start, 4)

    # 2. Compose with the article's own prompt.
    step_start = time.monotonic()
    composer = Composer(use_model=use_model)
    structure, source, note = composer.compose(DEMO_PROMPT, DEMO_STYLE, DEMO_SECONDS)
    timings["compose_seconds"] = round(time.monotonic() - step_start, 4)
    midi_path = os.path.join(out_dir, "quantum-symphony-d-major.mid")
    write_midi(structure, midi_path)
    read_back = read_midi(midi_path)
    midi_roundtrip_notes = sum(len(t["notes"]) for t in read_back["tracks"])

    # 3. Render twice: quantum on and quantum off, same seed.
    step_start = time.monotonic()
    base = render(structure, sr)
    timings["render_seconds"] = round(time.monotonic() - step_start, 4)
    backend = QuantumBackend(seed=seed)
    quantum_audio, quantum_report = apply_quantum_stages(base, sr, backend, enabled=True)
    off_audio, _off_report = apply_quantum_stages(base, sr, backend, enabled=False)
    ab_delta = quantum_audio - off_audio
    ab = {
        "rms_delta": round(rms(ab_delta), 6),
        "peak_delta": round(peak(ab_delta), 6),
        "quantum_on_rms": round(rms(quantum_audio), 6),
        "quantum_off_rms": round(rms(off_audio), 6),
        "quantum_on_peak": round(peak(quantum_audio), 6),
        "quantum_off_peak": round(peak(off_audio), 6),
        "gain_bound": quantum_report["gain_bound"],
        "backend": quantum_report["backend"],
    }

    # Neural stage: real if torch is installed, otherwise logged as absent.
    neural = NeuralSynthesizer()
    indices = neural.encode(quantum_audio[:8192]) if neural.available else None
    neural_note = (
        "VQ-VAE encode ran (torch installed)"
        if indices is not None
        else "neural stage unavailable (torch not installed); classical DSP path used"
    )

    # 4. Distributed render proof.
    step_start = time.monotonic()
    dist_audio, dist_report = render_distributed(structure, sr)
    timings["distributed_render_seconds"] = round(time.monotonic() - step_start, 4)

    # Optimizer: local simulated annealing on a toy plugin surface.
    step_start = time.monotonic()
    target = np.array([0.6, 0.3, 0.8])
    result = optimize_plugin_cluster(
        lambda x: float(np.sum((np.array(x) - target) ** 2)),
        [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        seed=seed,
        max_iterations=500,
        timeout_s=5.0,
    )
    timings["optimizer_seconds"] = round(time.monotonic() - step_start, 4)

    # Real-time loop, short run.
    engine = RealTimeEngine(sr=sr, seed=seed)
    rt_report = engine.run(seconds=1.0)

    # Measured round-trip latency at the configured rate: one buffer of
    # audio plus the measured mean processing time for that buffer.
    buffer_seconds = 256 / sr
    measured_latency_ms = round((buffer_seconds + rt_report["mean_process_ms"] / 1000.0) * 1000.0, 3)

    # 5. Write artifacts.
    wav_path = os.path.join(out_dir, "quantum-symphony-d-major.wav")
    write_wav(quantum_audio, sr, wav_path)
    packet = build_provenance_packet(
        wav_path,
        DEMO_PROMPT,
        CREATORS,
        _quantum_tag(backend),
        metrics={
            "sample_rate_hz": sr,
            "duration_seconds": round(float(structure["duration_seconds"]), 3),
            "midi_notes": midi_roundtrip_notes,
            "composer_source": source,
            "quantum_backend": quantum_report["backend"],
            "quantum_rms_delta": ab["rms_delta"],
            "quantum_peak_delta": ab["peak_delta"],
            "distributed_chunks": dist_report["chunks"],
            "chunked_equals_direct": dist_report["chunked_equals_direct"],
            "measured_latency_ms": measured_latency_ms,
            "optimizer_best_value": round(result["best_value"], 6),
        },
        midi_path=midi_path,
    )
    packet_path = os.path.join(out_dir, "provenance.json")
    write_provenance_packet(packet, packet_path)
    packet_verified = verify_provenance_packet(packet, wav_path)
    xml_text = build_xml_report(packet, packet["metrics"], UNMEASURED_FIELDS)
    xml_path = os.path.join(out_dir, "compliance-report-draft.xml")
    write_xml_report(xml_text, xml_path)

    timings["total_seconds"] = round(time.monotonic() - overall_start, 3)
    report = {
        "demo": DEMO_PROMPT,
        "style": DEMO_STYLE,
        "sample_rate_hz": sr,
        "seed": seed,
        "eeg": {
            "source": "synthetic (simulated)",
            "alpha_power": round(vector["alpha"], 3),
            "beta_power": round(vector["beta"], 3),
            "attention": round(vector["attention"], 4),
            "parameters": parameters,
            "lsl_outlet_created": lsl_outlet,
        },
        "composer": {"source": source, "note": note, "midi_notes": midi_roundtrip_notes},
        "quantum_ab": ab,
        "neural": {"available": neural.available, "note": neural_note},
        "distributed": dist_report,
        "optimizer": result,
        "realtime": rt_report,
        "measured_latency_ms": measured_latency_ms,
        "provenance_packet_verified": packet_verified,
        "timings_seconds": timings,
        "artifacts": {
            "wav": os.path.basename(wav_path),
            "midi": os.path.basename(midi_path),
            "provenance": os.path.basename(packet_path),
            "xml_report": os.path.basename(xml_path),
        },
    }
    report_path = os.path.join(out_dir, "demo-report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neurobeat", description="NeuroBeat Studio: BCI-driven quantum-inspired neural composition workstation")
    sub = parser.add_subparsers(dest="command", required=True)

    p_compose = sub.add_parser("compose", help="Compose a MIDI structure from a prompt")
    p_compose.add_argument("prompt")
    p_compose.add_argument("--style", default="neobaroque")
    p_compose.add_argument("--duration", type=float, default=30.0)
    p_compose.add_argument("--out", default="composition.mid")
    p_compose.add_argument("--no-model", action="store_true", help="Skip the model path; use the deterministic fallback")

    p_render = sub.add_parser("render", help="Render a MIDI file to WAV")
    p_render.add_argument("midi")
    p_render.add_argument("--out", default="render.wav")
    p_render.add_argument("--sr", type=int, default=DEFAULT_SAMPLE_RATE)
    p_render.add_argument("--quantum", action="store_true", help="Apply the quantum variation stages")
    p_render.add_argument("--seed", type=int, default=0)

    p_session = sub.add_parser("session", help="Run a synthetic-EEG BCI session")
    p_session.add_argument("--seconds", type=float, default=2.0)
    p_session.add_argument("--seed", type=int, default=0)

    p_demo = sub.add_parser("demo", help="Run the end-to-end demo")
    p_demo.add_argument("--out", default="demo/out")
    p_demo.add_argument("--sr", type=int, default=DEFAULT_SAMPLE_RATE)
    p_demo.add_argument("--seed", type=int, default=0)
    p_demo.add_argument("--no-model", action="store_true")

    p_report = sub.add_parser("report", help="Write a provenance packet and draft XML report for a WAV file")
    p_report.add_argument("wav")
    p_report.add_argument("--title", default="Untitled")
    p_report.add_argument("--out", default=".")

    args = parser.parse_args(argv)

    if args.command == "compose":
        composer = Composer(use_model=not args.no_model)
        structure, source, note = composer.compose(args.prompt, args.style, args.duration)
        write_midi(structure, args.out)
        print(f"composer source: {source} ({note})")
        print(f"wrote {args.out} ({sum(len(t['notes']) for t in structure['tracks'])} notes)")
        return 0

    if args.command == "render":
        structure = read_midi(args.midi)
        audio = render(structure, args.sr)
        if args.quantum:
            backend = QuantumBackend(seed=args.seed)
            audio, report = apply_quantum_stages(audio, args.sr, backend, enabled=True)
            print(f"quantum stages applied (backend: {report['backend']})")
        write_wav(audio, args.sr, args.out)
        print(f"wrote {args.out} ({len(audio)} samples at {args.sr} Hz)")
        return 0

    if args.command == "session":
        session = BCISession(source="synthetic", seed=args.seed)
        for step in session.run(seconds=args.seconds):
            print(step)
        return 0

    if args.command == "demo":
        report = run_demo(args.out, sr=args.sr, seed=args.seed, use_model=not args.no_model)
        print(json.dumps(report, indent=2, sort_keys=True))
        print(f"\nDemo artifacts written to {args.out}")
        return 0

    if args.command == "report":
        backend = QuantumBackend(seed=0)
        packet = build_provenance_packet(
            args.wav, args.title, CREATORS, _quantum_tag(backend), metrics={}
        )
        os.makedirs(args.out, exist_ok=True)
        packet_path = os.path.join(args.out, "provenance.json")
        write_provenance_packet(packet, packet_path)
        xml_text = build_xml_report(packet, {}, UNMEASURED_FIELDS)
        xml_path = os.path.join(args.out, "compliance-report-draft.xml")
        write_xml_report(xml_text, xml_path)
        print(f"wrote {packet_path} and {xml_path}")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
