#!/bin/sh
# NeuroBeat Studio end-to-end demo.
# Composes "Quantum Symphony in D Major" (neobaroque, 30 seconds),
# renders quantum-on versus quantum-off, proves the distributed render,
# and writes the WAV, MIDI, provenance packet, and draft XML report.
set -e
cd "$(dirname "$0")/.."
python3 -m neurobeat.cli demo --out demo/out "$@"
echo
echo "Artifacts in demo/out:"
ls -la demo/out
