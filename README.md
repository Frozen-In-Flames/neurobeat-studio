# NeuroBeat Studio

One workstation where brain signals steer the sound, a quantum layer adds bounded variation, a neural composer writes the MIDI, a distributed engine renders it, and every finished composition leaves with a provenance packet and a compliance report. The session, the synthesis, and the registration are one system, not three tools bolted together, and the brain is an input device to the mix rather than a spectator of it.

Source: Astral Gateway edition 379, "NeuroBeat Studio (Public Prototype 1)" (Jul 31, 2025; updated May 14, 2026), read in full and sorted INNOVATION. The build is the best faithful version of the article's stated goal. The article's embedded code is a degraded copy in places (split definitions, imports that do not exist as packages, an old Qiskit API, undefined names); those are defects of the editing layer, never the author's errors, and they never cap the build's scope. The name sheet that scoped this build is `~/workspace/research/name-sheet-neurobeat-studio.md` in the author's workspace.

Live demo: https://frozen-in-flames.github.io/neurobeat-studio/

## What it does

- **BCI input.** EEG streams arrive over LSL, the standard streaming protocol. A neural input vector (alpha power, beta power, attention) maps to plugin parameters within stated bounds: filter cutoff 400 to 8000 Hz, reverb mix 0.10 to 0.40, tempo nudge -2 to +2 BPM. No hardware was available to this build, so v1 ships the LSL layer, driver interfaces for OpenBCI, Emotiv, and Unicorn with their real SDK call shapes, and a documented synthetic EEG generator that drives the same code path. The synthetic path is labeled simulated wherever it appears. A live session is a validation step for later, when hardware is in hand.
- **Quantum variation, measured.** A real Qiskit Aer circuit drives the variation when qiskit-aer is installed; otherwise a seeded classical stand-in produces the same shaped outputs and is labeled as such. The spectrum is divided into 12 bands, one band gain per qubit, bounded to 0.8 to 1.2. The reverb adds entangled delays of 2^(i+4) samples with a 1.05 boost on a one-shot '1', and the Gibbs stage scales the first 8 samples by 1.2 or 0.8 per measured bit. The quantum-on versus quantum-off A/B difference is a measured number in the build report. No quantum advantage is claimed.
- **Neural composition.** A local instruct model composes a MIDI structure (tempo, time signature, tracks, notes) from a text prompt, a style, and a duration, with the schema validated on every reply and a deterministic fallback composer used whenever parsing fails or no model is reachable. v1 defaults to the local Qwen2.5-3B-Instruct path via llama.cpp, which is free, offline, and already installed in this workspace. The article's named Mistral-7B download is deferred, not required. The VQ-VAE neural stage runs when torch is installed and degrades with a logged notice when it is not.
- **Distributed rendering.** Audio is split into 1 MB chunks, rendered in parallel with Dask where installed and sequentially otherwise, and reassembled. The chunked render is bit-identical to the single-machine render, and the demo proves it on every run.
- **Registration as a byproduct.** A finished composition leaves with a provenance packet (SHA-256 of the audio, quantum-derived tag, title, creators, timestamp, measured metrics) and a draft XML compliance report in the article's shape, with measured values only. There is no public API that auto-registers a sound recording with the USPTO or WIPO, so no registration number is ever returned or claimed. Filing with a real agency is a human step.
- **Optimization.** A plugin cluster's parameters are tuned by a local classical simulated annealing optimizer behind one interface. The Azure Quantum ParallelTempering path is a documented stub, never invoked by default, with no trial, no spend, and no account creation.

## Honest constraints

- No DARPA SBIR Phase II status, no project code, and no TRL claim. The article's project code and TRL 7 claim have no evidence in the article and are recorded as unproven.
- No hardcoded metrics. The article's 0.98 fidelity, 2.1 ms latency, 40 Gbps throughput, and 0.95 technical score are constants in the article, not measurements. This build measures its own latency and throughput on the machine it runs on. The recorded demo run measured 5.363 ms round-trip latency at 48 kHz on this machine.
- 48 kHz is the default sample rate. 192 kHz is a config option, not the default.
- MIDI 1.0 file output only. MIDI 2.0 is deferred and labeled unproven.
- Instrumental composition from a prompt only. No voice cloning and no lyrics input; that is Spoken Song Studio's scope. No singing claims.
- Own-voice-only for any voice use, per the standing rule.

## Install

Python 3.10 or newer. The core runs on the standard library plus numpy.

```sh
pip install neurobeat-studio
```

Optional tiers:

```sh
pip install "neurobeat-studio[dsp]"      # scipy
pip install "neurobeat-studio[neural]"   # torch, for the VQ-VAE stage
pip install "neurobeat-studio[quantum]"  # qiskit and qiskit-aer, for the real quantum backend
pip install "neurobeat-studio[hardware]" # pylsl, sounddevice, Dask
```

## Use

```sh
neurobeat demo                                  # the full end-to-end demo, writes demo/out/
neurobeat compose "Quantum Symphony in D Major" --style neobaroque --duration 30 --out song.mid
neurobeat render song.mid --out song.wav --quantum
neurobeat session --seconds 2                   # synthetic-EEG BCI session
neurobeat report song.wav --title "My Song" --out out/
```

The demo composes the article's own prompt, renders quantum-on versus quantum-off, proves the distributed render, and writes the WAV, the MIDI, the provenance packet, and the draft XML report into `demo/out/`, with a `demo-report.json` recording every measured number.

## Tests

```sh
python -m unittest discover -s tests
```

78 tests, including every negative control: no-EEG run, quantum-off run, invalid MIDI JSON, BCI disconnect mid-session, optimizer timeout, and missing torch/qiskit-aer. All green before the v1.0.0 tag.

## Claims, implications, methods, proofs

See [BUILD-REPORT.md](BUILD-REPORT.md). Every claim carries its proof or is labeled unproven. The unproven list for v1: live BCI control of a mix, TRL 7 and DARPA SBIR status, USPTO/WIPO registration, the article's latency/throughput/fidelity figures, MIDI 2.0, Azure Quantum annealing results, and the article's two embedded audio examples (unavailable, not reproduced).

## Related work, cross-referenced not rebuilt

- AQL (`mps-tebd-bayesian-quantum-control`): the real quantum control lab. NeuroBeat's quantum stages are audio-side Qiskit Aer circuits, a different use.
- Studio Neural suite: the standalone neural-DSP reference (VQ-VAE, multi-resolution STFT loss, HOA-to-binaural).
- Spoken Song Studio: voice cloning plus MIDI composition from lyrics and emotion. NeuroBeat composes instrumental MIDI from a prompt.
- Audio Ingestion Pipeline: the stdlib audio library pipeline. NeuroBeat's distributed engine is Dask-based chunked rendering, a different engine.
- Provenance Ledger: the cryptographic watermarking and IP ledger core. NeuroBeat's registration module produces the packet that would be recorded there.
- Frozen In Flames Studio: the DAW host. NeuroBeat is a workstation engine, not a DAW replacement.

## License

Apache-2.0. See [LICENSE](LICENSE).
