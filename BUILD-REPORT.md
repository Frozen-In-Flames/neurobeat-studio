# Build Report: NeuroBeat Studio v1.0.0

Date: Dec 1, 2026. Source: Astral Gateway edition 379, "NeuroBeat Studio (Public Prototype 1)", read in full and sorted INNOVATION. Name sheet: `~/workspace/research/name-sheet-neurobeat-studio.md`. Repo: `Frozen-In-Flames/neurobeat-studio`. Package: `neurobeat`. CLI: `neurobeat`.

The build report is structured the way the patent office does it: Claims, Implications, Methods, Proofs. A claim without a proof is labeled unproven, never quietly dropped or quietly asserted.

## Claims

1. Brain signals from an EEG headset can steer live audio parameters (plugin settings, neural input vector) through a standard streaming protocol, in real time, alongside ordinary audio and MIDI input.
2. A quantum circuit, run on a simulator, can drive a bounded, measurable variation stage in audio DSP (filter and reverb), so the quantum layer changes the sound in a stated way rather than decorating it.
3. A local instruct model can compose a MIDI structure (tempo, time signature, tracks, notes) from a text prompt, a style, and a duration, with a validated schema and a deterministic fallback.
4. A neural audio model (VQ-VAE plus diffusion style transfer) can turn that MIDI structure into styled audio.
5. A distributed engine can render audio in parallel chunks across a local cluster and reassemble it bit-identically to a single-machine render.
6. A finished composition can leave the workstation with a provenance packet (content hash, quantum-derived signature, metadata) and a compliance report in a fixed XML shape, generated from measured values only.
7. A plugin cluster's parameters can be optimized by an annealing solver behind one interface, with a local classical solver as the default and a cloud quantum solver as a configured option.

## Implications

- If claim 1 holds, the producer's attention and state become mix controls, and a session can be steered without touching a knob.
- If claim 2 holds, "quantum audio" stops being a label and becomes a measured stage: the A/B difference between quantum-on and quantum-off is a number in this report, with a stated bound.
- If claim 3 holds, composing starts from a sentence instead of a blank piano roll, and the composition is a validated file, not a chat reply.
- If claim 4 holds, the same MIDI can be re-skinned across styles by the neural stage instead of re-recorded.
- If claim 5 holds, rendering scales with the machines available, and the chunked path is provably the same audio as the direct path.
- If claim 6 holds, the registration paperwork is a byproduct of finishing a track, not a separate errand afterwards.
- If claim 7 holds, tuning a plugin cluster is an optimization run, not trial and error by ear.
- The unique value proposition follows from all seven together: one loop from brain to sound to registered work, with nothing in it claimed that was not measured.

## Methods

Python package `neurobeat`, CLI `neurobeat`. Dependency tiers, so the core always runs:

- Tier 0, stdlib only: MIDI writer and reader, provenance packet, XML report generator, synthetic EEG source, deterministic fallback composer, classical simulated annealing, classical DSP. The demo runs on Tier 0 plus numpy.
- Tier 1, numpy and scipy: real DSP (FFT filter, resampling, onset helpers). Required for the demo's audio path.
- Tier 2, torch plus qiskit-aer: VQ-VAE neural stage and the quantum variation stages. Optional imports; the code degrades to Tier 0/1 behavior with a logged notice when they are absent.
- Tier 3, hardware and cloud: PyAudio or sounddevice, pylsl, Dask, transformers, Azure SDKs. Optional, behind flags, never imported at module load. Nothing in Tier 3 is installed or invoked by the v1 default path.

Module map: `midi_json.py` (schema, validation, fallback composer, struct-packed MIDI 1.0 writer and reader), `composer.py` (llama.cpp local adapter, prompt building, reply parsing with fallback), `dsp.py` (FFT filter, delay reverb, sine rendering, band analysis), `quantum_dsp.py` (band-level quantum filter and reverb, Gibbs variation stage, Qiskit Aer backend with a seeded classical stand-in), `neural.py` (compact VQ-VAE plus diffusion style-transfer adapter, torch-optional), `bci.py` (LSL inlet/outlet layer, OpenBCI/Emotiv/Unicorn driver interfaces, synthetic EEG generator, neural-input vector mapping), `distributed.py` (Dask chunked rendering with a local sequential fallback), `optimizer.py` (annealing interface, local simulated annealing default, Azure Quantum adapter stub), `registration.py` (provenance packet, draft XML report generator), `realtime.py` (buffer pool, processing loop, OSC listener), `cli.py` (`compose`, `render`, `session`, `demo`, `report`).

Design decisions, each with its reason:

- Band-level modulation instead of the article's per-bin gate loop. The article's `quantum_filter` builds one rotation gate per FFT bin, which is O(n) gates for real audio and is not runnable as written. Twelve bands, one band gain per qubit, is the same idea at a runnable gate count, and it is the best faithful version of the stated design.
- The local Qwen2.5-3B-Instruct path via llama.cpp instead of the article's named Mistral-7B download. The Qwen path is free, offline, and already installed in this workspace; downloading Mistral-7B is a multi-gigabyte step deferred to a later version or to Aries's word.
- 48 kHz default instead of the article's 192 kHz. 48 kHz runs on ordinary hardware; 192 kHz is a config option.
- MIDI 1.0 file output, struct-packed with a golden-file test, the same pattern proven in Spoken Song Studio. MIDI 2.0 is deferred.
- Local provenance packet plus draft XML report instead of USPTO/WIPO auto-registration. No public API auto-registers a sound recording with either body, and the article's `uspto` and `wipo` imports are not real packages.
- Azure Quantum annealing as a stub only. Wiring it needs a subscription and spend, so it is never invoked by default.
- Shipped cores cross-referenced, never rebuilt: AQL, Studio Neural suite, Spoken Song Studio, Audio Ingestion Pipeline, Provenance Ledger, Frozen In Flames Studio (see README).

## Proofs

### Test suite

78 tests, all green, run with `python -m unittest discover -s tests` (7.4 seconds on the build machine). Breakdown: MIDI schema and fallback (12), DSP and quantum stages (18), composer/BCI/neural (24), distributed/optimizer/registration/realtime (19), CLI and demo integration (5).

### Negative controls (all in the suite, all green)

- No-EEG run: neural input zeros, parameters at defaults (filter 400 Hz, reverb 0.10, tempo nudge -2.0 BPM), session runs. (`test_parameters_at_defaults_with_no_eeg`, `test_empty_window_gives_zeros`)
- Quantum-off run: output bit-identical to the input with the variation stage disabled. (`test_quantum_off_is_bit_identical`)
- Invalid MIDI JSON from the composer: fallback structure used, failure logged, no crash, for plain text, invalid JSON, and schema-invalid replies. (`test_invalid_model_json_uses_fallback`, `test_model_reply_failing_validation_uses_fallback`, `test_fallback_when_adapter_unreachable`)
- BCI disconnect mid-session: degradation to defaults, session continues. (`test_disconnect_degrades_to_defaults_and_continues`, `test_bci_disconnect_keeps_session_running`)
- Optimizer timeout: local annealing result kept, cloud path never invoked. (`test_timeout_keeps_best_so_far`, `test_azure_request_raises_not_configured`)
- Missing torch/qiskit-aer: Tier 0/1 behavior with a logged notice, demo still completes. (The whole suite runs on this machine, which has neither installed; the demo report records `quantum_backend: seeded-standin` and `neural.available: false`.)

### Recorded demo run

`demo/run_demo.sh`, run Dec 1, 2026 on the build machine (Linux, Python 3.12.3, numpy 1.26.4, scipy 1.11.4; qiskit-aer, torch, pylsl, Dask not installed). Artifacts in `demo/out/`. Full numbers in `demo/out/demo-report.json`.

- Prompt: "Quantum Symphony in D Major", style neobaroque, 30 seconds. Composer source: **fallback**. The model path was attempted against the local llama.cpp server and timed out after 30 seconds, because that server was busy serving the survey-to-book devotional build (single slot). The fallback is the designed behavior, and the report records it honestly. The MIDI is valid: 179 notes across 3 tracks (melody 119, bass 15, pad 45), written and read back by the struct-packed writer.
- Rendered WAV: 30.0 seconds, 48,000 Hz, mono 16-bit PCM, 1,440,000 frames, RMS 0.2761, peak 0.8119, silent fraction 0.0003. Spectral check of the first 2 seconds shows the D major content: 73.5 Hz (D2), 147 Hz (D3), 220 Hz (A3), 293.5 Hz (D4), 329.5 Hz (E4).
- Quantum A/B, same seed (0), backend seeded-standin: quantum-on RMS 0.276081 versus quantum-off RMS 0.328053, RMS delta 0.079282, peak delta 0.219445, gain bound 0.20. The variation is real, bounded, and reproducible under a fixed seed.
- Distributed render: 12 chunks of 1 MB, sequential engine (Dask not installed), chunked output bit-identical to the direct render (`chunked_equals_direct: true`).
- Optimizer: local simulated annealing on a 3-parameter toy surface, best value 0.008162 after 500 iterations, target point [0.6, 0.3, 0.8] recovered to [0.6289, 0.3819, 0.7752].
- Real-time loop: 187 buffers of 256 samples in 1.0 second, 11 quantum buffers (share 0.0588, near the 5 percent design chance), mean process time 0.0292 ms, max 0.7322 ms.
- Measured round-trip latency at 48 kHz: **5.363 ms** (one 256-sample buffer, 5.333 ms, plus the measured mean process time). This is a measurement on this machine, not the article's 2.1 ms constant, which is not reproduced.
- Provenance packet verified: the recorded SHA-256 matches a fresh hash of the WAV. The draft XML report parses as well-formed XML, is labeled draft, lists 11 measured values, and marks 10 fields unmeasured.
- Demo timings: render 1.423 s, distributed render 1.482 s, optimizer 0.0127 s, total 34.395 s (30.3 s of that is the model-attempt timeout).

### Live demo verification

The GitHub Pages demo (`docs/index.html`) plays the same 179-note composition in the browser with the Web Audio API, with a quantum on/off toggle and a simulated-EEG attention slider. Verified three ways: JS syntax checked with `node --check`; a Node harness with a stubbed DOM and AudioContext exercised the Play, Stop, and attention-slider handlers and confirmed 179 oscillators scheduled on play and on replay with quantum off, and that attention 80 moves the filter to 6480 Hz and the wet gain to 0.34 as specified; and the served page was fetched after deployment (see the release notes for the live URL check).

### Proofs per claim

1. BCI steering: proven at the interface level. The LSL layer, driver interfaces, synthetic EEG generator, neural input vector, and parameter mapping are all tested; the mapping bounds are asserted in tests. Live hardware control is **unproven** (no device was available).
2. Quantum variation: proven. Bounded gains asserted in tests, reproducibility under a fixed seed asserted, A/B delta measured in the demo (RMS delta 0.079282). The backend on this machine is the seeded stand-in; the real Qiskit Aer path is implemented but **unproven on this machine** (qiskit-aer not installed).
3. Neural composition: proven at the fallback and validation level, and proven with a mocked valid model reply. The live model path is **unproven in this run**: the local llama.cpp server timed out (busy with another build) and the fallback was used, as designed.
4. Neural audio (VQ-VAE plus diffusion): **unproven in v1 on this machine**. The architecture is implemented and the code path is tested for graceful degradation, but torch is not installed here, so no neural encode/decode ran in the recorded demo. The style-transfer adapter is implemented as an adapter, not a configured pipeline.
5. Distributed rendering: proven. Chunked output bit-identical to direct render, asserted in tests and in the demo (12 chunks, 1,440,000 samples). The Dask parallel path is implemented but **unproven** (Dask not installed; the sequential chunked path ran).
6. Provenance packet and XML report: proven. Packet hash verified against the WAV, XML well-formed and draft-labeled, measured-values-only check asserted in tests. Registration with any real agency is **unproven** (never requested, by design).
7. Annealing optimization: proven for the local solver (improvement over baseline asserted, timeout behavior asserted). The Azure Quantum solver is **unproven** (stub only, by design).

## Unproven in v1 (labeled, not asserted)

- Live BCI control of a mix (no hardware validation; synthetic path only).
- TRL 7, DARPA SBIR Phase II status, project code HQ072723C0007.
- USPTO/WIPO registration of any output.
- The article's latency (2.1 ms), throughput (40 Gbps), fidelity (0.98), and technical score (0.95) figures.
- MIDI 2.0 support.
- Azure Quantum annealing results.
- The "Chaos Control" and "Dethrone From USA" audio examples (embeds unavailable; no audio from the article is reproduced).
- The real Qiskit Aer backend on this machine, the live model composer path in this run, the VQ-VAE neural stage on this machine, and the Dask parallel path (each implemented, each not exercised here for the stated reason).

## Pre-tag checks

- Full test suite green, including all negative controls: yes, 78/78.
- README states the honest constraints in plain language: yes.
- Zero em dashes in public copy: verified by grep across README.md, RELEASE-NOTES-v1.0.0.md, BUILD-REPORT.md, and docs/index.html.
- No DARPA, TRL, registration, or quantum advantage claims anywhere in public copy: verified by grep; the words appear only in "not claimed" / "unproven" contexts.
- Demo output present and listenable: yes, `demo/out/quantum-symphony-d-major.wav` (30.0 s, RMS 0.2761, spectral content confirmed).
