# NeuroBeat Studio v1.0.0

## What is new

NeuroBeat Studio is a new package, so everything in v1.0.0 is new. The reason it exists: the article proposes one workstation unifying BCI input, quantum-inspired DSP, neural composition, distributed rendering, and automatic IP registration in a single loop, and that integration was built nowhere. The shipped queue items cover several of the component cores, so v1 scopes itself to the genuinely new work (the unified loop) and cross-references those cores instead of rebuilding them.

## What was added, and why

- **MIDI structure schema, validation, and deterministic fallback composer** (`neurobeat/midi_json.py`). Why: a composition must be a validated file, not a chat reply. The fallback guarantees the pipeline always produces a real, reproducible D major composition when the model path cannot.
- **Local instruct-model composer** (`neurobeat/composer.py`), defaulting to the llama.cpp Qwen2.5-3B path already installed in this workspace. Why: the article names Mistral-7B, but downloading it is a multi-gigabyte step and the local Qwen path is free, offline, and already running. The adapter validates every reply against the schema and falls back on any failure.
- **Classical DSP plus band-level quantum variation stages** (`neurobeat/dsp.py`, `neurobeat/quantum_dsp.py`). Why: the article's per-bin gate loop is O(n) gates and not runnable as written, so the faithful fix is 12 bands, one gain per qubit, bounded to 0.8 to 1.2. The A/B difference is a measured number (RMS delta 0.079282 in the recorded demo), so "quantum audio" is a measured stage, not a label.
- **BCI layer with LSL and a synthetic EEG source** (`neurobeat/bci.py`). Why: no EEG hardware was available to this build, so the synthetic path (labeled simulated) is the v1 validation, and the driver interfaces carry the real SDK call shapes for OpenBCI, Emotiv, and Unicorn.
- **Distributed chunked rendering** (`neurobeat/distributed.py`), 1 MB chunks, Dask where installed, sequential otherwise. Why: rendering should scale with the machines available, and the chunked path is proven bit-identical to the direct render.
- **Local simulated-annealing optimizer plus an Azure Quantum stub** (`neurobeat/optimizer.py`). Why: tuning a plugin cluster should be an optimization run. The cloud path stays a stub because wiring it needs a subscription and spend.
- **Provenance packet and draft XML compliance report** (`neurobeat/registration.py`). Why: no public API auto-registers a sound recording with the USPTO or WIPO, so v1 writes the packet that could be filed (SHA-256, quantum-derived tag, measured metrics) and a draft report with measured values only. Filing is a human step.
- **Real-time engine** (`neurobeat/realtime.py`): 64-buffer pool, 5 percent seeded quantum chance per buffer, OSC listener on port 9000, graceful degradation on BCI disconnect.
- **Neural VQ-VAE stage** (`neurobeat/neural.py`), torch-optional. Why: the article's architecture is implemented, but it degrades with a logged notice when torch is absent, so no neural output is ever claimed that was not produced by a real model.
- **Live browser demo** (`docs/index.html`): the same 179-note composition played with the Web Audio API, quantum toggle, and simulated-EEG attention slider. Why: the program rule requires a working live demo verified as a user would.
- **End-to-end demo** (`demo/run_demo.sh`): composes the article's own prompt, renders quantum-on versus quantum-off, proves the distributed render, and writes the WAV, MIDI, provenance packet, and draft XML report, with a `demo-report.json` recording every measured number.

## Measured in the recorded demo run

- 30.0 second WAV at 48 kHz, RMS 0.2761, peak 0.8119, 179 MIDI notes.
- Quantum A/B: RMS delta 0.079282, peak delta 0.219445, gain bound 0.20.
- Distributed render: 12 chunks, bit-identical to direct render.
- Measured round-trip latency: 5.363 ms at 48 kHz on the build machine.
- 78 tests green, including all negative controls.

## Honest limits in v1

- The composer used the deterministic fallback in the recorded run because the local llama.cpp server timed out (it was busy serving another build). The model path is implemented and proven with a mocked reply; the live path in that run is unproven.
- The quantum backend in the recorded run is the seeded classical stand-in (qiskit-aer not installed on the build machine). The real Aer path is implemented but unexercised here.
- The neural stage did not run in the recorded demo (torch not installed). The VQ-VAE architecture is implemented and degrades honestly.
- No live BCI hardware validation, no DARPA/TRL claim, no USPTO/WIPO registration, no quantum advantage claim, MIDI 1.0 only. See BUILD-REPORT.md for the full unproven list.
