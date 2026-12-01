"""NeuroBeat Studio: one workstation where brain signals steer the sound,
a quantum layer adds bounded variation, a neural composer writes the MIDI,
a distributed engine renders it, and every finished composition leaves
with a provenance packet and a compliance report.

Tier 0 (stdlib only) always works. Tier 1 (numpy, scipy) provides the
real DSP path. Tier 2 (torch, qiskit-aer) provides the neural and quantum
stages and degrades gracefully with a logged notice when absent.
Tier 3 (PyAudio/sounddevice, pylsl, Dask, transformers, Azure SDKs) is
optional, behind flags, and never imported at module load.
"""

__version__ = "1.0.0"

QUANTUM_DEPTH = 12  # one band gain per qubit, per the article's 12-qubit circuit
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_BUFFER_SIZE = 256
CHUNK_BYTES = 1_000_000  # 1 MB chunks, kept from the article
