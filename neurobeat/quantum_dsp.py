"""Quantum-inspired variation stages (Tier 2, qiskit-aer optional).

The article's per-FFT-bin gate loop is O(n) gates for real audio and is
not runnable as written. The faithful fix, recorded in the name sheet,
is band-level modulation: the spectrum is divided into QUANTUM_DEPTH
(12) bands, one band gain per qubit, which is the same idea at a
runnable gate count.

Every stage is bounded and reproducible under a fixed seed:
- band gains live in [1 - GAIN_BOUND, 1 + GAIN_BOUND] (default 0.20)
- the reverb boost is 1.05, applied only when a one-shot measurement
  returns '1' (the article's value, kept as a bounded parameter)
- the Gibbs scaler multiplies the first 8 samples by 1.2 or 0.8 per
  measured bit (the article's values)

When qiskit-aer is absent, a seeded classical stand-in derives the same
shaped outputs from the seed. It is labeled a stand-in wherever it
appears, and the demo report records which backend produced the numbers.
No quantum advantage is claimed anywhere.
"""

from __future__ import annotations

import logging

import numpy as np

from neurobeat import QUANTUM_DEPTH
from neurobeat.dsp import delay_reverb, fft_filter

logger = logging.getLogger("neurobeat.quantum")

GAIN_BOUND = 0.20
REVERB_BOOST = 1.05
GIBBS_UP = 1.2
GIBBS_DOWN = 0.8


def qiskit_available() -> bool:
    try:
        import qiskit_aer  # noqa: F401
        return True
    except ImportError:
        return False


class QuantumBackend:
    """One backend for all quantum variation stages.

    `backend` is "qiskit-aer" when the real simulator is installed and
    "seeded-standin" otherwise. Both take a seed and return reproducible
    bitstrings; only the source of the bits differs.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.backend = "qiskit-aer" if qiskit_available() else "seeded-standin"
        if self.backend == "seeded-standin":
            logger.info(
                "qiskit-aer not installed; quantum stages use the seeded "
                "classical stand-in (deterministic, labeled as such)"
            )

    def measure_bits(self, n_bits: int) -> list[int]:
        """Return n_bits measurement outcomes as 0/1 ints, reproducible per seed."""
        if self.backend == "qiskit-aer":
            return self._measure_qiskit(n_bits)
        rng = np.random.default_rng(self.seed * 1000 + n_bits)
        return [int(b) for b in rng.integers(0, 2, size=n_bits)]

    def _measure_qiskit(self, n_bits: int) -> list[int]:
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator

        circuit = QuantumCircuit(n_bits, n_bits)
        rng = np.random.default_rng(self.seed)
        for i in range(n_bits):
            circuit.ry(float(rng.uniform(0, np.pi)), i)
        for i in range(n_bits - 1):
            circuit.cx(i, i + 1)
        circuit.measure(range(n_bits), range(n_bits))
        simulator = AerSimulator()
        result = simulator.run(circuit, shots=1, seed_simulator=self.seed).result()
        counts = result.get_counts()
        bitstring = next(iter(counts))
        return [int(c) for c in bitstring[::-1][:n_bits]]

    def band_gains(self, n_bands: int = QUANTUM_DEPTH) -> list[float]:
        """One gain per band, in [1 - GAIN_BOUND, 1 + GAIN_BOUND].

        Each qubit's measurement sets its band's gain: a '1' raises the
        band, a '0' lowers it, by the full bound. The A/B difference
        between quantum-on and quantum-off is therefore bounded by the
        bound, and the build report measures it.
        """
        bits = self.measure_bits(n_bands)
        return [1.0 + GAIN_BOUND if b else 1.0 - GAIN_BOUND for b in bits]

    def reverb_boost(self) -> float:
        """1.05 when a one-shot measurement returns '1', else 1.0."""
        return REVERB_BOOST if self.measure_bits(1)[0] == 1 else 1.0

    def gibbs_scales(self) -> list[float]:
        """Per-sample scales for the first 8 samples: 1.2 or 0.8 per bit."""
        bits = self.measure_bits(8)
        return [GIBBS_UP if b else GIBBS_DOWN for b in bits]


def quantum_filter(audio: np.ndarray, sr: int, backend: QuantumBackend) -> np.ndarray:
    """Band-level quantum filter: FFT magnitudes modulated by band gains."""
    gains = backend.band_gains()
    return fft_filter(audio, sr, gains)


def quantum_reverb(
    audio: np.ndarray, sr: int, backend: QuantumBackend, mix: float = 0.25
) -> np.ndarray:
    """Entangled-delay reverb: delays of 2^(i+4) samples for i in 0..7,
    plus the 1.05 boost when the one-shot measurement returns '1'."""
    delays = [2 ** (i + 4) for i in range(8)]
    out = delay_reverb(audio, sr, mix, delays)
    return out * backend.reverb_boost()


def gibbs_variation(audio: np.ndarray, backend: QuantumBackend) -> np.ndarray:
    """Scale the first 8 samples by 1.2 or 0.8 per measured bit."""
    out = audio.copy()
    scales = backend.gibbs_scales()
    for i, scale in enumerate(scales):
        if i < out.size:
            out[i] = out[i] * scale
    return out


def apply_quantum_stages(
    audio: np.ndarray, sr: int, backend: QuantumBackend, enabled: bool
) -> tuple[np.ndarray, dict]:
    """Apply the quantum variation stages, or pass audio through unchanged.

    Returns (audio, stage_report) where the report records the backend,
    the band gains used, the reverb boost, and whether the stages ran.
    With enabled=False the output is bit-identical to the input.
    """
    if not enabled:
        return audio, {"enabled": False, "backend": backend.backend, "seed": backend.seed}
    gains = backend.band_gains()
    filtered = fft_filter(audio, sr, gains)
    boost = backend.reverb_boost()
    delays = [2 ** (i + 4) for i in range(8)]
    reverbed = delay_reverb(filtered, sr, 0.25, delays) * boost
    scales = backend.gibbs_scales()
    varied = reverbed.copy()
    for i, scale in enumerate(scales):
        if i < varied.size:
            varied[i] = varied[i] * scale
    report = {
        "enabled": True,
        "backend": backend.backend,
        "seed": backend.seed,
        "band_gains": gains,
        "reverb_boost": boost,
        "gibbs_scales": scales,
        "gain_bound": GAIN_BOUND,
    }
    return varied, report
