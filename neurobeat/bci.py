"""BCI input layer (Tier 3, pylsl optional; synthetic EEG always available).

LSL is the BCI wire protocol. v1 ships the inlet/outlet layer, driver
interfaces with the real SDK call shapes behind a flag, and a documented
synthetic EEG generator (band-limited noise with alpha/beta band
structure) that drives the same code path. No live BCI session is
claimed: no OpenBCI or Emotiv device was available to this build, so the
synthetic path is the v1 validation and is labeled simulated wherever
it appears. A live session is a validation step for later, when
hardware is in hand.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

logger = logging.getLogger("neurobeat.bci")

EEG_SAMPLE_RATE = 250  # OpenBCI Cyton rate, per the article
N_CHANNELS = 8
ALPHA_BAND = (8.0, 12.0)
BETA_BAND = (13.0, 30.0)


class HardwareNotAvailableError(RuntimeError):
    """Raised when a hardware driver is asked to open a device that is not present."""


def pylsl_available() -> bool:
    try:
        import pylsl  # noqa: F401
        return True
    except ImportError:
        return False


class SyntheticEEG:
    """Synthetic EEG source: band-limited noise with alpha/beta structure.

    Labeled simulated everywhere it is used. The generator is seeded,
    so a session is reproducible. Output shape is (n_samples, n_channels)
    at EEG_SAMPLE_RATE Hz.
    """

    def __init__(self, seed: int = 0, n_channels: int = N_CHANNELS, alpha_power: float = 1.0):
        self.seed = seed
        self.n_channels = n_channels
        self.alpha_power = alpha_power
        self.rng = np.random.default_rng(seed)
        self.simulated = True

    def generate(self, seconds: float) -> np.ndarray:
        n = int(seconds * EEG_SAMPLE_RATE)
        t = np.arange(n) / EEG_SAMPLE_RATE
        out = np.zeros((n, self.n_channels))
        for ch in range(self.n_channels):
            phase_a = self.rng.uniform(0, 2 * math.pi)
            phase_b = self.rng.uniform(0, 2 * math.pi)
            alpha = self.alpha_power * np.sin(2 * math.pi * 10.0 * t + phase_a)
            beta = 0.5 * np.sin(2 * math.pi * 20.0 * t + phase_b)
            noise = self.rng.normal(0, 0.3, size=n)
            out[:, ch] = alpha + beta + noise
        return out


def band_power(eeg: np.ndarray, band: tuple[float, float]) -> float:
    """Mean band power of an EEG window via FFT, in arbitrary units."""
    if eeg.size == 0:
        return 0.0
    spectrum = np.abs(np.fft.rfft(eeg, axis=0)) ** 2
    freqs = np.fft.rfftfreq(eeg.shape[0], d=1.0 / EEG_SAMPLE_RATE)
    mask = (freqs >= band[0]) & (freqs < band[1])
    return float(np.mean(spectrum[mask])) if mask.any() else 0.0


def neural_input_vector(eeg: np.ndarray) -> dict:
    """Map an EEG window to the neural input vector the article describes.

    Returns band powers and a normalized attention estimate in [0, 1]
    (beta share of alpha+beta power). All zeros when the window is empty,
    which is the no-EEG negative control.
    """
    alpha = band_power(eeg, ALPHA_BAND)
    beta = band_power(eeg, BETA_BAND)
    total = alpha + beta
    attention = beta / total if total > 0 else 0.0
    return {"alpha": alpha, "beta": beta, "attention": attention}


def map_to_parameters(vector: dict) -> dict:
    """Map the neural input vector to plugin parameters, within bounds.

    - filter cutoff: 400 Hz at attention 0, 8000 Hz at attention 1
    - reverb mix: 0.10 at attention 0, 0.40 at attention 1
    - tempo nudge: -2 to +2 BPM
    Defaults (attention 0) are the no-EEG values.
    """
    attention = max(0.0, min(1.0, vector.get("attention", 0.0)))
    return {
        "filter_cutoff_hz": round(400.0 + attention * 7600.0, 1),
        "reverb_mix": round(0.10 + attention * 0.30, 3),
        "tempo_nudge_bpm": round(-2.0 + attention * 4.0, 2),
    }


class LSLStream:
    """LSL inlet/outlet layer. Requires pylsl; otherwise reports unavailable
    and the session runs on the synthetic source instead."""

    def __init__(self, stream_name: str = "NeuroBeatEEG", stream_type: str = "EEG"):
        self.stream_name = stream_name
        self.stream_type = stream_type
        self.available = pylsl_available()
        self.outlet = None
        self.inlet = None
        if not self.available:
            logger.info("pylsl not installed; LSL stream unavailable, synthetic source used")

    def create_outlet(self) -> bool:
        if not self.available:
            return False
        import pylsl

        info = pylsl.StreamInfo(self.stream_name, self.stream_type, N_CHANNELS, EEG_SAMPLE_RATE, "float32", "neurobeat")
        self.outlet = pylsl.StreamOutlet(info)
        return True

    def push(self, sample: list[float]) -> bool:
        if self.outlet is None:
            return False
        self.outlet.push_sample(sample)
        return True

    def resolve_inlet(self, timeout: float = 1.0):
        if not self.available:
            return None
        import pylsl

        streams = pylsl.resolve_stream("name", self.stream_name, timeout=timeout)
        if not streams:
            return None
        self.inlet = pylsl.StreamInlet(streams[0])
        return self.inlet


class BCIDriver:
    """Base driver interface. Subclasses carry the real SDK call shapes;
    opening a device without hardware raises HardwareNotAvailableError."""

    device_name = "generic"
    sample_rate = EEG_SAMPLE_RATE
    n_channels = N_CHANNELS

    def open(self, **kwargs):
        raise HardwareNotAvailableError(
            f"{self.device_name}: no hardware connected; use SyntheticEEG for v1 validation"
        )

    def describe(self) -> dict:
        return {
            "device": self.device_name,
            "sample_rate_hz": self.sample_rate,
            "channels": self.n_channels,
            "hardware": False,
        }


class OpenBCIDriver(BCIDriver):
    """OpenBCI Cyton/Daisy over serial (250/125 Hz). Real call shape:
    pyOpenBCI.OpenBCICyton(port='/dev/ttyUSB0', daisy=True)."""

    device_name = "OpenBCI Cyton/Daisy"
    sample_rate = 250
    n_channels = 8


class EmotivDriver(BCIDriver):
    """Emotiv EPOC/EPOC+ (128 Hz, 14 channels). Real call shape: the
    Emotiv Cortex SDK websocket API (cortex client, subscribe to 'eeg')."""

    device_name = "Emotiv EPOC/EPOC+"
    sample_rate = 128
    n_channels = 14


class UnicornDriver(BCIDriver):
    """g.tec Unicorn Hybrid Black (8 channels). Real call shape: the
    Unicorn Suite Python API (Unicorn.GetAvailableDevices, OpenDevice)."""

    device_name = "g.tec Unicorn Hybrid Black"
    sample_rate = 250
    n_channels = 8


DRIVERS = {
    "openbci": OpenBCIDriver,
    "emotiv": EmotivDriver,
    "unicorn": UnicornDriver,
}


class BCISession:
    """A session: an EEG source (synthetic by default, or an LSL inlet),
    feeding the neural input vector and mapped parameters."""

    def __init__(self, source: str = "synthetic", seed: int = 0):
        self.source = source
        self.synthetic = SyntheticEEG(seed=seed)
        self.lsl = LSLStream()
        self.connected = source == "synthetic"
        self.disconnected = False

    def window(self, seconds: float = 1.0) -> np.ndarray:
        if self.disconnected:
            return np.zeros((int(seconds * EEG_SAMPLE_RATE), N_CHANNELS))
        if self.source == "synthetic":
            return self.synthetic.generate(seconds)
        return np.zeros((int(seconds * EEG_SAMPLE_RATE), N_CHANNELS))

    def disconnect(self) -> None:
        """Simulate a mid-session BCI disconnect: the session degrades to
        defaults and continues, which is the negative control."""
        self.disconnected = True
        logger.warning("BCI source disconnected; session degrades to default parameters")

    def parameters(self, seconds: float = 1.0) -> dict:
        vector = neural_input_vector(self.window(seconds))
        return map_to_parameters(vector)

    def run(self, seconds: float = 1.0, step: float = 0.25) -> list[dict]:
        """Run a session, returning the mapped parameters per step."""
        steps = max(1, int(seconds / step))
        out = []
        start = time.monotonic()
        for _ in range(steps):
            out.append(self.parameters(step))
        return out
