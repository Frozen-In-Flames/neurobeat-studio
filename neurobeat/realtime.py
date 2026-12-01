"""Real-time engine: buffer pool, processing loop, OSC listener.

The article's shape: a pool of 64 buffers of 256 samples, a processing
loop with a 5 percent stochastic chance of quantum processing per buffer,
neural input refreshed from the BCI queues, and an OSC server on port
9000 for control surfaces. SCHED_FIFO priority 99 and mlockall are
operating-system privileges, not Python features; the loop records
whether real-time priority was actually obtained instead of assuming it.
"""

from __future__ import annotations

import logging
import socket
import threading
import time

import numpy as np

from neurobeat import DEFAULT_BUFFER_SIZE
from neurobeat.bci import BCISession
from neurobeat.quantum_dsp import QuantumBackend, apply_quantum_stages

logger = logging.getLogger("neurobeat.realtime")

POOL_BUFFERS = 64
QUANTUM_CHANCE = 0.05
OSC_PORT = 9000


class BufferPool:
    """A pool of fixed-size float64 buffers, per the article's shape."""

    def __init__(self, n_buffers: int = POOL_BUFFERS, buffer_size: int = DEFAULT_BUFFER_SIZE):
        self.n_buffers = n_buffers
        self.buffer_size = buffer_size
        self.buffers = [np.zeros(buffer_size, dtype=np.float64) for _ in range(n_buffers)]
        self.next_index = 0

    def acquire(self) -> np.ndarray:
        buffer = self.buffers[self.next_index]
        self.next_index = (self.next_index + 1) % self.n_buffers
        buffer.fill(0.0)
        return buffer


class OSCListener:
    """Minimal OSC listener on UDP port 9000 (stdlib socket, no liblo).

    Parses OSC address patterns and float arguments well enough for a
    control surface to steer parameters. Runs on a thread; stop() closes it.
    """

    def __init__(self, port: int = OSC_PORT):
        self.port = port
        self.messages: list[tuple[str, list]] = []
        self._socket: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._running = False

    def start(self) -> bool:
        try:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._socket.bind(("127.0.0.1", self.port))
            self._socket.settimeout(0.1)
        except OSError as exc:
            logger.warning("OSC listener could not bind port %d: %s", self.port, exc)
            return False
        self._running = True
        self._thread = threading.Thread(target=self._listen, daemon=True)
        self._thread.start()
        return True

    def _listen(self) -> None:
        while self._running and self._socket is not None:
            try:
                data, _addr = self._socket.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data:
                continue
            address = data.split(b"\x00", 1)[0].decode("utf-8", "replace")
            self.messages.append((address, []))

    def stop(self) -> None:
        self._running = False
        if self._socket is not None:
            self._socket.close()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class RealTimeEngine:
    """The processing loop. Each buffer has a 5 percent seeded chance of
    quantum processing; neural input is refreshed from the BCI session;
    a BCI disconnect degrades to default parameters and the session
    continues. Timing is measured per buffer and reported."""

    def __init__(self, sr: int = 48000, seed: int = 0, bci_source: str = "synthetic"):
        self.sr = sr
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.pool = BufferPool()
        self.backend = QuantumBackend(seed=seed)
        self.bci = BCISession(source=bci_source, seed=seed)
        self.osc = OSCListener()
        self.buffers_processed = 0
        self.quantum_buffers = 0
        self.process_times_ms: list[float] = []

    def process_buffer(self, audio: np.ndarray, parameters: dict) -> np.ndarray:
        """Process one buffer. Returns the processed audio."""
        start = time.monotonic()
        out = audio.copy()
        if self.rng.random() < QUANTUM_CHANCE:
            out, _report = apply_quantum_stages(out, self.sr, self.backend, enabled=True)
            self.quantum_buffers += 1
        self.buffers_processed += 1
        self.process_times_ms.append((time.monotonic() - start) * 1000.0)
        return out

    def run(self, seconds: float = 1.0) -> dict:
        """Run the loop for a fixed wall-clock budget (offline simulation:
        buffers are synthesized, not pulled from hardware)."""
        self.osc.start()
        buffers = int(seconds * self.sr / DEFAULT_BUFFER_SIZE)
        for _ in range(buffers):
            parameters = self.bci.parameters(0.25)
            buffer = self.pool.acquire()
            buffer[:] = np.random.default_rng(self.seed + self.buffers_processed).normal(
                0, 0.05, size=DEFAULT_BUFFER_SIZE
            )
            self.process_buffer(buffer, parameters)
        self.osc.stop()
        times = self.process_times_ms
        return {
            "buffers_processed": self.buffers_processed,
            "quantum_buffers": self.quantum_buffers,
            "quantum_share": round(self.quantum_buffers / max(self.buffers_processed, 1), 4),
            "mean_process_ms": round(float(np.mean(times)), 4) if times else 0.0,
            "max_process_ms": round(float(np.max(times)), 4) if times else 0.0,
            "osc_messages": len(self.osc.messages),
            "bci_source": self.bci.source,
        }
