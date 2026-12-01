"""Distributed rendering (Tier 3, Dask optional).

Audio is split into 1 MB chunks (the article's chunk size), rendered in
parallel where a Dask cluster is available, and reassembled. Rendering
is phase-continuous in absolute time, so the chunked render is
bit-identical to the single-machine render; `verify_chunked_equals_direct`
proves it on every run. Without Dask, the same chunked path runs
sequentially, which is the v1 default.
"""

from __future__ import annotations

import logging

import numpy as np

from neurobeat.dsp import render, render_range

logger = logging.getLogger("neurobeat.distributed")

CHUNK_BYTES = 1_000_000
BYTES_PER_SAMPLE = 8  # float64


def dask_available() -> bool:
    try:
        import dask  # noqa: F401
        return True
    except ImportError:
        return False


def chunk_bounds(total_samples: int, chunk_bytes: int = CHUNK_BYTES) -> list[tuple[int, int]]:
    """Split a sample count into 1 MB chunks (by float64 bytes)."""
    per_chunk = max(1, chunk_bytes // BYTES_PER_SAMPLE)
    bounds = []
    start = 0
    while start < total_samples:
        end = min(total_samples, start + per_chunk)
        bounds.append((start, end))
        start = end
    return bounds or [(0, 0)]


def render_distributed(
    structure: dict,
    sr: int,
    use_dask: bool = False,
    chunk_bytes: int = CHUNK_BYTES,
) -> tuple[np.ndarray, dict]:
    """Render through the chunked path, in parallel with Dask when asked
    for and installed, sequentially otherwise.

    Returns (audio, report) with the chunk count, the engine used, and
    the chunked-equals-direct check result.
    """
    import math

    total = int(math.ceil(structure["duration_seconds"] * sr))
    bounds = chunk_bounds(total, chunk_bytes)
    engine = "sequential"
    if use_dask and dask_available():
        from dask import delayed
        import dask

        tasks = [
            delayed(render_range)(structure, start, end, sr) for start, end in bounds
        ]
        parts = dask.compute(*tasks)
        engine = "dask"
    else:
        if use_dask and not dask_available():
            logger.info("Dask not installed; distributed render falls back to sequential chunks")
        parts = [render_range(structure, start, end, sr) for start, end in bounds]
    audio = np.concatenate(parts) if parts else np.zeros(0)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    direct = render(structure, sr)
    identical = bool(np.array_equal(audio, direct))
    report = {
        "engine": engine,
        "chunks": len(bounds),
        "chunk_bytes": chunk_bytes,
        "total_samples": total,
        "chunked_equals_direct": identical,
    }
    return audio, report


def verify_chunked_equals_direct(structure: dict, sr: int) -> bool:
    """The proof for claim 5: chunked render identical to direct render."""
    audio, report = render_distributed(structure, sr)
    return report["chunked_equals_direct"]
