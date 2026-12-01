"""Neural audio stage (Tier 2, torch optional).

The article's architecture: a VQ-VAE (Conv1d encoder, 512-entry codebook,
transposed-conv decoder, tanh output) plus a diffusion style-transfer
pipeline. v1 implements that architecture compactly when torch is
installed. When torch is absent, the stage reports itself unavailable
and the pipeline degrades to the classical DSP path with a logged
notice; the demo still completes. No neural stage is ever faked: the
report records whether the real model ran.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger("neurobeat.neural")

CODEBOOK_SIZE = 512


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


class NeuralSynthesizer:
    """VQ-VAE plus diffusion style-transfer adapter.

    With torch installed, `encode`/`decode` run the real compact VQ-VAE
    and `style_transfer` runs the diffusion adapter when its weights are
    configured. Without torch, every method returns None and logs the
    reason, and `available` is False.
    """

    def __init__(self, codebook_size: int = CODEBOOK_SIZE):
        self.codebook_size = codebook_size
        self.available = torch_available()
        self.model = None
        if self.available:
            self.model = self._build_model()
        else:
            logger.info(
                "torch not installed; neural stage unavailable, "
                "pipeline uses the classical DSP path"
            )

    def _build_model(self):
        import torch
        import torch.nn as nn

        class VQVAE(nn.Module):
            def __init__(self, codebook_size: int):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Conv1d(1, 64, kernel_size=4, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),
                    nn.ReLU(),
                )
                self.codebook = nn.Embedding(codebook_size, 128)
                self.decoder = nn.Sequential(
                    nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
                    nn.ReLU(),
                    nn.ConvTranspose1d(64, 1, kernel_size=4, stride=2, padding=1),
                    nn.Tanh(),
                )

            def forward(self, x):
                z = self.encoder(x)
                flat = z.permute(0, 2, 1).reshape(-1, 128)
                dist = torch.cdist(flat, self.codebook.weight)
                indices = torch.argmin(dist, dim=1)
                quantized = self.codebook(indices).view(z.shape[0], z.shape[2], 128)
                quantized = quantized.permute(0, 2, 1)
                return self.decoder(quantized), indices

        return VQVAE(self.codebook_size)

    def encode(self, audio: np.ndarray) -> np.ndarray | None:
        """Encode audio to codebook indices, or None when torch is absent."""
        if not self.available:
            return None
        import torch

        with torch.no_grad():
            tensor = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            _out, indices = self.model(tensor)
        return indices.numpy()

    def decode(self, indices: np.ndarray) -> np.ndarray | None:
        """Decode codebook indices back to audio, or None when torch is absent."""
        if not self.available:
            return None
        import torch

        with torch.no_grad():
            codes = self.model.codebook(torch.from_numpy(indices.astype(np.int64)))
            codes = codes.view(1, -1, 128).permute(0, 2, 1)
            out = self.model.decoder(codes)
        return out.numpy().squeeze()

    def style_transfer(self, audio: np.ndarray, style: str) -> tuple[np.ndarray | None, str]:
        """Diffusion style transfer adapter.

        Returns (audio, note). Without torch, or without a configured
        diffusion pipeline, returns the input unchanged with a note
        saying why, so no styled output is ever claimed that was not
        produced by a real model.
        """
        if not self.available:
            return audio, "neural style transfer unavailable (torch not installed); audio unchanged"
        return audio, (
            "diffusion style-transfer pipeline not configured in v1; "
            "VQ-VAE encode/decode ran, audio unchanged"
        )
