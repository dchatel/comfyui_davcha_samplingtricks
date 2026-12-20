import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels, emb_channels, dtype, device, operations):
        super().__init__()
        ops = {"dtype": dtype, "device": device}
        self.norm1 = operations.GroupNorm(32, channels, **ops)
        self.conv1 = operations.Conv2d(channels, channels, 3, padding=1, **ops)
        self.emb = operations.Linear(emb_channels, 2 * channels, **ops)
        self.norm2 = operations.GroupNorm(32, channels, **ops)
        self.conv2 = operations.Conv2d(channels, channels, 3, padding=1, **ops)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(emb)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale) + shift
        return x + self.conv2(F.silu(h))


class SigmaLatentUpscaler(nn.Module):
    """Correction to the Fourier upscale of a latent, conditioned on its sigma and on the scale factor.

    The caller upscales the latent by zero-padding its spectrum; the network adds what that interpolation gets wrong
    in the codes, whose channels hold sub-cell detail (doubled edges and text otherwise). The nodes use it on clean
    latents (sigma 0). Inputs and output are in the model's latent space.
    """

    def __init__(self, latent_channels=64, channels=192, num_blocks=10, dtype=None, device=None, operations=None):
        super().__init__()
        self.dtype = dtype
        ops = {"dtype": dtype, "device": device}
        emb_channels = 4 * channels
        self.embed = nn.Sequential(operations.Linear(2, emb_channels, **ops), nn.SiLU(), operations.Linear(emb_channels, emb_channels, **ops))
        self.conv_in = operations.Conv2d(latent_channels + 4, channels, 3, padding=1, **ops)
        self.blocks = nn.ModuleList([ResBlock(channels, emb_channels, dtype, device, operations) for _ in range(num_blocks)])
        self.norm_out = operations.GroupNorm(32, channels, **ops)
        self.conv_out = operations.Conv2d(channels, latent_channels, 3, padding=1, **ops)

    def get_dtype(self):
        return self.dtype

    def forward(self, fourier_x, lr_size, sigma):
        """fourier_x [B, C, H2, W2]: the Fourier upscale of the latent of size lr_size (h, w) at sigma [B]."""
        h2, w2 = fourier_x.shape[-2:]
        h, w = lr_size
        # Position of every upscaled cell inside its source cell, as the Fourier upscale samples it (n * h / h2)
        fy = torch.arange(h2, device=fourier_x.device, dtype=torch.float32) * (h / h2) % 1.0
        fx = torch.arange(w2, device=fourier_x.device, dtype=torch.float32) * (w / w2) % 1.0
        fy, fx = (2 * math.pi * fy)[:, None].expand(h2, w2), (2 * math.pi * fx)[None, :].expand(h2, w2)
        phase = torch.stack([fy.sin(), fy.cos(), fx.sin(), fx.cos()]).to(fourier_x.dtype).expand(fourier_x.shape[0], -1, -1, -1)
        scale = (h2 / h + w2 / w) / 2 - 1.0
        cond = torch.stack([sigma.to(fourier_x.dtype), torch.full_like(sigma, scale, dtype=fourier_x.dtype)], dim=-1)
        emb = self.embed(cond)
        x = self.conv_in(torch.cat([fourier_x, phase], dim=1))
        for block in self.blocks:
            x = block(x, emb)
        return self.conv_out(F.silu(self.norm_out(x)))
