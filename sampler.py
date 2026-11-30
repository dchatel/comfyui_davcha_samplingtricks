import copy
import math
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import trange
import comfy.utils
import comfy.model_sampling
import comfy.latent_formats

from .noise import create_radial_filter

def sampler_function(model_k, noise, sigmas, extra_args=None, callback=None, disable=None, **extra_options):
    samplers = extra_options.pop('samplers')
    splits = extra_options.pop('splits')
    splits_l = np.array([0] + splits + [len(sigmas)])
    sigmas_l = [sigmas[start:end] for start, end in list(zip(splits_l, splits_l[1:]+1))]
    for sampler, sigmas in zip(samplers, sigmas_l):
        extras = dict(**extra_options, **sampler.extra_options)
        noise = sampler.sampler_function(model_k, noise, sigmas, extra_args=extra_args, callback=callback, disable=disable, **extras)
    return noise


def _to_4d(x: torch.Tensor):
    if x.ndim == 4:
        return x, None
    if x.ndim == 5:
        b, c, t, h, w = x.shape
        return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), (b, c, t)
    raise ValueError(f"[DavchaFourierUpscale] Shape non supportée: {x.shape}")


def _from_4d(x: torch.Tensor, meta):
    if meta is None:
        return x
    b, c, t = meta
    _, _, h, w = x.shape
    return x.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


def _tukey_1d(n: int, alpha: float, device, dtype):
    if alpha <= 0.0 or n < 4:
        return torch.ones(n, device=device, dtype=dtype)
    pos = torch.linspace(0.0, 1.0, n, device=device, dtype=dtype)
    w = torch.ones(n, device=device, dtype=dtype)
    half = alpha * 0.5
    left = pos < half
    right = pos > (1.0 - half)
    w[left] = 0.5 * (1.0 + torch.cos(math.pi * (2.0 * pos[left] / alpha - 1.0)))
    w[right] = 0.5 * (1.0 + torch.cos(math.pi * (2.0 * pos[right] / alpha - 2.0 / alpha + 1.0)))
    return w


def _fourier_upscale_signal(x4d: torch.Tensor, h2: int, w2: int, tukey_alpha: float) -> torch.Tensor:
    _, _, h, w = x4d.shape
    if h == h2 and w == w2:
        return x4d

    orig_dtype = x4d.dtype
    xf = x4d.to(torch.float32)

    pad_h = min(16, max(2, h // 4), h - 1) if h > 1 else 0
    pad_w = min(16, max(2, w // 4), w - 1) if w > 1 else 0
    pad_h2 = int(round(pad_h * (h2 / h)))
    pad_w2 = int(round(pad_w * (w2 / w)))

    xp = F.pad(xf, (pad_w, pad_w, pad_h, pad_h), mode="reflect") if (pad_h > 0 or pad_w > 0) else xf
    _, _, hp, wp = xp.shape
    hp2, wp2 = h2 + 2 * pad_h2, w2 + 2 * pad_w2

    fft_x = torch.fft.fftshift(torch.fft.fft2(xp, dim=(-2, -1), norm="ortho"), dim=(-2, -1))
    wh = _tukey_1d(hp, tukey_alpha, xf.device, torch.float32)[:, None]
    ww = _tukey_1d(wp, tukey_alpha, xf.device, torch.float32)[None, :]
    fft_x = fft_x * (wh * ww)

    fft_pad = torch.zeros((*xp.shape[:-2], hp2, wp2), dtype=fft_x.dtype, device=xf.device)
    h0 = hp2 // 2 - hp // 2
    w0 = wp2 // 2 - wp // 2
    fft_pad[..., h0:h0 + hp, w0:w0 + wp] = fft_x

    if hp % 2 == 0 and h0 + hp < hp2:
        fft_pad[..., h0, w0:w0 + wp] *= 0.5
        fft_pad[..., h0 + hp, w0:w0 + wp] = fft_pad[..., h0, w0:w0 + wp]
    if wp % 2 == 0 and w0 + wp < wp2:
        end_h = h0 + hp + (1 if (hp % 2 == 0 and h0 + hp < hp2) else 0)
        fft_pad[..., h0:end_h, w0] *= 0.5
        fft_pad[..., h0:end_h, w0 + wp] = fft_pad[..., h0:end_h, w0]

    scale_amp = math.sqrt((hp2 * wp2) / (hp * wp))
    up = torch.fft.ifft2(torch.fft.ifftshift(fft_pad, dim=(-2, -1)), dim=(-2, -1), norm="ortho").real * scale_amp

    out = up[..., pad_h2:pad_h2 + h2, pad_w2:pad_w2 + w2]
    return out.to(orig_dtype)


def _upscale_denoised_4d(d4d: torch.Tensor, h2: int, w2: int, method: str, tukey_alpha: float) -> torch.Tensor:
    if method == "fourier_tukey":
        return _fourier_upscale_signal(d4d, h2, w2, tukey_alpha)
    if method == "bislerp":
        return comfy.utils.bislerp(d4d, w2, h2)
    return comfy.utils.common_upscale(d4d, w2, h2, method, "disabled")


def _fourier_mix_noise_4d(eps4d, fresh4d, anchor_spectrum, noise_anchor):
    if noise_anchor <= 0.0:
        return fresh4d

    _, _, h, w = eps4d.shape
    _, _, h2, w2 = fresh4d.shape

    h0 = h2 // 2 - h // 2
    w0 = w2 // 2 - w // 2
    split_h = h % 2 == 0 and h0 + h < h2
    split_w = w % 2 == 0 and w0 + w < w2

    # The Nyquist bins of the original band are split between both ends of the larger spectrum,
    # each end taking half of the eps energy and filling the rest with its own fresh noise (Hermitian, unit variance)
    mask = torch.clamp(create_radial_filter(anchor_spectrum, h, w, eps4d.device) * noise_anchor, 0.0, 1.0)
    if split_h:
        mask[0, :] *= 0.5
    if split_w:
        mask[:, 0] *= 0.5

    fft_e = torch.fft.fftshift(torch.fft.fft2(eps4d.to(torch.float32), dim=(-2, -1), norm="ortho"), dim=(-2, -1))
    fft_f = torch.fft.fftshift(torch.fft.fft2(fresh4d.to(torch.float32), dim=(-2, -1), norm="ortho"), dim=(-2, -1))

    fft_f[..., h0:h0 + h, w0:w0 + w] = torch.sqrt(mask) * fft_e + torch.sqrt(1.0 - mask) * fft_f[..., h0:h0 + h, w0:w0 + w]
    if split_h:
        fft_f[..., h0 + h, w0:w0 + w] = torch.sqrt(mask[0]) * fft_e[..., 0, :] + torch.sqrt(1.0 - mask[0]) * fft_f[..., h0 + h, w0:w0 + w]
    if split_w:
        fft_f[..., h0:h0 + h, w0 + w] = torch.sqrt(mask[:, 0]) * fft_e[..., :, 0] + torch.sqrt(1.0 - mask[:, 0]) * fft_f[..., h0:h0 + h, w0 + w]
    if split_h and split_w:
        fft_f[..., h0 + h, w0 + w] = torch.sqrt(mask[0, 0]) * fft_e[..., 0, 0] + torch.sqrt(1.0 - mask[0, 0]) * fft_f[..., h0 + h, w0 + w]

    out = torch.fft.ifft2(torch.fft.ifftshift(fft_f, dim=(-2, -1)), dim=(-2, -1), norm="ortho").real
    return out.to(eps4d.dtype)


def fourier_upscale_sampler_function(model_k, noise, sigmas, extra_args=None, callback=None, disable=None, **extra_options):
    scale_ratio = extra_options.pop("scale_ratio")
    scale_steps = extra_options.pop("scale_steps")
    denoised_upscale = extra_options.pop("denoised_upscale")
    noise_anchor = extra_options.pop("noise_anchor")
    anchor_spectrum = extra_options.pop("anchor_spectrum")
    tukey_alpha = extra_options.pop("tukey_alpha")
    high_freq_noise = extra_options.pop("high_freq_noise")

    extra_args = {} if extra_args is None else extra_args
    model_patcher = model_k.inner_model.model_patcher
    flow_mode = isinstance(model_patcher.get_model_object("model_sampling"), comfy.model_sampling.CONST)
    patch_unpack_2x2 = isinstance(model_patcher.get_model_object("latent_format"), (comfy.latent_formats.Flux2, comfy.latent_formats.Wan22))
    partial_anchor = noise_anchor < 1.0 or bool((anchor_spectrum < 1.0).any())
    generator = torch.Generator().manual_seed(extra_args.get("seed", 0) + 1)

    # Multi-stream latents (LTXAV, MiniMax H3 video+audio) reach the sampler flat-packed as [B, 1, N]
    latent_shapes = model_k.inner_model.inner_model.latent_shapes
    packed = len(latent_shapes) > 1

    x = noise
    h_orig, w_orig = latent_shapes[0][-2:]
    s_in = x.new_ones([x.shape[0]])

    n_active = int((sigmas[1:] > 0).sum())
    n_scale = n_active if scale_steps < 0 else min(scale_steps, n_active)

    def fresh_noise(shape, ref, step):
        if high_freq_noise is None:
            return torch.randn(shape, generator=generator).to(device=ref.device, dtype=ref.dtype)
        step_noise = copy.copy(high_freq_noise)
        step_noise.seed = high_freq_noise.seed + step
        return step_noise.generate_noise({"samples": torch.empty(shape)}).to(device=ref.device, dtype=ref.dtype)

    def step_tensor(x_t, denoised_t, sigma, sigma_next, size, step):
        if flow_mode:
            eps_t = (x_t - (1.0 - sigma) * denoised_t) / sigma
        else:
            eps_t = (x_t - denoised_t) / sigma

        resize = size is not None and size != tuple(denoised_t.shape[-2:])
        if resize or (size is not None and partial_anchor):
            d4d, meta = _to_4d(denoised_t)
            e4d, _ = _to_4d(eps_t)
            fresh4d, _ = _to_4d(fresh_noise((*denoised_t.shape[:-2], *size), denoised_t, step))
            # Upscale and mix on the real spatial grid of 2x2 channel-patched latents
            if patch_unpack_2x2:
                d4d, e4d, fresh4d = F.pixel_shuffle(d4d, 2), F.pixel_shuffle(e4d, 2), F.pixel_shuffle(fresh4d, 2)
            if resize:
                d4d = _upscale_denoised_4d(d4d, *fresh4d.shape[-2:], denoised_upscale, tukey_alpha)
            e4d = _fourier_mix_noise_4d(e4d, fresh4d, anchor_spectrum, noise_anchor)
            if patch_unpack_2x2:
                d4d, e4d = F.pixel_unshuffle(d4d, 2), F.pixel_unshuffle(e4d, 2)
            denoised_t, eps_t = _from_4d(d4d, meta), _from_4d(e4d, meta)

        if flow_mode:
            return (1.0 - sigma_next) * denoised_t + sigma_next * eps_t
        return denoised_t + sigma_next * eps_t

    for i in trange(len(sigmas) - 1, disable=disable):
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1]

        denoised = model_k(x, sigma * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})

        if sigma_next == 0:
            x = denoised
            continue

        if i < n_scale:
            factor = 1.0 + (scale_ratio - 1.0) * (i + 1) / n_scale
            size = (max(2, int(round(h_orig * factor)) // 2 * 2), max(2, int(round(w_orig * factor)) // 2 * 2))
        else:
            size = tuple(latent_shapes[0][-2:]) if packed else tuple(x.shape[-2:])

        if packed:
            # Only the first (video) stream is upscaled, the others (e.g. audio) are stepped as is
            xs, ds = comfy.utils.unpack_latents(x, latent_shapes), comfy.utils.unpack_latents(denoised, latent_shapes)
            streams = [step_tensor(xs[0], ds[0], sigma, sigma_next, size, i)] + \
                      [step_tensor(xt, dt, sigma, sigma_next, None, i) for xt, dt in zip(xs[1:], ds[1:])]
            x, _ = comfy.utils.pack_latents(streams)
            # The model conds, the preview callback and the final unpack all share this list, update it in place
            latent_shapes[0] = streams[0].shape
        else:
            x = step_tensor(x, denoised, sigma, sigma_next, size, i)

    return x
