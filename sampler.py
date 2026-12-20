import copy
import math
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import trange
import comfy.utils
import comfy.sample
import comfy.model_sampling
import comfy.model_management
import comfy.latent_formats
import comfy.model_patcher
from comfy.ldm.hunyuan_video.upsampler import HunyuanVideo15SRModel
from comfy.ldm.lightricks.latent_upsampler import LatentUpsampler
from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler

from .noise import create_radial_filter
from .latent_upscaler import SigmaLatentUpscaler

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


def _model_upscale(upscale_model, latent, size, method, tukey_alpha, vae):
    if isinstance(upscale_model, HunyuanVideo15SRModel):
        x4d, meta = _to_4d(latent)
        return upscale_model.resample_latent(_from_4d(_upscale_denoised_4d(x4d, *size, method, tukey_alpha), meta))
    model = upscale_model.model
    if isinstance(model, MiniMaxH3LatentUpscaler):
        target = (latent.shape[2], *size)
        comfy.model_management.load_models_gpu([upscale_model], memory_required=model.memory_required(latent.shape, target))
        return model(latent.to(device=upscale_model.load_device, dtype=upscale_model.model_dtype()), target)
    if isinstance(model, LatentUpsampler):
        if vae is None:
            raise ValueError("[DavchaFourierUpscale] The LTX latent upsampler needs the vae input for its latent statistics.")
        # A fixed factor, on latents un-normalized with the VAE statistics
        stats = vae.first_stage_model.per_channel_statistics
        comfy.model_management.load_models_gpu([upscale_model], memory_required=math.prod(latent.shape) * 3000.0)
        out = stats.normalize(model(stats.un_normalize(latent.to(device=upscale_model.load_device, dtype=upscale_model.model_dtype()))))
        # Resizing latents breaks their cells, other step sizes go through pixel space
        return out if tuple(out.shape[-2:]) == tuple(size) else _pixel_resize(vae, out, size, method, tukey_alpha)
    raise ValueError(f"[DavchaFourierUpscale] Unsupported latent upscale model: {type(model).__name__}")


def _sigma_upscaler_correction(patcher, fourier_x, lr_size, sigma):
    comfy.model_management.load_models_gpu([patcher])
    dtype = patcher.model_dtype()
    sigmas = torch.full((fourier_x.shape[0],), float(sigma), device=patcher.load_device, dtype=dtype)
    return patcher.model(fourier_x.to(device=patcher.load_device, dtype=dtype), lr_size, sigmas).to(fourier_x)


def _pixel_resize(vae, latent, size, method, tukey_alpha):
    images = vae.decode(latent).to(latent.device)
    ratio = vae.spacial_compression_decode()
    flat = images.reshape(-1, *images.shape[-3:]).movedim(-1, 1)
    h2, w2 = size[0] * ratio, size[1] * ratio
    if h2 < flat.shape[-2]:
        flat = comfy.utils.common_upscale(flat, w2, h2, "area", "disabled")
    else:
        flat = _upscale_denoised_4d(flat, h2, w2, method, tukey_alpha)
    flat = flat.clamp(0.0, 1.0).movedim(1, -1)
    images = flat.reshape(*images.shape[:-3], *flat.shape[1:])
    if images.ndim == 5:
        # Video VAEs encode one [T, H, W, C] clip at a time
        return torch.cat([vae.encode(clip) for clip in images])
    return vae.encode(images)


def _band_layout(h, w, h2, w2):
    h0 = h2 // 2 - h // 2
    w0 = w2 // 2 - w // 2
    return h0, w0, h % 2 == 0 and h0 + h < h2, w % 2 == 0 and w0 + w < w2


def _fold_band(fft_x, h, w):
    # The (h, w) band of a larger centred spectrum. With an even band side, both ends of the larger spectrum
    # fold into its Nyquist bins, so white noise keeps unit variance. _fourier_mix_noise_4d splits them back.
    h0, w0, split_h, split_w = _band_layout(h, w, *fft_x.shape[-2:])
    band = fft_x[..., h0:h0 + h, w0:w0 + w].clone()
    col = fft_x[..., h0:h0 + h, w0 + w].clone() if split_w else None
    if split_h:
        band[..., 0, :] = (band[..., 0, :] + fft_x[..., h0 + h, w0:w0 + w]) * math.sqrt(0.5)
        if split_w:
            col[..., 0] = (col[..., 0] + fft_x[..., h0 + h, w0 + w]) * math.sqrt(0.5)
    if split_w:
        band[..., :, 0] = (band[..., :, 0] + col) * math.sqrt(0.5)
    return band


def _fourier_downscale_noise(x4d: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if tuple(x4d.shape[-2:]) == (h, w):
        return x4d
    fft_x = torch.fft.fftshift(torch.fft.fft2(x4d.to(torch.float32), dim=(-2, -1), norm="ortho"), dim=(-2, -1))
    out = torch.fft.ifft2(torch.fft.ifftshift(_fold_band(fft_x, h, w), dim=(-2, -1)), dim=(-2, -1), norm="ortho").real
    return out.to(x4d.dtype)


def _centred_fft(x4d):
    return torch.fft.fftshift(torch.fft.fft2(x4d.to(torch.float32), dim=(-2, -1), norm="ortho"), dim=(-2, -1))


def _centred_ifft(fft_x):
    return torch.fft.ifft2(torch.fft.ifftshift(fft_x, dim=(-2, -1)), dim=(-2, -1), norm="ortho").real


def _anchor_mask(anchor_spectrum, noise_anchor, h, w, device):
    return torch.clamp(create_radial_filter(anchor_spectrum, h, w, device) * noise_anchor, 0.0, 1.0)


def _radial_power(fft_e):
    # Mean power of a centred spectrum over rings, per channel: white noise gives 1
    h, w = fft_e.shape[-2:]
    y = torch.linspace(-1, 1, h, device=fft_e.device)[:, None]
    x = torch.linspace(-1, 1, w, device=fft_e.device)[None, :]
    radius = torch.sqrt(x * x + y * y)
    bins = max(h, w) // 2
    idx = (radius / radius.max() * (bins - 1)).round().long().flatten()
    power = fft_e.abs().square().flatten(-2)
    total = power.new_zeros((*power.shape[:-1], bins)).index_add_(-1, idx, power)
    count = torch.bincount(idx, minlength=bins).to(power)
    return (total / count)[..., idx].unflatten(-1, (h, w))


def _fourier_mix_noise_4d(eps4d, fresh4d, anchor_spectrum, noise_anchor):
    if noise_anchor <= 0.0:
        return fresh4d
    mask = _anchor_mask(anchor_spectrum, noise_anchor, *eps4d.shape[-2:], eps4d.device)
    return _mix_noise_band(_centred_fft(eps4d), fresh4d, mask).to(eps4d.dtype)


def _mix_noise_band(fft_e, fresh4d, mask):
    h, w = fft_e.shape[-2:]
    h0, w0, split_h, split_w = _band_layout(h, w, *fresh4d.shape[-2:])
    fft_f = _centred_fft(fresh4d)

    # Replace the band of the fresh noise by its mix with eps: the change is split back over both ends of the
    # Nyquist bins. Fresh noise that already holds eps as its band (seed_noise) comes out unchanged.
    fold_f = _fold_band(fft_f, h, w)
    d = torch.sqrt(mask) * fft_e + (torch.sqrt(1.0 - mask) - 1.0) * fold_f
    if split_h:
        d[..., 0, :] *= math.sqrt(0.5)
    if split_w:
        d[..., :, 0] *= math.sqrt(0.5)
    fft_f[..., h0:h0 + h, w0:w0 + w] += d
    if split_h:
        fft_f[..., h0 + h, w0:w0 + w] += d[..., 0, :]
    if split_w:
        fft_f[..., h0:h0 + h, w0 + w] += d[..., :, 0]
    if split_h and split_w:
        fft_f[..., h0 + h, w0 + w] += d[..., 0, 0]
    return _centred_ifft(fft_f)


def _anchor_noise_estimate(eps4d, fresh4d, anchor_spectrum, noise_anchor):
    """Anchors only the Wiener estimate of the noise in eps, per ring and channel: the power above white noise is
    content the model would read as signal at the new size. Fresh noise fills the variance it lacks."""
    if noise_anchor <= 0.0:
        return fresh4d
    mask = _anchor_mask(anchor_spectrum, noise_anchor, *eps4d.shape[-2:], eps4d.device)
    fft_e = _centred_fft(eps4d)
    power = _radial_power(fft_e).clamp(min=1.0)
    return _mix_noise_band(fft_e / power.sqrt(), fresh4d, mask / power).to(eps4d.dtype)


def sigma_upscale_latent(upscale_model, x4d, size):
    """Clean latent upscale: zero-padded spectrum, then the codes corrected by a Sigma Latent Upscaler."""
    up = fourier_upscale_latent(x4d, *size)
    return up + _sigma_upscaler_correction(upscale_model, up, x4d.shape[-2:], 0.0)


def fourier_upscale_latent(x4d, h2, w2):
    """Zero-padded spectrum of x at (h2, w2): the anchoring of _fourier_mix_noise_4d with no fresh noise."""
    return _fourier_mix_noise_4d(x4d, x4d.new_zeros((*x4d.shape[:-2], h2, w2)), torch.ones(1), 1.0)


def unpacks_2x2(model_patcher):
    return isinstance(model_patcher.get_model_object("latent_format"), (comfy.latent_formats.Flux2, comfy.latent_formats.Wan22))


def _upscaled_size(h, w, factor):
    return max(2, int(round(h * factor)) // 2 * 2), max(2, int(round(w * factor)) // 2 * 2)


def _noise_band(noise, size, unpack_2x2):
    n4d, meta = _to_4d(noise)
    h, w = size
    if unpack_2x2:
        n4d, h, w = F.pixel_shuffle(n4d, 2), h * 2, w * 2
    n4d = _fourier_downscale_noise(n4d, h, w)
    if unpack_2x2:
        n4d = F.pixel_unshuffle(n4d, 2)
    return _from_4d(n4d, meta)


class BandNoise:
    """The band of the noise drawn at the upscaled size, matching Sampler Fourier Upscale with seed_noise."""

    def __init__(self, base_noise, scale_ratio, unpack_2x2):
        self.base_noise = base_noise
        self.scale_ratio = scale_ratio
        self.unpack_2x2 = unpack_2x2
        self.seed = getattr(base_noise, "seed", 0)

    def generate_noise(self, input_latent):
        samples = input_latent["samples"]
        full_shape = (*samples.shape[:-2], *_upscaled_size(*samples.shape[-2:], self.scale_ratio))
        full = self.base_noise.generate_noise({**input_latent, "samples": torch.empty(full_shape)})
        return _noise_band(full, samples.shape[-2:], self.unpack_2x2)


def fourier_upscale_sampler_function(model_k, noise, sigmas, extra_args=None, callback=None, disable=None, **extra_options):
    scale_ratio = extra_options.pop("scale_ratio")
    scale_steps = extra_options.pop("scale_steps")
    denoised_upscale = extra_options.pop("denoised_upscale")
    noise_anchor = extra_options.pop("noise_anchor")
    anchor_spectrum = extra_options.pop("anchor_spectrum")
    tukey_alpha = extra_options.pop("tukey_alpha")
    high_freq_noise = extra_options.pop("high_freq_noise")
    seed_noise = extra_options.pop("seed_noise")
    sampler = extra_options.pop("sampler")
    upscale_model = extra_options.pop("upscale_model")
    vae = extra_options.pop("vae")

    extra_args = {} if extra_args is None else extra_args
    model_patcher = model_k.inner_model.model_patcher
    flow_mode = isinstance(model_patcher.get_model_object("model_sampling"), comfy.model_sampling.CONST)
    patch_unpack_2x2 = unpacks_2x2(model_patcher)
    latent_format = model_patcher.get_model_object("latent_format")
    partial_anchor = noise_anchor < 1.0 or bool((anchor_spectrum < 1.0).any())
    # A Sigma Latent Upscaler also changes how the noise is anchored
    sigma_upscaler = isinstance(upscale_model, comfy.model_patcher.ModelPatcher) and isinstance(upscale_model.model, SigmaLatentUpscaler)
    generator = torch.Generator().manual_seed(extra_args.get("seed", 0) + 1)

    # Multi-stream latents (LTXAV, MiniMax H3 video+audio) reach the sampler flat-packed as [B, 1, N]
    latent_shapes = model_k.inner_model.inner_model.latent_shapes
    packed = len(latent_shapes) > 1

    x = noise
    h_orig, w_orig = latent_shapes[0][-2:]

    n_active = int((sigmas[1:] > 0).sum())
    n_scale = n_active if scale_steps < 0 else min(scale_steps, n_active)
    # Steps followed by a resize or a noise mix run one at a time, the rest in one call to the sampler
    n_mixed = n_active if partial_anchor else n_scale

    def fresh_noise(shape, ref, step):
        if seed_noise:
            return _noise_band(eps_full, shape[-2:], patch_unpack_2x2)
        if high_freq_noise is None:
            return torch.randn(shape, generator=generator).to(device=ref.device, dtype=ref.dtype)
        step_noise = copy.copy(high_freq_noise)
        step_noise.seed = high_freq_noise.seed + step
        return step_noise.generate_noise({"samples": torch.empty(shape)}).to(device=ref.device, dtype=ref.dtype)

    def upscale_denoised(denoised_t, size):
        shape = (*denoised_t.shape[:-2], *size)
        if upscale_model is not None or vae is not None:
            # Latent upscale models and the VAE work on the native latents, out of the model space
            latent = latent_format.process_out(denoised_t)
            if upscale_model is not None:
                latent = _model_upscale(upscale_model, latent, size, denoised_upscale, tukey_alpha, vae)
            else:
                latent = _pixel_resize(vae, latent, size, denoised_upscale, tukey_alpha)
            return latent_format.process_in(latent.reshape(shape).to(device=denoised_t.device, dtype=denoised_t.dtype))
        d4d, meta = _to_4d(denoised_t)
        # Upscale on the real spatial grid of 2x2 channel-patched latents
        if patch_unpack_2x2:
            d4d = F.pixel_unshuffle(_upscale_denoised_4d(F.pixel_shuffle(d4d, 2), size[0] * 2, size[1] * 2, denoised_upscale, tukey_alpha), 2)
        else:
            d4d = _upscale_denoised_4d(d4d, *size, denoised_upscale, tukey_alpha)
        return _from_4d(d4d, meta)

    def rescale_tensor(x_t, denoised_t, sigma, size, step):
        resize = size != tuple(denoised_t.shape[-2:])
        if not (resize or partial_anchor):
            return x_t

        if resize and sigma_upscaler:
            # The network corrects the codes of d as a clean latent (sigma 0): run on x, it also turns the noise
            # into structures
            x4d, meta = _to_4d(x_t)
            d4d, _ = _to_4d(denoised_t)
            fresh4d, _ = _to_4d(fresh_noise((*x_t.shape[:-2], *size), x_t, step))
            e4d = _anchor_noise_estimate((x4d - (1.0 - sigma) * d4d) / sigma, fresh4d, anchor_spectrum, noise_anchor)
            d_up = sigma_upscale_latent(upscale_model, d4d, size)
            return _from_4d((1.0 - sigma) * d_up + sigma * e4d, meta)

        if flow_mode:
            eps_t = (x_t - (1.0 - sigma) * denoised_t) / sigma
        else:
            eps_t = (x_t - denoised_t) / sigma

        if resize:
            denoised_t = upscale_denoised(denoised_t, size)
        e4d, meta = _to_4d(eps_t)
        fresh4d, _ = _to_4d(fresh_noise(denoised_t.shape, denoised_t, step))
        # Mix on the real spatial grid of 2x2 channel-patched latents
        if patch_unpack_2x2:
            e4d, fresh4d = F.pixel_shuffle(e4d, 2), F.pixel_shuffle(fresh4d, 2)
        e4d = _fourier_mix_noise_4d(e4d, fresh4d, anchor_spectrum, noise_anchor)
        if patch_unpack_2x2:
            e4d = F.pixel_unshuffle(e4d, 2)
        eps_t = _from_4d(e4d, meta)

        if flow_mode:
            return (1.0 - sigma) * denoised_t + sigma * eps_t
        return denoised_t + sigma * eps_t

    def run_sampler(x, start, end, disable):
        last = {}

        def step_callback(d):
            last["denoised"] = d["denoised"]
            if callback is not None:
                callback({**d, "i": d["i"] + start})

        step_args = {**extra_args, "seed": extra_args.get("seed", 0) + start}
        x = sampler.sampler_function(model_k, x, sigmas[start:end + 1], extra_args=step_args, callback=step_callback, disable=disable, **sampler.extra_options)
        return x, last.get("denoised")

    if seed_noise:
        # The noise of the upscaled size, as Band Noise draws it for the start. Every size takes its band of this noise.
        full_shape = (*latent_shapes[0][:-2], *_upscaled_size(h_orig, w_orig, scale_ratio))
        if high_freq_noise is None:
            eps_full = comfy.sample.prepare_noise(torch.empty(full_shape), extra_args.get("seed", 0))
        else:
            eps_full = high_freq_noise.generate_noise({"samples": torch.empty(full_shape)})
        eps_full = eps_full.to(device=x.device, dtype=x.dtype)

    for i in trange(n_mixed, disable=disable):
        # The sampler steps to the next sigma, where the latent is split again with its last denoised estimate
        x, denoised = run_sampler(x, i, i + 1, True)
        sigma = sigmas[i + 1]

        if i < n_scale:
            size = _upscaled_size(h_orig, w_orig, 1.0 + (scale_ratio - 1.0) * (i + 1) / n_scale)
        else:
            size = tuple(latent_shapes[0][-2:]) if packed else tuple(x.shape[-2:])

        if packed:
            # Only the first (video) stream is upscaled, the others (e.g. audio) are kept as is
            xs, ds = comfy.utils.unpack_latents(x, latent_shapes), comfy.utils.unpack_latents(denoised, latent_shapes)
            streams = [rescale_tensor(xs[0], ds[0], sigma, size, i)] + xs[1:]
            x, _ = comfy.utils.pack_latents(streams)
            # The model conds, the preview callback and the final unpack all share this list, update it in place
            latent_shapes[0] = streams[0].shape
        else:
            x = rescale_tensor(x, denoised, sigma, size, i)

    if n_mixed < len(sigmas) - 1:
        x, _ = run_sampler(x, n_mixed, len(sigmas) - 1, disable)
    return x
