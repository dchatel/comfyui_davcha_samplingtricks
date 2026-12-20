import torch

import comfy.latent_formats
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
import folder_paths
from comfy_api.latest import io
from comfy.samplers import KSAMPLER, sampler_object
from .noise import *
from .sampler import sampler_function, fourier_upscale_sampler_function, BandNoise, unpacks_2x2, sigma_upscale_latent
from .latent_upscaler import SigmaLatentUpscaler

SigmaUpscaler = io.Custom("DAVCHA_SIGMA_UPSCALER")

# ------------------------------------------------------------
# Noise nodes
# ------------------------------------------------------------
class DavchaSpectralNoiseBlend(io.ComfyNode):
    """
    Blends a Fractal (A) and Uniform (B) noise together using a frequency-based mask.
    0.0 uses pure Noise B. 1.0 uses pure Noise A.
    """
    
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DavchaSpectralNoiseBlend",
            display_name="Spectral Noise Blend",
            category="davcha/noise/spectral",
            inputs=[
                io.Noise.Input("noise_a"),
                io.Noise.Input("noise_b"),
                io.MultiType.Input("spectrum", types=[io.Sigmas, io.Float], tooltip="1D tensor controlling frequency blending. 0.0 = Noise B, 1.0 = Noise A"),
                io.Boolean.Input("normalize", default=True, tooltip="Normalize the output noise to have a standard deviation of 1.0."),
            ],
            outputs=[
                io.Noise.Output(),
            ]
        )

    @classmethod
    def execute(cls, noise_a, noise_b, spectrum, normalize) -> io.NodeOutput:
        if isinstance(spectrum, float):
            # Convert single float to a 1D tensor for compatibility
            spectrum = torch.tensor([spectrum], dtype=torch.float32)
        elif isinstance(spectrum, list):
            # Convert list of floats to a 1D tensor for compatibility
            spectrum = torch.tensor(spectrum, dtype=torch.float32)
        blended_noise = SpectralNoise(noise_a, noise_b, spectrum, normalize)
        return io.NodeOutput(blended_noise)
    
class DavchaSpectralNoiseEQ(io.ComfyNode):
    """
    Applies a graphic EQ to a single noise source. 
    1.0 is unchanged. 0.0 removes the frequency. >1.0 boosts it.
    """
    
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DavchaSpectralNoiseEQ",
            display_name="Spectral Noise EQ",
            category="davcha/noise/spectral",
            inputs=[
                io.Noise.Input("base_noise", tooltip="Standard Uniform Noise recommended."),
                io.MultiType.Input("spectrum", types=[io.Sigmas, io.Float], tooltip="1D tensor EQ curve. 1.0 = Unity, 0.0 = Mute, 2.0+ = Boost"),
                io.Boolean.Input("normalize", default=True, tooltip="Normalize the output noise to have a standard deviation of 1.0. This is recommended for most use cases."),
            ],
            outputs=[
                io.Noise.Output(),
            ]
        )

    @classmethod
    def execute(cls, base_noise, spectrum, normalize) -> io.NodeOutput:
        if isinstance(spectrum, float):
            # Convert single float to a 1D tensor for compatibility
            spectrum = torch.tensor([spectrum], dtype=torch.float32)
        elif isinstance(spectrum, list):
            # Convert list of floats to a 1D tensor for compatibility
            spectrum = torch.tensor(spectrum, dtype=torch.float32)
        eq_noise = SpectralNoiseEQ(base_noise, spectrum, normalize)
        return io.NodeOutput(eq_noise)

class DavchaMaskedNoise(io.ComfyNode):
    """
    Spatially blends two noises together using an image mask.
    Black areas (0.0) use the Base Noise. White areas (1.0) use the Masked Noise.
    """
    
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DavchaMaskedNoise",
            display_name="Masked Noise Blend",
            category="davcha/noise/spatial",
            inputs=[
                io.Noise.Input("base_noise", tooltip="Noise used where the mask is BLACK (0.0)"),
                io.Noise.Input("masked_noise", tooltip="Noise used where the mask is WHITE (1.0)"),
                io.Mask.Input("mask", tooltip="Spatial Mask tensor"),
                io.Boolean.Input("normalize", default=True, tooltip="Normalize the output noise to have a standard deviation of 1.0. This is recommended for most use cases."),
                io.Boolean.Input("linear_blend", default=False, tooltip="If enabled, performs a linear blend between the two noises. If disabled, uses a square root blend for smoother transitions."),
            ],
            outputs=[
                io.Noise.Output(),
            ]
        )

    @classmethod
    def execute(cls, base_noise, masked_noise, mask, normalize, linear_blend) -> io.NodeOutput:
        blended_noise = MaskedNoise(base_noise, masked_noise, mask, normalize, linear_blend)
        return io.NodeOutput(blended_noise)

class DavchaLatentNoise(io.ComfyNode):
    """
    Converts an encoded image latent (or raw image) into a Noise object.
    Perfect for injecting structured data into a Masked Noise Blend for seamless inpainting.
    Requires the input to perfectly match the generation dimensions.
    """
    
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DavchaLatentNoise",
            display_name="Latent Noise Generator",
            category="davcha/noise",
            inputs=[
                io.MultiType.Input("canvas", types=[io.Latent, io.Image], tooltip="Provide either an encoded LATENT or a pixel IMAGE."),
                io.Combo.Input("mode", default="full", options=["full", "phase", "magnitude"], tooltip="Full: Standard Image. Phase: 'Ghost' structure mask. Magnitude: Custom frequency texture."),
                io.Boolean.Input("normalize", default=True, tooltip="Normalize the output noise to have a standard deviation of 1.0. This is recommended for most use cases."),
                io.Vae.Input("vae", optional=True, tooltip="Required ONLY if providing an IMAGE."),
            ],
            outputs=[
                io.Noise.Output(),
            ]
        )

    @classmethod
    def execute(cls, canvas, mode="full", normalize=True, vae=None) -> io.NodeOutput:
        # 1. Determine if we received an IMAGE (tensor) or LATENT (dict)
        if isinstance(canvas, dict) and "samples" in canvas:
            latent = canvas
            
        elif isinstance(canvas, torch.Tensor):
            # It's an IMAGE, so we must encode it on the fly.
            if vae is None:
                raise ValueError(
                    "\n[Davcha Latent Noise] Missing VAE!\n"
                    "You provided an IMAGE, but no VAE was connected. "
                    "Please connect a VAE to encode the image into latent space."
                )
            
            # Standard ComfyUI VAE Encode: Expects [B, H, W, C], drops alpha channel if present
            pixels = canvas[:, :, :, :3]
            encoded_tensor = vae.encode(pixels)
            
            # Wrap it in the standard ComfyUI latent dictionary format
            latent = {"samples": encoded_tensor}
            
        else:
            raise TypeError(f"[Davcha Latent Noise] Unsupported input type. Expected LATENT dict or IMAGE tensor, got {type(canvas)}")
            
        # 2. Pass to the noise generator object (now including mode)
        latent_noise = LatentNoise(latent, normalize=normalize, mode=mode)
        
        return io.NodeOutput(latent_noise)
    
# ------------------------------------------------------------
# Sampling nodes
# ------------------------------------------------------------
class DavchaBandNoise(io.ComfyNode):
    """
    Draws base_noise at the latent size times scale_ratio and keeps its low frequency band at the latent size.
    Paired with Sampler Fourier Upscale (seed_noise), the upscaled image matches a direct generation at that size with the same seed.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DavchaBandNoise",
            display_name="Band Noise",
            category="davcha/noise/spectral",
            inputs=[
                io.Noise.Input("base_noise"),
                io.Model.Input("model", tooltip="Its latent format decides the spatial grid of the band."),
                io.Float.Input("scale_ratio", default=2.0, min=1.0, max=4.0, step=0.01, tooltip="Same value as Sampler Fourier Upscale."),
            ],
            outputs=[
                io.Noise.Output(),
            ]
        )

    @classmethod
    def execute(cls, base_noise, model, scale_ratio) -> io.NodeOutput:
        return io.NodeOutput(BandNoise(base_noise, scale_ratio, unpacks_2x2(model)))

class DavchaScheduledSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        template = io.Autogrow.TemplatePrefix(input=io.Sampler.Input("sampler"), prefix="sampler", min=1, max=10)
        return io.Schema(
            node_id="DavchaScheduledSampler",
            category="sampling/custom_sampling/samplers",
            inputs=[
                io.Autogrow.Input("autogrow", template=template),
                io.String.Input("splits", multiline=False, dynamic_prompts=False),
            ],
            outputs=[
                io.Sampler.Output(),
            ]
        )
   
    @classmethod
    def execute(cls, autogrow, splits) -> io.NodeOutput:
        splits_list = [int(s.strip()) for s in splits.split(',')]
        samplers = [v for k, v in sorted(autogrow.items())]
        
        return io.NodeOutput(KSAMPLER(sampler_function, extra_options={'samplers': samplers, 'splits': splits_list}))

class DavchaLoadSigmaUpscaler(io.ComfyNode):
    """
    Loads a sigma-conditioned latent upscaler for Sampler Fourier Upscale.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DavchaLoadSigmaUpscaler",
            display_name="Load Sigma Latent Upscaler",
            category="loaders",
            inputs=[
                io.Combo.Input("model_name", options=folder_paths.get_filename_list("latent_upscale_models")),
            ],
            outputs=[
                SigmaUpscaler.Output(),
            ],
        )

    @classmethod
    def execute(cls, model_name) -> io.NodeOutput:
        sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("latent_upscale_models", model_name), safe_load=True)
        model = SigmaLatentUpscaler(
            latent_channels=sd["conv_out.weight"].shape[0],
            channels=sd["conv_in.weight"].shape[0],
            num_blocks=len({k.split(".")[1] for k in sd if k.startswith("blocks.")}),
            dtype=comfy.model_management.vae_dtype(allowed_dtypes=[torch.bfloat16, torch.float32]),
            operations=comfy.ops.disable_weight_init)
        patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=comfy.model_management.get_torch_device(), offload_device=comfy.model_management.unet_offload_device())
        model.load_state_dict(sd, assign=patcher.is_dynamic())
        return io.NodeOutput(patcher)

class DavchaSigmaUpscaleLatent(io.ComfyNode):
    """
    Upscales a clean Qwen Image 2.1 latent with a Sigma Latent Upscaler.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DavchaSigmaUpscaleLatent",
            display_name="Upscale Latent With Sigma Upscaler",
            category="latent",
            inputs=[
                SigmaUpscaler.Input("upscale_model"),
                io.Latent.Input("samples"),
                io.Float.Input("scale_by", default=2.0, min=1.0, max=4.0, step=0.01),
            ],
            outputs=[
                io.Latent.Output(),
            ],
        )

    @classmethod
    def execute(cls, upscale_model, samples, scale_by) -> io.NodeOutput:
        latent_format = comfy.latent_formats.QwenImage21()
        x = latent_format.process_in(samples["samples"])
        size = (round(x.shape[-2] * scale_by), round(x.shape[-1] * scale_by))
        x = sigma_upscale_latent(upscale_model, x.to(upscale_model.load_device, torch.float32), size)
        return io.NodeOutput({"samples": latent_format.process_out(x).cpu()})

class DavchaSamplerFourierUpscale(io.ComfyNode):
    """
    Latent upscaler sampler with energy-preserving Fourier noise anchoring.
    2x2 channel-patched latents (Flux.2, Wan 2.2) are unpacked before upscaling.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DavchaSamplerFourierUpscale",
            display_name="Sampler Fourier Upscale",
            category="sampling/custom_sampling/samplers",
            inputs=[
                io.Float.Input("scale_ratio", default=1.26, min=1.0, max=4.0, step=0.01, tooltip="Total upscale ratio reached at the last scaling step."),
                io.Int.Input("scale_steps", default=-1, min=-1, max=100, step=1, tooltip="Number of steps over which the upscale is ramped. -1 = all steps."),
                io.Combo.Input("denoised_upscale", default="bislerp", options=["bislerp", "fourier_tukey", "bicubic", "bilinear"]),
                io.Float.Input("noise_anchor", default=1.0, min=0.0, max=1.0, step=0.05, tooltip="0.0 = fresh noise (like LCMUpscale), 1.0 = preserve exact low-freq noise."),
                io.Float.Input("tukey_alpha", default=0.25, min=0.0, max=1.0, step=0.05, tooltip="Cosine taper width when using fourier_tukey."),
                io.MultiType.Input("anchor_spectrum", types=[io.Sigmas, io.Float], optional=True, tooltip="Optional radial anchoring curve (0.0 to 1.0) over the original frequency band."),
                io.Noise.Input("high_freq_noise", optional=True, tooltip="Optional Noise node (e.g. SpectralNoiseEQ) supplying the high frequencies. Its seed is offset by the step index."),
                io.Boolean.Input("seed_noise", default=False, tooltip="Draw the seed's noise at the upscaled size and give every size its band of it (Decide-then-Render). Start from Band Noise with the same scale_ratio. high_freq_noise, if connected, draws that noise and must be Band Noise's base_noise."),
                io.Sampler.Input("sampler", optional=True, tooltip="Sampler running the steps, euler if not connected. Steps followed by a resize or a noise mix run one at a time, so multistep samplers lose their history there."),
                io.Vae.Input("vae", optional=True, tooltip="Upscale the denoised estimate in pixel space: decode, resize with denoised_upscale, encode. Avoids the doubled edges of latents whose cells encode their own detail (Qwen Image 2.1, MiniMax H3)."),
                io.MultiType.Input("upscale_model", types=[io.LatentUpscaleModel, SigmaUpscaler], optional=True, tooltip="Upscale the denoised estimate with a latent upscale model instead (MiniMax H3, Hunyuan Video 1.5, LTX). The LTX upsampler also needs the vae input, for its latent statistics. A Sigma Latent Upscaler (Qwen Image 2.1) corrects the Fourier upscale of the denoised estimate; noise_anchor then only keeps the part of the noise that is still white."),
            ],
            outputs=[
                io.Sampler.Output(),
            ],
        )

    @classmethod
    def execute(cls, scale_ratio, scale_steps, denoised_upscale, noise_anchor, tukey_alpha, anchor_spectrum=None, high_freq_noise=None, seed_noise=False, sampler=None, vae=None, upscale_model=None) -> io.NodeOutput:
        if sampler is None:
            sampler = sampler_object("euler")
        if anchor_spectrum is None:
            anchor_spectrum = 1.0
        if isinstance(anchor_spectrum, float):
            anchor_spectrum = torch.tensor([anchor_spectrum], dtype=torch.float32)
        elif isinstance(anchor_spectrum, list):
            anchor_spectrum = torch.tensor(anchor_spectrum, dtype=torch.float32)

        return io.NodeOutput(KSAMPLER(fourier_upscale_sampler_function, extra_options={
            "scale_ratio": scale_ratio,
            "scale_steps": scale_steps,
            "denoised_upscale": denoised_upscale,
            "noise_anchor": noise_anchor,
            "anchor_spectrum": anchor_spectrum.to(torch.float32),
            "tukey_alpha": tukey_alpha,
            "high_freq_noise": high_freq_noise,
            "seed_noise": seed_noise,
            "sampler": sampler,
            "vae": vae,
            "upscale_model": upscale_model,
        }))

class DavchaEnsureDecreasingSigmas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DavchaEnsureDecreasingSigmas",
            category="sampling/custom_sampling/samplers",
            inputs=[
                io.Sigmas.Input("sigmas"),
            ],
            outputs=[
                io.Sigmas.Output(),
            ]
        )
   
    @classmethod
    def execute(cls, sigmas) -> io.NodeOutput:
        # Ensure that the sigmas are strictly decreasing
        x = torch.clone(sigmas)
        d = abs(x[1:] - x[:-1])
        x[-1] = 0.0
        x[:-1] = reversed(reversed(d).cumsum(dim=0))
        return io.NodeOutput(x)
