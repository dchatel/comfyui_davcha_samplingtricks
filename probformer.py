# Training-free token uncertainty for DiT models, after ProbFormer (https://hleephilip.github.io/ProbFormer/).
# The paper propagates the token variance analytically through each block of SD3/Flux. Here the variance is measured
# by Monte-Carlo instead: K re-noised copies of the clean estimate run through the first `depth` blocks only, the
# remaining blocks are skipped. This works with any model whose blocks run through the "dit" replace patches.
import math
import torch
import comfy.model_patcher
import comfy.patcher_extension


class RunningVariance:
    def __init__(self):
        self.count = 0
        self.mean = None
        self.m2 = None

    def add(self, value):
        self.count += 1
        if self.mean is None:
            self.mean, self.m2 = value.clone(), torch.zeros_like(value)
            return
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    def variance(self):
        return self.m2 / (self.count - 1)


class BlockProbe:
    """
    Patches every dit block of a model, counting them in the order they run.
    mode None runs the model as is, "probe" keeps the image tokens out of block `depth` and skips the
    following blocks, "inject" adds `delta` to the image tokens out of block `depth`.
    """

    def __init__(self, diffusion_model):
        # MOSS-Image, Fibo2, Qwen-Image 2.1 and LTX embed every latent pixel and have no patch_size
        self.patch_size = getattr(diffusion_model, "patch_size", 1)
        self.max_blocks = max(len(m) for m in diffusion_model.modules() if isinstance(m, torch.nn.ModuleList))
        self.mode = None
        self.depth = 0
        self.total = 0
        self.index = 0
        self.n_tokens = 0
        self.tokens = None
        self.delta = None
        self.captured = {}

    def install(self, model_options, apply_wrapper):
        model_options = comfy.model_patcher.create_model_options_clone(model_options)
        model_options.setdefault("transformer_options", {})
        previous = model_options["transformer_options"].get("patches_replace", {}).get("dit", {})
        for name in ("double_block", "single_block"):
            for i in range(self.max_blocks):
                patch = self.block_patch(previous.get((name, i)))
                model_options = comfy.model_patcher.set_model_options_patch_replace(model_options, patch, "dit", name, i)
        comfy.patcher_extension.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "davcha_probformer", apply_wrapper, model_options, is_model_options=True)
        return model_options

    def patch_dims(self, spatial):
        p = tuple(self.patch_size) if isinstance(self.patch_size, (tuple, list)) else (self.patch_size, self.patch_size)
        return (1,) * (len(spatial) - len(p)) + p

    def grid(self, spatial):
        return tuple(-(-s // p) for s, p in zip(spatial, self.patch_dims(spatial)))

    def run(self, executor, x, *args, **kwargs):
        self.index = 0
        self.tokens = None
        self.n_tokens = math.prod(self.grid(x.shape[2:]))
        out = executor(x, *args, **kwargs)
        if self.mode is None:
            self.total = self.index
        elif self.index < self.depth:
            raise RuntimeError(f"ProbFormer: the model ran {self.index} dit blocks, fewer than depth {self.depth}.")
        return out

    def block_patch(self, previous):
        def patch(args, extra):
            i = self.index
            self.index += 1
            if self.mode == "probe" and i >= self.depth:
                return args
            out = previous(args, extra) if previous is not None else extra["original_block"](args)
            if self.mode is None or i != self.depth - 1:
                return out

            key = "img" if "img" in out else "x"
            to = args.get("transformer_options", {})
            # Reference latents follow the target tokens. Flux single blocks run on cat(txt, img),
            # Qwen-Image 2.1 puts the text and references first
            if "prefix_len" in args:
                start = args["prefix_len"]
            elif to.get("block_type") == "single" and "img_slice" in to:
                start = to["img_slice"][0]
            else:
                start = 0
            end = start + self.n_tokens
            if self.mode == "probe":
                self.tokens = out[key][:, start:end].float()
                return out
            tokens = out[key].clone()
            tokens[:, start:end] += self.delta.to(tokens.dtype)
            return {**out, key: tokens}
        return patch

    def capture_wrapper(self, executor, x, t, c_concat, c_crossattn, control, transformer_options, **kwargs):
        out = self.run(executor, x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        if self.mode == "probe":
            cond_or_uncond = transformer_options["cond_or_uncond"]
            for c, tokens in zip(cond_or_uncond, self.tokens.chunk(len(cond_or_uncond))):
                self.captured.setdefault(c, tokens)
        return out

    def token_mask(self, score, spatial, fraction):
        """Top `fraction` of the tokens by score, as a [B, 1, *spatial] latent mask."""
        b, n = score.shape
        mask = torch.zeros_like(score)
        mask.scatter_(1, score.topk(math.ceil(fraction * n), dim=1).indices, 1.0)
        mask = mask.reshape(b, *self.grid(spatial))
        for d, p in enumerate(self.patch_dims(spatial)):
            mask = mask.repeat_interleave(p, dim=d + 1)
        mask = mask[(slice(None),) + tuple(slice(0, s) for s in spatial)]
        return mask.unsqueeze(1)


def channel_normalized_std(variance):
    # Hidden channels differ in scale by orders of magnitude: weigh each one by its mean std over the tokens
    std = variance.sqrt()
    return (std / std.mean(dim=1, keepdim=True).clamp_min(1e-12)).mean(dim=-1)


def refine_sampler_function(model_k, noise, sigmas, extra_args=None, callback=None, disable=None, **extra_options):
    sampler = extra_options.pop("sampler")
    steps = extra_options.pop("steps")
    depth = extra_options.pop("depth")
    fraction = extra_options.pop("fraction")
    candidates = extra_options.pop("candidates")

    extra_args = {} if extra_args is None else extra_args
    guider = model_k.inner_model
    model_patcher = guider.model_patcher
    model_sampling = model_patcher.get_model_object("model_sampling")
    probe = BlockProbe(model_patcher.get_model_object("diffusion_model"))
    probe_args = {**extra_args, "model_options": probe.install(extra_args.get("model_options", {}), probe.capture_wrapper)}
    seed = extra_args.get("seed", 0)

    def renoise(center, sigma, generator):
        return model_sampling.noise_scaling(sigma, torch.randn(center.shape, generator=generator).to(center), center)

    def refine(x, sigma, step):
        # ProbFormer Eq. 13: re-noise the clean estimate and take the new estimate on the most uncertain tokens
        generator = torch.Generator().manual_seed(seed + step + 1)
        probe.mode = None
        center = model_k(x, sigma, **probe_args)
        if probe.total == 0:
            raise RuntimeError("ProbFormer: this model has no dit block patches.")
        probe.depth = max(1, min(probe.total, round(depth * probe.total)))

        stats = RunningVariance()
        probe.mode = "probe"
        for _ in range(candidates):
            probe.captured = {}
            model_k(renoise(center, sigma, generator), sigma, **probe_args)
            cond, uncond = probe.captured[0], probe.captured.get(1)
            stats.add(cond if uncond is None else uncond + guider.cfg * (cond - uncond))
        probe.mode = None
        probe.captured = {}

        mask = probe.token_mask(channel_normalized_std(stats.variance()), x.shape[2:], fraction).to(x)
        proposal = model_k(renoise(center, sigma, generator), sigma, **probe_args)
        # The noise residual of x is kept: flow models only move the (1 - sigma) clean part
        return x + model_sampling.noise_scaling(sigma, torch.zeros_like(x), mask * (proposal - center))

    def offset_callback(offset):
        if callback is None:
            return None
        return lambda d: callback({**d, "i": d["i"] + offset})

    n_refine = min(steps, len(sigmas) - 2)
    x = noise
    for i in range(n_refine):
        x = sampler.sampler_function(model_k, x, sigmas[i:i + 2], extra_args={**probe_args, "seed": seed + i}, callback=offset_callback(i), disable=True, **sampler.extra_options)
        x = refine(x, sigmas[i + 1] * x.new_ones([x.shape[0]]), i)
    return sampler.sampler_function(model_k, x, sigmas[n_refine:], extra_args=extra_args, callback=offset_callback(n_refine), disable=disable, **sampler.extra_options)


def diversify_patch(model_patcher, depth, strength, candidates, start_step, end_step, seed):
    """Adds strength * sqrt(variance) noise to the image tokens out of block `depth` (ProbFormer Eq. 14)."""
    model_patcher = model_patcher.clone()
    probe = BlockProbe(model_patcher.get_model_object("diffusion_model"))

    def wrapper(executor, x, t, c_concat, c_crossattn, control, transformer_options, **kwargs):
        args = (x, t, c_concat, c_crossattn, control, transformer_options)
        probe.mode = None
        out = probe.run(executor, *args, **kwargs)
        steps = torch.isclose(transformer_options["sample_sigmas"], t[0].to(transformer_options["sample_sigmas"])).nonzero()
        if len(steps) == 0 or not start_step <= int(steps[0]) <= end_step:
            return out
        if probe.total == 0:
            raise RuntimeError("ProbFormer: this model has no dit block patches.")
        step = int(steps[0])

        model_sampling = executor.class_obj.model_sampling
        generator = torch.Generator().manual_seed(seed + step)
        probe.depth = max(1, min(probe.total, round(depth * probe.total)))
        stats = RunningVariance()
        probe.mode = "probe"
        for _ in range(candidates):
            candidate = model_sampling.noise_scaling(t, torch.randn(x.shape, generator=generator).to(x), out.to(x))
            probe.run(executor, candidate, *args[1:], **kwargs)
            stats.add(probe.tokens)
        variance = stats.variance()

        # Same token noise for the cond and uncond chunks of each image
        chunks = len(transformer_options["cond_or_uncond"])
        eps = torch.randn((x.shape[0] // chunks, *variance.shape[1:]), generator=generator).to(variance).repeat(chunks, 1, 1)
        probe.delta = strength * variance.sqrt() * eps
        probe.mode = "inject"
        out = probe.run(executor, *args, **kwargs)
        probe.mode = None
        probe.delta = None
        return out

    model_patcher.model_options = probe.install(model_patcher.model_options, wrapper)
    return model_patcher
