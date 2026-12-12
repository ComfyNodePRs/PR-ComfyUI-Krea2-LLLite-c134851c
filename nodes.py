"""Independent Krea2 LLLite model patches; no backbone LoRA or input expansion."""

import torch
import folder_paths
import comfy.ldm.krea2.model
import comfy.lora
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.patcher_extension
import comfy.utils
from comfy_api.latest import io
from .lllite_model import Krea2LLLiteControl, Krea2LLLiteAttention, PREFIX, CONTROL_KEY, config_from_metadata, control_autocast

LLLiteType = io.Custom('KREA2_LLLITE_CONTROL')


class Krea2LLLiteLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='Krea2LLLiteLoader', display_name='Load Krea2-LLLite', category='Krea2-LLLite',
                         inputs=[io.Combo.Input('name', options=folder_paths.get_filename_list('model_patches'))],
                         outputs=[LLLiteType.Output()])

    @classmethod
    def execute(cls, name):
        path = folder_paths.get_full_path_or_raise('model_patches', name)
        state, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        config = config_from_metadata(metadata)
        if any(not key.startswith(PREFIX) for key in state):
            raise ValueError('Krea2-LLLite checkpoint contains non-control weights')
        control = Krea2LLLiteControl(**config, operations=comfy.ops.manual_cast,
                                    device=comfy.model_management.unet_offload_device(),
                                    dtype=comfy.utils.weight_dtype(state))
        control.load_state_dict({key[len(PREFIX):]: value for key, value in state.items()}, strict=True)
        return io.NodeOutput(comfy.model_patcher.ModelPatcher(
            control, load_device=comfy.model_management.get_torch_device(),
            offload_device=comfy.model_management.unet_offload_device()))


class Krea2LLLitePatch:
    def __init__(self, control, image, strength, start, end):
        self.control, self.image, self.strength = control, image, strength
        self.start, self.end = start, end

    def __call__(self, executor, x, timesteps, context, attention_mask=None, ref_latents=None,
                 transformer_options={}, **kwargs):
        sigmas = transformer_options.get('sigmas')
        if sigmas is not None and not self.end <= float(sigmas.max()) <= self.start:
            return executor(x, timesteps, context, attention_mask=attention_mask, ref_latents=ref_latents,
                            transformer_options=transformer_options, **kwargs)
        if ref_latents is not None and len(ref_latents):
            raise ValueError('Krea2-LLLite currently supports image generation without edit/reference tokens')
        if x.shape[1] != 16 or (x.ndim == 5 and x.shape[2] != 1):
            raise ValueError('Krea2-LLLite requires a single-frame, 16-channel Krea2 latent')
        height, width = ((size + 1) // 2 * 16 for size in x.shape[-2:])
        image = comfy.utils.common_upscale(self.image.movedim(-1, 1), width, height, 'bicubic', 'center').clamp(0, 1)
        dtype = torch.float32 if x.device.type == 'cuda' and x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        image = (image.float() * 2 - 1).to(device=x.device, dtype=dtype)
        image = comfy.utils.repeat_to_batch_size(image, x.shape[0])
        with control_autocast(x):
            condition = self.control.model.conditioner(image)
        options = transformer_options.copy()
        options[CONTROL_KEY] = (condition, self.strength)
        return executor(x, timesteps, context, attention_mask=attention_mask, ref_latents=ref_latents,
                        transformer_options=options, **kwargs)


class Krea2LLLiteApply(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='Krea2LLLiteApply', display_name='Apply Krea2-LLLite Tile', category='Krea2-LLLite',
            description='Independent RGB Tile LLLite control for Krea 2 (compatible with krea2_raw and krea2_turbo). '
                        'Strength 0 returns the input model unchanged. No VAE input.',
            inputs=[io.Model.Input('model'), LLLiteType.Input('control', optional=True), io.Image.Input('image', optional=True),
                    io.Float.Input('strength', default=1.0, min=0.0, max=10.0, step=0.01,
                                   tooltip='Control strength (recommended <= 0.80). Try 0.65-0.80 for realistic upscaling, 0.60-0.75 for anime/illustration.'),
                    io.Float.Input('start_percent', default=0.0, min=0.0, max=1.0, step=0.001,
                                   tooltip='Start step percentage (0.0 = from the first denoising step).'),
                    io.Float.Input('end_percent', default=1.0, min=0.0, max=1.0, step=0.001,
                                   tooltip='End step percentage (default 1.0 recommended; optionally lower to 0.70-0.85 for extra-smooth flat anime shading).')],
            outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model, control=None, image=None, strength=1.0, start_percent=0.0, end_percent=1.0):
        if strength == 0 or start_percent >= end_percent:
            return io.NodeOutput(model)
        if control is None or image is None:
            raise ValueError('Connect Krea2-LLLite weights and a reference image to enable control')
        backbone = model.get_model_object('diffusion_model')
        if not isinstance(backbone, comfy.ldm.krea2.model.SingleStreamDiT):
            raise ValueError('Krea2-LLLite requires a Krea2 backbone')
        config = control.model.config
        key = 'diffusion_model.first.weight'
        weights = model.get_key_patches(key)[key]
        shape = comfy.lora.calculate_shape(weights[1:], weights[0][0], key)
        if shape != (config['model_dim'], 64) or len(backbone.blocks) != config['num_blocks']:
            raise ValueError('Krea2-LLLite architecture does not match; remove expanded-input Control-LoRAs')
        if model.get_additional_models_with_key(CONTROL_KEY):
            raise ValueError('Use one Krea2-LLLite apply node per model chain')
        sampling = model.get_model_object('model_sampling')
        result = model.clone()
        patch = Krea2LLLitePatch(control, image[..., :3], strength,
                                float(sampling.percent_to_sigma(start_percent)), float(sampling.percent_to_sigma(end_percent)))
        result.add_wrapper(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, patch)
        for index, block in enumerate(backbone.blocks):
            path = f'diffusion_model.blocks.{index}.attn'
            if path in result.object_patches:
                raise ValueError('Krea2-LLLite cannot replace an attention module already replaced by another node')
            result.add_object_patch(path, Krea2LLLiteAttention(block.attn, control.model.blocks[index]))
        result.set_additional_models(CONTROL_KEY, [control])
        return io.NodeOutput(result)
