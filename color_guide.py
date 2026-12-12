"""Final-latent color feedback through Krea2's Qwen-Image VAE."""

import torch
import torch.nn.functional as F

import comfy.ldm.krea2.model
import comfy.model_management
import comfy.patcher_extension
import comfy.utils
from comfy_api.latest import io


def calibrate_color_directions(vae, image):
    pixels = F.interpolate(image.movedim(-1, 1).float(), size=(256, 256), mode='area').movedim(1, -1)
    axes = []
    for direction in ((.1, -.1 * .2126 / .7152, 0.), (0., -.1 * .0722 / .7152, .1), (.1, .1, .1)):
        shift = pixels.new_tensor(direction)
        deltas = []
        # Wan-family encoders can interpret an IMAGE batch as video frames.
        # Encode each reference independently, always as a single-frame image.
        for reference in pixels.split(1):
            comfy.model_management.throw_exception_if_processing_interrupted()
            plus = vae.encode((reference + shift).clamp(0, 1)).float().cpu()
            minus = vae.encode((reference - shift).clamp(0, 1)).float().cpu()
            deltas.append((plus - minus).flatten(2).mean(-1))
        axes.append(torch.cat(deltas, dim=0))
    directions = torch.stack(axes, dim=-1)
    return directions / directions.norm(dim=-2, keepdim=True).clamp_min(1e-6)


class Krea2ColorGuide:
    def __init__(self, vae, image, strength, grid_size, iterations):
        self.vae = vae
        self.image = image.float().cpu().clone()
        self.strength, self.grid_size, self.iterations = strength, grid_size, iterations

    def move(self, latent, coefficients, directions):
        delta = torch.einsum('bkhw,bck->bchw', coefficients, directions)
        return latent + F.interpolate(delta, size=latent.shape[-2:], mode='bilinear', align_corners=False)

    def decode_colors(self, latent, grid):
        comfy.model_management.throw_exception_if_processing_interrupted()
        image = self.vae.decode(latent.unsqueeze(2)).float().cpu().clamp(0, 1)
        if image.ndim == 5:
            image = image[:, 0]
        return F.adaptive_avg_pool2d(image.movedim(-1, 1), grid)

    def correct(self, samples):
        if self.strength == 0:
            return samples
        if samples.ndim not in (4, 5) or samples.shape[1] != 16 or (samples.ndim == 5 and samples.shape[2] != 1):
            raise ValueError('Krea2 Color Guide requires a single-frame, 16-channel Krea2 latent')
        if self.image.shape[0] not in (1, samples.shape[0]):
            raise ValueError('Krea2 Color Guide needs one reference image or one per output image')
        latent = (samples[:, :, 0] if samples.ndim == 5 else samples).float().cpu()
        grid = tuple(min(self.grid_size, size) for size in latent.shape[-2:])
        image = comfy.utils.common_upscale(self.image.movedim(-1, 1), latent.shape[-1] * 8,
                                          latent.shape[-2] * 8, 'bicubic', 'center').clamp(0, 1).movedim(1, -1)
        target = F.adaptive_avg_pool2d(image.movedim(-1, 1), grid)
        # Calibrate after sampling, so the backbone has already been cleaned up.
        directions = calibrate_color_directions(self.vae, image)
        current = self.decode_colors(latent, grid)
        target = torch.lerp(current, target, self.strength)
        identity = torch.eye(3)
        for _ in range(self.iterations):
            derivatives = []
            for index in range(3):
                coefficients = latent.new_zeros((samples.shape[0], 3, *grid))
                coefficients[:, index] = .5
                colors = self.decode_colors(self.move(latent, coefficients, directions), grid)
                derivatives.append((colors - current) / .5)
            jacobian = torch.stack(derivatives, dim=-1).movedim(1, -2)
            error = (target - current).movedim(1, -1)[..., None]
            normal = jacobian.transpose(-1, -2) @ jacobian
            ridge = normal.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * .02 + 1e-6
            coefficients = torch.linalg.solve(normal + identity * ridge, jacobian.transpose(-1, -2) @ error).squeeze(-1)
            coefficients *= 2 / coefficients.norm(dim=-1, keepdim=True).clamp_min(2)
            latent = self.move(latent, coefficients.movedim(-1, 1) * .8, directions)
            current = self.decode_colors(latent, grid)
        if samples.ndim == 5:
            latent = latent.unsqueeze(2)
        return latent.to(device=samples.device, dtype=samples.dtype)

    def __call__(self, executor, *args, **kwargs):
        return self.correct(executor(*args, **kwargs))


class Krea2ColorGuideApply(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='Krea2ColorGuideApply', display_name='Apply Krea2 Color Guide', category='Krea2-LLLite',
            description='Experimental final-latent color correction using actual Qwen-Image VAE feedback. '
                        'No retraining or LLLite weights required. Independent of LLLite strength. '
                        'Adds multiple full VAE decodes; brightness, local contrast and perceived sharpness can change.',
            inputs=[io.Model.Input('model'), io.Image.Input('image', optional=True), io.Vae.Input('vae', optional=True),
                    io.Float.Input('strength', default=0.0, min=0.0, max=1.0, step=0.05,
                                   tooltip='Color correction amount, independent of LLLite. 0 disables it; try 0.8 if 1 looks softer.'),
                    io.Int.Input('grid_size', default=8, min=1, max=32, step=1, advanced=True,
                                 tooltip='Spatial color measurement grid, not image tiles. Try 16 for local color shifts.'),
                    io.Int.Input('iterations', default=2, min=1, max=3, step=1, advanced=True,
                                 tooltip='Feedback rounds. Start with 2; more rounds add full VAE decodes.')],
            outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model, image=None, vae=None, strength=0.0, grid_size=8, iterations=2):
        if strength == 0:
            return io.NodeOutput(model)
        if not 0 < strength <= 1 or not 1 <= grid_size <= 32 or not 1 <= iterations <= 3:
            raise ValueError('Krea2 Color Guide needs strength in (0, 1], grid size 1-32 and 1-3 iterations')
        if not isinstance(model.get_model_object('diffusion_model'), comfy.ldm.krea2.model.SingleStreamDiT):
            raise ValueError('Krea2 Color Guide requires a Krea2 backbone')
        if image is None or vae is None:
            raise ValueError('Connect a reference image and the Qwen-Image VAE to enable Krea2 Color Guide')
        if (vae.latent_channels != 16 or vae.latent_dim != 3 or vae.output_channels != 3
                or vae.spacial_compression_encode() != 8 or vae.spacial_compression_decode() != 8):
            raise ValueError('Krea2 Color Guide requires the 16-channel Qwen-Image/Wan2.1 VAE with 8x spatial compression')
        if image.ndim != 4 or image.shape[-1] < 3 or min(image.shape[1:3]) < 8 or image.shape[0] == 0:
            raise ValueError('Krea2 Color Guide needs an RGB reference image at least 8 pixels wide and high')
        # Match VAE Encode's center crop for sizes that are not multiples of eight.
        image = vae.vae_encode_crop_pixels(image[..., :3])
        result = model.clone()
        result.add_wrapper(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
                           Krea2ColorGuide(vae, image, strength, grid_size, iterations))
        return io.NodeOutput(result)
