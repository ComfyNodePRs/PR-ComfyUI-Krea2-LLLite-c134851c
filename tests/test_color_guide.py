import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from test_nodes import fixture, package, nodes
import comfy.model_base
import comfy.model_patcher
import comfy.supported_models
import comfy.sample

color = sys.modules[package.__name__+'.color_guide']


class ImageVAE:
    latent_channels, latent_dim, output_channels = 16, 3, 3
    def __init__(self):
        self.encoded_batches = []
        self.decode_calls = 0
    def spacial_compression_encode(self):
        return 8
    def spacial_compression_decode(self):
        return 8
    def vae_encode_crop_pixels(self, image):
        h, w = image.shape[1:3]
        return image[:, (h%8)//2:(h%8)//2+h//8*8, (w%8)//2:(w%8)//2+w//8*8]
    def encode(self, image):
        self.encoded_batches.append(image.shape[0])
        if image.shape[0] != 1:
            raise ValueError('Batched reference images would be interpreted as video frames')
        latent = F.avg_pool2d(image.movedim(-1, 1), 8)
        return F.pad(latent, (0, 0, 0, 0, 0, 13)).unsqueeze(2)
    def decode(self, latent):
        self.decode_calls += 1
        if latent.ndim != 5 or latent.shape[2] != 1:
            raise ValueError('Expected a single-frame Wan-family latent')
        return F.interpolate(latent[:, :3, 0], scale_factor=8, mode='nearest').movedim(1, -1)[:, None]


class ColorGuideTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(49)
        torch.set_num_threads(1)

    def test_zero_returns_exact_input_without_images_vae_or_backbone_access(self):
        model = object()
        self.assertIs(color.Krea2ColorGuideApply.execute(model).result[0], model)
        guide = color.Krea2ColorGuide(None, torch.zeros(1, 16, 16, 3), 0, 8, 2)
        samples = torch.randn(1, 16, 2, 2)
        self.assertIs(guide.correct(samples), samples)

    def test_color_feedback_improves_palette_without_overwriting_other_latent_channels(self):
        vae = ImageVAE()
        image = torch.full((1, 64, 96, 3), .5)
        samples = torch.full((2, 16, 8, 12), .2)
        samples[:, 3:] = torch.randn_like(samples[:, 3:])
        checker = ((torch.arange(8)[:, None]+torch.arange(12)[None, :])%2)*.02
        samples[:, :3] += checker
        guide = color.Krea2ColorGuide(vae, image, 1, 2, 2)
        result = guide.correct(samples)
        self.assertLess(float((result[:, :3]-.51).abs().mean()), .03)
        self.assertTrue(torch.equal(result[:, 3:], samples[:, 3:]))
        torch.testing.assert_close(result[:, :3, 0, 1]-result[:, :3, 0, 0], torch.full((2, 3), .02), atol=1e-6, rtol=0)
        self.assertEqual(vae.encoded_batches, [1]*6)
        self.assertEqual(vae.decode_calls, 9)
        weak = color.Krea2ColorGuide(ImageVAE(), image, .5, 2, 2).correct(samples)
        self.assertLess(float(weak[:, :3].mean()), float(result[:, :3].mean()))
        self.assertGreater(float(weak[:, :3].mean()), float(samples[:, :3].mean()))

    def test_five_dimensional_single_frame_and_dtype_are_preserved(self):
        samples = torch.full((1, 16, 1, 8, 8), .2, dtype=torch.float16)
        result = color.Krea2ColorGuide(ImageVAE(), torch.full((1, 64, 64, 3), .5), 1, 4, 2).correct(samples)
        self.assertEqual(result.shape, samples.shape)
        self.assertEqual(result.dtype, samples.dtype)
        self.assertEqual(result.device, samples.device)
        self.assertGreater(float(result[:, :3].mean()), .4)

    def test_per_image_calibration_is_independent_and_reference_is_cloned(self):
        model, _, _ = fixture()
        vae = ImageVAE()
        image = torch.stack((torch.full((64, 64, 3), .3), torch.full((64, 64, 3), .7)))
        result = color.Krea2ColorGuideApply.execute(model, image, vae, 1, 4).result[0]
        self.assertEqual(vae.encoded_batches, [])
        image.fill_(1)
        guide, = result.get_all_wrappers(color.comfy.patcher_extension.WrappersMP.OUTER_SAMPLE)
        corrected = guide.correct(torch.full((2, 16, 8, 8), .2))
        self.assertLess(abs(float(corrected[0, :3].mean())-.3), .03)
        self.assertLess(abs(float(corrected[1, :3].mean())-.7), .03)
        self.assertEqual(vae.encoded_batches, [1]*12)

    def test_non_aligned_reference_is_cropped_and_resized_to_current_sampler_canvas(self):
        model, _, _ = fixture()
        vae = ImageVAE()
        image = torch.full((1, 65, 101, 3), .6)
        result = color.Krea2ColorGuideApply.execute(model, image, vae, 1, 32).result[0]
        guide, = result.get_all_wrappers(color.comfy.patcher_extension.WrappersMP.OUTER_SAMPLE)
        self.assertEqual(guide.image.shape, (1, 64, 96, 3))
        for shape in ((1, 16, 8, 12), (1, 16, 16, 24)):
            corrected = guide.correct(torch.full(shape, .2))
            self.assertEqual(corrected.shape, shape)
            self.assertLess(abs(float(corrected[:, :3].mean())-.6), .03)

    def test_model_clone_keeps_existing_hooks_and_wrapper_calls_sampler_once(self):
        model, _, _ = fixture()
        previous = lambda args: args['denoised']
        model.set_model_sampler_post_cfg_function(previous)
        vae = ImageVAE()
        result = color.Krea2ColorGuideApply.execute(model, torch.full((1, 64, 64, 3), .5), vae, 1).result[0]
        kind = color.comfy.patcher_extension.WrappersMP.OUTER_SAMPLE
        self.assertIsNot(result, model)
        self.assertEqual(model.get_all_wrappers(kind), [])
        self.assertEqual(result.model_options['sampler_post_cfg_function'], [previous])
        wrapper, = result.get_all_wrappers(kind)
        calls = []
        def sample(*args, **kwargs):
            calls.append((args, kwargs))
            return torch.full((1, 16, 8, 8), .2)
        actual = wrapper(sample, 3, seed=7)
        self.assertEqual(calls, [((3,), {'seed':7})])
        self.assertTrue(torch.isfinite(actual).all())

    def test_bad_shapes_wrong_vae_and_interruption_fail_before_work(self):
        model, _, _ = fixture()
        with self.assertRaisesRegex(ValueError, 'Connect a reference'):
            color.Krea2ColorGuideApply.execute(model, strength=1)
        vae = ImageVAE()
        vae.latent_channels = 128
        with self.assertRaisesRegex(ValueError, '16-channel'):
            color.Krea2ColorGuideApply.execute(model, torch.zeros(1, 64, 64, 3), vae, 1)
        for params in ({'strength':2}, {'strength':.5,'iterations':4}, {'strength':.5,'grid_size':0}):
            with self.assertRaises(ValueError):
                color.Krea2ColorGuideApply.execute(model, **params)
        guide = color.Krea2ColorGuide(ImageVAE(), torch.full((2, 64, 64, 3), .5), 1, 4, 2)
        for samples in (torch.zeros(1, 128, 4, 4), torch.zeros(1, 16, 2, 4, 4)):
            with self.assertRaisesRegex(ValueError, 'single-frame'):
                guide.correct(samples)
        with self.assertRaisesRegex(ValueError, 'per output image'):
            guide.correct(torch.zeros(3, 16, 8, 8))
        guide = color.Krea2ColorGuide(ImageVAE(), torch.full((1, 64, 64, 3), .5), 1, 4, 2)
        with patch.object(color.comfy.model_management, 'throw_exception_if_processing_interrupted', side_effect=RuntimeError('cancelled')):
            with self.assertRaisesRegex(RuntimeError, 'cancelled'):
                guide.correct(torch.zeros(1, 16, 8, 8))
        self.assertEqual(guide.vae.encoded_batches, [])

    def test_singular_color_response_stays_finite_and_keeps_original_latent(self):
        class ConstantVAE(ImageVAE):
            def decode(self, samples):
                return super().decode(samples)*0+.2
        samples = torch.randn(1, 16, 8, 8)
        result = color.Krea2ColorGuide(ConstantVAE(), torch.full((1, 64, 64, 3), .8), 1, 4, 2).correct(samples)
        self.assertTrue(torch.equal(result, samples))
        self.assertTrue(torch.isfinite(result).all())

    def test_native_sampler_with_lllite_and_color_feedback(self):
        config = comfy.supported_models.Krea2(dict(image_model='krea2',features=64,tdim=16,
            txtdim=16,heads=2,kvheads=1,multiplier=2,layers=2,txtlayers=2,
            txtheads=2,txtkvheads=2,dtype=torch.float32))
        base = comfy.model_base.Krea2(config, device=torch.device('cpu'))
        for parameter in base.parameters():
            nn.init.normal_(parameter, std=.02)
        model = comfy.model_patcher.ModelPatcher(base, load_device=torch.device('cpu'), offload_device=torch.device('cpu'))
        _, control, image = fixture()
        controlled = nodes.Krea2LLLiteApply.execute(model, control, image).result[0]
        context, noise = torch.randn(1, 3, 32), torch.randn(1, 16, 1, 4, 6)
        def sample(m):
            return comfy.sample.sample(m, noise.clone(), 2, 1, 'euler', 'simple', [[context,{}]],
                [[context*0,{}]], torch.zeros_like(noise), disable_pbar=True, seed=49)
        baseline = sample(controlled)
        vae = ImageVAE()
        reference = vae.decode(baseline if baseline.ndim == 5 else baseline.unsqueeze(2))[:, 0].clamp(0, 1)*.7+.15
        output = sample(color.Krea2ColorGuideApply.execute(controlled, reference, vae, 1, 2, 2).result[0])
        self.assertEqual(output.shape, baseline.shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertFalse(torch.equal(output, baseline))
        self.assertGreaterEqual(vae.decode_calls, 10)
        self.assertIs(color.Krea2ColorGuideApply.execute(controlled).result[0], controlled)


if __name__ == '__main__':
    unittest.main()
