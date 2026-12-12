import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import comfy.cli_args
comfy.cli_args.args.cpu = True
import comfy.ldm.krea2.model as krea
import comfy.model_patcher
import comfy.model_sampling
import comfy.model_base
import comfy.supported_models
import comfy.sample
import safetensors.torch

PACKAGE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('krea_lllite_test', PACKAGE/'__init__.py', submodule_search_locations=[str(PACKAGE)])
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)
nodes = sys.modules[spec.name+'.nodes']
architecture = sys.modules[spec.name+'.lllite_model']


def backbone():
    model = krea.SingleStreamDiT(features=64, tdim=16, txtdim=16, heads=2, kvheads=1, multiplier=2,
                                 layers=2, txtlayers=2, txtheads=2, txtkvheads=2, operations=nn,
                                 dtype=torch.float32, device='cpu')
    for parameter in model.parameters():
        nn.init.normal_(parameter, std=.02)
    return model


def fixture():
    base = nn.Module()
    base.diffusion_model = backbone()
    base.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()
    model = comfy.model_patcher.ModelPatcher(base, load_device=torch.device('cpu'), offload_device=torch.device('cpu'))
    control = architecture.Krea2LLLiteControl(64, 2, 4, 16, 8, 1, [1, 2])
    for modules in control.blocks:
        for module in modules.values():
            nn.init.normal_(module.up.weight, std=.02)
            nn.init.zeros_(module.up.bias)
            nn.init.zeros_(module.depth_embed)
    patcher = comfy.model_patcher.ModelPatcher(control, load_device=torch.device('cpu'), offload_device=torch.device('cpu'))
    return model, patcher, torch.rand(1, 64, 96, 3)


def patched_forward(model, x, timestep, context, options=None):
    wrapper = next(iter(model.wrappers['diffusion_model'].values()))[0]
    return wrapper(model.model.diffusion_model, x, timestep, context, transformer_options=options or {})


class NodeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        torch.set_num_threads(1)

    def test_zero_and_empty_interval_need_no_inputs_and_return_original(self):
        model, _, _ = fixture()
        self.assertIs(nodes.Krea2LLLiteApply.execute(model, strength=0).result[0], model)
        self.assertIs(nodes.Krea2LLLiteApply.execute(model, start_percent=.8, end_percent=.2).result[0], model)
        with self.assertRaisesRegex(ValueError, 'Connect'):
            nodes.Krea2LLLiteApply.execute(model)

    def test_patch_clone_native_forward_schedule_and_unpatch(self):
        model, control, image = fixture()
        x, timestep, context = torch.randn(2, 16, 4, 6), torch.full((2,), .5), torch.randn(2, 3, 32)
        baseline = model.model.diffusion_model(x, timestep, context)
        result = nodes.Krea2LLLiteApply.execute(model, control, image, .7, .2, .8).result[0]
        self.assertEqual(model.object_patches, {})
        self.assertEqual(result.get_additional_models_with_key(architecture.CONTROL_KEY), [control])
        self.assertTrue(all(result.object_patches[f'diffusion_model.blocks.{i}.attn'].wq is block.attn.wq
                            for i, block in enumerate(model.model.diffusion_model.blocks)))
        result.patch_model()
        try:
            active = patched_forward(result, x, timestep, context, {'sigmas': torch.tensor([.5])})
            outside = patched_forward(result, x, timestep, context, {'sigmas': torch.tensor([.95])})
            self.assertEqual(active.shape, baseline.shape)
            self.assertTrue(torch.isfinite(active).all())
            self.assertFalse(torch.equal(active, baseline))
            self.assertTrue(torch.equal(outside, baseline))
            five = patched_forward(result, x[:, :, None], timestep, context)
            torch.testing.assert_close(five[:, :, 0], active)
        finally:
            result.unpatch_model()
        self.assertIs(type(model.model.diffusion_model.blocks[0].attn), krea.Attention)
        self.assertTrue(torch.equal(model.model.diffusion_model(x, timestep, context), baseline))

    def test_zero_initialized_control_agrees_with_native_and_keeps_other_attention_patches(self):
        model, control, image = fixture()
        for modules in control.model.blocks:
            for module in modules.values():
                nn.init.zeros_(module.up.weight)
                nn.init.zeros_(module.up.bias)
        x, t, context = torch.randn(1, 16, 5, 7), torch.tensor([.5]), torch.randn(1, 3, 32)
        calls = []
        def attention_patch(q, k, v, **kwargs):
            calls.append(q.shape)
            return {'v': v * .9}
        options = {'patches': {'attn1_patch': [attention_patch]}}
        native = model.model.diffusion_model(x, t, context, transformer_options=options)
        result = nodes.Krea2LLLiteApply.execute(model, control, image).result[0]
        result.patch_model()
        try:
            actual = patched_forward(result, x, t, context, options)
        finally:
            result.unpatch_model()
        self.assertTrue(torch.equal(actual, native))
        self.assertEqual(len(calls), 4)

    def test_loader_roundtrip_and_incompatible_metadata(self):
        _, control, _ = fixture()
        state = {architecture.PREFIX+k: v for k, v in control.model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'adapter_model.safetensors'
            safetensors.torch.save_file(state, path, metadata=control.model.metadata())
            with patch.object(nodes.folder_paths, 'get_full_path_or_raise', return_value=str(path)):
                loaded = nodes.Krea2LLLiteLoader.execute('adapter_model.safetensors').result[0]
            self.assertEqual(loaded.model.config, control.model.config)
            for key, value in control.model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.model.state_dict()[key]))
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            architecture.config_from_metadata({'format': 'moss_lllite'})

    def test_rejects_reference_tokens_multiple_controls_and_wrong_architecture(self):
        model, control, image = fixture()
        result = nodes.Krea2LLLiteApply.execute(model, control, image).result[0]
        with self.assertRaisesRegex(ValueError, 'one Krea2'):
            nodes.Krea2LLLiteApply.execute(result, control, image)
        wrapper = nodes.Krea2LLLitePatch(control, image, 1, 1, 0)
        with self.assertRaisesRegex(ValueError, 'reference tokens'):
            wrapper(None, torch.zeros(1, 16, 4, 6), None, None, ref_latents=[torch.zeros(1)])
        with self.assertRaisesRegex(ValueError, 'single-frame'):
            wrapper(None, torch.zeros(1, 16, 2, 4, 6), None, None)
        wrong = architecture.Krea2LLLiteControl(32, 2, 4, 16, 8)
        control.model = wrong
        with self.assertRaisesRegex(ValueError, 'architecture'):
            nodes.Krea2LLLiteApply.execute(model, control, image)

    def test_controlled_inputs_preserve_text_and_gate_and_scale_only_image_qkv(self):
        _, control, _ = fixture()
        x = torch.randn(1, 10, 64)
        condition = torch.randn(1, 6, 8)
        module = control.model.blocks[0]['q']
        full = architecture.controlled_input(x, module, condition, 1, 3, 9)
        half = architecture.controlled_input(x, module, condition, .5, 3, 9)
        self.assertTrue(torch.equal(full[:, :3], x[:, :3]))
        self.assertTrue(torch.equal(full[:, 9:], x[:, 9:]))
        torch.testing.assert_close(half-x, (full-x)*.5, atol=1e-7, rtol=1e-4)


    def test_native_sampler_runs_with_additional_model_and_preserves_zero_control(self):
        config = comfy.supported_models.Krea2(dict(image_model='krea2', features=64, tdim=16,
            txtdim=16, heads=2, kvheads=1, multiplier=2, layers=2, txtlayers=2,
            txtheads=2, txtkvheads=2, dtype=torch.float32))
        base = comfy.model_base.Krea2(config, device=torch.device('cpu'))
        for parameter in base.parameters():
            nn.init.normal_(parameter, std=.02)
        model = comfy.model_patcher.ModelPatcher(base, load_device=torch.device('cpu'), offload_device=torch.device('cpu'))
        _, control, image = fixture()
        noise = torch.randn(1, 16, 1, 4, 6)
        context = torch.randn(1, 3, 32)
        def sample(m):
            return comfy.sample.sample(m, noise.clone(), 2, 1, 'euler', 'simple',
                [[context, {}]], [[context*0, {}]], torch.zeros_like(noise), disable_pbar=True, seed=41)
        baseline = sample(model)
        active = sample(nodes.Krea2LLLiteApply.execute(model, control, image).result[0])
        self.assertTrue(torch.isfinite(active).all())
        self.assertFalse(torch.equal(active, baseline))
        for modules in control.model.blocks:
            for module in modules.values():
                nn.init.zeros_(module.up.weight)
                nn.init.zeros_(module.up.bias)
        zero = sample(nodes.Krea2LLLiteApply.execute(model, control, image).result[0])
        self.assertTrue(torch.equal(zero, baseline))

    def test_existing_backbone_weight_patches_survive_attention_replacement(self):
        model, control, image = fixture()
        key = 'diffusion_model.blocks.0.attn.wq.weight'
        model.add_patches({key: ('diff', (torch.ones_like(model.model.diffusion_model.blocks[0].attn.wq.weight)*.01,))})
        for modules in control.model.blocks:
            for module in modules.values():
                nn.init.zeros_(module.up.weight)
                nn.init.zeros_(module.up.bias)
        x, t, context = torch.randn(1, 16, 4, 6), torch.tensor([.5]), torch.randn(1, 3, 32)
        model.patch_model()
        expected = model.model.diffusion_model(x, t, context)
        model.unpatch_model()
        result = nodes.Krea2LLLiteApply.execute(model, control, image).result[0]
        result.patch_model()
        try:
            actual = patched_forward(result, x, t, context)
        finally:
            result.unpatch_model()
        self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_bfloat16_encoder_and_attention_are_finite(self):
        model = backbone().to(device='cuda', dtype=torch.bfloat16)
        control = architecture.Krea2LLLiteControl(64, 2, 4, 16, 8, 1, [1, 2], device='cuda', dtype=torch.bfloat16)
        for i, block in enumerate(model.blocks):
            for module in control.blocks[i].values():
                nn.init.normal_(module.up.weight, std=.02)
                nn.init.zeros_(module.up.bias)
                nn.init.zeros_(module.depth_embed)
            block.attn = architecture.Krea2LLLiteAttention(block.attn, control.blocks[i])
        x, t, context = torch.randn(1, 16, 4, 6, device='cuda', dtype=torch.bfloat16), torch.tensor([.5], device='cuda'), torch.randn(1, 3, 32, device='cuda', dtype=torch.bfloat16)
        with architecture.control_autocast(x):
            condition = control.conditioner(torch.rand(1, 3, 32, 48, device='cuda')*2-1)
        result = model(x, t, context, transformer_options={architecture.CONTROL_KEY:(condition, 1.)})
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(result.dtype, torch.bfloat16)


if __name__ == '__main__':
    unittest.main()
