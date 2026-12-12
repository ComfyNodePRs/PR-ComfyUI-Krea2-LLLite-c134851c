"""RGB LLLite conditioning at Krea2 image-token Q/K/V projection inputs."""

from contextlib import nullcontext

import torch
from torch import nn
from einops import rearrange

import comfy.ldm.krea2.model as krea
import comfy.model_prefetch
from comfy.ldm.anima.lllite import AnimaLLLiteConditioning, AnimaLLLiteModule
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention_masked
from comfy.ldm.flux.math import apply_rope

PREFIX = 'krea2_lllite.'
CONTROL_KEY = 'krea2_lllite'
TARGETS = ('q', 'k', 'v')


class Krea2LLLiteControl(nn.Module):
    def __init__(self, model_dim, num_blocks, rank=64, condition_dim=64,
                 condition_embedding_dim=32, condition_resblocks=3,
                 aspp_dilations=(1, 2, 4, 8), *, operations=nn, device=None, dtype=None):
        super().__init__()
        self.config = dict(model_dim=model_dim, num_blocks=num_blocks, rank=rank,
                           condition_dim=condition_dim, condition_embedding_dim=condition_embedding_dim,
                           condition_resblocks=condition_resblocks, aspp_dilations=list(aspp_dilations))
        self.conditioner = AnimaLLLiteConditioning(3, condition_dim, condition_embedding_dim,
                                                  condition_resblocks, aspp_dilations,
                                                  device=device, dtype=dtype, operations=operations)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({key: AnimaLLLiteModule(model_dim, condition_embedding_dim, rank,
                                                 device=device, dtype=dtype, operations=operations)
                           for key in TARGETS}) for _ in range(num_blocks)
        ])

    def metadata(self):
        return {'format': 'krea2_lllite', 'krea2_lllite.version': '1',
                **{f'krea2_lllite.{key}': ','.join(map(str, value)) if isinstance(value, list) else str(value)
                   for key, value in self.config.items()}}


def config_from_metadata(metadata):
    if not metadata or metadata.get('format') != 'krea2_lllite' or metadata.get('krea2_lllite.version') != '1':
        raise ValueError('Expected Krea2-LLLite weights; MOSS, Anima and Control-LoRA weights are incompatible')
    config = {key: int(metadata[f'krea2_lllite.{key}']) for key in (
        'model_dim', 'num_blocks', 'rank', 'condition_dim', 'condition_embedding_dim', 'condition_resblocks')}
    config['aspp_dilations'] = [int(v) for v in metadata['krea2_lllite.aspp_dilations'].split(',') if v]
    return config


def control_autocast(tensor):
    if tensor.device.type == 'cuda' and tensor.dtype in (torch.float16, torch.bfloat16):
        return torch.autocast('cuda', dtype=tensor.dtype)
    return nullcontext()


def controlled_input(tokens, module, condition, strength, start, end):
    with control_autocast(tokens):
        image = module(tokens[:, start:end], condition, strength)
    return torch.cat((tokens[:, :start], image, tokens[:, end:]), dim=1)


class Krea2LLLiteAttention(krea.Attention):
    """Retain native projection modules and their parameter paths for weight patches."""
    def __init__(self, attention, modules):
        nn.Module.__init__(self)
        for name, child in attention.named_children():
            self.add_module(name, child)
        self.heads, self.kvheads, self.headdim = attention.heads, attention.kvheads, attention.headdim
        self.comfy_attention = attention.comfy_attention
        # The trainer's block or the inference additional-model patcher owns these weights.
        self.lllite = [modules]

    def forward(self, x, freqs=None, mask=None, transformer_options={}):
        data = transformer_options.get(CONTROL_KEY)
        if data is None or data[1] == 0:
            return super().forward(x, freqs, mask, transformer_options)
        condition, strength = data
        start, end = transformer_options['img_slice']
        if end - start != condition.shape[1]:
            raise ValueError('Krea2-LLLite condition does not match the sampled image token grid')
        with comfy.model_prefetch.pause_malloc_graph():
            inputs = [controlled_input(x, self.lllite[0][key], condition, strength, start, end) for key in TARGETS]
            q, k, v = self.wq(inputs[0]), self.wk(inputs[1]), self.wv(inputs[2])
            gate = self.gate(x)
            q = rearrange(q, 'B L (H D) -> B H L D', H=self.heads)
            k = rearrange(k, 'B L (H D) -> B H L D', H=self.kvheads)
            v = rearrange(v, 'B L (H D) -> B H L D', H=self.kvheads)
            q, k = self.qknorm(q, k)
            patches = transformer_options.get('patches', {})
            extra = transformer_options.copy()
            if 'block_index' in transformer_options:
                for patch in patches.get('attn1_patch', []):
                    out = patch(q, k, v, pe=freqs, attn_mask=mask, extra_options=extra)
                    q, k, v = out.get('q', q), out.get('k', k), out.get('v', v)
                    freqs, mask = out.get('pe', freqs), out.get('attn_mask', mask)
            if freqs is not None:
                q, k = apply_rope(q, k, freqs)
            if self.kvheads != self.heads:
                repeats = self.heads // self.kvheads
                k, v = k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)
            out = optimized_attention_masked(AttentionTensorContainer(q), AttentionTensorContainer(k),
                                             AttentionTensorContainer(v), self.heads, mask=mask,
                                             skip_reshape=True, preferred_attention=self.comfy_attention,
                                             transformer_options=transformer_options)
            if 'block_index' in transformer_options:
                for patch in patches.get('attn1_output_patch', []):
                    out = patch(out, extra)
            return self.wo(out * torch.sigmoid(gate))
