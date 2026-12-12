# ComfyUI-Krea2-LLLite

Independent RGB **Tile ControlNet (LLLite)** inference nodes for **Krea 2** in ComfyUI, compatible with both **`krea2_raw`** and **`krea2_turbo`**.

Adapts the MOSS-LLLite / Anima LLLite independent RGB control design to Krea 2 (`SingleStreamDiT`). Control is injected directly on image-token inputs to Q/K/V projections while keeping text projections, attention gates, grouped KV heads, normalization, RoPE, and your existing LoRAs intact. Setting `strength = 0` bypasses the controller completely with zero overhead.

> 📦 **Download Model Weights (`krea2-tile-lllite-r64-v1`):** [Civitai — Krea2 Tile Control v1.0](https://civitai.com/models/3081741/krea2-tile-control?modelVersionId=3514236) *(Early Access to help cover GPU training costs; will be mirrored free on Hugging Face right after)*
>
> ☕ **Support GPU costs & open-source development:** [https://ko-fi.com/xabsurd](https://ko-fi.com/xabsurd)

---

## Installation

Requires a recent ComfyUI build with native Krea 2, Anima LLLite, and the V3 node API. **Zero extra Python dependencies.**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Xabsurd/ComfyUI-Krea2-LLLite.git
```

Restart ComfyUI and refresh your browser.

---

## Quick Start

1. Download **`krea2-tile-lllite-r64-v1.safetensors`** from [Civitai](https://civitai.com/models/3081741/krea2-tile-control?modelVersionId=3514236) and place it in:
   ```text
   ComfyUI/models/model_patches/
   ```
2. Add **Load Krea2-LLLite** and **Apply Krea2-LLLite Tile** (under category `Krea2-LLLite`).
3. Connect your Krea 2 `MODEL` (from `UNETLoader` or after `LoraLoaderModelOnly`), the loaded controller, and the reference `IMAGE` into **Apply Krea2-LLLite Tile**, then connect its `MODEL` output to `KSampler`.
4. Keep your normal Krea 2 text encoder (`qwen3vl_4b_bf16`) and `qwen_image_vae`. The controller encodes RGB directly and requires no VAE input.

---

## Recommended Settings

- **`strength`**: **Recommended `<= 0.80`** (`0.60 - 0.80`) regardless of backbone (`krea2_turbo` or `krea2_raw`).
- **`start_percent` - `end_percent`**: **`0.0 - 1.0`**.
- **Optional Color Guide node**: Includes **Apply Krea2 Color Guide**, an experimental Qwen-Image VAE feedback node for reducing color drift without retraining (off by default at `strength = 0.0`).
- **Scope**: Single-image generation and img2img/tiled upscaling. Edit/reference-latent tokens, multi-frame video, and expanded-input Control-LoRAs are not supported by this node. Only one `Krea2-LLLite` controller per model chain is supported.

---

## Running Tests

From your ComfyUI root directory:

```bash
python -m unittest discover -s custom_nodes/ComfyUI-Krea2-LLLite/tests -v
```

## License

GNU General Public License v3.0 (see `LICENSE` and `NOTICE`). Model weights are distributed under separate terms.
