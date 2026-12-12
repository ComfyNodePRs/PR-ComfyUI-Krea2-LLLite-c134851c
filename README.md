# ComfyUI-Krea2-LLLite

Independent RGB **Tile ControlNet (LLLite)** inference nodes for **Krea 2** in ComfyUI, compatible with both **`krea2_raw_bf16`** and **`krea2_turbo_bf16`**.

Adapts the MOSS-LLLite / Anima LLLite independent RGB control design to Krea 2 (`SingleStreamDiT`). Control is injected directly on image-token inputs to Q/K/V projections while keeping text projections, attention gates, grouped KV heads, normalization, RoPE, and your existing LoRAs intact. Setting `strength = 0` bypasses the controller completely with zero overhead.

> **Training code:** [Xabsurd/diffusion-pipe-pioneer](https://github.com/Xabsurd/diffusion-pipe-pioneer) (`krea2-tile-lllite` branch)  
> **Support GPU costs & open-source development:** [https://ko-fi.com/xabsurd](https://ko-fi.com/xabsurd)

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

1. Place a trained `krea2_lllite` `.safetensors` checkpoint (e.g., `krea2-tile-lllite-r64-v1.safetensors`) in:
   ```text
   ComfyUI/models/model_patches/
   ```
2. Add **Load Krea2-LLLite** and **Apply Krea2-LLLite Tile** (under category `Krea2-LLLite`).
3. Connect your Krea 2 `MODEL` (from `UNETLoader` or after `LoraLoaderModelOnly`), the loaded controller, and the reference `IMAGE` into **Apply Krea2-LLLite Tile**, then connect its `MODEL` output to `KSampler`.
4. Keep your normal Krea 2 text encoder (`qwen3vl_4b_bf16`) and `qwen_image_vae`. The controller encodes RGB directly and requires no VAE input.

---

## Recommended Settings

> Keep **`strength ≤ 0.80`** (`0.60 – 0.80`) with **`end_percent = 1.0`** for the cleanest balance of structure locking and sharp details.

| Scenario | Backbone | `strength` | `start_percent` – `end_percent` | Steps / CFG |
| :--- | :--- | :---: | :---: | :--- |
| **Realistic / Photo Upscale & Cleanup** | `krea2_turbo_bf16` | `0.65 – 0.80` | `0.0 – 1.0` | `8 – 12`, `cfg = 1.0` |
| **Realistic / Maximum Fidelity** | `krea2_raw_bf16` | `0.70 – 0.80` | `0.0 – 1.0` | `20 – 28` |
| **Anime / Cel-Shaded / Smooth Illustration** | `krea2_turbo_bf16` | `0.60 – 0.75` | `0.0 – 1.0` *(optional `0.70–0.85`)* | `10 – 12`, `cfg = 1.0` |

### Notes
- **Smooth anime / cel-shaded art**: Setting `end_percent` to `0.65 – 0.75` (with `10–12` steps on Turbo) locks layout and lineart cleanly while letting the final steps render smooth skin/shading.
- **Stacking with LoRAs on Turbo**: Raw-trained style/character LoRAs typically work cleanest around `0.70 – 0.80` strength on `krea2_turbo`; chain **Apply Krea2-LLLite Tile** after your LoRA loader.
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
