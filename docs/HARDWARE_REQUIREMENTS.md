# Minimum Hardware Requirements

## Baseline

- **CPU:** 4-core CPU (8+ core CPU Recommended)
- **RAM:** 8 GB (16+ GB Recommended)
- **VRAM:** 0 GB (4+ GB Recommended)
- **Storage:** 5 GB

## OSB Inpainting Models

Additive costs on top of baseline. VRAM figures are approximate and hardware-dependent.

### SDNQ backend

| Model | VRAM | VRAM (Low VRAM) | RAM | Storage |
| --- | --- | --- | --- | --- |
| FLUX.2 Klein 4B | +5.0 GB | +2.0 GB | +6 GB | +5.1 GB |
| FLUX.2 Klein 9B | +8.0 GB | +3.0 GB | +13 GB | +11.7 GB |
| FLUX.1 Kontext | +9.0 GB | +4.0 GB | +14 GB | +12.6 GB |
| FLUX.3 Image Klein | +5.1 GB | +3.0 GB | TBD | +6.2 GB |
| Qwen-Image 2.1 Turbo | TBD | +4.3 GB | TBD | +10.7 GB |

"Low VRAM" in the table corresponds to On in Low VRAM Mode. For the NVIDIA FLUX Klein presets,
Auto (the default for new configurations) loads the text encoder first, encodes the fixed prompt and
frees it before loading the transformer and VAE. Auto offloads weights to system RAM if they cannot
fit in free VRAM or if GPU-resident fallbacks fail after an out-of-memory error. On uses the 4-bit
model and offloads it to save the most VRAM. Off keeps the weights on the GPU in these presets.
Other SDNQ models and hardware retain their existing offload behavior.
On NVIDIA T4-class GPUs (compute capability below 8.0) the FLUX.2 Klein transformer runs in FP16 (8-bit
4B, 4-bit 9B) with FP32 text encoder and VAE; FLUX.3 Image Klein runs 4-bit in full FP32, because its
activations overflow FP16 and T4 has no BF16, so it is slower. On A10-class and newer GPUs everything
runs in BF16 (VAE in FP32) with the 8-bit models and INT8 matmul when supported. Out-of-memory and NaN
errors retry with a safer setup. LaMa Manga uses FP32 on the selected device.

### sd.cpp backend

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Quant</th>
      <th>VRAM</th>
      <th>RAM</th>
      <th>Storage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="5" valign="middle"><strong>FLUX.2 Klein 4B</strong></td>
      <td>Q8_0</td>
      <td>+7.3 GB</td>
      <td>+5.5 GB</td>
      <td>+4.0 GB</td>
    </tr>
    <tr>
      <td>Q6_K</td>
      <td>+6.5 GB</td>
      <td>+4.7 GB</td>
      <td>+3.2 GB</td>
    </tr>
    <tr>
      <td>Q5_K_M</td>
      <td>+6.2 GB</td>
      <td>+4.4 GB</td>
      <td>+2.9 GB</td>
    </tr>
    <tr>
      <td>Q4_K_M</td>
      <td>+5.7 GB</td>
      <td>+3.9 GB</td>
      <td>+2.4 GB</td>
    </tr>
    <tr>
      <td>Q3_K_M</td>
      <td>+5.3 GB</td>
      <td>+3.5 GB</td>
      <td>+2.0 GB</td>
    </tr>
    <tr>
      <td rowspan="5" valign="middle"><strong>Qwen3-4B</strong><br><small>(Text Encoder)</small></td>
      <td>Q8_0</td>
      <td>-</td>
      <td>+4.0 GB</td>
      <td>+4.0 GB</td>
    </tr>
    <tr>
      <td>Q6_K_XL</td>
      <td>-</td>
      <td>+3.4 GB</td>
      <td>+3.4 GB</td>
    </tr>
    <tr>
      <td>Q5_K_XL</td>
      <td>-</td>
      <td>+2.7 GB</td>
      <td>+2.7 GB</td>
    </tr>
    <tr>
      <td>Q4_K_XL</td>
      <td>-</td>
      <td>+2.4 GB</td>
      <td>+2.4 GB</td>
    </tr>
    <tr>
      <td>Q3_K_XL</td>
      <td>-</td>
      <td>+2.0 GB</td>
      <td>+2.0 GB</td>
    </tr>
  </tbody>
</table>

---

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Quant</th>
      <th>VRAM</th>
      <th>RAM</th>
      <th>Storage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="5" valign="middle"><strong>FLUX.2 Klein 9B</strong></td>
      <td>Q8_0</td>
      <td>+12.6 GB</td>
      <td>+10.8 GB</td>
      <td>+9.3 GB</td>
    </tr>
    <tr>
      <td>Q6_K</td>
      <td>+10.6 GB</td>
      <td>+8.8 GB</td>
      <td>+7.3 GB</td>
    </tr>
    <tr>
      <td>Q5_K_M</td>
      <td>+9.8 GB</td>
      <td>+8.0 GB</td>
      <td>+6.5 GB</td>
    </tr>
    <tr>
      <td>Q4_K_M</td>
      <td>+8.8 GB</td>
      <td>+7.0 GB</td>
      <td>+5.5 GB</td>
    </tr>
    <tr>
      <td>Q3_K_M</td>
      <td>+7.7 GB</td>
      <td>+5.9 GB</td>
      <td>+4.4 GB</td>
    </tr>
    <tr>
      <td rowspan="5" valign="middle"><strong>Qwen3-8B</strong><br><small>(Text Encoder)</small></td>
      <td>Q8_0</td>
      <td>-</td>
      <td>+8.1 GB</td>
      <td>+8.1 GB</td>
    </tr>
    <tr>
      <td>Q6_K_XL</td>
      <td>-</td>
      <td>+7.0 GB</td>
      <td>+7.0 GB</td>
    </tr>
    <tr>
      <td>Q5_K_XL</td>
      <td>-</td>
      <td>+5.5 GB</td>
      <td>+5.5 GB</td>
    </tr>
    <tr>
      <td>Q4_K_XL</td>
      <td>-</td>
      <td>+4.8 GB</td>
      <td>+4.8 GB</td>
    </tr>
    <tr>
      <td>Q3_K_XL</td>
      <td>-</td>
      <td>+4.0 GB</td>
      <td>+4.0 GB</td>
    </tr>
  </tbody>
</table>

---

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Quant</th>
      <th>VRAM</th>
      <th>RAM</th>
      <th>Storage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="5" valign="middle"><strong>FLUX.1 Kontext</strong></td>
      <td>Q8_0</td>
      <td>+15.1 GB</td>
      <td>+13.3 GB</td>
      <td>+11.8 GB</td>
    </tr>
    <tr>
      <td>Q6_K</td>
      <td>+12.5 GB</td>
      <td>+10.7 GB</td>
      <td>+9.2 GB</td>
    </tr>
    <tr>
      <td>Q5_K_M</td>
      <td>+11.1 GB</td>
      <td>+9.3 GB</td>
      <td>+7.8 GB</td>
    </tr>
    <tr>
      <td>Q4_K_M</td>
      <td>+9.8 GB</td>
      <td>+8.0 GB</td>
      <td>+6.5 GB</td>
    </tr>
    <tr>
      <td>Q3_K_M</td>
      <td>+8.3 GB</td>
      <td>+6.5 GB</td>
      <td>+5.0 GB</td>
    </tr>
    <tr>
      <td rowspan="5" valign="middle"><strong>T5</strong><br><small>(Text Encoder)</small></td>
      <td>Q8_0</td>
      <td>-</td>
      <td>+4.7 GB</td>
      <td>+4.7 GB</td>
    </tr>
    <tr>
      <td>Q6_K</td>
      <td>-</td>
      <td>+3.6 GB</td>
      <td>+3.6 GB</td>
    </tr>
    <tr>
      <td>Q5_K_M</td>
      <td>-</td>
      <td>+3.2 GB</td>
      <td>+3.2 GB</td>
    </tr>
    <tr>
      <td>Q4_K_M</td>
      <td>-</td>
      <td>+2.7 GB</td>
      <td>+2.7 GB</td>
    </tr>
    <tr>
      <td>Q3_K_M</td>
      <td>-</td>
      <td>+2.1 GB</td>
      <td>+2.1 GB</td>
    </tr>
  </tbody>
</table>

---

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Quant</th>
      <th>VRAM</th>
      <th>RAM</th>
      <th>Storage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="6" valign="middle"><strong>FLUX.3 Image Klein</strong></td>
      <td>INT8-ConvRot</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+5.4 GB</td>
    </tr>
    <tr>
      <td>Q8_0</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+5.7 GB</td>
    </tr>
    <tr>
      <td>Q6_K</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+4.5 GB</td>
    </tr>
    <tr>
      <td>Q5_K_M</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+3.9 GB</td>
    </tr>
    <tr>
      <td>Q4_K_M</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+3.4 GB</td>
    </tr>
    <tr>
      <td>Q3_K_M</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+2.8 GB</td>
    </tr>
    <tr>
      <td rowspan="6" valign="middle"><strong>Qwen3-VL-4B</strong><br><small>(Text Encoder)</small></td>
      <td>INT8-ConvRot</td>
      <td>-</td>
      <td>+4.9 GB</td>
      <td>+4.9 GB</td>
    </tr>
    <tr>
      <td>Q8_0</td>
      <td>-</td>
      <td>+4.0 GB</td>
      <td>+4.0 GB</td>
    </tr>
    <tr>
      <td>Q6_K_XL</td>
      <td>-</td>
      <td>+3.4 GB</td>
      <td>+3.4 GB</td>
    </tr>
    <tr>
      <td>Q5_K_XL</td>
      <td>-</td>
      <td>+2.7 GB</td>
      <td>+2.7 GB</td>
    </tr>
    <tr>
      <td>Q4_K_XL</td>
      <td>-</td>
      <td>+2.4 GB</td>
      <td>+2.4 GB</td>
    </tr>
    <tr>
      <td>Q3_K_XL</td>
      <td>-</td>
      <td>+2.0 GB</td>
      <td>+2.0 GB</td>
    </tr>
  </tbody>
</table>

---

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Quant</th>
      <th>VRAM</th>
      <th>RAM</th>
      <th>Storage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="1" valign="middle"><strong>Fibo 2.0 Edit Turbo</strong></td>
      <td>INT8-ConvRot</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+7.8 GB</td>
    </tr>
    <tr>
      <td rowspan="6" valign="middle"><strong>Qwen3-VL-4B</strong><br><small>(Text Encoder)</small></td>
      <td>Q8_0</td>
      <td>-</td>
      <td>+4.0 GB</td>
      <td>+4.0 GB</td>
    </tr>
    <tr>
      <td>Q6_K_XL</td>
      <td>-</td>
      <td>+3.4 GB</td>
      <td>+3.4 GB</td>
    </tr>
    <tr>
      <td>Q5_K_XL</td>
      <td>-</td>
      <td>+2.7 GB</td>
      <td>+2.7 GB</td>
    </tr>
    <tr>
      <td>Q4_K_XL</td>
      <td>-</td>
      <td>+2.4 GB</td>
      <td>+2.4 GB</td>
    </tr>
    <tr>
      <td>Q3_K_XL</td>
      <td>-</td>
      <td>+2.0 GB</td>
      <td>+2.0 GB</td>
    </tr>
    <tr>
      <td>Vision (GGUF)</td>
      <td>-</td>
      <td>+0.8 GB</td>
      <td>+0.8 GB</td>
    </tr>
  </tbody>
</table>

---

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Quant</th>
      <th>VRAM</th>
      <th>RAM</th>
      <th>Storage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="6" valign="middle"><strong>Qwen-Image 2.1 Turbo</strong></td>
      <td>INT8-ConvRot</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+6.8 GB</td>
    </tr>
    <tr>
      <td>Q8_0</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+7.1 GB</td>
    </tr>
    <tr>
      <td>Q6_K</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+5.8 GB</td>
    </tr>
    <tr>
      <td>Q5_K_M</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+5.0 GB</td>
    </tr>
    <tr>
      <td>Q4_K_M</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+3.9 GB</td>
    </tr>
    <tr>
      <td>Q3_K_M</td>
      <td>TBD</td>
      <td>TBD</td>
      <td>+3.0 GB</td>
    </tr>
    <tr>
      <td rowspan="7" valign="middle"><strong>Qwen3-VL-8B</strong><br><small>(Text Encoder)</small></td>
      <td>INT8-ConvRot</td>
      <td>-</td>
      <td>+8.7 GB</td>
      <td>+8.7 GB</td>
    </tr>
    <tr>
      <td>Q8_0</td>
      <td>-</td>
      <td>+8.1 GB</td>
      <td>+8.1 GB</td>
    </tr>
    <tr>
      <td>Q6_K_XL</td>
      <td>-</td>
      <td>+7.0 GB</td>
      <td>+7.0 GB</td>
    </tr>
    <tr>
      <td>Q5_K_XL</td>
      <td>-</td>
      <td>+5.5 GB</td>
      <td>+5.5 GB</td>
    </tr>
    <tr>
      <td>Q4_K_XL</td>
      <td>-</td>
      <td>+4.8 GB</td>
      <td>+4.8 GB</td>
    </tr>
    <tr>
      <td>Q3_K_XL</td>
      <td>-</td>
      <td>+4.0 GB</td>
      <td>+4.0 GB</td>
    </tr>
    <tr>
      <td>Vision (GGUF)</td>
      <td>-</td>
      <td>+1.1 GB</td>
      <td>+1.1 GB</td>
    </tr>
  </tbody>
</table>

### Nunchaku backend

| Model | VRAM | RAM | Storage |
| --- | --- | --- | --- |
| FLUX.1 Kontext | +6.0 GB | +11 GB | +9.7 GB |

### LaMa

| Model | VRAM | RAM | Storage |
| --- | --- | --- | --- |
| LaMa Manga | +0.9 GB | TBD | +0.2 GB |

### Text segmentation

| Model | VRAM | RAM | Storage |
| --- | --- | --- | --- |
| Koharu Text SAM-TS-L | +0.9 GB | +0.7 GB | +1.4 GB |
