# Heterogeneous SoC Benchmarks — Apple M4 Pro 64 GB (`ENG-603`)

**Hardware & OS:** `Mac16,11` — Apple M4 Pro, 64 GB unified memory (`68,719,476,736` bytes), `arm64`, macOS `27.3`.
**Host Honesty Note:** This machine is an **Apple M4 Pro with 64 GB unified memory**. It has **no M5/M6 per-GPU-core Neural Accelerators** and is **not a physical 16 GB MacBook Air**. All measurements below are empirical M4 Pro 64 GB observations from `gb3-m4pro-ane08b.json` (never extrapolated to M5 or physical 16 GB Air hardware).

**Primary Receipt:** `/Volumes/S1/yooz/benchmarks/v07-product-ane/ENG-603/gb3-m4pro-ane08b.json`
**Supporting Receipts:**
- `/Volumes/S1/yooz/benchmarks/v07-product-ane/ENG-603/llm-m4pro-profile.json`
- `/Volumes/S1/yooz/benchmarks/v07-product-ane/ENG-603/qwen3asr-m4pro-profile.json`

---

## 1. `Qwen3ASRPipeline.buildInputEmbeds` Contiguous Splicing & `Qwen3-ASR-1.7B-8bit` Metal Profile

### 1.1 `buildInputEmbeds` / `spliceAudioEmbeddings` Micro-Benchmark (`Device(gpu, 0)`, `bfloat16`, `hiddenDim = 2048`)

Replaced the per-token `for i in 0..<seqLen` `MLX.stacked(rows, axis: 0)` loop in [Qwen3ASRPipeline.swift](../YoozEngine/STT/Models/Qwen3ASR/Qwen3ASRPipeline.swift) with contiguous segment concatenation (`MLX.concatenated([prefixEmbeds, audioCast, suffixEmbeds], axis: 0)` for the standard single `<|audio_pad|>` span, and general contiguous-run concatenation for multi-span / leading / trailing / partial-pad cases).

- **Parity:** `bitIdentical = true` across all 11 span topologies × 4 dtype pairs (`bf16`/`f32`) in `Qwen3ASRBuildInputEmbedsTests` (`swift test`) and across all `hiddenDim = 2048` `bfloat16` Metal micro-benchmark shapes.
- **Warm Latency (25 iterations after 5 warm-ups, evaluated on `Device(gpu, 0)`):**

| Clip / Shape | `seqLen` | Audio Tokens | Legacy `MLX.stacked` P50 / P95 (ms) | Contiguous `MLX.concatenated` P50 / P95 (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `2s_26_audio_tokens` | 50 | 26 | `1.875` / `2.027` | `0.558` / `0.638` | **3.36×** |
| `5s_65_audio_tokens` | 89 | 65 | `2.608` / `3.039` | `0.235` / `0.288` | **11.11×** |
| `15s_195_audio_tokens` | 219 | 195 | `6.585` / `6.933` | `0.267` / `0.350` | **24.69×** |

### 1.2 End-to-End `Qwen3-ASR-1.7B-8bit` on M4 Pro 64 GB (`Device(gpu, 0)`)

- **Cold Pipeline Load:** `2.641 s` (`RSS`: `77.23 MB` before load -> `2531.22 MB` after load; peak `RSS`: `2593.16 MB`).
- **Warm Transcription (5 trials per duration after 1s warm-up on `test_001.wav`, `English`, `maxNewTokens = 256`):**

| Clip Duration | Audio Tokens | Generated Tokens | Latency P50 (ms) | Latency P95 (ms) | RTFx (P50) | Peak Metal Memory (MB) | Process RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2.0 s` | 26 | 2 | `117.06` | `118.04` | **17.09×** | `2741.53` | `2571.33` |
| `5.0 s` | 65 | 9 | `275.20` | `282.88` | **18.17×** | `3172.35` | `2582.41` |
| `15.0 s` | 195 | 23 | `665.61` | `671.97` | **22.54×** | `3441.06` | `2593.16` |

---

## 2. TouchUp LLM MLX Metal Profiling (`Yooz-Light-v3-Qwen3.5-0.8B` & `Yooz-Quality-v3-Qwen3.5-4B`)

Measured on `Device(gpu, 0)` across `GenerateParameters.prefillStepSize` ∈ `{256, 512, 1024}` (the full 18-row sweep is captured in `llm-m4pro-profile.json` and embedded into `gb3-m4pro-ane08b.json`; the checked-in [M4ProMetalProfileTests.swift](../Tests/LLMModuleTests/M4ProMetalProfileTests.swift) is a simplified smoke profile that runs at the default `prefillStepSize = 512` and writes `llm-m4pro-live-summary.json`) on three scenarios:
- `short_cold`: 10 TouchUp utterances, cold full prompt (`340` tokens Light / `269` tokens Quality).
- `short_hot_kv`: 10 TouchUp utterances, prewarmed prefix KV snapshot (`ENG-602`, `20` user tokens).
- `long_cold_multichunk`: 5 multi-chunk long dictation runs (`777` tokens Light / `706` tokens Quality) exercising prefill chunk boundaries.

### 2.1 `yooz-light-v3` (`Yooz-Light-v3-Qwen3.5-0.8B`, 6-bit affine)

| Scenario | `prefillStepSize` | Prompt / Gen Tokens | Prefill (tok/s) | Decode (tok/s) | TTFT P50 / P95 (ms) | Total P50 / P95 (ms) | Peak Metal (MB) | RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_cold` | 256 | 340 / 16 | `2926.16` | `58.18` | `116.02` / `186.39` | `413.91` / `462.07` | `927.35` | `835.30` |
| `short_cold` | **512** | 340 / 16 | `2690.34` | `58.97` | `126.56` / `138.97` | `412.79` / `447.91` | `1214.17` | `837.09` |
| `short_cold` | 1024 | 340 / 16 | `2729.44` | `61.08` | `124.48` / `139.12` | `403.45` / `450.82` | `1217.36` | `837.14` |
| `short_hot_kv` | 256 | 20 / 16 | `496.94` | `56.36` | `39.34` / `49.84` | `339.64` / `373.85` | `674.14` | `835.88` |
| `short_hot_kv` | **512** | 20 / 16 | `390.68` | `54.46` | `52.40` / `57.24` | `348.39` / `405.97` | `673.94` | `837.13` |
| `short_hot_kv` | 1024 | 20 / 16 | `472.85` | `53.92` | `46.03` / `52.98` | `354.88` / `414.46` | `673.92` | `837.16` |
| `long_cold_multichunk` | 256 | 777 / 841 | `3316.06` | `50.16` | `234.52` / `278.33` | `17004.38` / `17084.52` | `944.29` | `836.63` |
| `long_cold_multichunk` | **512** | 777 / 841 | `3177.56` | `55.10` | `244.69` / `268.71` | `15536.14` / `15626.09` | `1248.74` | `837.02` |
| `long_cold_multichunk` | 1024 | 777 / 841 | `2617.52` | `59.23` | `297.05` / `330.83` | `14499.08` / `15915.28` | `1950.09` | `837.31` |

### 2.2 `yooz-quality-v3` (`Yooz-Quality-v3-Qwen3.5-4B`)

| Scenario | `prefillStepSize` | Prompt / Gen Tokens | Prefill (tok/s) | Decode (tok/s) | TTFT P50 / P95 (ms) | Total P50 / P95 (ms) | Peak Metal (MB) | RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_cold` | 256 | 269 / 16 | `622.62` | `38.50` | `433.03` / `443.17` | `856.68` / `923.68` | `3907.87` | `3507.05` |
| `short_cold` | **512** | 269 / 16 | `508.87` | `42.88` | `529.33` / `546.34` | `915.46` / `948.92` | `4062.09` | `3507.11` |
| `short_cold` | 1024 | 269 / 16 | `500.00` | `46.82` | `538.43` / `563.57` | `901.04` / `978.82` | `4061.95` | `3507.11` |
| `short_hot_kv` | 256 | 20 / 16 | `231.77` | `36.66` | `84.88` / `94.21` | `537.00` / `610.95` | `3453.88` | `3507.20` |
| `short_hot_kv` | **512** | 20 / 16 | `242.95` | `39.81` | `81.33` / `84.22` | `506.58` / `565.33` | `3451.62` | `3507.16` |
| `short_hot_kv` | 1024 | 20 / 16 | `257.30` | `40.64` | `78.62` / `80.40` | `499.41` / `516.03` | `3451.62` | `3507.19` |
| `long_cold_multichunk` | 256 | 706 / 35 | `629.53` | `42.68` | `1121.65` / `1164.55` | `1986.15` / `2014.06` | `3922.36` | `3507.19` |
| `long_cold_multichunk` | **512** | 706 / 35 | `568.74` | `41.61` | `1241.51` / `1258.77` | `2105.33` / `2198.28` | `4215.93` | `3507.11` |
| `long_cold_multichunk` | 1024 | 706 / 35 | `532.07` | `47.57` | `1327.05` / `1346.32` | `2070.27` / `2097.17` | `4613.00` | `3507.13` |

### 2.3 `GenerateParameters.prefillStepSize` Decision

- **Decision:** Keep `GenerateParameters.prefillStepSize` at the existing default **`512`** (`MLXLLMBackend.swift` left untouched).
- **Rationale:** On the primary production `short_hot_kv` path (`20` user tokens), prompts are smaller than `256` tokens so all three step sizes prefill in a single chunk, and latency differences across `{256, 512, 1024}` reflect a balanced noise/trade-off (`256` was slightly faster on `yooz-light-v3 short_hot_kv` `339.64 vs 348.39 ms` and `yooz-quality-v3 long_cold_multichunk` `1986.15 vs 2105.33 ms`, whereas `512` was faster on `yooz-quality-v3 short_hot_kv` `506.58 vs 537.00 ms` and `yooz-light-v3 long_cold_multichunk` `15536.14 vs 17004.38 ms`). While `256` reduces cold multi-chunk peak Metal memory by `~287–304 MB` (`Light 0.8B`) and `~154–294 MB` (`Quality 4B`), keeping `512` avoids churning a global default for marginal run-to-run noise and trades nothing meaningful on M4 Pro 64 GB.

---

## 3. `<= 1h` Qwen3.5-0.8B Core ML `MLState` Desk & Minimal Op-Lowering Check

**Script:** [scripts/spike_ane_light_08b.py](../scripts/spike_ane_light_08b.py) (`coremltools==9.0`, `torch==2.7.0`, `safetensors==0.8.0`, Python `3.12.16`, runtime `2.463 s`, strictly within the `3600 s` cap with zero custom MIL surgery loops).

### 3.1 `Yooz-Light-v3-Qwen3.5-0.8B` Architecture & Weight Inspection

- **Architecture:** `Qwen3_5ForCausalLM` (`model_type: qwen3_5`), `24` layers, `hidden_size = 1024`, `intermediate_size = 3584`, `vocab_size = 248,320`, `752,392,448` parameters (`611,911,296` bytes / `583.56 MiB`).
- **Hybrid Layer Split (`full_attention_interval = 4`):**
  - **`18 / 24` (`75.0%`) `linear_attention` (`GatedDeltaNet`):** `conv_kernel = 4`, `16` key heads (`head_dim = 128`), `16` value heads (`head_dim = 128`), `mamba_ssm_dtype = "float32"`. Per-layer `fp32` state is `1.094 MB` (`19.688 MB` total across 18 layers), incompatible with standard static-KV `MLState` attention buffers.
  - **`6 / 24` (`25.0%`) `full_attention`:** `8` Q heads, `2` KV heads, `head_dim = 256`, `mrope_interleaved = true` (`mrope_section = [11, 11, 10]`, `partial_rotary_factor = 0.25`).
- **Quantization:** MLX `6-bit affine` (`bits = 6`, `group_size = 64`, `mode = "affine"` — `284` weight tensors, `187` scales, `187` biases, `36` unquantized).

### 3.2 Synthetic `MLState` & `MLComputePlan` (`CPU_AND_NE`) Probe Table

| Probe | Convert / Compile / Predict | Total Ops (Compute / Const) | NE Ops | CPU Ops | GPU Ops | NE % | Key Empirical Diagnostics |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `gated_deltanet_1block_s1_mlstate` | `false / false / false` | — | — | — | — | — | Conversion failed (`TypeError: only 0-dimensional arrays can be converted to Python scalars`) |
| `gated_deltanet_1block_s16_mlstate` | `false / false / false` | — | — | — | — | — | Conversion failed (`TypeError: only 0-dimensional arrays can be converted to Python scalars`) |
| `full_attention_1block_s1_mlstate` | `true / true / true` (`0.075 ms` warm) | `181` (`89` / `92`) | `0` | `89` | `0` | **`0.0%`** | `100%` CPU fallback (`ios18.read_state` ×4, `ios18.write_state` ×2, `ios18.slice_update` ×2, `ios18.linear` ×4, `ios18.matmul` ×2, `ios16.reduce_*` ×6) |
| `hybrid_2block_gdn_plus_attn_s1_mlstate` | `true / true / true` (`0.085 ms` warm) | `349` (`167` / `182`) | `0` | `167` | `0` | **`0.0%`** | `100%` CPU fallback; `MinimalGatedDeltaNetBlock` succeeded inside `MinimalHybridTwoBlock` with **0 / 167 (`0.0%`)** NE op placement (`ios18.conv` ×1, `ios18.linear` ×9, `ios18.matmul` ×2, `ios18.read_state` ×6, `ios18.write_state` ×4, `ios18.slice_update` ×4, `ios16.reduce_l2_norm` ×2, `ios18.softplus` ×1, `ios18.exp` ×1, `ios18.sigmoid` ×1, `ios18.silu` ×2) |

### 3.3 Verdict: **`NO-GO`** (classic Core ML `MLState`) -> **`DEFER-TO-CORE-AI`** (macOS 27 `Core AI`)

- **Stop-Rule Triggered cleanly in `2.463 s`:** Standalone `GatedDeltaNet` probes failed conversion with `TypeError: only 0-dimensional arrays can be converted to Python scalars`. More importantly, the same `MinimalGatedDeltaNetBlock` succeeded inside `MinimalHybridTwoBlock` (`hybrid_2block_gdn_plus_attn_s1_mlstate`) with **0 / 167 (`0.0%`) Neural Engine op placement** (`100%` CPU fallback), which is the primary empirical evidence for the `NO-GO / DEFER-TO-CORE-AI` verdict.
- **Recommendation:** Do **not** invest in custom MIL surgery or W4A16 re-palettization for `Yooz-Light-v3-Qwen3.5-0.8B` on classic Core ML. Keep TouchUp Light 0.8B on **MLX Metal** (`52.40 ms` TTFT P50 / `348.39 ms` total P50 with Hot KV on M4 Pro 64 GB) and revisit only under **macOS 27 `Core AI` (`coreai-torch`)** if hybrid linear-attention stateful lowering becomes native.
