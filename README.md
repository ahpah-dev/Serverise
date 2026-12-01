# Serverise

**Open-Source Enterprise Local LLM Fine-Tuning Studio for NVIDIA Blackwell**

[![Landing Page](https://img.shields.io/badge/GitHub%20Pages-Live%20Site-10B981?style=flat-square)](https://ahpah-dev.github.io/Serverise/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-3B82F6?style=flat-square)](LICENSE)

Serverise is a local, database-native AI model fine-tuning desktop application engineered for NVIDIA Blackwell GPUs (such as the RTX 5070 `sm_120`), combining low-VRAM kernels, zero-waste sequence packing, SQL-to-tensor dataset pipelines, a native Hugging Face download library, custom GGUF v3 quantization export, and a Whisper thermal governor to keep your workstation quiet.

**Project Landing Page:** https://ahpah-dev.github.io/Serverise/

## Key Capabilities

- **Blackwell (`sm_120`) Memory & Throughput Engine**:
  - **Fused Chunked Cross-Entropy Loss (`ChunkedVocabCrossEntropy`)**: Eliminates full-sequence FP32 vocabulary logit buffers (`[B*S, Vocab]`), cutting peak logit VRAM by 4x–8x.
  - **4-bit Packed & Blackwell FP8 (`e4m3fn`) Quantized Linear + Fused LoRA**: On-the-fly blockwise dequantization and `torch._scaled_mm` FP8 Tensor Core execution without duplicating full BF16 weights.
  - **Vectorized Pure-PyTorch 8-bit Blockwise AdamW (`Paged8BitAdamW`)**: ~3.9x smaller optimizer state footprint than FP32 AdamW with zero external Windows DLL issues.
  - **FFD Sequence Bin Packing**: Packs variable-length database records into dense blocks (`>94%` token utilization) with block-diagonal causal masks via PyTorch SDPA.
- **Database-Native SQL Studio & File Upload**:
  - Upload `.db`, `.sqlite`, `.duckdb`, `.parquet`, `.jsonl`, or `.csv` files directly or connect PostgreSQL.
  - Inspect schemas, run read-only SQL queries, map columns to ChatML/Llama-3/Alpaca templates, and cache memory-mapped token shards.
- **Native Hugging Face Download Library**:
  - Search Safetensors CausalLMs or paste exact `owner/repo` paths directly inside **Models & VRAM** and stream weights into `Serverise/models/` with live progress tracking.
- **Custom GGUF v3 Export & LoRA Merging**:
  - Merge trained LoRA adapters into base weights and quantize to `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `F16`, `BF16`, or `F32`—with per-component overrides (Attention, MLP, Embeddings, LM Head, Norms) and full `qwen35` DeltaNet support.
- **Acoustic & Thermal Whisper Governor**:
  - Profiles (`Whisper Quiet`, `Balanced Enterprise`, `Max Blackwell Throughput`) cap GPU power limits via NVML, throttle CPU tokenization threads, and apply dynamic inter-step thermal duty pacing to keep GPU fans quiet.

## Quick Start

```bat
git clone https://github.com/ahpah-dev/Serverise.git
cd Serverise
install.bat
run.bat
```

Or run headless (browser/API server on `http://127.0.0.1:8420`):

```bat
run_headless.bat
```
