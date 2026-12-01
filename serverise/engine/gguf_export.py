"""Pure-Python & NumPy GGUF v3 writer with LoRA weight merging and custom per-component quantization."""

from __future__ import annotations

import json
import re
import struct
import time
from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load

from .. import config
from .model_loader import ServeriseMicroLM


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q8_0 = 8
    BF16 = 30


GGML_TYPE_NAMES: dict[str, GGMLType] = {
    "F32": GGMLType.F32,
    "F16": GGMLType.F16,
    "BF16": GGMLType.BF16,
    "Q4_0": GGMLType.Q4_0,
    "Q4_1": GGMLType.Q4_1,
    "Q5_0": GGMLType.Q5_0,
    "Q8_0": GGMLType.Q8_0,
}

BLOCK_SIZE = 32
GGUF_ALIGNMENT = 32
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# GGUF Metadata Value Types
_GV_UINT32 = 4
_GV_INT32 = 5
_GV_FLOAT32 = 6
_GV_BOOL = 7
_GV_STRING = 8
_GV_ARRAY = 9


@dataclass
class CustomQuantSpec:
    preset: str = "Q4_K_M_CUSTOM"
    attention_quant: str = "Q5_0"
    mlp_quant: str = "Q4_0"
    embed_quant: str = "Q8_0"
    head_quant: str = "Q8_0"
    norm_quant: str = "F32"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


QUANT_PRESETS: dict[str, dict[str, Any]] = {
    "Q4_0": {
        "label": "Q4_0 (Uniform 4-bit Symmetric)",
        "description": "4.5 bpw symmetric 4-bit blocks across all weights; norms in F32.",
        "attention_quant": "Q4_0",
        "mlp_quant": "Q4_0",
        "embed_quant": "Q4_0",
        "head_quant": "Q4_0",
        "norm_quant": "F32",
        "file_type": 2,
    },
    "Q4_1": {
        "label": "Q4_1 (Uniform 4-bit Affine)",
        "description": "5.0 bpw asymmetric 4-bit (scale + min) for higher accuracy than Q4_0.",
        "attention_quant": "Q4_1",
        "mlp_quant": "Q4_1",
        "embed_quant": "Q4_1",
        "head_quant": "Q4_1",
        "norm_quant": "F32",
        "file_type": 3,
    },
    "Q4_K_M_CUSTOM": {
        "label": "Serverise Q4-Mixed (Recommended)",
        "description": "MLP in Q4_0, Attention in Q5_0, Embeddings & LM Head in Q8_0, Norms in F32.",
        "attention_quant": "Q5_0",
        "mlp_quant": "Q4_0",
        "embed_quant": "Q8_0",
        "head_quant": "Q8_0",
        "norm_quant": "F32",
        "file_type": 15,
    },
    "Q5_0": {
        "label": "Q5_0 (Uniform 5-bit)",
        "description": "5.5 bpw 5-bit quantization with low perplexity degradation.",
        "attention_quant": "Q5_0",
        "mlp_quant": "Q5_0",
        "embed_quant": "Q5_0",
        "head_quant": "Q5_0",
        "norm_quant": "F32",
        "file_type": 8,
    },
    "Q5_MIXED": {
        "label": "Serverise Q5-Mixed High Quality",
        "description": "MLP in Q5_0, Attention/Embeddings/Head in Q8_0, Norms in F32.",
        "attention_quant": "Q8_0",
        "mlp_quant": "Q5_0",
        "embed_quant": "Q8_0",
        "head_quant": "Q8_0",
        "norm_quant": "F32",
        "file_type": 17,
    },
    "Q8_0": {
        "label": "Q8_0 (Near-Lossless 8-bit)",
        "description": "8.5 bpw 8-bit block quantization; virtually indistinguishable from FP16.",
        "attention_quant": "Q8_0",
        "mlp_quant": "Q8_0",
        "embed_quant": "Q8_0",
        "head_quant": "Q8_0",
        "norm_quant": "F32",
        "file_type": 7,
    },
    "F16": {
        "label": "F16 (IEEE Half Precision)",
        "description": "16-bit floating point tensors; norms kept in F32.",
        "attention_quant": "F16",
        "mlp_quant": "F16",
        "embed_quant": "F16",
        "head_quant": "F16",
        "norm_quant": "F32",
        "file_type": 1,
    },
    "BF16": {
        "label": "BF16 (Blackwell Brain Float 16)",
        "description": "16-bit BF16 native dynamic range; norms kept in F32.",
        "attention_quant": "BF16",
        "mlp_quant": "BF16",
        "embed_quant": "BF16",
        "head_quant": "BF16",
        "norm_quant": "F32",
        "file_type": 32,
    },
    "F32": {
        "label": "F32 (Unquantized Full Precision)",
        "description": "Full 32-bit float export for reference evaluation.",
        "attention_quant": "F32",
        "mlp_quant": "F32",
        "embed_quant": "F32",
        "head_quant": "F32",
        "norm_quant": "F32",
        "file_type": 0,
    },
    "CUSTOM": {
        "label": "Custom Per-Component Quantization",
        "description": "Specify exact GGML types independently for Attention, MLP, Embeddings, and LM Head.",
        "attention_quant": "Q5_0",
        "mlp_quant": "Q4_0",
        "embed_quant": "Q8_0",
        "head_quant": "Q8_0",
        "norm_quant": "F32",
        "file_type": 15,
    },
}


# --- CUDA/PyTorch-Accelerated GGML Block Quantizers ---
def _q_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _quantize_q4_0(t: torch.Tensor) -> bytes:
    """GGML block_q4_0: 32 elems -> float16 d (2B) + 16 packed bytes (low=0..15, high=16..31)."""
    flat = t.to(device=_q_device(), dtype=torch.float32).reshape(-1, BLOCK_SIZE)
    abs_idx = torch.argmax(flat.abs(), dim=1)
    max_vals = flat[torch.arange(flat.shape[0], device=flat.device), abs_idx]
    d = max_vals / -8.0
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d)).unsqueeze(1)
    q = torch.clamp(torch.trunc(flat * inv_d + 8.5), 0, 15).to(torch.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    d_bytes = d.to(torch.float16).view(torch.uint8).reshape(-1, 2)
    return torch.cat([d_bytes, packed], dim=1).cpu().numpy().tobytes()


def _quantize_q4_1(t: torch.Tensor) -> bytes:
    """GGML block_q4_1: 32 elems -> float16 d (2B) + float16 m (2B) + 16 packed bytes."""
    flat = t.to(device=_q_device(), dtype=torch.float32).reshape(-1, BLOCK_SIZE)
    vmin = flat.min(dim=1).values
    vmax = flat.max(dim=1).values
    d = (vmax - vmin) / 15.0
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d)).unsqueeze(1)
    q = torch.clamp(torch.round((flat - vmin.unsqueeze(1)) * inv_d), 0, 15).to(torch.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    d_bytes = d.to(torch.float16).view(torch.uint8).reshape(-1, 2)
    m_bytes = vmin.to(torch.float16).view(torch.uint8).reshape(-1, 2)
    return torch.cat([d_bytes, m_bytes, packed], dim=1).cpu().numpy().tobytes()


def _quantize_q5_0(t: torch.Tensor) -> bytes:
    """GGML block_q5_0: 32 elems -> float16 d (2B) + uint32 qh (4B) + 16 packed bytes."""
    flat = t.to(device=_q_device(), dtype=torch.float32).reshape(-1, BLOCK_SIZE)
    abs_idx = torch.argmax(flat.abs(), dim=1)
    max_vals = flat[torch.arange(flat.shape[0], device=flat.device), abs_idx]
    d = max_vals / -16.0
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d)).unsqueeze(1)
    q = torch.clamp(torch.trunc(flat * inv_d + 16.5), 0, 31).to(torch.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    high_bits = ((q >> 4) & 0x01).to(torch.int64)
    shifts = torch.arange(32, device=flat.device, dtype=torch.int64).unsqueeze(0)
    qh = (high_bits << shifts).sum(dim=1).to(torch.int32)
    qh_bytes = qh.view(torch.uint8).reshape(-1, 4)
    d_bytes = d.to(torch.float16).view(torch.uint8).reshape(-1, 2)
    return torch.cat([d_bytes, qh_bytes, packed], dim=1).cpu().numpy().tobytes()


def _quantize_q8_0(t: torch.Tensor) -> bytes:
    """GGML block_q8_0: 32 elems -> float16 d (2B) + 32 int8 bytes."""
    flat = t.to(device=_q_device(), dtype=torch.float32).reshape(-1, BLOCK_SIZE)
    amax = flat.abs().amax(dim=1)
    d = amax / 127.0
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d)).unsqueeze(1)
    qs = torch.clamp(torch.round(flat * inv_d), -127, 127).to(torch.int8).view(torch.uint8)
    d_bytes = d.to(torch.float16).view(torch.uint8).reshape(-1, 2)
    return torch.cat([d_bytes, qs], dim=1).cpu().numpy().tobytes()


def _encode_tensor(t: torch.Tensor, target_type: GGMLType) -> tuple[GGMLType, bytes]:
    """Quantize/cast tensor into GGML bytes, falling back to F16/F32 if shape unaligned."""
    inner_dim = t.shape[-1] if t.ndim >= 1 else t.numel()
    if target_type in (GGMLType.Q4_0, GGMLType.Q4_1, GGMLType.Q5_0, GGMLType.Q8_0):
        if t.ndim < 2 or (inner_dim % BLOCK_SIZE) != 0:
            target_type = GGMLType.F16 if t.ndim >= 2 else GGMLType.F32

    if target_type == GGMLType.Q4_0:
        return target_type, _quantize_q4_0(t)
    if target_type == GGMLType.Q4_1:
        return target_type, _quantize_q4_1(t)
    if target_type == GGMLType.Q5_0:
        return target_type, _quantize_q5_0(t)
    if target_type == GGMLType.Q8_0:
        return target_type, _quantize_q8_0(t)
    if target_type == GGMLType.F16:
        return target_type, np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype="<f2").tobytes()
    if target_type == GGMLType.BF16:
        f32_u32 = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype="<f4").view(np.uint32)
        bf16_u16 = (f32_u32 >> 16).astype("<u2")
        return target_type, bf16_u16.tobytes()
    return GGMLType.F32, np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype="<f4").tobytes()


# --- GGUF Binary Serialization Helpers ---
def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv(key: str, vtype: int, val: Any) -> bytes:
    out = [_pack_str(key), struct.pack("<I", vtype)]
    if vtype == _GV_UINT32:
        out.append(struct.pack("<I", int(val)))
    elif vtype == _GV_INT32:
        out.append(struct.pack("<i", int(val)))
    elif vtype == _GV_FLOAT32:
        out.append(struct.pack("<f", float(val)))
    elif vtype == _GV_BOOL:
        out.append(struct.pack("<?", bool(val)))
    elif vtype == _GV_STRING:
        out.append(_pack_str(str(val)))
    elif vtype == _GV_ARRAY:
        elem_type, items = val
        out.append(struct.pack("<IQ", elem_type, len(items)))
        if elem_type == _GV_STRING:
            out.extend(_pack_str(str(item)) for item in items)
        elif elem_type == _GV_INT32:
            out.append(np.asarray(items, dtype="<i4").tobytes())
        elif elem_type == _GV_FLOAT32:
            out.append(np.asarray(items, dtype="<f4").tobytes())
        elif elem_type == _GV_UINT32:
            out.append(np.asarray(items, dtype="<u4").tobytes())
        elif elem_type == _GV_BOOL:
            out.append(np.asarray([bool(x) for x in items], dtype=np.uint8).tobytes())
    return b"".join(out)


def _reorder_v_heads(
    tensor: torch.Tensor, dim: int, num_k_heads: int, num_v_per_k: int, head_dim: int
) -> torch.Tensor:
    """Reorder V heads from HF grouped order [K0_v0.., K1_v0..] to ggml tiled order."""
    shape = list(tensor.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [num_k_heads, num_v_per_k, head_dim] + shape[dim + 1 :]
    t = tensor.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(*shape)


def _transform_and_map_tensor(
    raw_name: str,
    tensor: torch.Tensor,
    arch_name: str,
    hparams: dict[str, Any],
) -> tuple[str, torch.Tensor] | None:
    """
    Transform HF/MicroLM tensor names and values into llama.cpp GGUF-compliant names & layouts.
    Returns None for non-text tensors (e.g. vision_tower / mtp) that should not be emitted.
    """
    n = raw_name
    for prefix in ("model.language_model.", "language_model.", "model."):
        if n.startswith(prefix):
            n = n[len(prefix) :]
            break

    # Skip vision tower or multi-token prediction heads if present in multimodal checkpoints
    if n.startswith(("visual.", "vision_tower.", "mtp.")):
        return None

    t = tensor.detach().cpu()

    if n == "embed_tokens.weight":
        return "token_embd.weight", t
    if n == "norm.weight":
        if arch_name == "qwen35":
            t = t.float() + 1.0
        return "output_norm.weight", t
    if n == "lm_head.weight":
        return "output.weight", t

    m = re.match(r"layers\.(\d+)\.(.+)", n)
    if not m:
        return n, t
    idx, rest = m.group(1), m.group(2)

    # --- Qwen3.5 Gated DeltaNet + Full-Attention Transformations ---
    if arch_name == "qwen35":
        num_k_heads = int(hparams.get("linear_num_key_heads", 0) or 0)
        num_v_heads = int(hparams.get("linear_num_value_heads", 0) or 0)
        head_k_dim = int(hparams.get("linear_key_head_dim", 128) or 128)
        head_v_dim = int(hparams.get("linear_value_head_dim", 128) or 128)
        reorder_v = num_k_heads > 0 and num_v_heads > 0 and num_k_heads != num_v_heads
        num_v_per_k = (num_v_heads // num_k_heads) if reorder_v else 1

        if rest == "linear_attn.A_log":
            t = -torch.exp(t.float())
            if reorder_v:
                t = _reorder_v_heads(t.unsqueeze(-1), 0, num_k_heads, num_v_per_k, 1).squeeze(-1)
            return f"blk.{idx}.ssm_a", t
        if rest == "linear_attn.dt_bias":
            t = t.float()
            if reorder_v:
                t = _reorder_v_heads(t.unsqueeze(-1), 0, num_k_heads, num_v_per_k, 1).squeeze(-1)
            return f"blk.{idx}.ssm_dt.bias", t
        if rest == "linear_attn.conv1d.weight":
            t = t.squeeze().float()  # [conv_dim, d_conv] -> ggml dims [d_conv, conv_dim]
            if reorder_v:
                qk_ch = head_k_dim * num_k_heads * 2
                qk_part = t[:qk_ch]
                v_part = _reorder_v_heads(t[qk_ch:], 0, num_k_heads, num_v_per_k, head_v_dim)
                t = torch.cat([qk_part, v_part], dim=0)
            return f"blk.{idx}.ssm_conv1d.weight", t
        if rest == "linear_attn.in_proj_qkv.weight":
            if reorder_v:
                q_dim = head_k_dim * num_k_heads
                k_dim = head_k_dim * num_k_heads
                q = t[:q_dim]
                k = t[q_dim : q_dim + k_dim]
                v = _reorder_v_heads(t[q_dim + k_dim :], 0, num_k_heads, num_v_per_k, head_v_dim)
                t = torch.cat([q, k, v], dim=0)
            return f"blk.{idx}.attn_qkv.weight", t
        if rest == "linear_attn.in_proj_z.weight":
            if reorder_v:
                t = _reorder_v_heads(t, 0, num_k_heads, num_v_per_k, head_v_dim)
            return f"blk.{idx}.attn_gate.weight", t
        if rest == "linear_attn.in_proj_a.weight":
            if reorder_v:
                t = _reorder_v_heads(t, 0, num_k_heads, num_v_per_k, 1)
            return f"blk.{idx}.ssm_alpha.weight", t
        if rest == "linear_attn.in_proj_b.weight":
            if reorder_v:
                t = _reorder_v_heads(t, 0, num_k_heads, num_v_per_k, 1)
            return f"blk.{idx}.ssm_beta.weight", t
        if rest == "linear_attn.out_proj.weight":
            if reorder_v:
                t = _reorder_v_heads(t, 1, num_k_heads, num_v_per_k, head_v_dim)
            return f"blk.{idx}.ssm_out.weight", t
        if rest == "linear_attn.norm.weight":
            return f"blk.{idx}.ssm_norm.weight", t.float()

        # Qwen3.5 RMSNorm weights are zero-centered (stored as w - 1)
        if rest.endswith("norm.weight"):
            t = t.float() + 1.0

        q35_map = {
            "input_layernorm.weight": f"blk.{idx}.attn_norm.weight",
            "post_attention_layernorm.weight": f"blk.{idx}.post_attention_norm.weight",
            "self_attn.q_proj.weight": f"blk.{idx}.attn_q.weight",
            "self_attn.k_proj.weight": f"blk.{idx}.attn_k.weight",
            "self_attn.v_proj.weight": f"blk.{idx}.attn_v.weight",
            "self_attn.o_proj.weight": f"blk.{idx}.attn_output.weight",
            "self_attn.q_norm.weight": f"blk.{idx}.attn_q_norm.weight",
            "self_attn.k_norm.weight": f"blk.{idx}.attn_k_norm.weight",
            "mlp.gate_proj.weight": f"blk.{idx}.ffn_gate.weight",
            "mlp.up_proj.weight": f"blk.{idx}.ffn_up.weight",
            "mlp.down_proj.weight": f"blk.{idx}.ffn_down.weight",
        }
        return q35_map.get(rest, f"blk.{idx}.{rest}"), t

    # --- Standard Llama / Qwen2 / Qwen3 / Mistral Mapping ---
    std_map = {
        "in_norm.weight": f"blk.{idx}.attn_norm.weight",
        "input_layernorm.weight": f"blk.{idx}.attn_norm.weight",
        "post_norm.weight": f"blk.{idx}.ffn_norm.weight",
        "post_attention_layernorm.weight": f"blk.{idx}.ffn_norm.weight",
        "q_proj.weight": f"blk.{idx}.attn_q.weight",
        "self_attn.q_proj.weight": f"blk.{idx}.attn_q.weight",
        "self_attn.q_proj.bias": f"blk.{idx}.attn_q.bias",
        "k_proj.weight": f"blk.{idx}.attn_k.weight",
        "self_attn.k_proj.weight": f"blk.{idx}.attn_k.weight",
        "self_attn.k_proj.bias": f"blk.{idx}.attn_k.bias",
        "v_proj.weight": f"blk.{idx}.attn_v.weight",
        "self_attn.v_proj.weight": f"blk.{idx}.attn_v.weight",
        "self_attn.v_proj.bias": f"blk.{idx}.attn_v.bias",
        "o_proj.weight": f"blk.{idx}.attn_output.weight",
        "self_attn.o_proj.weight": f"blk.{idx}.attn_output.weight",
        "self_attn.q_norm.weight": f"blk.{idx}.attn_q_norm.weight",
        "self_attn.k_norm.weight": f"blk.{idx}.attn_k_norm.weight",
        "gate_proj.weight": f"blk.{idx}.ffn_gate.weight",
        "mlp.gate_proj.weight": f"blk.{idx}.ffn_gate.weight",
        "up_proj.weight": f"blk.{idx}.ffn_up.weight",
        "mlp.up_proj.weight": f"blk.{idx}.ffn_up.weight",
        "down_proj.weight": f"blk.{idx}.ffn_down.weight",
        "mlp.down_proj.weight": f"blk.{idx}.ffn_down.weight",
    }
    return std_map.get(rest, f"blk.{idx}.{rest}"), t


def _choose_tensor_quant(gguf_name: str, spec: CustomQuantSpec) -> GGMLType:
    # 1D state, norm, bias, conv1d, and tiny alpha/beta gating tensors must stay F32/F16 for llama.cpp
    if (
        "norm" in gguf_name
        or gguf_name.endswith(".bias")
        or gguf_name.endswith(".ssm_a")
        or "ssm_conv1d" in gguf_name
    ):
        return GGML_TYPE_NAMES.get(spec.norm_quant.upper(), GGMLType.F32)
    if "ssm_alpha" in gguf_name or "ssm_beta" in gguf_name:
        return GGMLType.F16
    if gguf_name == "token_embd.weight":
        return GGML_TYPE_NAMES.get(spec.embed_quant.upper(), GGMLType.Q8_0)
    if gguf_name == "output.weight":
        return GGML_TYPE_NAMES.get(spec.head_quant.upper(), GGMLType.Q8_0)
    if "attn_" in gguf_name or "ssm_out" in gguf_name:
        return GGML_TYPE_NAMES.get(spec.attention_quant.upper(), GGMLType.Q5_0)
    if "ffn_" in gguf_name:
        return GGML_TYPE_NAMES.get(spec.mlp_quant.upper(), GGMLType.Q4_0)
    return GGML_TYPE_NAMES.get(spec.mlp_quant.upper(), GGMLType.Q4_0)


def _build_lora_pairs(adapter_state: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in adapter_state.items():
        if k.endswith(".lora_A"):
            prefix = k[: -len(".lora_A")]
            pairs.setdefault(prefix, {})["A"] = v
        elif k.endswith(".lora_B"):
            prefix = k[: -len(".lora_B")]
            pairs.setdefault(prefix, {})["B"] = v
    return pairs


def _merge_single_tensor(
    name: str,
    tensor: torch.Tensor,
    lora_pairs: dict[str, dict[str, torch.Tensor]],
    scaling: float,
) -> torch.Tensor:
    """Merge LoRA (lora_A, lora_B) delta for a single weight tensor without duplicating full state_dict."""
    w = tensor.detach().cpu()
    if name.endswith(".weight"):
        mod_prefix = name[: -len(".weight")]
        pair = lora_pairs.get(mod_prefix) or lora_pairs.get(f"base_model.model.{mod_prefix}")
        if pair and "A" in pair and "B" in pair:
            a = pair["A"].float().cpu()
            b = pair["B"].float().cpu()
            delta = (b @ a) * scaling
            return w.float() + delta
    return w


def _detect_gguf_arch(model_type: str, architectures: list[str]) -> str:
    mt = model_type.lower()
    arch_joined = " ".join(architectures).lower()
    if "qwen3_5" in mt or "qwen3_5" in arch_joined:
        return "qwen35"
    if "qwen3" in mt or "qwen3" in arch_joined:
        return "qwen3"
    if "qwen2" in mt or "qwen2" in arch_joined:
        return "qwen2"
    if "gemma3" in mt:
        return "gemma3"
    if "gemma2" in mt:
        return "gemma2"
    if "mistral" in mt:
        return "mistral"
    return "llama"


def _extract_tokenizer_metadata(model_path: str, target_vocab_size: int) -> list[tuple[str, int, Any]]:
    """Build complete GGUF tokenizer.ggml.* metadata (padded tokens, token_type, merges, special IDs)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=False)
    vocab_map = tok.get_vocab()
    inv_vocab = {idx: token for token, idx in vocab_map.items()}
    added_ids = set(getattr(tok, "all_special_ids", []) or [])

    tj_path = Path(model_path) / "tokenizer.json"
    merges_list: list[str] = []
    if tj_path.exists():
        try:
            tj = json.loads(tj_path.read_text(encoding="utf-8"))
            for at in tj.get("added_tokens", []):
                if at.get("special", False) and "id" in at:
                    added_ids.add(int(at["id"]))
            raw_merges = tj.get("model", {}).get("merges", [])
            for m in raw_merges:
                if isinstance(m, (list, tuple)) and len(m) == 2:
                    merges_list.append(f"{m[0]} {m[1]}")
                elif isinstance(m, str):
                    merges_list.append(m)
        except Exception:
            pass

    actual_len = max(target_vocab_size, len(inv_vocab))
    tokens: list[str] = []
    token_types: list[int] = []
    for i in range(actual_len):
        if i in inv_vocab:
            tokens.append(inv_vocab[i])
            token_types.append(3 if i in added_ids else 1)  # 3=CONTROL, 1=NORMAL
        else:
            tokens.append(f"[PAD{i}]")
            token_types.append(4)  # 4=UNUSED

    kvs: list[tuple[str, int, Any]] = [
        ("tokenizer.ggml.model", _GV_STRING, "gpt2"),
        ("tokenizer.ggml.pre", _GV_STRING, "qwen2" if "qwen" in model_path.lower() else "default"),
        ("tokenizer.ggml.tokens", _GV_ARRAY, (_GV_STRING, tokens)),
        ("tokenizer.ggml.token_type", _GV_ARRAY, (_GV_INT32, token_types)),
    ]
    if merges_list:
        kvs.append(("tokenizer.ggml.merges", _GV_ARRAY, (_GV_STRING, merges_list)))
    if tok.bos_token_id is not None:
        kvs.append(("tokenizer.ggml.bos_token_id", _GV_UINT32, int(tok.bos_token_id)))
    if tok.eos_token_id is not None:
        kvs.append(("tokenizer.ggml.eos_token_id", _GV_UINT32, int(tok.eos_token_id)))
    if tok.pad_token_id is not None:
        kvs.append(("tokenizer.ggml.padding_token_id", _GV_UINT32, int(tok.pad_token_id)))
    chat_tpl = getattr(tok, "chat_template", None)
    if isinstance(chat_tpl, str) and chat_tpl.strip():
        kvs.append(("tokenizer.chat_template", _GV_STRING, chat_tpl))
    return kvs


def resolve_quant_spec(
    preset: str = "Q4_K_M_CUSTOM",
    attention_quant: str | None = None,
    mlp_quant: str | None = None,
    embed_quant: str | None = None,
    head_quant: str | None = None,
    norm_quant: str | None = None,
) -> CustomQuantSpec:
    p_key = preset.upper()
    if p_key not in QUANT_PRESETS:
        raise ValueError(f"Unknown GGUF quant preset '{preset}'. Available: {', '.join(QUANT_PRESETS)}")
    base = QUANT_PRESETS[p_key]
    spec = CustomQuantSpec(
        preset=p_key,
        attention_quant=(attention_quant or base["attention_quant"]).upper(),
        mlp_quant=(mlp_quant or base["mlp_quant"]).upper(),
        embed_quant=(embed_quant or base["embed_quant"]).upper(),
        head_quant=(head_quant or base["head_quant"]).upper(),
        norm_quant=(norm_quant or base["norm_quant"]).upper(),
    )
    for field_val in (spec.attention_quant, spec.mlp_quant, spec.embed_quant, spec.head_quant, spec.norm_quant):
        if field_val not in GGML_TYPE_NAMES:
            raise ValueError(
                f"Unsupported GGML quant type '{field_val}'. Supported: {', '.join(GGML_TYPE_NAMES)}"
            )
    return spec


def export_run_gguf(
    run_record: dict[str, Any],
    quant_spec: CustomQuantSpec,
    export_name: str | None = None,
) -> dict[str, Any]:
    """Merge LoRA adapter into base weights and write a spec-compliant GGUF v3 binary file."""
    ckpt_dir = Path(run_record.get("checkpoint_dir") or "")
    adapter_file = ckpt_dir / "adapter_model.safetensors"
    if not ckpt_dir.exists() or not adapter_file.exists():
        raise FileNotFoundError("Checkpoint adapter_model.safetensors not found for this run.")

    adapter_cfg_path = ckpt_dir / "adapter_config.json"
    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8")) if adapter_cfg_path.exists() else {}
    lora_rank = int(adapter_cfg.get("r", run_record.get("lora_rank", 16)))
    lora_alpha = float(adapter_cfg.get("lora_alpha", run_record.get("lora_alpha", 32.0)))
    scaling = lora_alpha / float(max(1, lora_rank))

    adapter_state = safetensors_load(str(adapter_file))
    model_source = run_record.get("model_source", "builtin")
    model_id = run_record.get("model_id", "serverise-micro-120m")
    model_path = run_record.get("model_path", "")

    tokenizer_kvs: list[tuple[str, int, Any]] = []
    hparams: dict[str, Any] = {}
    tie_embeddings = False

    if model_source == "builtin":
        if "350m" in model_id:
            model = ServeriseMicroLM(vocab_size=32768, hidden_size=1024, num_layers=12, num_heads=16, intermediate_size=2816)
            n_layers, hidden, n_heads, n_kv_heads, ffn_len, vocab = 12, 1024, 16, 16, 2816, 32768
        else:
            model = ServeriseMicroLM(vocab_size=32768, hidden_size=768, num_layers=8, num_heads=12, intermediate_size=2048)
            n_layers, hidden, n_heads, n_kv_heads, ffn_len, vocab = 8, 768, 12, 12, 2048, 32768
        base_state = model.state_dict()
        arch_name = "llama"
        head_dim = hidden // n_heads
        ctx_len = 2048
        rms_eps = 1e-6
        rope_theta = 10000.0
        rope_dim = head_dim
    else:
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
        text_cfg = getattr(cfg, "text_config", None) or cfg
        hparams = text_cfg.to_dict() if hasattr(text_cfg, "to_dict") else vars(text_cfg)
        top_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else {}

        arch_name = _detect_gguf_arch(
            str(hparams.get("model_type") or top_dict.get("model_type") or ""),
            list(top_dict.get("architectures") or []),
        )

        hf_model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=False
        )
        base_state = hf_model.state_dict()
        del hf_model

        n_layers = int(hparams.get("num_hidden_layers", 32))
        hidden = int(hparams.get("hidden_size", 2560))
        n_heads = int(hparams.get("num_attention_heads", 16))
        n_kv_heads = int(hparams.get("num_key_value_heads", n_heads))
        ffn_len = int(hparams.get("intermediate_size", hidden * 4))
        vocab = int(hparams.get("vocab_size", 151936))
        head_dim = int(hparams.get("head_dim") or (hidden // max(1, n_heads)))
        ctx_len = int(hparams.get("max_position_embeddings", 32768))
        rms_eps = float(hparams.get("rms_norm_eps", 1e-6))
        rope_params = hparams.get("rope_parameters") or hparams.get("rope_scaling") or {}
        rope_theta = float(hparams.get("rope_theta") or rope_params.get("rope_theta") or 1000000.0)
        partial_rotary = float(rope_params.get("partial_rotary_factor", 1.0))
        rope_dim = int(head_dim * partial_rotary)
        tie_embeddings = bool(
            hparams.get("tie_word_embeddings", top_dict.get("tie_word_embeddings", False))
        )

        try:
            tokenizer_kvs = _extract_tokenizer_metadata(model_path, target_vocab_size=vocab)
        except Exception:
            tokenizer_kvs = []

    lora_pairs = _build_lora_pairs(adapter_state)
    has_lm_head_lora = any("lm_head" in k for k in adapter_state.keys())

    # Stream-merge and encode tensor-by-tensor so peak CPU RAM stays low (no 2x FP32 copy)
    encoded_tensors: list[tuple[str, tuple[int, ...], GGMLType, bytes]] = []
    quant_breakdown: dict[str, int] = {}

    for raw_name in list(base_state.keys()):
        tensor = base_state.pop(raw_name)
        merged_t = _merge_single_tensor(raw_name, tensor, lora_pairs, scaling=scaling)
        del tensor
        mapped = _transform_and_map_tensor(raw_name, merged_t, arch_name=arch_name, hparams=hparams)
        del merged_t
        if mapped is None:
            continue
        gguf_name, transformed_t = mapped
        # If embeddings are tied and output.weight wasn't independently tuned, skip redundant duplicate
        if gguf_name == "output.weight" and tie_embeddings and not has_lm_head_lora:
            continue
        target_q = _choose_tensor_quant(gguf_name, quant_spec)
        actual_q, data_bytes = _encode_tensor(transformed_t, target_q)
        ggml_dims = tuple(reversed(transformed_t.shape)) if transformed_t.ndim > 0 else (1,)
        del transformed_t
        encoded_tensors.append((gguf_name, ggml_dims, actual_q, data_bytes))
        q_label = actual_q.name
        quant_breakdown[q_label] = quant_breakdown.get(q_label, 0) + 1

    # Build full llama.cpp-compliant metadata KV pairs
    file_type = QUANT_PRESETS.get(quant_spec.preset, {}).get("file_type", 15)
    kv_list: list[tuple[str, int, Any]] = [
        ("general.architecture", _GV_STRING, arch_name),
        ("general.name", _GV_STRING, f"{run_record.get('name', model_id)}-{quant_spec.preset}"),
        ("general.quantization_version", _GV_UINT32, 2),
        ("general.file_type", _GV_UINT32, file_type),
        ("serverise.custom_quant_spec", _GV_STRING, json.dumps(quant_spec.to_dict())),
        (f"{arch_name}.context_length", _GV_UINT32, ctx_len),
        (f"{arch_name}.embedding_length", _GV_UINT32, hidden),
        (f"{arch_name}.feed_forward_length", _GV_UINT32, ffn_len),
        (f"{arch_name}.block_count", _GV_UINT32, n_layers),
        (f"{arch_name}.attention.head_count", _GV_UINT32, n_heads),
        (f"{arch_name}.attention.head_count_kv", _GV_UINT32, n_kv_heads),
        (f"{arch_name}.attention.key_length", _GV_UINT32, head_dim),
        (f"{arch_name}.attention.value_length", _GV_UINT32, head_dim),
        (f"{arch_name}.attention.layer_norm_rms_epsilon", _GV_FLOAT32, rms_eps),
        (f"{arch_name}.vocab_size", _GV_UINT32, vocab),
        (f"{arch_name}.rope.freq_base", _GV_FLOAT32, rope_theta),
        (f"{arch_name}.rope.dimension_count", _GV_UINT32, rope_dim),
    ]

    if arch_name == "qwen35":
        rope_params = hparams.get("rope_parameters") or {}
        mrope_sec = list(rope_params.get("mrope_section") or [11, 11, 10])
        while len(mrope_sec) < 4:
            mrope_sec.append(0)
        d_conv = int(hparams.get("linear_conv_kernel_dim", 4))
        d_state = int(hparams.get("linear_key_head_dim", 128))
        n_group = int(hparams.get("linear_num_key_heads", 16))
        dt_rank = int(hparams.get("linear_num_value_heads", 32))
        d_inner = int(hparams.get("linear_value_head_dim", 128)) * dt_rank
        full_interval = int(hparams.get("full_attention_interval", 4))
        layer_types = hparams.get("layer_types") or [
            "full_attention" if ((i + 1) % full_interval == 0) else "linear_attention"
            for i in range(n_layers)
        ]
        recurrent = [lt == "linear_attention" for lt in layer_types[:n_layers]]

        kv_list.extend(
            [
                ("qwen35.rope.dimension_sections", _GV_ARRAY, (_GV_INT32, mrope_sec[:4])),
                ("qwen35.ssm.conv_kernel", _GV_UINT32, d_conv),
                ("qwen35.ssm.state_size", _GV_UINT32, d_state),
                ("qwen35.ssm.group_count", _GV_UINT32, n_group),
                ("qwen35.ssm.time_step_rank", _GV_UINT32, dt_rank),
                ("qwen35.ssm.inner_size", _GV_UINT32, d_inner),
                ("qwen35.full_attention_interval", _GV_UINT32, full_interval),
                ("qwen35.attention.recurrent_layers", _GV_ARRAY, (_GV_BOOL, recurrent)),
            ]
        )

    kv_list.extend(tokenizer_kvs)

    # Output path
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", export_name or f"{run_record['id']}_{quant_spec.preset.lower()}")
    out_dir = config.EXPORTS_DIR / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = out_dir / f"{safe_name}.gguf"

    # Compute tensor offsets (32-byte aligned)
    tensor_infos = []
    cur_offset = 0
    for name, dims, qtype, raw_bytes in encoded_tensors:
        tensor_infos.append((name, dims, qtype, cur_offset, raw_bytes))
        padded_len = ((len(raw_bytes) + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT) * GGUF_ALIGNMENT
        cur_offset += padded_len

    # Write GGUF v3 binary
    header_parts = [
        GGUF_MAGIC,
        struct.pack("<IQQ", GGUF_VERSION, len(tensor_infos), len(kv_list)),
    ]
    for k, vt, v in kv_list:
        header_parts.append(_pack_kv(k, vt, v))
    for name, dims, qtype, offset, _ in tensor_infos:
        header_parts.append(_pack_str(name))
        header_parts.append(struct.pack("<I", len(dims)))
        for d in dims:
            header_parts.append(struct.pack("<Q", int(d)))
        header_parts.append(struct.pack("<IQ", int(qtype), int(offset)))

    header_bytes = b"".join(header_parts)
    header_pad = (GGUF_ALIGNMENT - (len(header_bytes) % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT

    with gguf_path.open("wb") as f:
        f.write(header_bytes)
        if header_pad:
            f.write(b"\x00" * header_pad)
        for _, _, _, _, raw_bytes in tensor_infos:
            f.write(raw_bytes)
            pad_len = (GGUF_ALIGNMENT - (len(raw_bytes) % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT
            if pad_len:
                f.write(b"\x00" * pad_len)

    size_mb = round(gguf_path.stat().st_size / (1024**2), 2)
    manifest = {
        "run_id": run_record["id"],
        "model_id": model_id,
        "architecture": arch_name,
        "format": "gguf-v3",
        "gguf_path": str(gguf_path),
        "filename": gguf_path.name,
        "size_mb": size_mb,
        "tensor_count": len(tensor_infos),
        "quant_spec": quant_spec.to_dict(),
        "quant_breakdown": quant_breakdown,
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out_dir / "gguf_export.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def read_gguf_header(path: str | Path) -> dict[str, Any]:
    """Read and validate a GGUF v3 binary header (used for verification & tests)."""
    p = Path(path)
    with p.open("rb") as f:
        magic = f.read(4)
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
    return {
        "magic": magic.decode("ascii", errors="replace"),
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "size_bytes": p.stat().st_size,
    }
