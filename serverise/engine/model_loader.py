"""Model discovery, built-in Blackwell micro-LLM, and HF QLoRA/FP8 model injection."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save

from .. import config
from .kernels import BlackwellQuantLinear, FusedLoRALinear


@dataclass
class DiscoveredModel:
    id: str
    name: str
    source: str  # "local_hf_cache" | "builtin" | "local_dir" | "huggingface"
    path_or_repo: str
    size_gb: float
    param_billions: float
    vocab_size: int
    hidden_size: int
    num_layers: int
    architecture: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight.to(x.dtype)


class MicroTransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.in_norm = RMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.post_norm = RMSNorm(hidden_size)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.in_norm(x)
        q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        if attn_mask is not None:
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask.to(q.dtype), is_causal=False
            )
        else:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.o_proj(attn)
        h2 = self.post_norm(x)
        mlp = F.silu(self.gate_proj(h2)) * self.up_proj(h2)
        return x + self.down_proj(mlp)


class ServeriseMicroLM(nn.Module):
    """
    Lightweight native causal LM for offline instant training, database smoke tests,
    and deterministic Blackwell kernel verification.
    """

    def __init__(
        self,
        vocab_size: int = 32768,
        hidden_size: int = 768,
        num_layers: int = 8,
        num_heads: int = 12,
        intermediate_size: int = 2048,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [MicroTransformerBlock(hidden_size, num_heads, intermediate_size) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward_hidden(self, input_ids: torch.Tensor, attn_mask: torch.Tensor | None = None, gradient_checkpointing: bool = False) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            if gradient_checkpointing and self.training and x.requires_grad:
                x = torch.utils.checkpoint.checkpoint(
                    layer, x, attn_mask, use_reentrant=False
                )
            else:
                x = layer(x, attn_mask)
        return self.norm(x)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.forward_hidden(input_ids, attn_mask=attn_mask)
        return self.lm_head(h)


def inject_blackwell_lora(
    model: nn.Module,
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    quant_mode: str = "int4",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> tuple[nn.Module, dict[str, int]]:
    """
    Freeze base model, quantize target linear projections with BlackwellQuantLinear (4-bit or FP8),
    and wrap them in FusedLoRALinear adapters.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    replaced = 0
    for name, module in list(model.named_modules()):
        leaf = name.split(".")[-1]
        if leaf not in target_modules:
            continue
        if not isinstance(module, nn.Linear):
            continue

        parent_name = ".".join(name.split(".")[:-1])
        parent = model.get_submodule(parent_name) if parent_name else model

        if quant_mode in ("int4", "fp8"):
            base_q = BlackwellQuantLinear.from_linear(module, quant_mode=quant_mode)
        else:
            module.to(dtype=compute_dtype)
            base_q = module

        lora_layer = FusedLoRALinear(
            base_layer=base_q,
            in_features=module.in_features,
            out_features=module.out_features,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            dtype=compute_dtype,
        )
        setattr(parent, leaf, lora_layer)
        replaced += 1

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return model, {
        "adapted_layers": replaced,
        "trainable_params": trainable_params,
        "total_params": total_params,
    }


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only trainable LoRA A/B weights onto CPU for Safetensors saving."""
    out: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if param.requires_grad and ("lora_A" in name or "lora_B" in name):
            out[name] = param.detach().cpu().contiguous()
    return out


def save_lora_adapter(
    model: nn.Module,
    save_dir: Path,
    metadata: dict[str, Any],
) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    state = extract_lora_state_dict(model)
    safetensors_save(state, str(save_dir / "adapter_model.safetensors"))
    cfg = {
        "format": "serverise-blackwell-lora-v1",
        "r": metadata.get("lora_rank", 16),
        "lora_alpha": metadata.get("lora_alpha", 32.0),
        "quant_mode": metadata.get("quant_mode", "int4"),
        "base_model": metadata.get("model_id", "serverise-micro-lm"),
        "target_modules": metadata.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        "saved_tensors": len(state),
    }
    (save_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return save_dir


def _inspect_hf_snapshot(model_id: str, snap_dir: Path, source: str) -> DiscoveredModel | None:
    cfg_path = snap_dir / "config.json"
    if not cfg_path.exists():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    archs = cfg.get("architectures") or []
    arch_str = ", ".join(archs) if archs else str(cfg.get("model_type", "transformer"))
    if not any("CausalLM" in a or "ForConditionalGeneration" in a for a in archs) and cfg.get(
        "model_type"
    ) not in ("qwen2", "qwen3", "qwen3_5", "llama", "mistral", "gemma2", "gemma3", "phi3"):
        return None

    total_bytes = sum(
        f.stat().st_size for f in snap_dir.rglob("*") if f.is_file() and f.suffix in (".safetensors", ".bin")
    )
    if total_bytes == 0:
        return None
    size_gb = round(total_bytes / (1024**3), 2)
    text_cfg = cfg.get("text_config", {})
    hidden = int(cfg.get("hidden_size") or text_cfg.get("hidden_size", 2560))
    vocab = int(cfg.get("vocab_size") or text_cfg.get("vocab_size", 151936))
    layers = int(cfg.get("num_hidden_layers") or text_cfg.get("num_hidden_layers", 32))
    est_b = round(max(0.1, size_gb / 2.0), 2)

    return DiscoveredModel(
        id=model_id,
        name=model_id,
        source=source,
        path_or_repo=str(snap_dir),
        size_gb=size_gb,
        param_billions=est_b,
        vocab_size=vocab,
        hidden_size=hidden,
        num_layers=layers,
        architecture=arch_str,
    )


def discover_local_models() -> list[DiscoveredModel]:
    """Discover built-in models, local `Serverise/models/*` folders, and HF cached CausalLMs."""
    models: list[DiscoveredModel] = [
        DiscoveredModel(
            id="serverise-micro-120m",
            name="Serverise Micro-LM 120M (Built-in Offline)",
            source="builtin",
            path_or_repo="builtin://serverise-micro-120m",
            size_gb=0.24,
            param_billions=0.12,
            vocab_size=32768,
            hidden_size=768,
            num_layers=8,
            architecture="Llama/Qwen-style RMSNorm SwiGLU",
        ),
        DiscoveredModel(
            id="serverise-edge-350m",
            name="Serverise Edge-LM 350M (Built-in Offline)",
            source="builtin",
            path_or_repo="builtin://serverise-edge-350m",
            size_gb=0.70,
            param_billions=0.35,
            vocab_size=32768,
            hidden_size=1024,
            num_layers=16,
            architecture="Llama/Qwen-style RMSNorm SwiGLU",
        ),
    ]

    # 1. Local Serverise/models/<model_folder>
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for entry in sorted(config.MODELS_DIR.iterdir()):
        if entry.is_dir():
            discovered = _inspect_hf_snapshot(entry.name, entry, source="local_dir")
            if discovered is not None:
                models.append(discovered)

    # 2. Local Hugging Face Hub cache
    hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if hf_hub.exists():
        for entry in sorted(hf_hub.iterdir()):
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            repo_id = entry.name[len("models--") :].replace("--", "/")
            snapshots = entry / "snapshots"
            if not snapshots.exists():
                continue
            for snap in sorted(snapshots.iterdir(), reverse=True):
                discovered = _inspect_hf_snapshot(repo_id, snap, source="local_hf_cache")
                if discovered is not None:
                    models.append(discovered)
                    break
    return models
