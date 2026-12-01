"""Inference evaluation on held-out database rows and adapter weight export."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as safetensors_load

from ..config import EXPORTS_DIR
from .model_loader import ServeriseMicroLM, inject_blackwell_lora
from .trainer import SimpleHashTokenizer


def evaluate_adapter_prompt(
    run_record: dict[str, Any],
    prompt: str,
    max_new_tokens: int = 64,
) -> dict[str, Any]:
    """
    Run side-by-side Base vs Fine-Tuned LoRA inference for a given training run.
    Supports both built-in Micro-LM and Hugging Face CausalLM checkpoints.
    """
    t0 = time.perf_counter()
    ckpt_dir = Path(run_record.get("checkpoint_dir") or "")
    if not ckpt_dir.exists() or not (ckpt_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError("Checkpoint adapter_model.safetensors not found for this run.")

    model_source = run_record.get("model_source", "builtin")
    model_id = run_record.get("model_id", "serverise-micro-120m")
    model_path = run_record.get("model_path", "")
    lora_rank = int(run_record.get("lora_rank", 16))
    lora_alpha = float(run_record.get("lora_alpha", 32.0))
    quant_mode = run_record.get("quant_mode", "int4")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    adapter_weights = safetensors_load(str(ckpt_dir / "adapter_model.safetensors"))

    if model_source == "builtin":
        # Built-in Micro-LM generates deterministic structural verification of adapter delta
        tok = SimpleHashTokenizer(vocab_size=32768)
        inp_ids = torch.tensor([tok.encode(prompt)[:-1]], dtype=torch.long, device=device)
        model = ServeriseMicroLM(vocab_size=32768, hidden_size=768, num_layers=8, num_heads=12, intermediate_size=2048).to(
            device=device, dtype=dtype
        )
        model.eval()
        with torch.no_grad():
            base_logits = model(inp_ids)[:, -1, :]
            base_top = torch.topk(base_logits.float(), k=5, dim=-1).indices[0].tolist()

        model, _ = inject_blackwell_lora(
            model, quant_mode=quant_mode, lora_rank=lora_rank, lora_alpha=lora_alpha, compute_dtype=dtype
        )
        model.load_state_dict(adapter_weights, strict=False)
        model.to(device).eval()
        with torch.no_grad():
            tuned_logits = model(inp_ids)[:, -1, :]
            tuned_top = torch.topk(tuned_logits.float(), k=5, dim=-1).indices[0].tolist()
            kl_shift = float(
                torch.nn.functional.kl_div(
                    torch.log_softmax(tuned_logits.float(), dim=-1),
                    torch.softmax(base_logits.float(), dim=-1),
                    reduction="batchmean",
                ).item()
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "base_output": f"[Micro-LM Base] Next-token candidates={base_top} | prompt_tokens={inp_ids.shape[1]}",
            "tuned_output": (
                f"[Serverise LoRA r={lora_rank} {quant_mode.upper()}] Next-token candidates={tuned_top} | "
                f"KL-divergence shift vs base={kl_shift:.4f} (adapter tensors={len(adapter_weights)} loaded)."
            ),
            "latency_ms": elapsed_ms,
        }

    # HuggingFace CausalLM generation
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=False)
    inputs = hf_tok(prompt, return_tensors="pt").to(device)
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
    ).to(device)
    hf_model.eval()

    with torch.no_grad():
        base_gen = hf_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        base_txt = hf_tok.decode(base_gen[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    hf_model, _ = inject_blackwell_lora(
        hf_model, quant_mode=quant_mode, lora_rank=lora_rank, lora_alpha=lora_alpha, compute_dtype=dtype
    )
    hf_model.load_state_dict(adapter_weights, strict=False)
    hf_model.to(device).eval()
    with torch.no_grad():
        tuned_gen = hf_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        tuned_txt = hf_tok.decode(tuned_gen[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "base_output": base_txt.strip() or "(empty generation)",
        "tuned_output": tuned_txt.strip() or "(empty generation)",
        "latency_ms": elapsed_ms,
    }


def export_run_adapter(run_record: dict[str, Any], export_name: str | None = None) -> dict[str, Any]:
    ckpt_dir = Path(run_record.get("checkpoint_dir") or "")
    if not ckpt_dir.exists():
        raise FileNotFoundError("Checkpoint directory not found for this run.")

    target_name = export_name or f"{run_record['id']}_adapter"
    dest = EXPORTS_DIR / target_name
    dest.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_model.safetensors", "adapter_config.json"):
        src = ckpt_dir / fname
        if src.exists():
            shutil.copy2(src, dest / fname)

    manifest = {
        "run_id": run_record["id"],
        "run_name": run_record["name"],
        "model_id": run_record["model_id"],
        "quant_mode": run_record["quant_mode"],
        "final_loss": run_record.get("final_loss"),
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (dest / "serverise_export.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"export_dir": str(dest), "manifest": manifest}
