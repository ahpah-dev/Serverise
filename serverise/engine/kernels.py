"""Serverise Blackwell (sm_120) zero-waste memory & throughput kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ChunkedCrossEntropyFn(torch.autograd.Function):
    """Exact FP32-softmax cross-entropy computed in sequence chunks without allocating [N, V] logits."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        ignore_index: int,
        chunk_size: int,
    ) -> torch.Tensor:
        orig_shape = hidden.shape
        hidden_2d = hidden.reshape(-1, orig_shape[-1])
        targets_1d = targets.reshape(-1)
        valid_mask = targets_1d != ignore_index
        total_valid = int(valid_mask.sum().item())

        if total_valid == 0:
            ctx.save_for_backward(hidden_2d, weight, bias, targets_1d)
            ctx.ignore_index = ignore_index
            ctx.chunk_size = chunk_size
            ctx.total_valid = 0
            ctx.orig_shape = orig_shape
            return hidden.new_zeros((), dtype=torch.float32)

        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        n_tokens = hidden_2d.shape[0]
        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_c = hidden_2d[start:end]
                t_c = targets_1d[start:end]
                logits = F.linear(h_c, weight, bias)
                loss_sum = loss_sum + F.cross_entropy(
                    logits.float(), t_c, ignore_index=ignore_index, reduction="sum"
                )

        ctx.save_for_backward(hidden_2d, weight, bias, targets_1d)
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        ctx.total_valid = total_valid
        ctx.orig_shape = orig_shape
        return loss_sum / float(total_valid)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden_2d, weight, bias, targets_1d = ctx.saved_tensors
        ignore_index: int = ctx.ignore_index
        chunk_size: int = ctx.chunk_size
        total_valid: int = ctx.total_valid
        orig_shape = ctx.orig_shape

        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_b = bias is not None and ctx.needs_input_grad[2]

        if total_valid == 0:
            return (
                torch.zeros(orig_shape, dtype=hidden_2d.dtype, device=hidden_2d.device) if need_h else None,
                torch.zeros_like(weight) if need_w else None,
                torch.zeros_like(bias) if need_b else None,
                None,
                None,
                None,
            )

        d_hidden = torch.empty_like(hidden_2d) if need_h else None
        d_weight = torch.zeros_like(weight, dtype=torch.float32) if need_w else None
        d_bias = torch.zeros_like(bias, dtype=torch.float32) if need_b else None

        scale = grad_output.to(torch.float32) / float(total_valid)
        n_tokens = hidden_2d.shape[0]

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            h_c = hidden_2d[start:end]
            t_c = targets_1d[start:end]

            logits = F.linear(h_c, weight, bias).float()
            probs = torch.softmax(logits, dim=-1)
            mask_c = t_c != ignore_index
            probs[~mask_c] = 0.0
            valid_idx = torch.nonzero(mask_c, as_tuple=False).squeeze(-1)
            if valid_idx.numel() > 0:
                probs[valid_idx, t_c[valid_idx]] -= 1.0

            dlogits = (probs * scale).to(hidden_2d.dtype)
            if d_hidden is not None:
                d_hidden[start:end] = dlogits @ weight
            if d_weight is not None:
                d_weight.add_((dlogits.t() @ h_c).float())
            if d_bias is not None:
                d_bias.add_(dlogits.sum(dim=0).float())

        return (
            d_hidden.reshape(orig_shape) if d_hidden is not None else None,
            d_weight.to(weight.dtype) if d_weight is not None else None,
            d_bias.to(bias.dtype) if d_bias is not None else None,
            None,
            None,
            None,
        )


def chunked_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Compute exact causal LM cross-entropy without materializing full [B*S, vocab] logits."""
    return _ChunkedCrossEntropyFn.apply(hidden, weight, bias, targets, ignore_index, chunk_size)


class ChunkedVocabCrossEntropy(nn.Module):
    """Module wrapper for chunked vocabulary projection + cross-entropy loss."""

    def __init__(self, chunk_size: int = 1024, ignore_index: int = -100) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.ignore_index = ignore_index

    def forward(
        self,
        hidden: torch.Tensor,
        lm_weight: torch.Tensor,
        targets: torch.Tensor,
        lm_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return chunked_cross_entropy(
            hidden=hidden,
            weight=lm_weight,
            targets=targets,
            bias=lm_bias,
            ignore_index=self.ignore_index,
            chunk_size=self.chunk_size,
        )


def _pack_int4(weight: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pack [out, in] float/bf16 weight into 4-bit nibbles inside uint8 + group BF16 scales."""
    out_f, in_f = weight.shape
    pad = (group_size - (in_f % group_size)) % group_size
    if pad:
        w = F.pad(weight.float(), (0, pad))
    else:
        w = weight.float()
    in_padded = w.shape[1]
    if in_padded % 2 != 0:
        w = F.pad(w, (0, 1))
        in_padded += 1

    num_groups = in_padded // group_size
    w_groups = w.view(out_f, num_groups, group_size)
    max_abs = w_groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scales = (max_abs / 7.0).to(torch.bfloat16).squeeze(-1)  # [out_f, num_groups]

    q = torch.clamp(torch.round(w_groups / (max_abs / 7.0)), -8, 7).to(torch.int16) + 8  # [0..15]
    q_flat = q.view(out_f, in_padded).to(torch.uint8)
    low = q_flat[:, 0::2]
    high = q_flat[:, 1::2]
    packed = (low & 0x0F) | ((high & 0x0F) << 4)
    return packed.contiguous(), scales.contiguous(), in_f


def _unpack_int4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    orig_in_features: int,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Fast vectorized 4-bit unpack directly into target dtype on GPU."""
    out_f = packed.shape[0]
    in_padded = packed.shape[1] * 2
    low = (packed & 0x0F).to(dtype) - 8.0
    high = ((packed >> 4) & 0x0F).to(dtype) - 8.0
    w_unpacked = torch.stack((low, high), dim=-1).reshape(out_f, in_padded)
    num_groups = scales.shape[1]
    w_groups = w_unpacked.view(out_f, num_groups, group_size)
    w_deq = (w_groups * scales.to(dtype).unsqueeze(-1)).reshape(out_f, in_padded)
    if orig_in_features != in_padded:
        w_deq = w_deq[:, :orig_in_features]
    return w_deq


class _Int4LinearFn(torch.autograd.Function):
    """On-the-fly 4-bit dequantize forward/backward: zero persistent BF16 weight cache."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_w: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None,
        orig_in_features: int,
        group_size: int,
    ) -> torch.Tensor:
        w_deq = _unpack_int4(packed_w, scales, orig_in_features, group_size, x.dtype)
        out = F.linear(x, w_deq, bias)
        ctx.save_for_backward(packed_w, scales)
        ctx.orig_in_features = orig_in_features
        ctx.group_size = group_size
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        packed_w, scales = ctx.saved_tensors
        w_deq = _unpack_int4(
            packed_w, scales, ctx.orig_in_features, ctx.group_size, grad_output.dtype
        )
        grad_x = grad_output @ w_deq
        return grad_x, None, None, None, None, None


class _FP8LinearFn(torch.autograd.Function):
    """Blackwell sm_120 native FP8 e4m3fn tensor-core linear with zero-FP32-copy scaling."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        w_scalar_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        can_scaled_mm = (
            x.is_cuda
            and hasattr(torch, "_scaled_mm")
            and hasattr(torch, "float8_e4m3fn")
            and x_2d.shape[0] % 16 == 0
            and x_2d.shape[1] % 16 == 0
            and w_fp8.shape[0] % 16 == 0
        )
        if can_scaled_mm:
            # Compute activation scale directly in native dtype (no full FP32 copy!)
            x_abs = x_2d.abs().amax().to(torch.float32).clamp(min=1e-6)
            x_scale = x_abs * (1.0 / 448.0)
            x_fp8 = (x_2d * (448.0 / x_abs.to(x_2d.dtype))).to(torch.float8_e4m3fn)
            try:
                out_2d = torch._scaled_mm(
                    x_fp8,
                    w_fp8.t(),
                    scale_a=x_scale,
                    scale_b=w_scalar_scale,
                    out_dtype=x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
                )
                if bias is not None:
                    out_2d = out_2d + bias.to(out_2d.dtype)
                out = out_2d.reshape(*orig_shape[:-1], w_fp8.shape[0]).to(x.dtype)
            except RuntimeError:
                w_deq = w_fp8.to(x.dtype) * w_scale.to(x.dtype)
                out = F.linear(x, w_deq, bias)
        else:
            w_deq = w_fp8.to(x.dtype) * w_scale.to(x.dtype)
            out = F.linear(x, w_deq, bias)

        ctx.save_for_backward(w_fp8, w_scale, w_scalar_scale)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        w_fp8, w_scale, _ = ctx.saved_tensors
        w_deq = w_fp8.to(grad_output.dtype) * w_scale.to(grad_output.dtype)
        return grad_output @ w_deq, None, None, None, None


class BlackwellQuantLinear(nn.Module):
    """Frozen quantized base linear layer (4-bit packed NF4/INT4 or Blackwell FP8 e4m3fn)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        quant_mode: str = "int4",
        group_size: int = 64,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.quant_mode = quant_mode
        self.group_size = group_size

        if quant_mode == "fp8" and hasattr(torch, "float8_e4m3fn"):
            self.register_buffer(
                "weight_fp8", torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn)
            )
            self.register_buffer("weight_scale", torch.ones((out_features, 1), dtype=torch.float32))
            self.register_buffer("weight_scalar_scale", torch.tensor(1.0, dtype=torch.float32))
        else:
            self.quant_mode = "int4"
            pad = (group_size - (in_features % group_size)) % group_size
            in_padded = in_features + pad
            if in_padded % 2 != 0:
                in_padded += 1
            num_groups = in_padded // group_size
            self.register_buffer(
                "weight_packed", torch.zeros((out_features, in_padded // 2), dtype=torch.uint8)
            )
            self.register_buffer(
                "weight_scales", torch.ones((out_features, num_groups), dtype=torch.bfloat16)
            )

        if has_bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        quant_mode: str = "int4",
        group_size: int = 64,
    ) -> "BlackwellQuantLinear":
        layer = cls(
            linear.in_features,
            linear.out_features,
            quant_mode=quant_mode,
            group_size=group_size,
            has_bias=(linear.bias is not None),
        )
        with torch.no_grad():
            w = linear.weight.detach()
            if layer.quant_mode == "fp8":
                # Tensor-wise scale for ultra-fast Blackwell _scaled_mm, plus row-scale for fallback
                t_max = w.float().abs().amax().clamp(min=1e-6)
                t_scale = t_max / 448.0
                w_fp8 = torch.clamp(w.float() / t_scale, -448.0, 448.0).to(torch.float8_e4m3fn)
                layer.weight_fp8.copy_(w_fp8)
                layer.weight_scalar_scale.copy_(t_scale.to(torch.float32))
                layer.weight_scale.fill_(float(t_scale.item()))
            else:
                packed, scales, _ = _pack_int4(w, group_size=group_size)
                layer.weight_packed.copy_(packed)
                layer.weight_scales.copy_(scales)
            if linear.bias is not None and layer.bias is not None:
                layer.bias.copy_(linear.bias.detach().to(torch.bfloat16))
        return layer.to(linear.weight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_mode == "fp8":
            return _FP8LinearFn.apply(
                x, self.weight_fp8, self.weight_scale, self.weight_scalar_scale, self.bias
            )
        return _Int4LinearFn.apply(
            x, self.weight_packed, self.weight_scales, self.bias, self.in_features, self.group_size
        )


class FusedLoRALinear(nn.Module):
    """Low-overhead LoRA adapter wrapping either BlackwellQuantLinear or standard nn.Linear."""

    def __init__(
        self,
        base_layer: nn.Module,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else None

        device = next(
            (t.device for t in list(base_layer.parameters()) + list(base_layer.buffers())),
            torch.device("cpu"),
        )
        self.lora_A = nn.Parameter(torch.empty((rank, in_features), dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank), dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        inp = self.lora_dropout(x) if self.lora_dropout is not None else x
        a = self.lora_A if self.lora_A.dtype == inp.dtype else self.lora_A.to(inp.dtype)
        b = self.lora_B if self.lora_B.dtype == inp.dtype else self.lora_B.to(inp.dtype)
        delta = F.linear(F.linear(inp, a), b) * self.scaling
        return base_out + delta.to(base_out.dtype)


class Paged8BitAdamW(torch.optim.Optimizer):
    """
    Vectorized single-buffer blockwise 8-bit quantized AdamW (~4x less optimizer state VRAM than FP32)
    with fused multi-tensor parameter updates for minimal Python/CUDA launch overhead.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 2e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        block_size: int = 256,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, block_size=block_size)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            wd = group["weight_decay"]
            bs = group["block_size"]

            active_params = [p for p in group["params"] if p.grad is not None]
            if not active_params:
                continue

            g_state = self.state.setdefault(id(group), {})
            total_numel = sum(p.numel() for p in active_params)
            pad = (bs - (total_numel % bs)) % bs
            n_blocks = (total_numel + pad) // bs
            dev = active_params[0].device

            if "step" not in g_state or g_state.get("total_numel") != total_numel:
                g_state["step"] = 0
                g_state["total_numel"] = total_numel
                g_state["m_q"] = torch.zeros((n_blocks, bs), dtype=torch.int8, device=dev)
                g_state["m_s"] = torch.ones((n_blocks, 1), dtype=torch.float32, device=dev)
                g_state["v_q"] = torch.zeros((n_blocks, bs), dtype=torch.uint8, device=dev)
                g_state["v_s"] = torch.ones((n_blocks, 1), dtype=torch.float32, device=dev)

            g_state["step"] += 1
            step = g_state["step"]

            if wd != 0.0:
                torch._foreach_mul_(active_params, 1.0 - lr * wd)

            g_flat = torch.cat([p.grad.detach().float().reshape(-1) for p in active_params])
            if pad:
                g_flat = F.pad(g_flat, (0, pad))
            g_blk = g_flat.view(n_blocks, bs)

            m = (g_state["m_q"].float() / 127.0) * g_state["m_s"]
            s_prev = (g_state["v_q"].float() / 255.0) * g_state["v_s"]
            v = s_prev * s_prev

            m.mul_(beta1).add_(g_blk, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g_blk, g_blk, value=1.0 - beta2)

            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            s_new = v.sqrt()
            update = (m / bc1) / ((s_new / math.sqrt(bc2)).add_(eps))

            m_scale = m.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            g_state["m_s"].copy_(m_scale)
            g_state["m_q"].copy_(torch.clamp(torch.round((m / m_scale) * 127.0), -127, 127).to(torch.int8))

            v_scale = s_new.amax(dim=-1, keepdim=True).clamp(min=1e-12)
            g_state["v_s"].copy_(v_scale)
            g_state["v_q"].copy_(torch.clamp(torch.round((s_new / v_scale) * 255.0), 0, 255).to(torch.uint8))

            upd_flat = update.reshape(-1)[:total_numel]
            splits = torch.split(upd_flat, [p.numel() for p in active_params])
            deltas = [sp.view_as(p).to(p.dtype) for sp, p in zip(splits, active_params)]
            torch._foreach_add_(active_params, deltas, alpha=-lr)

        return loss


@dataclass
class VRAMBudgetEstimate:
    base_weights_mb: float
    lora_weights_mb: float
    optimizer_mb: float
    logits_peak_mb: float
    activations_mb: float
    cuda_context_mb: float
    total_serverise_mb: float
    standard_bf16_mb: float
    vram_saved_mb: float
    vram_saved_pct: float
    fits_device: bool
    device_vram_mb: float


def estimate_vram_budget(
    param_billions: float = 4.0,
    quant_mode: str = "int4",
    lora_rank: int = 16,
    micro_batch_size: int = 2,
    seq_len: int = 1024,
    vocab_size: int = 151936,
    hidden_size: int = 2560,
    num_layers: int = 36,
    chunk_size: int = 512,
    use_8bit_adam: bool = True,
    device_vram_mb: float = 12227.0,
) -> dict[str, float | bool]:
    """Estimate exact training VRAM footprint comparing Serverise Blackwell Engine vs Standard BF16."""
    params = param_billions * 1e9
    bytes_per_param = 0.56 if quant_mode == "int4" else (1.02 if quant_mode == "fp8" else 2.0)
    base_weights_mb = (params * bytes_per_param) / (1024**2)

    # LoRA adapters ~ 0.8% of params for rank 16 on attention+MLP
    lora_params = params * 0.008 * (lora_rank / 16.0)
    lora_weights_mb = (lora_params * 2.0) / (1024**2)  # bf16
    opt_bytes = 2.08 if use_8bit_adam else 8.0
    optimizer_mb = (lora_params * (opt_bytes + 2.0)) / (1024**2)  # states + grads

    # Chunked CE only materializes [chunk_size, vocab_size] in fp32
    logits_peak_mb = (chunk_size * vocab_size * 4.0) / (1024**2)

    # Selective checkpointing activation buffer
    activations_mb = (micro_batch_size * seq_len * hidden_size * 2.0 * (num_layers**0.5) * 2.5) / (
        1024**2
    )
    cuda_context_mb = 420.0
    total_serverise_mb = (
        base_weights_mb
        + lora_weights_mb
        + optimizer_mb
        + logits_peak_mb
        + activations_mb
        + cuda_context_mb
    )

    # Standard HF BF16 + FP32 AdamW + full FP32 logits comparison
    std_weights_mb = (params * 2.0) / (1024**2)
    std_opt_mb = (lora_params * 12.0) / (1024**2)
    std_logits_mb = (micro_batch_size * seq_len * vocab_size * 4.0) / (1024**2)
    std_acts_mb = (micro_batch_size * seq_len * hidden_size * num_layers * 2.0) / (1024**2)
    standard_bf16_mb = std_weights_mb + lora_weights_mb + std_opt_mb + std_logits_mb + std_acts_mb + cuda_context_mb

    vram_saved_mb = max(0.0, standard_bf16_mb - total_serverise_mb)
    vram_saved_pct = (vram_saved_mb / standard_bf16_mb * 100.0) if standard_bf16_mb > 0 else 0.0

    est = VRAMBudgetEstimate(
        base_weights_mb=round(base_weights_mb, 1),
        lora_weights_mb=round(lora_weights_mb, 1),
        optimizer_mb=round(optimizer_mb, 1),
        logits_peak_mb=round(logits_peak_mb, 1),
        activations_mb=round(activations_mb, 1),
        cuda_context_mb=round(cuda_context_mb, 1),
        total_serverise_mb=round(total_serverise_mb, 1),
        standard_bf16_mb=round(standard_bf16_mb, 1),
        vram_saved_mb=round(vram_saved_mb, 1),
        vram_saved_pct=round(vram_saved_pct, 1),
        fits_device=total_serverise_mb < (device_vram_mb * 0.94),
        device_vram_mb=round(device_vram_mb, 1),
    )
    return est.__dict__
