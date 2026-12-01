"""Serverise Blackwell fine-tuning trainer with live WebSocket telemetry and Whisper thermal pacing."""

from __future__ import annotations

import gc
import math
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from ..config import CHECKPOINTS_DIR
from .acoustic import AcousticGovernor, get_acoustic_governor
from .hardware import HardwareMonitor, get_hardware_monitor
from .kernels import ChunkedVocabCrossEntropy, Paged8BitAdamW
from .model_loader import ServeriseMicroLM, inject_blackwell_lora, save_lora_adapter
from .packing import PackedShardDataset, build_packed_attention_mask


@dataclass
class TrainJobConfig:
    dataset_id: str
    shard_dir: str
    model_id: str
    model_path: str
    model_source: str = "builtin"
    quant_mode: str = "int4"  # int4 | fp8 | bf16
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    learning_rate: float = 2e-4
    epochs: int = 2
    max_steps: int = 120
    micro_batch_size: int = 2
    grad_accum_steps: int = 4
    chunk_size: int = 512
    use_8bit_adam: bool = True
    gradient_checkpointing: bool = True
    acoustic_profile: str = "whisper"
    eval_interval: int = 15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SimpleHashTokenizer:
    """Deterministic byte/token fallback tokenizer when training built-in Micro-LM offline."""

    def __init__(self, vocab_size: int = 32768) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2

    def encode(self, text: str) -> list[int]:
        ids = [self.bos_token_id]
        # Deterministic word+subword hashing into [3..vocab_size-1]
        for chunk in text.replace("\n", " \n ").split(" "):
            if not chunk:
                continue
            if len(chunk) <= 4:
                h = (hash(chunk) % (self.vocab_size - 4)) + 3
                ids.append(h)
            else:
                for i in range(0, len(chunk), 4):
                    part = chunk[i : i + 4]
                    h = (hash(part) % (self.vocab_size - 4)) + 3
                    ids.append(h)
        ids.append(self.eos_token_id)
        return ids


class TrainingManager:
    """Manages active fine-tuning jobs, pause/stop signals, and live telemetry callbacks."""

    def __init__(
        self,
        db_callback: Callable[[str, dict[str, Any]], None] | None = None,
        ws_broadcast: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.db_callback = db_callback
        self.ws_broadcast = ws_broadcast
        self._active_run_id: str | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._live_logs: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def active_run_id(self) -> str | None:
        return self._active_run_id if self.is_running() else None

    def get_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._live_logs[-limit:])

    def _emit_log(self, run_id: str, level: str, message: str) -> None:
        entry = {
            "ts": time.strftime("%H:%M:%S"),
            "run_id": run_id,
            "level": level,
            "message": message,
        }
        with self._lock:
            self._live_logs.append(entry)
            if len(self._live_logs) > 400:
                self._live_logs = self._live_logs[-400:]
        if self.ws_broadcast:
            self.ws_broadcast({"type": "log", "data": entry})

    def start_run(self, run_id: str, cfg: TrainJobConfig) -> None:
        if self.is_running():
            raise RuntimeError(f"Training run {self._active_run_id} is already active")
        self._stop_event.clear()
        self._pause_event.clear()
        self._active_run_id = run_id
        with self._lock:
            self._live_logs.clear()

        self._thread = threading.Thread(
            target=self._run_worker,
            args=(run_id, cfg),
            daemon=True,
            name=f"serverise-train-{run_id[:8]}",
        )
        self._thread.start()

    def pause_run(self) -> bool:
        if not self.is_running():
            return False
        self._pause_event.set()
        if self._active_run_id:
            self._emit_log(self._active_run_id, "WARN", "Training paused by operator.")
        return True

    def resume_run(self) -> bool:
        if not self.is_running():
            return False
        self._pause_event.clear()
        if self._active_run_id:
            self._emit_log(self._active_run_id, "INFO", "Training resumed.")
        return True

    def stop_run(self) -> bool:
        if not self.is_running():
            return False
        self._stop_event.set()
        self._pause_event.clear()
        if self._active_run_id:
            self._emit_log(self._active_run_id, "WARN", "Graceful stop requested; saving checkpoint...")
        return True

    def _load_model_for_training(self, run_id: str, cfg: TrainJobConfig, device: torch.device) -> tuple[nn.Module, bool]:
        """Load built-in or HuggingFace CausalLM and inject Blackwell QLoRA/FP8 adapters."""
        if cfg.model_source == "builtin":
            if "350m" in cfg.model_id:
                model = ServeriseMicroLM(vocab_size=32768, hidden_size=1024, num_layers=12, num_heads=16, intermediate_size=2816)
            else:
                model = ServeriseMicroLM(vocab_size=32768, hidden_size=768, num_layers=8, num_heads=12, intermediate_size=2048)
            model = model.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
            model, stats = inject_blackwell_lora(
                model,
                quant_mode=cfg.quant_mode,
                lora_rank=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                compute_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            )
            self._emit_log(
                run_id,
                "INFO",
                f"Loaded {cfg.model_id} [{cfg.quant_mode.upper()}] — {stats['adapted_layers']} LoRA layers, "
                f"{stats['trainable_params']:,} trainable params ({stats['total_params']:,} total).",
            )
            return model, True

        # Real HuggingFace CausalLM path
        from transformers import AutoModelForCausalLM

        self._emit_log(run_id, "INFO", f"Loading HuggingFace model from {cfg.model_path}...")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        hf_model = AutoModelForCausalLM.from_pretrained(
            cfg.model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        if cfg.gradient_checkpointing and hasattr(hf_model, "gradient_checkpointing_enable"):
            hf_model.gradient_checkpointing_enable()
        if hasattr(hf_model, "config"):
            hf_model.config.use_cache = False

        hf_model, stats = inject_blackwell_lora(
            hf_model,
            quant_mode=cfg.quant_mode,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            compute_dtype=dtype,
        )
        hf_model.to(device)
        self._emit_log(
            run_id,
            "INFO",
            f"Injected Blackwell {cfg.quant_mode.upper()} + FusedLoRA across {stats['adapted_layers']} projections "
            f"({stats['trainable_params']:,} trainable params).",
        )
        return hf_model, False

    def _run_worker(self, run_id: str, cfg: TrainJobConfig) -> None:
        monitor: HardwareMonitor = get_hardware_monitor()
        governor: AcousticGovernor = get_acoustic_governor()
        gov_info = governor.set_profile(cfg.acoustic_profile)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.backends.cuda.matmul.allow_tf32 = True

        self._emit_log(
            run_id,
            "INFO",
            f"Acoustic Governor [{cfg.acoustic_profile}] active: {gov_info['hardware_power_message']} "
            f"(CPU threads={gov_info['cpu_threads']}).",
        )

        model: nn.Module | None = None
        try:
            shard = PackedShardDataset(cfg.shard_dir)
            num_bins = len(shard)
            if num_bins == 0:
                raise RuntimeError("Packed dataset shard is empty.")

            # Split 90/10 train/val when >= 10 bins
            if num_bins >= 10:
                val_count = max(1, num_bins // 10)
                train_indices = list(range(0, num_bins - val_count))
                val_indices = list(range(num_bins - val_count, num_bins))
            else:
                train_indices = list(range(num_bins))
                val_indices = list(range(min(2, num_bins)))

            model, is_micro = self._load_model_for_training(run_id, cfg, device)
            trainable = [p for p in model.parameters() if p.requires_grad]
            if not trainable:
                raise RuntimeError("No trainable LoRA parameters found.")

            optimizer = (
                Paged8BitAdamW(trainable, lr=cfg.learning_rate, weight_decay=0.01)
                if cfg.use_8bit_adam
                else torch.optim.AdamW(trainable, lr=cfg.learning_rate, weight_decay=0.01)
            )
            criterion = ChunkedVocabCrossEntropy(chunk_size=cfg.chunk_size, ignore_index=-100)

            steps_per_epoch = max(1, math.ceil(len(train_indices) / max(1, cfg.micro_batch_size * cfg.grad_accum_steps)))
            total_steps = min(cfg.max_steps, steps_per_epoch * cfg.epochs)
            if total_steps < 1:
                total_steps = 1

            self._emit_log(
                run_id,
                "INFO",
                f"Starting training: {len(train_indices)} packed bins ({shard.manifest.get('packing_efficiency_pct', 0)}% density), "
                f"{total_steps} optimizer steps on {device}.",
            )

            if self.db_callback:
                self.db_callback(
                    "run_status",
                    {"run_id": run_id, "status": "running", "total_steps": total_steps},
                )

            model.train()
            cursor = 0
            best_val_loss = float("inf")
            final_loss = 0.0
            peak_vram_mb = 0.0
            t_start_all = time.perf_counter()

            for step in range(1, total_steps + 1):
                while self._pause_event.is_set() and not self._stop_event.is_set():
                    time.sleep(0.25)
                if self._stop_event.is_set():
                    break

                step_t0 = time.perf_counter()
                # Cosine LR warmup
                warmup = max(1, int(total_steps * 0.08))
                if step <= warmup:
                    lr_now = cfg.learning_rate * (step / warmup)
                else:
                    prog = (step - warmup) / max(1, total_steps - warmup)
                    lr_now = cfg.learning_rate * max(0.08, 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                step_tokens = 0

                for _ in range(cfg.grad_accum_steps):
                    batch_idx = [
                        train_indices[(cursor + k) % len(train_indices)]
                        for k in range(cfg.micro_batch_size)
                    ]
                    cursor = (cursor + cfg.micro_batch_size) % len(train_indices)

                    x_ids, y_lbl, doc_ids = shard.get_batch(batch_idx, device)
                    inp = x_ids[:, :-1]
                    tgt = y_lbl[:, 1:]
                    d_inp = doc_ids[:, :-1]

                    step_tokens += int((tgt != -100).sum().item())
                    attn_mask = build_packed_attention_mask(d_inp) if is_micro else None

                    if is_micro:
                        hidden = model.forward_hidden(
                            inp, attn_mask=attn_mask, gradient_checkpointing=cfg.gradient_checkpointing
                        )
                        lm_head = model.lm_head
                        loss = criterion(hidden, lm_head.weight, tgt, lm_head.bias)
                    else:
                        # Use transformer backbone + Serverise ChunkedVocabCrossEntropy (skip full [B*S, V] logits!)
                        backbone = getattr(model, "model", None) or getattr(model, "transformer", None)
                        lm_head = model.get_output_embeddings()
                        if backbone is not None and lm_head is not None:
                            out = backbone(input_ids=inp, use_cache=False)
                            hidden = out.last_hidden_state
                            loss = criterion(hidden, lm_head.weight, tgt, getattr(lm_head, "bias", None))
                        else:
                            out = model(input_ids=inp, labels=tgt, use_cache=False)
                            loss = out.loss

                    scaled_loss = loss / float(cfg.grad_accum_steps)
                    scaled_loss.backward()
                    accum_loss += float(loss.detach().item()) / float(cfg.grad_accum_steps)

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                optimizer.step()

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
                    peak_vram_mb = max(peak_vram_mb, vram_mb)
                else:
                    vram_mb = 0.0

                # Acoustic thermal duty pacing
                cooldown_ms = governor.step_cooldown(check_interval_ok=(step % 2 == 0))
                step_dt = max(1e-4, time.perf_counter() - step_t0)
                tok_per_sec = round(step_tokens / step_dt, 1)
                final_loss = accum_loss

                # Periodic validation
                val_loss: float | None = None
                if step == 1 or step % cfg.eval_interval == 0 or step == total_steps:
                    model.eval()
                    with torch.no_grad():
                        vx, vy, vd = shard.get_batch(val_indices[: cfg.micro_batch_size], device)
                        vinp, vtgt, vd_inp = vx[:, :-1], vy[:, 1:], vd[:, :-1]
                        if is_micro:
                            vh = model.forward_hidden(vinp, attn_mask=build_packed_attention_mask(vd_inp))
                            vloss = criterion(vh, model.lm_head.weight, vtgt, model.lm_head.bias)
                        else:
                            backbone = getattr(model, "model", None) or getattr(model, "transformer", None)
                            lm_head = model.get_output_embeddings()
                            if backbone is not None and lm_head is not None:
                                vout = backbone(input_ids=vinp, use_cache=False)
                                vloss = criterion(
                                    vout.last_hidden_state, lm_head.weight, vtgt, getattr(lm_head, "bias", None)
                                )
                            else:
                                vloss = model(input_ids=vinp, labels=vtgt, use_cache=False).loss
                        val_loss = round(float(vloss.item()), 4)
                        best_val_loss = min(best_val_loss, val_loss)
                    model.train()

                hw = monitor.get_status()
                metric_payload = {
                    "run_id": run_id,
                    "step": step,
                    "total_steps": total_steps,
                    "loss": round(accum_loss, 4),
                    "val_loss": val_loss,
                    "lr": round(lr_now, 7),
                    "grad_norm": round(grad_norm, 3),
                    "tokens_per_sec": tok_per_sec,
                    "vram_mb": vram_mb,
                    "temp_c": hw.temp_c,
                    "power_w": hw.power_w,
                    "fan_pct": hw.fan_pct,
                    "cooldown_ms": cooldown_ms,
                    "step_ms": round(step_dt * 1000.0, 1),
                }
                if self.db_callback:
                    self.db_callback("metric", metric_payload)
                if self.ws_broadcast:
                    self.ws_broadcast({"type": "train_metric", "data": metric_payload})

                if step == 1 or step % 5 == 0 or step == total_steps:
                    val_str = f" | val={val_loss:.4f}" if val_loss is not None else ""
                    self._emit_log(
                        run_id,
                        "INFO",
                        f"Step {step}/{total_steps} | loss={accum_loss:.4f}{val_str} | "
                        f"{tok_per_sec:.0f} tok/s | VRAM={vram_mb:.0f} MB | "
                        f"{hw.temp_c or '--'}°C / {hw.power_w or '--'}W | pause={cooldown_ms}ms",
                    )

            # Save adapter checkpoint
            ckpt_dir = save_lora_adapter(
                model,
                CHECKPOINTS_DIR / run_id,
                {
                    "lora_rank": cfg.lora_rank,
                    "lora_alpha": cfg.lora_alpha,
                    "quant_mode": cfg.quant_mode,
                    "model_id": cfg.model_id,
                },
            )
            status = "stopped" if self._stop_event.is_set() else "completed"
            elapsed_s = round(time.perf_counter() - t_start_all, 1)
            self._emit_log(
                run_id,
                "INFO",
                f"Run {status} in {elapsed_s}s. Adapter saved to {ckpt_dir}",
            )
            if self.db_callback:
                self.db_callback(
                    "run_complete",
                    {
                        "run_id": run_id,
                        "status": status,
                        "final_loss": round(final_loss, 4),
                        "best_val_loss": round(best_val_loss, 4) if best_val_loss < float("inf") else None,
                        "peak_vram_mb": peak_vram_mb,
                        "checkpoint_dir": str(ckpt_dir),
                        "elapsed_s": elapsed_s,
                    },
                )
            if self.ws_broadcast:
                self.ws_broadcast(
                    {"type": "run_status", "data": {"run_id": run_id, "status": status, "checkpoint_dir": str(ckpt_dir)}}
                )

        except Exception as exc:
            self._emit_log(run_id, "ERROR", f"Training failed: {exc}")
            if self.db_callback:
                self.db_callback("run_complete", {"run_id": run_id, "status": "failed", "error": str(exc)})
            if self.ws_broadcast:
                self.ws_broadcast({"type": "run_status", "data": {"run_id": run_id, "status": "failed", "error": str(exc)}})
        finally:
            governor.restore()
            if model is not None:
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._active_run_id = None
