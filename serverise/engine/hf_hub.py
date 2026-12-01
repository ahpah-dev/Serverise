"""Native Hugging Face Hub search, repo inspection, and resumable background downloader."""

from __future__ import annotations

import shutil
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from huggingface_hub import HfApi, hf_hub_download

from .. import config
from .model_loader import discover_local_models

CURATED_HF_MODELS: list[dict[str, Any]] = [
    {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "author": "Qwen",
        "params_label": "3.1B",
        "recommended_quant": "FP8 / INT4",
        "pipeline_tag": "text-generation",
        "description": "Fast, crisp instruction & SQL model. Ideal 12 GB Blackwell daily driver.",
        "downloads": 0,
        "likes": 0,
    },
    {
        "repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "author": "Qwen",
        "params_label": "3.1B",
        "recommended_quant": "FP8 / INT4",
        "pipeline_tag": "text-generation",
        "description": "Code, SQL, and structured JSON fine-tuning specialist.",
        "downloads": 0,
        "likes": 0,
    },
    {
        "repo_id": "Qwen/Qwen3-4B",
        "author": "Qwen",
        "params_label": "4.0B",
        "recommended_quant": "INT4 / FP8",
        "pipeline_tag": "text-generation",
        "description": "Qwen3 4B dense reasoning & instruction model tuned for 12 GB GPUs.",
        "downloads": 0,
        "likes": 0,
    },
    {
        "repo_id": "tvall43/Qwen3.5-4B-heretic",
        "author": "tvall43",
        "params_label": "4.0B",
        "recommended_quant": "INT4",
        "pipeline_tag": "text-generation",
        "description": "Qwen3.5 4B hybrid DeltaNet + Full-Attention checkpoint with full GGUF v3 export support.",
        "downloads": 0,
        "likes": 0,
    },
    {
        "repo_id": "meta-llama/Llama-3.2-3B-Instruct",
        "author": "meta-llama",
        "params_label": "3.2B",
        "recommended_quant": "FP8 / INT4",
        "pipeline_tag": "text-generation",
        "description": "Meta Llama 3.2 3B (requires Hugging Face access token).",
        "downloads": 0,
        "likes": 0,
    },
    {
        "repo_id": "google/gemma-3-4b-it",
        "author": "google",
        "params_label": "4.0B",
        "recommended_quant": "INT4",
        "pipeline_tag": "image-text-to-text",
        "description": "Google Gemma 3 4B Instruct (requires HF license acceptance).",
        "downloads": 0,
        "likes": 0,
    },
    {
        "repo_id": "microsoft/Phi-4-mini-instruct",
        "author": "microsoft",
        "params_label": "3.8B",
        "recommended_quant": "FP8 / INT4",
        "pipeline_tag": "text-generation",
        "description": "Compact 3.8B reasoning & function-calling model from Microsoft.",
        "downloads": 0,
        "likes": 0,
    },
    {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "author": "Qwen",
        "params_label": "7.6B",
        "recommended_quant": "INT4",
        "pipeline_tag": "text-generation",
        "description": "7B flagship QLoRA fit on 12 GB RTX 5070 using Serverise Chunked CE + 8-bit AdamW.",
        "downloads": 0,
        "likes": 0,
    },
]

_ALLOW_EXTS = (".safetensors", ".json", ".txt", ".model", ".tiktoken", ".py", ".jinja")
_SKIP_PREFIXES = ("original/", ".git", "flax_", "tf_", "rust_", "onnx/")
_SKIP_EXTS = (".gguf", ".onnx", ".tflite", ".msgpack", ".h5", ".ot", ".md", ".png", ".jpg", ".gif")


def _should_download_file(rfilename: str) -> bool:
    low = rfilename.lower()
    if low.startswith(_SKIP_PREFIXES) or low.endswith(_SKIP_EXTS):
        return False
    if low == "pytorch_model.bin" or low.endswith(".bin"):
        # Allow .bin only if needed (filtered dynamically when safetensors exist)
        return True
    return low.endswith(_ALLOW_EXTS)


def _local_downloaded_ids() -> set[str]:
    local = discover_local_models()
    ids: set[str] = set()
    for m in local:
        ids.add(m.id.lower())
        ids.add(m.id.replace("--", "/").lower())
    return ids


def search_hf_hub(
    query: str = "",
    limit: int = 18,
    token: str | None = None,
) -> dict[str, Any]:
    """Search Hugging Face Hub for Safetensors CausalLMs or return curated Blackwell-ready picks."""
    downloaded_ids = _local_downloaded_ids()
    q = query.strip()

    if not q:
        items = []
        for entry in CURATED_HF_MODELS:
            items.append(
                {
                    **entry,
                    "curated": True,
                    "downloaded": entry["repo_id"].lower() in downloaded_ids,
                }
            )
        return {"query": "", "results": items, "source": "curated"}

    api = HfApi(token=token or None)
    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    # Exact repo_id match first when query contains '/'
    if "/" in q and " " not in q:
        try:
            info = api.model_info(q, files_metadata=False, token=token or None)
            if info and info.id:
                seen.add(info.id)
                results.append(
                    {
                        "repo_id": info.id,
                        "author": info.author or info.id.split("/")[0],
                        "params_label": "HF Repo",
                        "recommended_quant": "INT4 / FP8",
                        "pipeline_tag": getattr(info, "pipeline_tag", None) or "text-generation",
                        "description": f"Exact match · {', '.join((info.tags or [])[:5])}",
                        "downloads": int(getattr(info, "downloads", 0) or 0),
                        "likes": int(getattr(info, "likes", 0) or 0),
                        "gated": bool(getattr(info, "gated", False)),
                        "curated": False,
                        "downloaded": info.id.lower() in downloaded_ids,
                    }
                )
        except Exception:
            pass

    models = api.list_models(
        search=q,
        filter="safetensors",
        sort="downloads",
        direction=-1,
        limit=limit,
        expand=["downloads", "likes", "tags", "pipeline_tag", "gated"],
    )
    for m in models:
        if m.id in seen:
            continue
        tags = list(getattr(m, "tags", None) or [])
        if "gguf" in tags and "safetensors" not in tags:
            continue
        seen.add(m.id)
        results.append(
            {
                "repo_id": m.id,
                "author": m.id.split("/")[0] if "/" in m.id else "community",
                "params_label": "Safetensors",
                "recommended_quant": "INT4 / FP8",
                "pipeline_tag": getattr(m, "pipeline_tag", None) or "text-generation",
                "description": ", ".join(tags[:5]) if tags else "Hugging Face Safetensors model",
                "downloads": int(getattr(m, "downloads", 0) or 0),
                "likes": int(getattr(m, "likes", 0) or 0),
                "gated": bool(getattr(m, "gated", False)),
                "curated": False,
                "downloaded": m.id.lower() in downloaded_ids,
            }
        )

    return {"query": q, "results": results, "source": "huggingface_hub"}


@dataclass
class DownloadState:
    repo_id: str
    status: str  # queued | downloading | completed | cancelled | failed
    local_dir: str
    total_bytes: int
    downloaded_bytes: int
    pct: float
    current_file: str
    files_done: int
    files_total: int
    speed_mbps: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HFDownloadManager:
    """Manages non-blocking Hugging Face Hub downloads into Serverise/models/ with live progress."""

    def __init__(self, ws_broadcast: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.ws_broadcast = ws_broadcast
        self._lock = threading.Lock()
        self._jobs: dict[str, DownloadState] = {}
        self._cancel_flags: dict[str, threading.Event] = {}

    def list_downloads(self) -> list[dict[str, Any]]:
        with self._lock:
            return [st.to_dict() for st in self._jobs.values()]

    def _emit(self, st: DownloadState) -> None:
        if self.ws_broadcast:
            self.ws_broadcast({"type": "hf_download", "data": st.to_dict()})

    def start_download(
        self,
        repo_id: str,
        token: str | None = None,
        revision: str = "main",
    ) -> dict[str, Any]:
        clean_repo = repo_id.strip()
        if "/" not in clean_repo:
            raise ValueError("Repository ID must be in 'owner/model-name' format.")

        with self._lock:
            existing = self._jobs.get(clean_repo)
            if existing and existing.status in ("queued", "downloading"):
                return existing.to_dict()

            slug = clean_repo.replace("/", "--")
            target_dir = config.MODELS_DIR / slug
            cancel_ev = threading.Event()
            self._cancel_flags[clean_repo] = cancel_ev
            st = DownloadState(
                repo_id=clean_repo,
                status="queued",
                local_dir=str(target_dir),
                total_bytes=0,
                downloaded_bytes=0,
                pct=0.0,
                current_file="Inspecting repository...",
                files_done=0,
                files_total=0,
                speed_mbps=0.0,
            )
            self._jobs[clean_repo] = st

        self._emit(st)
        t = threading.Thread(
            target=self._worker,
            args=(clean_repo, target_dir, revision, token or None, cancel_ev),
            daemon=True,
            name=f"hf-dl-{clean_repo[:20]}",
        )
        t.start()
        return st.to_dict()

    def cancel_download(self, repo_id: str) -> bool:
        ev = self._cancel_flags.get(repo_id.strip())
        if not ev:
            return False
        ev.set()
        return True

    def _worker(
        self,
        repo_id: str,
        target_dir: Path,
        revision: str,
        token: str | None,
        cancel_ev: threading.Event,
    ) -> None:
        try:
            api = HfApi(token=token)
            info = api.model_info(repo_id, revision=revision, files_metadata=True, token=token)
            siblings = list(info.siblings or [])

            has_safetensors = any(s.rfilename.lower().endswith(".safetensors") for s in siblings)
            files_to_get: list[tuple[str, int]] = []
            for s in siblings:
                fn = s.rfilename
                if not _should_download_file(fn):
                    continue
                if has_safetensors and fn.lower().endswith(".bin"):
                    continue
                files_to_get.append((fn, int(getattr(s, "size", 0) or 0)))

            if not any(fn.lower().endswith((".safetensors", ".bin")) for fn, _ in files_to_get):
                raise RuntimeError(
                    "Repository has no .safetensors or .bin weights (GGUF-only repos cannot be fine-tuned)."
                )
            if not any(Path(fn).name == "config.json" for fn, _ in files_to_get):
                raise RuntimeError("Repository is missing config.json.")

            target_dir.mkdir(parents=True, exist_ok=True)
            total_bytes = sum(sz for _, sz in files_to_get)
            with self._lock:
                st = self._jobs[repo_id]
                st.status = "downloading"
                st.total_bytes = total_bytes
                st.files_total = len(files_to_get)
                st.current_file = files_to_get[0][0]
            self._emit(st)

            completed_bytes = 0
            t_start = time.perf_counter()

            for idx, (rfilename, fsize) in enumerate(files_to_get):
                if cancel_ev.is_set():
                    with self._lock:
                        st.status = "cancelled"
                        st.current_file = "Cancelled"
                    self._emit(st)
                    return

                with self._lock:
                    st.current_file = rfilename
                self._emit(st)

                done_flag = threading.Event()

                def _watch_progress(base_bytes: int, expected_size: int) -> None:
                    while not done_flag.is_set() and not cancel_ev.is_set():
                        partial = 0
                        # Sum partial bytes in target_dir/.cache/huggingface/download if present
                        dl_cache = target_dir / ".cache" / "huggingface" / "download"
                        if dl_cache.exists():
                            for p in dl_cache.rglob("*.incomplete"):
                                try:
                                    partial += p.stat().st_size
                                except Exception:
                                    pass
                        now_bytes = min(total_bytes, base_bytes + min(expected_size, partial))
                        dt = max(0.2, time.perf_counter() - t_start)
                        with self._lock:
                            st.downloaded_bytes = now_bytes
                            st.pct = round((now_bytes / total_bytes) * 100.0, 1) if total_bytes > 0 else 0.0
                            st.speed_mbps = round((now_bytes / (1024**2)) / dt, 2)
                        self._emit(st)
                        done_flag.wait(0.6)

                watcher = threading.Thread(
                    target=_watch_progress, args=(completed_bytes, fsize), daemon=True
                )
                watcher.start()
                try:
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=rfilename,
                        revision=revision,
                        local_dir=str(target_dir),
                        token=token,
                    )
                finally:
                    done_flag.set()
                    watcher.join(timeout=1.0)

                completed_bytes += fsize
                dt = max(0.1, time.perf_counter() - t_start)
                with self._lock:
                    st.files_done = idx + 1
                    st.downloaded_bytes = completed_bytes
                    st.pct = round((completed_bytes / total_bytes) * 100.0, 1) if total_bytes > 0 else 100.0
                    st.speed_mbps = round((completed_bytes / (1024**2)) / dt, 2)
                self._emit(st)

            with self._lock:
                st.status = "completed"
                st.pct = 100.0
                st.downloaded_bytes = total_bytes
                st.current_file = "Ready for fine-tuning"
            self._emit(st)

        except Exception as exc:
            with self._lock:
                st = self._jobs[repo_id]
                st.status = "failed"
                st.error = str(exc)
                st.current_file = "Failed"
            self._emit(st)


def delete_local_model_dir(model_id: str) -> bool:
    """Delete a downloaded model folder inside Serverise/models/ safely."""
    models_root = config.MODELS_DIR.resolve()
    candidates = [
        (models_root / model_id).resolve(),
        (models_root / model_id.replace("/", "--")).resolve(),
    ]
    for target in candidates:
        if models_root in target.parents and target.is_dir():
            shutil.rmtree(target)
            return True
    return False
