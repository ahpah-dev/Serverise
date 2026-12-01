"""FastAPI backend exposing GPU telemetry, Whisper Governor, SQL dataset studio, training, benchmarks & eval."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import EXPORTS_DIR, FRONTEND_DIST_DIR, UPLOADS_DIR, ensure_directories
from ..db import (
    build_dataset_shard,
    ensure_sample_databases,
    get_metadata_store,
    introspect_connection,
    preview_sql_query,
)
from ..engine import estimate_vram_budget, get_acoustic_governor, get_hardware_monitor
from ..engine.benchmark import run_blackwell_benchmark
from ..engine.eval_export import evaluate_adapter_prompt, export_run_adapter
from ..engine.gguf_export import GGML_TYPE_NAMES, QUANT_PRESETS, export_run_gguf, resolve_quant_spec
from ..engine.hf_hub import HFDownloadManager, delete_local_model_dir, search_hf_hub
from ..engine.model_loader import discover_local_models
from ..engine.trainer import TrainJobConfig, TrainingManager


# --- Pydantic Request Schemas ---
class AcousticProfileRequest(BaseModel):
    profile_id: str


class ConnectionCreateRequest(BaseModel):
    name: str
    db_type: str = "sqlite"
    uri_or_path: str
    description: str = ""


class SQLPreviewRequest(BaseModel):
    sql: str
    limit: int = 25


class DatasetBuildRequest(BaseModel):
    name: str
    connection_id: str
    sql_query: str
    template_format: str = "chatml"
    system_template: str = "You are an enterprise AI engineering assistant."
    user_template: str
    assistant_template: str
    tokenizer_id: str = "builtin-hash-32k"
    max_seq_len: int = 512
    max_rows: int = 5000


class VRAMEstimateRequest(BaseModel):
    param_billions: float = 4.0
    quant_mode: str = "int4"
    lora_rank: int = 16
    micro_batch_size: int = 2
    seq_len: int = 1024
    vocab_size: int = 151936
    hidden_size: int = 2560
    num_layers: int = 36
    chunk_size: int = 512
    use_8bit_adam: bool = True


class TrainStartRequest(BaseModel):
    name: str
    dataset_id: str
    model_id: str
    model_path: str
    model_source: str = "builtin"
    quant_mode: str = "int4"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    learning_rate: float = 2e-4
    epochs: int = 2
    max_steps: int = 60
    micro_batch_size: int = 2
    grad_accum_steps: int = 2
    chunk_size: int = 512
    use_8bit_adam: bool = True
    gradient_checkpointing: bool = True
    acoustic_profile: str = "whisper"
    eval_interval: int = 15


class BenchmarkRequest(BaseModel):
    hidden_size: int = 2048
    num_layers: int = 6
    vocab_size: int = 128000
    seq_len: int = 1024
    batch_size: int = 2
    lora_rank: int = 16
    steps: int = 5
    acoustic_profile: str = "balanced"


class EvalRequest(BaseModel):
    run_id: str
    prompt: str
    expected_output: str = ""
    max_new_tokens: int = 64


class ExportRequest(BaseModel):
    run_id: str
    export_name: str | None = None


class GGUFExportRequest(BaseModel):
    run_id: str
    export_name: str | None = None
    preset: str = "Q4_K_M_CUSTOM"
    attention_quant: str | None = None
    mlp_quant: str | None = None
    embed_quant: str | None = None
    head_quant: str | None = None
    norm_quant: str | None = None


class HFDownloadRequest(BaseModel):
    repo_id: str
    hf_token: str | None = None
    revision: str = "main"


class HFCancelRequest(BaseModel):
    repo_id: str


class ConnectionHub:
    """Manages active WebSocket subscribers and thread-safe async broadcasts."""

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    def broadcast_threadsafe(self, payload: dict[str, Any]) -> None:
        if self.loop is None or not self.clients:
            return
        msg = json.dumps(payload)

        async def _send_all():
            dead = []
            for client in list(self.clients):
                try:
                    await client.send_text(msg)
                except Exception:
                    dead.append(client)
            for d in dead:
                self.clients.discard(d)

        try:
            asyncio.run_coroutine_threadsafe(_send_all(), self.loop)
        except Exception:
            pass


def create_app() -> FastAPI:
    ensure_directories()
    store = get_metadata_store()
    ensure_sample_databases(store)
    monitor = get_hardware_monitor()
    governor = get_acoustic_governor()
    governor.apply_environment_policy()

    ws_hub = ConnectionHub()

    def _on_trainer_event(kind: str, payload: dict[str, Any]) -> None:
        if kind == "metric":
            store.insert_metric(payload)
        elif kind == "run_status":
            store.update_run_status(payload["run_id"], payload)
        elif kind == "run_complete":
            store.update_run_status(payload["run_id"], payload)

    trainer = TrainingManager(db_callback=_on_trainer_event, ws_broadcast=ws_hub.broadcast_threadsafe)
    hf_downloader = HFDownloadManager(ws_broadcast=ws_hub.broadcast_threadsafe)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ws_hub.set_loop(asyncio.get_running_loop())
        stop_flag = False

        async def _telemetry_loop():
            while not stop_flag:
                try:
                    hw = monitor.get_status().to_dict()
                    ws_hub.broadcast_threadsafe(
                        {
                            "type": "hardware",
                            "data": hw,
                            "active_run_id": trainer.active_run_id(),
                        }
                    )
                except Exception:
                    pass
                await asyncio.sleep(1.5)

        task = asyncio.create_task(_telemetry_loop())
        try:
            yield
        finally:
            stop_flag = True
            task.cancel()
            governor.restore()

    app = FastAPI(title="Serverise API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Health & Hardware ---
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": "Serverise",
            "version": "0.1.0",
            "active_run_id": trainer.active_run_id(),
        }

    @app.get("/api/hardware")
    def hardware_status() -> dict[str, Any]:
        return monitor.get_status().to_dict()

    @app.get("/api/acoustic")
    def get_acoustic() -> dict[str, Any]:
        return governor.get_state()

    @app.post("/api/acoustic/profile")
    def set_acoustic(req: AcousticProfileRequest) -> dict[str, Any]:
        try:
            res = governor.set_profile(req.profile_id)
            return {"ok": True, **res, **governor.get_state()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- Databases & SQL Studio ---
    @app.get("/api/databases")
    def list_databases() -> list[dict[str, Any]]:
        return store.list_connections()

    @app.post("/api/databases")
    def add_database(req: ConnectionCreateRequest) -> dict[str, Any]:
        try:
            introspect_connection(req.db_type, req.uri_or_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Connection verification failed: {exc}")
        return store.upsert_connection(
            name=req.name,
            db_type=req.db_type,
            uri_or_path=req.uri_or_path,
            description=req.description,
        )

    @app.post("/api/databases/upload")
    async def upload_database(
        file: UploadFile = File(...),
        name: str = Form(""),
    ) -> dict[str, Any]:
        orig_name = Path(file.filename or "database.db").name
        ext = Path(orig_name).suffix.lower()
        ext_to_type = {
            ".db": "sqlite",
            ".sqlite": "sqlite",
            ".sqlite3": "sqlite",
            ".duckdb": "duckdb",
            ".ddb": "duckdb",
            ".parquet": "duckdb",
            ".jsonl": "duckdb",
            ".ndjson": "duckdb",
            ".json": "duckdb",
            ".csv": "duckdb",
        }
        if ext not in ext_to_type:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported database/data extension '{ext}'. Supported: {', '.join(sorted(ext_to_type.keys()))}",
            )

        db_type = ext_to_type[ext]
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        safe_stem = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in Path(orig_name).stem) or "uploaded_db"
        dest = UPLOADS_DIR / f"{safe_stem}_{uuid.uuid4().hex[:8]}{ext}"

        try:
            with dest.open("wb") as out_f:
                while chunk := await file.read(1024 * 1024):
                    out_f.write(chunk)
            schema = introspect_connection(db_type, str(dest))
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Uploaded file failed database verification: {exc}")
        finally:
            await file.close()

        conn_name = name.strip() or orig_name
        size_kb = max(1, dest.stat().st_size // 1024)
        created = store.upsert_connection(
            name=conn_name,
            db_type=db_type,
            uri_or_path=str(dest),
            description=f"Uploaded {orig_name} ({size_kb:,} KB, {len(schema['tables'])} table(s))",
        )
        return {**created, "tables": schema["tables"]}

    @app.delete("/api/databases/{conn_id}")
    def remove_database(conn_id: str) -> dict[str, Any]:
        ok = store.delete_connection(conn_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Connection not found")
        return {"deleted": True}

    @app.get("/api/databases/{conn_id}/schema")
    def get_db_schema(conn_id: str) -> dict[str, Any]:
        conn = store.get_connection(conn_id)
        if not conn:
            raise HTTPException(status_code=404, detail="Connection not found")
        try:
            return introspect_connection(conn["db_type"], conn["uri_or_path"])
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/databases/{conn_id}/preview")
    def preview_db_sql(conn_id: str, req: SQLPreviewRequest) -> dict[str, Any]:
        conn = store.get_connection(conn_id)
        if not conn:
            raise HTTPException(status_code=404, detail="Connection not found")
        try:
            return preview_sql_query(conn["db_type"], conn["uri_or_path"], req.sql, limit=req.limit)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- Datasets ---
    @app.get("/api/datasets")
    def list_datasets() -> list[dict[str, Any]]:
        return store.list_datasets()

    @app.post("/api/datasets")
    def build_dataset(req: DatasetBuildRequest) -> dict[str, Any]:
        conn = store.get_connection(req.connection_id)
        if not conn:
            raise HTTPException(status_code=404, detail="Database connection not found")
        try:
            built = build_dataset_shard(
                dataset_id=None,
                db_type=conn["db_type"],
                uri_or_path=conn["uri_or_path"],
                sql_query=req.sql_query,
                template_format=req.template_format,
                system_template=req.system_template,
                user_template=req.user_template,
                assistant_template=req.assistant_template,
                tokenizer_id=req.tokenizer_id,
                max_seq_len=req.max_seq_len,
                max_rows=req.max_rows,
            )
            stats = built["stats"]
            record = store.create_dataset(
                {
                    "id": built["dataset_id"],
                    "name": req.name,
                    "connection_id": req.connection_id,
                    "sql_query": req.sql_query,
                    "template_format": req.template_format,
                    "system_template": req.system_template,
                    "user_template": req.user_template,
                    "assistant_template": req.assistant_template,
                    "tokenizer_id": req.tokenizer_id,
                    "max_seq_len": req.max_seq_len,
                    "num_examples": stats["num_examples"],
                    "num_packed_bins": stats["num_packed_bins"],
                    "packing_efficiency_pct": stats["packing_efficiency_pct"],
                    "total_real_tokens": stats["total_real_tokens"],
                    "shard_dir": stats["shard_dir"],
                }
            )
            return {**record, "sample_previews": built["sample_previews"], "length_summary": built["length_summary"]}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/datasets/{dataset_id}")
    def delete_dataset(dataset_id: str) -> dict[str, Any]:
        if not store.delete_dataset(dataset_id):
            raise HTTPException(status_code=404, detail="Dataset not found")
        return {"deleted": True}

    # --- Models & VRAM Planner ---
    @app.get("/api/models")
    def list_models() -> list[dict[str, Any]]:
        return [m.to_dict() for m in discover_local_models()]

    @app.get("/api/models/hf-search")
    def hf_search(q: str = "", limit: int = 18) -> dict[str, Any]:
        try:
            return search_hf_hub(query=q, limit=limit)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Hugging Face Hub search failed: {exc}")

    @app.get("/api/models/downloads")
    def hf_downloads() -> list[dict[str, Any]]:
        return hf_downloader.list_downloads()

    @app.post("/api/models/download")
    def hf_start_download(req: HFDownloadRequest) -> dict[str, Any]:
        try:
            return hf_downloader.start_download(
                repo_id=req.repo_id, token=req.hf_token, revision=req.revision
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/models/download/cancel")
    def hf_cancel_download(req: HFCancelRequest) -> dict[str, Any]:
        return {"cancelled": hf_downloader.cancel_download(req.repo_id)}

    @app.delete("/api/models/{model_id:path}")
    def delete_local_model(model_id: str) -> dict[str, Any]:
        if not delete_local_model_dir(model_id):
            raise HTTPException(status_code=404, detail="Local model folder not found in Serverise/models")
        return {"deleted": True}

    @app.post("/api/models/vram-estimate")
    def vram_estimate(req: VRAMEstimateRequest) -> dict[str, Any]:
        hw = monitor.get_status()
        total_vram = hw.vram_total_mb if hw.vram_total_mb > 0 else 12227.0
        return estimate_vram_budget(
            param_billions=req.param_billions,
            quant_mode=req.quant_mode,
            lora_rank=req.lora_rank,
            micro_batch_size=req.micro_batch_size,
            seq_len=req.seq_len,
            vocab_size=req.vocab_size,
            hidden_size=req.hidden_size,
            num_layers=req.num_layers,
            chunk_size=req.chunk_size,
            use_8bit_adam=req.use_8bit_adam,
            device_vram_mb=total_vram,
        )

    # --- Training Runs ---
    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        return store.list_runs()

    @app.get("/api/runs/logs")
    def get_run_logs() -> list[dict[str, Any]]:
        return trainer.get_logs()

    @app.post("/api/runs")
    def start_training(req: TrainStartRequest) -> dict[str, Any]:
        if trainer.is_running():
            raise HTTPException(status_code=409, detail="Another training run is currently active.")
        ds = store.get_dataset(req.dataset_id)
        if not ds:
            raise HTTPException(status_code=404, detail="Dataset not found")

        run_rec = store.create_run(req.model_dump())
        cfg = TrainJobConfig(
            dataset_id=req.dataset_id,
            shard_dir=ds["shard_dir"],
            model_id=req.model_id,
            model_path=req.model_path,
            model_source=req.model_source,
            quant_mode=req.quant_mode,
            lora_rank=req.lora_rank,
            lora_alpha=req.lora_alpha,
            lora_dropout=req.lora_dropout,
            learning_rate=req.learning_rate,
            epochs=req.epochs,
            max_steps=req.max_steps,
            micro_batch_size=req.micro_batch_size,
            grad_accum_steps=req.grad_accum_steps,
            chunk_size=req.chunk_size,
            use_8bit_adam=req.use_8bit_adam,
            gradient_checkpointing=req.gradient_checkpointing,
            acoustic_profile=req.acoustic_profile,
            eval_interval=req.eval_interval,
        )
        trainer.start_run(run_rec["id"], cfg)
        return run_rec

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run = store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        return {**run, "metrics": store.get_run_metrics(run_id)}

    @app.get("/api/runs/{run_id}/metrics")
    def get_run_metrics(run_id: str) -> list[dict[str, Any]]:
        return store.get_run_metrics(run_id)

    @app.post("/api/runs/{run_id}/pause")
    def pause_run(run_id: str) -> dict[str, Any]:
        if trainer.active_run_id() != run_id:
            raise HTTPException(status_code=400, detail="Run is not currently active")
        return {"paused": trainer.pause_run()}

    @app.post("/api/runs/{run_id}/resume")
    def resume_run(run_id: str) -> dict[str, Any]:
        if trainer.active_run_id() != run_id:
            raise HTTPException(status_code=400, detail="Run is not currently active")
        return {"resumed": trainer.resume_run()}

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: str) -> dict[str, Any]:
        if trainer.active_run_id() != run_id:
            raise HTTPException(status_code=400, detail="Run is not currently active")
        return {"stopping": trainer.stop_run()}

    # --- Benchmarks ---
    @app.get("/api/benchmarks")
    def list_benchmarks() -> list[dict[str, Any]]:
        return store.list_benchmarks()

    @app.post("/api/benchmarks/run")
    def execute_benchmark(req: BenchmarkRequest) -> dict[str, Any]:
        if trainer.is_running():
            raise HTTPException(status_code=409, detail="Stop active training run before benchmarking GPU.")
        payload = run_blackwell_benchmark(
            hidden_size=req.hidden_size,
            num_layers=req.num_layers,
            vocab_size=req.vocab_size,
            seq_len=req.seq_len,
            batch_size=req.batch_size,
            lora_rank=req.lora_rank,
            steps=req.steps,
            acoustic_profile=req.acoustic_profile,
        )
        return store.save_benchmark(payload)

    # --- Evaluation & Export ---
    @app.get("/api/eval")
    def list_evals(run_id: str | None = None) -> list[dict[str, Any]]:
        return store.list_eval_results(run_id=run_id)

    @app.post("/api/eval")
    def run_eval(req: EvalRequest) -> dict[str, Any]:
        run = store.get_run(req.run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        try:
            res = evaluate_adapter_prompt(run, req.prompt, max_new_tokens=req.max_new_tokens)
            return store.save_eval_result(
                {
                    "run_id": req.run_id,
                    "prompt": req.prompt,
                    "expected_output": req.expected_output,
                    **res,
                }
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/export")
    def export_adapter(req: ExportRequest) -> dict[str, Any]:
        run = store.get_run(req.run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        try:
            return export_run_adapter(run, export_name=req.export_name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/export/quant-presets")
    def list_gguf_quant_presets() -> dict[str, Any]:
        return {
            "presets": [{"id": k, **v} for k, v in QUANT_PRESETS.items()],
            "quant_types": list(GGML_TYPE_NAMES.keys()),
        }

    @app.post("/api/export/gguf")
    def export_gguf(req: GGUFExportRequest) -> dict[str, Any]:
        run = store.get_run(req.run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        try:
            spec = resolve_quant_spec(
                preset=req.preset,
                attention_quant=req.attention_quant,
                mlp_quant=req.mlp_quant,
                embed_quant=req.embed_quant,
                head_quant=req.head_quant,
                norm_quant=req.norm_quant,
            )
            return export_run_gguf(run, quant_spec=spec, export_name=req.export_name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/export/download")
    def download_export(path: str):
        target = Path(path).resolve()
        exports_root = EXPORTS_DIR.resolve()
        if exports_root not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Export file not found")
        return FileResponse(str(target), filename=target.name, media_type="application/octet-stream")

    # --- WebSocket Telemetry ---
    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws_hub.connect(ws)
        try:
            await ws.send_text(
                json.dumps(
                    {
                        "type": "hardware",
                        "data": monitor.get_status().to_dict(),
                        "active_run_id": trainer.active_run_id(),
                    }
                )
            )
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            ws_hub.disconnect(ws)
        except Exception:
            ws_hub.disconnect(ws)

    # --- Static Enterprise Desktop UI ---
    if FRONTEND_DIST_DIR.exists():
        assets_dir = FRONTEND_DIST_DIR / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            target = FRONTEND_DIST_DIR / full_path
            if full_path and target.exists() and target.is_file():
                return FileResponse(str(target))
            return FileResponse(str(FRONTEND_DIST_DIR / "index.html"))

    return app
