"""Comprehensive unit, CUDA kernel, database pipeline, and FastAPI integration tests for Serverise."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi.testclient import TestClient


def test_chunked_cross_entropy_exact_gradient_parity():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    from serverise.engine.kernels import chunked_cross_entropy

    n_tokens, hidden_dim, vocab_size = 640, 128, 2048
    h_ref = torch.randn(n_tokens, hidden_dim, device=device, dtype=dtype, requires_grad=True)
    w_ref = torch.randn(vocab_size, hidden_dim, device=device, dtype=dtype, requires_grad=True)
    b_ref = torch.randn(vocab_size, device=device, dtype=dtype, requires_grad=True)

    h_chk = h_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    b_chk = b_ref.detach().clone().requires_grad_(True)

    targets = torch.randint(0, vocab_size, (n_tokens,), device=device)
    targets[::7] = -100  # test ignored mask

    logits_ref = F.linear(h_ref, w_ref, b_ref).float()
    loss_ref = F.cross_entropy(logits_ref, targets, ignore_index=-100)
    loss_ref.backward()

    loss_chk = chunked_cross_entropy(h_chk, w_chk, targets, bias=b_chk, ignore_index=-100, chunk_size=128)
    loss_chk.backward()

    assert torch.allclose(loss_ref.detach(), loss_chk.detach(), atol=1e-4, rtol=1e-4)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(h_ref.grad.float(), h_chk.grad.float(), atol=tol, rtol=tol)
    assert torch.allclose(w_ref.grad.float(), w_chk.grad.float(), atol=tol, rtol=tol)
    assert torch.allclose(b_ref.grad.float(), b_chk.grad.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("quant_mode", ["int4", "fp8"])
def test_blackwell_quant_linear_and_lora_backward(quant_mode: str):
    if quant_mode == "fp8" and not torch.cuda.is_available():
        pytest.skip("FP8 tensor core path tested on CUDA")

    from serverise.engine.kernels import BlackwellQuantLinear, FusedLoRALinear, Paged8BitAdamW

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    base = nn.Linear(128, 256, bias=True).to(device=device, dtype=dtype)
    q_base = BlackwellQuantLinear.from_linear(base, quant_mode=quant_mode, group_size=64)
    lora = FusedLoRALinear(q_base, 128, 256, rank=8, alpha=16.0, dtype=dtype).to(device)

    opt = Paged8BitAdamW([p for p in lora.parameters() if p.requires_grad], lr=3e-3)
    x = torch.randn(4, 32, 128, device=device, dtype=dtype, requires_grad=True)
    with torch.no_grad():
        # Learnable low-rank delta on top of frozen quantized base projection
        u = torch.randn(128, 4, device=device, dtype=dtype) * 0.2
        v = torch.randn(4, 256, device=device, dtype=dtype) * 0.2
        target = q_base(x) + (x @ u) @ v

    losses = []
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        out = lora(x)
        loss = F.mse_loss(out.float(), target.float())
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert x.grad is not None
    assert losses[-1] < losses[0] * 0.5


def test_ffd_packing_and_sql_safety():
    from serverise.db.connectors import validate_readonly_sql
    from serverise.engine.packing import build_packed_attention_mask, pack_sequences_ffd

    with pytest.raises(ValueError):
        validate_readonly_sql("DROP TABLE incidents")
    with pytest.raises(ValueError):
        validate_readonly_sql("DELETE FROM incidents WHERE 1=1")
    assert validate_readonly_sql("SELECT * FROM incidents;") == "SELECT * FROM incidents"

    examples = [list(range(10, 40)), list(range(50, 70)), list(range(80, 115)), list(range(120, 145))]
    bins_t, bins_l, bins_d, stats = pack_sequences_ffd(examples, max_seq_len=64, pad_token_id=0, eos_token_id=2)
    assert len(bins_t) == 2  # 4 sequences of ~30 tokens pack cleanly into 2 bins of 64!
    assert stats.packing_efficiency_pct > 85.0
    mask = build_packed_attention_mask(torch.tensor(bins_d, dtype=torch.long))
    assert mask.shape == (2, 1, 64, 64)
    assert not torch.isnan(mask).any()


def test_fastapi_full_pipeline_end_to_end(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SERVERISE_DATA_DIR", str(tmp_path / "data"))
    # Reload config/store singletons against isolated temp data dir
    import importlib
    import serverise.config as cfg
    import serverise.db.metadata as meta
    import serverise.db.seed_samples as seed
    import serverise.api.app as app_mod

    importlib.reload(cfg)
    importlib.reload(meta)
    importlib.reload(seed)
    importlib.reload(app_mod)

    app = app_mod.create_app()
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        hw = client.get("/api/hardware").json()
        assert "device_name" in hw

        # Acoustic profile switch
        ac = client.post("/api/acoustic/profile", json={"profile_id": "whisper"}).json()
        assert ac["active_profile"]["id"] == "whisper"

        # Seeded databases present
        dbs = client.get("/api/databases").json()
        assert len(dbs) >= 2
        conn_id = "conn_sample_support"

        schema = client.get(f"/api/databases/{conn_id}/schema").json()
        assert len(schema["tables"]) >= 1

        # Upload a custom SQLite database file
        import sqlite3
        custom_db_path = tmp_path / "custom_qa.db"
        c = sqlite3.connect(str(custom_db_path))
        c.execute("CREATE TABLE qa (id INTEGER PRIMARY KEY, question TEXT, answer TEXT)")
        c.execute("INSERT INTO qa VALUES (1, 'What is Blackwell?', 'NVIDIA sm_120 GPU architecture.')")
        c.commit()
        c.close()

        with custom_db_path.open("rb") as f:
            up = client.post(
                "/api/databases/upload",
                files={"file": ("custom_qa.db", f, "application/octet-stream")},
                data={"name": "Uploaded QA DB"},
            )
        assert up.status_code == 200, up.text
        up_json = up.json()
        assert up_json["name"] == "Uploaded QA DB"
        assert up_json["tables"][0]["name"] == "qa"
        assert up_json["tables"][0]["row_count"] == 1

        # Invalid extension rejected cleanly
        bad_up = client.post(
            "/api/databases/upload",
            files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
        )
        assert bad_up.status_code == 400

        # Build packed shard from SQL query
        ds = client.post(
            "/api/datasets",
            json={
                "name": "test-incidents-shard",
                "connection_id": conn_id,
                "sql_query": "SELECT * FROM incidents LIMIT 40",
                "template_format": "chatml",
                "system_template": "SRE Assistant",
                "user_template": "{issue_summary}",
                "assistant_template": "{resolution_response}",
                "tokenizer_id": "builtin-hash-32k",
                "max_seq_len": 256,
                "max_rows": 40,
            },
        )
        assert ds.status_code == 200, ds.text
        ds_json = ds.json()
        assert ds_json["packing_efficiency_pct"] > 50.0

        # VRAM estimate
        est = client.post(
            "/api/models/vram-estimate",
            json={"param_billions": 4.0, "quant_mode": "int4", "lora_rank": 16},
        ).json()
        assert est["vram_saved_pct"] > 40.0

        # Launch short training run & wait for completion
        run_resp = client.post(
            "/api/runs",
            json={
                "name": "pytest-smoke-run",
                "dataset_id": ds_json["id"],
                "model_id": "serverise-micro-120m",
                "model_path": "builtin://serverise-micro-120m",
                "model_source": "builtin",
                "quant_mode": "int4",
                "lora_rank": 8,
                "lora_alpha": 16.0,
                "learning_rate": 0.0005,
                "epochs": 2,
                "max_steps": 6,
                "micro_batch_size": 2,
                "grad_accum_steps": 1,
                "chunk_size": 128,
                "use_8bit_adam": True,
                "gradient_checkpointing": True,
                "acoustic_profile": "whisper",
                "eval_interval": 3,
            },
        )
        assert run_resp.status_code == 200, run_resp.text
        run_id = run_resp.json()["id"]

        deadline = time.time() + 30.0
        final_run = None
        while time.time() < deadline:
            r = client.get(f"/api/runs/{run_id}").json()
            if r["status"] in ("completed", "failed", "stopped"):
                final_run = r
                break
            time.sleep(0.25)

        assert final_run is not None
        assert final_run["status"] == "completed", final_run
        assert len(final_run["metrics"]) == 6

        # Evaluate and export adapter
        ev = client.post(
            "/api/eval",
            json={"run_id": run_id, "prompt": "[SEV-1] auth-gateway latency spike"},
        )
        assert ev.status_code == 200, ev.text
        exp = client.post("/api/export", json={"run_id": run_id})
        assert exp.status_code == 200, exp.text
        assert Path(exp.json()["export_dir"]).exists()

        # Export merged GGUF v3 with custom mixed quantization
        presets_res = client.get("/api/export/quant-presets")
        assert presets_res.status_code == 200
        assert "Q5_0" in presets_res.json()["quant_types"]

        gguf_res = client.post(
            "/api/export/gguf",
            json={
                "run_id": run_id,
                "export_name": "pytest_custom_gguf",
                "preset": "CUSTOM",
                "attention_quant": "Q5_0",
                "mlp_quant": "Q4_0",
                "embed_quant": "Q8_0",
                "head_quant": "Q4_1",
                "norm_quant": "F32",
            },
        )
        assert gguf_res.status_code == 200, gguf_res.text
        gguf_json = gguf_res.json()
        assert gguf_json["format"] == "gguf-v3"
        assert gguf_json["quant_breakdown"]["Q5_0"] > 0
        assert gguf_json["quant_breakdown"]["Q4_0"] > 0
        assert gguf_json["quant_breakdown"]["Q8_0"] >= 1
        assert gguf_json["quant_breakdown"]["Q4_1"] >= 1
        assert gguf_json["quant_breakdown"]["F32"] > 0

        from serverise.engine.gguf_export import read_gguf_header
        hdr = read_gguf_header(gguf_json["gguf_path"])
        assert hdr["magic"] == "GGUF"
        assert hdr["version"] == 3
        assert hdr["tensor_count"] == gguf_json["tensor_count"]

        dl = client.get("/api/export/download", params={"path": gguf_json["gguf_path"]})
        assert dl.status_code == 200
        assert dl.content[:4] == b"GGUF"

        # Run Blackwell benchmark (compact layer size for fast test)
        bm = client.post(
            "/api/benchmarks/run",
            json={
                "hidden_size": 1024,
                "num_layers": 4,
                "vocab_size": 65536,
                "seq_len": 512,
                "batch_size": 2,
                "lora_rank": 16,
                "steps": 3,
                "acoustic_profile": "whisper",
            },
        )
        assert bm.status_code == 200, bm.text
        bm_json = bm.json()
        print("BENCHMARK SUMMARY:", bm_json["summary"])
        for row in bm_json["results"]:
            print("  ROW:", row["engine_name"], "eff_tps=", row["effective_tokens_per_sec"], "vram_mb=", row["peak_vram_mb"])
        assert bm_json["summary"]["speedup_vs_unsloth_baseline"] > 1.0
        if torch.cuda.is_available():
            assert bm_json["summary"]["vram_saved_vs_unsloth_pct"] > 0.0


def test_qwen35_gguf_tensor_transforms():
    from serverise.engine.gguf_export import _detect_gguf_arch, _transform_and_map_tensor

    assert _detect_gguf_arch("qwen3_5", ["Qwen3_5ForConditionalGeneration"]) == "qwen35"
    hparams = {
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
    }
    # RMSNorm offset +1 for Qwen3.5 (except linear_attn.norm)
    n, t = _transform_and_map_tensor("model.norm.weight", torch.zeros(2560), "qwen35", hparams)
    assert n == "output_norm.weight" and torch.allclose(t, torch.ones(2560))

    n, t = _transform_and_map_tensor("model.layers.0.linear_attn.norm.weight", torch.ones(128), "qwen35", hparams)
    assert n == "blk.0.ssm_norm.weight" and torch.allclose(t, torch.ones(128))

    # A_log -> -exp(A_log)
    n, t = _transform_and_map_tensor("model.layers.0.linear_attn.A_log", torch.zeros(32), "qwen35", hparams)
    assert n == "blk.0.ssm_a" and torch.allclose(t, -torch.ones(32))

    # conv1d squeezed [8192, 1, 4] -> [8192, 4]
    n, t = _transform_and_map_tensor("model.layers.0.linear_attn.conv1d.weight", torch.randn(8192, 1, 4), "qwen35", hparams)
    assert n == "blk.0.ssm_conv1d.weight" and t.shape == (8192, 4)

    # Full-attn post_attention_layernorm -> post_attention_norm, q_norm -> attn_q_norm
    n, _ = _transform_and_map_tensor("model.layers.3.post_attention_layernorm.weight", torch.zeros(2560), "qwen35", hparams)
    assert n == "blk.3.post_attention_norm.weight"
    n, _ = _transform_and_map_tensor("model.layers.3.self_attn.q_norm.weight", torch.zeros(256), "qwen35", hparams)
    assert n == "blk.3.attn_q_norm.weight"


def test_discover_local_models_folder(tmp_path: Path, monkeypatch):
    import json
    import importlib
    from safetensors.torch import save_file
    import serverise.config as cfg
    import serverise.engine.model_loader as ml

    models_dir = tmp_path / "models"
    m_dir = models_dir / "Qwen3.5-4B-heretic"
    m_dir.mkdir(parents=True)
    (m_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "text_config": {"hidden_size": 2560, "vocab_size": 248320, "num_hidden_layers": 32},
            }
        ),
        encoding="utf-8",
    )
    save_file({"dummy": torch.zeros(4)}, str(m_dir / "model.safetensors"))

    monkeypatch.setenv("SERVERISE_MODELS_DIR", str(models_dir))
    importlib.reload(cfg)
    importlib.reload(ml)
    found = ml.discover_local_models()
    local_hits = [m for m in found if m.source == "local_dir"]
    assert len(local_hits) == 1
    assert local_hits[0].id == "Qwen3.5-4B-heretic"
    assert local_hits[0].vocab_size == 248320


def test_hf_download_library_curated_and_mocked_download(tmp_path: Path, monkeypatch):
    import importlib
    from types import SimpleNamespace
    import serverise.config as cfg
    import serverise.engine.hf_hub as hf_hub_mod
    import serverise.api.app as app_mod

    monkeypatch.setenv("SERVERISE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SERVERISE_MODELS_DIR", str(tmp_path / "models"))
    importlib.reload(cfg)
    importlib.reload(hf_hub_mod)

    # Verify _should_download_file filters GGUF/README noise while keeping safetensors/config/tokenizer
    assert hf_hub_mod._should_download_file("model.safetensors")
    assert hf_hub_mod._should_download_file("config.json")
    assert hf_hub_mod._should_download_file("tokenizer.json")
    assert not hf_hub_mod._should_download_file("model-Q4_K_M.gguf")
    assert not hf_hub_mod._should_download_file("README.md")
    assert not hf_hub_mod._should_download_file("original/consolidated.00.pth")

    # Mock HfApi & hf_hub_download for deterministic offline CI test
    class FakeApi:
        def __init__(self, token=None):
            pass

        def model_info(self, repo_id, revision="main", files_metadata=False, token=None):
            return SimpleNamespace(
                id=repo_id,
                author=repo_id.split("/")[0],
                pipeline_tag="text-generation",
                tags=["safetensors"],
                downloads=100,
                likes=10,
                gated=False,
                siblings=[
                    SimpleNamespace(rfilename="config.json", size=128),
                    SimpleNamespace(rfilename="model.safetensors", size=256),
                    SimpleNamespace(rfilename="README.md", size=64),
                ],
            )

        def list_models(self, **kwargs):
            return [self.model_info("tvall43/Qwen3.5-4B-heretic")]

    def fake_download(repo_id, filename, revision="main", local_dir=".", token=None):
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        if filename == "config.json":
            p.write_text('{"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"],"text_config":{"hidden_size":2560,"vocab_size":248320,"num_hidden_layers":32}}')
        else:
            p.write_bytes(b"0" * 256)
        return str(p)

    monkeypatch.setattr(hf_hub_mod, "HfApi", FakeApi)
    monkeypatch.setattr(hf_hub_mod, "hf_hub_download", fake_download)
    importlib.reload(app_mod)

    with TestClient(app_mod.create_app()) as client:
        cur = client.get("/api/models/hf-search").json()
        assert cur["source"] == "curated"
        assert len(cur["results"]) >= 5

        srch = client.get("/api/models/hf-search", params={"q": "Qwen3.5"}).json()
        assert srch["results"][0]["repo_id"] == "tvall43/Qwen3.5-4B-heretic"

        dl = client.post("/api/models/download", json={"repo_id": "tvall43/Qwen3.5-4B-heretic"})
        assert dl.status_code == 200, dl.text

        deadline = time.time() + 10.0
        done_state = None
        while time.time() < deadline:
            dls = client.get("/api/models/downloads").json()
            if dls and dls[0]["status"] == "completed":
                done_state = dls[0]
                break
            time.sleep(0.1)

        assert done_state is not None
        assert done_state["pct"] == 100.0
        models = client.get("/api/models").json()
        assert any(m["id"] == "tvall43--Qwen3.5-4B-heretic" and m["source"] == "local_dir" for m in models)

        # Delete downloaded model cleanly
        del_res = client.delete("/api/models/tvall43--Qwen3.5-4B-heretic")
        assert del_res.status_code == 200
