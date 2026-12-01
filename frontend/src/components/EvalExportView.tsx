import React, { useEffect, useState } from 'react';
import { Download, FileBox, FlaskConical, Play, RefreshCw, Sliders } from 'lucide-react';
import { api } from '../api';
import { EvalRecord, GGUFExportResult, GGUFQuantPreset, TrainingRun } from '../types';

interface Props {
  runs: TrainingRun[];
}

export const EvalExportView: React.FC<Props> = ({ runs }) => {
  const completedRuns = runs.filter((r) => r.checkpoint_dir);
  const [selectedRunId, setSelectedRunId] = useState('');
  const [prompt, setPrompt] = useState(
    '[SEV-1] auth-gateway: Token signature validation spike affecting Enterprise-Platinum cluster node-3.'
  );
  const [evals, setEvals] = useState<EvalRecord[]>([]);
  const [running, setRunning] = useState(false);
  const [exportMsg, setExportMsg] = useState('');
  const [error, setError] = useState('');

  // GGUF Custom Quant state
  const [presets, setPresets] = useState<GGUFQuantPreset[]>([]);
  const [quantTypes, setQuantTypes] = useState<string[]>([
    'Q4_0',
    'Q4_1',
    'Q5_0',
    'Q8_0',
    'F16',
    'BF16',
    'F32',
  ]);
  const [preset, setPreset] = useState('Q4_K_M_CUSTOM');
  const [attnQ, setAttnQ] = useState('Q5_0');
  const [mlpQ, setMlpQ] = useState('Q4_0');
  const [embedQ, setEmbedQ] = useState('Q8_0');
  const [headQ, setHeadQ] = useState('Q8_0');
  const [normQ, setNormQ] = useState('F32');
  const [ggufName, setGgufName] = useState('');
  const [exportingGguf, setExportingGguf] = useState(false);
  const [ggufResult, setGgufResult] = useState<GGUFExportResult | null>(null);

  useEffect(() => {
    if (!selectedRunId && completedRuns.length > 0) {
      setSelectedRunId(completedRuns[0].id);
    }
  }, [completedRuns, selectedRunId]);

  useEffect(() => {
    api.listEvals(selectedRunId || undefined).then(setEvals).catch(() => {});
  }, [selectedRunId]);

  useEffect(() => {
    api
      .listGGUFQuantPresets()
      .then((res) => {
        setPresets(res.presets);
        setQuantTypes(res.quant_types);
      })
      .catch(() => {});
  }, []);

  const handlePresetChange = (newPreset: string) => {
    setPreset(newPreset);
    const found = presets.find((p) => p.id === newPreset);
    if (found && newPreset !== 'CUSTOM') {
      setAttnQ(found.attention_quant);
      setMlpQ(found.mlp_quant);
      setEmbedQ(found.embed_quant);
      setHeadQ(found.head_quant);
      setNormQ(found.norm_quant);
    }
  };

  const handleEval = async () => {
    if (!selectedRunId) return;
    setError('');
    setRunning(true);
    try {
      await api.runEval({ run_id: selectedRunId, prompt, max_new_tokens: 64 });
      const list = await api.listEvals(selectedRunId);
      setEvals(list);
    } catch (e: unknown) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  const handleExportAdapter = async () => {
    if (!selectedRunId) return;
    setError('');
    setExportMsg('');
    try {
      const res = await api.exportRun(selectedRunId);
      setExportMsg(`Exported adapter Safetensors bundle to ${res.export_dir}`);
    } catch (e: unknown) {
      setError((e as Error).message);
    }
  };

  const handleExportGGUF = async () => {
    if (!selectedRunId) return;
    setError('');
    setGgufResult(null);
    setExportingGguf(true);
    try {
      const res = await api.exportGGUF({
        run_id: selectedRunId,
        export_name: ggufName.trim() || undefined,
        preset,
        attention_quant: attnQ,
        mlp_quant: mlpQ,
        embed_quant: embedQ,
        head_quant: headQ,
        norm_quant: normQ,
      });
      setGgufResult(res);
    } catch (e: unknown) {
      setError((e as Error).message);
    } finally {
      setExportingGguf(false);
    }
  };

  const selectedPresetInfo = presets.find((p) => p.id === preset);

  return (
    <div className="space-y-5">
      {/* Run Selector & Adapter Export */}
      <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1F293B] pb-3">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#F1F5F9]">
              <FlaskConical className="h-4 w-4 text-[#3B82F6]" />
              Adapter Evaluation & Enterprise Export
            </h2>
            <p className="text-xs text-[#7D8CA3]">
              Compare Base vs Fine-Tuned outputs, export Safetensors LoRA adapters, or merge &amp; quantize to GGUF v3
            </p>
          </div>
          <div className="flex items-center gap-2">
            <select
              value={selectedRunId}
              onChange={(e) => setSelectedRunId(e.target.value)}
              className="rounded border border-[#1F293B] bg-[#0B0F17] px-3 py-1.5 font-mono text-xs text-white"
            >
              {completedRuns.length === 0 && <option value="">No completed runs with checkpoints</option>}
              {completedRuns.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name} ({r.model_id})
                </option>
              ))}
            </select>
            <button
              disabled={!selectedRunId}
              onClick={handleExportAdapter}
              className="flex items-center gap-1.5 rounded border border-[#28354C] bg-[#151C28] px-3 py-1.5 text-xs font-medium text-[#E6EDF7] hover:border-[#10B981] disabled:opacity-45"
            >
              <Download className="h-3.5 w-3.5 text-[#10B981]" /> Export Safetensors
            </button>
          </div>
        </div>

        {error && (
          <div className="mt-3 rounded border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-xs text-[#FCA5A5]">
            {error}
          </div>
        )}
        {exportMsg && (
          <div className="mt-3 rounded border border-[#10B981]/40 bg-[#10B981]/10 px-3 py-2 font-mono text-xs text-[#6EE7B7]">
            {exportMsg}
          </div>
        )}

        <div className="mt-4 flex flex-col gap-3 sm:flex-row">
          <textarea
            rows={2}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            className="flex-1 rounded border border-[#1F293B] bg-[#090C11] p-3 font-mono text-xs text-[#E2E8F0] outline-none focus:border-[#3B82F6]"
          />
          <button
            disabled={running || !selectedRunId}
            onClick={handleEval}
            className="flex items-center justify-center gap-1.5 rounded bg-[#3B82F6] px-4 py-2 text-xs font-semibold text-white hover:bg-[#2563EB] disabled:opacity-45"
          >
            {running ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            Compare Base vs Tuned
          </button>
        </div>
      </div>

      {/* GGUF Export with Custom Quants */}
      <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1F293B] pb-3">
          <div>
            <h3 className="flex items-center gap-2 text-sm font-semibold text-[#F1F5F9]">
              <FileBox className="h-4 w-4 text-[#10B981]" />
              Export Merged GGUF v3 with Custom Quantization
            </h3>
            <p className="text-xs text-[#7D8CA3]">
              Merges trained LoRA deltas into base weights and quantizes each model component to standard llama.cpp GGUF v3 blocks
            </p>
          </div>
          <button
            disabled={!selectedRunId || exportingGguf}
            onClick={handleExportGGUF}
            className="flex items-center gap-1.5 rounded bg-[#10B981] px-4 py-2 text-xs font-semibold text-[#052319] hover:bg-[#34D399] disabled:opacity-45"
          >
            {exportingGguf ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
            {exportingGguf ? 'Merging & Quantizing GGUF...' : 'Export Merged GGUF'}
          </button>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
          <div className="md:col-span-2">
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Quantization Preset</label>
            <select
              value={preset}
              onChange={(e) => handlePresetChange(e.target.value)}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-3 py-1.5 font-mono text-xs text-white"
            >
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
            {selectedPresetInfo && (
              <p className="mt-1 text-[11px] text-[#7D8CA3]">{selectedPresetInfo.description}</p>
            )}
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Output Bundle Name (optional)</label>
            <input
              placeholder="e.g. sre-copilot-q4mixed"
              value={ggufName}
              onChange={(e) => setGgufName(e.target.value)}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-3 py-1.5 font-mono text-xs text-white outline-none focus:border-[#10B981]"
            />
          </div>
        </div>

        {/* Per-Component Custom Quantization Overrides */}
        <div className="mt-4 rounded-md border border-[#1B2434] bg-[#0C1018] p-3.5">
          <div className="mb-2.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#94A3B8]">
            <Sliders className="h-3.5 w-3.5 text-[#3B82F6]" />
            Per-Component Custom GGML Quantization Matrix
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
            {[
              { label: 'Attention (Q/K/V/O)', val: attnQ, set: setAttnQ },
              { label: 'MLP / FFN (Gate/Up/Down)', val: mlpQ, set: setMlpQ },
              { label: 'Token Embeddings', val: embedQ, set: setEmbedQ },
              { label: 'LM Head (Output)', val: headQ, set: setHeadQ },
              { label: 'RMSNorm / Bias', val: normQ, set: setNormQ },
            ].map((item) => (
              <div key={item.label}>
                <label className="mb-1 block text-[10px] text-[#7D8CA3]">{item.label}</label>
                <select
                  value={item.val}
                  onChange={(e) => {
                    item.set(e.target.value);
                    setPreset('CUSTOM');
                  }}
                  className="w-full rounded border border-[#1F293B] bg-[#10151E] px-2 py-1.5 font-mono text-xs text-[#E2E8F0]"
                >
                  {quantTypes.map((qt) => (
                    <option key={qt} value={qt}>
                      {qt}
                    </option>
                  ))}
                </select>
              </div>
            ))}
          </div>
        </div>

        {ggufResult && (
          <div className="mt-4 rounded-md border border-[#10B981]/40 bg-[#10B981]/10 p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="font-mono text-xs font-semibold text-[#6EE7B7]">
                  GGUF v3 Export Ready: {ggufResult.filename} ({ggufResult.size_mb} MB · {ggufResult.tensor_count} tensors)
                </div>
                <div className="mt-1 font-mono text-[11px] text-[#A7F3D0]">{ggufResult.gguf_path}</div>
              </div>
              <a
                href={`/api/export/download?path=${encodeURIComponent(ggufResult.gguf_path)}`}
                download={ggufResult.filename}
                className="flex items-center gap-1.5 rounded bg-[#10B981] px-3 py-1.5 text-xs font-semibold text-[#052319] hover:bg-[#34D399]"
              >
                <Download className="h-3.5 w-3.5" /> Download .gguf
              </a>
            </div>
            <div className="mt-2.5 flex flex-wrap gap-2">
              {Object.entries(ggufResult.quant_breakdown).map(([qType, count]) => (
                <span
                  key={qType}
                  className="rounded border border-[#10B981]/30 bg-[#0A1813] px-2 py-0.5 font-mono text-[10px] text-[#6EE7B7]"
                >
                  {qType}: {count} tensors
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Eval History */}
      <div className="space-y-3">
        {evals.map((ev) => (
          <div key={ev.id} className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
            <div className="mb-2 flex items-center justify-between text-[11px] text-[#7D8CA3]">
              <span className="font-mono">Prompt: {ev.prompt}</span>
              <span className="font-mono text-[#10B981]">{ev.latency_ms} ms</span>
            </div>
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <div className="rounded border border-[#1B2434] bg-[#0C1018] p-3">
                <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-[#94A3B8]">
                  Base Model Output
                </div>
                <pre className="whitespace-pre-wrap font-mono text-[11px] text-[#CBD5E1]">
                  {ev.base_output}
                </pre>
              </div>
              <div className="rounded border border-[#10B981]/30 bg-[#10B981]/5 p-3">
                <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-[#10B981]">
                  Serverise Fine-Tuned Adapter Output
                </div>
                <pre className="whitespace-pre-wrap font-mono text-[11px] text-[#E2E8F0]">
                  {ev.tuned_output}
                </pre>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
