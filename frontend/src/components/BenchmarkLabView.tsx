import React, { useState } from 'react';
import { Gauge, Play, RefreshCw, Zap } from 'lucide-react';
import { api } from '../api';
import { BenchmarkReport } from '../types';

interface Props {
  benchmarks: BenchmarkReport[];
  onRefresh: () => void;
}

export const BenchmarkLabView: React.FC<Props> = ({ benchmarks, onRefresh }) => {
  const [hiddenSize, setHiddenSize] = useState(2048);
  const [numLayers, setNumLayers] = useState(6);
  const [vocabSize, setVocabSize] = useState(128000);
  const [seqLen, setSeqLen] = useState(1024);
  const [batchSize, setBatchSize] = useState(2);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');

  const latest = benchmarks[0] || null;

  const handleRun = async () => {
    setError('');
    setRunning(true);
    try {
      await api.runBenchmark({
        hidden_size: hiddenSize,
        num_layers: numLayers,
        vocab_size: vocabSize,
        seq_len: seqLen,
        batch_size: batchSize,
        lora_rank: 16,
        steps: 5,
        acoustic_profile: 'balanced',
      });
      onRefresh();
    } catch (e: unknown) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  const maxTps = latest
    ? Math.max(...latest.results.map((r) => r.effective_tokens_per_sec), 1)
    : 1;
  const maxVram = latest ? Math.max(...latest.results.map((r) => r.peak_vram_mb), 1) : 1;

  return (
    <div className="space-y-5">
      {/* Controls */}
      <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#1F293B] pb-4">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#F1F5F9]">
              <Gauge className="h-4 w-4 text-[#10B981]" />
              Live RTX 5070 Blackwell Kernel Benchmark Lab
            </h2>
            <p className="mt-0.5 text-xs text-[#7D8CA3]">
              Runs real CUDA forward+backward+optimizer steps measuring effective token throughput & peak VRAM allocation
            </p>
          </div>
          <button
            disabled={running}
            onClick={handleRun}
            className="flex items-center gap-2 rounded bg-[#10B981] px-4 py-2 text-xs font-semibold text-[#052319] hover:bg-[#34D399] disabled:opacity-50"
          >
            {running ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            {running ? 'Running CUDA Kernels...' : 'Run Live GPU Benchmark'}
          </button>
        </div>

        {error && (
          <div className="mt-3 rounded border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-xs text-[#FCA5A5]">
            {error}
          </div>
        )}

        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-5">
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Hidden Dim</label>
            <select
              value={hiddenSize}
              onChange={(e) => setHiddenSize(Number(e.target.value))}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
            >
              <option value={1024}>1024</option>
              <option value={2048}>2048 (4B-class)</option>
              <option value={2560}>2560 (Qwen-4B)</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Layers</label>
            <select
              value={numLayers}
              onChange={(e) => setNumLayers(Number(e.target.value))}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
            >
              <option value={4}>4</option>
              <option value={6}>6</option>
              <option value={12}>12</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Vocab Size</label>
            <select
              value={vocabSize}
              onChange={(e) => setVocabSize(Number(e.target.value))}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
            >
              <option value={32768}>32,768</option>
              <option value={128000}>128,000 (Llama-3)</option>
              <option value={151936}>151,936 (Qwen)</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Sequence Len</label>
            <select
              value={seqLen}
              onChange={(e) => setSeqLen(Number(e.target.value))}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
            >
              <option value={512}>512</option>
              <option value={1024}>1024</option>
              <option value={2048}>2048</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Batch Size</label>
            <select
              value={batchSize}
              onChange={(e) => setBatchSize(Number(e.target.value))}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
            >
              <option value={1}>1</option>
              <option value={2}>2</option>
              <option value={4}>4</option>
            </select>
          </div>
        </div>
      </div>

      {latest && (
        <>
          {/* Summary Banner */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="rounded-lg border border-[#10B981]/30 bg-[#10B981]/10 p-4">
              <div className="text-[11px] uppercase tracking-wider text-[#6EE7B7]">
                Speedup vs Unsloth-Style Baseline
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-white">
                {latest.summary.speedup_vs_unsloth_baseline}x Faster
              </div>
              <div className="mt-1 text-[11px] text-[#A7F3D0]">
                {latest.summary.serverise_winner}
              </div>
            </div>
            <div className="rounded-lg border border-[#3B82F6]/30 bg-[#3B82F6]/10 p-4">
              <div className="text-[11px] uppercase tracking-wider text-[#93C5FD]">
                VRAM Saved vs Unsloth-Style Baseline
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-white">
                {latest.summary.vram_saved_vs_unsloth_pct}% Less VRAM
              </div>
              <div className="mt-1 text-[11px] text-[#BFDBFE]">
                {latest.summary.vram_saved_vs_eager_pct}% saved vs Standard Eager BF16
              </div>
            </div>
            <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
              <div className="text-[11px] uppercase tracking-wider text-[#7D8CA3]">
                Verified Hardware Target
              </div>
              <div className="mt-1 text-base font-semibold text-[#F1F5F9]">
                {latest.device_name}
              </div>
              <div className="mt-1 font-mono text-[11px] text-[#94A3B8]">
                sm_{latest.compute_capability.replace('.', '')} · CUDA {latest.cuda_version}
              </div>
            </div>
          </div>

          {/* Comparison Table + Visual Bars */}
          <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-5">
            <h3 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#E6EDF7]">
              Measured Throughput & Peak VRAM Comparison
            </h3>
            <div className="space-y-4">
              {latest.results.map((r) => {
                const isSrv = r.engine_name.startsWith('Serverise');
                const tpsPct = (r.effective_tokens_per_sec / maxTps) * 100;
                const vramPct = (r.peak_vram_mb / maxVram) * 100;
                return (
                  <div
                    key={r.engine_name}
                    className={`rounded-md border p-4 ${
                      isSrv
                        ? 'border-[#10B981]/50 bg-[#10B981]/5'
                        : 'border-[#1B2434] bg-[#0C1018]'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        {isSrv && <Zap className="h-4 w-4 text-[#10B981]" />}
                        <span className="text-xs font-semibold text-[#F1F5F9]">
                          {r.engine_name}
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-4 font-mono text-xs">
                        <span className="text-[#10B981]">
                          {r.effective_tokens_per_sec.toFixed(0)} eff tok/s ({r.speedup_vs_eager}x)
                        </span>
                        <span className="text-[#60A5FA]">
                          {r.peak_vram_mb.toFixed(0)} MB VRAM
                        </span>
                        <span className="text-[#94A3B8]">{r.step_latency_ms} ms/step</span>
                        {r.temp_c != null && (
                          <span className="text-[#F59E0B]">
                            {r.temp_c}°C · {r.power_w ?? '--'}W
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
                      <div>
                        <div className="mb-1 flex justify-between text-[10px] text-[#7D8CA3]">
                          <span>Effective Token Throughput (higher is faster)</span>
                          <span className="font-mono">{r.packing_efficiency_pct}% density</span>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-[#192130]">
                          <div
                            className="h-full rounded-full"
                            style={{
                              width: `${tpsPct}%`,
                              backgroundColor: isSrv ? '#10B981' : '#3B82F6',
                            }}
                          />
                        </div>
                      </div>
                      <div>
                        <div className="mb-1 flex justify-between text-[10px] text-[#7D8CA3]">
                          <span>Peak Allocated VRAM (lower saves memory)</span>
                          <span className="font-mono">-{r.vram_saved_vs_eager_pct}% vs eager</span>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-[#192130]">
                          <div
                            className="h-full rounded-full bg-[#F59E0B]"
                            style={{ width: `${vramPct}%` }}
                          />
                        </div>
                      </div>
                    </div>
                    <p className="mt-2 text-[11px] text-[#7D8CA3]">{r.notes}</p>
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}
    </div>
  );
};
