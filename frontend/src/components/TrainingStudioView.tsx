import React, { useEffect, useState } from 'react';
import { Pause, Play, Square, Terminal, VolumeX } from 'lucide-react';
import { api } from '../api';
import { DatasetRecord, LogEntry, ModelInfo, TrainMetric, TrainingRun } from '../types';
import { TelemetryLineChart } from './Charts';

interface Props {
  datasets: DatasetRecord[];
  models: ModelInfo[];
  runs: TrainingRun[];
  activeRunId: string | null;
  liveMetrics: TrainMetric[];
  liveLogs: LogEntry[];
  onRefresh: () => void;
  onSelectRunMetrics: (runId: string) => void;
}

export const TrainingStudioView: React.FC<Props> = ({
  datasets,
  models,
  runs,
  activeRunId,
  liveMetrics,
  liveLogs,
  onRefresh,
  onSelectRunMetrics,
}) => {
  const [name, setName] = useState('enterprise-sre-lora-v1');
  const [datasetId, setDatasetId] = useState('');
  const [modelId, setModelId] = useState('');
  const [quantMode, setQuantMode] = useState('int4');
  const [loraRank, setLoraRank] = useState(16);
  const [maxSteps, setMaxSteps] = useState(40);
  const [batchSize, setBatchSize] = useState(2);
  const [gradAccum, setGradAccum] = useState(2);
  const [lr, setLr] = useState('0.0002');
  const [acousticProfile, setAcousticProfile] = useState('whisper');
  const [use8BitAdam, setUse8BitAdam] = useState(true);
  const [selectedRunId, setSelectedRunId] = useState<string>('');
  const [error, setError] = useState('');

  useEffect(() => {
    if (!datasetId && datasets.length > 0) setDatasetId(datasets[0].id);
  }, [datasets, datasetId]);

  useEffect(() => {
    if (!modelId && models.length > 0) setModelId(models[0].id);
  }, [models, modelId]);

  useEffect(() => {
    if (activeRunId) {
      setSelectedRunId(activeRunId);
    } else if (!selectedRunId && runs.length > 0) {
      setSelectedRunId(runs[0].id);
      onSelectRunMetrics(runs[0].id);
    }
  }, [activeRunId, runs, selectedRunId, onSelectRunMetrics]);

  const selectedModel = models.find((m) => m.id === modelId) || models[0];
  const isRunning = Boolean(activeRunId);

  const handleLaunch = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    if (!datasetId || !selectedModel) {
      setError('Select a compiled SQL dataset shard and model first.');
      return;
    }
    try {
      const created = await api.startRun({
        name,
        dataset_id: datasetId,
        model_id: selectedModel.id,
        model_path: selectedModel.path_or_repo,
        model_source: selectedModel.source,
        quant_mode: quantMode,
        lora_rank: loraRank,
        lora_alpha: loraRank * 2,
        learning_rate: Number(lr),
        epochs: 3,
        max_steps: maxSteps,
        micro_batch_size: batchSize,
        grad_accum_steps: gradAccum,
        chunk_size: 512,
        use_8bit_adam: use8BitAdam,
        gradient_checkpointing: true,
        acoustic_profile: acousticProfile,
        eval_interval: Math.max(5, Math.floor(maxSteps / 4)),
      });
      setSelectedRunId(created.id);
      onRefresh();
    } catch (err: unknown) {
      setError((err as Error).message);
    }
  };

  const lossPoints = liveMetrics.map((m) => ({ x: m.step, y: m.loss }));
  const valPoints = liveMetrics
    .filter((m) => m.val_loss !== null)
    .map((m) => ({ x: m.step, y: m.val_loss as number }));
  const tpsPoints = liveMetrics.map((m) => ({ x: m.step, y: m.tokens_per_sec }));
  const tempPoints = liveMetrics
    .filter((m) => m.temp_c !== null)
    .map((m) => ({ x: m.step, y: m.temp_c as number }));

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
      {/* Job Launcher */}
      <form
        onSubmit={handleLaunch}
        className="space-y-3.5 rounded-lg border border-[#1F293B] bg-[#10151E] p-4 xl:col-span-4"
      >
        <div className="border-b border-[#1F293B] pb-2.5">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[#F1F5F9]">
            Fine-Tuning Job Configuration
          </h2>
          <p className="text-[11px] text-[#7D8CA3]">
            Executes FFD-packed shards with Chunked Vocab CE & Whisper thermal governance
          </p>
        </div>

        {error && (
          <div className="rounded border border-[#EF4444]/40 bg-[#EF4444]/10 p-2.5 text-xs text-[#FCA5A5]">
            {error}
          </div>
        )}

        <div>
          <label className="mb-1 block text-[11px] text-[#94A3B8]">Run Identifier</label>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 text-xs text-white"
          />
        </div>

        <div>
          <label className="mb-1 block text-[11px] text-[#94A3B8]">Packed Dataset Shard</label>
          <select
            value={datasetId}
            onChange={(e) => setDatasetId(e.target.value)}
            className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 text-xs text-white"
          >
            {datasets.length === 0 && <option value="">No compiled shards (build in SQL Studio)</option>}
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} ({d.num_packed_bins} bins · {d.packing_efficiency_pct}%)
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1 block text-[11px] text-[#94A3B8]">Target Model</label>
          <select
            value={modelId}
            onChange={(e) => setModelId(e.target.value)}
            className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 text-xs text-white"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name} ({m.param_billions}B)
              </option>
            ))}
          </select>
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Blackwell Precision</label>
            <select
              value={quantMode}
              onChange={(e) => setQuantMode(e.target.value)}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
            >
              <option value="int4">INT4 Packed</option>
              <option value="fp8">FP8 sm_120</option>
              <option value="bf16">BF16</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Acoustic Profile</label>
            <select
              value={acousticProfile}
              onChange={(e) => setAcousticProfile(e.target.value)}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 text-xs text-[#10B981]"
            >
              <option value="whisper">Whisper Quiet (&lt;=62°C)</option>
              <option value="balanced">Balanced (&lt;=70°C)</option>
              <option value="performance">Max Throughput</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">LoRA Rank</label>
            <input
              type="number"
              min={4}
              max={128}
              value={loraRank}
              onChange={(e) => setLoraRank(Number(e.target.value))}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Max Steps</label>
            <input
              type="number"
              min={5}
              max={5000}
              value={maxSteps}
              onChange={(e) => setMaxSteps(Number(e.target.value))}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Micro Batch</label>
            <input
              type="number"
              min={1}
              max={16}
              value={batchSize}
              onChange={(e) => setBatchSize(Number(e.target.value))}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Learning Rate</label>
            <input
              value={lr}
              onChange={(e) => setLr(e.target.value)}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
            />
          </div>
        </div>

        <label className="flex items-center gap-2 rounded border border-[#1B2434] bg-[#0C1018] px-3 py-2 text-xs text-[#CBD5E1]">
          <input
            type="checkbox"
            checked={use8BitAdam}
            onChange={(e) => setUse8BitAdam(e.target.checked)}
            className="accent-[#10B981]"
          />
          Enable Paged 8-bit Blockwise AdamW
        </label>

        <div className="flex gap-2 pt-1">
          <button
            type="submit"
            disabled={isRunning || datasets.length === 0}
            className="flex flex-1 items-center justify-center gap-1.5 rounded bg-[#3B82F6] py-2 text-xs font-semibold text-white hover:bg-[#2563EB] disabled:opacity-45"
          >
            <Play className="h-3.5 w-3.5" /> Start Fine-Tuning
          </button>
          {activeRunId && (
            <>
              <button
                type="button"
                onClick={() => api.pauseRun(activeRunId)}
                className="rounded border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-3 py-2 text-xs text-[#FBBF24] hover:bg-[#F59E0B]/20"
                title="Pause"
              >
                <Pause className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => api.stopRun(activeRunId)}
                className="rounded border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-xs text-[#F87171] hover:bg-[#EF4444]/20"
                title="Stop & Save Checkpoint"
              >
                <Square className="h-3.5 w-3.5" />
              </button>
            </>
          )}
        </div>

        <div className="flex items-center gap-2 rounded border border-[#10B981]/20 bg-[#10B981]/5 px-3 py-2 text-[11px] text-[#6EE7B7]">
          <VolumeX className="h-3.5 w-3.5 shrink-0" />
          Whisper Governor automatically paces thermal duty to keep GPU fans quiet.
        </div>
      </form>

      {/* Right Column: Live Charts + Console Stream */}
      <div className="space-y-4 xl:col-span-8">
        <div className="flex items-center justify-between rounded-lg border border-[#1F293B] bg-[#10151E] px-4 py-2.5">
          <span className="text-xs font-medium text-[#94A3B8]">Inspect Telemetry Run:</span>
          <select
            value={selectedRunId}
            onChange={(e) => {
              setSelectedRunId(e.target.value);
              onSelectRunMetrics(e.target.value);
            }}
            className="rounded border border-[#1F293B] bg-[#0B0F17] px-3 py-1 font-mono text-xs text-white"
          >
            {runs.length === 0 && <option value="">No runs recorded</option>}
            {runs.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name} [{r.status}]
              </option>
            ))}
          </select>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <TelemetryLineChart
            title="Loss Convergence"
            subtitle="Cross-entropy (Chunked FP32 exact)"
            series={[
              { label: 'Train', color: '#3B82F6', points: lossPoints },
              { label: 'Val', color: '#10B981', points: valPoints },
            ]}
          />
          <TelemetryLineChart
            title="Throughput & Thermal"
            subtitle="Tokens/sec vs GPU Temperature (°C)"
            series={[
              { label: 'Tok/s', color: '#10B981', points: tpsPoints },
              { label: 'Temp°C', color: '#F59E0B', points: tempPoints },
            ]}
          />
        </div>

        <div className="rounded-lg border border-[#1F293B] bg-[#090C11] p-4">
          <div className="mb-2 flex items-center gap-2 border-b border-[#1A2232] pb-2">
            <Terminal className="h-4 w-4 text-[#10B981]" />
            <span className="text-xs font-semibold uppercase tracking-wider text-[#E6EDF7]">
              Engine Telemetry Stream
            </span>
          </div>
          <div className="h-52 overflow-y-auto font-mono text-[11px] leading-relaxed">
            {liveLogs.length === 0 ? (
              <div className="py-12 text-center text-[#475569]">
                Launch a training run to observe live Blackwell kernel and Whisper thermal logs.
              </div>
            ) : (
              liveLogs.map((l, i) => (
                <div key={i} className="flex gap-2.5 py-0.5">
                  <span className="text-[#475569]">[{l.ts}]</span>
                  <span
                    className={
                      l.level === 'ERROR'
                        ? 'text-[#F87171]'
                        : l.level === 'WARN'
                        ? 'text-[#FBBF24]'
                        : 'text-[#10B981]'
                    }
                  >
                    {l.level}
                  </span>
                  <span className="text-[#CBD5E1]">{l.message}</span>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
