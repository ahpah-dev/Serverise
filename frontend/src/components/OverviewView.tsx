import React from 'react';
import {
  Activity,
  Cpu,
  Database,
  Flame,
  Gauge,
  Layers,
  ShieldCheck,
  Volume2,
  VolumeX,
  Zap,
} from 'lucide-react';
import { AcousticState, DatasetRecord, GPUStatus, TrainingRun } from '../types';

interface Props {
  gpu: GPUStatus | null;
  acoustic: AcousticState | null;
  datasets: DatasetRecord[];
  runs: TrainingRun[];
  onSelectProfile: (id: string) => void;
  onNavigate: (tab: string) => void;
}

export const OverviewView: React.FC<Props> = ({
  gpu,
  acoustic,
  datasets,
  runs,
  onSelectProfile,
  onNavigate,
}) => {
  const vramPct = gpu && gpu.vram_total_mb > 0 ? (gpu.vram_used_mb / gpu.vram_total_mb) * 100 : 0;
  const activeProfile = acoustic?.active_profile;

  return (
    <div className="space-y-5">
      {/* Top KPI Strip */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
          <div className="flex items-center justify-between text-xs text-[#7D8CA3]">
            <span className="uppercase tracking-wider">Accelerator Target</span>
            <Cpu className="h-4 w-4 text-[#3B82F6]" />
          </div>
          <div className="mt-2 text-base font-semibold text-[#F1F5F9]">
            {gpu?.device_name || 'Detecting GPU...'}
          </div>
          <div className="mt-1 flex items-center gap-2 font-mono text-[11px] text-[#94A3B8]">
            <span className="rounded bg-[#10B981]/15 px-1.5 py-0.5 text-[#10B981]">
              {gpu?.is_blackwell ? `Blackwell sm_${gpu.compute_capability.replace('.', '')}` : gpu?.architecture}
            </span>
            <span>CUDA {gpu?.cuda_version || '--'}</span>
          </div>
        </div>

        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
          <div className="flex items-center justify-between text-xs text-[#7D8CA3]">
            <span className="uppercase tracking-wider">VRAM Allocation</span>
            <Layers className="h-4 w-4 text-[#10B981]" />
          </div>
          <div className="mt-2 font-mono text-lg font-semibold text-[#F1F5F9]">
            {gpu ? `${(gpu.vram_used_mb / 1024).toFixed(2)} / ${(gpu.vram_total_mb / 1024).toFixed(1)} GB` : '--'}
          </div>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#1B2434]">
            <div
              className="h-full rounded-full bg-gradient-to-r from-[#3B82F6] to-[#10B981] transition-all"
              style={{ width: `${Math.min(100, vramPct)}%` }}
            />
          </div>
          <div className="mt-1.5 flex justify-between font-mono text-[11px] text-[#7D8CA3]">
            <span>PyTorch Alloc: {gpu?.vram_torch_allocated_mb?.toFixed(0) ?? 0} MB</span>
            <span>Free: {gpu ? (gpu.vram_free_mb / 1024).toFixed(2) : '--'} GB</span>
          </div>
        </div>

        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
          <div className="flex items-center justify-between text-xs text-[#7D8CA3]">
            <span className="uppercase tracking-wider">Thermal & Acoustic</span>
            <Flame className="h-4 w-4 text-[#F59E0B]" />
          </div>
          <div className="mt-2 flex items-baseline gap-3 font-mono">
            <span className="text-lg font-semibold text-[#F1F5F9]">
              {gpu?.temp_c != null ? `${gpu.temp_c.toFixed(0)}°C` : '--°C'}
            </span>
            <span className="text-sm text-[#94A3B8]">
              {gpu?.power_w != null ? `${gpu.power_w.toFixed(0)}W` : '--W'}
            </span>
            <span className="text-xs text-[#10B981]">
              Fan {gpu?.fan_pct != null ? `${gpu.fan_pct.toFixed(0)}%` : 'Zero-RPM / Auto'}
            </span>
          </div>
          <div className="mt-2 font-mono text-[11px] text-[#7D8CA3]">
            Power Limit: {gpu?.power_limit_w != null ? `${gpu.power_limit_w.toFixed(0)} W` : '--'} (Min{' '}
            {gpu?.power_min_w != null ? `${gpu.power_min_w.toFixed(0)}W` : '--'})
          </div>
        </div>

        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
          <div className="flex items-center justify-between text-xs text-[#7D8CA3]">
            <span className="uppercase tracking-wider">Database & Runs</span>
            <Database className="h-4 w-4 text-[#3B82F6]" />
          </div>
          <div className="mt-2 flex items-baseline gap-4 font-mono">
            <div>
              <span className="text-lg font-semibold text-[#F1F5F9]">{datasets.length}</span>
              <span className="ml-1.5 text-xs text-[#7D8CA3]">Shards</span>
            </div>
            <div>
              <span className="text-lg font-semibold text-[#F1F5F9]">{runs.length}</span>
              <span className="ml-1.5 text-xs text-[#7D8CA3]">Runs</span>
            </div>
          </div>
          <div className="mt-2 flex gap-2">
            <button
              onClick={() => onNavigate('sql')}
              className="rounded border border-[#28354C] bg-[#151C28] px-2.5 py-1 text-[11px] font-medium text-[#CBD5E1] hover:border-[#3B82F6] hover:text-white"
            >
              SQL Studio
            </button>
            <button
              onClick={() => onNavigate('benchmark')}
              className="rounded border border-[#10B981]/30 bg-[#10B981]/10 px-2.5 py-1 text-[11px] font-medium text-[#10B981] hover:bg-[#10B981]/20"
            >
              Benchmark GPU
            </button>
          </div>
        </div>
      </div>

      {/* Blackwell Engine Architecture + Whisper Acoustic Governor */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-5 lg:col-span-7">
          <div className="flex items-center justify-between border-b border-[#1F293B] pb-3">
            <div>
              <h2 className="text-sm font-semibold text-[#F1F5F9]">
                Serverise Blackwell Kernel Stack
              </h2>
              <p className="text-xs text-[#7D8CA3]">
                Engineered for 12 GB Blackwell workstations to beat Unsloth throughput and eliminate VRAM waste
              </p>
            </div>
            <span className="flex items-center gap-1.5 rounded border border-[#10B981]/30 bg-[#10B981]/10 px-2.5 py-1 font-mono text-[11px] text-[#10B981]">
              <ShieldCheck className="h-3.5 w-3.5" /> ACTIVE
            </span>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
            {[
              {
                title: 'Chunked Vocab Cross-Entropy',
                metric: '4x–8x Less Logit VRAM',
                desc: 'Fuses LM-head projection + FP32 softmax loss in 512-token chunks. Never materializes [B*S, Vocab].',
                ok: true,
              },
              {
                title: 'Blackwell FP8 / 4-bit Tensor LoRA',
                metric: gpu?.fp8_tensor_cores ? 'sm_120 FP8 + INT4 Ready' : 'INT4 On-Fly Active',
                desc: 'On-the-fly dequantization in autograd with zero persistent BF16 base weight copies.',
                ok: true,
              },
              {
                title: 'FFD Sequence Bin Packing',
                metric: '95%+ Token Density',
                desc: 'First-Fit Decreasing packer + block-diagonal causal masks eliminate padding FLOP waste.',
                ok: true,
              },
              {
                title: 'Blockwise 8-bit Paged AdamW',
                metric: '3.9x Smaller Optimizer',
                desc: 'Pure-PyTorch int8/uint8 blockwise quantized momentum & variance with zero DLL conflicts.',
                ok: true,
              },
            ].map((item) => (
              <div
                key={item.title}
                className="rounded-md border border-[#1B2434] bg-[#0C1018] p-3.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#E6EDF7]">{item.title}</span>
                  <Zap className="h-3.5 w-3.5 shrink-0 text-[#3B82F6]" />
                </div>
                <div className="mt-1 font-mono text-[11px] font-medium text-[#10B981]">
                  {item.metric}
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-[#7D8CA3]">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-5 lg:col-span-5">
          <div className="flex items-center justify-between border-b border-[#1F293B] pb-3">
            <div>
              <h2 className="text-sm font-semibold text-[#F1F5F9]">Whisper Acoustic Governor</h2>
              <p className="text-xs text-[#7D8CA3]">
                Keeps PC fans quiet via thermal duty pacing, CPU thread caps & NVML power ceiling
              </p>
            </div>
            {activeProfile?.id === 'whisper' ? (
              <VolumeX className="h-4 w-4 text-[#10B981]" />
            ) : (
              <Volume2 className="h-4 w-4 text-[#3B82F6]" />
            )}
          </div>

          <div className="mt-3 space-y-2.5">
            {(acoustic?.available_profiles || []).map((prof) => {
              const selected = prof.id === activeProfile?.id;
              return (
                <button
                  key={prof.id}
                  onClick={() => onSelectProfile(prof.id)}
                  className={`w-full rounded-md border p-3 text-left transition-all ${
                    selected
                      ? 'border-[#10B981]/60 bg-[#10B981]/10'
                      : 'border-[#1B2434] bg-[#0C1018] hover:border-[#2E3C54]'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-[#F1F5F9]">{prof.name}</span>
                    <span className="font-mono text-[11px] text-[#94A3B8]">
                      ≤{prof.target_temp_c}°C · {prof.power_cap_w}W · {prof.max_cpu_threads} Threads
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-[#7D8CA3]">{prof.description}</p>
                </button>
              );
            })}
          </div>

          <div className="mt-3 rounded border border-[#1B2434] bg-[#0C1018] px-3 py-2 font-mono text-[11px] text-[#94A3B8]">
            NVML Status: {acoustic?.hardware_power_message || 'Ready'}
          </div>
        </div>
      </div>

      {/* Recent Runs Table */}
      <div className="rounded-lg border border-[#1F293B] bg-[#10151E]">
        <div className="flex items-center justify-between border-b border-[#1F293B] px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-[#3B82F6]" />
            <h2 className="text-sm font-semibold text-[#F1F5F9]">Recent Training Jobs</h2>
          </div>
          <button
            onClick={() => onNavigate('train')}
            className="rounded bg-[#3B82F6] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#2563EB]"
          >
            New Training Job
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#1F293B] bg-[#131924] text-[11px] uppercase tracking-wider text-[#7D8CA3]">
              <tr>
                <th className="px-4 py-2.5">Run Name</th>
                <th className="px-4 py-2.5">Model</th>
                <th className="px-4 py-2.5">Dataset Shard</th>
                <th className="px-4 py-2.5">Precision</th>
                <th className="px-4 py-2.5">Acoustic</th>
                <th className="px-4 py-2.5">Final Loss</th>
                <th className="px-4 py-2.5">Peak VRAM</th>
                <th className="px-4 py-2.5">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1A2232]">
              {runs.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-8 text-center text-[#64748B]">
                    No training runs yet. Build a SQL dataset shard in SQL Studio and launch a job.
                  </td>
                </tr>
              ) : (
                runs.slice(0, 6).map((r) => (
                  <tr key={r.id} className="hover:bg-[#141B27]">
                    <td className="px-4 py-2.5 font-medium text-[#E6EDF7]">{r.name}</td>
                    <td className="px-4 py-2.5 font-mono text-[11px] text-[#94A3B8]">{r.model_id}</td>
                    <td className="px-4 py-2.5 text-[#94A3B8]">{r.dataset_name || r.dataset_id}</td>
                    <td className="px-4 py-2.5 font-mono uppercase text-[#CBD5E1]">{r.quant_mode}</td>
                    <td className="px-4 py-2.5 font-mono text-[#94A3B8]">{r.acoustic_profile}</td>
                    <td className="px-4 py-2.5 font-mono text-[#E6EDF7]">
                      {r.final_loss != null ? r.final_loss.toFixed(4) : '--'}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[#10B981]">
                      {r.peak_vram_mb != null ? `${r.peak_vram_mb.toFixed(0)} MB` : '--'}
                    </td>
                    <td className="px-4 py-2.5">
                      <span
                        className={`rounded px-2 py-0.5 font-mono text-[10px] uppercase ${
                          r.status === 'completed'
                            ? 'bg-[#10B981]/15 text-[#10B981]'
                            : r.status === 'running'
                            ? 'bg-[#3B82F6]/20 text-[#60A5FA]'
                            : r.status === 'failed'
                            ? 'bg-[#EF4444]/15 text-[#F87171]'
                            : 'bg-[#334155]/40 text-[#94A3B8]'
                        }`}
                      >
                        {r.status}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
