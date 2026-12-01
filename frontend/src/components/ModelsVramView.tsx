import React, { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  CloudDownload,
  Cpu,
  Download,
  HardDrive,
  KeyRound,
  RefreshCw,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { api } from '../api';
import { HFDownloadState, HFHubModel, ModelInfo, VRAMEstimate } from '../types';

interface Props {
  models: ModelInfo[];
  selectedModel: ModelInfo | null;
  onSelectModel: (m: ModelInfo) => void;
  downloads: Record<string, HFDownloadState>;
  onRefreshModels: () => void;
}

const QUICK_FILTERS = [
  { label: 'Recommended 12GB', q: '' },
  { label: 'Qwen3.5', q: 'Qwen3.5' },
  { label: 'Qwen2.5-Coder', q: 'Qwen2.5-Coder' },
  { label: 'Llama-3.2', q: 'Llama-3.2' },
  { label: 'Gemma-3', q: 'gemma-3' },
  { label: 'Phi-4', q: 'Phi-4' },
];

function formatMB(bytes: number): string {
  if (!bytes) return '0 MB';
  const mb = bytes / (1024 * 1024);
  return mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${mb.toFixed(0)} MB`;
}

export const ModelsVramView: React.FC<Props> = ({
  models,
  selectedModel,
  onSelectModel,
  downloads,
  onRefreshModels,
}) => {
  const [quantMode, setQuantMode] = useState<'int4' | 'fp8' | 'bf16'>('int4');
  const [loraRank, setLoraRank] = useState(16);
  const [batchSize, setBatchSize] = useState(2);
  const [seqLen, setSeqLen] = useState(1024);
  const [use8BitAdam, setUse8BitAdam] = useState(true);
  const [estimate, setEstimate] = useState<VRAMEstimate | null>(null);

  // HF Hub Library state
  const [query, setQuery] = useState('');
  const [hubResults, setHubResults] = useState<HFHubModel[]>([]);
  const [searching, setSearching] = useState(false);
  const [hubError, setHubError] = useState('');
  const [showToken, setShowToken] = useState(false);
  const [hfToken, setHfToken] = useState('');

  const active = selectedModel || models[0] || null;

  useEffect(() => {
    if (!active) return;
    api
      .estimateVRAM({
        param_billions: active.param_billions,
        quant_mode: quantMode,
        lora_rank: loraRank,
        micro_batch_size: batchSize,
        seq_len: seqLen,
        vocab_size: active.vocab_size,
        hidden_size: active.hidden_size,
        num_layers: active.num_layers,
        chunk_size: 512,
        use_8bit_adam: use8BitAdam,
      })
      .then(setEstimate)
      .catch(() => {});
  }, [active, quantMode, loraRank, batchSize, seqLen, use8BitAdam]);

  const runSearch = useCallback(async (q: string) => {
    setSearching(true);
    setHubError('');
    try {
      const res = await api.searchHFModels(q, 18);
      setHubResults(res.results);
    } catch (e: unknown) {
      setHubError((e as Error).message);
    } finally {
      setSearching(false);
    }
  }, []);

  useEffect(() => {
    runSearch('');
  }, [runSearch, models.length]);

  const handleStartDownload = async (repoId: string) => {
    setHubError('');
    try {
      await api.startHFDownload(repoId, hfToken.trim() || undefined);
      onRefreshModels();
    } catch (e: unknown) {
      setHubError((e as Error).message);
    }
  };

  const activeDownloads = Object.values(downloads);

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Local & Built-in Model Registry */}
        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4 lg:col-span-6">
          <div className="mb-3 flex items-center justify-between border-b border-[#1F293B] pb-3">
            <div className="flex items-center gap-2">
              <HardDrive className="h-4 w-4 text-[#3B82F6]" />
              <h2 className="text-xs font-semibold uppercase tracking-wider text-[#F1F5F9]">
                Installed &amp; Built-in Models
              </h2>
            </div>
            <span className="font-mono text-[11px] text-[#7D8CA3]">{models.length} ready</span>
          </div>

          <div className="max-h-[420px] space-y-2.5 overflow-y-auto pr-1">
            {models.map((m) => {
              const isSel = active?.id === m.id;
              return (
                <div
                  key={m.id}
                  onClick={() => onSelectModel(m)}
                  className={`cursor-pointer rounded-md border p-3.5 text-left transition-all ${
                    isSel
                      ? 'border-[#3B82F6] bg-[#3B82F6]/10'
                      : 'border-[#1B2434] bg-[#0C1018] hover:border-[#2E3C54]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-xs font-semibold text-[#F1F5F9]">{m.name}</span>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <span
                        className={`rounded px-2 py-0.5 font-mono text-[10px] uppercase ${
                          m.source === 'builtin'
                            ? 'bg-[#10B981]/15 text-[#10B981]'
                            : m.source === 'local_dir'
                            ? 'bg-[#F59E0B]/15 text-[#FBBF24]'
                            : 'bg-[#3B82F6]/15 text-[#60A5FA]'
                        }`}
                      >
                        {m.source === 'builtin'
                          ? 'Built-in'
                          : m.source === 'local_dir'
                          ? 'Serverise Library'
                          : 'HF Cache'}
                      </span>
                      {m.source === 'local_dir' && (
                        <button
                          onClick={(ev) => {
                            ev.stopPropagation();
                            api.deleteLocalModel(m.id).then(onRefreshModels);
                          }}
                          className="rounded p-1 text-[#64748B] hover:bg-[#1E293B] hover:text-[#F87171]"
                          title="Delete downloaded model folder"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                  <div className="mt-1.5 flex flex-wrap gap-3 font-mono text-[11px] text-[#94A3B8]">
                    <span>{m.param_billions}B params</span>
                    <span>{m.num_layers} layers</span>
                    <span>hidden={m.hidden_size}</span>
                    <span>vocab={m.vocab_size.toLocaleString()}</span>
                  </div>
                  <div className="mt-1 truncate font-mono text-[10px] text-[#64748B]">
                    {m.architecture} · {m.path_or_repo}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Pre-Flight VRAM Budget Planner */}
        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-5 lg:col-span-6">
          <div className="flex items-center justify-between border-b border-[#1F293B] pb-3">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[#10B981]" />
              <h2 className="text-xs font-semibold uppercase tracking-wider text-[#F1F5F9]">
                Pre-Flight Blackwell VRAM Budget Planner
              </h2>
            </div>
            {estimate && (
              <span
                className={`flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[11px] ${
                  estimate.fits_device
                    ? 'bg-[#10B981]/15 text-[#10B981]'
                    : 'bg-[#EF4444]/15 text-[#F87171]'
                }`}
              >
                <CheckCircle2 className="h-3 w-3" />
                {estimate.fits_device ? 'Fits 12GB RTX 5070' : 'Exceeds VRAM'}
              </span>
            )}
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3">
            <div>
              <label className="mb-1 block text-[11px] text-[#94A3B8]">Quantization</label>
              <select
                value={quantMode}
                onChange={(e) => setQuantMode(e.target.value as 'int4' | 'fp8' | 'bf16')}
                className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
              >
                <option value="int4">INT4 Packed (Min VRAM)</option>
                <option value="fp8">Blackwell FP8 Tensor Core</option>
                <option value="bf16">BF16 Native</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-[#94A3B8]">LoRA Rank</label>
              <select
                value={loraRank}
                onChange={(e) => setLoraRank(Number(e.target.value))}
                className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
              >
                {[8, 16, 32, 64].map((r) => (
                  <option key={r} value={r}>
                    r = {r}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-[#94A3B8]">Micro Batch</label>
              <select
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
              >
                {[1, 2, 4, 8].map((b) => (
                  <option key={b} value={b}>
                    batch = {b}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-[#94A3B8]">Context Length</label>
              <select
                value={seqLen}
                onChange={(e) => setSeqLen(Number(e.target.value))}
                className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white"
              >
                {[512, 1024, 2048, 4096].map((s) => (
                  <option key={s} value={s}>
                    {s} tokens
                  </option>
                ))}
              </select>
            </div>
            <div className="col-span-2 flex items-end">
              <label className="flex cursor-pointer items-center gap-2 rounded border border-[#1F293B] bg-[#0B0F17] px-3 py-1.5 text-xs text-[#CBD5E1]">
                <input
                  type="checkbox"
                  checked={use8BitAdam}
                  onChange={(e) => setUse8BitAdam(e.target.checked)}
                  className="accent-[#10B981]"
                />
                Serverise Paged 8-bit AdamW (4x smaller optimizer states)
              </label>
            </div>
          </div>

          {estimate && (
            <div className="mt-5 space-y-4">
              <div className="grid grid-cols-2 gap-3 rounded-md border border-[#1B2434] bg-[#0C1018] p-3.5">
                <div>
                  <div className="text-[11px] text-[#7D8CA3]">Serverise Peak Estimate</div>
                  <div className="mt-1 font-mono text-xl font-bold text-[#10B981]">
                    {(estimate.total_serverise_mb / 1024).toFixed(2)} GB
                  </div>
                  <div className="font-mono text-[10px] text-[#64748B]">
                    {estimate.total_serverise_mb.toFixed(0)} MB / {estimate.device_vram_mb.toFixed(0)} MB GPU
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#7D8CA3]">Standard HF BF16 + FP32 CE</div>
                  <div className="mt-1 font-mono text-xl font-bold text-[#94A3B8] line-through">
                    {(estimate.standard_bf16_mb / 1024).toFixed(2)} GB
                  </div>
                  <div className="font-mono text-[10px] text-[#3B82F6]">
                    Saves {(estimate.vram_saved_mb / 1024).toFixed(2)} GB ({estimate.vram_saved_pct}% reduction)
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-[#94A3B8]">
                  Memory Component Breakdown
                </div>
                {[
                  { label: 'Quantized Base Weights', val: estimate.base_weights_mb, color: '#3B82F6' },
                  { label: 'LoRA Trainable Adapters', val: estimate.lora_weights_mb, color: '#8B5CF6' },
                  { label: '8-bit Optimizer + Grads', val: estimate.optimizer_mb, color: '#06B6D4' },
                  { label: 'Chunked Vocab CE Peak', val: estimate.logits_peak_mb, color: '#10B981' },
                  { label: 'Checkpointed Activations', val: estimate.activations_mb, color: '#F59E0B' },
                  { label: 'CUDA Context Reserve', val: estimate.cuda_context_mb, color: '#64748B' },
                ].map((row) => (
                  <div key={row.label} className="flex items-center gap-3 text-xs">
                    <span className="w-44 text-[#94A3B8]">{row.label}</span>
                    <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#192130]">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${Math.min(100, (row.val / estimate.device_vram_mb) * 100)}%`,
                          backgroundColor: row.color,
                        }}
                      />
                    </div>
                    <span className="w-20 text-right font-mono text-[11px] text-[#E6EDF7]">
                      {row.val.toFixed(0)} MB
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Native Hugging Face Download Library */}
      <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1F293B] pb-3.5">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#F1F5F9]">
              <CloudDownload className="h-4 w-4 text-[#10B981]" />
              Native Hugging Face Download Library
            </h2>
            <p className="text-xs text-[#7D8CA3]">
              Search and download Safetensors CausalLMs directly into Serverise/models/ with live progress
            </p>
          </div>
          <button
            onClick={() => setShowToken(!showToken)}
            className="flex items-center gap-1.5 rounded border border-[#28354C] bg-[#151C28] px-3 py-1.5 text-[11px] text-[#CBD5E1] hover:border-[#3B82F6]"
          >
            <KeyRound className="h-3.5 w-3.5 text-[#F59E0B]" />
            {showToken ? 'Hide HF Token' : 'HF Token (Gated Models)'}
          </button>
        </div>

        {showToken && (
          <div className="mt-3 flex items-center gap-3 rounded border border-[#263248] bg-[#0B0F17] p-3">
            <input
              type="password"
              placeholder="Paste Hugging Face Read Token (hf_...) for gated models like Llama-3.2 / Gemma-3"
              value={hfToken}
              onChange={(e) => setHfToken(e.target.value)}
              className="flex-1 rounded border border-[#1F293B] bg-[#10151E] px-3 py-1.5 font-mono text-xs text-white outline-none focus:border-[#3B82F6]"
            />
            <span className="text-[11px] text-[#64748B]">Kept in memory only</span>
          </div>
        )}

        <form
          onSubmit={(e) => {
            e.preventDefault();
            runSearch(query);
          }}
          className="mt-4 flex flex-wrap gap-2.5"
        >
          <div className="relative min-w-[260px] flex-1">
            <Search className="pointer-events-none absolute top-2.5 left-3 h-3.5 w-3.5 text-[#64748B]" />
            <input
              placeholder="Search Hugging Face Hub or paste exact repo (e.g. tvall43/Qwen3.5-4B-heretic)"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="w-full rounded border border-[#1F293B] bg-[#090C11] py-2 pr-3 pl-9 font-mono text-xs text-white outline-none focus:border-[#3B82F6]"
            />
          </div>
          <button
            type="submit"
            disabled={searching}
            className="flex items-center gap-1.5 rounded bg-[#3B82F6] px-4 py-2 text-xs font-semibold text-white hover:bg-[#2563EB] disabled:opacity-50"
          >
            {searching ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
            Search Hub
          </button>
          {query.includes('/') && !query.includes(' ') && (
            <button
              type="button"
              onClick={() => handleStartDownload(query.trim())}
              className="flex items-center gap-1.5 rounded bg-[#10B981] px-4 py-2 text-xs font-semibold text-[#052319] hover:bg-[#34D399]"
            >
              <Download className="h-3.5 w-3.5" /> Download Exact Repo
            </button>
          )}
        </form>

        <div className="mt-2.5 flex flex-wrap gap-1.5">
          {QUICK_FILTERS.map((chip) => (
            <button
              key={chip.label}
              onClick={() => {
                setQuery(chip.q);
                runSearch(chip.q);
              }}
              className={`rounded border px-2.5 py-1 text-[11px] transition-colors ${
                query === chip.q
                  ? 'border-[#3B82F6]/60 bg-[#3B82F6]/15 text-[#93C5FD]'
                  : 'border-[#1F293B] bg-[#0C1018] text-[#94A3B8] hover:border-[#2E3C54] hover:text-white'
              }`}
            >
              {chip.label}
            </button>
          ))}
        </div>

        {hubError && (
          <div className="mt-3 rounded border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-xs text-[#FCA5A5]">
            {hubError}
          </div>
        )}

        {/* Active & Recent Download Jobs */}
        {activeDownloads.length > 0 && (
          <div className="mt-4 space-y-2">
            {activeDownloads.map((dl) => (
              <div
                key={dl.repo_id}
                className="rounded-md border border-[#1F293B] bg-[#0B0F17] p-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex items-center gap-2">
                    <span className="font-mono font-semibold text-[#F1F5F9]">{dl.repo_id}</span>
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] uppercase ${
                        dl.status === 'completed'
                          ? 'bg-[#10B981]/15 text-[#10B981]'
                          : dl.status === 'failed'
                          ? 'bg-[#EF4444]/15 text-[#F87171]'
                          : dl.status === 'cancelled'
                          ? 'bg-[#334155]/40 text-[#94A3B8]'
                          : 'bg-[#3B82F6]/20 text-[#60A5FA]'
                      }`}
                    >
                      {dl.status}
                    </span>
                  </div>
                  <div className="flex items-center gap-3 font-mono text-[11px] text-[#94A3B8]">
                    <span>
                      {formatMB(dl.downloaded_bytes)} / {formatMB(dl.total_bytes)} ({dl.pct}%)
                    </span>
                    {dl.speed_mbps > 0 && <span>{dl.speed_mbps} MB/s</span>}
                    {(dl.status === 'queued' || dl.status === 'downloading') && (
                      <button
                        onClick={() => api.cancelHFDownload(dl.repo_id)}
                        className="rounded border border-[#EF4444]/40 bg-[#EF4444]/10 px-2 py-0.5 text-[10px] text-[#F87171] hover:bg-[#EF4444]/20"
                      >
                        <X className="inline h-3 w-3" /> Cancel
                      </button>
                    )}
                  </div>
                </div>
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#192130]">
                  <div
                    className={`h-full rounded-full transition-all ${
                      dl.status === 'failed' ? 'bg-[#EF4444]' : 'bg-[#10B981]'
                    }`}
                    style={{ width: `${Math.min(100, dl.pct)}%` }}
                  />
                </div>
                <div className="mt-1 flex justify-between font-mono text-[10px] text-[#64748B]">
                  <span>
                    {dl.error ? dl.error : `${dl.current_file} (${dl.files_done}/${dl.files_total} files)`}
                  </span>
                  <span>{dl.local_dir}</span>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Search / Curated Grid */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          {hubResults.map((item) => {
            const dl = downloads[item.repo_id];
            const isBusy = dl && (dl.status === 'queued' || dl.status === 'downloading');
            const isDone = item.downloaded || dl?.status === 'completed';

            return (
              <div
                key={item.repo_id}
                className="flex flex-col justify-between rounded-md border border-[#1B2434] bg-[#0C1018] p-3.5"
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <span className="break-all font-mono text-xs font-semibold text-[#E6EDF7]">
                      {item.repo_id}
                    </span>
                    <span className="shrink-0 rounded bg-[#151D2B] px-1.5 py-0.5 font-mono text-[10px] text-[#10B981]">
                      {item.recommended_quant}
                    </span>
                  </div>
                  <div className="mt-1.5 flex flex-wrap gap-2 font-mono text-[10px] text-[#7D8CA3]">
                    <span>{item.params_label}</span>
                    {item.downloads > 0 && <span>{item.downloads.toLocaleString()} dl</span>}
                    {item.likes > 0 && <span>{item.likes.toLocaleString()} likes</span>}
                    {item.gated && <span className="text-[#F59E0B]">Gated</span>}
                  </div>
                  <p className="mt-2 line-clamp-2 text-[11px] leading-relaxed text-[#94A3B8]">
                    {item.description}
                  </p>
                </div>

                <div className="mt-3 flex items-center justify-between border-t border-[#171E2C] pt-2.5">
                  <span className="font-mono text-[10px] text-[#64748B]">{item.pipeline_tag}</span>
                  {isDone ? (
                    <span className="flex items-center gap-1 font-mono text-[11px] font-medium text-[#10B981]">
                      <CheckCircle2 className="h-3.5 w-3.5" /> Installed
                    </span>
                  ) : (
                    <button
                      disabled={Boolean(isBusy)}
                      onClick={() => handleStartDownload(item.repo_id)}
                      className="flex items-center gap-1 rounded bg-[#1E293B] px-2.5 py-1 text-[11px] font-medium text-[#E2E8F0] hover:bg-[#3B82F6] hover:text-white disabled:opacity-50"
                    >
                      {isBusy ? (
                        <>
                          <RefreshCw className="h-3 w-3 animate-spin" /> {dl?.pct ?? 0}%
                        </>
                      ) : (
                        <>
                          <Download className="h-3 w-3 text-[#10B981]" /> Download
                        </>
                      )}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
