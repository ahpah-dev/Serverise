import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Cpu,
  Database,
  FlaskConical,
  Gauge,
  LayoutDashboard,
  Server,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { api } from './api';
import { BenchmarkLabView } from './components/BenchmarkLabView';
import { EvalExportView } from './components/EvalExportView';
import { ModelsVramView } from './components/ModelsVramView';
import { OverviewView } from './components/OverviewView';
import { SqlStudioView } from './components/SqlStudioView';
import { TrainingStudioView } from './components/TrainingStudioView';
import {
  AcousticState,
  BenchmarkReport,
  DBConnection,
  DatasetRecord,
  GPUStatus,
  HFDownloadState,
  LogEntry,
  ModelInfo,
  TrainMetric,
  TrainingRun,
} from './types';

type TabId = 'overview' | 'sql' | 'models' | 'train' | 'benchmark' | 'eval';

const NAV_ITEMS: { id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'overview', label: 'Command Center', icon: LayoutDashboard },
  { id: 'sql', label: 'SQL Data Studio', icon: Database },
  { id: 'models', label: 'Models & VRAM', icon: Cpu },
  { id: 'train', label: 'Training Studio', icon: Activity },
  { id: 'benchmark', label: 'Benchmark Lab', icon: Gauge },
  { id: 'eval', label: 'Eval & Export', icon: FlaskConical },
];

export function App() {
  const [tab, setTab] = useState<TabId>('overview');
  const [gpu, setGpu] = useState<GPUStatus | null>(null);
  const [acoustic, setAcoustic] = useState<AcousticState | null>(null);
  const [connections, setConnections] = useState<DBConnection[]>([]);
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState<ModelInfo | null>(null);
  const [runs, setRuns] = useState<TrainingRun[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarkReport[]>([]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [liveMetrics, setLiveMetrics] = useState<TrainMetric[]>([]);
  const [liveLogs, setLiveLogs] = useState<LogEntry[]>([]);
  const [hfDownloads, setHfDownloads] = useState<Record<string, HFDownloadState>>({});

  const refreshAll = useCallback(async () => {
    try {
      const [hw, ac, dbs, ds, mods, rns, bms, logs, dls] = await Promise.all([
        api.getHardware(),
        api.getAcoustic(),
        api.listDatabases(),
        api.listDatasets(),
        api.listModels(),
        api.listRuns(),
        api.listBenchmarks(),
        api.getRunLogs(),
        api.listHFDownloads(),
      ]);
      setGpu(hw);
      setAcoustic(ac);
      setConnections(dbs);
      setDatasets(ds);
      setModels(mods);
      setRuns(rns);
      setBenchmarks(bms);
      setLiveLogs(logs);
      const dlMap: Record<string, HFDownloadState> = {};
      for (const d of dls) dlMap[d.repo_id] = d;
      setHfDownloads(dlMap);
      const running = rns.find((r) => r.status === 'running');
      setActiveRunId(running ? running.id : null);
    } catch {
      // Backend still starting
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  // Live WebSocket telemetry stream
  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/telemetry`);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'hardware') {
          setGpu(msg.data);
          setActiveRunId(msg.active_run_id || null);
        } else if (msg.type === 'train_metric') {
          setLiveMetrics((prev) => [...prev.slice(-300), msg.data]);
        } else if (msg.type === 'log') {
          setLiveLogs((prev) => [...prev.slice(-300), msg.data]);
        } else if (msg.type === 'hf_download') {
          const dl: HFDownloadState = msg.data;
          setHfDownloads((prev) => ({ ...prev, [dl.repo_id]: dl }));
          if (dl.status === 'completed') {
            refreshAll();
          }
        } else if (msg.type === 'run_status') {
          refreshAll();
        }
      } catch {
        // ignore
      }
    };
    return () => ws.close();
  }, [refreshAll]);

  const handleSelectProfile = async (id: string) => {
    try {
      const updated = await api.setAcousticProfile(id);
      setAcoustic(updated);
    } catch {
      // ignore
    }
  };

  const handleLoadRunMetrics = useCallback(async (runId: string) => {
    if (!runId) return;
    try {
      const detail = await api.getRun(runId);
      setLiveMetrics(detail.metrics || []);
    } catch {
      // ignore
    }
  }, []);

  const activeProf = acoustic?.active_profile;

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#0A0D12] text-[#E6EDF7]">
      {/* Top Enterprise Header & Live GPU Telemetry Bar */}
      <header className="flex h-13 shrink-0 items-center justify-between border-b border-[#1F293B] bg-[#0D1119] px-5">
        <div className="flex items-center gap-3">
          <div className="flex h-7 w-7 items-center justify-center rounded border border-[#3B82F6]/40 bg-[#3B82F6]/15">
            <Server className="h-4 w-4 text-[#60A5FA]" />
          </div>
          <div className="flex items-baseline gap-2.5">
            <span className="text-sm font-bold tracking-wide text-white">SERVERISE</span>
            <span className="rounded border border-[#10B981]/30 bg-[#10B981]/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#10B981]">
              {gpu?.is_blackwell ? `BLACKWELL sm_${gpu.compute_capability.replace('.', '')}` : 'ENTERPRISE STUDIO'}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-3 font-mono text-[11px]">
          <div className="hidden items-center gap-4 rounded border border-[#1F293B] bg-[#10151E] px-3 py-1 md:flex">
            <span className="text-[#CBD5E1]">{gpu?.device_name || 'GPU'}</span>
            <span className="text-[#10B981]">
              VRAM {gpu ? `${(gpu.vram_used_mb / 1024).toFixed(1)}/${(gpu.vram_total_mb / 1024).toFixed(1)}G` : '--'}
            </span>
            <span className={gpu?.temp_c && gpu.temp_c > 72 ? 'text-[#F59E0B]' : 'text-[#94A3B8]'}>
              {gpu?.temp_c != null ? `${gpu.temp_c.toFixed(0)}°C` : '--°C'}
            </span>
            <span className="text-[#94A3B8]">
              {gpu?.power_w != null ? `${gpu.power_w.toFixed(0)}W` : '--W'}
            </span>
            <span className="text-[#64748B]">
              Fan {gpu?.fan_pct != null ? `${gpu.fan_pct.toFixed(0)}%` : 'Auto'}
            </span>
          </div>

          {/* Quick Whisper Mode Toggle */}
          <button
            onClick={() =>
              handleSelectProfile(activeProf?.id === 'whisper' ? 'balanced' : 'whisper')
            }
            className={`flex items-center gap-1.5 rounded border px-2.5 py-1 text-[11px] font-medium transition-colors ${
              activeProf?.id === 'whisper'
                ? 'border-[#10B981]/50 bg-[#10B981]/15 text-[#10B981]'
                : 'border-[#28354C] bg-[#151C28] text-[#CBD5E1]'
            }`}
            title="Toggle Whisper Quiet Thermal Mode"
          >
            {activeProf?.id === 'whisper' ? (
              <VolumeX className="h-3.5 w-3.5" />
            ) : (
              <Volume2 className="h-3.5 w-3.5" />
            )}
            <span>{activeProf?.name || 'Whisper Quiet'}</span>
          </button>
        </div>
      </header>

      {/* Main Workspace */}
      <div className="flex min-h-0 flex-1">
        {/* Left Navigation Rail */}
        <aside className="flex w-52 shrink-0 flex-col justify-between border-r border-[#1F293B] bg-[#0D1119] p-3">
          <nav className="space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-xs font-medium transition-colors ${
                    active
                      ? 'border border-[#2A3950] bg-[#151D2B] text-white'
                      : 'border border-transparent text-[#8B9BB4] hover:bg-[#121824] hover:text-[#E2E8F0]'
                  }`}
                >
                  <Icon className={`h-4 w-4 ${active ? 'text-[#3B82F6]' : 'text-[#64748B]'}`} />
                  <span>{item.label}</span>
                  {item.id === 'train' && activeRunId && (
                    <span className="ml-auto h-2 w-2 animate-pulse rounded-full bg-[#10B981]" />
                  )}
                </button>
              );
            })}
          </nav>

          <div className="rounded-md border border-[#1B2434] bg-[#0A0D12] p-3 font-mono text-[10px] text-[#64748B]">
            <div className="text-[#94A3B8]">Serverise v0.1.0</div>
            <div className="mt-1">Apache-2.0 Open Source</div>
            <div className="mt-1 text-[#10B981]">
              {gpu?.sdpa_flash_enabled ? 'Flash SDPA: ON' : 'SDPA: Standard'}
            </div>
          </div>
        </aside>

        {/* Scrollable View Content */}
        <main className="min-w-0 flex-1 overflow-y-auto p-6">
          {tab === 'overview' && (
            <OverviewView
              gpu={gpu}
              acoustic={acoustic}
              datasets={datasets}
              runs={runs}
              onSelectProfile={handleSelectProfile}
              onNavigate={(t) => setTab(t as TabId)}
            />
          )}
          {tab === 'sql' && (
            <SqlStudioView
              connections={connections}
              datasets={datasets}
              models={models}
              onRefresh={refreshAll}
            />
          )}
          {tab === 'models' && (
            <ModelsVramView
              models={models}
              selectedModel={selectedModel}
              onSelectModel={setSelectedModel}
              downloads={hfDownloads}
              onRefreshModels={refreshAll}
            />
          )}
          {tab === 'train' && (
            <TrainingStudioView
              datasets={datasets}
              models={models}
              runs={runs}
              activeRunId={activeRunId}
              liveMetrics={liveMetrics}
              liveLogs={liveLogs}
              onRefresh={refreshAll}
              onSelectRunMetrics={handleLoadRunMetrics}
            />
          )}
          {tab === 'benchmark' && (
            <BenchmarkLabView benchmarks={benchmarks} onRefresh={refreshAll} />
          )}
          {tab === 'eval' && <EvalExportView runs={runs} />}
        </main>
      </div>
    </div>
  );
}

export default App;
