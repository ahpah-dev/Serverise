const BASE = '';

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || JSON.stringify(err);
    } catch {
      msg = await res.text();
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHardware: () => req<import('./types').GPUStatus>('/api/hardware'),
  getAcoustic: () => req<import('./types').AcousticState>('/api/acoustic'),
  setAcousticProfile: (profile_id: string) =>
    req<import('./types').AcousticState>('/api/acoustic/profile', {
      method: 'POST',
      body: JSON.stringify({ profile_id }),
    }),

  listDatabases: () => req<import('./types').DBConnection[]>('/api/databases'),
  addDatabase: (payload: { name: string; db_type: string; uri_or_path: string; description: string }) =>
    req<import('./types').DBConnection>('/api/databases', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  uploadDatabase: async (file: File, name?: string) => {
    const form = new FormData();
    form.append('file', file);
    if (name && name.trim()) form.append('name', name.trim());
    const res = await fetch(`${BASE}/api/databases/upload`, {
      method: 'POST',
      body: form,
    });
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        msg = err.detail || JSON.stringify(err);
      } catch {
        msg = await res.text();
      }
      throw new Error(msg);
    }
    return res.json() as Promise<import('./types').DBConnection>;
  },
  deleteDatabase: (id: string) => req<{ deleted: boolean }>(`/api/databases/${id}`, { method: 'DELETE' }),
  getDatabaseSchema: (id: string) =>
    req<{ tables: import('./types').DBTableSchema[] }>(`/api/databases/${id}/schema`),
  previewSQL: (id: string, sql: string, limit = 20) =>
    req<{ columns: string[]; rows: Record<string, unknown>[]; preview_count: number }>(
      `/api/databases/${id}/preview`,
      { method: 'POST', body: JSON.stringify({ sql, limit }) }
    ),

  listDatasets: () => req<import('./types').DatasetRecord[]>('/api/datasets'),
  buildDataset: (payload: Record<string, unknown>) =>
    req<import('./types').DatasetRecord & { sample_previews: string[] }>('/api/datasets', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deleteDataset: (id: string) => req<{ deleted: boolean }>(`/api/datasets/${id}`, { method: 'DELETE' }),

  listModels: () => req<import('./types').ModelInfo[]>('/api/models'),
  searchHFModels: (q = '', limit = 18) =>
    req<{ query: string; results: import('./types').HFHubModel[]; source: string }>(
      `/api/models/hf-search?q=${encodeURIComponent(q)}&limit=${limit}`
    ),
  listHFDownloads: () => req<import('./types').HFDownloadState[]>('/api/models/downloads'),
  startHFDownload: (repo_id: string, hf_token?: string) =>
    req<import('./types').HFDownloadState>('/api/models/download', {
      method: 'POST',
      body: JSON.stringify({ repo_id, hf_token: hf_token || undefined }),
    }),
  cancelHFDownload: (repo_id: string) =>
    req<{ cancelled: boolean }>('/api/models/download/cancel', {
      method: 'POST',
      body: JSON.stringify({ repo_id }),
    }),
  deleteLocalModel: (modelId: string) =>
    req<{ deleted: boolean }>(`/api/models/${encodeURIComponent(modelId)}`, { method: 'DELETE' }),
  estimateVRAM: (payload: Record<string, unknown>) =>
    req<import('./types').VRAMEstimate>('/api/models/vram-estimate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listRuns: () => req<import('./types').TrainingRun[]>('/api/runs'),
  getRun: (id: string) =>
    req<import('./types').TrainingRun & { metrics: import('./types').TrainMetric[] }>(`/api/runs/${id}`),
  getRunLogs: () => req<import('./types').LogEntry[]>('/api/runs/logs'),
  startRun: (payload: Record<string, unknown>) =>
    req<import('./types').TrainingRun>('/api/runs', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  pauseRun: (id: string) => req(`/api/runs/${id}/pause`, { method: 'POST' }),
  resumeRun: (id: string) => req(`/api/runs/${id}/resume`, { method: 'POST' }),
  stopRun: (id: string) => req(`/api/runs/${id}/stop`, { method: 'POST' }),

  listBenchmarks: () => req<import('./types').BenchmarkReport[]>('/api/benchmarks'),
  runBenchmark: (payload: Record<string, unknown>) =>
    req<import('./types').BenchmarkReport>('/api/benchmarks/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listEvals: (runId?: string) =>
    req<import('./types').EvalRecord[]>(runId ? `/api/eval?run_id=${encodeURIComponent(runId)}` : '/api/eval'),
  runEval: (payload: { run_id: string; prompt: string; expected_output?: string; max_new_tokens?: number }) =>
    req<import('./types').EvalRecord>('/api/eval', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  exportRun: (run_id: string, export_name?: string) =>
    req<{ export_dir: string; manifest: Record<string, unknown> }>('/api/export', {
      method: 'POST',
      body: JSON.stringify({ run_id, export_name }),
    }),
  listGGUFQuantPresets: () =>
    req<{ presets: import('./types').GGUFQuantPreset[]; quant_types: string[] }>('/api/export/quant-presets'),
  exportGGUF: (payload: {
    run_id: string;
    export_name?: string;
    preset: string;
    attention_quant?: string;
    mlp_quant?: string;
    embed_quant?: string;
    head_quant?: string;
    norm_quant?: string;
  }) =>
    req<import('./types').GGUFExportResult>('/api/export/gguf', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
