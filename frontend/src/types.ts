export interface GPUStatus {
  cuda_available: boolean;
  device_name: string;
  architecture: string;
  is_blackwell: boolean;
  compute_capability: string;
  cuda_version: string;
  torch_version: string;
  vram_total_mb: number;
  vram_used_mb: number;
  vram_free_mb: number;
  vram_torch_allocated_mb: number;
  vram_torch_reserved_mb: number;
  temp_c: number | null;
  power_w: number | null;
  power_limit_w: number | null;
  power_min_w: number | null;
  power_max_w: number | null;
  power_default_w: number | null;
  fan_pct: number | null;
  sm_clock_mhz: number | null;
  gpu_util_pct: number | null;
  fp8_tensor_cores: boolean;
  bf16_tensor_cores: boolean;
  sdpa_flash_enabled: boolean;
  cpu_pct: number;
  ram_used_gb: number;
  ram_total_gb: number;
}

export interface AcousticProfile {
  id: string;
  name: string;
  description: string;
  target_temp_c: number;
  hard_temp_c: number;
  target_fan_pct: number;
  power_cap_w: number;
  max_cpu_threads: number;
  base_step_pause_ms: number;
  max_cooldown_ms: number;
  below_normal_priority: boolean;
}

export interface AcousticState {
  active_profile: AcousticProfile;
  available_profiles: AcousticProfile[];
  hardware_power_capped: boolean;
  hardware_power_message: string;
}

export interface DBConnection {
  id: string;
  name: string;
  db_type: string;
  uri_or_path: string;
  description: string;
  created_at: number;
}

export interface DBTableSchema {
  name: string;
  row_count: number;
  columns: { name: string; type: string }[];
}

export interface DatasetRecord {
  id: string;
  name: string;
  connection_id: string;
  connection_name?: string;
  connection_type?: string;
  sql_query: string;
  template_format: string;
  system_template: string;
  user_template: string;
  assistant_template: string;
  tokenizer_id: string;
  max_seq_len: number;
  num_examples: number;
  num_packed_bins: number;
  packing_efficiency_pct: number;
  total_real_tokens: number;
  shard_dir: string;
  created_at: number;
}

export interface ModelInfo {
  id: string;
  name: string;
  source: string;
  path_or_repo: string;
  size_gb: number;
  param_billions: number;
  vocab_size: number;
  hidden_size: number;
  num_layers: number;
  architecture: string;
}

export interface VRAMEstimate {
  base_weights_mb: number;
  lora_weights_mb: number;
  optimizer_mb: number;
  logits_peak_mb: number;
  activations_mb: number;
  cuda_context_mb: number;
  total_serverise_mb: number;
  standard_bf16_mb: number;
  vram_saved_mb: number;
  vram_saved_pct: number;
  fits_device: boolean;
  device_vram_mb: number;
}

export interface TrainMetric {
  step: number;
  total_steps?: number;
  loss: number;
  val_loss: number | null;
  lr: number;
  grad_norm: number;
  tokens_per_sec: number;
  vram_mb: number;
  temp_c: number | null;
  power_w: number | null;
  fan_pct: number | null;
  cooldown_ms: number | null;
  step_ms: number | null;
}

export interface TrainingRun {
  id: string;
  name: string;
  dataset_id: string;
  dataset_name?: string;
  model_id: string;
  model_path: string;
  model_source: string;
  quant_mode: string;
  lora_rank: number;
  lora_alpha: number;
  learning_rate: number;
  epochs: number;
  max_steps: number;
  total_steps: number;
  micro_batch_size: number;
  grad_accum_steps: number;
  acoustic_profile: string;
  status: string;
  final_loss: number | null;
  best_val_loss: number | null;
  peak_vram_mb: number | null;
  elapsed_s: number | null;
  checkpoint_dir: string | null;
  error_message: string | null;
  created_at: number;
}

export interface BenchmarkEngineRow {
  engine_name: string;
  quant_mode: string;
  effective_tokens_per_sec: number;
  raw_tokens_per_sec: number;
  step_latency_ms: number;
  peak_vram_mb: number;
  vram_saved_vs_eager_pct: number;
  speedup_vs_eager: number;
  packing_efficiency_pct: number;
  temp_c: number | null;
  power_w: number | null;
  notes: string;
}

export interface BenchmarkReport {
  id?: string;
  created_at?: number;
  device_name: string;
  architecture: string;
  compute_capability: string;
  cuda_version: string;
  workload: Record<string, number>;
  summary: {
    serverise_winner: string;
    speedup_vs_unsloth_baseline: number;
    vram_saved_vs_unsloth_pct: number;
    vram_saved_vs_eager_pct: number;
  };
  results: BenchmarkEngineRow[];
}

export interface EvalRecord {
  id: string;
  run_id: string;
  prompt: string;
  expected_output: string;
  base_output: string;
  tuned_output: string;
  latency_ms: number;
  created_at: number;
}

export interface LogEntry {
  ts: string;
  run_id: string;
  level: string;
  message: string;
}

export interface GGUFQuantPreset {
  id: string;
  label: string;
  description: string;
  attention_quant: string;
  mlp_quant: string;
  embed_quant: string;
  head_quant: string;
  norm_quant: string;
}

export interface GGUFExportResult {
  run_id: string;
  model_id: string;
  format: string;
  gguf_path: string;
  filename: string;
  size_mb: number;
  tensor_count: number;
  quant_spec: {
    preset: string;
    attention_quant: string;
    mlp_quant: string;
    embed_quant: string;
    head_quant: string;
    norm_quant: string;
  };
  quant_breakdown: Record<string, number>;
  exported_at: string;
}

export interface HFHubModel {
  repo_id: string;
  author: string;
  params_label: string;
  recommended_quant: string;
  pipeline_tag: string;
  description: string;
  downloads: number;
  likes: number;
  gated?: boolean;
  curated: boolean;
  downloaded: boolean;
}

export interface HFDownloadState {
  repo_id: string;
  status: 'queued' | 'downloading' | 'completed' | 'cancelled' | 'failed';
  local_dir: string;
  total_bytes: number;
  downloaded_bytes: number;
  pct: number;
  current_file: string;
  files_done: number;
  files_total: number;
  speed_mbps: number;
  error?: string | null;
}
