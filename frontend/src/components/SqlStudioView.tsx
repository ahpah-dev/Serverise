import React, { useEffect, useRef, useState } from 'react';
import { Database, Layers, Play, Plus, RefreshCw, Table2, Trash2, Upload } from 'lucide-react';
import { api } from '../api';
import { DBConnection, DBTableSchema, DatasetRecord, ModelInfo } from '../types';

interface Props {
  connections: DBConnection[];
  datasets: DatasetRecord[];
  models: ModelInfo[];
  onRefresh: () => void;
}

export const SqlStudioView: React.FC<Props> = ({ connections, datasets, models, onRefresh }) => {
  const [selectedConnId, setSelectedConnId] = useState<string>('');
  const [tables, setTables] = useState<DBTableSchema[]>([]);
  const [sql, setSql] = useState<string>('SELECT * FROM incidents');
  const [previewCols, setPreviewCols] = useState<string[]>([]);
  const [previewRows, setPreviewRows] = useState<Record<string, unknown>[]>([]);
  const [error, setError] = useState<string>('');
  const [busy, setBusy] = useState<boolean>(false);

  // Add / upload connection state
  const [showAddConn, setShowAddConn] = useState(false);
  const [showUpload, setShowUpload] = useState(false);
  const [uploadName, setUploadName] = useState('');
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [newName, setNewName] = useState('');
  const [newType, setNewType] = useState('sqlite');
  const [newUri, setNewUri] = useState('');

  // Dataset build form
  const [dsName, setDsName] = useState('sre-incident-triage-sft');
  const [templateFormat, setTemplateFormat] = useState('chatml');
  const [sysTpl, setSysTpl] = useState(
    'You are an enterprise SRE incident triage specialist. Produce concise root cause and remediation steps.'
  );
  const [usrTpl, setUsrTpl] = useState('[{severity}] Service: {service_name}\nSummary: {issue_summary}\nLogs: {diagnostic_logs}');
  const [astTpl, setAstTpl] = useState('{resolution_response}');
  const [tokenizerId, setTokenizerId] = useState('builtin-hash-32k');
  const [maxSeqLen, setMaxSeqLen] = useState(512);
  const [buildBanner, setBuildBanner] = useState<string>('');

  useEffect(() => {
    if (!selectedConnId && connections.length > 0) {
      setSelectedConnId(connections[0].id);
    }
  }, [connections, selectedConnId]);

  useEffect(() => {
    if (!selectedConnId) return;
    setError('');
    api
      .getDatabaseSchema(selectedConnId)
      .then((res) => {
        setTables(res.tables);
        if (res.tables.length > 0) {
          const t = res.tables[0];
          const cols = t.columns.map((c) => c.name);
          const defaultSql = `SELECT * FROM ${t.name}`;
          setSql(defaultSql);
          if (cols.includes('issue_summary') && cols.includes('resolution_response')) {
            setDsName('sre-incident-triage-sft');
            setUsrTpl('[{severity}] {service_name}\nIssue: {issue_summary}\nLogs: {diagnostic_logs}');
            setAstTpl('{resolution_response}');
          } else if (cols.includes('user_question') && cols.includes('sql_query')) {
            setDsName('sql-copilot-sft');
            setUsrTpl('Dialect: {dialect}\nSchema:\n{schema_ddl}\n\nQuestion: {user_question}');
            setAstTpl('{sql_query}');
          } else if (cols.length >= 2) {
            setUsrTpl(`{${cols[0]}}`);
            setAstTpl(`{${cols[cols.length - 1]}}`);
          }
          api.previewSQL(selectedConnId, defaultSql, 12).then((p) => {
            setPreviewCols(p.columns);
            setPreviewRows(p.rows);
          }).catch(() => {});
        }
      })
      .catch((e) => setError(e.message));
  }, [selectedConnId]);

  const handleRunPreview = async () => {
    if (!selectedConnId) return;
    setError('');
    setBusy(true);
    try {
      const p = await api.previewSQL(selectedConnId, sql, 20);
      setPreviewCols(p.columns);
      setPreviewRows(p.rows);
    } catch (e: unknown) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleUploadFile = async (file: File | undefined | null) => {
    if (!file) return;
    setError('');
    setUploading(true);
    try {
      const created = await api.uploadDatabase(file, uploadName);
      setShowUpload(false);
      setUploadName('');
      onRefresh();
      setSelectedConnId(created.id);
    } catch (err: unknown) {
      setError((err as Error).message);
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleAddConnection = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    try {
      const created = await api.addDatabase({
        name: newName,
        db_type: newType,
        uri_or_path: newUri,
        description: `${newType.toUpperCase()} data source`,
      });
      setShowAddConn(false);
      setNewName('');
      setNewUri('');
      onRefresh();
      setSelectedConnId(created.id);
    } catch (err: unknown) {
      setError((err as Error).message);
    }
  };

  const handleBuildShard = async () => {
    if (!selectedConnId) return;
    setError('');
    setBuildBanner('');
    setBusy(true);
    try {
      const res = await api.buildDataset({
        name: dsName,
        connection_id: selectedConnId,
        sql_query: sql,
        template_format: templateFormat,
        system_template: sysTpl,
        user_template: usrTpl,
        assistant_template: astTpl,
        tokenizer_id: tokenizerId,
        max_seq_len: maxSeqLen,
        max_rows: 5000,
      });
      setBuildBanner(
        `Packed ${res.num_examples} DB rows into ${res.num_packed_bins} bins (${res.packing_efficiency_pct}% density, ${res.total_real_tokens.toLocaleString()} tokens).`
      );
      onRefresh();
    } catch (err: unknown) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const hfTokenizers = models.filter((m) => m.source === 'local_hf_cache' || m.source === 'local_dir');

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
      {/* Left Sidebar: Connections & Schema Explorer */}
      <div className="space-y-4 xl:col-span-4">
        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
          <div className="flex items-center justify-between border-b border-[#1F293B] pb-3">
            <div className="flex items-center gap-2">
              <Database className="h-4 w-4 text-[#3B82F6]" />
              <h2 className="text-xs font-semibold uppercase tracking-wider text-[#F1F5F9]">
                Database Sources
              </h2>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                onClick={() => {
                  setShowUpload(!showUpload);
                  setShowAddConn(false);
                }}
                className="flex items-center gap-1 rounded border border-[#10B981]/40 bg-[#10B981]/10 px-2 py-1 text-[11px] font-medium text-[#10B981] hover:bg-[#10B981]/20"
              >
                <Upload className="h-3 w-3" /> Upload DB
              </button>
              <button
                onClick={() => {
                  setShowAddConn(!showAddConn);
                  setShowUpload(false);
                }}
                className="flex items-center gap-1 rounded border border-[#28354C] bg-[#151C28] px-2 py-1 text-[11px] text-[#CBD5E1] hover:border-[#3B82F6]"
              >
                <Plus className="h-3 w-3" /> Connect
              </button>
            </div>
          </div>

          {showUpload && (
            <div className="mt-3 space-y-2.5 rounded border border-[#10B981]/30 bg-[#0B0F17] p-3">
              <input
                placeholder="Optional display name (defaults to filename)"
                value={uploadName}
                onChange={(e) => setUploadName(e.target.value)}
                className="w-full rounded border border-[#1F293B] bg-[#10151E] px-2.5 py-1.5 text-xs text-white outline-none focus:border-[#10B981]"
              />
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOver(false);
                  handleUploadFile(e.dataTransfer.files?.[0]);
                }}
                onClick={() => fileInputRef.current?.click()}
                className={`flex cursor-pointer flex-col items-center justify-center rounded border border-dashed px-3 py-5 text-center transition-colors ${
                  dragOver
                    ? 'border-[#10B981] bg-[#10B981]/10'
                    : 'border-[#2B3B54] bg-[#0D121B] hover:border-[#10B981]/70'
                }`}
              >
                <Upload className="mb-1.5 h-5 w-5 text-[#10B981]" />
                <span className="text-xs font-medium text-[#E2E8F0]">
                  {uploading ? 'Verifying & indexing schema...' : 'Drop database file here or click to browse'}
                </span>
                <span className="mt-1 font-mono text-[10px] text-[#64748B]">
                  .db · .sqlite · .duckdb · .parquet · .jsonl · .csv
                </span>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".db,.sqlite,.sqlite3,.duckdb,.ddb,.parquet,.jsonl,.ndjson,.json,.csv"
                  onChange={(e) => handleUploadFile(e.target.files?.[0])}
                  className="hidden"
                />
              </div>
            </div>
          )}

          {showAddConn && (
            <form onSubmit={handleAddConnection} className="mt-3 space-y-2.5 rounded border border-[#263248] bg-[#0B0F17] p-3">
              <input
                required
                placeholder="Connection name (e.g. Production Warehouse)"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                className="w-full rounded border border-[#1F293B] bg-[#10151E] px-2.5 py-1.5 text-xs text-white outline-none focus:border-[#3B82F6]"
              />
              <select
                value={newType}
                onChange={(e) => setNewType(e.target.value)}
                className="w-full rounded border border-[#1F293B] bg-[#10151E] px-2.5 py-1.5 text-xs text-white outline-none"
              >
                <option value="sqlite">SQLite (.db / .sqlite)</option>
                <option value="duckdb">DuckDB / Parquet / JSONL / CSV</option>
                <option value="postgres">PostgreSQL URI</option>
              </select>
              <input
                required
                placeholder="Path (e.g. C:\data\corpus.db or data.parquet) or postgres://..."
                value={newUri}
                onChange={(e) => setNewUri(e.target.value)}
                className="w-full rounded border border-[#1F293B] bg-[#10151E] px-2.5 py-1.5 font-mono text-xs text-white outline-none focus:border-[#3B82F6]"
              />
              <button
                type="submit"
                className="w-full rounded bg-[#3B82F6] py-1.5 text-xs font-medium text-white hover:bg-[#2563EB]"
              >
                Verify & Save Connection
              </button>
            </form>
          )}

          <div className="mt-3 space-y-2">
            {connections.map((c) => (
              <div
                key={c.id}
                onClick={() => setSelectedConnId(c.id)}
                className={`cursor-pointer rounded-md border p-2.5 transition-all ${
                  selectedConnId === c.id
                    ? 'border-[#3B82F6]/70 bg-[#3B82F6]/10'
                    : 'border-[#1B2434] bg-[#0C1018] hover:border-[#2E3C54]'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-xs font-semibold text-[#E6EDF7]">{c.name}</span>
                  <div className="flex shrink-0 items-center gap-1.5">
                    <span className="rounded bg-[#1E293B] px-1.5 py-0.5 font-mono text-[10px] uppercase text-[#94A3B8]">
                      {c.db_type}
                    </span>
                    {!c.id.startsWith('conn_sample_') && (
                      <button
                        onClick={(ev) => {
                          ev.stopPropagation();
                          api.deleteDatabase(c.id).then(() => {
                            if (selectedConnId === c.id) setSelectedConnId('');
                            onRefresh();
                          });
                        }}
                        className="rounded p-0.5 text-[#64748B] hover:text-[#F87171]"
                        title="Remove connection"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    )}
                  </div>
                </div>
                <p className="mt-1 truncate font-mono text-[10px] text-[#64748B]">{c.uri_or_path}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Schema Tree */}
        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
          <div className="mb-3 flex items-center gap-2 border-b border-[#1F293B] pb-2.5">
            <Table2 className="h-4 w-4 text-[#10B981]" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#F1F5F9]">
              Schema Explorer
            </h3>
          </div>
          <div className="space-y-3">
            {tables.map((t) => (
              <div key={t.name} className="rounded border border-[#1B2434] bg-[#0C1018] p-2.5">
                <div className="flex items-center justify-between">
                  <button
                    onClick={() => setSql(`SELECT * FROM ${t.name}`)}
                    className="font-mono text-xs font-semibold text-[#60A5FA] hover:underline"
                  >
                    {t.name}
                  </button>
                  <span className="font-mono text-[10px] text-[#7D8CA3]">
                    {t.row_count >= 0 ? `${t.row_count} rows` : 'table'}
                  </span>
                </div>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {t.columns.map((col) => (
                    <span
                      key={col.name}
                      className="rounded border border-[#1F293B] bg-[#111722] px-1.5 py-0.5 font-mono text-[10px] text-[#94A3B8]"
                    >
                      {col.name}
                      <span className="ml-1 text-[#475569]">{col.type}</span>
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Built Shards */}
        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
          <div className="mb-2.5 flex items-center gap-2 border-b border-[#1F293B] pb-2">
            <Layers className="h-4 w-4 text-[#3B82F6]" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#F1F5F9]">
              Packed Dataset Shards ({datasets.length})
            </h3>
          </div>
          <div className="space-y-2">
            {datasets.map((ds) => (
              <div key={ds.id} className="flex items-center justify-between rounded border border-[#1B2434] bg-[#0C1018] p-2.5">
                <div className="min-w-0">
                  <div className="truncate text-xs font-semibold text-[#E6EDF7]">{ds.name}</div>
                  <div className="mt-0.5 font-mono text-[10px] text-[#10B981]">
                    {ds.num_examples} rows → {ds.num_packed_bins} bins ({ds.packing_efficiency_pct}% packed)
                  </div>
                </div>
                <button
                  onClick={() => api.deleteDataset(ds.id).then(onRefresh)}
                  className="ml-2 rounded p-1 text-[#64748B] hover:bg-[#1E293B] hover:text-[#F87171]"
                  title="Delete shard"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Right Workspace: SQL Editor, Live Table Preview, Prompt Mapper & Packer */}
      <div className="space-y-4 xl:col-span-8">
        {error && (
          <div className="rounded-md border border-[#EF4444]/40 bg-[#EF4444]/10 px-4 py-2.5 text-xs text-[#FCA5A5]">
            {error}
          </div>
        )}
        {buildBanner && (
          <div className="rounded-md border border-[#10B981]/40 bg-[#10B981]/10 px-4 py-2.5 font-mono text-xs text-[#6EE7B7]">
            {buildBanner}
          </div>
        )}

        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
          <div className="mb-2.5 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#E6EDF7]">
              Read-Only SQL Extraction Query
            </span>
            <button
              disabled={busy}
              onClick={handleRunPreview}
              className="flex items-center gap-1.5 rounded bg-[#1E293B] px-3 py-1.5 text-xs font-medium text-[#E6EDF7] hover:bg-[#2B3B54] disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5 text-[#10B981]" /> Run Preview
            </button>
          </div>
          <textarea
            rows={3}
            value={sql}
            onChange={(e) => setSql(e.target.value)}
            className="w-full rounded border border-[#1F293B] bg-[#090C11] p-3 font-mono text-xs text-[#E2E8F0] outline-none focus:border-[#3B82F6]"
          />

          <div className="mt-3 max-h-56 overflow-auto rounded border border-[#1B2434]">
            <table className="w-full text-left text-[11px]">
              <thead className="sticky top-0 bg-[#141A26] font-mono text-[#7D8CA3]">
                <tr>
                  {previewCols.map((c) => (
                    <th key={c} className="border-b border-[#1F293B] px-3 py-2 whitespace-nowrap">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#171E2C]">
                {previewRows.map((row, idx) => (
                  <tr key={idx} className="hover:bg-[#131924]">
                    {previewCols.map((c) => (
                      <td key={c} className="max-w-[240px] truncate px-3 py-1.5 text-[#CBD5E1]">
                        {String(row[c] ?? '')}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Column Template Mapper & FFD Shard Compiler */}
        <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
          <div className="mb-3 flex items-center justify-between border-b border-[#1F293B] pb-2.5">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[#E6EDF7]">
                Prompt Template & FFD Bin-Packing Compiler
              </h3>
              <p className="text-[11px] text-[#7D8CA3]">
                Use {'{column_name}'} placeholders from your SQL output to compile zero-padding memory-mapped shards
              </p>
            </div>
            <button
              disabled={busy}
              onClick={handleBuildShard}
              className="flex items-center gap-1.5 rounded bg-[#10B981] px-3.5 py-1.5 text-xs font-semibold text-[#06221A] hover:bg-[#34D399] disabled:opacity-50"
            >
              {busy ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Layers className="h-3.5 w-3.5" />}
              Compile Packed Shard
            </button>
          </div>

          <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
            <div className="md:col-span-2">
              <label className="mb-1 block text-[11px] text-[#94A3B8]">Shard Name</label>
              <input
                value={dsName}
                onChange={(e) => setDsName(e.target.value)}
                className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 text-xs text-white outline-none focus:border-[#3B82F6]"
              />
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-[#94A3B8]">Chat Format</label>
              <select
                value={templateFormat}
                onChange={(e) => setTemplateFormat(e.target.value)}
                className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 text-xs text-white outline-none"
              >
                <option value="chatml">ChatML (Qwen / Yi)</option>
                <option value="llama3">Llama-3 Instruct</option>
                <option value="alpaca">Alpaca Instruction</option>
                <option value="plain">Plain Text</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-[#94A3B8]">Seq Capacity</label>
              <select
                value={maxSeqLen}
                onChange={(e) => setMaxSeqLen(Number(e.target.value))}
                className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white outline-none"
              >
                <option value={256}>256 tokens</option>
                <option value={512}>512 tokens</option>
                <option value={1024}>1024 tokens</option>
                <option value={2048}>2048 tokens</option>
              </select>
            </div>
          </div>

          <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-3">
            <div>
              <label className="mb-1 block text-[11px] text-[#94A3B8]">System Prompt Template</label>
              <textarea
                rows={3}
                value={sysTpl}
                onChange={(e) => setSysTpl(e.target.value)}
                className="w-full rounded border border-[#1F293B] bg-[#0B0F17] p-2 font-mono text-[11px] text-[#CBD5E1] outline-none focus:border-[#3B82F6]"
              />
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-[#94A3B8]">User / Input Template</label>
              <textarea
                rows={3}
                value={usrTpl}
                onChange={(e) => setUsrTpl(e.target.value)}
                className="w-full rounded border border-[#1F293B] bg-[#0B0F17] p-2 font-mono text-[11px] text-[#CBD5E1] outline-none focus:border-[#3B82F6]"
              />
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-[#94A3B8]">Assistant / Target Template</label>
              <textarea
                rows={3}
                value={astTpl}
                onChange={(e) => setAstTpl(e.target.value)}
                className="w-full rounded border border-[#1F293B] bg-[#0B0F17] p-2 font-mono text-[11px] text-[#CBD5E1] outline-none focus:border-[#3B82F6]"
              />
            </div>
          </div>

          <div className="mt-3">
            <label className="mb-1 block text-[11px] text-[#94A3B8]">Tokenizer</label>
            <select
              value={tokenizerId}
              onChange={(e) => setTokenizerId(e.target.value)}
              className="w-full rounded border border-[#1F293B] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-white outline-none"
            >
              <option value="builtin-hash-32k">builtin-hash-32k (Instant Offline Micro-LM Tokenizer)</option>
              {hfTokenizers.map((m) => (
                <option key={m.id} value={m.path_or_repo}>
                  {m.name} (Local HF Cache)
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>
    </div>
  );
};
