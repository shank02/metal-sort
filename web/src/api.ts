// Thin client for the SteelSort FastAPI backend. Types mirror
// steelsort/api/schemas.py and steelsort/control/simulate.py.

export const API_BASE =
  (import.meta.env.VITE_API_BASE as string | undefined) ?? "http://127.0.0.1:8000";

export interface Detection {
  cls_id: number;
  cls_name: "steel" | "copper";
  centroid_px: [number, number];
  bbox_px: [number, number, number, number];
  leading_edge_y_px: number;
  trailing_edge_y_px: number;
  area_px2: number;
  confidence: number;
  source: "oracle" | "synthetic" | "model";
}

export interface FrameResponse {
  frame_index: number;
  run: string;
  image_width_px: number;
  image_height_px: number;
  image_url: string;
  detections: Detection[];
}

export interface DatasetSequence {
  split: string;
  run: string;
  start: number;
  count: number;
  n_frames_on_disk: number;
}
export interface DatasetResponse {
  root: string;
  sequences: DatasetSequence[];
  class_names: Record<number, string>;
  scale_px_per_m: number;
  note: string;
}

export interface SimulationSummary {
  frames_processed: number;
  frames_dropped: number;
  frame_skip: number;
  effective_processing_period_s: number;
  scheduling: {
    scheduled: number;
    rejected: number;
    missed_deadline: number;
    conflict: number;
    never_decided: number;
  };
  ground_truth: { copper_tracks: number; steel_tracks: number };
  physical_simulated: {
    copper_hit: number;
    steel_hit_wrongly: number;
    copper_recovery: number;
    steel_loss: number;
    steel_stream_purity: number;
  };
  classification_accuracy_on_decided_tracks: number;
}

export interface RunRecord {
  run_id: string;
  sequence: { run: string; start: number; count: number; images_dir?: string };
  summary: SimulationSummary;
  overrides: Record<string, unknown>;
  config_snapshot: Record<string, any>;
  created_at: string;
}

export interface BenchmarkStage {
  stage: string;
  n: number;
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  min_ms: number;
  max_ms: number;
}
export interface BenchmarkPayload {
  model_name: string;
  device: string;
  image_size_px: number;
  n_warmup: number;
  n_measure: number;
  stages: BenchmarkStage[];
  note: string;
}

export interface ExperimentRow {
  sweep_name: string;
  overrides: Record<string, number | boolean | string>;
  metrics: Record<string, number>;
  config_snapshot: Record<string, any>;
}
export interface MetricsPayload {
  sequence: Record<string, unknown>;
  benchmark_measured: BenchmarkPayload | null;
  experiments: Record<string, ExperimentRow[]>;
}

async function getJson<T>(path: string): Promise<T> {
  const r = await fetch(`${API_BASE}${path}`);
  if (!r.ok) throw new Error(`${path} failed: ${r.status} ${await r.text()}`);
  return (await r.json()) as T;
}

export async function getHealth(): Promise<{ status: string; service: string; version: string }> {
  return getJson("/api/health");
}
export async function getDataset(): Promise<DatasetResponse> {
  return getJson("/api/dataset");
}
export async function getFrame(frameId: string): Promise<FrameResponse> {
  return getJson(`/api/frames/${frameId}`);
}
export async function getMetrics(): Promise<{ exists: boolean; metrics: MetricsPayload | null; note: string }> {
  return getJson("/api/metrics");
}
export async function getBenchmarks(): Promise<{
  exists: boolean;
  benchmark: BenchmarkPayload | null;
  note: string;
}> {
  return getJson("/api/benchmarks");
}
export async function postRun(body: {
  run: string;
  start: number;
  count: number;
  overrides: Record<string, number | boolean>;
}): Promise<RunRecord> {
  const r = await fetch(`${API_BASE}/api/simulation/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`run failed: ${r.status} ${await r.text()}`);
  return (await r.json()) as RunRecord;
}
export function frameImageUrl(frameId: string): string {
  return `${API_BASE}/api/frames/${frameId}/image`;
}
