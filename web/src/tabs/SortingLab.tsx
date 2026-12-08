import { useState } from "react";
import { postRun } from "../api";
import type { DatasetResponse, RunRecord } from "../api";

interface Props {
  dataset: DatasetResponse | null;
}

export default function SortingLab({ dataset }: Props) {
  const seq = dataset?.sequences.find((s) => s.run === "train4") ?? dataset?.sequences[0];
  const [belt, setBelt] = useState(0.37);
  const [inferenceMs, setInferenceMs] = useState(15);
  const [commMs, setCommMs] = useState(2);
  const [responseMs, setResponseMs] = useState(10);
  const [cooldownMs, setCooldownMs] = useState(15);
  const [threshold, setThreshold] = useState(0.5);
  const [count, setCount] = useState(90);
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [record, setRecord] = useState<RunRecord | null>(null);

  async function run() {
    if (!seq) return;
    setRunning(true);
    setErr(null);
    try {
      const r = await postRun({
        run: seq.run,
        start: seq.start,
        count: Math.min(count, seq.count),
        overrides: {
          "time.belt_speed_m_s": belt,
          "latency.inference_latency_s": inferenceMs / 1000,
          "latency.comm_latency_s": commMs / 1000,
          "latency.actuator_response_s": responseMs / 1000,
          "actuator.cooldown_s": cooldownMs / 1000,
          "controller.confidence_threshold": threshold,
        },
      });
      setRecord(r);
    } catch (e) {
      setErr(String(e));
    } finally {
      setRunning(false);
    }
  }

  const s = record?.summary;
  const outcomes = s
    ? [
        { k: "Scheduled", v: s.scheduling.scheduled, cls: "text-emerald-300" },
        { k: "Rejected", v: s.scheduling.rejected, cls: "text-slate-300" },
        { k: "Missed deadline", v: s.scheduling.missed_deadline, cls: "text-red-300" },
        { k: "Conflict", v: s.scheduling.conflict, cls: "text-amber-300" },
        { k: "Never decided", v: s.scheduling.never_decided, cls: "text-slate-400" },
      ]
    : [];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[320px_1fr] gap-4">
      <aside className="card space-y-3 h-fit">
        <div className="text-sm font-semibold">Controls</div>
        <Slider label="Belt speed (m/s)" min={0.1} max={2.5} step={0.05} value={belt} onChange={setBelt} />
        <Slider label="Inference latency (ms)" min={1} max={100} step={1} value={inferenceMs} onChange={setInferenceMs} />
        <Slider label="Comm latency (ms)" min={0} max={20} step={1} value={commMs} onChange={setCommMs} />
        <Slider label="Actuator response (ms)" min={0} max={50} step={1} value={responseMs} onChange={setResponseMs} />
        <Slider label="Actuator cooldown (ms)" min={0} max={100} step={1} value={cooldownMs} onChange={setCooldownMs} />
        <Slider label="Confidence threshold" min={0} max={1} step={0.05} value={threshold} onChange={setThreshold} />
        <Slider label="Frames to simulate" min={30} max={seq?.count ?? 150} step={10} value={count} onChange={(v) => setCount(Math.round(v))} />
        <button
          disabled={running || !seq}
          onClick={run}
          className="w-full mt-2 px-3 py-2 rounded bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white font-semibold"
        >
          {running ? "Running…" : "Run simulation"}
        </button>
        {err && <div className="text-xs text-red-300 font-mono break-all">{err}</div>}
      </aside>

      <section className="space-y-4">
        {!s && (
          <div className="card text-sm text-slate-300">
            Deterministic for fixed config. Click <span className="font-semibold">Run simulation</span> to replay the extracted SteelDS window through the perception → tracker → controller → actuator pipeline.
          </div>
        )}
        {s && (
          <>
            <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
              {outcomes.map((o) => (
                <div key={o.k} className="card">
                  <div className="stat-label">{o.k}</div>
                  <div className={`stat-value ${o.cls}`}>{o.v}</div>
                </div>
              ))}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <KpiCard label="Copper recovery" value={fmtPct(s.physical_simulated.copper_recovery)} tone="emerald" tag="simulated" />
              <KpiCard label="Steel-stream purity" value={fmtPct(s.physical_simulated.steel_stream_purity)} tone="sky" tag="simulated" />
              <KpiCard label="Steel loss" value={fmtPct(s.physical_simulated.steel_loss)} tone="red" tag="simulated" />
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div className="card">
                <div className="stat-label mb-2">Timing</div>
                <div className="text-sm font-mono text-slate-200 space-y-0.5">
                  <div>frame dt: {(1000 / (belt > 0 ? (belt * (dataset?.scale_px_per_m ?? 1) / 13.7) : 1)).toFixed(2)} ms (computed)</div>
                  <div>frame_skip: {s.frame_skip}</div>
                  <div>processed: {s.frames_processed}  /  dropped: {s.frames_dropped}</div>
                  <div>proc period: {(s.effective_processing_period_s * 1000).toFixed(2)} ms</div>
                </div>
              </div>
              <div className="card">
                <div className="stat-label mb-2">Ground truth (oracle on every frame)</div>
                <div className="text-sm font-mono space-y-0.5">
                  <div>copper tracks: <span className="text-copper">{s.ground_truth.copper_tracks}</span></div>
                  <div>steel tracks: <span className="text-steel">{s.ground_truth.steel_tracks}</span></div>
                  <div>copper_hit (actuated): <span className="text-emerald-300">{s.physical_simulated.copper_hit}</span></div>
                  <div>steel wrongly hit: <span className="text-red-300">{s.physical_simulated.steel_hit_wrongly}</span></div>
                  <div>classification acc (decided): {fmtPct(s.classification_accuracy_on_decided_tracks)}</div>
                </div>
              </div>
            </div>

            <div className="card text-xs font-mono text-slate-400 break-all">
              run_id: {record!.run_id} · created: {record!.created_at}
            </div>
          </>
        )}
      </section>
    </div>
  );
}

function Slider({
  label,
  min,
  max,
  step,
  value,
  onChange,
}: {
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <label className="block">
      <div className="flex justify-between text-xs text-slate-400">
        <span>{label}</span>
        <span className="font-mono text-slate-200">{value}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className="w-full" />
    </label>
  );
}

function KpiCard({ label, value, tone, tag }: { label: string; value: string; tone: "emerald" | "sky" | "red"; tag: "simulated" | "measured" }) {
  const toneCls = { emerald: "text-emerald-300", sky: "text-sky-300", red: "text-red-300" }[tone];
  return (
    <div className="card">
      <div className="flex items-start justify-between">
        <div className="stat-label">{label}</div>
        <span className={`badge badge-${tag}`}>{tag}</span>
      </div>
      <div className={`mt-1 text-3xl font-semibold ${toneCls}`}>{value}</div>
    </div>
  );
}

function fmtPct(x: number): string {
  return `${(100 * x).toFixed(1)}%`;
}
