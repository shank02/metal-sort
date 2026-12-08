import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getBenchmarks, getMetrics } from "../api";
import type { BenchmarkPayload, ExperimentRow, MetricsPayload } from "../api";

export default function Performance() {
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkPayload | null>(null);
  const [note, setNote] = useState<string>("");
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const m = await getMetrics();
        const b = await getBenchmarks();
        setMetrics(m.metrics);
        setBenchmark(b.benchmark);
        setNote(`${m.note} · ${b.note}`);
      } catch (e) {
        setErr(String(e));
      }
    })();
  }, []);

  if (err)
    return (
      <div className="card text-red-300">
        {err}
        <div className="text-xs text-slate-400 mt-2">
          Precompute metrics: <span className="font-mono">python -m steelsort.evaluate</span>
        </div>
      </div>
    );

  if (!metrics && !benchmark)
    return (
      <div className="card text-slate-300">
        No precomputed metrics found. Run <span className="font-mono">python -m steelsort.evaluate</span> to populate this tab.
      </div>
    );

  return (
    <div className="space-y-4">
      {benchmark && <BenchmarkCard b={benchmark} />}
      {metrics?.experiments.E1_belt_vs_missed && <E1Card rows={metrics.experiments.E1_belt_vs_missed} />}
      {metrics?.experiments.E4_latency_envelope && <E4Card rows={metrics.experiments.E4_latency_envelope} />}
      {metrics?.experiments.E2_perception_errors && <E2Card rows={metrics.experiments.E2_perception_errors} />}
      {metrics?.experiments.E3_cooldown && <E3Card rows={metrics.experiments.E3_cooldown} />}
      <div className="card text-[11px] text-slate-500">{note}</div>
    </div>
  );
}

function BenchmarkCard({ b }: { b: BenchmarkPayload }) {
  const data = b.stages.map((s) => ({ stage: s.stage, p50: s.p50_ms, p95: s.p95_ms, p99: s.p99_ms }));
  return (
    <div className="card">
      <div className="flex items-center gap-2 mb-3">
        <span className="badge badge-measured">Measured</span>
        <h2 className="text-base font-semibold">
          Proxy model inference latency — {b.model_name} @ {b.image_size_px}px on {b.device}
        </h2>
      </div>
      <p className="text-xs text-slate-400 mb-3">
        YOLO11n-seg never trained on SteelDS. Latency is measured on Apple M2 MPS and fed into the simulator as a configurable input.
      </p>
      <div className="h-56">
        <ResponsiveContainer>
          <BarChart data={data}>
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
            <XAxis dataKey="stage" stroke="#94a3b8" />
            <YAxis stroke="#94a3b8" label={{ value: "ms", angle: -90, position: "insideLeft", fill: "#94a3b8" }} />
            <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
            <Legend />
            <Bar dataKey="p50" fill="#38bdf8" />
            <Bar dataKey="p95" fill="#fb923c" />
            <Bar dataKey="p99" fill="#f87171" />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function E1Card({ rows }: { rows: ExperimentRow[] }) {
  const data = rows.map((r) => ({
    belt: r.overrides["time.belt_speed_m_s"] as number,
    missed: r.metrics.missed_deadline_rate * 100,
    conflict: r.metrics.conflict_rate * 100,
    scheduled: r.metrics.scheduled_rate * 100,
    recovery: r.metrics.copper_recovery * 100,
  }));
  return (
    <div className="card">
      <div className="flex items-center gap-2 mb-2">
        <span className="badge badge-simulated">Simulated</span>
        <h2 className="text-base font-semibold">E1 — Belt speed vs. outcomes</h2>
      </div>
      <div className="h-64">
        <ResponsiveContainer>
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
            <XAxis dataKey="belt" stroke="#94a3b8" label={{ value: "belt (m/s)", position: "insideBottom", offset: -4, fill: "#94a3b8" }} />
            <YAxis stroke="#94a3b8" unit="%" />
            <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
            <Legend />
            <Line type="monotone" dataKey="missed" stroke="#f87171" dot />
            <Line type="monotone" dataKey="conflict" stroke="#fb923c" dot />
            <Line type="monotone" dataKey="scheduled" stroke="#34d399" dot />
            <Line type="monotone" dataKey="recovery" stroke="#38bdf8" dot strokeDasharray="4 2" />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function E2Card({ rows }: { rows: ExperimentRow[] }) {
  const data = rows.map((r) => ({
    miss: (r.overrides["synthetic.miss_prob"] as number) * 100,
    recovery: r.metrics.copper_recovery * 100,
    purity: r.metrics.steel_stream_purity * 100,
    loss: r.metrics.steel_loss * 100,
    cls_acc: r.metrics.classification_accuracy * 100,
  }));
  return (
    <div className="card">
      <div className="flex items-center gap-2 mb-2">
        <span className="badge badge-simulated">Simulated</span>
        <h2 className="text-base font-semibold">E2 — Perception noise vs. recovery / purity / loss</h2>
      </div>
      <div className="h-64">
        <ResponsiveContainer>
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
            <XAxis dataKey="miss" stroke="#94a3b8" label={{ value: "miss_prob (%)", position: "insideBottom", offset: -4, fill: "#94a3b8" }} />
            <YAxis stroke="#94a3b8" unit="%" />
            <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
            <Legend />
            <Line type="monotone" dataKey="recovery" stroke="#38bdf8" dot />
            <Line type="monotone" dataKey="purity" stroke="#34d399" dot />
            <Line type="monotone" dataKey="loss" stroke="#f87171" dot />
            <Line type="monotone" dataKey="cls_acc" stroke="#a78bfa" dot strokeDasharray="4 2" />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function E3Card({ rows }: { rows: ExperimentRow[] }) {
  const data = rows.map((r) => ({
    cooldown_ms: (r.overrides["actuator.cooldown_s"] as number) * 1000,
    scheduled: r.metrics.scheduled,
    conflicts: r.metrics.conflict,
  }));
  return (
    <div className="card">
      <div className="flex items-center gap-2 mb-2">
        <span className="badge badge-simulated">Simulated</span>
        <h2 className="text-base font-semibold">E3 — Cooldown vs. throughput</h2>
      </div>
      <div className="h-56">
        <ResponsiveContainer>
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
            <XAxis dataKey="cooldown_ms" stroke="#94a3b8" label={{ value: "cooldown (ms)", position: "insideBottom", offset: -4, fill: "#94a3b8" }} />
            <YAxis stroke="#94a3b8" />
            <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
            <Legend />
            <Line type="monotone" dataKey="scheduled" stroke="#34d399" dot />
            <Line type="monotone" dataKey="conflicts" stroke="#fb923c" dot />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function E4Card({ rows }: { rows: ExperimentRow[] }) {
  // Envelope: for each latency, find max belt s.t. recovery>=0.6 AND miss_rate<=0.1.
  const byLat = useMemo(() => {
    const m = new Map<number, { belt: number; recovery: number; miss: number }[]>();
    for (const r of rows) {
      const lat = (r.overrides["latency.inference_latency_s"] as number) * 1000;
      const belt = r.overrides["time.belt_speed_m_s"] as number;
      const row = m.get(lat) ?? [];
      row.push({ belt, recovery: r.metrics.copper_recovery, miss: r.metrics.missed_deadline_rate });
      m.set(lat, row);
    }
    return m;
  }, [rows]);
  const data = Array.from(byLat.entries())
    .sort(([a], [b]) => a - b)
    .map(([lat, pts]) => {
      let best = 0;
      for (const p of pts) if (p.recovery >= 0.6 && p.miss <= 0.1) best = Math.max(best, p.belt);
      return { lat_ms: lat, max_belt: best };
    });

  return (
    <div className="card">
      <div className="flex items-center gap-2 mb-2">
        <span className="badge badge-simulated">Simulated</span>
        <h2 className="text-base font-semibold">E4 — Latency envelope (HEADLINE)</h2>
      </div>
      <p className="text-xs text-slate-400 mb-2">
        Max sustainable belt speed for copper recovery ≥ 60% and missed-deadline rate ≤ 10%.
      </p>
      <div className="h-64">
        <ResponsiveContainer>
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
            <XAxis dataKey="lat_ms" stroke="#94a3b8" label={{ value: "inference latency (ms)", position: "insideBottom", offset: -4, fill: "#94a3b8" }} />
            <YAxis stroke="#94a3b8" label={{ value: "max belt (m/s)", angle: -90, position: "insideLeft", fill: "#94a3b8" }} />
            <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
            <Line type="monotone" dataKey="max_belt" stroke="#38bdf8" strokeWidth={2.5} dot />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
