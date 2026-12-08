import { useEffect, useState } from "react";
import { getDataset, getHealth } from "./api";
import type { DatasetResponse } from "./api";
import Inspection from "./tabs/Inspection";
import SortingLab from "./tabs/SortingLab";
import Performance from "./tabs/Performance";

type Tab = "inspection" | "lab" | "performance";

export default function App() {
  const [tab, setTab] = useState<Tab>("inspection");
  const [dataset, setDataset] = useState<DatasetResponse | null>(null);
  const [health, setHealth] = useState<string>("...");
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const h = await getHealth();
        setHealth(`${h.service} v${h.version}`);
        setDataset(await getDataset());
      } catch (e) {
        setErr(String(e));
      }
    })();
  }, []);

  return (
    <div className="min-h-full flex flex-col">
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center gap-4">
          <div className="text-lg font-semibold tracking-tight">SteelSort</div>
          <div className="text-xs text-slate-400">Perception-to-actuation sorting simulator</div>
          <div className="ml-auto flex items-center gap-2">
            <span className="badge badge-oracle">Oracle replay</span>
            <span className="text-xs text-slate-500 font-mono">{health}</span>
          </div>
        </div>
        <nav className="max-w-7xl mx-auto px-6 flex gap-2">
          <button
            className={`tab-btn ${tab === "inspection" ? "tab-btn-active" : ""}`}
            onClick={() => setTab("inspection")}
          >
            Inspection
          </button>
          <button
            className={`tab-btn ${tab === "lab" ? "tab-btn-active" : ""}`}
            onClick={() => setTab("lab")}
          >
            Sorting Lab
          </button>
          <button
            className={`tab-btn ${tab === "performance" ? "tab-btn-active" : ""}`}
            onClick={() => setTab("performance")}
          >
            Performance
          </button>
        </nav>
      </header>
      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-6">
        {err && (
          <div className="card border-red-700 bg-red-950/40 mb-4">
            <div className="text-red-300 font-semibold">API error</div>
            <div className="text-xs font-mono mt-1">{err}</div>
            <div className="text-xs text-slate-400 mt-1">
              Start the server: <span className="font-mono">python -m steelsort.serve</span>
            </div>
          </div>
        )}
        {tab === "inspection" && <Inspection dataset={dataset} />}
        {tab === "lab" && <SortingLab dataset={dataset} />}
        {tab === "performance" && <Performance />}
      </main>
      <footer className="border-t border-slate-800 bg-slate-900/60">
        <div className="max-w-7xl mx-auto px-6 py-2 text-[11px] text-slate-500 flex gap-4">
          <span>All physical values shown are <span className="badge badge-simulated">simulated</span> unless tagged <span className="badge badge-measured">measured</span>.</span>
          <span className="ml-auto">SteelDS a1 — controlled-lab imagery — RGB is a proxy for material identity.</span>
        </div>
      </footer>
    </div>
  );
}
