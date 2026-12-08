import { useEffect, useRef, useState } from "react";
import { frameImageUrl, getFrame } from "../api";
import type { DatasetResponse, FrameResponse } from "../api";

interface Props {
  dataset: DatasetResponse | null;
}

function frameId(run: string, idx: number): string {
  return `a1_${run}_${idx.toString().padStart(5, "0")}`;
}

export default function Inspection({ dataset }: Props) {
  const seq = dataset?.sequences.find((s) => s.run === "train4") ?? dataset?.sequences[0];
  const [run, setRun] = useState<string>("train4");
  const [idx, setIdx] = useState<number>(seq?.start ?? 396);
  const [frame, setFrame] = useState<FrameResponse | null>(null);
  const [playing, setPlaying] = useState<boolean>(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (seq) {
      setRun(seq.run);
      setIdx(seq.start);
    }
  }, [seq?.run, seq?.start]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const f = await getFrame(frameId(run, idx));
        if (!cancelled) {
          setFrame(f);
          setErr(null);
        }
      } catch (e) {
        if (!cancelled) setErr(String(e));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [run, idx]);

  const playRef = useRef<number | null>(null);
  useEffect(() => {
    if (!playing || !seq) return;
    playRef.current = window.setInterval(() => {
      setIdx((i) => {
        const next = i + 1;
        return next >= seq.start + seq.count ? seq.start : next;
      });
    }, 150);
    return () => {
      if (playRef.current) window.clearInterval(playRef.current);
    };
  }, [playing, seq]);

  const steelCount = frame?.detections.filter((d) => d.cls_name === "steel").length ?? 0;
  const copperCount = frame?.detections.filter((d) => d.cls_name === "copper").length ?? 0;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[1fr_320px] gap-4">
      <div className="card">
        <div className="flex items-center gap-3 mb-3">
          <span className="badge badge-oracle">Oracle</span>
          <span className="text-sm text-slate-300 font-mono">{frameId(run, idx)}.jpg</span>
          {err && <span className="text-xs text-red-300 font-mono">{err}</span>}
        </div>
        <FrameViewer frame={frame} />
        <div className="flex items-center gap-3 mt-3">
          <button
            className="px-3 py-1 rounded border border-slate-700 hover:bg-slate-800"
            onClick={() => setIdx((i) => Math.max((seq?.start ?? 0), i - 1))}
          >
            ◀
          </button>
          <button
            className="px-3 py-1 rounded bg-sky-600 hover:bg-sky-500 text-white"
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <button
            className="px-3 py-1 rounded border border-slate-700 hover:bg-slate-800"
            onClick={() =>
              setIdx((i) => {
                if (!seq) return i;
                const max = seq.start + seq.count - 1;
                return Math.min(max, i + 1);
              })
            }
          >
            ▶
          </button>
          {seq && (
            <input
              type="range"
              min={seq.start}
              max={seq.start + seq.count - 1}
              value={idx}
              onChange={(e) => setIdx(Number(e.target.value))}
              className="flex-1"
            />
          )}
          <span className="text-xs font-mono text-slate-400 w-24 text-right">
            {idx - (seq?.start ?? 0) + 1} / {seq?.count}
          </span>
        </div>
      </div>

      <aside className="space-y-4">
        <div className="card">
          <div className="stat-label mb-1">Sequence</div>
          <select
            className="w-full bg-slate-950 border border-slate-800 rounded px-2 py-1 text-sm"
            value={run}
            onChange={(e) => setRun(e.target.value)}
          >
            {dataset?.sequences.map((s) => (
              <option key={`${s.split}_${s.run}`} value={s.run}>
                {s.split}/{s.run} · {s.count} frames
              </option>
            ))}
          </select>
          <div className="mt-2 text-xs text-slate-400">Scale: {dataset?.scale_px_per_m} px/m</div>
        </div>
        <div className="card">
          <div className="stat-label mb-2">This frame</div>
          <div className="grid grid-cols-2 gap-2">
            <div>
              <div className="stat-label">Steel</div>
              <div className="stat-value text-steel">{steelCount}</div>
            </div>
            <div>
              <div className="stat-label">Copper</div>
              <div className="stat-value text-copper">{copperCount}</div>
            </div>
          </div>
          <div className="mt-2 text-xs text-slate-400">
            Source: <span className="font-mono">{frame?.detections[0]?.source ?? "—"}</span>
          </div>
        </div>
        <div className="card text-xs leading-relaxed text-slate-400">
          <div className="text-slate-200 font-semibold mb-1">Reading this view</div>
          Outlines are ground-truth polygons scaled from normalized YOLO labels. The <span className="text-amber-300">Oracle</span> badge means detections come from the labels — not a model. Belt moves top-to-bottom; the tracker in the Sorting Lab assigns stable IDs from these.
        </div>
      </aside>
    </div>
  );
}

function FrameViewer({ frame }: { frame: FrameResponse | null }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [w, setW] = useState(0);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    setW(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  if (!frame) return <div ref={containerRef} className="aspect-video bg-slate-800/40 rounded animate-pulse" />;
  const scale = w / frame.image_width_px;
  const h = frame.image_height_px * scale;
  return (
    <div ref={containerRef} className="relative rounded overflow-hidden bg-slate-800">
      <img
        src={frameImageUrl(`a1_${frame.run}_${frame.frame_index.toString().padStart(5, "0")}`)}
        width={w}
        height={h}
        className="block"
        draggable={false}
      />
      <svg
        className="absolute inset-0 pointer-events-none"
        width={w}
        height={h}
        viewBox={`0 0 ${frame.image_width_px} ${frame.image_height_px}`}
        preserveAspectRatio="none"
      >
        {frame.detections.map((d, i) => {
          const [x0, y0, x1, y1] = d.bbox_px;
          const col = d.cls_name === "copper" ? "#d97706" : "#1f77b4";
          return (
            <g key={i}>
              <rect
                x={x0}
                y={y0}
                width={x1 - x0}
                height={y1 - y0}
                fill="none"
                stroke={col}
                strokeWidth={6}
              />
              <circle cx={d.centroid_px[0]} cy={d.centroid_px[1]} r={10} fill={col} />
            </g>
          );
        })}
      </svg>
    </div>
  );
}
