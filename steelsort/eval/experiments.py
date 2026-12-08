"""Parameter sweeps over `run_simulation`.

Each experiment yields a list of `ExperimentResult` rows. Rows are pure data
(JSON-serialisable) so plotting and tabulation can consume them without
re-running the simulator.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Iterable
import copy

from ..config import SimulationConfig
from ..dataset import Frame
from ..control import run_simulation


@dataclass
class ExperimentResult:
    sweep_name: str
    overrides: dict
    metrics: dict
    config_snapshot: dict


def _apply_dotted(cfg_dump: dict, overrides: dict) -> dict:
    out = copy.deepcopy(cfg_dump)
    for k, v in overrides.items():
        cur = out
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur[p]
        cur[parts[-1]] = v
    return out


def metrics_from_result(r) -> dict:
    """Flatten SimulationResult.summary() to a single row of numbers."""
    s = r.summary()
    sched = s["scheduling"]; phys = s["physical_simulated"]; gt = s["ground_truth"]
    n_unique = sum(sched.values())
    sched_rate = sched["scheduled"] / n_unique if n_unique else 0.0
    miss_rate = sched["missed_deadline"] / n_unique if n_unique else 0.0
    conflict_rate = sched["conflict"] / n_unique if n_unique else 0.0
    return {
        "n_unique_tracks_sim": n_unique,
        "frames_processed": s["frames_processed"],
        "frames_dropped": s["frames_dropped"],
        "frame_skip": s["frame_skip"],
        "effective_processing_period_s": s["effective_processing_period_s"],
        "scheduled": sched["scheduled"],
        "rejected": sched["rejected"],
        "missed_deadline": sched["missed_deadline"],
        "conflict": sched["conflict"],
        "never_decided": sched["never_decided"],
        "scheduled_rate": sched_rate,
        "missed_deadline_rate": miss_rate,
        "conflict_rate": conflict_rate,
        "gt_copper_tracks": gt["copper_tracks"],
        "gt_steel_tracks": gt["steel_tracks"],
        "copper_hit": phys["copper_hit"],
        "steel_hit_wrongly": phys["steel_hit_wrongly"],
        "copper_recovery": phys["copper_recovery"],
        "steel_loss": phys["steel_loss"],
        "steel_stream_purity": phys["steel_stream_purity"],
        "classification_accuracy": s["classification_accuracy_on_decided_tracks"],
    }


def sweep(
    base_cfg: SimulationConfig,
    frames: list[Frame],
    sweep_name: str,
    overrides_list: list[dict],
) -> list[ExperimentResult]:
    """Run `run_simulation` once per override dict.

    Each override is a mapping of dotted config paths to values, e.g.
      {"time.belt_speed_m_s": 0.6, "latency.inference_latency_s": 0.02}.
    """
    base = base_cfg.model_dump()
    out: list[ExperimentResult] = []
    for overrides in overrides_list:
        merged = _apply_dotted(base, overrides)
        cfg = SimulationConfig.model_validate(merged)
        r = run_simulation(cfg, frames)
        out.append(ExperimentResult(
            sweep_name=sweep_name,
            overrides=dict(overrides),
            metrics=metrics_from_result(r),
            config_snapshot=merged,
        ))
    return out


def rows_to_jsonable(rows: Iterable[ExperimentResult]) -> list[dict]:
    return [asdict(r) for r in rows]
