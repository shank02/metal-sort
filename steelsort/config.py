"""Typed config: scale + time model for the SteelDS replay.

The scale (px_per_m) and the per-frame belt travel (m/frame) are measured from
the data in Milestone 0. The simulated belt speed is a free parameter, and the
frame interval is *derived* from it: dt = belt_travel_m_per_frame / belt_speed_m_s.
This keeps the frame-period-vs-inference-latency constraint honest.
"""
from __future__ import annotations
from pathlib import Path
import yaml
from pydantic import BaseModel, Field, field_validator


class ScaleModel(BaseModel):
    """Pixel/metric scale of the captured images."""
    px_per_m: float = Field(3736.0, gt=0, description="Measured rail-to-rail, assumes 1.0 m belt width.")
    image_height_px: int = Field(2160, gt=0)
    image_width_px: int = Field(3840, gt=0)


class TimeModel(BaseModel):
    """How time advances between consecutive label-synchronous frames.

    `belt_travel_px_per_frame` is the measured median per-frame displacement of
    object centroids along the belt axis (M0: 13.7 px/frame at 3840x2160).
    `belt_speed_m_s` is the simulation parameter. `frame_dt_s` is derived.
    """
    belt_travel_px_per_frame: float = Field(13.7, gt=0, description="Measured median y-shift per frame (M0).")
    belt_speed_m_s: float = Field(0.37, gt=0, description="Simulated belt speed. Default = implied recorded speed.")

    @property
    def belt_travel_m_per_frame(self) -> float:
        # requires a ScaleModel.px_per_m to convert; left to SimulationConfig
        raise RuntimeError("Access via SimulationConfig.frame_dt_s / belt_travel_m")


class LineGeometry(BaseModel):
    """Positions along the belt (y, top->bottom in image coordinates).

    Observation line: the y below which a track is considered reliably detected
    and its class/position can be committed to. Actuator line: the y at which
    the air-jet fires. Both expressed as fractions of image height so the same
    config works for raw and working-set resolutions.
    """
    observation_line_frac: float = Field(0.35, ge=0.0, le=1.0)
    actuator_line_frac: float = Field(0.85, ge=0.0, le=1.0)

    @field_validator("actuator_line_frac")
    @classmethod
    def _after_obs(cls, v: float, info):
        obs = info.data.get("observation_line_frac")
        if obs is not None and v <= obs:
            raise ValueError("actuator_line_frac must be greater than observation_line_frac")
        return v


class TrackerConfig(BaseModel):
    """Centroid-distance association with a constant-velocity prior along y.

    `max_match_distance_px` gates the gated nearest-neighbour step. `max_missed_frames`
    bridges brief misses before a track is retired. `min_hits_to_confirm` suppresses
    one-frame flashes from being counted as tracks.
    """
    max_match_distance_px: float = Field(80.0, gt=0)
    max_missed_frames: int = Field(3, ge=0)
    min_hits_to_confirm: int = Field(2, ge=1)
    velocity_prior_px_per_frame: float = Field(13.7, description="Initial velocity (y-axis) applied before the track has history.")


class LatencyConfig(BaseModel):
    """End-to-end perception + decision latency budget. All seconds, all simulated.

    `inference_latency_s` is the perception model's own latency. `comm_latency_s`
    bundles bus/queue overhead between the model and the controller.
    `actuator_response_s` is the delay from issuing a fire command to the pulse
    actually leaving the nozzle.
    """
    inference_latency_s: float = Field(0.015, ge=0.0, description="Per-frame perception latency (simulated).")
    comm_latency_s: float = Field(0.002, ge=0.0)
    actuator_response_s: float = Field(0.010, ge=0.0)


class ActuatorConfig(BaseModel):
    """Single pneumatic-pulse actuator spanning the full belt width (M2 simplification).

    `duration_s` is the pulse length. `cooldown_s` is the recharge after the pulse
    before another fire can start.
    """
    duration_s: float = Field(0.020, gt=0.0)
    cooldown_s: float = Field(0.015, ge=0.0)


class ControllerConfig(BaseModel):
    """Decision policy.

    `confidence_threshold`: minimum class-vote confidence before a copper track
    is scheduled for ejection.
    `min_decision_hits`: a track must have been observed at least this many
    times before the controller commits a decision. Together with the tracker's
    `min_hits_to_confirm` this stabilises the class vote.
    `require_full_visibility_for_decision`: only decide once the track's
    trailing edge has passed the top of the frame (defeats the centroid bias on
    truncated objects, M0 finding).
    """
    confidence_threshold: float = Field(0.5, ge=0.0, le=1.0)
    min_decision_hits: int = Field(2, ge=1)
    require_full_visibility_for_decision: bool = True
    truncation_margin_px: float = Field(2.0, ge=0.0, description="Trailing edge must be at least this far from y=0.")


class SyntheticErrorConfig(BaseModel):
    """Seeded noise applied on top of oracle detections (Mode A only)."""
    enabled: bool = False
    seed: int = 0
    miss_prob: float = Field(0.0, ge=0.0, le=1.0)
    false_prob: float = Field(0.0, ge=0.0, le=1.0, description="Per-frame probability of a spurious detection.")
    class_confusion_prob: float = Field(0.0, ge=0.0, le=1.0, description="Steel<->copper swap.")
    confidence_noise_std: float = Field(0.0, ge=0.0)
    localization_noise_px: float = Field(0.0, ge=0.0)


class SimulationConfig(BaseModel):
    scale: ScaleModel = ScaleModel()
    time: TimeModel = TimeModel()
    geometry: LineGeometry = LineGeometry()
    tracker: TrackerConfig = TrackerConfig()
    latency: LatencyConfig = LatencyConfig()
    actuator: ActuatorConfig = ActuatorConfig()
    controller: ControllerConfig = ControllerConfig()
    synthetic: SyntheticErrorConfig = SyntheticErrorConfig()

    @property
    def belt_travel_m_per_frame(self) -> float:
        return self.time.belt_travel_px_per_frame / self.scale.px_per_m

    @property
    def frame_dt_s(self) -> float:
        return self.belt_travel_m_per_frame / self.time.belt_speed_m_s

    @property
    def belt_speed_px_per_s(self) -> float:
        return self.time.belt_speed_m_s * self.scale.px_per_m

    @property
    def actuator_line_y_px(self) -> float:
        return self.geometry.actuator_line_frac * self.scale.image_height_px

    @property
    def observation_line_y_px(self) -> float:
        return self.geometry.observation_line_frac * self.scale.image_height_px

    @property
    def effective_processing_period_s(self) -> float:
        """Serial pipeline model: can't produce detections faster than this."""
        return max(self.frame_dt_s, self.latency.inference_latency_s + self.latency.comm_latency_s)

    @property
    def frame_skip(self) -> int:
        """How many camera frames must pass between two processed frames (>=1)."""
        import math
        return max(1, math.ceil(self.effective_processing_period_s / self.frame_dt_s))

    @classmethod
    def from_yaml(cls, path: Path) -> "SimulationConfig":
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls.model_validate(data)
