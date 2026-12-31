from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Literal, Mapping, Optional, Tuple
import numpy as np
import pandas as pd

from .geo import LocalNEUFrame

PipelineMode = Literal["train_val", "train", "test"]
IngestionMode = Literal["train_val", "train", "val", "test", "auto", "extrapolate"]

DOCUMENTED_SENSORS: FrozenSet[str] = frozenset(
    {
        "IUKL", "UXYJ", "EGOI", "NYTF", "EUIG",  # Radar
        "ILYS", "MMJJ", "ORFH", "SMFS", "IKJX", "OEPS", "GTYT",  # Passive RF
        "WCFX", "NJQL", "FGIX",  # EO/IR
        "EMXGA",  # Acoustic
        "CEQX", "STUG",  # Cyber
        "VKYY", "QTVS", "YXAB",  # UTM / POS_3D / Other
    }
)

SENSOR_ID_ALIASES: Dict[str, str] = {
    "WVFX": "WCFX",
    "EMXG": "EMXGA",
}


def _coerce_origin_lla_prior(raw: Any) -> Optional[Tuple[float, float, float]]:
    """Normalize an optional (lat_deg, lon_deg[, alt_m]) prior from tuple/list/dict into a 3-float tuple."""
    if raw is None or isinstance(raw, bool):
        return None
    lat_val: Any = None
    lon_val: Any = None
    alt_val: Any = 0.0
    if isinstance(raw, Mapping):
        lat_val = raw.get("lat_deg", raw.get("lat", raw.get("lat0_deg", raw.get("lat0"))))
        lon_val = raw.get("lon_deg", raw.get("lon", raw.get("lon0_deg", raw.get("lon0"))))
        alt_val = raw.get("alt_m", raw.get("alt", raw.get("alt0_m", raw.get("alt0", 0.0))))
    elif isinstance(raw, (tuple, list, np.ndarray)) and len(raw) >= 2:
        lat_val = raw[0]
        lon_val = raw[1]
        alt_val = raw[2] if len(raw) >= 3 and raw[2] is not None else 0.0
    else:
        return None

    try:
        lat_f = float(lat_val)
        lon_f = float(lon_val)
        alt_f = float(alt_val) if alt_val is not None else 0.0
    except (TypeError, ValueError):
        return None

    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        return None
    if not math.isfinite(alt_f):
        alt_f = 0.0
    return (lat_f, lon_f, alt_f)


def _to_json_compatible(obj: Any) -> Any:
    """Recursively convert frozenset/set, NumPy scalars/arrays, Enums, Paths, and non-finite floats for JSON."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, Enum):
        return _to_json_compatible(obj.value)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _to_json_compatible(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _to_json_compatible(v) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        items = [_to_json_compatible(v) for v in obj]
        try:
            return sorted(items)
        except TypeError:
            return items
    if isinstance(obj, (list, tuple)):
        return [_to_json_compatible(v) for v in obj]
    if hasattr(obj, "__dataclass_fields__") and not isinstance(obj, type):
        return _to_json_compatible(asdict(obj))
    return obj


class MeasurementType(str, Enum):
    POS_3D = "pos_3d"
    POS_3D_VEL_3D = "pos_3d_vel_3d"
    POS_3D_VEL_2D = "pos_3d_vel_2d"
    POS_2D = "pos_2d"
    SPHERICAL_3D = "spherical_3d"  # range, azimuth, elevation
    POLAR_2D = "polar_2d"          # range, azimuth
    BEARING_1D = "bearing_1d"      # azimuth only
    METADATA_ONLY = "metadata_only"


@dataclass(frozen=True)
class SensorFileMeta:
    filename: str
    team: str
    sensor_id: str
    canonical_sensor_id: str  # Alias-resolved ID (e.g., WVFX -> WCFX, EMXG -> EMXGA)
    sensor_type: str
    date_yymmdd: str
    start_hhmm: str
    end_hhmm: str
    is_fusion_node: bool
    is_documented: bool


@dataclass
class CanonicalMeasurement:
    timestamp_ns: int
    sensor_id: str
    canonical_sensor_id: str
    team: str
    modality: str
    meas_type: MeasurementType
    sensor_lla: np.ndarray           # [lat_deg, lon_deg, alt_m]
    sensor_neu: np.ndarray           # [n_m, e_m, u_m] in scenario-origin NEU
    z: np.ndarray                    # Measurement vector in NEU / sensor-polar space
    R: Optional[np.ndarray]          # Full reported diagonal covariance (None if partial/unreported)
    raw_object_id: Optional[str] = None
    report_id: Optional[str] = None
    state: Optional[str] = None
    detection_confidence: Optional[float] = None
    raw_classification: Optional[str] = None
    is_quarantined: bool = False     # True for FUSION-NODE / pre-fused feeds
    has_associated_detections: bool = False
    coord_system: Optional[str] = None
    datum: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    clutter_prior: float = 0.20              # Stage 2 P(clutter | detection) in [0.01, 0.99]
    can_initiate: bool = True                # Stage 2 gate for spawning tentative tracks
    preprocess_flags: List[str] = field(default_factory=list)
    reported_stds: Optional[np.ndarray] = None  # Partial or full per-row stds (NaN where unreported)
    sensor_datum: Optional[str] = None          # Datum of sensor_location_z
    calibration_applied: bool = False           # Guard against applying clock/bias offsets twice
    scenario_id: Optional[int] = None           # Multi-episode provenance: Scenario <N>
    iteration_id: Optional[int] = None          # Multi-episode provenance: Iteration <M>


@dataclass
class GroundTruthTrack:
    filename: str
    team: str                        # BLUE (friendly) or RED (hostile)
    drone_name: str
    date_yymmdd: str
    takeoff_hhmm: str
    landing_hhmm: str
    df: pd.DataFrame                 # Sorted & deduplicated by timestamp_ns > 0, includes NEU pos/vel
    raw_start_ts_ns: Optional[int] = None  # Earliest valid raw timestamp_ns prior to coordinate filtering
    raw_end_ts_ns: Optional[int] = None    # Latest valid raw timestamp_ns prior to coordinate filtering
    scenario_id: Optional[int] = None      # Multi-episode provenance: Scenario <N>
    iteration_id: Optional[int] = None     # Multi-episode provenance: Iteration <M>


@dataclass(frozen=True)
class EpisodeDescriptor:
    """
    Lightweight manifest for a single 'Scenario <N>/Iteration <M>' episode discovered
    on disk or inside a .zip archive prior to loading CSV payloads into memory.
    """
    scenario_id: int
    iteration_id: int
    root_path: Path
    is_zip: bool
    episode_rel_dir: str
    sensor_members: Tuple[str, ...]
    ground_truth_members: Tuple[str, ...] = ()
    template_member: Optional[str] = None
    friend_drone_list_members: Tuple[str, ...] = ()

    @property
    def episode_key(self) -> Tuple[int, int]:
        return (self.scenario_id, self.iteration_id)

    @property
    def episode_id(self) -> str:
        return f"scenario_{self.scenario_id}_iteration_{self.iteration_id}"

    @property
    def display_name(self) -> str:
        return f"Scenario {self.scenario_id}/Iteration {self.iteration_id}"

    @property
    def submission_filename(self) -> str:
        return f"{self.episode_id}.xlsx"

    @property
    def has_ground_truth(self) -> bool:
        return len(self.ground_truth_members) > 0


@dataclass(frozen=True)
class FriendlyUASPriors:
    """
    Cooperative Blue-force identification priors parsed from FriendDroneList/ tables
    (serial numbers, platform models, and RF frequencies/bands) without kinematic GT leakage.
    """
    serial_numbers: FrozenSet[str] = frozenset()
    models: FrozenSet[str] = frozenset()
    rf_frequencies_hz: Tuple[float, ...] = ()
    rf_frequency_bands: FrozenSet[str] = frozenset()
    raw_records: Tuple[Dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        clean_serials = frozenset(
            s_clean.upper()
            for s in self.serial_numbers
            if s is not None and (s_clean := str(s).strip().strip("'\"").strip())
        )
        clean_models = frozenset(
            m_clean
            for m in self.models
            if m is not None and (m_clean := str(m).strip())
        )
        clean_bands = frozenset(
            b_clean
            for b in self.rf_frequency_bands
            if b is not None and (b_clean := str(b).strip())
        )
        object.__setattr__(self, "serial_numbers", clean_serials)
        object.__setattr__(self, "models", clean_models)
        object.__setattr__(self, "rf_frequency_bands", clean_bands)

    @property
    def is_empty(self) -> bool:
        return not (
            self.serial_numbers
            or self.models
            or self.rf_frequencies_hz
            or self.rf_frequency_bands
        )

    def matches_serial(self, serial: Optional[str]) -> bool:
        if not serial or not self.serial_numbers:
            return False
        norm = str(serial).strip().strip("'\"").strip().upper()
        if not norm:
            return False
        if norm in self.serial_numbers:
            return True
        for blue_sn in self.serial_numbers:
            if len(norm) >= 12 and len(blue_sn) >= 12 and (norm.endswith(blue_sn) or blue_sn.endswith(norm)):
                return True
        return False

    def matches_model(self, model: Optional[str]) -> bool:
        if not model or not self.models:
            return False
        norm = str(model).strip().upper()
        if not norm:
            return False
        for m in self.models:
            m_up = m.strip().upper()
            if m_up and (norm == m_up or m_up in norm or norm in m_up):
                return True
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "serial_numbers": sorted(self.serial_numbers),
            "models": sorted(self.models),
            "rf_frequencies_hz": list(self.rf_frequencies_hz),
            "rf_frequency_bands": sorted(self.rf_frequency_bands),
            "raw_records": [dict(r) for r in self.raw_records],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FriendlyUASPriors":
        return cls(
            serial_numbers=frozenset(
                str(x).strip().upper() for x in data.get("serial_numbers", []) if str(x).strip()
            ),
            models=frozenset(str(x).strip().upper() for x in data.get("models", []) if str(x).strip()),
            rf_frequencies_hz=tuple(float(x) for x in data.get("rf_frequencies_hz", [])),
            rf_frequency_bands=frozenset(
                str(x).strip().upper() for x in data.get("rf_frequency_bands", []) if str(x).strip()
            ),
            raw_records=tuple(dict(r) for r in data.get("raw_records", [])),
        )


@dataclass
class IngestedEpisode:
    """
    Normalized Stage 1 output for a single 'Scenario <N>/Iteration <M>' episode.
    In test/extrapolation mode, gt_tracks is always empty.
    """
    descriptor: EpisodeDescriptor
    mode: Literal["train", "val", "test", "extrapolate"]
    frame: LocalNEUFrame
    measurements: List[CanonicalMeasurement]
    gt_tracks: List[GroundTruthTrack]
    friend_priors: FriendlyUASPriors = field(default_factory=FriendlyUASPriors)

    @property
    def friendly_uas_priors(self) -> FriendlyUASPriors:
        return self.friend_priors

    @property
    def scenario_id(self) -> int:
        return self.descriptor.scenario_id

    @property
    def iteration_id(self) -> int:
        return self.descriptor.iteration_id

    @property
    def episode_id(self) -> str:
        return self.descriptor.episode_id

    @property
    def display_name(self) -> str:
        return self.descriptor.display_name

    @property
    def submission_filename(self) -> str:
        return self.descriptor.submission_filename

    @property
    def is_training(self) -> bool:
        return self.mode == "train"

    @property
    def is_validation(self) -> bool:
        return self.mode == "val"

    @property
    def is_test(self) -> bool:
        return self.mode in ("test", "extrapolate")

    @property
    def is_labeled(self) -> bool:
        return len(self.non_empty_gt_tracks) > 0

    @property
    def non_empty_gt_tracks(self) -> List[GroundTruthTrack]:
        return [gt for gt in self.gt_tracks if not gt.df.empty]


@dataclass(frozen=True)
class DatasetSplit:
    """
    Disjoint episode-level partition across (scenario_id, iteration_id) units.
    """
    train_descriptors: Tuple[EpisodeDescriptor, ...] = ()
    val_descriptors: Tuple[EpisodeDescriptor, ...] = ()
    test_descriptors: Tuple[EpisodeDescriptor, ...] = ()
    ignored_descriptors: Tuple[EpisodeDescriptor, ...] = ()

    @property
    def ignored_unlabeled_descriptors(self) -> Tuple[EpisodeDescriptor, ...]:
        return tuple(d for d in self.ignored_descriptors if not d.has_ground_truth)

    @property
    def ignored_labeled_descriptors(self) -> Tuple[EpisodeDescriptor, ...]:
        return tuple(d for d in self.ignored_descriptors if d.has_ground_truth)


@dataclass
class SensorCalibrationParams:
    sensor_key: str
    team: str
    sensor_id: str
    meas_type: str
    clock_offset_s: float
    clock_offset_se_s: float
    bias: List[float]
    bias_se: List[float]
    bias_labels: List[str]
    range_convention: Optional[str]  # "3D_slant_range", "2D_ground_range", or None
    recommended_R_diag: List[float]
    apply_clock_offset: bool
    apply_bias: List[bool]
    matched_events_pre: int
    matched_events_post: int
    rmse_norm_pre: float
    rmse_norm_post: float
    converged: bool
    canonical_sensor_id: str = ""
    msl_harmonized: Optional[bool] = None
    geoid_undulation_m: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SensorCalibrationParams":
        allowed = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in allowed}
        obj = cls(**filtered)
        if not obj.canonical_sensor_id:
            raw_id = obj.sensor_id.strip().upper()
            obj.canonical_sensor_id = SENSOR_ID_ALIASES.get(raw_id, raw_id)
        return obj


class ScenarioCalMap(dict):
    """
    JSON-friendly dict keyed by str(scenario_id) that transparently accepts int or str scenario keys.
    """

    def __init__(self, mapping: Optional[Dict[Any, Dict[str, SensorCalibrationParams]]] = None) -> None:
        super().__init__()
        if mapping:
            for k, v in mapping.items():
                self[str(k)] = v

    def __getitem__(self, key: Any) -> Dict[str, SensorCalibrationParams]:
        return super().__getitem__(str(key))

    def __setitem__(self, key: Any, value: Dict[str, SensorCalibrationParams]) -> None:
        super().__setitem__(str(key), value)

    def __contains__(self, key: object) -> bool:
        return super().__contains__(str(key))

    def get(self, key: Any, default: Any = None) -> Any:
        return super().get(str(key), default)


@dataclass
class TrainedModelArtifact:
    """
    Frozen model parameters fitted exclusively on E_train for validation (E_val) and testing (E_test).
    """
    train_episode_ids: Tuple[str, ...] = ()
    val_episode_ids: Tuple[str, ...] = ()
    global_cal_params: Dict[str, SensorCalibrationParams] = field(default_factory=dict)
    per_scenario_cal_params: Dict[str, Dict[str, SensorCalibrationParams]] = field(default_factory=ScenarioCalMap)
    optimal_conf_threshold: float = 0.30
    threshold_grid: Tuple[float, ...] = field(
        default_factory=lambda: tuple(round(0.05 * i, 2) for i in range(1, 20))
    )
    train_f1_by_threshold: Dict[str, float] = field(default_factory=dict)
    empirical_clutter_rate: float = 0.20
    preprocess_config: Dict[str, Any] = field(default_factory=dict)
    tracker_config: Dict[str, Any] = field(default_factory=dict)
    imm_config: Dict[str, Any] = field(default_factory=dict)
    version: str = "3.2"
    postprocess_config: Dict[str, Any] = field(default_factory=dict)
    train_origin_lla_prior: Optional[Tuple[float, float, float]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.per_scenario_cal_params, ScenarioCalMap):
            self.per_scenario_cal_params = ScenarioCalMap(self.per_scenario_cal_params)
        self.train_origin_lla_prior = _coerce_origin_lla_prior(self.train_origin_lla_prior)

    def cal_params_for_scenario(self, scenario_id: Optional[int]) -> Dict[str, SensorCalibrationParams]:
        """
        Return global calibration merged with scenario-specific pooled calibration when available.
        """
        merged: Dict[str, SensorCalibrationParams] = dict(self.global_cal_params)
        if scenario_id is not None and scenario_id in self.per_scenario_cal_params:
            merged.update(self.per_scenario_cal_params[scenario_id])
        return merged

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "version": self.version,
            "train_episode_ids": list(self.train_episode_ids),
            "val_episode_ids": list(self.val_episode_ids),
            "global_cal_params": {
                k: _to_json_compatible(asdict(v)) for k, v in self.global_cal_params.items()
            },
            "per_scenario_cal_params": {
                str(scen): {k: _to_json_compatible(asdict(v)) for k, v in cal_map.items()}
                for scen, cal_map in self.per_scenario_cal_params.items()
            },
            "optimal_conf_threshold": round(float(self.optimal_conf_threshold), 4),
            "threshold_grid": [round(float(t), 4) for t in self.threshold_grid],
            "train_f1_by_threshold": {
                str(k): round(float(v), 5) for k, v in self.train_f1_by_threshold.items()
            },
            "empirical_clutter_rate": round(float(self.empirical_clutter_rate), 5),
            "preprocess_config": _to_json_compatible(dict(self.preprocess_config)),
            "tracker_config": _to_json_compatible(dict(self.tracker_config)),
            "imm_config": _to_json_compatible(dict(self.imm_config)),
            "postprocess_config": _to_json_compatible(dict(self.postprocess_config)),
            "train_origin_lla_prior": (
                [
                    round(float(self.train_origin_lla_prior[0]), 8),
                    round(float(self.train_origin_lla_prior[1]), 8),
                    round(float(self.train_origin_lla_prior[2]), 3),
                ]
                if self.train_origin_lla_prior is not None
                else None
            ),
        }
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainedModelArtifact":
        if "global_cal_params" not in data and data and all(
            isinstance(v, dict) and "meas_type" in v for v in data.values()
        ):
            flat_cal = {k: SensorCalibrationParams.from_dict(v) for k, v in data.items()}
            return cls(global_cal_params=flat_cal)

        global_cal = {
            k: (v if isinstance(v, SensorCalibrationParams) else SensorCalibrationParams.from_dict(v))
            for k, v in data.get("global_cal_params", {}).items()
        }
        per_scen = ScenarioCalMap()
        for scen_key, cal_dict in data.get("per_scenario_cal_params", {}).items():
            per_scen[str(scen_key)] = {
                k: (v if isinstance(v, SensorCalibrationParams) else SensorCalibrationParams.from_dict(v))
                for k, v in cal_dict.items()
            }

        raw_grid = data.get("threshold_grid", [round(0.05 * i, 2) for i in range(1, 20)])
        raw_origin = (
            data.get("train_origin_lla_prior")
            if "train_origin_lla_prior" in data
            else data.get("origin_lla_prior", data.get("campaign_origin_lla"))
        )
        return cls(
            train_episode_ids=tuple(str(x) for x in data.get("train_episode_ids", ())),
            val_episode_ids=tuple(str(x) for x in data.get("val_episode_ids", ())),
            global_cal_params=global_cal,
            per_scenario_cal_params=per_scen,
            optimal_conf_threshold=float(data.get("optimal_conf_threshold", 0.30)),
            threshold_grid=tuple(float(x) for x in raw_grid),
            train_f1_by_threshold={str(k): float(v) for k, v in data.get("train_f1_by_threshold", {}).items()},
            empirical_clutter_rate=float(data.get("empirical_clutter_rate", 0.20)),
            preprocess_config=dict(data.get("preprocess_config", {})),
            tracker_config=dict(data.get("tracker_config", {})),
            imm_config=dict(data.get("imm_config", {})),
            version=str(data.get("version", "3.0")),
            postprocess_config=dict(data.get("postprocess_config", data.get("postprocess_cfg", {}))),
            train_origin_lla_prior=_coerce_origin_lla_prior(raw_origin),
        )

    def to_json(self, path: Optional[str | Path] = None) -> str:
        rendered = json.dumps(self.to_dict(), indent=2)
        if path is not None:
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
        return rendered

    @classmethod
    def from_json(cls, path_or_json: str | Path) -> "TrainedModelArtifact":
        if isinstance(path_or_json, Path):
            raw_text = path_or_json.read_text(encoding="utf-8")
        else:
            s = str(path_or_json).strip()
            if s.startswith("{"):
                raw_text = s
            else:
                raw_text = Path(s).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(raw_text))