from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import copy
import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, cast
import uuid
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import gammaln
from scipy.stats import chi2

from stage1.calibrate import SensorCalibrationParams
from stage1.ingest import SENSOR_ID_ALIASES
from stage1.models import CanonicalMeasurement, MeasurementType
from .attributes import AttributeFusionState, TrackAttributesSnapshot
from .imm_ukf import (
    IMMConfig,
    IMMUKF,
    ModeMeasurementStats,
    PredictionTransition,
    SmoothingCheckpoint,
    ensure_spd,
    run_imm_urts_smoother,
    safe_cholesky,
)

try:
    from stage1.models import FriendlyUASPriors
except ImportError:
    FriendlyUASPriors = Any  # type: ignore[misc,assignment]

if TYPE_CHECKING:
    from .postprocess import TrackFragment

EpisodeKey = Tuple[Optional[int], Optional[int]]

KAPPA_FROZEN_HOLD_R: float = 9.0

_3D_ALT_MEAS_TYPES = (
    MeasurementType.POS_3D,
    MeasurementType.POS_3D_VEL_3D,
    MeasurementType.POS_3D_VEL_2D,
    MeasurementType.SPHERICAL_3D,
)

DEFAULT_R_DIAG: Dict[MeasurementType, np.ndarray] = {
    MeasurementType.POS_3D: np.array([15.0**2, 15.0**2, 20.0**2]),
    MeasurementType.POS_3D_VEL_3D: np.array([15.0**2, 15.0**2, 20.0**2, 3.0**2, 3.0**2, 3.0**2]),
    MeasurementType.POS_3D_VEL_2D: np.array([15.0**2, 15.0**2, 20.0**2, 3.0**2, 3.0**2]),
    MeasurementType.POS_2D: np.array([25.0**2, 25.0**2]),
    MeasurementType.SPHERICAL_3D: np.array([25.0**2, np.deg2rad(2.0)**2, np.deg2rad(2.0)**2]),
    MeasurementType.POLAR_2D: np.array([25.0**2, np.deg2rad(3.0)**2]),
    MeasurementType.BEARING_1D: np.array([np.deg2rad(4.0)**2]),
}


_CHI2_GATE_CACHE: Dict[Tuple[float, int], float] = {}


def _chi2_ppf_cached(gate_prob: float, df: int) -> float:
    """Memoized chi-square quantile lookup to avoid per-detection scipy.stats.chi2.ppf overhead."""
    key = (round(float(gate_prob), 6), int(df))
    val = _CHI2_GATE_CACHE.get(key)
    if val is None:
        val = float(chi2.ppf(gate_prob, df=df))
        _CHI2_GATE_CACHE[key] = val
    return val


def _canonical_id(meas: CanonicalMeasurement) -> str:
    raw = (meas.canonical_sensor_id or meas.sensor_id).strip().upper()
    return SENSOR_ID_ALIASES.get(raw, raw)


def _is_utm_measurement(meas: CanonicalMeasurement) -> bool:
    sid = _canonical_id(meas)
    if sid in {"VKYY", "QTVS"}:
        return True
    parts = [p.strip() for p in meas.modality.upper().split("--") if p.strip()]
    if parts and parts[0] == "UTM":
        return True
    meta = getattr(meas, "metadata", None)
    return bool(isinstance(meta, dict) and meta.get("is_cooperative") is True)


def _is_primary_cyber_or_utm(meas: CanonicalMeasurement) -> bool:
    sid = _canonical_id(meas)
    if sid in {"CEQX", "STUG", "VKYY", "QTVS"}:
        return True
    parts = [p.strip() for p in meas.modality.upper().split("--") if p.strip()]
    return bool(parts and parts[0] in {"UTM", "CYBER"})


def _has_preprocess_tag(meas: CanonicalMeasurement, tag: str) -> bool:
    flags = getattr(meas, "preprocess_flags", ()) or ()
    if tag in flags:
        return True
    meta = getattr(meas, "metadata", None)
    return bool(isinstance(meta, dict) and meta.get(tag))


def _is_frozen_hold(meas: CanonicalMeasurement) -> bool:
    return _has_preprocess_tag(meas, "is_frozen_hold")


def _is_downgraded_const_range_ray(meas: CanonicalMeasurement) -> bool:
    return (
        _has_preprocess_tag(meas, "placeholder_const_range_downgraded")
        or _has_preprocess_tag(meas, "placeholder_const_range")
    )


def _is_alt0_downcast_pos2d(meas: CanonicalMeasurement) -> bool:
    return _has_preprocess_tag(meas, "alt0_cyber_rf_downcast_pos2d")


def _measurement_trusts_velocity(meas: CanonicalMeasurement) -> bool:
    meta = getattr(meas, "metadata", None)
    if isinstance(meta, dict) and meta.get("trust_reported_velocity") is False:
        return False
    return _canonical_id(meas) != "VKYY"


def _coerce_cal_param_dict(
    raw_map: Optional[Mapping[str, Any]],
) -> Dict[str, SensorCalibrationParams]:
    if not raw_map:
        return {}
    out: Dict[str, SensorCalibrationParams] = {}
    for k, v in raw_map.items():
        if isinstance(v, SensorCalibrationParams):
            out[str(k)] = v
        elif isinstance(v, Mapping):
            out[str(k)] = SensorCalibrationParams(**dict(v))
    return out


def resolve_episode_cal_params(
    global_cal_params: Optional[Mapping[str, Any]],
    per_scenario_cal_params: Optional[Mapping[Any, Mapping[str, Any]]] = None,
    scenario_id: Optional[int] = None,
) -> Dict[str, SensorCalibrationParams]:
    """
    Merge global calibration parameters with scenario-specific overrides for `scenario_id`
    (supporting int keys `1`, string keys `"1"`, or prefixed keys `"scenario_1"`).
    """
    merged = _coerce_cal_param_dict(global_cal_params)
    if per_scenario_cal_params and scenario_id is not None:
        candidate_keys = (scenario_id, str(scenario_id), f"scenario_{scenario_id}")
        for ck in candidate_keys:
            if ck in per_scenario_cal_params and per_scenario_cal_params[ck]:
                merged.update(_coerce_cal_param_dict(per_scenario_cal_params[ck]))
                break
    return merged


@dataclass
class TrackerConfig:
    gate_prob: float = 0.99
    p_d: float = 0.85
    clutter_density: float = 1e-6
    use_gate_normalized_clutter: bool = True
    expected_fa_per_gate: float = 0.06
    clutter_scale_min: float = 0.1
    clutter_scale_max: float = 50.0
    scan_window_ns: int = 25_000_000
    slice_scans_at_grid: bool = False
    grid_step_ns: int = 100_000_000
    confirm_hits: int = 3
    confirm_window_s: float = 4.0
    min_confirm_span_s: float = 0.15
    max_coast_s: float = 3.5
    max_tentative_coast_s: float = 2.0
    max_export_cov_trace_m2: float = 14_000.0
    clutter_suppress_threshold: float = 0.95
    bearing_triang_window_s: float = 1.5
    bearing_triang_min_angle_deg: float = 12.0
    bearing_triang_min_baseline_m: float = 25.0
    bearing_triang_min_range_m: float = 10.0
    bearing_triang_max_range_m: float = 6_000.0
    associated_detection_r_inflation: float = 1.35
    frozen_hold_r_inflation: float = KAPPA_FROZEN_HOLD_R
    calibrated_r_floor_ratio: float = 0.85
    oosm_max_age_s: float = 10.0
    stitch_max_gap_s: float = 12.0
    stitch_max_dist_m: float = 120.0
    duplicate_birth_horiz_m: float = 50.0
    duplicate_birth_vert_m: float = 75.0
    merge_duplicate_pos_m: float = 32.0
    merge_duplicate_vel_mps: float = 8.0
    use_quarantined_for_kinematics: bool = False
    use_quarantined_for_attributes: bool = True
    enable_kinematic_class_hints: bool = True
    object_id_continuity_bonus: float = 1.50
    jpda_max_exact_edges: int = 6

    class_conf_threshold: float = 0.40
    id_conf_threshold: float = 0.65

    smoothing_mode: str = "none"
    smoothing_lag_s: float = 2.0
    smooth_attributes: bool = True
    retroactive_confirm_export: bool = False

    imm: IMMConfig = field(default_factory=IMMConfig)

    def __post_init__(self) -> None:
        """Reconstruct nested dataclass fields that were flattened to dicts by asdict/JSON round-trip."""
        if isinstance(self.imm, (dict, Mapping)):
            valid = {f.name for f in IMMConfig.__dataclass_fields__.values()}
            self.imm = IMMConfig(**{k: v for k, v in self.imm.items() if k in valid})


@dataclass
class Track:
    internal_id: int
    track_uuid: str
    imm: IMMUKF
    attrs: AttributeFusionState
    created_ts_ns: int
    last_update_ts_ns: int
    last_predict_ts_ns: int
    confirmed: bool = False
    confirmed_ts_ns: Optional[int] = None
    hit_timestamps_ns: List[int] = field(default_factory=list)
    sensor_object_links: Set[Tuple[str, str, str]] = field(default_factory=set)
    history: List[SmoothingCheckpoint] = field(default_factory=list)
    _pending_transition: Optional[PredictionTransition] = None
    has_range_or_pos_hit: bool = True
    has_3d_alt_hit: bool = False
    bearing_sensor_hits: Dict[str, int] = field(default_factory=dict)

    # v3.2 Stage 3.5 TrackFragment history & provenance fields
    posterior_timestamps_ns: List[int] = field(default_factory=list)
    posterior_states_7d: List[np.ndarray] = field(default_factory=list)
    posterior_covs_7d: List[np.ndarray] = field(default_factory=list)
    measurements: List[CanonicalMeasurement] = field(default_factory=list)
    _measurement_obj_ids: Set[int] = field(default_factory=set)
    fragment_sensor_keys: Set[str] = field(default_factory=set)
    fragment_raw_object_ids: Set[str] = field(default_factory=set)
    is_cooperative: bool = False
    non_frozen_hits: int = 0

    def age_since_hit_s(self, ts_ns: int) -> float:
        return (ts_ns - self.last_update_ts_ns) * 1e-9


@dataclass
class NativeTrackSample:
    """Non-interpolated native event-timestamp track posterior emission (default v3.0 output)."""
    timestamp_ns: int
    track_uuid: str
    x_post: np.ndarray          # (7,) posterior [n, e, u, vn, ve, vu, omega] in episode NEU
    cov_pos_neu: np.ndarray     # (3, 3) positional covariance in episode NEU
    attrs: TrackAttributesSnapshot

    @property
    def pos_neu(self) -> np.ndarray:
        return self.x_post[0:3]

    @property
    def vel_neu(self) -> np.ndarray:
        return self.x_post[3:6]


@dataclass
class SampledTrackState:
    """100 ms UTC time-interpolated grid track state (--time-interpolation output)."""
    track_uuid: str
    pos_neu: np.ndarray                      # [n, e, u] meters in episode NEU
    cov_pos_neu: np.ndarray                  # 3x3 positional covariance in episode NEU
    attrs: TrackAttributesSnapshot
    vel_neu: Optional[np.ndarray] = None     # [vn, ve, vu] m/s in episode NEU
    x_post: Optional[np.ndarray] = None      # Full 7D state [n, e, u, vn, ve, vu, omega]


def _solve_jpda_cluster(
    log_lik_matrix: np.ndarray,
    gate_mask: np.ndarray,
    p_d: float,
    p_g: float,
    clutter_density: float | np.ndarray = 1e-6,
    max_exact_edges: int = 6,
    log_clutter_density: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute marginal association probabilities betas (n_tracks, n_meas) and beta_0 (n_tracks,)
    for one connected component of gated tracks and measurements (Math Spec v3.0 Section 3.3).
    """
    n_t, n_m = log_lik_matrix.shape
    num_edges = int(np.sum(gate_mask))

    if log_clutter_density is not None:
        log_clutter_vec = np.asarray(log_clutter_density, dtype=np.float64)
        if log_clutter_vec.shape != (n_m,):
            raise ValueError(f"log_clutter_density shape {log_clutter_vec.shape} != ({n_m},)")
    else:
        if np.ndim(clutter_density) == 0:
            clutter_vec = np.full(n_m, float(clutter_density), dtype=np.float64)
        else:
            clutter_vec = np.asarray(clutter_density, dtype=np.float64)
            if clutter_vec.shape != (n_m,):
                raise ValueError(f"clutter_density vector length {clutter_vec.shape} != n_m ({n_m})")
        log_clutter_vec = np.log(np.maximum(clutter_vec, 1e-300))

    detect_gate_prob = max(p_d * p_g, 1e-9)
    miss_weight = max(1.0 - p_d * p_g, 1e-6)
    log_pd_pg_over_miss = float(np.log(detect_gate_prob) - np.log(miss_weight))

    if num_edges > max_exact_edges or n_t > 4 or n_m > 6:
        aug_cost = np.full((n_t, n_m + n_t), 1e9, dtype=np.float64)
        for i in range(n_t):
            aug_cost[i, n_m + i] = 0.0
            for j in range(n_m):
                if gate_mask[i, j]:
                    log_lr = log_pd_pg_over_miss + float(log_lik_matrix[i, j]) - float(log_clutter_vec[j])
                    aug_cost[i, j] = -log_lr

        r_ind, c_ind = linear_sum_assignment(aug_cost)
        betas = np.zeros((n_t, n_m), dtype=np.float64)
        beta_0 = np.ones(n_t, dtype=np.float64)
        for r, c in zip(r_ind, c_ind):
            if c < n_m and gate_mask[r, c]:
                log_lr = float(np.clip(-aug_cost[r, c], -50.0, 50.0))
                lr = float(np.exp(log_lr))
                b = lr / (1.0 + lr)
                betas[r, c] = b
                beta_0[r] = 1.0 - b
        return betas, beta_0

    edge_ratio = np.zeros((n_t, n_m), dtype=np.float64)
    for i in range(n_t):
        for j in range(n_m):
            if gate_mask[i, j]:
                log_lr = log_pd_pg_over_miss + float(log_lik_matrix[i, j]) - float(log_clutter_vec[j])
                edge_ratio[i, j] = float(np.exp(np.clip(log_lr, -80.0, 80.0)))

    used_meas = [False] * n_m
    accum_beta = np.zeros((n_t, n_m), dtype=np.float64)
    accum_miss = np.zeros(n_t, dtype=np.float64)
    total_w = 0.0
    assignment = [-1] * n_t

    def dfs(t_idx: int, cur_w: float) -> None:
        nonlocal total_w
        if t_idx == n_t:
            total_w += cur_w
            for ti, mj in enumerate(assignment):
                if mj == -1:
                    accum_miss[ti] += cur_w
                else:
                    accum_beta[ti, mj] += cur_w
            return

        assignment[t_idx] = -1
        dfs(t_idx + 1, cur_w)

        for mj in range(n_m):
            if gate_mask[t_idx, mj] and not used_meas[mj]:
                used_meas[mj] = True
                assignment[t_idx] = mj
                dfs(t_idx + 1, cur_w * edge_ratio[t_idx, mj])
                used_meas[mj] = False

    dfs(0, 1.0)
    if total_w <= 0.0 or not np.isfinite(total_w):
        return np.zeros((n_t, n_m)), np.ones(n_t)
    return accum_beta / total_w, accum_miss / total_w


def _triangulate_bearings_with_cov(
    s1: np.ndarray,
    az1: float,
    var_az1: float,
    s2: np.ndarray,
    az2: float,
    var_az2: float,
    min_angle_deg: float,
    max_range_m: float = 15_000.0,
    min_baseline_m: float = 25.0,
    min_range_m: float = 10.0,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    2D horizontal intersection of two BEARING_1D rays with midpoint initialization and
    first-order cross-range error covariance P_ne (Math Spec v3.0 Section 3.4).
    """
    if s1.size < 3 or s2.size < 3 or not (np.all(np.isfinite(s1[:2])) and np.all(np.isfinite(s2[:2]))):
        return None
    dp = s2[:2] - s1[:2]
    if float(np.hypot(dp[0], dp[1])) < min_baseline_m:
        return None

    u1 = np.array([np.cos(az1), np.sin(az1)], dtype=np.float64)
    u2 = np.array([np.cos(az2), np.sin(az2)], dtype=np.float64)
    det12 = float(u1[0] * u2[1] - u1[1] * u2[0])  # sin(az2 - az1)
    min_sin = float(np.sin(np.deg2rad(min_angle_deg)))
    if abs(det12) < min_sin:
        return None

    rho1 = float((dp[0] * u2[1] - dp[1] * u2[0]) / det12)
    rho2 = float((dp[0] * u1[1] - dp[1] * u1[0]) / det12)
    if rho1 < min_range_m or rho2 < min_range_m or rho1 > max_range_m or rho2 > max_range_m:
        return None

    p1_ne = s1[:2] + rho1 * u1
    p2_ne = s2[:2] + rho2 * u2
    pos_2d = 0.5 * (p1_ne + p2_ne)

    u1_perp = np.array([-u1[1], u1[0]], dtype=np.float64)
    u2_perp = np.array([-u2[1], u2[0]], dtype=np.float64)
    s_var1 = max(float(var_az1), np.deg2rad(0.5) ** 2)
    s_var2 = max(float(var_az2), np.deg2rad(0.5) ** 2)
    inv_sin2 = 1.0 / max(det12 * det12, 1e-6)
    P_ne_raw = inv_sin2 * (
        (rho1 * rho1) * s_var1 * np.outer(u1_perp, u1_perp)
        + (rho2 * rho2) * s_var2 * np.outer(u2_perp, u2_perp)
    )
    eigvals, eigvecs = np.linalg.eigh(0.5 * (P_ne_raw + P_ne_raw.T))
    eigvals = np.clip(eigvals, 15.0**2, 5_000.0**2)
    P_ne = 0.5 * ((eigvecs * eigvals) @ eigvecs.T + ((eigvecs * eigvals) @ eigvecs.T).T)

    u1_alt = float(s1[2]) if np.isfinite(s1[2]) else 0.0
    u2_alt = float(s2[2]) if np.isfinite(s2[2]) else 0.0
    alt_guess = 0.5 * (u1_alt + u2_alt) + 40.0
    pos_3d = np.array([pos_2d[0], pos_2d[1], alt_guess], dtype=np.float64)
    return pos_3d, P_ne


def _triangulate_bearings(
    s1: np.ndarray,
    az1: float,
    s2: np.ndarray,
    az2: float,
    min_angle_deg: float,
    max_range_m: float = 15_000.0,
    min_baseline_m: float = 25.0,
    min_range_m: float = 10.0,
) -> Optional[np.ndarray]:
    """2D horizontal intersection midpoint of two BEARING_1D rays (backward-compatible wrapper)."""
    res = _triangulate_bearings_with_cov(
        s1=s1,
        az1=az1,
        var_az1=float(DEFAULT_R_DIAG[MeasurementType.BEARING_1D][0]),
        s2=s2,
        az2=az2,
        var_az2=float(DEFAULT_R_DIAG[MeasurementType.BEARING_1D][0]),
        min_angle_deg=min_angle_deg,
        max_range_m=max_range_m,
        min_baseline_m=min_baseline_m,
        min_range_m=min_range_m,
    )
    return res[0] if res is not None else None


def _grid_bucket_id(
    ts_ns: int,
    grid_step_ns: int,
    sorted_grid_ts: Optional[Sequence[int]] = None,
) -> int:
    """
    Assign timestamp `ts_ns` to its causal 100 ms UTC grid interval (t_{g-1}, t_g] so
    measurements with ts_ns <= t_g are never batched with measurements at ts_ns > t_g.
    """
    if sorted_grid_ts is not None and len(sorted_grid_ts) > 0:
        return int(bisect_left(sorted_grid_ts, ts_ns))
    step = max(int(grid_step_ns), 1)
    return int((ts_ns - 1) // step)


class MultiTargetTracker:
    """
    Asynchronous multi-sensor C-UAS tracker with 7D IMM-UKF, Stage 2 clutter-aware
    heterogeneous-R connected-component JPDA, FriendDroneList/SAPIENT Bayesian attribute
    fusion, default native event-timestamp emission, Stage 3.5 TrackFragment export,
    and optional 100 ms IMM-URTS smoothing.
    """

    def __init__(
        self,
        cfg: Optional[TrackerConfig] = None,
        cal_params: Optional[Mapping[str, Any]] = None,
        friendly_priors: Optional[FriendlyUASPriors] = None,
        *,
        per_scenario_cal_params: Optional[Mapping[Any, Mapping[str, Any]]] = None,
        scenario_id: Optional[int] = None,
    ) -> None:
        self.cfg = cfg or TrackerConfig()
        if self.cfg.smoothing_mode not in ("none", "fixed_lag", "batch"):
            raise ValueError(f"Invalid smoothing_mode: {self.cfg.smoothing_mode}")

        self._base_cal_params = _coerce_cal_param_dict(cal_params)
        self._per_scenario_cal_params = per_scenario_cal_params
        self.cal_params: Dict[str, SensorCalibrationParams] = resolve_episode_cal_params(
            self._base_cal_params,
            self._per_scenario_cal_params,
            scenario_id=scenario_id,
        )
        self._indexed_cal_scenario_id: Optional[int] = scenario_id
        self._cal_exact: Dict[Tuple[str, str, str], SensorCalibrationParams] = {}
        self._cal_by_sensor: Dict[Tuple[str, str], List[SensorCalibrationParams]] = defaultdict(list)
        self._index_cal_params()

        self.friendly_priors: Optional[FriendlyUASPriors] = friendly_priors

        self.tracks: List[Track] = []
        self.archived_tracks: List[Track] = []
        self._recently_expired: List[Track] = []
        self._retired_tracks: Dict[int, Track] = {}
        self._emitted_smoothed: Dict[int, List[SampledTrackState]] = defaultdict(list)
        self._native_emissions: List[NativeTrackSample] = []
        self._native_emission_index: Dict[Tuple[int, str], int] = {}
        self._next_internal_id = 1
        self._bearing_buffer: List[CanonicalMeasurement] = []
        self._active_episode_key: Optional[EpisodeKey] = None
        self._episode_has_utm: bool = False

    def reset(self, friendly_priors: Optional[FriendlyUASPriors] = None) -> None:
        """Clear all active, archived, retired, expired, native, and buffered tracker state between episodes."""
        self.tracks.clear()
        self.archived_tracks.clear()
        self._recently_expired.clear()
        self._retired_tracks.clear()
        self._emitted_smoothed.clear()
        self._native_emissions.clear()
        self._native_emission_index.clear()
        self._bearing_buffer.clear()
        self._next_internal_id = 1
        self._active_episode_key = None
        self._episode_has_utm = False
        if friendly_priors is not None:
            self.friendly_priors = friendly_priors

    def set_friendly_priors(self, friendly_priors: Optional[FriendlyUASPriors]) -> None:
        """Update Blue-force FriendDroneList priors for active and future tracks in the episode."""
        self.friendly_priors = friendly_priors
        for tr in self.tracks:
            tr.attrs.set_friendly_priors(friendly_priors)

    def _snapshot_attrs(self, attrs: AttributeFusionState) -> TrackAttributesSnapshot:
        return attrs.snapshot(
            class_conf_threshold=self.cfg.class_conf_threshold,
            id_conf_threshold=self.cfg.id_conf_threshold,
        )

    def _index_cal_params(self) -> None:
        self._cal_exact.clear()
        dedup_by_sensor: Dict[Tuple[str, str], Dict[str, SensorCalibrationParams]] = defaultdict(dict)
        for p in self.cal_params.values():
            team_u = p.team.strip().upper()
            raw_u = p.sensor_id.strip().upper()
            canon_attr = getattr(p, "canonical_sensor_id", "") or ""
            canon_u = (canon_attr or SENSOR_ID_ALIASES.get(raw_u, raw_u)).strip().upper()
            mt = p.meas_type
            self._cal_exact[(team_u, canon_u, mt)] = p
            self._cal_exact[(team_u, raw_u, mt)] = p
            dedup_by_sensor[(canon_u, mt)][team_u] = p
            if raw_u != canon_u:
                dedup_by_sensor[(raw_u, mt)][team_u] = p
        self._cal_by_sensor = defaultdict(
            list,
            {k: list(team_map.values()) for k, team_map in dedup_by_sensor.items()},
        )

    def _lookup_cal(self, meas: CanonicalMeasurement) -> Optional[SensorCalibrationParams]:
        team_u = meas.team.strip().upper()
        raw_u = meas.sensor_id.strip().upper()
        canon_u = _canonical_id(meas)
        mt = meas.meas_type.value
        p = self._cal_exact.get((team_u, canon_u, mt)) or self._cal_exact.get((team_u, raw_u, mt))
        if p is not None:
            return p
        cands = self._cal_by_sensor.get((canon_u, mt), [])
        if len(cands) == 1:
            return cands[0]
        if raw_u != canon_u:
            cands_raw = self._cal_by_sensor.get((raw_u, mt), [])
            if len(cands_raw) == 1:
                return cands_raw[0]
        return None

    def _is_prescaled_frozen_R(
        self,
        meas: CanonicalMeasurement,
        R_mat: np.ndarray,
        p: Optional[SensorCalibrationParams],
        default_var: np.ndarray,
        base_var: np.ndarray,
    ) -> bool:
        """
        Determine whether `meas.R` was already inflated by 9x in Stage 2 Pass A (`tag_frozen_holds`)
        versus assigned later from `recommended_R_diag`, `DEFAULT_R_DIAG`, or unscaled `reported_stds`.
        """
        meta = getattr(meas, "metadata", None)
        if isinstance(meta, dict):
            if meta.get("r_from_calibration") is True or meta.get("frozen_hold_r_inflated") is False:
                return False

        r_diag = np.diag(R_mat)
        off_diag_max = (
            float(np.max(np.abs(R_mat - np.diag(r_diag))))
            if R_mat.ndim == 2 and R_mat.shape[0] > 1
            else 0.0
        )

        # Check if meas.R matches uninflated calibrated recommended_R_diag or default lookup
        if off_diag_max <= 1e-7:
            if p is not None and len(p.recommended_R_diag) == meas.z.size:
                rec_diag = np.asarray(p.recommended_R_diag, dtype=np.float64)
                if np.allclose(r_diag, rec_diag, rtol=1e-3, atol=1e-6) or np.allclose(
                    r_diag, base_var, rtol=1e-3, atol=1e-6
                ):
                    return False
            if np.allclose(r_diag, default_var, rtol=1e-3, atol=1e-6):
                return False

        # When tag_frozen_holds ran on a measurement that had reported_stds (scaled by sqrt(9)=3),
        # apply_calibration_to_measurements fills missing diagonal entries from recommended_R_diag (1x).
        if (
            off_diag_max <= 1e-7
            and meas.reported_stds is not None
            and meas.reported_stds.shape == (meas.z.size,)
            and p is not None
            and len(p.recommended_R_diag) == meas.z.size
        ):
            missing_rep = ~np.isfinite(meas.reported_stds) | (meas.reported_stds <= 0.0)
            if np.any(missing_rep):
                rec_diag = np.asarray(p.recommended_R_diag, dtype=np.float64)
                if np.allclose(r_diag[missing_rep], rec_diag[missing_rep], rtol=1e-3, atol=1e-6):
                    return False

        # Orthogonal target-NEU rotation preserves trace: compare trace(R) against sum(reported_stds^2)
        if meas.reported_stds is not None and meas.reported_stds.shape == (meas.z.size,):
            valid_rep = np.isfinite(meas.reported_stds) & (meas.reported_stds > 0.0)
            if np.all(valid_rep):
                rep_trace = float(np.sum(meas.reported_stds ** 2))
                cur_trace = float(np.trace(R_mat))
                if rep_trace > 1e-12:
                    # tag_frozen_holds scales both R (x9) and reported_stds (x3), so cur_trace / rep_trace ~= 1.0
                    # If apply_calibration_to_measurements replaced R with unscaled floor without scaling stds, ratio < 0.4
                    ratio = cur_trace / rep_trace
                    if ratio < 0.45:
                        return False
                    return True

        if isinstance(meta, dict) and meta.get("frozen_hold_r_inflated") is True:
            return True

        return True

    def _resolve_R(
        self,
        meas: CanonicalMeasurement,
        oosm_lag_s: float = 0.0,
        apply_assoc_inflation: bool = True,
    ) -> np.ndarray:
        default_var = DEFAULT_R_DIAG[meas.meas_type]
        p = self._lookup_cal(meas)
        has_reliable_cal = bool(
            p is not None
            and len(p.recommended_R_diag) == meas.z.size
            and (p.matched_events_post >= 20 or (p.converged and p.matched_events_post >= 10))
        )
        if has_reliable_cal and p is not None:
            # Minimum 16% of default_var (~6 m pos / ~1.2 deg angle) prevents multi-sensor NEES collapse
            reg_floor = default_var * 0.16
            base_var = np.maximum(np.asarray(p.recommended_R_diag, dtype=np.float64), reg_floor)
            floor_var = np.maximum(reg_floor, float(self.cfg.calibrated_r_floor_ratio) * base_var)
        else:
            base_var = default_var.copy()
            floor_var = default_var * 0.25

        is_frozen = _is_frozen_hold(meas)
        kappa_hold = (
            float(self.cfg.frozen_hold_r_inflation)
            if (is_frozen and self.cfg.frozen_hold_r_inflation > 1.0)
            else 1.0
        )

        # Upper sanity ceiling for placeholder LLA radian/degree reported errors (e.g. EGOI 116-138 m std)
        is_cartesian_pos = meas.meas_type in (
            MeasurementType.POS_3D,
            MeasurementType.POS_3D_VEL_3D,
            MeasurementType.POS_3D_VEL_2D,
            MeasurementType.POS_2D,
        )
        pos_dim = 2 if meas.meas_type == MeasurementType.POS_2D else (3 if is_cartesian_pos else 0)
        if has_reliable_cal:
            ceil_var = np.maximum(base_var * 2.25, default_var * 1.50)
        else:
            ceil_var = default_var * 2.56

        if meas.R is not None and meas.R.shape == (meas.z.size, meas.z.size):
            R_out = meas.R.copy()
            r_from_prescaled_pass_a = (
                self._is_prescaled_frozen_R(meas, R_out, p, default_var, base_var)
                if is_frozen
                else False
            )
            diag_idx = np.arange(meas.z.size)
            eff_floor = floor_var * kappa_hold if r_from_prescaled_pass_a else floor_var
            R_out[diag_idx, diag_idx] = np.maximum(R_out[diag_idx, diag_idx], eff_floor)

            if not is_frozen and (has_reliable_cal or is_cartesian_pos):
                eff_ceil = ceil_var
                if pos_dim > 0:
                    pos_ratios = np.diag(R_out)[:pos_dim] / np.maximum(eff_ceil[:pos_dim], 1e-6)
                    max_ratio = float(np.max(pos_ratios))
                    if max_ratio > 1.0:
                        # Scale positional block smoothly to preserve rotated target-NEU correlations
                        scale_vec = np.ones(meas.z.size, dtype=np.float64)
                        scale_vec[:pos_dim] = np.minimum(1.0, 1.0 / np.sqrt(np.maximum(pos_ratios, 1.0)))
                        R_out = (R_out * scale_vec[:, None]) * scale_vec[None, :]
                if has_reliable_cal:
                    for d_i in range(pos_dim, meas.z.size):
                        if R_out[d_i, d_i] > eff_ceil[d_i]:
                            s_d = math.sqrt(float(eff_ceil[d_i]) / float(R_out[d_i, d_i]))
                            R_out[d_i, :] *= s_d
                            R_out[:, d_i] *= s_d

            R_out = ensure_spd(R_out)
            if is_frozen and not r_from_prescaled_pass_a and kappa_hold > 1.0:
                R_out = R_out * kappa_hold
        elif meas.reported_stds is not None and meas.reported_stds.shape == (meas.z.size,):
            has_rep = np.isfinite(meas.reported_stds) & (meas.reported_stds > 0.0)
            stds_prescaled = bool(
                is_frozen
                and isinstance(getattr(meas, "metadata", None), dict)
                and meas.metadata.get("r_inflation_factor", 1.0) > 1.0
            )
            rep_floor = floor_var * kappa_hold if stds_prescaled else floor_var
            unrep_base = base_var * kappa_hold if is_frozen else base_var
            rep_var = np.maximum(meas.reported_stds ** 2, rep_floor)
            if not is_frozen and (has_reliable_cal or is_cartesian_pos):
                if has_reliable_cal:
                    rep_var = np.minimum(rep_var, ceil_var)
                elif pos_dim > 0:
                    rep_var[:pos_dim] = np.minimum(rep_var[:pos_dim], ceil_var[:pos_dim])
            if is_frozen and not stds_prescaled:
                rep_var = rep_var * kappa_hold
            merged_var = np.where(has_rep, rep_var, unrep_base)
            R_out = np.diag(merged_var)
        else:
            R_out = np.diag(base_var * kappa_hold if is_frozen else base_var)

        if apply_assoc_inflation and meas.has_associated_detections and self.cfg.associated_detection_r_inflation > 1.0:
            R_out = R_out * float(self.cfg.associated_detection_r_inflation)

        if oosm_lag_s > 0.0:
            pos_lag_var = (15.0 * oosm_lag_s) ** 2
            vel_lag_var = (4.0 * oosm_lag_s) ** 2
            ang_lag_var = (np.deg2rad(3.0) * oosm_lag_s) ** 2
            mt = meas.meas_type
            R_out = R_out.copy()
            if mt in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D):
                for d in range(3):
                    R_out[d, d] += pos_lag_var
                for d in range(3, meas.z.size):
                    R_out[d, d] += vel_lag_var
            elif mt == MeasurementType.POS_2D:
                R_out[0, 0] += pos_lag_var
                R_out[1, 1] += pos_lag_var
            elif mt == MeasurementType.SPHERICAL_3D:
                R_out[0, 0] += pos_lag_var
                R_out[1, 1] += ang_lag_var
                R_out[2, 2] += ang_lag_var
            elif mt == MeasurementType.POLAR_2D:
                R_out[0, 0] += pos_lag_var
                R_out[1, 1] += ang_lag_var
            elif mt == MeasurementType.BEARING_1D:
                R_out[0, 0] += ang_lag_var

        return R_out

    def _use_2d_ground_range(self, meas: CanonicalMeasurement) -> bool:
        p = self._lookup_cal(meas)
        return bool(p is not None and p.range_convention == "2D_ground_range")

    def _clutter_multiplier(self, meas: CanonicalMeasurement) -> float:
        p_c = float(np.clip(meas.clutter_prior, 0.01, 0.99))
        odds_ratio = (p_c / (1.0 - p_c)) * 4.0
        return float(np.clip(odds_ratio, self.cfg.clutter_scale_min, self.cfg.clutter_scale_max))

    def _effective_log_clutter_density(self, meas: CanonicalMeasurement, R: np.ndarray) -> float:
        mult = self._clutter_multiplier(meas)
        if not self.cfg.use_gate_normalized_clutter:
            return float(np.log(max(self.cfg.clutter_density * mult, 1e-300)))

        m = meas.z.size
        gamma_val = _chi2_ppf_cached(self.cfg.gate_prob, m)
        L_R = safe_cholesky(R)
        half_log_det_S_ref = 0.5 * m * float(np.log(4.0)) + float(np.sum(np.log(np.diag(L_R))))
        log_v_gate = (
            0.5 * m * float(np.log(np.pi * max(gamma_val, 1e-9)))
            - float(gammaln(0.5 * m + 1.0))
            + half_log_det_S_ref
        )
        expected_fa = max(self.cfg.expected_fa_per_gate * mult, 1e-12)
        return float(np.log(expected_fa) - log_v_gate)

    def _effective_clutter_density(self, meas: CanonicalMeasurement) -> float:
        R = self._resolve_R(meas)
        return float(np.exp(np.clip(self._effective_log_clutter_density(meas, R), -690.0, 690.0)))

    def _record_posterior_sample(self, tr: Track, scan_ts_ns: int) -> None:
        """Record 7D IMM posterior state & 7x7 covariance at native event timestamp (sorted, OOSM-adjusted)."""
        x_post, P_post = tr.imm.combined_state()
        x_emit = x_post.copy()
        P_emit = ensure_spd(0.5 * (P_post + P_post.T))
        if scan_ts_ns < tr.last_predict_ts_ns:
            lag_s = min((tr.last_predict_ts_ns - scan_ts_ns) * 1e-9, self.cfg.oosm_max_age_s)
            x_emit[0:3] -= lag_s * x_emit[3:6]

        ts_int = int(scan_ts_ns)
        if not tr.posterior_timestamps_ns:
            tr.posterior_timestamps_ns.append(ts_int)
            tr.posterior_states_7d.append(x_emit)
            tr.posterior_covs_7d.append(P_emit)
            return

        if ts_int > tr.posterior_timestamps_ns[-1]:
            tr.posterior_timestamps_ns.append(ts_int)
            tr.posterior_states_7d.append(x_emit)
            tr.posterior_covs_7d.append(P_emit)
        elif ts_int == tr.posterior_timestamps_ns[-1]:
            tr.posterior_states_7d[-1] = x_emit
            tr.posterior_covs_7d[-1] = P_emit
        else:
            idx = bisect_left(tr.posterior_timestamps_ns, ts_int)
            if idx < len(tr.posterior_timestamps_ns) and tr.posterior_timestamps_ns[idx] == ts_int:
                tr.posterior_states_7d[idx] = x_emit
                tr.posterior_covs_7d[idx] = P_emit
            else:
                tr.posterior_timestamps_ns.insert(idx, ts_int)
                tr.posterior_states_7d.insert(idx, x_emit)
                tr.posterior_covs_7d.insert(idx, P_emit)

    def _record_track_measurement(self, tr: Track, meas: CanonicalMeasurement) -> None:
        """Append constituent calibrated kinematic measurement and provenance tags to `tr`."""
        meas_id = id(meas)
        if meas_id not in tr._measurement_obj_ids:
            tr._measurement_obj_ids.add(meas_id)
            tr.measurements.append(meas)
            if not _is_frozen_hold(meas):
                tr.non_frozen_hits += 1
        s_key = f"{meas.team.strip().upper()}:{_canonical_id(meas)}"
        tr.fragment_sensor_keys.add(s_key)
        if meas.raw_object_id and meas.raw_object_id.strip():
            tr.fragment_raw_object_ids.add(meas.raw_object_id.strip())
        if _is_utm_measurement(meas):
            tr.is_cooperative = True

    def _handle_lost_cues(self, lost_cues: List[CanonicalMeasurement]) -> None:
        if not lost_cues or not self.tracks:
            return
        kept: List[Track] = []
        drop_tentative_ids: Set[int] = set()
        for cue in lost_cues:
            if not cue.raw_object_id:
                continue
            link = (cue.team.strip().upper(), _canonical_id(cue), cue.raw_object_id)
            for tr in self.tracks:
                if link in tr.sensor_object_links:
                    tr.sensor_object_links.discard(link)
                    if not tr.confirmed and not tr.sensor_object_links and len(tr.hit_timestamps_ns) <= 1:
                        drop_tentative_ids.add(tr.internal_id)
        if drop_tentative_ids:
            for tr in self.tracks:
                if tr.internal_id not in drop_tentative_ids:
                    kept.append(tr)
                elif tr.posterior_timestamps_ns:
                    self._retired_tracks[tr.internal_id] = tr
            self.tracks = kept

    def _update_attributes_only(self, meas_list: List[CanonicalMeasurement], scan_ts_ns: int) -> None:
        """
        Spatially gate quarantined rows (e.g., LJJX fusion nodes) against existing tracks
        using coarse pre-gating, mode-preserving predictions, OOSM lag inflation, and 1-to-1 assignment.
        """
        if not self.tracks or not meas_list:
            return

        max_pred_ts = max(tr.last_predict_ts_ns for tr in self.tracks)
        if (max_pred_ts - scan_ts_ns) * 1e-9 > self.cfg.oosm_max_age_s:
            return

        n_t = len(self.tracks)
        n_m = len(meas_list)
        cost = np.full((n_t, n_m + n_t), 1e6, dtype=np.float64)
        for i in range(n_t):
            cost[i, n_m + i] = 0.0

        predicted_clones: List[IMMUKF] = []
        oosm_lags = np.zeros(n_t, dtype=np.float64)
        track_pos = np.empty((n_t, 3), dtype=np.float64)
        track_std = np.empty(n_t, dtype=np.float64)

        for i, tr in enumerate(self.tracks):
            raw_dt = (scan_ts_ns - tr.last_predict_ts_ns) * 1e-9
            if raw_dt < 0.0:
                oosm_lags[i] = -raw_dt
                p_imm = tr.imm
            elif raw_dt > 0.0:
                p_imm = tr.imm.predict_clone(raw_dt)
            else:
                p_imm = tr.imm
            predicted_clones.append(p_imm)
            xc, Pc = p_imm.combined_state()
            track_pos[i] = xc[:3]
            track_std[i] = float(np.sqrt(max(np.trace(Pc[:3, :3]), 1.0)))

        base_R_list = [self._resolve_R(m, oosm_lag_s=0.0) for m in meas_list]
        for j, meas in enumerate(meas_list):
            use_2d = self._use_2d_ground_range(meas)
            gamma = _chi2_ppf_cached(self.cfg.gate_prob, meas.z.size)
            for i, p_imm in enumerate(predicted_clones):
                lag_i = float(oosm_lags[i])
                R_ij = base_R_list[j] if lag_i == 0.0 else self._resolve_R(meas, oosm_lag_s=lag_i)
                if not self._passes_coarse_pregate(track_pos[i], track_std[i], meas, R_ij, use_2d):
                    continue
                stats = p_imm.measurement_prediction(
                    meas.meas_type, R_ij, meas.sensor_neu, use_2d_ground_range=use_2d
                )
                d2, _, _, _ = p_imm.innovation_likelihood(meas.z, meas.meas_type, stats)
                if d2 <= gamma:
                    cost[i, j] = d2 - gamma - 1e-3

        r_ind, c_ind = linear_sum_assignment(cost)
        for r, c in zip(r_ind, c_ind):
            if c < n_m and cost[r, c] < 0.0:
                self.tracks[r].attrs.update(cast(CanonicalMeasurement, meas_list[c]), assoc_weight=0.75)

    def _split_homogeneous_subscans(
        self,
        meas_list: List[CanonicalMeasurement],
    ) -> List[List[CanonicalMeasurement]]:
        """
        Split measurements into chronological, single-(episode, team, canonical_sensor_id,
        meas_type, is_quarantined) sub-scans within `scan_window_ns` (and sliced at 100 ms UTC
        grid boundaries if `slice_scans_at_grid` is active) with unique non-empty `raw_object_id`.
        """
        ordered = sorted(meas_list, key=lambda m: m.timestamp_ns)
        ChannelKey = Tuple[Optional[int], Optional[int], str, str, MeasurementType, bool]
        by_channel: Dict[ChannelKey, List[CanonicalMeasurement]] = defaultdict(list)
        for m in ordered:
            by_channel[
                (
                    m.scenario_id,
                    m.iteration_id,
                    m.team.strip().upper(),
                    _canonical_id(m),
                    m.meas_type,
                    m.is_quarantined,
                )
            ].append(m)

        win_ns = self.cfg.scan_window_ns
        slice_grid = bool(self.cfg.slice_scans_at_grid or self.cfg.smoothing_mode != "none")
        grid_ns = self.cfg.grid_step_ns

        subscans: List[Tuple[int, List[CanonicalMeasurement]]] = []
        for ch_events in by_channel.values():
            cur_batch: List[CanonicalMeasurement] = []
            seen_obj_ids: Set[str] = set()
            batch_grid_id: Optional[int] = None
            for ev in ch_events:
                oid = ev.raw_object_id.strip() if ev.raw_object_id else ""
                ev_grid_id = _grid_bucket_id(ev.timestamp_ns, grid_ns) if slice_grid else None
                must_split = bool(
                    cur_batch
                    and (
                        (ev.timestamp_ns - cur_batch[0].timestamp_ns) > win_ns
                        or (oid and oid in seen_obj_ids)
                        or (slice_grid and ev_grid_id != batch_grid_id)
                    )
                )
                if must_split:
                    subscans.append((cur_batch[-1].timestamp_ns, cur_batch))
                    cur_batch = [ev]
                    seen_obj_ids = {oid} if oid else set()
                    batch_grid_id = ev_grid_id
                else:
                    if not cur_batch:
                        batch_grid_id = ev_grid_id
                    cur_batch.append(ev)
                    if oid:
                        seen_obj_ids.add(oid)
            if cur_batch:
                subscans.append((cur_batch[-1].timestamp_ns, cur_batch))

        subscans.sort(key=lambda pair: pair[0])
        return [batch for _, batch in subscans]

    def _validate_episode_boundary(self, scan_measurements: List[CanonicalMeasurement]) -> None:
        for m in scan_measurements:
            ep_key: EpisodeKey = (m.scenario_id, m.iteration_id)
            if ep_key == (None, None):
                continue
            if self._active_episode_key is None:
                self._active_episode_key = ep_key
                if (
                    self._per_scenario_cal_params
                    and m.scenario_id is not None
                    and m.scenario_id != self._indexed_cal_scenario_id
                ):
                    self.cal_params = resolve_episode_cal_params(
                        self._base_cal_params,
                        self._per_scenario_cal_params,
                        scenario_id=m.scenario_id,
                    )
                    self._indexed_cal_scenario_id = m.scenario_id
                    self._index_cal_params()
            elif ep_key != self._active_episode_key:
                raise ValueError(
                    f"Cross-episode measurement {ep_key} passed to MultiTargetTracker already bound to "
                    f"{self._active_episode_key}; instantiate a new tracker or call reset() between episodes."
                )

    def _record_native_emissions_for_scan(
        self,
        scan_ts_ns: int,
        updated_internal_ids: Set[int],
    ) -> None:
        """
        Record `NativeTrackSample` posterior emissions at `scan_ts_ns` for all confirmed,
        trace-bounded, non-clutter tracks updated during the scan (back-projecting OOSM lags).
        """
        if not updated_internal_ids:
            return

        for tr in self.tracks:
            if tr.internal_id not in updated_internal_ids or not tr.confirmed:
                continue

            x_post, P_post = tr.imm.combined_state()
            cov_pos = P_post[0:3, 0:3]
            if float(np.trace(cov_pos)) > self.cfg.max_export_cov_trace_m2:
                continue

            snap = self._snapshot_attrs(tr.attrs)
            if snap.clutter_prob >= self.cfg.clutter_suppress_threshold:
                continue

            x_emit = x_post.copy()
            if scan_ts_ns < tr.last_predict_ts_ns:
                lag_s = min((tr.last_predict_ts_ns - scan_ts_ns) * 1e-9, self.cfg.oosm_max_age_s)
                x_emit[0:3] -= lag_s * x_emit[3:6]

            sample = NativeTrackSample(
                timestamp_ns=scan_ts_ns,
                track_uuid=tr.track_uuid,
                x_post=x_emit,
                cov_pos_neu=cov_pos.copy(),
                attrs=snap,
            )
            dedup_key = (scan_ts_ns, tr.track_uuid)
            existing_idx = self._native_emission_index.get(dedup_key)
            if existing_idx is not None:
                self._native_emissions[existing_idx] = sample
            else:
                self._native_emission_index[dedup_key] = len(self._native_emissions)
                self._native_emissions.append(sample)

    def collect_native_scan_emissions(self, *, clear: bool = False) -> List[NativeTrackSample]:
        """
        Return chronological non-interpolated target identification and tracking states at
        native sensor timestamps (default v3.0 output mode when --time-interpolation is off).
        """
        ordered = sorted(self._native_emissions, key=lambda s: s.timestamp_ns)
        if clear:
            self._native_emissions.clear()
            self._native_emission_index.clear()
        return ordered

    def process_scan(self, scan_measurements: List[CanonicalMeasurement]) -> None:
        """Process a micro-batched scan (enforcing episode isolation and channel homogeneity)."""
        if not scan_measurements:
            return

        self._validate_episode_boundary(scan_measurements)

        kinematic_meas: List[CanonicalMeasurement] = []
        attr_only_meas: List[CanonicalMeasurement] = []
        lost_cues: List[CanonicalMeasurement] = []

        for m in scan_measurements:
            if m.state and m.state.strip().lower() == "lost":
                lost_cues.append(m)
                continue
            if m.meas_type == MeasurementType.METADATA_ONLY or m.z.size == 0:
                continue
            if m.is_quarantined and not self.cfg.use_quarantined_for_kinematics:
                if self.cfg.use_quarantined_for_attributes:
                    attr_only_meas.append(m)
                continue
            kinematic_meas.append(m)

        if lost_cues:
            self._handle_lost_cues(lost_cues)

        if attr_only_meas:
            for attr_sub in self._split_homogeneous_subscans(attr_only_meas):
                attr_ts = max(m.timestamp_ns for m in attr_sub)
                self._update_attributes_only(attr_sub, attr_ts)

        if not kinematic_meas:
            return

        for sub_batch in self._split_homogeneous_subscans(kinematic_meas):
            self._process_single_type_scan(sub_batch)

    def _passes_coarse_pregate(
        self,
        tr_pos: np.ndarray,
        tr_pos_std: float,
        meas: CanonicalMeasurement,
        R_ij: np.ndarray,
        use_2d: bool,
    ) -> bool:
        """Fast scalar spatial/angular pre-check to skip 3-mode UKF projections on far-away detections."""
        mt = meas.meas_type
        margin_m = 5.0 * tr_pos_std + 65.0
        if mt in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D):
            r_std = float(np.sqrt(max(R_ij[0, 0], R_ij[1, 1], R_ij[2, 2])))
            return float(np.linalg.norm(meas.z[:3] - tr_pos)) <= (margin_m + 5.0 * r_std)
        if mt == MeasurementType.POS_2D:
            r_std = float(np.sqrt(max(R_ij[0, 0], R_ij[1, 1])))
            return float(np.hypot(meas.z[0] - tr_pos[0], meas.z[1] - tr_pos[1])) <= (margin_m + 5.0 * r_std)

        if not np.all(np.isfinite(meas.sensor_neu[:3])):
            return True

        dp = tr_pos - meas.sensor_neu
        r_h = float(np.hypot(dp[0], dp[1]))
        if mt == MeasurementType.BEARING_1D:
            mod_u = meas.modality.upper()
            if "ACOUSTIC" in mod_u and r_h > 1_800.0:
                return False
            if ("CAMERA" in mod_u or "EO" in mod_u) and "RADAR" not in mod_u and r_h > 3_500.0:
                return False

        if r_h > 25.0:
            az_pred = float(np.arctan2(dp[1], dp[0]))
            az_idx = 0 if mt == MeasurementType.BEARING_1D else 1
            az_diff = abs(float(((meas.z[az_idx] - az_pred + np.pi) % (2.0 * np.pi)) - np.pi))
            az_tol = 5.0 * float(np.sqrt(R_ij[az_idx, az_idx])) + float(np.arctan2(margin_m, r_h)) + 0.15
            if az_diff > az_tol:
                return False

            # Enforce preserved camera elevation on downgraded SPHERICAL_3D -> BEARING_1D rays (NJQL, FGIX)
            if mt == MeasurementType.BEARING_1D and tr_pos_std < 65.0 and isinstance(meas.metadata, dict):
                el_raw = meas.metadata.get("elevation_rad")
                if el_raw is not None:
                    try:
                        el_obs = float(el_raw)
                    except (TypeError, ValueError):
                        el_obs = float("nan")
                    if np.isfinite(el_obs):
                        el_pred = float(np.arctan2(dp[2], r_h))
                        el_tol = (
                            4.0 * float(np.sqrt(R_ij[0, 0]))
                            + float(np.arctan2(margin_m, r_h))
                            + float(np.deg2rad(6.0))
                        )
                        if abs(el_obs - el_pred) > el_tol:
                            return False

        if mt in (MeasurementType.SPHERICAL_3D, MeasurementType.POLAR_2D):
            r_pred = r_h if (mt == MeasurementType.POLAR_2D and use_2d) else float(np.linalg.norm(dp))
            r_tol = margin_m + 5.0 * float(np.sqrt(R_ij[0, 0]))
            if abs(float(meas.z[0]) - r_pred) > r_tol:
                return False
        return True

    def _process_single_type_scan(self, valid_meas: List[CanonicalMeasurement]) -> None:
        scan_ts_ns = max(m.timestamp_ns for m in valid_meas)
        mtype = valid_meas[0].meas_type
        smoothing_enabled = self.cfg.smoothing_mode != "none"

        first_m = valid_meas[0]
        if _is_utm_measurement(first_m):
            if not self._episode_has_utm:
                self._episode_has_utm = True
                for tr in self.tracks:
                    setattr(tr.attrs, "episode_has_utm", True)

        if self.tracks:
            min_pred_ts = min(tr.last_predict_ts_ns for tr in self.tracks)
            if (min_pred_ts - scan_ts_ns) * 1e-9 > self.cfg.oosm_max_age_s:
                return

        n_t = len(self.tracks)
        n_m = len(valid_meas)
        track_oosm_lags = np.zeros(n_t, dtype=np.float64)
        track_pos = np.empty((n_t, 3), dtype=np.float64)
        track_std = np.empty(n_t, dtype=np.float64)

        for idx_t, tr in enumerate(self.tracks):
            raw_dt = (scan_ts_ns - tr.last_predict_ts_ns) * 1e-9
            if raw_dt < 0.0:
                track_oosm_lags[idx_t] = -raw_dt
                dt = 0.0
            else:
                dt = raw_dt

            if smoothing_enabled:
                tr._pending_transition = tr.imm.predict_with_cross_cov(dt)
            else:
                tr.imm.predict(dt)
            tr.last_predict_ts_ns = max(tr.last_predict_ts_ns, scan_ts_ns)

            xc, Pc = tr.imm.combined_state()
            track_pos[idx_t] = xc[:3]
            track_std[idx_t] = float(np.sqrt(max(np.trace(Pc[:3, :3]), 1.0)))

        gate_mask = np.zeros((n_t, n_m), dtype=bool)
        log_lik = np.full((n_t, n_m), -1e6, dtype=np.float64)
        mode_stats_cache: Dict[Tuple[int, int], List[ModeMeasurementStats]] = {}
        resolved_R_cache: Dict[Tuple[int, int], np.ndarray] = {}

        base_R_list = [self._resolve_R(m, oosm_lag_s=0.0) for m in valid_meas]
        log_clutter_all = np.array(
            [self._effective_log_clutter_density(valid_meas[j], base_R_list[j]) for j in range(n_m)],
            dtype=np.float64,
        )
        gamma = _chi2_ppf_cached(self.cfg.gate_prob, valid_meas[0].z.size)
        is_linear_mtype = mtype in (
            MeasurementType.POS_3D,
            MeasurementType.POS_3D_VEL_3D,
            MeasurementType.POS_3D_VEL_2D,
            MeasurementType.POS_2D,
        )

        for i, tr in enumerate(self.tracks):
            lag_i = float(track_oosm_lags[i])
            if lag_i > self.cfg.oosm_max_age_s:
                continue
            per_track_stats_memo: Dict[Tuple[bytes, bytes, bool], List[ModeMeasurementStats]] = {}

            for j, meas in enumerate(valid_meas):
                R_ij = base_R_list[j] if lag_i == 0.0 else self._resolve_R(meas, oosm_lag_s=lag_i)
                use_2d = self._use_2d_ground_range(meas)
                if not self._passes_coarse_pregate(track_pos[i], track_std[i], meas, R_ij, use_2d):
                    continue

                s_bytes = b"" if is_linear_mtype else meas.sensor_neu.tobytes()
                memo_key = (R_ij.tobytes(), s_bytes, use_2d)
                stats = per_track_stats_memo.get(memo_key)
                if stats is None:
                    stats = tr.imm.measurement_prediction(
                        mtype, R_ij, meas.sensor_neu, use_2d_ground_range=use_2d
                    )
                    per_track_stats_memo[memo_key] = stats

                min_d2, mix_ll, _, _ = tr.imm.innovation_likelihood(meas.z, mtype, stats)
                compat_ll = tr.attrs.compatibility_log_likelihood(meas)
                eff_d2 = min_d2 - 2.0 * compat_ll
                if min_d2 <= gamma and eff_d2 <= gamma * 1.25:
                    gate_mask[i, j] = True
                    id_bonus = 0.0
                    if self.cfg.object_id_continuity_bonus > 0.0 and meas.raw_object_id:
                        link_key = (meas.team.strip().upper(), _canonical_id(meas), meas.raw_object_id)
                        if link_key in tr.sensor_object_links and min_d2 <= 0.75 * gamma:
                            id_bonus = float(self.cfg.object_id_continuity_bonus)
                    log_lik[i, j] = mix_ll + compat_ll + id_bonus
                    mode_stats_cache[(i, j)] = stats
                    resolved_R_cache[(i, j)] = R_ij

        visited_t: Set[int] = set()
        meas_assigned_prob = np.zeros(n_m, dtype=np.float64)
        updated_internal_ids: Set[int] = set()

        for start_t in range(n_t):
            if start_t in visited_t or not np.any(gate_mask[start_t]):
                continue

            comp_t: List[int] = []
            comp_m_set: Set[int] = set()
            queue_t = [start_t]
            visited_t.add(start_t)
            while queue_t:
                ti = queue_t.pop()
                comp_t.append(ti)
                for mj in np.flatnonzero(gate_mask[ti]):
                    mj_int = int(mj)
                    if mj_int not in comp_m_set:
                        comp_m_set.add(mj_int)
                        for ti2 in np.flatnonzero(gate_mask[:, mj_int]):
                            ti2_int = int(ti2)
                            if ti2_int not in visited_t:
                                visited_t.add(ti2_int)
                                queue_t.append(ti2_int)

            comp_m = sorted(comp_m_set)
            sub_ll = log_lik[np.ix_(comp_t, comp_m)]
            sub_gate = gate_mask[np.ix_(comp_t, comp_m)]
            sub_log_clutter = log_clutter_all[comp_m]

            betas, beta_0 = _solve_jpda_cluster(
                sub_ll,
                sub_gate,
                p_d=self.cfg.p_d,
                p_g=self.cfg.gate_prob,
                max_exact_edges=self.cfg.jpda_max_exact_edges,
                log_clutter_density=sub_log_clutter,
            )

            for loc_i, ti in enumerate(comp_t):
                tr = self.tracks[ti]
                pairs: List[Tuple[int, float]] = []
                for loc_j, mj in enumerate(comp_m):
                    b = float(betas[loc_i, loc_j])
                    meas_assigned_prob[mj] += b
                    if b > 1e-4:
                        pairs.append((mj, b))

                prev_hit_ts = tr.last_update_ts_ns
                if pairs:
                    z_list = [valid_meas[mj].z for mj, _ in pairs]
                    b_vec = np.array([b for _, b in pairs], dtype=np.float64)
                    b0_eff = max(1.0 - float(np.sum(b_vec)), 0.0)
                    R_pair_list = [resolved_R_cache[(ti, mj)] for mj, _ in pairs]
                    stats_pair_list = [mode_stats_cache[(ti, mj)] for mj, _ in pairs]
                    tr.imm.update_jpda(
                        z_list=z_list,
                        betas=b_vec,
                        beta_0=b0_eff,
                        mtype=mtype,
                        R_list=R_pair_list,
                        mode_stats_list=stats_pair_list,
                        p_d=self.cfg.p_d,
                        p_g=self.cfg.gate_prob,
                    )

                if float(beta_0[loc_i]) < 0.70 and pairs:
                    is_brg_on_pos_track = (mtype == MeasurementType.BEARING_1D) and tr.has_range_or_pos_hit
                    min_attr_b = 0.35 if is_brg_on_pos_track else 0.15

                    for loc_j, mj in enumerate(comp_m):
                        b = float(betas[loc_i, loc_j])
                        if b > min_attr_b:
                            m_hit = valid_meas[mj]
                            tr.attrs.update(m_hit, assoc_weight=b)
                            if mtype == MeasurementType.BEARING_1D and not _is_frozen_hold(m_hit):
                                b_skey = f"{m_hit.team.strip().upper()}:{_canonical_id(m_hit)}"
                                tr.bearing_sensor_hits[b_skey] = tr.bearing_sensor_hits.get(b_skey, 0) + 1
                            if m_hit.raw_object_id and (not is_brg_on_pos_track or b > 0.60):
                                tr.sensor_object_links.add(
                                    (
                                        m_hit.team.strip().upper(),
                                        _canonical_id(m_hit),
                                        m_hit.raw_object_id,
                                    )
                                )
                                tr.fragment_raw_object_ids.add(m_hit.raw_object_id.strip())

                    allow_lifecycle_refresh = True
                    allow_confirm_hit = True
                    if is_brg_on_pos_track:
                        last_pos_ts = tr.created_ts_ns
                        n_pos_meas = 0
                        for m_prev in reversed(tr.measurements):
                            if m_prev.meas_type != MeasurementType.BEARING_1D:
                                if n_pos_meas == 0:
                                    last_pos_ts = max(last_pos_ts, int(m_prev.timestamp_ns))
                                if not _is_frozen_hold(m_prev):
                                    n_pos_meas += 1
                                    if n_pos_meas >= 2:
                                        break
                        # 1-hit radar spikes cannot accumulate confirmation hits from 1D bearing rays alone
                        if not tr.confirmed and n_pos_meas < 2:
                            allow_confirm_hit = False
                        # Once 3D/range updates have stopped for > max_coast_s, single-baseline 1D rays
                        # must not keep resetting last_update_ts_ns or emitting zombie 3D samples
                        pos_age_s = (scan_ts_ns - last_pos_ts) * 1e-9
                        if pos_age_s > self.cfg.max_coast_s:
                            multi_ray_active = (
                                sum(1 for c in tr.bearing_sensor_hits.values() if c >= 2) >= 2
                                and float(
                                    tr.imm.combined_state()[1][0, 0] + tr.imm.combined_state()[1][1, 1]
                                ) <= (40.0 ** 2)
                            )
                            if not multi_ray_active:
                                allow_lifecycle_refresh = False

                    if not allow_lifecycle_refresh:
                        continue

                    updated_internal_ids.add(tr.internal_id)
                    best_mj, best_b = max(pairs, key=lambda item: item[1])
                    best_m = valid_meas[best_mj]
                    best_skey = f"{best_m.team.strip().upper()}:{_canonical_id(best_m)}"
                    is_repeat_frozen = _is_frozen_hold(best_m) and (best_skey in tr.fragment_sensor_keys)

                    eff_hit_ts = max(tr.last_update_ts_ns, scan_ts_ns)
                    dt_hit_s = max((eff_hit_ts - prev_hit_ts) * 1e-9, 0.05)
                    tr.last_update_ts_ns = eff_hit_ts
                    if not is_repeat_frozen and allow_confirm_hit:
                        tr.hit_timestamps_ns.append(tr.last_update_ts_ns)
                    if mtype != MeasurementType.BEARING_1D:
                        tr.has_range_or_pos_hit = True
                    if mtype in _3D_ALT_MEAS_TYPES:
                        tr.has_3d_alt_hit = True

                    if best_b > (0.35 if is_brg_on_pos_track else 0.10):
                        if not is_brg_on_pos_track:
                            self._record_track_measurement(tr, best_m)
                        elif best_skey in tr.attrs.sensor_keys:
                            self._record_track_measurement(tr, best_m)

                    self._record_posterior_sample(tr, scan_ts_ns)

                    if self.cfg.enable_kinematic_class_hints:
                        x_c, _ = tr.imm.combined_state()
                        speed_h = float(np.hypot(x_c[3], x_c[4]))
                        scan_all_frozen = all(_is_frozen_hold(valid_meas[mj]) for mj, _ in pairs)
                        scan_trust_vel = all(_measurement_trusts_velocity(valid_meas[mj]) for mj, _ in pairs)
                        try:
                            tr.attrs.apply_kinematic_hint(
                                speed_h,
                                float(x_c[2]),
                                tr.imm.mu,
                                dt_s=dt_hit_s,
                                trust_reported_velocity=scan_trust_vel,
                                is_frozen_hold=scan_all_frozen,
                            )
                        except TypeError:
                            tr.attrs.apply_kinematic_hint(speed_h, float(x_c[2]), tr.imm.mu, dt_s=dt_hit_s)

        if smoothing_enabled:
            for tr in self.tracks:
                x_f, P_f = tr.imm.combined_state()
                tr.history.append(
                    SmoothingCheckpoint(
                        ts_ns=tr.last_predict_ts_ns,
                        x_filt=x_f,
                        P_filt=P_f,
                        transition=tr._pending_transition,
                    )
                )
                tr._pending_transition = None

        for j, meas in enumerate(valid_meas):
            if meas_assigned_prob[j] < 0.10:
                spawned = self._try_initiate(meas, scan_ts_ns)
                if spawned is not None:
                    updated_internal_ids.add(spawned.internal_id)

        self._maintain_lifecycle(scan_ts_ns)
        self._record_native_emissions_for_scan(scan_ts_ns, updated_internal_ids)

    def _try_stitch_expired_track(
        self,
        meas: CanonicalMeasurement,
        scan_ts_ns: int,
        x0: np.ndarray,
        P0: np.ndarray,
        corroborating_meas: Optional[CanonicalMeasurement] = None,
    ) -> Optional[Track]:
        if not self._recently_expired:
            return None

        max_gap_ns = int(self.cfg.stitch_max_gap_s * 1e9)
        self._recently_expired = [
            t for t in self._recently_expired if 0 < (scan_ts_ns - t.last_update_ts_ns) <= max_gap_ns
        ]
        if not self._recently_expired:
            return None

        link_key = (
            (meas.team.strip().upper(), _canonical_id(meas), meas.raw_object_id)
            if meas.raw_object_id
            else None
        )

        best_idx = -1
        best_dist = self.cfg.stitch_max_dist_m

        for idx, exp_tr in enumerate(self._recently_expired):
            dt_gap = (scan_ts_ns - exp_tr.last_update_ts_ns) * 1e-9
            if dt_gap <= 0.0:
                continue
            x_last, _ = exp_tr.imm.combined_state()
            pred_pos = x_last[:3] + x_last[3:6] * min(dt_gap, 6.0)
            dist = float(np.linalg.norm(x0[:3] - pred_pos))

            has_id_match = bool(link_key is not None and link_key in exp_tr.sensor_object_links)
            compat = exp_tr.attrs.compatibility_log_likelihood(meas)
            if compat <= -2.0:
                continue

            allowed_dist = self.cfg.stitch_max_dist_m * (1.75 if has_id_match else 0.65)
            eff_score = dist * (0.5 if has_id_match else 1.0)
            if dist <= allowed_dist and eff_score < best_dist:
                best_dist = eff_score
                best_idx = idx

        if best_idx < 0:
            return None

        revived = self._recently_expired.pop(best_idx)
        self._retired_tracks.pop(revived.internal_id, None)
        if self.archived_tracks:
            self.archived_tracks = [
                at for at in self.archived_tracks if at.internal_id != revived.internal_id
            ]

        revived.imm = IMMUKF(x0, P0, cfg=self.cfg.imm)
        revived.last_update_ts_ns = scan_ts_ns
        revived.last_predict_ts_ns = scan_ts_ns
        revived.hit_timestamps_ns.append(scan_ts_ns)
        if meas.meas_type in _3D_ALT_MEAS_TYPES:
            revived.has_3d_alt_hit = True
        revived.attrs.set_friendly_priors(self.friendly_priors)
        if corroborating_meas is not None:
            self._record_track_measurement(revived, corroborating_meas)
            revived.attrs.update(corroborating_meas, assoc_weight=1.0)
            if corroborating_meas.raw_object_id:
                revived.sensor_object_links.add(
                    (
                        corroborating_meas.team.strip().upper(),
                        _canonical_id(corroborating_meas),
                        corroborating_meas.raw_object_id,
                    )
                )
        self._record_track_measurement(revived, meas)
        revived.attrs.update(meas, assoc_weight=1.0)
        if link_key is not None:
            revived.sensor_object_links.add(link_key)

        self._record_posterior_sample(revived, scan_ts_ns)

        if self.cfg.smoothing_mode != "none":
            x_f, P_f = revived.imm.combined_state()
            revived.history.append(
                SmoothingCheckpoint(ts_ns=scan_ts_ns, x_filt=x_f, P_filt=P_f, transition=None)
            )
            revived._pending_transition = None

        return revived

    def _try_initiate(self, meas: CanonicalMeasurement, scan_ts_ns: int) -> Optional[Track]:
        # Static clutter voxels (can_initiate == False) and other birth-blocked detections never spawn tracks
        if not meas.can_initiate or _has_preprocess_tag(meas, "static_clutter_cell"):
            return None

        mt = meas.meas_type
        # Downgraded constant-range camera rays corroborate active tracks only; block triangulation births
        if mt == MeasurementType.BEARING_1D and _is_downgraded_const_range_ray(meas):
            return None

        R_init = self._resolve_R(meas)
        r_diag = np.diag(R_init)
        pos_init: Optional[np.ndarray] = None
        vel_init = np.zeros(3, dtype=np.float64)
        p_pos = np.array([25.0**2, 25.0**2, 35.0**2], dtype=np.float64)
        p_vel = np.array([22.0**2, 22.0**2, 8.0**2], dtype=np.float64)
        P_ne_triang: Optional[np.ndarray] = None
        corroborating_prev: Optional[CanonicalMeasurement] = None

        active_3d_alts = [
            float(t.imm.combined_state()[0][2])
            for t in self.tracks
            if t.confirmed and t.has_3d_alt_hit and float(t.imm.combined_state()[1][2, 2]) < (65.0 ** 2)
        ]
        if not active_3d_alts:
            active_3d_alts = [
                float(t.imm.combined_state()[0][2])
                for t in self.tracks
                if t.has_3d_alt_hit
                and len(t.hit_timestamps_ns) >= 2
                and float(t.imm.combined_state()[1][2, 2]) < (50.0 ** 2)
            ]
        has_3d_alt_seed = len(active_3d_alts) > 0
        alt_prior_rel_m = float(np.clip(np.median(active_3d_alts), -40.0, 950.0)) if has_3d_alt_seed else 85.0

        is_bearing_birth = mt == MeasurementType.BEARING_1D

        if mt in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D):
            pos_init = meas.z[:3].copy()
            p_pos = np.minimum(
                np.maximum(r_diag[:3] * 1.5, np.array([10.0**2, 10.0**2, 15.0**2])),
                np.array([35.0**2, 35.0**2, 45.0**2]),
            )
            if mt == MeasurementType.POS_3D_VEL_3D:
                vel_init = meas.z[3:6].copy()
                p_vel = np.minimum(
                    np.maximum(r_diag[3:6] * 1.5, np.array([3.0**2, 3.0**2, 3.0**2])),
                    np.array([18.0**2, 18.0**2, 10.0**2]),
                )
            elif mt == MeasurementType.POS_3D_VEL_2D:
                vel_init[:2] = meas.z[3:5].copy()
                p_vel[:2] = np.minimum(
                    np.maximum(r_diag[3:5] * 1.5, np.array([3.0**2, 3.0**2])),
                    np.array([18.0**2, 18.0**2]),
                )
        elif mt == MeasurementType.POS_2D:
            base_u = (
                float(meas.sensor_neu[2])
                if (meas.sensor_neu.size >= 3 and np.isfinite(meas.sensor_neu[2]))
                else 0.0
            )
            if has_3d_alt_seed or _is_alt0_downcast_pos2d(meas):
                u_init = alt_prior_rel_m
            else:
                u_init = max(base_u + 80.0, alt_prior_rel_m)
            pos_init = np.array([meas.z[0], meas.z[1], u_init], dtype=np.float64)
            p_pos = np.array([
                min(max(r_diag[0] * 1.5, 25.0**2), 50.0**2),
                min(max(r_diag[1] * 1.5, 25.0**2), 50.0**2),
                85.0**2,
            ])
        elif mt == MeasurementType.SPHERICAL_3D:
            r, az, el = float(meas.z[0]), float(meas.z[1]), float(meas.z[2])
            r_h = r * np.cos(el)
            pos_init = meas.sensor_neu + np.array([r_h * np.cos(az), r_h * np.sin(az), r * np.sin(el)])
            cross_var = max((r * np.sqrt(r_diag[1])) ** 2, 15.0**2)
            rad_var = max(r_diag[0] * 1.5, 15.0**2)
            horiz_var = max(rad_var, cross_var)
            vert_var = max((r * np.sqrt(r_diag[2])) ** 2 + r_diag[0] * (np.sin(el) ** 2), 20.0**2)
            p_pos = np.array([horiz_var, horiz_var, vert_var], dtype=np.float64)
        elif mt == MeasurementType.POLAR_2D:
            r, az = float(meas.z[0]), float(meas.z[1])
            s_u = float(meas.sensor_neu[2]) if (meas.sensor_neu.size >= 3 and np.isfinite(meas.sensor_neu[2])) else 0.0
            du_guess = (alt_prior_rel_m - s_u) if has_3d_alt_seed else max(alt_prior_rel_m - s_u, 45.0)
            if self._use_2d_ground_range(meas):
                r_h = r
            else:
                r_h = float(np.sqrt(max(r * r - du_guess * du_guess, (0.5 * r) ** 2)))
            pos_init = np.array([meas.sensor_neu[0] + r_h * np.cos(az), meas.sensor_neu[1] + r_h * np.sin(az), s_u + du_guess])
            horiz_var = max(r_diag[0] * 1.5, (r_h * np.sqrt(r_diag[1])) ** 2, 25.0**2)
            p_pos = np.array([horiz_var, horiz_var, 85.0**2], dtype=np.float64)
        elif mt == MeasurementType.BEARING_1D:
            cutoff = scan_ts_ns - int(self.cfg.bearing_triang_window_s * 1e9)
            self._bearing_buffer = [
                b
                for b in self._bearing_buffer
                if b.timestamp_ns >= cutoff and not _is_downgraded_const_range_ray(b)
            ]
            cur_sensor_key = (meas.team.strip().upper(), _canonical_id(meas))
            var_az_cur = float(r_diag[0])
            matched_buf_idx = -1
            for buf_idx in range(len(self._bearing_buffer) - 1, -1, -1):
                prev = self._bearing_buffer[buf_idx]
                if (prev.team.strip().upper(), _canonical_id(prev)) == cur_sensor_key:
                    continue
                var_az_prev = float(self._resolve_R(prev)[0, 0])
                tri_res = _triangulate_bearings_with_cov(
                    s1=prev.sensor_neu,
                    az1=float(prev.z[0]),
                    var_az1=var_az_prev,
                    s2=meas.sensor_neu,
                    az2=float(meas.z[0]),
                    var_az2=var_az_cur,
                    min_angle_deg=self.cfg.bearing_triang_min_angle_deg,
                    max_range_m=self.cfg.bearing_triang_max_range_m,
                    min_baseline_m=self.cfg.bearing_triang_min_baseline_m,
                    min_range_m=self.cfg.bearing_triang_min_range_m,
                )
                if tri_res is not None:
                    pos_tri, P_ne_triang = tri_res
                    u_tri = alt_prior_rel_m if has_3d_alt_seed else max(pos_tri[2], alt_prior_rel_m)
                    pos_init = np.array([pos_tri[0], pos_tri[1], u_tri], dtype=np.float64)
                    p_pos = np.array([P_ne_triang[0, 0], P_ne_triang[1, 1], 95.0**2], dtype=np.float64)
                    corroborating_prev = prev
                    matched_buf_idx = buf_idx
                    break
            if matched_buf_idx >= 0:
                self._bearing_buffer.pop(matched_buf_idx)
            else:
                self._bearing_buffer.append(meas)

        if pos_init is None or not np.all(np.isfinite(pos_init)):
            return None

        has_2d_only = mt in (MeasurementType.POS_2D, MeasurementType.POLAR_2D, MeasurementType.BEARING_1D)
        for existing_tr in self.tracks:
            ex_x, _ = existing_tr.imm.combined_state()
            dh = float(np.hypot(pos_init[0] - ex_x[0], pos_init[1] - ex_x[1]))
            du = abs(float(pos_init[2] - ex_x[2]))
            if dh <= self.cfg.duplicate_birth_horiz_m and (has_2d_only or du <= self.cfg.duplicate_birth_vert_m):
                if (
                    not is_bearing_birth
                    and not meas.is_quarantined
                    and _is_primary_cyber_or_utm(meas)
                    and dh <= 25.0
                ):
                    existing_tr.attrs.update(meas, assoc_weight=0.50)
                    existing_tr.fragment_sensor_keys.add(f"{meas.team.strip().upper()}:{_canonical_id(meas)}")
                    if _is_utm_measurement(meas):
                        existing_tr.is_cooperative = True
                return None

        x0 = np.concatenate([pos_init, vel_init, [0.0]])
        P0 = np.diag(np.concatenate([p_pos, p_vel, [0.35**2]]))
        if P_ne_triang is not None:
            P0[0:2, 0:2] = P_ne_triang
            P0 = ensure_spd(P0)

        stitched = self._try_stitch_expired_track(meas, scan_ts_ns, x0, P0, corroborating_meas=corroborating_prev)
        if stitched is not None:
            if not is_bearing_birth:
                stitched.has_range_or_pos_hit = True
            self.tracks.append(stitched)
            return stitched

        attrs = AttributeFusionState(friendly_priors=self.friendly_priors)
        setattr(attrs, "episode_has_utm", self._episode_has_utm)
        if corroborating_prev is not None:
            attrs.update(corroborating_prev, assoc_weight=1.0)
        attrs.update(meas, assoc_weight=1.0)

        auto_confirm = bool((not is_bearing_birth) and _is_primary_cyber_or_utm(meas) and meas.clutter_prior < 0.35)
        hit_ts_init = (
            [corroborating_prev.timestamp_ns, scan_ts_ns]
            if corroborating_prev is not None
            else [scan_ts_ns]
        )

        brg_hits: Dict[str, int] = {}
        if is_bearing_birth:
            k_cur = f"{meas.team.strip().upper()}:{_canonical_id(meas)}"
            brg_hits[k_cur] = brg_hits.get(k_cur, 0) + 1
            if corroborating_prev is not None:
                k_prev = f"{corroborating_prev.team.strip().upper()}:{_canonical_id(corroborating_prev)}"
                brg_hits[k_prev] = brg_hits.get(k_prev, 0) + 1

        tr = Track(
            internal_id=self._next_internal_id,
            track_uuid=str(uuid.uuid4()),
            imm=IMMUKF(x0, P0, cfg=self.cfg.imm),
            attrs=attrs,
            created_ts_ns=scan_ts_ns,
            last_update_ts_ns=scan_ts_ns,
            last_predict_ts_ns=scan_ts_ns,
            confirmed=auto_confirm,
            confirmed_ts_ns=scan_ts_ns if auto_confirm else None,
            hit_timestamps_ns=hit_ts_init,
            has_range_or_pos_hit=(not is_bearing_birth),
            has_3d_alt_hit=(mt in _3D_ALT_MEAS_TYPES),
            bearing_sensor_hits=brg_hits,
        )
        if corroborating_prev is not None:
            self._record_track_measurement(tr, corroborating_prev)
            if corroborating_prev.raw_object_id:
                tr.sensor_object_links.add(
                    (
                        corroborating_prev.team.strip().upper(),
                        _canonical_id(corroborating_prev),
                        corroborating_prev.raw_object_id,
                    )
                )
        self._record_track_measurement(tr, meas)
        if meas.raw_object_id:
            tr.sensor_object_links.add((meas.team.strip().upper(), _canonical_id(meas), meas.raw_object_id))

        self._record_posterior_sample(tr, scan_ts_ns)

        if self.cfg.smoothing_mode != "none":
            x_f, P_f = tr.imm.combined_state()
            tr.history.append(
                SmoothingCheckpoint(ts_ns=scan_ts_ns, x_filt=x_f, P_filt=P_f, transition=None)
            )

        self._next_internal_id += 1
        self.tracks.append(tr)
        return tr

    def _maintain_lifecycle(self, now_ts_ns: int) -> None:
        win_ns = int(self.cfg.confirm_window_s * 1e9)
        min_span_ns = int(self.cfg.min_confirm_span_s * 1e9)
        kept: List[Track] = []
        for tr in self.tracks:
            if not tr.confirmed:
                recent = [t for t in tr.hit_timestamps_ns if now_ts_ns - t <= win_ns]
                mean_cp = float(getattr(tr.attrs, "mean_clutter_prior", 0.30))
                req_hits = self.cfg.confirm_hits + (2 if mean_cp >= 0.65 else 0)
                sensor_hits_map = getattr(tr.attrs, "_sensor_hits", None)
                distinct_sensors = max(
                    len(sensor_hits_map) if sensor_hits_map is not None else 0,
                    len({k[1] for k in tr.sensor_object_links}),
                    len(tr.fragment_sensor_keys),
                )
                span_ok = (
                    (len(recent) >= 2 and (max(recent) - min(recent)) >= min_span_ns)
                    or distinct_sensors >= 2
                    or self.cfg.confirm_hits <= 1
                )

                if tr.has_range_or_pos_hit:
                    can_confirm = len(recent) >= req_hits and span_ok
                else:
                    # Bearing-only tracks require >=2 bearing sensors with >=2 hits each AND bounded 2D covariance
                    multi_ray_sensors = sum(1 for c in tr.bearing_sensor_hits.values() if c >= 2)
                    _, P_cur = tr.imm.combined_state()
                    horiz_trace = float(P_cur[0, 0] + P_cur[1, 1])
                    can_confirm = (
                        len(recent) >= max(req_hits, 4)
                        and multi_ray_sensors >= 2
                        and horiz_trace <= (40.0 ** 2)
                    )

                if can_confirm:
                    tr.confirmed = True
                    tr.confirmed_ts_ns = now_ts_ns

            coast_s = tr.age_since_hit_s(now_ts_ns)
            limit = self.cfg.max_coast_s if tr.confirmed else self.cfg.max_tentative_coast_s
            if coast_s <= limit:
                kept.append(tr)
            else:
                if tr.posterior_timestamps_ns:
                    self._retired_tracks[tr.internal_id] = tr
                if tr.confirmed:
                    self._recently_expired.append(tr)
                    if self.cfg.smoothing_mode != "none" and tr.history:
                        self.archived_tracks.append(tr)

        if len(kept) > 1 and self.cfg.merge_duplicate_pos_m > 0.0:
            kept.sort(
                key=lambda t: (
                    not t.confirmed,
                    not t.has_range_or_pos_hit,
                    -len(t.hit_timestamps_ns),
                    t.created_ts_ns,
                )
            )
            states = [t.imm.combined_state()[0] for t in kept]
            dropped_ids: Set[int] = set()
            merged: List[Track] = []
            for i, tr_hi in enumerate(kept):
                if tr_hi.internal_id in dropped_ids:
                    continue
                merged.append(tr_hi)
                xi = states[i]
                for j in range(i + 1, len(kept)):
                    tr_lo = kept[j]
                    if tr_lo.internal_id in dropped_ids:
                        continue
                    xj = states[j]
                    if (
                        float(np.linalg.norm(xi[:3] - xj[:3])) <= self.cfg.merge_duplicate_pos_m
                        and float(np.linalg.norm(xi[3:6] - xj[3:6])) <= self.cfg.merge_duplicate_vel_mps
                    ):
                        tr_hi.has_range_or_pos_hit = tr_hi.has_range_or_pos_hit or tr_lo.has_range_or_pos_hit
                        tr_hi.has_3d_alt_hit = tr_hi.has_3d_alt_hit or tr_lo.has_3d_alt_hit
                        tr_hi.is_cooperative = tr_hi.is_cooperative or tr_lo.is_cooperative
                        tr_hi.sensor_object_links |= tr_lo.sensor_object_links
                        tr_hi.fragment_sensor_keys |= tr_lo.fragment_sensor_keys
                        tr_hi.fragment_raw_object_ids |= tr_lo.fragment_raw_object_ids
                        for m_lo in tr_lo.measurements:
                            self._record_track_measurement(tr_hi, m_lo)
                        for bk, bv in tr_lo.bearing_sensor_hits.items():
                            tr_hi.bearing_sensor_hits[bk] = tr_hi.bearing_sensor_hits.get(bk, 0) + bv
                        if hasattr(tr_hi.attrs, "merge_from"):
                            tr_hi.attrs.merge_from(tr_lo.attrs)
                        self._retired_tracks.pop(tr_lo.internal_id, None)
                        dropped_ids.add(tr_lo.internal_id)
            kept = merged

        self.tracks = kept

    # -------------------------------------------------------------------------
    # Stage 3.5 TrackFragment Export (Tentative + Confirmed, Active + Retired)
    # -------------------------------------------------------------------------
    def export_track_fragments(
        self,
        *,
        include_tentative: bool = True,
        include_confirmed: bool = True,
    ) -> List["TrackFragment"]:
        """
        Collect confirmed tracks and eligible low-clutter pre-confirmation TrackFragments
        (both active and retired/coasted) with trace-bounded 7x7 IMM posterior histories,
        constituent calibrated measurements, corroborated sensor provenance, cooperative flag,
        hit count, TrackAttributesSnapshot, and deep-copied AttributeFusionState.
        """
        from .postprocess import TrackFragment

        by_internal_id: Dict[int, Track] = {}
        for tr in self._retired_tracks.values():
            by_internal_id[tr.internal_id] = tr
        for tr in self._recently_expired:
            by_internal_id[tr.internal_id] = tr
        for tr in self.archived_tracks:
            by_internal_id[tr.internal_id] = tr
        for tr in self.tracks:
            by_internal_id[tr.internal_id] = tr

        ordered_tracks = sorted(
            by_internal_id.values(),
            key=lambda t: (t.created_ts_ns, t.internal_id),
        )

        tf_fields = (
            {f.name: f for f in dataclasses.fields(TrackFragment)}
            if dataclasses.is_dataclass(TrackFragment)
            else {}
        )

        def _format_seq_or_array(
            field_name: str,
            items: List[Any],
            as_array_fn: Any,
        ) -> Any:
            f_obj = tf_fields.get(field_name)
            type_str = str(f_obj.type) if f_obj is not None else "np.ndarray"
            if "List" in type_str or "Sequence" in type_str:
                return list(items)
            if "Tuple" in type_str:
                return tuple(items)
            return as_array_fn(items)

        def _format_str_collection(field_name: str, values: Set[str]) -> Any:
            f_obj = tf_fields.get(field_name)
            type_str = str(f_obj.type) if f_obj is not None else "Set[str]"
            if "FrozenSet" in type_str:
                return frozenset(values)
            if "List" in type_str or "Sequence" in type_str:
                return sorted(values)
            if "Tuple" in type_str:
                return tuple(sorted(values))
            return set(values)

        max_cov_trace = float(self.cfg.max_export_cov_trace_m2)
        fragments: List[TrackFragment] = []

        for tr in ordered_tracks:
            if tr.confirmed and not include_confirmed:
                continue
            if (not tr.confirmed) and not include_tentative:
                continue
            if not tr.posterior_timestamps_ns:
                continue

            meas_sorted = sorted(tr.measurements, key=lambda m: m.timestamp_ns)
            is_coop = bool(
                tr.is_cooperative
                or getattr(tr.attrs, "has_utm_obs", False)
                or any((not m.is_quarantined) and _is_utm_measurement(m) for m in meas_sorted)
            )

            # Exclude 1-hit radar noise, bearing-only ghosts, and Stage-3-rejected high-clutter tentative tracks
            if not tr.confirmed and not is_coop:
                mean_cp = float(getattr(tr.attrs, "mean_clutter_prior", 0.30))
                n_recent_hits = len(tr.hit_timestamps_ns)
                n_pos_hits = sum(
                    1
                    for m in meas_sorted
                    if (not m.is_quarantined)
                    and m.meas_type not in (MeasurementType.BEARING_1D, MeasurementType.METADATA_ONLY)
                    and not _is_frozen_hold(m)
                )
                if (
                    not tr.has_range_or_pos_hit
                    or n_pos_hits < 2
                    or mean_cp >= 0.45
                    or n_recent_hits < 2
                    or n_recent_hits >= self.cfg.confirm_hits
                ):
                    continue

            attr_copy = copy.deepcopy(tr.attrs)
            snap = self._snapshot_attrs(attr_copy)
            if snap.clutter_prob >= self.cfg.clutter_suppress_threshold and not is_coop:
                continue

            # Keep only trace-bounded posterior samples (matching v3.1 collect_native_scan_emissions)
            ts_list: List[int] = []
            states_list: List[np.ndarray] = []
            covs_list: List[np.ndarray] = []
            for ts_i, x_i, P_i in zip(
                tr.posterior_timestamps_ns,
                tr.posterior_states_7d,
                tr.posterior_covs_7d,
            ):
                if float(np.trace(P_i[0:3, 0:3])) <= max_cov_trace:
                    ts_list.append(int(ts_i))
                    states_list.append(x_i.copy())
                    covs_list.append(P_i.copy())

            if not ts_list:
                continue

            # Assemble clean non-quarantined sensor_keys (excluding LJJX & unsustained 1D ray crossings)
            corrob_attr_keys = {str(s_k) for s_k in getattr(attr_copy, "sensor_keys", set()) if s_k}
            loc_meas_keys = {
                f"{m.team.strip().upper()}:{_canonical_id(m)}"
                for m in meas_sorted
                if (not m.is_quarantined)
                and m.meas_type not in (MeasurementType.BEARING_1D, MeasurementType.METADATA_ONLY)
            }
            sensor_keys = set(loc_meas_keys) | corrob_attr_keys
            if not sensor_keys:
                sensor_keys = {
                    f"{m.team.strip().upper()}:{_canonical_id(m)}"
                    for m in meas_sorted
                    if not m.is_quarantined
                }

            raw_object_ids = set(tr.fragment_raw_object_ids)
            for _, _, oid in tr.sensor_object_links:
                if oid and oid.strip():
                    raw_object_ids.add(oid.strip())
            for m in meas_sorted:
                if (not m.is_quarantined) and m.raw_object_id and m.raw_object_id.strip():
                    if (not tr.has_range_or_pos_hit) or m.meas_type != MeasurementType.BEARING_1D:
                        raw_object_ids.add(m.raw_object_id.strip())

            hit_cnt = int(
                tr.non_frozen_hits
                if tr.non_frozen_hits > 0
                else max(len(meas_sorted), len(tr.hit_timestamps_ns), 1)
            )

            ts_val = _format_seq_or_array(
                "timestamps_ns",
                ts_list,
                lambda xs: np.asarray(xs, dtype=np.int64),
            )
            states_val = _format_seq_or_array(
                "states_7d",
                states_list,
                lambda xs: np.asarray(xs, dtype=np.float64).reshape(-1, 7),
            )
            covs_val = _format_seq_or_array(
                "covs_7d",
                covs_list,
                lambda xs: np.asarray(xs, dtype=np.float64).reshape(-1, 7, 7),
            )
            skeys_val = _format_str_collection("sensor_keys", sensor_keys)
            oids_val = _format_str_collection("raw_object_ids", raw_object_ids)

            candidate_kwargs: Dict[str, Any] = {
                "track_uuid": tr.track_uuid,
                "fragment_id": tr.track_uuid,
                "internal_id": tr.internal_id,
                "confirmed": bool(tr.confirmed),
                "is_confirmed": bool(tr.confirmed),
                "was_confirmed": bool(tr.confirmed),
                "confirmed_ts_ns": tr.confirmed_ts_ns,
                "created_ts_ns": int(tr.created_ts_ns),
                "first_ts_ns": int(ts_list[0]),
                "last_ts_ns": int(ts_list[-1]),
                "last_update_ts_ns": int(tr.last_update_ts_ns),
                "timestamps_ns": ts_val,
                "states_7d": states_val,
                "covs_7d": covs_val,
                "measurements": meas_sorted,
                "raw_object_ids": oids_val,
                "sensor_keys": skeys_val,
                "is_cooperative": is_coop,
                "hit_count": hit_cnt,
                "attrs": snap,
                "uas_confidence": float(snap.uas_confidence),
                "attr_state": attr_copy,
                "has_range_or_pos_hit": bool(tr.has_range_or_pos_hit),
                "has_3d_alt_hit": bool(tr.has_3d_alt_hit),
                "scenario_id": self._active_episode_key[0] if self._active_episode_key else None,
                "iteration_id": self._active_episode_key[1] if self._active_episode_key else None,
            }

            if tf_fields:
                init_kwargs = {
                    k: v for k, v in candidate_kwargs.items() if k in tf_fields and tf_fields[k].init
                }
                fragments.append(TrackFragment(**init_kwargs))
            else:
                fragments.append(
                    TrackFragment(
                        track_uuid=tr.track_uuid,
                        timestamps_ns=ts_val,
                        states_7d=states_val,
                        covs_7d=covs_val,
                        attrs=snap,
                        uas_confidence=float(snap.uas_confidence),
                        confirmed=bool(tr.confirmed),
                        raw_object_ids=oids_val,
                        sensor_keys=skeys_val,
                        is_cooperative=is_coop,
                        measurements=meas_sorted,
                    )
                )

        return fragments

    def finish(self) -> List["TrackFragment"]:
        """
        Finalize episode tracking: flush any buffered URTS smoothing windows when
        smoothing is enabled, and return tentative + confirmed TrackFragments.
        """
        if self.cfg.smoothing_mode != "none":
            self.finalize_smoothing()
        return self.export_track_fragments()

    # -------------------------------------------------------------------------
    # Causal 100 ms Grid Sampling (--time-interpolation --smoothing none)
    # -------------------------------------------------------------------------
    def sample_active_tracks(self, grid_ts_ns: int) -> List[SampledTrackState]:
        """Non-destructively predict confirmed, non-clutter active tracks to 100 ms grid tick."""
        sampled: List[SampledTrackState] = []
        for tr in self.tracks:
            if not tr.confirmed:
                continue
            coast_s = (grid_ts_ns - tr.last_update_ts_ns) * 1e-9
            if coast_s < -0.25 or coast_s > self.cfg.max_coast_s:
                continue

            dt = max((grid_ts_ns - tr.last_predict_ts_ns) * 1e-9, 0.0)
            x_g, P_g = tr.imm.predict_only(dt)
            cov_pos = P_g[0:3, 0:3]
            if float(np.trace(cov_pos)) > self.cfg.max_export_cov_trace_m2:
                continue

            snap = self._snapshot_attrs(tr.attrs)
            if snap.clutter_prob >= self.cfg.clutter_suppress_threshold:
                continue

            sampled.append(
                SampledTrackState(
                    track_uuid=tr.track_uuid,
                    pos_neu=x_g[0:3].copy(),
                    cov_pos_neu=cov_pos.copy(),
                    attrs=snap,
                    vel_neu=x_g[3:6].copy(),
                    x_post=x_g.copy(),
                )
            )
        return sampled

    # -------------------------------------------------------------------------
    # Fixed-Lag & Full-Batch IMM-URTS Smoothing (--time-interpolation)
    # -------------------------------------------------------------------------
    def _emit_smoothed_window(self, tr: Track, up_to_ts_ns: Optional[int]) -> None:
        """
        Run URTS over `tr.history`, emit exportable grid ticks with ts_ns <= up_to_ts_ns,
        clear emitted slot tags to prevent anchor duplication, and prune emitted prefix.
        """
        if not tr.history:
            return

        if self.cfg.retroactive_confirm_export and tr.confirmed and tr.confirmed_ts_ns is not None:
            for cp in tr.history:
                if cp.grid_slot_idx is not None and cp.coast_valid and cp.ts_ns <= tr.confirmed_ts_ns:
                    cp.exportable = True

        has_ready = any(
            cp.grid_slot_idx is not None and (up_to_ts_ns is None or cp.ts_ns <= up_to_ts_ns)
            for cp in tr.history
        )
        if not has_ready:
            return

        smoothed = run_imm_urts_smoother(tr.history)
        latest_attrs = self._snapshot_attrs(tr.attrs)
        last_ready_idx = -1

        for idx, (cp, (x_sm, P_sm)) in enumerate(zip(tr.history, smoothed)):
            if up_to_ts_ns is not None and cp.ts_ns > up_to_ts_ns:
                break
            if cp.grid_slot_idx is not None:
                slot_idx = cp.grid_slot_idx
                was_exportable = cp.exportable
                cp.grid_slot_idx = None
                cp.exportable = False
                last_ready_idx = idx

                if not was_exportable:
                    continue
                cov_pos = P_sm[0:3, 0:3]
                if float(np.trace(cov_pos)) > self.cfg.max_export_cov_trace_m2:
                    continue
                attrs = latest_attrs if self.cfg.smooth_attributes else cp.attrs
                if attrs is None or attrs.clutter_prob >= self.cfg.clutter_suppress_threshold:
                    continue
                self._emitted_smoothed[slot_idx].append(
                    SampledTrackState(
                        track_uuid=tr.track_uuid,
                        pos_neu=x_sm[0:3].copy(),
                        cov_pos_neu=cov_pos.copy(),
                        attrs=attrs,
                        vel_neu=x_sm[3:6].copy(),
                        x_post=x_sm.copy(),
                    )
                )

        if up_to_ts_ns is None:
            tr.history.clear()
        elif last_ready_idx > 0:
            tr.history = tr.history[last_ready_idx:]
            tr.history[0].transition = None

    def step_grid_tick(self, slot_idx: int, grid_ts_ns: int) -> None:
        """
        Advance all active tracks to 100 ms grid tick `grid_ts_ns`, append a grid checkpoint,
        prune expired coasting tracks, and flush ready smoothed outputs in fixed-lag mode.
        """
        if self.cfg.smoothing_mode == "none":
            raise RuntimeError("step_grid_tick() requires smoothing_mode in {'fixed_lag', 'batch'}.")

        for tr in self.tracks:
            dt = max((grid_ts_ns - tr.last_predict_ts_ns) * 1e-9, 0.0)
            trans = tr.imm.predict_with_cross_cov(dt)
            tr.last_predict_ts_ns = max(tr.last_predict_ts_ns, grid_ts_ns)
            x_f, P_f = tr.imm.combined_state()

            coast_s = (grid_ts_ns - tr.last_update_ts_ns) * 1e-9
            snap = self._snapshot_attrs(tr.attrs)
            coast_valid = bool(-0.25 <= coast_s <= self.cfg.max_coast_s)
            tr.history.append(
                SmoothingCheckpoint(
                    ts_ns=tr.last_predict_ts_ns,
                    x_filt=x_f,
                    P_filt=P_f,
                    transition=trans,
                    grid_slot_idx=slot_idx,
                    exportable=bool(tr.confirmed and coast_valid),
                    coast_valid=coast_valid,
                    attrs=snap,
                )
            )

        self._maintain_lifecycle(grid_ts_ns)

        if self.cfg.smoothing_mode == "fixed_lag":
            lag_ns = int(self.cfg.smoothing_lag_s * 1e9)
            tentative_hold_ns = int(max(self.cfg.smoothing_lag_s, self.cfg.confirm_window_s + 0.5) * 1e9)
            for tr in self.tracks:
                if not tr.confirmed and self.cfg.retroactive_confirm_export:
                    eff_cutoff_ns = grid_ts_ns - tentative_hold_ns
                else:
                    eff_cutoff_ns = grid_ts_ns - lag_ns
                self._emit_smoothed_window(tr, up_to_ts_ns=eff_cutoff_ns)
            for tr in self.archived_tracks:
                if tr not in self.tracks:
                    self._emit_smoothed_window(tr, up_to_ts_ns=None)
            self.archived_tracks.clear()

    def finalize_smoothing(self) -> Dict[int, List[SampledTrackState]]:
        """Flush all remaining buffered checkpoints (fixed-lag tail or full-batch tracks)."""
        seen_ids: Set[int] = set()
        for tr in self.archived_tracks + self.tracks:
            if tr.internal_id not in seen_ids:
                seen_ids.add(tr.internal_id)
                self._emit_smoothed_window(tr, up_to_ts_ns=None)
        self.archived_tracks.clear()
        return dict(self._emitted_smoothed)


def group_measurements_into_scans(
    measurements: List[CanonicalMeasurement],
    scan_window_ns: int = 25_000_000,
    *,
    time_interpolation: bool = False,
    grid_step_ns: int = 100_000_000,
    grid_timestamps_ns: Optional[Sequence[int]] = None,
) -> List[Tuple[int, List[CanonicalMeasurement]]]:
    """
    Group a time-sorted stream into single-modality per-sensor scans keyed by
    (scenario_id, iteration_id, team_upper, canonical_sensor_id, meas_type, is_quarantined)
    within `scan_window_ns`, splitting duplicate `raw_object_id` bursts and preserving
    explicit `state == 'lost'` track-drop cues. When `time_interpolation` is active (or
    `grid_timestamps_ns` is supplied), scans are additionally sliced at every 100 ms UTC
    grid boundary `t_g` (Functional Spec v3.0 Algorithm 3).
    """
    BucketKey = Tuple[Optional[int], Optional[int], str, str, MeasurementType, bool]
    active_buckets: Dict[BucketKey, List[CanonicalMeasurement]] = {}
    bucket_obj_ids: Dict[BucketKey, Set[str]] = defaultdict(set)
    bucket_grid_ids: Dict[BucketKey, int] = {}
    emitted: List[Tuple[EpisodeKey, int, List[CanonicalMeasurement]]] = []

    slice_grid = bool(time_interpolation or (grid_timestamps_ns is not None and len(grid_timestamps_ns) > 0))
    sorted_grid_ts = sorted(int(t) for t in grid_timestamps_ns) if grid_timestamps_ns else None

    has_episode_ids = False
    for m in measurements:
        ep_key: EpisodeKey = (m.scenario_id, m.iteration_id)
        if ep_key != (None, None):
            has_episode_ids = True

        if m.state and m.state.strip().lower() == "lost":
            if m.raw_object_id:
                emitted.append((ep_key, m.timestamp_ns, [m]))
            continue
        if m.meas_type == MeasurementType.METADATA_ONLY or m.z.size == 0:
            continue

        key: BucketKey = (
            m.scenario_id,
            m.iteration_id,
            m.team.strip().upper(),
            _canonical_id(m),
            m.meas_type,
            m.is_quarantined,
        )
        oid = m.raw_object_id.strip() if m.raw_object_id else ""
        m_grid_id = _grid_bucket_id(m.timestamp_ns, grid_step_ns, sorted_grid_ts) if slice_grid else 0
        bucket = active_buckets.get(key)

        if bucket and (
            (m.timestamp_ns - bucket[0].timestamp_ns) > scan_window_ns
            or (oid and oid in bucket_obj_ids[key])
            or (slice_grid and m_grid_id != bucket_grid_ids[key])
        ):
            emitted.append(
                ((bucket[0].scenario_id, bucket[0].iteration_id), max(ev.timestamp_ns for ev in bucket), bucket)
            )
            active_buckets[key] = [m]
            bucket_obj_ids[key] = {oid} if oid else set()
            bucket_grid_ids[key] = m_grid_id
        elif bucket:
            bucket.append(m)
            if oid:
                bucket_obj_ids[key].add(oid)
        else:
            active_buckets[key] = [m]
            bucket_obj_ids[key] = {oid} if oid else set()
            bucket_grid_ids[key] = m_grid_id

    for bucket in active_buckets.values():
        emitted.append(
            ((bucket[0].scenario_id, bucket[0].iteration_id), max(ev.timestamp_ns for ev in bucket), bucket)
        )

    if has_episode_ids:
        emitted.sort(
            key=lambda item: (
                item[0][0] is None,
                item[0][0] or 0,
                item[0][1] is None,
                item[0][1] or 0,
                item[1],
            )
        )
    else:
        emitted.sort(key=lambda item: item[1])

    return [(ts_ns, batch) for _, ts_ns, batch in emitted]
