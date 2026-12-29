from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, cast
import uuid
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

EpisodeKey = Tuple[Optional[int], Optional[int]]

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


def _is_primary_cyber_or_utm(meas: CanonicalMeasurement) -> bool:
    sid = _canonical_id(meas)
    if sid in {"CEQX", "STUG", "VKYY", "QTVS"}:
        return True
    parts = [p.strip() for p in meas.modality.upper().split("--") if p.strip()]
    return bool(parts and parts[0] in {"UTM", "CYBER"})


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
        if isinstance(self.imm, dict):
            valid = {f.name for f in IMMConfig.__dataclass_fields__}
            self.imm = IMMConfig(**{k: v for k, v in self.imm.items() if k in valid})
        if isinstance(self.imm, Mapping):
            valid = {f.name for f in IMMConfig.__dataclass_fields__}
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
    bearing_sensor_hits: Dict[str, int] = field(default_factory=dict)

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
    fusion, default native event-timestamp emission, and optional 100 ms IMM-URTS smoothing.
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
        self._emitted_smoothed: Dict[int, List[SampledTrackState]] = defaultdict(list)
        self._native_emissions: List[NativeTrackSample] = []
        self._native_emission_index: Dict[Tuple[int, str], int] = {}
        self._next_internal_id = 1
        self._bearing_buffer: List[CanonicalMeasurement] = []
        self._active_episode_key: Optional[EpisodeKey] = None
        self._episode_has_utm: bool = False

    def reset(self, friendly_priors: Optional[FriendlyUASPriors] = None) -> None:
        """Clear all active, archived, expired, native, and buffered tracker state between episodes."""
        self.tracks.clear()
        self.archived_tracks.clear()
        self._recently_expired.clear()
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

        if meas.R is not None and meas.R.shape == (meas.z.size, meas.z.size):
            R_out = meas.R.copy()
            diag_idx = np.arange(meas.z.size)
            R_out[diag_idx, diag_idx] = np.maximum(R_out[diag_idx, diag_idx], floor_var)
            R_out = ensure_spd(R_out)
        elif meas.reported_stds is not None and meas.reported_stds.shape == (meas.z.size,):
            has_rep = np.isfinite(meas.reported_stds) & (meas.reported_stds > 0.0)
            merged_var = np.where(has_rep, np.maximum(meas.reported_stds ** 2, floor_var), base_var)
            R_out = np.diag(merged_var)
        else:
            R_out = np.diag(base_var)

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
        if r_h > 25.0:
            az_pred = float(np.arctan2(dp[1], dp[0]))
            az_idx = 0 if mt == MeasurementType.BEARING_1D else 1
            az_diff = abs(float(((meas.z[az_idx] - az_pred + np.pi) % (2.0 * np.pi)) - np.pi))
            az_tol = 5.0 * float(np.sqrt(R_ij[az_idx, az_idx])) + float(np.arctan2(margin_m, r_h)) + 0.15
            if az_diff > az_tol:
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
        if _canonical_id(first_m) in {"VKYY", "QTVS"} or first_m.modality.strip().upper().startswith("UTM"):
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

                if float(beta_0[loc_i]) < 0.70:
                    updated_internal_ids.add(tr.internal_id)
                    eff_hit_ts = max(tr.last_update_ts_ns, scan_ts_ns)
                    dt_hit_s = max((eff_hit_ts - prev_hit_ts) * 1e-9, 0.05)
                    tr.last_update_ts_ns = eff_hit_ts
                    tr.hit_timestamps_ns.append(tr.last_update_ts_ns)
                    if mtype != MeasurementType.BEARING_1D:
                        tr.has_range_or_pos_hit = True
                    for loc_j, mj in enumerate(comp_m):
                        b = float(betas[loc_i, loc_j])
                        if b > 0.15:
                            m_hit = valid_meas[mj]
                            tr.attrs.update(m_hit, assoc_weight=b)
                            if mtype == MeasurementType.BEARING_1D:
                                b_skey = f"{m_hit.team.strip().upper()}:{_canonical_id(m_hit)}"
                                tr.bearing_sensor_hits[b_skey] = tr.bearing_sensor_hits.get(b_skey, 0) + 1
                            if m_hit.raw_object_id:
                                tr.sensor_object_links.add(
                                    (
                                        m_hit.team.strip().upper(),
                                        _canonical_id(m_hit),
                                        m_hit.raw_object_id,
                                    )
                                )

                    if self.cfg.enable_kinematic_class_hints:
                        x_c, _ = tr.imm.combined_state()
                        speed_h = float(np.hypot(x_c[3], x_c[4]))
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
        if self.archived_tracks:
            self.archived_tracks = [
                at for at in self.archived_tracks if at.internal_id != revived.internal_id
            ]

        revived.imm = IMMUKF(x0, P0, cfg=self.cfg.imm)
        revived.last_update_ts_ns = scan_ts_ns
        revived.last_predict_ts_ns = scan_ts_ns
        revived.hit_timestamps_ns.append(scan_ts_ns)
        revived.attrs.set_friendly_priors(self.friendly_priors)
        revived.attrs.update(meas, assoc_weight=1.0)
        if link_key is not None:
            revived.sensor_object_links.add(link_key)
        if corroborating_meas is not None:
            revived.attrs.update(corroborating_meas, assoc_weight=1.0)
            if corroborating_meas.raw_object_id:
                revived.sensor_object_links.add(
                    (
                        corroborating_meas.team.strip().upper(),
                        _canonical_id(corroborating_meas),
                        corroborating_meas.raw_object_id,
                    )
                )

        if self.cfg.smoothing_mode != "none":
            x_f, P_f = revived.imm.combined_state()
            revived.history.append(
                SmoothingCheckpoint(ts_ns=scan_ts_ns, x_filt=x_f, P_filt=P_f, transition=None)
            )
            revived._pending_transition = None

        return revived

    def _try_initiate(self, meas: CanonicalMeasurement, scan_ts_ns: int) -> Optional[Track]:
        if not meas.can_initiate:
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
            if t.confirmed and t.has_range_or_pos_hit and float(t.imm.combined_state()[1][2, 2]) < (45.0 ** 2)
        ]
        alt_prior_rel_m = float(np.clip(np.median(active_3d_alts), 35.0, 220.0)) if active_3d_alts else 85.0

        mt = meas.meas_type
        is_bearing_birth = mt == MeasurementType.BEARING_1D

        if mt in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D):
            pos_init = meas.z[:3].copy()
            p_pos = np.maximum(r_diag[:3] * 1.5, np.array([10.0**2, 10.0**2, 15.0**2]))
            if mt == MeasurementType.POS_3D_VEL_3D:
                vel_init = meas.z[3:6].copy()
                p_vel = np.maximum(r_diag[3:6] * 1.5, np.array([3.0**2, 3.0**2, 3.0**2]))
            elif mt == MeasurementType.POS_3D_VEL_2D:
                vel_init[:2] = meas.z[3:5].copy()
                p_vel[:2] = np.maximum(r_diag[3:5] * 1.5, np.array([3.0**2, 3.0**2]))
        elif mt == MeasurementType.POS_2D:
            base_u = float(meas.sensor_neu[2]) if (meas.sensor_neu.size >= 3 and np.isfinite(meas.sensor_neu[2])) else 0.0
            pos_init = np.array([meas.z[0], meas.z[1], max(base_u + 80.0, alt_prior_rel_m)], dtype=np.float64)
            p_pos = np.array([max(r_diag[0] * 1.5, 25.0**2), max(r_diag[1] * 1.5, 25.0**2), 85.0**2])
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
            du_guess = max(alt_prior_rel_m - s_u, 45.0)
            if self._use_2d_ground_range(meas):
                r_h = r
            else:
                r_h = float(np.sqrt(max(r * r - du_guess * du_guess, (0.5 * r) ** 2)))
            pos_init = np.array([meas.sensor_neu[0] + r_h * np.cos(az), meas.sensor_neu[1] + r_h * np.sin(az), s_u + du_guess])
            horiz_var = max(r_diag[0] * 1.5, (r_h * np.sqrt(r_diag[1])) ** 2, 25.0**2)
            p_pos = np.array([horiz_var, horiz_var, 85.0**2], dtype=np.float64)
        elif mt == MeasurementType.BEARING_1D:
            cutoff = scan_ts_ns - int(self.cfg.bearing_triang_window_s * 1e9)
            self._bearing_buffer = [b for b in self._bearing_buffer if b.timestamp_ns >= cutoff]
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
                    pos_init = np.array([pos_tri[0], pos_tri[1], max(pos_tri[2], alt_prior_rel_m)], dtype=np.float64)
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
                existing_tr.attrs.update(meas, assoc_weight=0.50)
                if meas.raw_object_id:
                    existing_tr.sensor_object_links.add(
                        (meas.team.strip().upper(), _canonical_id(meas), meas.raw_object_id)
                    )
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
        attrs.update(meas, assoc_weight=1.0)
        if corroborating_prev is not None:
            attrs.update(corroborating_prev, assoc_weight=1.0)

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
            bearing_sensor_hits=brg_hits,
        )
        if meas.raw_object_id:
            tr.sensor_object_links.add((meas.team.strip().upper(), _canonical_id(meas), meas.raw_object_id))
        if corroborating_prev is not None and corroborating_prev.raw_object_id:
            tr.sensor_object_links.add(
                (
                    corroborating_prev.team.strip().upper(),
                    _canonical_id(corroborating_prev),
                    corroborating_prev.raw_object_id,
                )
            )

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
                        tr_hi.sensor_object_links |= tr_lo.sensor_object_links
                        for bk, bv in tr_lo.bearing_sensor_hits.items():
                            tr_hi.bearing_sensor_hits[bk] = tr_hi.bearing_sensor_hits.get(bk, 0) + bv
                        if hasattr(tr_hi.attrs, "merge_from"):
                            tr_hi.attrs.merge_from(tr_lo.attrs)
                        dropped_ids.add(tr_lo.internal_id)
            kept = merged

        self.tracks = kept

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