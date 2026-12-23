from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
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

DEFAULT_R_DIAG: Dict[MeasurementType, np.ndarray] = {
    MeasurementType.POS_3D: np.array([15.0**2, 15.0**2, 20.0**2]),
    MeasurementType.POS_3D_VEL_3D: np.array([15.0**2, 15.0**2, 20.0**2, 3.0**2, 3.0**2, 3.0**2]),
    MeasurementType.POS_3D_VEL_2D: np.array([15.0**2, 15.0**2, 20.0**2, 3.0**2, 3.0**2]),
    MeasurementType.POS_2D: np.array([25.0**2, 25.0**2]),
    MeasurementType.SPHERICAL_3D: np.array([25.0**2, np.deg2rad(2.0)**2, np.deg2rad(2.0)**2]),
    MeasurementType.POLAR_2D: np.array([25.0**2, np.deg2rad(3.0)**2]),
    MeasurementType.BEARING_1D: np.array([np.deg2rad(4.0)**2]),
}


def _canonical_id(meas: CanonicalMeasurement) -> str:
    raw = (meas.canonical_sensor_id or meas.sensor_id).strip().upper()
    return SENSOR_ID_ALIASES.get(raw, raw)


def _is_primary_cyber_or_utm(meas: CanonicalMeasurement) -> bool:
    sid = _canonical_id(meas)
    if sid in {"CEQX", "STUG", "VKYY", "QTVS"}:
        return True
    parts = [p.strip() for p in meas.modality.upper().split("--") if p.strip()]
    return bool(parts and parts[0] in {"UTM", "CYBER"})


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
    confirm_hits: int = 3
    confirm_window_s: float = 4.0
    max_coast_s: float = 5.0
    max_tentative_coast_s: float = 2.0
    max_export_cov_trace_m2: float = 250_000.0
    clutter_suppress_threshold: float = 0.70
    bearing_triang_window_s: float = 1.5
    bearing_triang_min_angle_deg: float = 12.0
    bearing_triang_min_baseline_m: float = 25.0
    bearing_triang_max_range_m: float = 4000.0
    associated_detection_r_inflation: float = 1.35
    oosm_max_age_s: float = 2.0
    stitch_max_gap_s: float = 12.0
    stitch_max_dist_m: float = 120.0
    use_quarantined_for_kinematics: bool = False
    use_quarantined_for_attributes: bool = True
    jpda_max_exact_edges: int = 18

    # IMM-URTS smoothing options
    smoothing_mode: str = "none"                 # "none" | "fixed_lag" | "batch"
    smoothing_lag_s: float = 2.0
    smooth_attributes: bool = True
    retroactive_confirm_export: bool = False

    imm: IMMConfig = field(default_factory=IMMConfig)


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
    _stitch_gap_break: bool = field(default=False, init=False, repr=False)

    def age_since_hit_s(self, ts_ns: int) -> float:
        return (ts_ns - self.last_update_ts_ns) * 1e-9


@dataclass
class SampledTrackState:
    track_uuid: str
    pos_neu: np.ndarray          # [n, e, u] meters in scenario-origin NEU
    cov_pos_neu: np.ndarray      # 3x3 positional covariance in scenario-origin NEU
    attrs: TrackAttributesSnapshot


def _solve_jpda_cluster(
    log_lik_matrix: np.ndarray,
    gate_mask: np.ndarray,
    p_d: float,
    p_g: float,
    clutter_density: float | np.ndarray = 1e-6,
    max_exact_edges: int = 18,
    log_clutter_density: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute marginal association probabilities betas (n_tracks, n_meas) and beta_0 (n_tracks,)
    for one connected component of gated tracks and measurements.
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

    miss_weight = max((1.0 - p_d * p_g), 1e-6)
    log_pd_over_miss = float(np.log(max(p_d, 1e-9)) - np.log(miss_weight))

    if num_edges > max_exact_edges or n_t > 6 or n_m > 10:
        # Augmented (n_t, n_m + n_t) assignment with explicit 0-cost missed-detection columns
        aug_cost = np.full((n_t, n_m + n_t), 1e9, dtype=np.float64)
        for i in range(n_t):
            aug_cost[i, n_m + i] = 0.0
            for j in range(n_m):
                if gate_mask[i, j]:
                    log_lr = log_pd_over_miss + float(log_lik_matrix[i, j]) - float(log_clutter_vec[j])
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
                log_lr = log_pd_over_miss + float(log_lik_matrix[i, j]) - float(log_clutter_vec[j])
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


def _triangulate_bearings(
    s1: np.ndarray,
    az1: float,
    s2: np.ndarray,
    az2: float,
    min_angle_deg: float,
    max_range_m: float,
    min_baseline_m: float = 25.0,
) -> Optional[np.ndarray]:
    """2D horizontal intersection of two RF bearing rays from spatially separated sensors."""
    if s1.size < 3 or s2.size < 3 or not (np.all(np.isfinite(s1[:2])) and np.all(np.isfinite(s2[:2]))):
        return None
    dp = s2[:2] - s1[:2]
    if float(np.hypot(dp[0], dp[1])) < min_baseline_m:
        return None

    d1 = np.array([np.cos(az1), np.sin(az1)], dtype=np.float64)
    d2 = np.array([np.cos(az2), np.sin(az2)], dtype=np.float64)
    cross = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(cross) < np.sin(np.deg2rad(min_angle_deg)):
        return None

    t1 = float((dp[0] * d2[1] - dp[1] * d2[0]) / cross)
    t2 = float((dp[0] * d1[1] - dp[1] * d1[0]) / cross)
    if t1 <= 5.0 or t2 <= 5.0 or t1 > max_range_m or t2 > max_range_m:
        return None

    pos_2d = s1[:2] + t1 * d1
    u1 = float(s1[2]) if np.isfinite(s1[2]) else 0.0
    u2 = float(s2[2]) if np.isfinite(s2[2]) else 0.0
    alt_guess = 0.5 * (u1 + u2) + 40.0
    return np.array([pos_2d[0], pos_2d[1], alt_guess], dtype=np.float64)


class MultiTargetTracker:
    """
    Asynchronous multi-sensor C-UAS tracker with 7D IMM-UKF, Stage 2 clutter-aware
    heterogeneous-R connected-component JPDA, Bayesian attribute fusion, and optional
    fixed-lag or full-batch IMM-URTS smoothing.
    """

    def __init__(
        self,
        cfg: Optional[TrackerConfig] = None,
        cal_params: Optional[Dict[str, SensorCalibrationParams]] = None,
    ) -> None:
        self.cfg = cfg or TrackerConfig()
        if self.cfg.smoothing_mode not in ("none", "fixed_lag", "batch"):
            raise ValueError(f"Invalid smoothing_mode: {self.cfg.smoothing_mode}")

        self.cal_params = cal_params or {}
        self._cal_exact: Dict[Tuple[str, str, str], SensorCalibrationParams] = {}
        self._cal_by_sensor: Dict[Tuple[str, str], List[SensorCalibrationParams]] = defaultdict(list)
        self._index_cal_params()

        self.tracks: List[Track] = []
        self.archived_tracks: List[Track] = []
        self._recently_expired: List[Track] = []
        self._emitted_smoothed: Dict[int, List[SampledTrackState]] = defaultdict(list)
        self._next_internal_id = 1
        self._bearing_buffer: List[CanonicalMeasurement] = []

    def _index_cal_params(self) -> None:
        for p in self.cal_params.values():
            team_u = p.team.strip().upper()
            raw_u = p.sensor_id.strip().upper()
            canon_attr = getattr(p, "canonical_sensor_id", "") or ""
            canon_u = (canon_attr or SENSOR_ID_ALIASES.get(raw_u, raw_u)).strip().upper()
            mt = p.meas_type
            self._cal_exact[(team_u, canon_u, mt)] = p
            self._cal_exact[(team_u, raw_u, mt)] = p
            self._cal_by_sensor[(canon_u, mt)].append(p)
            if raw_u != canon_u:
                self._cal_by_sensor[(raw_u, mt)].append(p)

    def _lookup_cal(self, meas: CanonicalMeasurement) -> Optional[SensorCalibrationParams]:
        team_u = meas.team.strip().upper()
        raw_u = meas.sensor_id.strip().upper()
        canon_u = _canonical_id(meas)
        mt = meas.meas_type.value
        p = self._cal_exact.get((team_u, canon_u, mt)) or self._cal_exact.get((team_u, raw_u, mt))
        if p is not None:
            return p
        cands = self._cal_by_sensor.get((canon_u, mt), [])
        return cands[0] if len(cands) == 1 else None

    def _resolve_r(
        self,
        meas: CanonicalMeasurement,
        oosm_lag_s: float = 0.0,
        apply_assoc_inflation: bool = True,
    ) -> np.ndarray:
        default_var = DEFAULT_R_DIAG[meas.meas_type]
        floor_var = default_var * 0.04
        p = self._lookup_cal(meas)
        if p is not None and len(p.recommended_R_diag) == meas.z.size:
            base_var = np.maximum(np.asarray(p.recommended_R_diag, dtype=np.float64), floor_var)
        else:
            base_var = default_var.copy()

        if meas.R is not None and meas.R.shape == (meas.z.size, meas.z.size):
            r_out = meas.R.copy()
            diag_idx = np.arange(meas.z.size)
            r_out[diag_idx, diag_idx] = np.maximum(r_out[diag_idx, diag_idx], floor_var)
            r_out = ensure_spd(r_out)
        elif meas.reported_stds is not None and meas.reported_stds.shape == (meas.z.size,):
            has_rep = np.isfinite(meas.reported_stds) & (meas.reported_stds > 0.0)
            merged_var = np.where(has_rep, np.maximum(meas.reported_stds ** 2, floor_var), base_var)
            r_out = np.diag(merged_var)
        else:
            r_out = np.diag(base_var)

        if apply_assoc_inflation and meas.has_associated_detections and self.cfg.associated_detection_r_inflation > 1.0:
            r_out = r_out * float(self.cfg.associated_detection_r_inflation)

        if oosm_lag_s > 0.0:
            # First-order retrodiction uncertainty inflation for slightly delayed OOSM scans
            pos_lag_var = (15.0 * oosm_lag_s) ** 2
            vel_lag_var = (4.0 * oosm_lag_s) ** 2
            ang_lag_var = (np.deg2rad(3.0) * oosm_lag_s) ** 2
            mt = meas.meas_type
            r_out = r_out.copy()
            if mt in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D):
                for d in range(3):
                    r_out[d, d] += pos_lag_var
                for d in range(3, meas.z.size):
                    r_out[d, d] += vel_lag_var
            elif mt == MeasurementType.POS_2D:
                r_out[0, 0] += pos_lag_var
                r_out[1, 1] += pos_lag_var
            elif mt == MeasurementType.SPHERICAL_3D:
                r_out[0, 0] += pos_lag_var
                r_out[1, 1] += ang_lag_var
                r_out[2, 2] += ang_lag_var
            elif mt == MeasurementType.POLAR_2D:
                r_out[0, 0] += pos_lag_var
                r_out[1, 1] += ang_lag_var
            elif mt == MeasurementType.BEARING_1D:
                r_out[0, 0] += ang_lag_var

        return r_out

    def _use_2d_ground_range(self, meas: CanonicalMeasurement) -> bool:
        p = self._lookup_cal(meas)
        return bool(p is not None and p.range_convention == "2D_ground_range")

    def _clutter_multiplier(self, meas: CanonicalMeasurement) -> float:
        p_c = float(np.clip(meas.clutter_prior, 0.01, 0.99))
        odds_ratio = (p_c / (1.0 - p_c)) * 4.0
        return float(np.clip(odds_ratio, self.cfg.clutter_scale_min, self.cfg.clutter_scale_max))

    def _effective_log_clutter_density(self, meas: CanonicalMeasurement, r: np.ndarray) -> float:
        mult = self._clutter_multiplier(meas)
        if not self.cfg.use_gate_normalized_clutter:
            return float(np.log(max(self.cfg.clutter_density * mult, 1e-300)))

        m = meas.z.size
        gamma_val = float(chi2.ppf(self.cfg.gate_prob, df=m))
        l_r = safe_cholesky(r)
        # Reference innovation volume V_G(S_ref) with S_ref = 4.0 * R (strictly track-independent)
        half_log_det_s_ref = 0.5 * m * float(np.log(4.0)) + float(np.sum(np.log(np.diag(l_r))))
        log_v_gate = (
            0.5 * m * float(np.log(np.pi * max(gamma_val, 1e-9)))
            - float(gammaln(0.5 * m + 1.0))
            + half_log_det_s_ref
        )
        expected_fa = max(self.cfg.expected_fa_per_gate * mult, 1e-12)
        return float(np.log(expected_fa) - log_v_gate)

    def _effective_clutter_density(self, meas: CanonicalMeasurement) -> float:
        r = self._resolve_r(meas)
        return float(np.exp(np.clip(self._effective_log_clutter_density(meas, r), -690.0, 690.0)))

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
        using mode-preserving predictions and 1-to-1 assignment, updating attributes only.
        """
        if not self.tracks or not meas_list:
            return

        n_t = len(self.tracks)
        n_m = len(meas_list)
        cost = np.full((n_t, n_m + n_t), 1e6, dtype=np.float64)
        for i in range(n_t):
            cost[i, n_m + i] = 0.0

        predicted_clones: List[IMMUKF] = []
        for tr in self.tracks:
            dt = max((scan_ts_ns - tr.last_predict_ts_ns) * 1e-9, 0.0)
            predicted_clones.append(tr.imm.predict_clone(dt) if dt > 0.0 else tr.imm)

        for j, meas in enumerate(meas_list):
            r = self._resolve_r(meas)
            use_2d = self._use_2d_ground_range(meas)
            gamma = float(chi2.ppf(self.cfg.gate_prob, df=meas.z.size))
            for i, p_imm in enumerate(predicted_clones):
                stats = p_imm.measurement_prediction(meas.meas_type, r, meas.sensor_neu, use_2d_ground_range=use_2d)
                d2, _, _, _ = p_imm.innovation_likelihood(meas.z, meas.meas_type, stats)
                if d2 <= gamma:
                    # Negative cost when inside gate so optimal valid matches beat 0-cost unassigned dummy
                    cost[i, j] = d2 - gamma - 1e-3

        r_ind, c_ind = linear_sum_assignment(cost)
        for r, c in zip(r_ind, c_ind):
            if c < n_m and cost[r, c] < 0.0:
                self.tracks[r].attrs.update(meas_list[c], assoc_weight=0.75)

    @staticmethod
    def _split_homogeneous_subscans(
        meas_list: List[CanonicalMeasurement],
    ) -> List[List[CanonicalMeasurement]]:
        """
        Split measurements into chronological, single-(team, canonical_sensor_id, meas_type)
        sub-scans where no two detections in the same sub-scan share a non-empty raw_object_id.
        """
        ordered = sorted(meas_list, key=lambda m: m.timestamp_ns)
        by_channel: Dict[Tuple[str, str, MeasurementType], List[CanonicalMeasurement]] = defaultdict(list)
        for m in ordered:
            by_channel[(m.team.strip().upper(), _canonical_id(m), m.meas_type)].append(m)

        subscans: List[Tuple[int, List[CanonicalMeasurement]]] = []
        for ch_events in by_channel.values():
            cur_batch: List[CanonicalMeasurement] = []
            seen_obj_ids: Set[str] = set()
            for ev in ch_events:
                oid = ev.raw_object_id.strip() if ev.raw_object_id else ""
                if cur_batch and oid and oid in seen_obj_ids:
                    subscans.append((cur_batch[-1].timestamp_ns, cur_batch))
                    cur_batch = [ev]
                    seen_obj_ids = {oid}
                else:
                    cur_batch.append(ev)
                    if oid:
                        seen_obj_ids.add(oid)
            if cur_batch:
                subscans.append((cur_batch[-1].timestamp_ns, cur_batch))

        subscans.sort(key=lambda pair: pair[0])
        return [batch for _, batch in subscans]

    def process_scan(self, scan_measurements: List[CanonicalMeasurement]) -> None:
        """Process a micro-batched scan (safely partitioning mixed channels or duplicate objectIds)."""
        if not scan_measurements:
            return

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

    def _process_single_type_scan(self, valid_meas: List[CanonicalMeasurement]) -> None:
        scan_ts_ns = max(m.timestamp_ns for m in valid_meas)
        mtype = valid_meas[0].meas_type
        smoothing_enabled = self.cfg.smoothing_mode != "none"

        # Drop severely stale out-of-sequence scans if tracks have already advanced far past scan_ts_ns
        if self.tracks:
            max_pred_ts = max(tr.last_predict_ts_ns for tr in self.tracks)
            if (max_pred_ts - scan_ts_ns) * 1e-9 > self.cfg.oosm_max_age_s:
                return

        # 1. Advance all existing tracks to max(last_predict_ts_ns, scan_ts_ns)
        track_oosm_lags = np.zeros(len(self.tracks), dtype=np.float64)
        for idx_t, tr in enumerate(self.tracks):
            raw_dt = (scan_ts_ns - tr.last_predict_ts_ns) * 1e-9
            if raw_dt < 0.0:
                track_oosm_lags[idx_t] = -raw_dt
                dt = 0.0
            else:
                dt = raw_dt

            if smoothing_enabled:
                trans = tr.imm.predict_with_cross_cov(dt)
                if tr._stitch_gap_break:
                    tr._pending_transition = None
                    tr._stitch_gap_break = False
                else:
                    tr._pending_transition = trans
            else:
                tr.imm.predict(dt)
            tr.last_predict_ts_ns = max(tr.last_predict_ts_ns, scan_ts_ns)

        # 2. Compute per-detection R, measurement predictions & validation gate matrix
        n_t = len(self.tracks)
        n_m = len(valid_meas)
        gate_mask = np.zeros((n_t, n_m), dtype=bool)
        log_lik = np.full((n_t, n_m), -1e6, dtype=np.float64)
        mode_stats_cache: Dict[Tuple[int, int], List[ModeMeasurementStats]] = {}
        resolved_r_cache: Dict[Tuple[int, int], np.ndarray] = {}

        base_r_list = [self._resolve_r(m, oosm_lag_s=0.0) for m in valid_meas]
        log_clutter_all = np.array(
            [self._effective_log_clutter_density(valid_meas[j], base_r_list[j]) for j in range(n_m)],
            dtype=np.float64,
        )
        gamma = float(chi2.ppf(self.cfg.gate_prob, df=valid_meas[0].z.size))

        for i, tr in enumerate(self.tracks):
            lag_i = float(track_oosm_lags[i])
            for j, meas in enumerate(valid_meas):
                r_ij = base_r_list[j] if lag_i == 0.0 else self._resolve_r(meas, oosm_lag_s=lag_i)
                use_2d = self._use_2d_ground_range(meas)
                stats = tr.imm.measurement_prediction(
                    mtype, r_ij, meas.sensor_neu, use_2d_ground_range=use_2d
                )
                min_d2, mix_ll, _, _ = tr.imm.innovation_likelihood(meas.z, mtype, stats)
                compat_ll = tr.attrs.compatibility_log_likelihood(meas)
                # Augment kinematic Mahalanobis gate with attribute incompatibility penalty
                eff_d2 = min_d2 - 2.0 * compat_ll
                if min_d2 <= gamma and eff_d2 <= gamma * 1.25:
                    gate_mask[i, j] = True
                    link_key = (meas.team.strip().upper(), _canonical_id(meas), meas.raw_object_id or "")
                    id_bonus = (
                        0.75
                        if (meas.raw_object_id and link_key in tr.sensor_object_links and min_d2 <= 0.75 * gamma)
                        else 0.0
                    )
                    log_lik[i, j] = mix_ll + compat_ll + id_bonus
                    mode_stats_cache[(i, j)] = stats
                    resolved_r_cache[(i, j)] = r_ij

        # 3. Connected-component decomposition -> clutter-aware heterogeneous-R JPDA updates
        visited_t: Set[int] = set()
        meas_assigned_prob = np.zeros(n_m, dtype=np.float64)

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
                    r_pair_list = [resolved_r_cache[(ti, mj)] for mj, _ in pairs]
                    stats_pair_list = [mode_stats_cache[(ti, mj)] for mj, _ in pairs]
                    tr.imm.update_jpda(
                        z_list=z_list,
                        betas=b_vec,
                        beta_0=b0_eff,
                        mtype=mtype,
                        r_list=r_pair_list,
                        mode_stats_list=stats_pair_list,
                        p_d=self.cfg.p_d,
                        p_g=self.cfg.gate_prob,
                    )

                if float(beta_0[loc_i]) < 0.70:
                    eff_hit_ts = max(tr.last_update_ts_ns, scan_ts_ns)
                    dt_hit_s = max((eff_hit_ts - prev_hit_ts) * 1e-9, 0.05)
                    tr.last_update_ts_ns = eff_hit_ts
                    tr.hit_timestamps_ns.append(tr.last_update_ts_ns)
                    for loc_j, mj in enumerate(comp_m):
                        b = float(betas[loc_i, loc_j])
                        if b > 0.15:
                            tr.attrs.update(valid_meas[mj], assoc_weight=b)
                            if valid_meas[mj].raw_object_id:
                                tr.sensor_object_links.add(
                                    (
                                        valid_meas[mj].team.strip().upper(),
                                        _canonical_id(valid_meas[mj]),
                                        valid_meas[mj].raw_object_id,
                                    )
                                )

                    x_c, _ = tr.imm.combined_state()
                    speed_h = float(np.hypot(x_c[3], x_c[4]))
                    tr.attrs.apply_kinematic_hint(speed_h, float(x_c[2]), tr.imm.mu, dt_s=dt_hit_s)

        if smoothing_enabled:
            for tr in self.tracks:
                x_f, p_f = tr.imm.combined_state()
                tr.history.append(
                    SmoothingCheckpoint(
                        ts_ns=tr.last_predict_ts_ns,
                        x_filt=x_f,
                        P_filt=p_f,
                        transition=tr._pending_transition,
                    )
                )
                tr._pending_transition = None

        # 4. Initiate (or stitch) tracks from unassociated, Stage-2-eligible measurements
        for j, meas in enumerate(valid_meas):
            if meas_assigned_prob[j] < 0.10:
                self._try_initiate(meas, scan_ts_ns)

        # 5. Track lifecycle: M/N confirmation & coast-timeout pruning
        self._maintain_lifecycle(scan_ts_ns)

    def _try_stitch_expired_track(
        self,
        meas: CanonicalMeasurement,
        scan_ts_ns: int,
        x0: np.ndarray,
        p0: np.ndarray,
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
        revived.imm = IMMUKF(x0, p0, cfg=self.cfg.imm)
        revived.last_update_ts_ns = scan_ts_ns
        revived.last_predict_ts_ns = scan_ts_ns
        revived.hit_timestamps_ns.append(scan_ts_ns)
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
            x_f, p_f = revived.imm.combined_state()
            # transition=None prevents backward RTS smoothing from bridging across an unobserved track dropout
            revived.history.append(
                SmoothingCheckpoint(ts_ns=scan_ts_ns, x_filt=x_f, P_filt=p_f, transition=None)
            )
            revived._pending_transition = None
            revived._stitch_gap_break = False

        return revived

    def _try_initiate(self, meas: CanonicalMeasurement, scan_ts_ns: int) -> None:
        if not meas.can_initiate:
            return

        r_init = self._resolve_r(meas)
        r_diag = np.diag(r_init)
        pos_init: Optional[np.ndarray] = None
        vel_init = np.zeros(3, dtype=np.float64)
        p_pos = np.array([25.0**2, 25.0**2, 35.0**2], dtype=np.float64)
        p_vel = np.array([15.0**2, 15.0**2, 6.0**2], dtype=np.float64)
        corroborating_prev: Optional[CanonicalMeasurement] = None

        mt = meas.meas_type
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
            pos_init = np.array([meas.z[0], meas.z[1], base_u + 40.0], dtype=np.float64)
            p_pos = np.array([max(r_diag[0] * 1.5, 25.0**2), max(r_diag[1] * 1.5, 25.0**2), 80.0**2])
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
            du_guess = 40.0
            if self._use_2d_ground_range(meas):
                r_h = r
            else:
                r_h = float(np.sqrt(max(r * r - du_guess * du_guess, (0.5 * r) ** 2)))
            pos_init = meas.sensor_neu + np.array([r_h * np.cos(az), r_h * np.sin(az), du_guess])
            horiz_var = max(r_diag[0] * 1.5, (r_h * np.sqrt(r_diag[1])) ** 2, 25.0**2)
            p_pos = np.array([horiz_var, horiz_var, 80.0**2], dtype=np.float64)
        elif mt == MeasurementType.BEARING_1D:
            cutoff = scan_ts_ns - int(self.cfg.bearing_triang_window_s * 1e9)
            self._bearing_buffer = [b for b in self._bearing_buffer if b.timestamp_ns >= cutoff]
            cur_sensor_key = (meas.team.strip().upper(), _canonical_id(meas))
            matched_buf_idx = -1
            for buf_idx in range(len(self._bearing_buffer) - 1, -1, -1):
                prev = self._bearing_buffer[buf_idx]
                if (prev.team.strip().upper(), _canonical_id(prev)) == cur_sensor_key:
                    continue
                tri = _triangulate_bearings(
                    prev.sensor_neu,
                    float(prev.z[0]),
                    meas.sensor_neu,
                    float(meas.z[0]),
                    min_angle_deg=self.cfg.bearing_triang_min_angle_deg,
                    max_range_m=self.cfg.bearing_triang_max_range_m,
                    min_baseline_m=self.cfg.bearing_triang_min_baseline_m,
                )
                if tri is not None:
                    pos_init = tri
                    p_pos = np.array([60.0**2, 60.0**2, 100.0**2], dtype=np.float64)
                    corroborating_prev = prev
                    matched_buf_idx = buf_idx
                    break
            if matched_buf_idx >= 0:
                # Consume matched bearing ray rather than retaining it to spawn ghost intersections
                self._bearing_buffer.pop(matched_buf_idx)
            else:
                self._bearing_buffer.append(meas)

        if pos_init is None or not np.all(np.isfinite(pos_init)):
            return

        x0 = np.concatenate([pos_init, vel_init, [0.0]])
        p0 = np.diag(np.concatenate([p_pos, p_vel, [0.35**2]]))

        # Check if this initiates a recovery of a recently coasted-out confirmed track (UUID stitching)
        stitched = self._try_stitch_expired_track(meas, scan_ts_ns, x0, p0, corroborating_meas=corroborating_prev)
        if stitched is not None:
            self.tracks.append(stitched)
            return

        attrs = AttributeFusionState()
        attrs.update(meas, assoc_weight=1.0)
        if corroborating_prev is not None:
            attrs.update(corroborating_prev, assoc_weight=1.0)

        auto_confirm = bool(_is_primary_cyber_or_utm(meas) and meas.clutter_prior < 0.35)
        hit_ts_init = (
            [corroborating_prev.timestamp_ns, scan_ts_ns]
            if corroborating_prev is not None
            else [scan_ts_ns]
        )

        tr = Track(
            internal_id=self._next_internal_id,
            track_uuid=str(uuid.uuid4()),
            imm=IMMUKF(x0, p0, cfg=self.cfg.imm),
            attrs=attrs,
            created_ts_ns=scan_ts_ns,
            last_update_ts_ns=scan_ts_ns,
            last_predict_ts_ns=scan_ts_ns,
            confirmed=auto_confirm,
            confirmed_ts_ns=scan_ts_ns if auto_confirm else None,
            hit_timestamps_ns=hit_ts_init,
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
            x_f, p_f = tr.imm.combined_state()
            tr.history.append(
                SmoothingCheckpoint(ts_ns=scan_ts_ns, x_filt=x_f, P_filt=p_f, transition=None)
            )

        self._next_internal_id += 1
        self.tracks.append(tr)

    def _maintain_lifecycle(self, now_ts_ns: int) -> None:
        win_ns = int(self.cfg.confirm_window_s * 1e9)
        kept: List[Track] = []
        for tr in self.tracks:
            if not tr.confirmed:
                recent = [t for t in tr.hit_timestamps_ns if now_ts_ns - t <= win_ns]
                if len(recent) >= self.cfg.confirm_hits:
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
        self.tracks = kept

    # -------------------------------------------------------------------------
    # Causal 100 ms Grid Sampling (smoothing_mode == "none")
    # -------------------------------------------------------------------------
    def sample_active_tracks(self, grid_ts_ns: int) -> List[SampledTrackState]:
        """
        Non-destructively predict every confirmed, non-clutter active track to exact
        100 ms grid timestamp `grid_ts_ns` for causal submission export.
        """
        sampled: List[SampledTrackState] = []
        for tr in self.tracks:
            if not tr.confirmed:
                continue
            coast_s = (grid_ts_ns - tr.last_update_ts_ns) * 1e-9
            if coast_s < -0.25 or coast_s > self.cfg.max_coast_s:
                continue

            dt = max((grid_ts_ns - tr.last_predict_ts_ns) * 1e-9, 0.0)
            x_g, p_g = tr.imm.predict_only(dt)
            cov_pos = p_g[0:3, 0:3]
            if float(np.trace(cov_pos)) > self.cfg.max_export_cov_trace_m2:
                continue

            snap = tr.attrs.snapshot()
            if snap.clutter_prob >= self.cfg.clutter_suppress_threshold:
                continue

            sampled.append(
                SampledTrackState(
                    track_uuid=tr.track_uuid,
                    pos_neu=x_g[0:3].copy(),
                    cov_pos_neu=cov_pos.copy(),
                    attrs=snap,
                )
            )
        return sampled

    # -------------------------------------------------------------------------
    # Fixed-Lag & Full-Batch IMM-URTS Smoothing (smoothing_mode != "none")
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
        latest_attrs = tr.attrs.snapshot()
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
            x_f, p_f = tr.imm.combined_state()

            coast_s = (grid_ts_ns - tr.last_update_ts_ns) * 1e-9
            snap = tr.attrs.snapshot()
            # Evaluate temporal coasting window here; covariance trace & clutter_prob checks
            # are evaluated against the URTS-smoothed state/attributes at emission time.
            coast_valid = bool(-0.25 <= coast_s <= self.cfg.max_coast_s)
            tr.history.append(
                SmoothingCheckpoint(
                    ts_ns=tr.last_predict_ts_ns,
                    x_filt=x_f,
                    P_filt=p_f,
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
) -> List[Tuple[int, List[CanonicalMeasurement]]]:
    """
    Group a time-sorted stream into single-modality per-sensor scans keyed by
    (team_upper, canonical_sensor_id, meas_type, is_quarantined) within `scan_window_ns`,
    splitting sequential burst reports that share the same raw_object_id and preserving
    explicit state == 'lost' track-drop cues when present.
    """
    active_buckets: Dict[Tuple[str, str, MeasurementType, bool], List[CanonicalMeasurement]] = {}
    bucket_obj_ids: Dict[Tuple[str, str, MeasurementType, bool], Set[str]] = defaultdict(set)
    emitted: List[Tuple[int, List[CanonicalMeasurement]]] = []

    for m in measurements:
        if m.state and m.state.strip().lower() == "lost":
            if m.raw_object_id:
                emitted.append((m.timestamp_ns, [m]))
            continue
        if m.meas_type == MeasurementType.METADATA_ONLY or m.z.size == 0:
            continue

        key = (m.team.strip().upper(), _canonical_id(m), m.meas_type, m.is_quarantined)
        oid = m.raw_object_id.strip() if m.raw_object_id else ""
        bucket = active_buckets.get(key)

        if bucket and (
            (m.timestamp_ns - bucket[0].timestamp_ns) > scan_window_ns
            or (oid and oid in bucket_obj_ids[key])
        ):
            emitted.append((max(ev.timestamp_ns for ev in bucket), bucket))
            active_buckets[key] = [m]
            bucket_obj_ids[key] = {oid} if oid else set()
        elif bucket:
            bucket.append(m)
            if oid:
                bucket_obj_ids[key].add(oid)
        else:
            active_buckets[key] = [m]
            bucket_obj_ids[key] = {oid} if oid else set()

    for bucket in active_buckets.values():
        emitted.append((max(ev.timestamp_ns for ev in bucket), bucket))

    emitted.sort(key=lambda pair: pair[0])
    return emitted
