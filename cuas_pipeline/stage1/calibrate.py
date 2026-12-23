from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import least_squares

from .geo import wrap_angle_rad
from .ingest import SENSOR_ID_ALIASES
from .models import CanonicalMeasurement, GroundTruthTrack, MeasurementType

# Nominal per-component normalization scales so mixed meter/radian residuals
# are weighted comparably inside soft_l1 loss.
NOMINAL_RESIDUAL_SCALES: Dict[MeasurementType, np.ndarray] = {
    MeasurementType.POS_3D: np.array([10.0, 10.0, 10.0]),
    MeasurementType.POS_3D_VEL_3D: np.array([10.0, 10.0, 10.0]),
    MeasurementType.POS_3D_VEL_2D: np.array([10.0, 10.0, 10.0]),
    MeasurementType.POS_2D: np.array([15.0, 15.0]),
    MeasurementType.SPHERICAL_3D: np.array([15.0, np.deg2rad(1.5), np.deg2rad(1.5)]),
    MeasurementType.POLAR_2D: np.array([15.0, np.deg2rad(2.0)]),
    MeasurementType.BEARING_1D: np.array([np.deg2rad(2.5)]),
}

BIAS_DIM_BY_TYPE: Dict[MeasurementType, int] = {
    MeasurementType.POS_3D: 3,
    MeasurementType.POS_3D_VEL_3D: 3,
    MeasurementType.POS_3D_VEL_2D: 3,
    MeasurementType.POS_2D: 2,
    MeasurementType.SPHERICAL_3D: 3,
    MeasurementType.POLAR_2D: 2,
    MeasurementType.BEARING_1D: 1,
}

ANGULAR_INDICES_BY_TYPE: Dict[MeasurementType, Tuple[int, ...]] = {
    MeasurementType.SPHERICAL_3D: (1, 2),
    MeasurementType.POLAR_2D: (1,),
    MeasurementType.BEARING_1D: (0,),
}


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


class _FastGTTrack:
    """Pre-extracted numpy arrays for sub-millisecond vectorized GT interpolation."""

    def __init__(self, track: GroundTruthTrack, t0_ns: int, max_gap_s: float = 2.0) -> None:
        self.drone_name = track.drone_name
        self.team = track.team
        self.t0_ns = t0_ns
        self.max_gap_s = max_gap_s

        df = track.df
        ts_raw = (df["timestamp_ns"].to_numpy(dtype=np.int64) - t0_ns) * 1e-9
        pos_raw = df[["n_m", "e_m", "u_m"]].to_numpy(dtype=np.float64)
        vel_raw = df[["vn_mps", "ve_mps", "vu_mps"]].to_numpy(dtype=np.float64)

        if ts_raw.size > 1:
            order = np.argsort(ts_raw, kind="mergesort")
            ts_sorted = ts_raw[order]
            pos_sorted = pos_raw[order]
            vel_sorted = vel_raw[order]
            # Keep last row among duplicate timestamps so every interval has strictly dt > 0
            keep = np.concatenate([np.diff(ts_sorted) > 0.0, np.array([True], dtype=bool)])
            self.ts_s = ts_sorted[keep]
            self.pos = pos_sorted[keep]
            self.vel = vel_sorted[keep]
        else:
            self.ts_s = ts_raw
            self.pos = pos_raw
            self.vel = vel_raw

    def interp_batch(self, query_ts_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Vectorized linear interpolation at query_ts_s (seconds relative to t0_ns).
        Returns (pos [N,3], vel [N,3], valid_mask [N]).
        """
        n = query_ts_s.size
        pos_out = np.full((n, 3), np.nan, dtype=np.float64)
        vel_out = np.full((n, 3), np.nan, dtype=np.float64)
        if self.ts_s.size < 2 or n == 0:
            return pos_out, vel_out, np.zeros(n, dtype=bool)

        idx = np.searchsorted(self.ts_s, query_ts_s, side="right")
        valid = (query_ts_s >= self.ts_s[0]) & (query_ts_s <= self.ts_s[-1])
        idx_hi = np.clip(idx, 1, self.ts_s.size - 1)
        idx_lo = idx_hi - 1

        dt = self.ts_s[idx_hi] - self.ts_s[idx_lo]
        valid &= (dt > 0.0) & (dt <= self.max_gap_s)

        safe_dt = np.where(dt > 0.0, dt, 1.0)
        alpha = np.where(valid, np.clip((query_ts_s - self.ts_s[idx_lo]) / safe_dt, 0.0, 1.0), 0.0)[:, None]

        pos_interp = (1.0 - alpha) * self.pos[idx_lo] + alpha * self.pos[idx_hi]
        vel_interp = (1.0 - alpha) * self.vel[idx_lo] + alpha * self.vel[idx_hi]
        valid &= np.all(np.isfinite(pos_interp), axis=1)

        pos_out[valid] = pos_interp[valid]
        vel_out[valid] = vel_interp[valid]
        return pos_out, vel_out, valid


def _residual_labels(mtype: MeasurementType) -> List[str]:
    return {
        MeasurementType.POS_3D: ["n_m", "e_m", "u_m"],
        MeasurementType.POS_3D_VEL_3D: ["n_m", "e_m", "u_m", "vn_mps", "ve_mps", "vu_mps"],
        MeasurementType.POS_3D_VEL_2D: ["n_m", "e_m", "u_m", "vn_mps", "ve_mps"],
        MeasurementType.POS_2D: ["n_m", "e_m"],
        MeasurementType.SPHERICAL_3D: ["range_m", "azimuth_rad", "elevation_rad"],
        MeasurementType.POLAR_2D: ["range_m", "azimuth_rad"],
        MeasurementType.BEARING_1D: ["azimuth_rad"],
    }.get(mtype, [])


def _physical_variance_floor(mtype: MeasurementType, col_idx: int, label: str) -> float:
    ang_indices = ANGULAR_INDICES_BY_TYPE.get(mtype, ())
    if col_idx in ang_indices:
        return float(np.deg2rad(0.5) ** 2)
    if "mps" in label:
        return float(0.5 ** 2)
    return float(2.0 ** 2)


def _predict_batch(
    mtype: MeasurementType,
    sensor_neu: np.ndarray,
    gt_pos_neu: np.ndarray,
    use_2d_ground_range: bool = False,
) -> np.ndarray:
    """Vectorized observation model h(x_gt) for the position/range/angle block."""
    if mtype in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D):
        return gt_pos_neu
    if mtype == MeasurementType.POS_2D:
        return gt_pos_neu[:, :2]

    dp = gt_pos_neu - sensor_neu
    r_horiz = np.hypot(dp[:, 0], dp[:, 1])
    r_3d = np.linalg.norm(dp, axis=1)
    az = np.arctan2(dp[:, 1], dp[:, 0])

    if mtype == MeasurementType.SPHERICAL_3D:
        el = np.arctan2(dp[:, 2], np.maximum(r_horiz, 1e-6))
        return np.stack([r_3d, az, el], axis=1)
    if mtype == MeasurementType.POLAR_2D:
        r = r_horiz if use_2d_ground_range else r_3d
        return np.stack([r, az], axis=1)
    if mtype == MeasurementType.BEARING_1D:
        return az[:, None]

    raise ValueError(f"Unsupported measurement type for prediction: {mtype}")


def _compute_residuals_batch(
    mtype: MeasurementType,
    z_pos: np.ndarray,
    h_pred: np.ndarray,
    bias: np.ndarray,
) -> np.ndarray:
    """Compute r = z - h(x) - bias with angular wrapping on bearing/elevation indices."""
    res = z_pos - h_pred - bias[None, :]
    for ang_idx in ANGULAR_INDICES_BY_TYPE.get(mtype, ()):
        res[:, ang_idx] = wrap_angle_rad(res[:, ang_idx])
    return res


def _match_scores_batch(
    mtype: MeasurementType,
    res: np.ndarray,
    sensor_neu: np.ndarray,
    gt_pos_neu: np.ndarray,
) -> np.ndarray:
    """Convert residual vectors to scalar gating distances (meters, or radians for BEARING_1D)."""
    if mtype in (
        MeasurementType.POS_3D,
        MeasurementType.POS_3D_VEL_3D,
        MeasurementType.POS_3D_VEL_2D,
        MeasurementType.POS_2D,
    ):
        return np.linalg.norm(res, axis=1)

    if mtype == MeasurementType.BEARING_1D:
        return np.abs(res[:, 0])

    dp = gt_pos_neu - sensor_neu
    r_horiz = np.hypot(dp[:, 0], dp[:, 1])
    r_3d = np.linalg.norm(dp, axis=1)
    if mtype == MeasurementType.SPHERICAL_3D:
        # Azimuth cross-range arc scales with horizontal range r_horiz = r_3d * cos(el)
        return np.sqrt(res[:, 0] ** 2 + (r_horiz * res[:, 1]) ** 2 + (r_3d * res[:, 2]) ** 2)
    if mtype == MeasurementType.POLAR_2D:
        return np.hypot(res[:, 0], r_horiz * res[:, 1])

    return np.full(res.shape[0], np.inf)


def _estimate_unassociated_bias_mode(
    mtype: MeasurementType,
    ts_s: np.ndarray,
    z_pos: np.ndarray,
    sensor_neu: np.ndarray,
    fast_gts: List[_FastGTTrack],
    dt_s: float,
    use_2d_ground_range: bool = False,
) -> np.ndarray:
    """
    Estimate a coarse static bias vector prior to spatial gating using smoothed 1D histogram modes
    over all active (measurement, GT) candidate differences. Recovers large static offsets
    (e.g., >90 deg azimuth mounting bias or >300 m altitude offset) that would miss zero-bias gates.
    """
    b_dim = z_pos.shape[1]
    out = np.zeros(b_dim, dtype=np.float64)
    q_ts = ts_s + dt_s
    zero_bias = np.zeros(b_dim, dtype=np.float64)

    diffs_list: List[np.ndarray] = []
    for gt in fast_gts:
        gt_pos, _, valid = gt.interp_batch(q_ts)
        if not np.any(valid):
            continue
        v_idx = np.flatnonzero(valid)
        s_valid = np.all(np.isfinite(sensor_neu[v_idx]), axis=1) if mtype not in (
            MeasurementType.POS_3D,
            MeasurementType.POS_3D_VEL_3D,
            MeasurementType.POS_3D_VEL_2D,
            MeasurementType.POS_2D,
        ) else np.ones(v_idx.size, dtype=bool)
        v_idx = v_idx[s_valid]
        if v_idx.size == 0:
            continue
        h_pred = _predict_batch(mtype, sensor_neu[v_idx], gt_pos[v_idx], use_2d_ground_range)
        res = _compute_residuals_batch(mtype, z_pos[v_idx], h_pred, zero_bias)
        diffs_list.append(res)

    if not diffs_list:
        return out

    all_diffs = np.vstack(diffs_list)
    ang_set = set(ANGULAR_INDICES_BY_TYPE.get(mtype, ()))
    scales = NOMINAL_RESIDUAL_SCALES[mtype]
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)

    for j in range(b_dim):
        vals = all_diffs[:, j]
        vals = vals[np.isfinite(vals)]
        if vals.size < 5:
            continue
        if j in ang_set:
            edges = np.linspace(-np.pi, np.pi, 73)
            counts, _ = np.histogram(vals, bins=edges)
            padded = np.concatenate([[counts[-1]], counts, [counts[0]]])
            smooth = np.convolve(padded, kernel, mode="valid")
            peak_bin = int(np.argmax(smooth))
            center = 0.5 * (edges[peak_bin] + edges[peak_bin + 1])
            inliers = wrap_angle_rad(vals - center)
            sel = np.abs(inliers) <= np.deg2rad(12.0)
            out[j] = float(wrap_angle_rad(center + (np.median(inliers[sel]) if np.any(sel) else 0.0)))
        else:
            vals_clip = vals[np.abs(vals) <= 2000.0]
            if vals_clip.size < 5:
                continue
            bw = max(float(scales[j]) * 2.0, 5.0)
            lo, hi = float(np.min(vals_clip)) - bw, float(np.max(vals_clip)) + bw
            n_bins = int(np.clip(np.ceil((hi - lo) / bw), 5, 400))
            edges = np.linspace(lo, hi, n_bins + 1)
            counts, _ = np.histogram(vals_clip, bins=edges)
            smooth = np.convolve(counts, kernel, mode="same")
            peak_bin = int(np.argmax(smooth))
            center = 0.5 * (edges[peak_bin] + edges[peak_bin + 1])
            sel = np.abs(vals_clip - center) <= 1.5 * bw
            out[j] = float(np.median(vals_clip[sel])) if np.any(sel) else float(center)

    return out


def _associate_batch(
    mtype: MeasurementType,
    ts_s: np.ndarray,
    z_pos: np.ndarray,
    sensor_neu: np.ndarray,
    fast_gts: List[_FastGTTrack],
    dt_s: float,
    bias: np.ndarray,
    gate: float,
    use_2d_ground_range: bool = False,
    reject_ambiguous_bearings: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Match each measurement to its nearest active GT track at (ts_s + dt_s).
    Returns (matched_meas_idx, matched_gt_idx, matched_gt_pos, matched_res, in_window_count).
    """
    n = ts_s.size
    q_ts = ts_s + dt_s

    best_score = np.full(n, np.inf, dtype=np.float64)
    second_best_score = np.full(n, np.inf, dtype=np.float64)
    best_gt_idx = np.full(n, -1, dtype=np.int64)
    best_gt_pos = np.full((n, 3), np.nan, dtype=np.float64)
    best_res = np.full((n, z_pos.shape[1]), np.nan, dtype=np.float64)
    any_valid = np.zeros(n, dtype=bool)

    for g_idx, gt in enumerate(fast_gts):
        gt_pos, _, valid = gt.interp_batch(q_ts)
        if not np.any(valid):
            continue
        any_valid |= valid

        v_idx = np.flatnonzero(valid)
        h_pred = _predict_batch(mtype, sensor_neu[v_idx], gt_pos[v_idx], use_2d_ground_range)
        res = _compute_residuals_batch(mtype, z_pos[v_idx], h_pred, bias)
        scores = _match_scores_batch(mtype, res, sensor_neu[v_idx], gt_pos[v_idx])

        prev_best = best_score[v_idx]
        improved = scores < prev_best
        upd = v_idx[improved]
        second_best_score[upd] = prev_best[improved]
        best_score[upd] = scores[improved]
        best_gt_idx[upd] = g_idx
        best_gt_pos[upd] = gt_pos[upd]
        best_res[upd] = res[improved]

        not_imp = ~improved
        upd2 = v_idx[not_imp]
        second_best_score[upd2] = np.minimum(second_best_score[upd2], scores[not_imp])

    matched = (best_gt_idx >= 0) & (best_score <= gate)
    if reject_ambiguous_bearings and mtype == MeasurementType.BEARING_1D:
        # Exclude bearing detections where a second active UAV also falls near the gate
        unambiguous = second_best_score > max(gate * 1.5, best_score + np.deg2rad(5.0))
        if np.sum(matched & unambiguous) >= 10:
            matched &= unambiguous

    m_idx = np.flatnonzero(matched)
    return m_idx, best_gt_idx[m_idx], best_gt_pos[m_idx], best_res[m_idx], int(np.sum(any_valid))


def _circular_median(angles_rad: np.ndarray) -> float:
    """Robust circular center for wrapped angles in (-pi, pi]."""
    if angles_rad.size == 0:
        return 0.0
    mean_ang = float(np.arctan2(np.mean(np.sin(angles_rad)), np.mean(np.cos(angles_rad))))
    shifted = wrap_angle_rad(angles_rad - mean_ang)
    return float(wrap_angle_rad(mean_ang + float(np.median(shifted))))


def _robust_median_bias(mtype: MeasurementType, res: np.ndarray) -> np.ndarray:
    """Component-wise robust center (circular median for angles, median for linear dims)."""
    ang_set = set(ANGULAR_INDICES_BY_TYPE.get(mtype, ()))
    out = np.zeros(res.shape[1], dtype=np.float64)
    for j in range(res.shape[1]):
        vals = res[:, j]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        out[j] = _circular_median(vals) if j in ang_set else float(np.median(vals))
    return out


def _detect_polar_range_convention(
    sensor_neu: np.ndarray,
    gt_pos_neu: np.ndarray,
    measured_range: np.ndarray,
) -> str:
    """Compare slant-range vs ground-range MAD (invariant to constant range bias)."""
    dp = gt_pos_neu - sensor_neu
    err_3d = measured_range - np.linalg.norm(dp, axis=1)
    err_2d = measured_range - np.hypot(dp[:, 0], dp[:, 1])
    mad_3d = float(np.median(np.abs(err_3d - np.median(err_3d))))
    mad_2d = float(np.median(np.abs(err_2d - np.median(err_2d))))
    return "2D_ground_range" if mad_2d < mad_3d else "3D_slant_range"


def _coarse_clock_skew_search(
    mtype: MeasurementType,
    ts_s: np.ndarray,
    z_pos: np.ndarray,
    sensor_neu: np.ndarray,
    fast_gts: List[_FastGTTrack],
    nominal_gate: float,
    coarse_gate: float,
    max_skew_s: float,
    grid_points: int = 41,
    use_2d_ground_range: bool = False,
) -> Tuple[float, np.ndarray]:
    """
    1D coarse scan over dt in [-max_skew_s, +max_skew_s].
    Seeds static bias via histogram-mode estimation before gating so large biases
    (> coarse_gate) do not cause empty associations or truncated gate medians.
    """
    scales = NOMINAL_RESIDUAL_SCALES[mtype]
    zero_bias = np.zeros(z_pos.shape[1], dtype=np.float64)
    ang_indices = ANGULAR_INDICES_BY_TYPE.get(mtype, ())
    grid = np.linspace(-max_skew_s, max_skew_s, grid_points)

    # Seed coarse bias at dt = 0 via unassociated mode estimation
    b_seed = _estimate_unassociated_bias_mode(
        mtype=mtype,
        ts_s=ts_s,
        z_pos=z_pos,
        sensor_neu=sensor_neu,
        fast_gts=fast_gts,
        dt_s=0.0,
        use_2d_ground_range=use_2d_ground_range,
    )

    gate_for_scan = nominal_gate if mtype == MeasurementType.BEARING_1D else coarse_gate
    best_dt = 0.0
    best_bias = b_seed.copy()
    best_obj = np.inf

    for dt_cand in grid:
        m_idx, _, _, centered_res, _ = _associate_batch(
            mtype=mtype,
            ts_s=ts_s,
            z_pos=z_pos,
            sensor_neu=sensor_neu,
            fast_gts=fast_gts,
            dt_s=float(dt_cand),
            bias=b_seed,
            gate=gate_for_scan,
            use_2d_ground_range=use_2d_ground_range,
            reject_ambiguous_bearings=True,
        )
        if m_idx.size < 10:
            continue

        delta_b = _robust_median_bias(mtype, centered_res)
        b_cand = b_seed + delta_b
        for ang_idx in ang_indices:
            b_cand[ang_idx] = wrap_angle_rad(b_cand[ang_idx])

        residual_centered = centered_res - delta_b[None, :]
        for ang_idx in ang_indices:
            residual_centered[:, ang_idx] = wrap_angle_rad(residual_centered[:, ang_idx])

        norm_r = residual_centered / scales[None, :]
        huber_mean = float(np.mean(2.0 * (np.sqrt(1.0 + norm_r ** 2) - 1.0)))
        coverage_penalty = 0.25 * (1.0 - m_idx.size / max(ts_s.size, 1))
        obj = huber_mean + coverage_penalty

        if obj < best_obj:
            best_obj = obj
            best_dt = float(dt_cand)
            best_bias = b_cand

    if not np.isfinite(best_obj):
        return 0.0, zero_bias
    return best_dt, best_bias


def _solve_joint_least_squares(
    mtype: MeasurementType,
    ts_s: np.ndarray,
    z_pos: np.ndarray,
    sensor_neu: np.ndarray,
    matched_gt_idx: np.ndarray,
    fast_gts: List[_FastGTTrack],
    init_dt: float,
    init_bias: np.ndarray,
    max_skew_s: float,
    use_2d_ground_range: bool = False,
) -> Tuple[float, np.ndarray, float, np.ndarray, bool]:
    """
    Jointly optimize [dt, bias...] on frozen matched (measurement, gt_track) pairs
    using robust soft_l1 nonlinear least squares.
    Returns (opt_dt, opt_bias, se_dt, se_bias, converged).
    """
    b_dim = z_pos.shape[1]
    scales = NOMINAL_RESIDUAL_SCALES[mtype]
    ang_set = set(ANGULAR_INDICES_BY_TYPE.get(mtype, ()))

    gt_groups: List[Tuple[int, np.ndarray]] = []
    for g_idx in np.unique(matched_gt_idx):
        gt_groups.append((int(g_idx), np.flatnonzero(matched_gt_idx == g_idx)))

    n_pts = ts_s.size
    x0 = np.concatenate([[init_dt], init_bias])

    lb = np.full(1 + b_dim, -np.inf, dtype=np.float64)
    ub = np.full(1 + b_dim, np.inf, dtype=np.float64)
    lb[0], ub[0] = -max_skew_s, max_skew_s
    for j in range(b_dim):
        if j in ang_set:
            # Allow full (-pi, pi] mounting offsets with generous unwrapped margin around init_bias
            lb[1 + j], ub[1 + j] = init_bias[j] - np.pi, init_bias[j] + np.pi
        else:
            lb[1 + j], ub[1 + j] = -2000.0, 2000.0
    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

    def residual_fn(theta: np.ndarray) -> np.ndarray:
        dt = float(theta[0])
        bias = theta[1:]
        out = np.zeros((n_pts, b_dim), dtype=np.float64)

        for g_idx, loc_idx in gt_groups:
            gt_pos, _, valid = fast_gts[g_idx].interp_batch(ts_s[loc_idx] + dt)
            if not np.any(valid):
                out[loc_idx] = 10.0
                continue
            v_loc = loc_idx[valid]
            h_pred = _predict_batch(mtype, sensor_neu[v_loc], gt_pos[valid], use_2d_ground_range)
            res = _compute_residuals_batch(mtype, z_pos[v_loc], h_pred, bias)
            out[v_loc] = res / scales[None, :]
            if not np.all(valid):
                out[loc_idx[~valid]] = 10.0

        return out.ravel()

    opt = least_squares(
        residual_fn,
        x0=x0,
        bounds=(lb, ub),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=250,
    )

    opt_dt = float(opt.x[0])
    opt_bias = opt.x[1:].copy()
    for j in ang_set:
        opt_bias[j] = float(wrap_angle_rad(opt_bias[j]))

    # Estimate parameter standard errors using per-dimension residual variance weighted J^T W J
    se = np.full(1 + b_dim, np.inf, dtype=np.float64)
    dof = max(opt.fun.size - opt.x.size, 1)
    if opt.jac is not None and opt.fun.size > opt.x.size:
        res_mat = opt.fun.reshape(n_pts, b_dim)
        dof_scale = opt.fun.size / float(dof)
        col_sig2 = np.empty(b_dim, dtype=np.float64)
        for j in range(b_dim):
            mad_j = float(1.4826 * np.median(np.abs(res_mat[:, j] - np.median(res_mat[:, j]))))
            col_sig2[j] = max((mad_j ** 2) * dof_scale, 1e-9)
        inv_var_vec = np.tile(1.0 / col_sig2, n_pts)
        try:
            weighted_jac = opt.jac * np.sqrt(inv_var_vec)[:, None]
            fisher = weighted_jac.T @ weighted_jac
            cov = np.linalg.pinv(fisher, rcond=1e-10)
            diag = np.maximum(np.diag(cov), 0.0)
            se = np.sqrt(diag)
        except np.linalg.LinAlgError:
            pass

    return opt_dt, opt_bias, float(se[0]), se[1:], bool(opt.success)


def _summarize_residual_matrix(mat: np.ndarray, labels: List[str], ang_indices: Tuple[int, ...]) -> Dict[str, Any]:
    ang_set = set(ang_indices)
    out: Dict[str, Any] = {}
    for col_idx, lbl in enumerate(labels[: mat.shape[1]]):
        vals = mat[:, col_idx]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        if col_idx in ang_set:
            med = _circular_median(vals)
            centered = wrap_angle_rad(vals - med)
            mad_sigma = float(1.4826 * np.median(np.abs(centered)))
            zero_mad_sigma = float(1.4826 * np.median(np.abs(wrap_angle_rad(vals))))
            mean_val = float(np.arctan2(np.mean(np.sin(vals)), np.mean(np.cos(vals))))
            std_val = float(np.std(centered, ddof=1)) if vals.size > 1 else 0.0
            rmse_val = float(np.sqrt(np.mean(wrap_angle_rad(vals) ** 2)))
        else:
            med = float(np.median(vals))
            mad_sigma = float(1.4826 * np.median(np.abs(vals - med)))
            zero_mad_sigma = float(1.4826 * np.median(np.abs(vals)))
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            rmse_val = float(np.sqrt(np.mean(vals ** 2)))

        out[lbl] = {
            "mean_bias": round(mean_val, 5),
            "median_bias": round(med, 5),
            "std": round(std_val, 5),
            "mad_sigma": round(mad_sigma, 5),
            "zero_centered_mad_sigma": round(zero_mad_sigma, 5),
            "rmse": round(rmse_val, 5),
            "p95_abs": round(float(np.percentile(np.abs(vals), 95)), 5),
        }
    return out


def _append_velocity_residuals(
    mtype: MeasurementType,
    m_idx: np.ndarray,
    gt_idx: np.ndarray,
    pos_res: np.ndarray,
    ts_s: np.ndarray,
    z_full: np.ndarray,
    fast_gts: List[_FastGTTrack],
    dt_s: float,
) -> np.ndarray:
    if m_idx.size == 0 or mtype not in (MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D):
        return pos_res
    v_dim = 3 if mtype == MeasurementType.POS_3D_VEL_3D else 2
    vel_res = np.full((m_idx.size, v_dim), np.nan, dtype=np.float64)
    for g_idx in np.unique(gt_idx):
        loc = np.flatnonzero(gt_idx == g_idx)
        _, gt_vel, valid = fast_gts[int(g_idx)].interp_batch(ts_s[m_idx[loc]] + dt_s)
        v_loc = loc[valid]
        vel_res[v_loc] = z_full[m_idx[v_loc], 3 : 3 + v_dim] - gt_vel[valid, :v_dim]
    return np.hstack([pos_res, vel_res])


def calibrate_sensors_against_gt(
    measurements: List[CanonicalMeasurement],
    gt_tracks: List[GroundTruthTrack],
    pos_gate_m: float = 150.0,
    bearing_gate_deg: float = 15.0,
    optimize_bias_and_skew: bool = True,
    max_clock_skew_s: float = 3.0,
    min_samples_for_opt: int = 20,
    msl_harmonized: Optional[bool] = None,
    geoid_undulation_m: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, SensorCalibrationParams]]:
    """
    Associate sensor detections to nearest active Dronetag UAV, optionally run a two-pass
    joint clock-skew + sensor-bias optimization, and return:
      (detailed_summary_dict, per_sensor_calibration_params_dict)
    """
    non_empty_gts = [gt for gt in gt_tracks if not gt.df.empty]
    if not non_empty_gts or not measurements:
        return {}, {}

    t0_ns = min(int(gt.df["timestamp_ns"].iloc[0]) for gt in non_empty_gts)
    fast_gts = [_FastGTTrack(gt, t0_ns=t0_ns) for gt in non_empty_gts]

    grouped: Dict[Tuple[str, str, MeasurementType], List[CanonicalMeasurement]] = defaultdict(list)
    for m in measurements:
        if m.meas_type == MeasurementType.METADATA_ONLY:
            continue
        if m.state and m.state.lower() == "lost":
            continue
        if m.is_quarantined:
            continue
        team_norm = m.team.strip().upper()
        canon_id = (m.canonical_sensor_id or SENSOR_ID_ALIASES.get(m.sensor_id.upper(), m.sensor_id.upper())).upper()
        grouped[(team_norm, canon_id, m.meas_type)].append(m)

    bearing_gate_rad = float(np.deg2rad(bearing_gate_deg))
    summary: Dict[str, Any] = {}
    cal_params: Dict[str, SensorCalibrationParams] = {}

    for (team_norm, canon_id, mtype), meas_list in sorted(
        grouped.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2].value)
    ):
        display_team = meas_list[0].team.strip()
        raw_sensor_id = meas_list[0].sensor_id
        key = f"{display_team}_{canon_id}_{mtype.value}"

        b_dim = BIAS_DIM_BY_TYPE[mtype]
        ang_indices = ANGULAR_INDICES_BY_TYPE.get(mtype, ())
        gate = bearing_gate_rad if mtype == MeasurementType.BEARING_1D else pos_gate_m
        coarse_gate = gate * 2.0

        ts_s = np.array([(m.timestamp_ns - t0_ns) * 1e-9 for m in meas_list], dtype=np.float64)
        sensor_neu = np.vstack([m.sensor_neu for m in meas_list])
        z_full = np.vstack([m.z for m in meas_list])
        z_pos = z_full[:, :b_dim]
        zero_bias = np.zeros(b_dim, dtype=np.float64)

        # --- Pre-calibration baseline ---
        pre_m_idx, pre_gt_idx, pre_gt_pos, pre_res, in_win_pre = _associate_batch(
            mtype=mtype,
            ts_s=ts_s,
            z_pos=z_pos,
            sensor_neu=sensor_neu,
            fast_gts=fast_gts,
            dt_s=0.0,
            bias=zero_bias,
            gate=gate,
            use_2d_ground_range=False,
        )

        range_conv: Optional[str] = None
        use_2d_range = False
        if mtype == MeasurementType.POLAR_2D and pre_m_idx.size >= 5:
            range_conv = _detect_polar_range_convention(sensor_neu[pre_m_idx], pre_gt_pos, z_pos[pre_m_idx, 0])
            use_2d_range = range_conv == "2D_ground_range"
            if use_2d_range:
                pre_m_idx, pre_gt_idx, pre_gt_pos, pre_res, in_win_pre = _associate_batch(
                    mtype, ts_s, z_pos, sensor_neu, fast_gts, 0.0, zero_bias, gate, use_2d_ground_range=True
                )

        scales = NOMINAL_RESIDUAL_SCALES[mtype]
        rmse_norm_pre = (
            float(np.sqrt(np.mean((pre_res / scales[None, :]) ** 2))) if pre_m_idx.size > 0 else float("inf")
        )

        # --- Joint clock-skew & sensor-bias optimization ---
        opt_dt = 0.0
        opt_bias = zero_bias.copy()
        se_dt = float("inf")
        se_bias = np.full(b_dim, float("inf"))
        converged = False

        if optimize_bias_and_skew and ts_s.size >= min_samples_for_opt:
            dt0, b0 = _coarse_clock_skew_search(
                mtype=mtype,
                ts_s=ts_s,
                z_pos=z_pos,
                sensor_neu=sensor_neu,
                fast_gts=fast_gts,
                nominal_gate=gate,
                coarse_gate=coarse_gate,
                max_skew_s=max_clock_skew_s,
                use_2d_ground_range=use_2d_range,
            )

            p1_gate = gate if mtype == MeasurementType.BEARING_1D else coarse_gate
            p1_m, p1_gt, p1_gt_pos, _, _ = _associate_batch(
                mtype,
                ts_s,
                z_pos,
                sensor_neu,
                fast_gts,
                dt0,
                b0,
                p1_gate,
                use_2d_ground_range=use_2d_range,
                reject_ambiguous_bearings=True,
            )

            # Re-verify POLAR_2D range convention once coarse alignment unlocks gated matches
            if mtype == MeasurementType.POLAR_2D and p1_m.size >= 5:
                refined_conv = _detect_polar_range_convention(sensor_neu[p1_m], p1_gt_pos, z_pos[p1_m, 0])
                if refined_conv != range_conv:
                    range_conv = refined_conv
                    use_2d_range = range_conv == "2D_ground_range"
                    dt0, b0 = _coarse_clock_skew_search(
                        mtype, ts_s, z_pos, sensor_neu, fast_gts, gate, coarse_gate, max_clock_skew_s,
                        use_2d_ground_range=use_2d_range,
                    )
                    p1_m, p1_gt, _, _, _ = _associate_batch(
                        mtype, ts_s, z_pos, sensor_neu, fast_gts, dt0, b0, p1_gate,
                        use_2d_ground_range=use_2d_range,
                    )

            if p1_m.size >= min_samples_for_opt:
                dt1, b1, se_dt, se_bias, converged = _solve_joint_least_squares(
                    mtype=mtype,
                    ts_s=ts_s[p1_m],
                    z_pos=z_pos[p1_m],
                    sensor_neu=sensor_neu[p1_m],
                    matched_gt_idx=p1_gt,
                    fast_gts=fast_gts,
                    init_dt=dt0,
                    init_bias=b0,
                    max_skew_s=max_clock_skew_s,
                    use_2d_ground_range=use_2d_range,
                )

                p2_m, p2_gt, _, _, _ = _associate_batch(
                    mtype,
                    ts_s,
                    z_pos,
                    sensor_neu,
                    fast_gts,
                    dt1,
                    b1,
                    gate,
                    use_2d_ground_range=use_2d_range,
                    reject_ambiguous_bearings=True,
                )
                if p2_m.size >= min_samples_for_opt:
                    opt_dt, opt_bias, se_dt, se_bias, converged = _solve_joint_least_squares(
                        mtype=mtype,
                        ts_s=ts_s[p2_m],
                        z_pos=z_pos[p2_m],
                        sensor_neu=sensor_neu[p2_m],
                        matched_gt_idx=p2_gt,
                        fast_gts=fast_gts,
                        init_dt=dt1,
                        init_bias=b1,
                        max_skew_s=max_clock_skew_s,
                        use_2d_ground_range=use_2d_range,
                    )
                else:
                    opt_dt, opt_bias = dt1, b1

        # --- Post-optimization evaluation & revert guard ---
        post_m_idx, post_gt_idx, _, post_res_pos, in_win_post = _associate_batch(
            mtype=mtype,
            ts_s=ts_s,
            z_pos=z_pos,
            sensor_neu=sensor_neu,
            fast_gts=fast_gts,
            dt_s=opt_dt,
            bias=opt_bias,
            gate=gate,
            use_2d_ground_range=use_2d_range,
        )

        rmse_norm_post = (
            float(np.sqrt(np.mean((post_res_pos / scales[None, :]) ** 2))) if post_m_idx.size > 0 else float("inf")
        )
        if post_m_idx.size < max(min_samples_for_opt, int(0.8 * pre_m_idx.size)) or (
            np.isfinite(rmse_norm_pre) and rmse_norm_post > rmse_norm_pre * 1.02
        ):
            opt_dt = 0.0
            opt_bias = zero_bias.copy()
            converged = False
            post_m_idx, post_gt_idx, post_res_pos, in_win_post = pre_m_idx, pre_gt_idx, pre_res, in_win_pre
            rmse_norm_post = rmse_norm_pre

        # Statistical significance gating (|param| > 2.5 * SE and above physical deadband)
        apply_clock = bool(converged and np.isfinite(se_dt) and abs(opt_dt) > max(2.5 * se_dt, 0.03))
        apply_bias: List[bool] = []
        for j in range(b_dim):
            deadband = np.deg2rad(0.25) if j in ang_indices else 1.5
            sig = bool(converged and np.isfinite(se_bias[j]) and abs(opt_bias[j]) > max(2.5 * se_bias[j], deadband))
            apply_bias.append(sig)

        # Evaluate residuals at the ACTUALLY APPLIED offsets (eff_dt, eff_bias) so recommended_R_diag
        # properly accounts for any unsubtracted bias rather than under-estimating noise.
        eff_dt = opt_dt if apply_clock else 0.0
        eff_bias = np.array([opt_bias[j] if apply_bias[j] else 0.0 for j in range(b_dim)], dtype=np.float64)
        eff_m_idx, eff_gt_idx, _, eff_res_pos, in_win_eff = _associate_batch(
            mtype=mtype,
            ts_s=ts_s,
            z_pos=z_pos,
            sensor_neu=sensor_neu,
            fast_gts=fast_gts,
            dt_s=eff_dt,
            bias=eff_bias,
            gate=gate,
            use_2d_ground_range=use_2d_range,
        )

        full_labels = _residual_labels(mtype)
        post_res_full = _append_velocity_residuals(
            mtype, post_m_idx, post_gt_idx, post_res_pos, ts_s, z_full, fast_gts, opt_dt
        )
        eff_res_full = _append_velocity_residuals(
            mtype, eff_m_idx, eff_gt_idx, eff_res_pos, ts_s, z_full, fast_gts, eff_dt
        )

        matched_drones: Dict[str, int] = defaultdict(int)
        for g_idx in eff_gt_idx:
            matched_drones[fast_gts[int(g_idx)].drone_name] += 1

        pre_stats = _summarize_residual_matrix(pre_res, full_labels[:b_dim], ang_indices) if pre_m_idx.size else {}
        post_stats = _summarize_residual_matrix(post_res_full, full_labels, ang_indices) if post_m_idx.size else {}
        eff_stats = _summarize_residual_matrix(eff_res_full, full_labels, ang_indices) if eff_m_idx.size else {}

        # Build recommended diagonal R from zero-centered MAD sigma under effective applied calibration
        rec_r_diag: List[float] = []
        for j, lbl in enumerate(full_labels):
            floor = _physical_variance_floor(mtype, j, lbl)
            zero_mad_sig = eff_stats.get(lbl, {}).get("zero_centered_mad_sigma")
            var = max((zero_mad_sig ** 2) if zero_mad_sig is not None else floor, floor)
            rec_r_diag.append(round(float(var), 6))

        rmse_norm_eff = (
            float(np.sqrt(np.mean((eff_res_pos / scales[None, :]) ** 2))) if eff_m_idx.size > 0 else rmse_norm_post
        )

        params = SensorCalibrationParams(
            sensor_key=key,
            team=display_team,
            sensor_id=raw_sensor_id,
            meas_type=mtype.value,
            clock_offset_s=round(opt_dt, 5),
            clock_offset_se_s=round(se_dt, 5) if np.isfinite(se_dt) else -1.0,
            bias=[round(float(v), 5) for v in opt_bias],
            bias_se=[round(float(v), 5) if np.isfinite(v) else -1.0 for v in se_bias],
            bias_labels=full_labels[:b_dim],
            range_convention=range_conv,
            recommended_R_diag=rec_r_diag,
            apply_clock_offset=apply_clock,
            apply_bias=apply_bias,
            matched_events_pre=int(pre_m_idx.size),
            matched_events_post=int(eff_m_idx.size),
            rmse_norm_pre=round(rmse_norm_pre, 5) if np.isfinite(rmse_norm_pre) else -1.0,
            rmse_norm_post=round(rmse_norm_eff, 5) if np.isfinite(rmse_norm_eff) else -1.0,
            converged=converged,
            canonical_sensor_id=canon_id,
            msl_harmonized=msl_harmonized,
            geoid_undulation_m=geoid_undulation_m,
        )
        cal_params[key] = params

        summary[key] = {
            "total_events": len(meas_list),
            "in_gt_window_events": in_win_eff,
            "matched_events_pre": int(pre_m_idx.size),
            "matched_events_post": int(eff_m_idx.size),
            "match_rate_post": round(eff_m_idx.size / in_win_eff, 4) if in_win_eff > 0 else 0.0,
            "matched_drones": dict(matched_drones),
            "range_convention_hint": range_conv,
            "optimization": asdict(params),
            "pre_calibration_stats": pre_stats,
            "post_optimization_stats": post_stats,
            "effective_applied_stats": eff_stats,
        }

    return summary, cal_params


def _build_calibration_lookup(
    cal_params: Dict[str, SensorCalibrationParams],
) -> Tuple[Dict[Tuple[str, str, str], SensorCalibrationParams], Dict[Tuple[str, str], List[SensorCalibrationParams]]]:
    exact_map: Dict[Tuple[str, str, str], SensorCalibrationParams] = {}
    by_sensor_only: Dict[Tuple[str, str], List[SensorCalibrationParams]] = defaultdict(list)

    for p in cal_params.values():
        team_u = p.team.strip().upper()
        raw_u = p.sensor_id.strip().upper()
        canon_u = (p.canonical_sensor_id or SENSOR_ID_ALIASES.get(raw_u, raw_u)).strip().upper()
        mt = p.meas_type

        exact_map[(team_u, canon_u, mt)] = p
        exact_map[(team_u, raw_u, mt)] = p
        by_sensor_only[(canon_u, mt)].append(p)
        if raw_u != canon_u:
            by_sensor_only[(raw_u, mt)].append(p)

    return exact_map, by_sensor_only


def _resolve_sensor_cal(
    m: CanonicalMeasurement,
    exact_map: Dict[Tuple[str, str, str], SensorCalibrationParams],
    by_sensor_only: Dict[Tuple[str, str], List[SensorCalibrationParams]],
) -> Optional[SensorCalibrationParams]:
    team_u = m.team.strip().upper()
    raw_u = m.sensor_id.strip().upper()
    canon_u = (m.canonical_sensor_id or SENSOR_ID_ALIASES.get(raw_u, raw_u)).strip().upper()
    mt = m.meas_type.value

    p = exact_map.get((team_u, canon_u, mt)) or exact_map.get((team_u, raw_u, mt))
    if p is not None:
        return p

    # Cross-team fallback only when a unique sensor+modality entry exists in cal_params
    cands = by_sensor_only.get((canon_u, mt), [])
    if len(cands) == 1:
        return cands[0]
    return None


def apply_calibration_to_measurements(
    measurements: List[CanonicalMeasurement],
    cal_params: Dict[str, SensorCalibrationParams],
    only_significant: bool = True,
    fill_missing_R: bool = True,
    reported_r_floor_ratio: float = 0.25,
) -> List[CanonicalMeasurement]:
    """
    Apply learned clock offsets (t_corr = t_raw + dt) and spatial/angular biases
    (z_corr = z_raw - b) to a measurement stream in-place once (guarded by calibration_applied),
    merge partial reported_stds with calibrated recommended_R_diag + minimum floors,
    and re-sort by corrected timestamp.
    """
    if not cal_params:
        return measurements

    exact_map, by_sensor_only = _build_calibration_lookup(cal_params)

    for m in measurements:
        if m.calibration_applied or m.z.size == 0:
            continue

        p = _resolve_sensor_cal(m, exact_map, by_sensor_only)
        if p is None:
            continue

        if p.apply_clock_offset or (not only_significant and p.converged):
            m.timestamp_ns += int(round(p.clock_offset_s * 1e9))

        b_dim = len(p.bias)
        ang_set = set(ANGULAR_INDICES_BY_TYPE.get(m.meas_type, ()))
        for j in range(min(b_dim, m.z.size)):
            if p.apply_bias[j] or (not only_significant and p.converged):
                m.z[j] -= p.bias[j]
                if j in ang_set:
                    m.z[j] = float(wrap_angle_rad(m.z[j]))

        if fill_missing_R and len(p.recommended_R_diag) == m.z.size:
            rec_var = np.asarray(p.recommended_R_diag, dtype=np.float64)
            labels = _residual_labels(m.meas_type)
            phys_floors = np.array(
                [_physical_variance_floor(m.meas_type, j, labels[j]) for j in range(m.z.size)],
                dtype=np.float64,
            )
            r_min = np.maximum(phys_floors, reported_r_floor_ratio * rec_var)

            if m.R is not None and m.R.shape == (m.z.size, m.z.size):
                m.R = m.R.copy()
                diag_idx = np.arange(m.z.size)
                m.R[diag_idx, diag_idx] = np.maximum(m.R[diag_idx, diag_idx], r_min)
            elif m.reported_stds is not None and m.reported_stds.size == m.z.size:
                has_rep = np.isfinite(m.reported_stds) & (m.reported_stds > 0.0)
                merged_var = np.where(has_rep, np.maximum(m.reported_stds ** 2, r_min), rec_var)
                m.R = np.diag(merged_var)
            else:
                m.R = np.diag(np.maximum(rec_var, phys_floors))

        m.calibration_applied = True

    measurements.sort(key=lambda m: m.timestamp_ns)
    return measurements
