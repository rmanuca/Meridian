from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields, replace
import inspect
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast
import warnings
import numpy as np
from scipy.optimize import least_squares

from .geo import LocalNEUFrame, wrap_angle_rad
from .ingest import SENSOR_ID_ALIASES, UNTRUSTED_VELOCITY_SENSOR_IDS
from .models import (
    CanonicalMeasurement,
    GroundTruthTrack,
    IngestedEpisode,
    MeasurementType,
    TrainedModelArtifact,
)

EpisodeKey = Tuple[Optional[int], Optional[int]]

DEFAULT_CONF_THRESHOLD_GRID: Tuple[float, ...] = tuple(
    round(0.05 * i, 2) for i in range(1, 20)
)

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

AMBIGUOUS_BEARING_CROSSING_RAD: float = float(np.deg2rad(20.0))


def _is_reported_velocity_trusted(meas: CanonicalMeasurement) -> bool:
    """
    Check whether a measurement's reported Doppler/ENU velocity vector is trustworthy.
    Prefers stage2.preprocess.trust_reported_velocity when available, falling back to
    CanonicalMeasurement.metadata['trust_reported_velocity'] and UNTRUSTED_VELOCITY_SENSOR_IDS.
    """
    try:
        from stage2.preprocess import trust_reported_velocity as _stage2_trust_vel

        return bool(_stage2_trust_vel(meas))
    except Exception:
        pass

    meta = getattr(meas, "metadata", None)
    if isinstance(meta, dict) and "trust_reported_velocity" in meta:
        return bool(meta["trust_reported_velocity"])

    canon_id = (
        meas.canonical_sensor_id
        or SENSOR_ID_ALIASES.get(meas.sensor_id.strip().upper(), meas.sensor_id.strip().upper())
    ).upper()
    return canon_id not in UNTRUSTED_VELOCITY_SENSOR_IDS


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
        if isinstance(data, SensorCalibrationParams) or (
            hasattr(data, "__dataclass_fields__") and hasattr(data, "sensor_key")
        ):
            return data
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
        self.scenario_id = track.scenario_id
        self.iteration_id = track.iteration_id
        self.episode_key: EpisodeKey = (track.scenario_id, track.iteration_id)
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


@dataclass(frozen=True)
class _EpisodeSlice:
    episode_key: EpisodeKey
    global_idx: np.ndarray
    ts_s: np.ndarray
    z_pos: np.ndarray
    sensor_neu: np.ndarray
    fast_gts: List[_FastGTTrack]
    gt_offset: int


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
        return np.sqrt(res[:, 0] ** 2 + (r_horiz * res[:, 1]) ** 2 + (r_3d * res[:, 2]) ** 2)
    if mtype == MeasurementType.POLAR_2D:
        return np.hypot(res[:, 0], r_horiz * res[:, 1])

    return np.full(res.shape[0], np.inf)


def _collect_unassociated_diffs(
    mtype: MeasurementType,
    ts_s: np.ndarray,
    z_pos: np.ndarray,
    sensor_neu: np.ndarray,
    fast_gts: List[_FastGTTrack],
    dt_s: float,
    use_2d_ground_range: bool = False,
) -> List[np.ndarray]:
    """
    Collect candidate differences z_k - h(x_gt(t_tilde_k - dt_s)) across active GT tracks.
    For SPHERICAL_3D and POLAR_2D in multi-UAV episodes, pre-filters candidate pairs by
    range compatibility (|dr| <= 200 m) when available so unrelated drones at other ranges
    do not corrupt mounting azimuth/elevation histogram modes.
    """
    b_dim = z_pos.shape[1]
    q_ts = ts_s - dt_s
    zero_bias = np.zeros(b_dim, dtype=np.float64)
    is_cartesian = mtype in (
        MeasurementType.POS_3D,
        MeasurementType.POS_3D_VEL_3D,
        MeasurementType.POS_3D_VEL_2D,
        MeasurementType.POS_2D,
    )
    has_range_col = mtype in (MeasurementType.SPHERICAL_3D, MeasurementType.POLAR_2D)

    raw_diffs_list: List[np.ndarray] = []
    range_gated_list: List[np.ndarray] = []

    for gt in fast_gts:
        gt_pos, _, valid = gt.interp_batch(q_ts)
        if not np.any(valid):
            continue
        v_idx = np.flatnonzero(valid)
        s_valid = (
            np.ones(v_idx.size, dtype=bool)
            if is_cartesian
            else np.all(np.isfinite(sensor_neu[v_idx]), axis=1)
        )
        v_idx = v_idx[s_valid]
        if v_idx.size == 0:
            continue
        h_pred = _predict_batch(mtype, sensor_neu[v_idx], gt_pos[v_idx], use_2d_ground_range)
        res = _compute_residuals_batch(mtype, z_pos[v_idx], h_pred, zero_bias)
        raw_diffs_list.append(res)
        if has_range_col and len(fast_gts) > 1:
            r_ok = np.abs(res[:, 0]) <= 200.0
            if np.any(r_ok):
                range_gated_list.append(res[r_ok])

    if range_gated_list and sum(arr.shape[0] for arr in range_gated_list) >= 5:
        return range_gated_list
    return raw_diffs_list


def _histogram_mode_from_diffs(mtype: MeasurementType, b_dim: int, diffs_list: List[np.ndarray]) -> np.ndarray:
    out = np.zeros(b_dim, dtype=np.float64)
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


def _estimate_unassociated_bias_mode(
    mtype: MeasurementType,
    ts_s: np.ndarray,
    z_pos: np.ndarray,
    sensor_neu: np.ndarray,
    fast_gts: List[_FastGTTrack],
    dt_s: float,
    use_2d_ground_range: bool = False,
) -> np.ndarray:
    diffs = _collect_unassociated_diffs(
        mtype=mtype,
        ts_s=ts_s,
        z_pos=z_pos,
        sensor_neu=sensor_neu,
        fast_gts=fast_gts,
        dt_s=dt_s,
        use_2d_ground_range=use_2d_ground_range,
    )
    return _histogram_mode_from_diffs(mtype, z_pos.shape[1], diffs)


def _estimate_unassociated_bias_mode_slices(
    mtype: MeasurementType,
    slices: List[_EpisodeSlice],
    b_dim: int,
    dt_s: float,
    use_2d_ground_range: bool = False,
) -> np.ndarray:
    diffs: List[np.ndarray] = []
    for sl in slices:
        diffs.extend(
            _collect_unassociated_diffs(
                mtype=mtype,
                ts_s=sl.ts_s,
                z_pos=sl.z_pos,
                sensor_neu=sl.sensor_neu,
                fast_gts=sl.fast_gts,
                dt_s=dt_s,
                use_2d_ground_range=use_2d_ground_range,
            )
        )
    return _histogram_mode_from_diffs(mtype, b_dim, diffs)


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
    Match each measurement stamped at ts_s to its nearest active GT track at true time (ts_s - dt_s),
    rejecting ambiguous multi-UAV crossings across both bearing and positional modalities without
    evaluating inf - inf on unmatched detections.
    Returns (matched_meas_idx, matched_gt_idx, matched_gt_pos, matched_res, in_window_count).
    """
    n = ts_s.size
    q_ts = ts_s - dt_s

    best_score = np.full(n, np.inf, dtype=np.float64)
    second_best_score = np.full(n, np.inf, dtype=np.float64)
    best_gt_idx = np.full(n, -1, dtype=np.int64)
    best_gt_pos = np.full((n, 3), np.nan, dtype=np.float64)
    best_res = np.full((n, z_pos.shape[1]), np.nan, dtype=np.float64)
    any_valid = np.zeros(n, dtype=bool)

    is_cartesian = mtype in (
        MeasurementType.POS_3D,
        MeasurementType.POS_3D_VEL_3D,
        MeasurementType.POS_3D_VEL_2D,
        MeasurementType.POS_2D,
    )
    z_finite_mask = np.all(np.isfinite(z_pos), axis=1)
    s_finite_mask = (
        np.ones(n, dtype=bool)
        if is_cartesian
        else np.all(np.isfinite(sensor_neu), axis=1)
    )
    meas_ok_mask = z_finite_mask & s_finite_mask

    for g_idx, gt in enumerate(fast_gts):
        gt_pos, _, valid = gt.interp_batch(q_ts)
        if not np.any(valid):
            continue
        any_valid |= valid

        eff_valid = valid & meas_ok_mask
        if not np.any(eff_valid):
            continue

        v_idx = np.flatnonzero(eff_valid)
        h_pred = _predict_batch(mtype, sensor_neu[v_idx], gt_pos[v_idx], use_2d_ground_range)
        res = _compute_residuals_batch(mtype, z_pos[v_idx], h_pred, bias)
        scores = _match_scores_batch(mtype, res, sensor_neu[v_idx], gt_pos[v_idx])

        fin_scores = np.isfinite(scores)
        if not np.any(fin_scores):
            continue
        if not np.all(fin_scores):
            v_idx = v_idx[fin_scores]
            res = res[fin_scores]
            scores = scores[fin_scores]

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

    matched = (best_gt_idx >= 0) & np.isfinite(best_score) & (best_score <= gate)
    if reject_ambiguous_bearings and np.any(matched):
        cand_idx = np.flatnonzero(matched)
        sb = second_best_score[cand_idx]
        if mtype == MeasurementType.BEARING_1D:
            matched[cand_idx] = (~np.isnan(sb)) & (sb > AMBIGUOUS_BEARING_CROSSING_RAD)
        elif len(fast_gts) > 1:
            bs = best_score[cand_idx]
            keep = np.isinf(sb)
            fin_sb = np.isfinite(sb)
            if np.any(fin_sb):
                keep[fin_sb] = (sb[fin_sb] - bs[fin_sb]) > np.maximum(25.0, 0.35 * bs[fin_sb])
            matched[cand_idx] = keep

    m_idx = np.flatnonzero(matched)
    return m_idx, best_gt_idx[m_idx], best_gt_pos[m_idx], best_res[m_idx], int(np.sum(any_valid))


def _subsample_slices(
    slices: List[_EpisodeSlice],
    max_total: int = 1600,
) -> Tuple[List[_EpisodeSlice], int]:
    """Deterministically stride dense sensor slices for fast coarse clock-skew scanning."""
    tot = sum(sl.ts_s.size for sl in slices)
    if tot <= max_total:
        return slices, tot
    stride = max(int(math.ceil(tot / float(max_total))), 1)
    sub: List[_EpisodeSlice] = []
    sub_tot = 0
    for sl in slices:
        sel = np.arange(0, sl.ts_s.size, stride, dtype=np.int64)
        sub.append(
            _EpisodeSlice(
                episode_key=sl.episode_key,
                global_idx=sl.global_idx[sel],
                ts_s=sl.ts_s[sel],
                z_pos=sl.z_pos[sel],
                sensor_neu=sl.sensor_neu[sel],
                fast_gts=sl.fast_gts,
                gt_offset=sl.gt_offset,
            )
        )
        sub_tot += int(sel.size)
    return sub, max(sub_tot, 1)


def _associate_slices(
    mtype: MeasurementType,
    slices: List[_EpisodeSlice],
    b_dim: int,
    dt_s: float,
    bias: np.ndarray,
    gate: float,
    use_2d_ground_range: bool = False,
    reject_ambiguous_bearings: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Episode-isolated association mapping matched indices back to pooled channel arrays."""
    m_idx_parts: List[np.ndarray] = []
    gt_idx_parts: List[np.ndarray] = []
    gt_pos_parts: List[np.ndarray] = []
    res_parts: List[np.ndarray] = []
    in_win_total = 0

    for sl in slices:
        loc_m, loc_gt, loc_pos, loc_res, loc_in_win = _associate_batch(
            mtype=mtype,
            ts_s=sl.ts_s,
            z_pos=sl.z_pos,
            sensor_neu=sl.sensor_neu,
            fast_gts=sl.fast_gts,
            dt_s=dt_s,
            bias=bias,
            gate=gate,
            use_2d_ground_range=use_2d_ground_range,
            reject_ambiguous_bearings=reject_ambiguous_bearings,
        )
        in_win_total += loc_in_win
        if loc_m.size > 0:
            m_idx_parts.append(sl.global_idx[loc_m])
            gt_idx_parts.append(loc_gt + sl.gt_offset)
            gt_pos_parts.append(loc_pos)
            res_parts.append(loc_res)

    if not m_idx_parts:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, b_dim), dtype=np.float64),
            in_win_total,
        )

    return (
        np.concatenate(m_idx_parts),
        np.concatenate(gt_idx_parts),
        np.vstack(gt_pos_parts),
        np.vstack(res_parts),
        in_win_total,
    )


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


def _coarse_clock_skew_search_with_obj(
    mtype: MeasurementType,
    slices: List[_EpisodeSlice],
    total_events: int,
    b_dim: int,
    nominal_gate: float,
    coarse_gate: float,
    max_skew_s: float,
    grid_points: int = 41,
    use_2d_ground_range: bool = False,
) -> Tuple[float, np.ndarray, float]:
    """
    3-tier coarse-to-fine 1D scan over dt in [-max_skew_s, +max_skew_s] (supporting +-30 s skews)
    across subsampled episode-isolated slices, evaluating both histogram-mode and zero-bias seeds.
    """
    scales = NOMINAL_RESIDUAL_SCALES[mtype]
    zero_bias = np.zeros(b_dim, dtype=np.float64)
    ang_indices = ANGULAR_INDICES_BY_TYPE.get(mtype, ())
    sub_slices, sub_total = _subsample_slices(slices, max_total=1600)

    b_hist = _estimate_unassociated_bias_mode_slices(
        mtype=mtype,
        slices=sub_slices,
        b_dim=b_dim,
        dt_s=0.0,
        use_2d_ground_range=use_2d_ground_range,
    )

    gate_for_scan = nominal_gate if mtype == MeasurementType.BEARING_1D else coarse_gate
    min_req = max(5, min(10, sub_total // 12))

    def run_for_seed(seed_vec: np.ndarray) -> Tuple[float, np.ndarray, float]:
        def eval_grid(
            candidates: np.ndarray,
            cur_dt: float,
            cur_b: np.ndarray,
            cur_obj: float,
        ) -> Tuple[float, np.ndarray, float]:
            for dt_cand in candidates:
                m_idx, _, _, centered_res, _ = _associate_slices(
                    mtype=mtype,
                    slices=sub_slices,
                    b_dim=b_dim,
                    dt_s=float(dt_cand),
                    bias=seed_vec,
                    gate=gate_for_scan,
                    use_2d_ground_range=use_2d_ground_range,
                    reject_ambiguous_bearings=True,
                )
                if m_idx.size < min_req:
                    continue

                delta_b = _robust_median_bias(mtype, centered_res)
                b_cand = seed_vec + delta_b
                for ang_idx in ang_indices:
                    b_cand[ang_idx] = wrap_angle_rad(b_cand[ang_idx])

                residual_centered = centered_res - delta_b[None, :]
                for ang_idx in ang_indices:
                    residual_centered[:, ang_idx] = wrap_angle_rad(residual_centered[:, ang_idx])

                norm_r = residual_centered / scales[None, :]
                huber_mean = float(np.mean(2.0 * (np.sqrt(1.0 + norm_r ** 2) - 1.0)))
                coverage_penalty = 0.25 * (1.0 - m_idx.size / max(sub_total, 1))
                obj = huber_mean + coverage_penalty

                if obj < cur_obj:
                    cur_obj = obj
                    cur_dt = float(dt_cand)
                    cur_b = b_cand
            return cur_dt, cur_b, cur_obj

        n_coarse = max(int(math.ceil(2.0 * max_skew_s / 1.5)) + 1, 15) if max_skew_s > 6.0 else 15
        n_coarse = min(n_coarse, max(int(grid_points), 31))
        coarse_grid = np.linspace(-max_skew_s, max_skew_s, n_coarse)
        b_dt, b_bias, b_obj = eval_grid(coarse_grid, 0.0, seed_vec.copy(), np.inf)

        if np.isfinite(b_obj):
            step1 = (2.0 * max_skew_s) / max(n_coarse - 1, 1)
            mid_grid = np.linspace(max(-max_skew_s, b_dt - step1), min(max_skew_s, b_dt + step1), 11)
            b_dt, b_bias, b_obj = eval_grid(mid_grid, b_dt, b_bias, b_obj)

            step2 = (2.0 * step1) / 10.0
            fine_grid = np.linspace(max(-max_skew_s, b_dt - step2), min(max_skew_s, b_dt + step2), 9)
            b_dt, b_bias, b_obj = eval_grid(fine_grid, b_dt, b_bias, b_obj)

        return b_dt, b_bias, b_obj

    dt_best, bias_best, obj_best = run_for_seed(b_hist)
    if float(np.linalg.norm(b_hist)) > 1e-3:
        dt_z, bias_z, obj_z = run_for_seed(zero_bias)
        if obj_z < obj_best:
            dt_best, bias_best, obj_best = dt_z, bias_z, obj_z

    if not np.isfinite(obj_best):
        return 0.0, zero_bias, np.inf
    return dt_best, bias_best, obj_best


def _coarse_clock_skew_search_slices(
    mtype: MeasurementType,
    slices: List[_EpisodeSlice],
    total_events: int,
    b_dim: int,
    nominal_gate: float,
    coarse_gate: float,
    max_skew_s: float,
    grid_points: int = 41,
    use_2d_ground_range: bool = False,
) -> Tuple[float, np.ndarray]:
    best_dt, best_bias, _ = _coarse_clock_skew_search_with_obj(
        mtype=mtype,
        slices=slices,
        total_events=total_events,
        b_dim=b_dim,
        nominal_gate=nominal_gate,
        coarse_gate=coarse_gate,
        max_skew_s=max_skew_s,
        grid_points=grid_points,
        use_2d_ground_range=use_2d_ground_range,
    )
    return best_dt, best_bias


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
    """Single-slice wrapper around episode-isolated coarse clock-skew search."""
    single_slice = _EpisodeSlice(
        episode_key=(None, None),
        global_idx=np.arange(ts_s.size, dtype=np.int64),
        ts_s=ts_s,
        z_pos=z_pos,
        sensor_neu=sensor_neu,
        fast_gts=fast_gts,
        gt_offset=0,
    )
    return _coarse_clock_skew_search_slices(
        mtype=mtype,
        slices=[single_slice],
        total_events=ts_s.size,
        b_dim=z_pos.shape[1],
        nominal_gate=nominal_gate,
        coarse_gate=coarse_gate,
        max_skew_s=max_skew_s,
        grid_points=grid_points,
        use_2d_ground_range=use_2d_ground_range,
    )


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
    using robust soft_l1 nonlinear least squares with GT evaluated at (ts_s - dt).
    """
    if ts_s.size > 2500:
        stride = int(math.ceil(ts_s.size / 2500.0))
        ts_s = ts_s[::stride]
        z_pos = z_pos[::stride]
        sensor_neu = sensor_neu[::stride]
        matched_gt_idx = matched_gt_idx[::stride]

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
            lb[1 + j], ub[1 + j] = init_bias[j] - np.pi, init_bias[j] + np.pi
        else:
            lb[1 + j], ub[1 + j] = -2000.0, 2000.0
    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

    def residual_fn(theta: np.ndarray) -> np.ndarray:
        dt = float(theta[0])
        bias = theta[1:]
        out = np.zeros((n_pts, b_dim), dtype=np.float64)

        for g_idx, loc_idx in gt_groups:
            gt_pos, _, valid = fast_gts[g_idx].interp_batch(ts_s[loc_idx] - dt)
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

    r0 = residual_fn(x0)
    cost0 = float(np.sum(np.sqrt(1.0 + r0 * r0) - 1.0))

    opt = least_squares(
        residual_fn,
        x0=x0,
        bounds=(lb, ub),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=180,
    )

    opt_dt = float(opt.x[0])
    opt_bias = opt.x[1:].copy()
    for j in ang_set:
        opt_bias[j] = float(wrap_angle_rad(opt_bias[j]))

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

    did_converge = bool(opt.success or (opt.status == 0 and float(opt.cost) <= cost0 * 1.001))
    return opt_dt, opt_bias, float(se[0]), se[1:], did_converge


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
        _, gt_vel, valid = fast_gts[int(g_idx)].interp_batch(ts_s[m_idx[loc]] - dt_s)
        v_loc = loc[valid]
        vel_res[v_loc] = z_full[m_idx[v_loc], 3 : 3 + v_dim] - gt_vel[valid, :v_dim]
    return np.hstack([pos_res, vel_res])


def _resolve_measurement_episode_key(
    m_ep: EpisodeKey,
    fast_gts_by_ep: Dict[EpisodeKey, List[_FastGTTrack]],
) -> Optional[EpisodeKey]:
    if m_ep in fast_gts_by_ep:
        return m_ep
    if len(fast_gts_by_ep) == 1:
        sole_ep = next(iter(fast_gts_by_ep))
        if m_ep == (None, None) or sole_ep == (None, None):
            return sole_ep
    return None


def calibrate_sensors_against_gt(
    measurements: List[CanonicalMeasurement],
    gt_tracks: List[GroundTruthTrack],
    pos_gate_m: float = 150.0,
    bearing_gate_deg: float = 15.0,
    optimize_bias_and_skew: bool = True,
    max_clock_skew_s: float = 30.0,
    min_samples_for_opt: int = 20,
    msl_harmonized: Optional[bool] = None,
    geoid_undulation_m: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, SensorCalibrationParams]]:
    """
    Associate sensor detections to nearest active Dronetag UAV within the same
    (scenario_id, iteration_id) episode using clock convention t_tilde = t + dt_s,
    scan clock offsets across [-30 s, +30 s] with a 450 m coarse positional capture gate,
    run two-pass soft_l1 NLLS (plus >=5-sample static-bias fallback for sparse 1 Hz UTM/Cyber
    feeds), and return (summary_dict, cal_params_dict).
    """
    non_empty_gts = [gt for gt in gt_tracks if not gt.df.empty]
    if not non_empty_gts or not measurements:
        return {}, {}

    gts_by_ep: Dict[EpisodeKey, List[GroundTruthTrack]] = defaultdict(list)
    for gt in non_empty_gts:
        gts_by_ep[(gt.scenario_id, gt.iteration_id)].append(gt)

    t0_ns_by_ep: Dict[EpisodeKey, int] = {}
    fast_gts_by_ep: Dict[EpisodeKey, List[_FastGTTrack]] = {}
    gt_offset_by_ep: Dict[EpisodeKey, int] = {}
    all_fast_gts: List[_FastGTTrack] = []

    for ep_key in sorted(gts_by_ep.keys(), key=lambda k: (k[0] is None, k[0] or 0, k[1] is None, k[1] or 0)):
        ep_tracks = gts_by_ep[ep_key]
        ep_t0 = min(int(gt.df["timestamp_ns"].iloc[0]) for gt in ep_tracks)
        t0_ns_by_ep[ep_key] = ep_t0
        gt_offset_by_ep[ep_key] = len(all_fast_gts)
        ep_fast = [_FastGTTrack(gt, t0_ns=ep_t0) for gt in ep_tracks]
        fast_gts_by_ep[ep_key] = ep_fast
        all_fast_gts.extend(ep_fast)

    grouped_raw: Dict[Tuple[str, str, MeasurementType], List[Tuple[EpisodeKey, CanonicalMeasurement]]] = defaultdict(list)
    grouped_clean: Dict[Tuple[str, str, MeasurementType], List[Tuple[EpisodeKey, CanonicalMeasurement]]] = defaultdict(list)

    for m in measurements:
        if m.meas_type == MeasurementType.METADATA_ONLY or m.z.size == 0:
            continue
        if m.state and m.state.lower() == "lost":
            continue
        if m.is_quarantined:
            continue
        resolved_ep = _resolve_measurement_episode_key((m.scenario_id, m.iteration_id), fast_gts_by_ep)
        if resolved_ep is None:
            continue
        team_norm = m.team.strip().upper()
        canon_id = (m.canonical_sensor_id or SENSOR_ID_ALIASES.get(m.sensor_id.upper(), m.sensor_id.upper())).upper()
        ch_key = (team_norm, canon_id, m.meas_type)
        grouped_raw[ch_key].append((resolved_ep, m))

        # Protect untrusted-velocity radars (e.g. Charlie_VKYY reporting 0.0 m/s on moving targets)
        # from being discarded by the < 0.7 m/s stationary radar clutter pre-filter.
        is_low_speed_radar_clutter = (
            _is_reported_velocity_trusted(m)
            and "RADAR" in m.modality.upper()
            and m.meas_type in (MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D)
            and m.z.size >= 5
            and float(np.hypot(m.z[3], m.z[4])) < 0.7
        )
        if m.clutter_prior < 0.75 and not is_low_speed_radar_clutter:
            grouped_clean[ch_key].append((resolved_ep, m))

    bearing_gate_rad = float(np.deg2rad(bearing_gate_deg))
    summary: Dict[str, Any] = {}
    cal_params: Dict[str, SensorCalibrationParams] = {}

    for (team_norm, canon_id, mtype), raw_pairs in sorted(
        grouped_raw.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2].value)
    ):
        clean_pairs = grouped_clean.get((team_norm, canon_id, mtype), [])
        ep_meas_pairs = clean_pairs if len(clean_pairs) >= min_samples_for_opt else raw_pairs

        display_team = team_norm.title()
        raw_sensor_id = ep_meas_pairs[0][1].sensor_id
        key = f"{display_team}_{canon_id}_{mtype.value}"

        b_dim = BIAS_DIM_BY_TYPE[mtype]
        ang_indices = ANGULAR_INDICES_BY_TYPE.get(mtype, ())
        gate = bearing_gate_rad if mtype == MeasurementType.BEARING_1D else pos_gate_m
        coarse_gate = float(np.deg2rad(30.0)) if mtype == MeasurementType.BEARING_1D else max(gate * 2.5, 450.0)

        ts_s = np.array(
            [(m.timestamp_ns - t0_ns_by_ep[ep_k]) * 1e-9 for ep_k, m in ep_meas_pairs],
            dtype=np.float64,
        )
        sensor_neu = np.vstack([m.sensor_neu for _, m in ep_meas_pairs])
        z_full = np.vstack([m.z for _, m in ep_meas_pairs])
        z_pos = z_full[:, :b_dim]
        zero_bias = np.zeros(b_dim, dtype=np.float64)

        idx_by_ep: Dict[EpisodeKey, List[int]] = defaultdict(list)
        for idx, (ep_k, _) in enumerate(ep_meas_pairs):
            idx_by_ep[ep_k].append(idx)

        slices: List[_EpisodeSlice] = []
        for ep_k in sorted(idx_by_ep.keys(), key=lambda k: (k[0] is None, k[0] or 0, k[1] is None, k[1] or 0)):
            g_idx_arr = np.asarray(idx_by_ep[ep_k], dtype=np.int64)
            slices.append(
                _EpisodeSlice(
                    episode_key=ep_k,
                    global_idx=g_idx_arr,
                    ts_s=ts_s[g_idx_arr],
                    z_pos=z_pos[g_idx_arr],
                    sensor_neu=sensor_neu[g_idx_arr],
                    fast_gts=fast_gts_by_ep[ep_k],
                    gt_offset=gt_offset_by_ep[ep_k],
                )
            )

        pre_m_idx, pre_gt_idx, pre_gt_pos, pre_res, in_win_pre = _associate_slices(
            mtype=mtype,
            slices=slices,
            b_dim=b_dim,
            dt_s=0.0,
            bias=zero_bias,
            gate=gate,
            use_2d_ground_range=False,
        )

        range_conv: Optional[str] = "3D_slant_range" if mtype == MeasurementType.POLAR_2D else None
        use_2d_range = False
        if mtype == MeasurementType.POLAR_2D and pre_m_idx.size >= 5:
            range_conv = _detect_polar_range_convention(sensor_neu[pre_m_idx], pre_gt_pos, z_pos[pre_m_idx, 0])
            use_2d_range = range_conv == "2D_ground_range"
            if use_2d_range:
                pre_m_idx, pre_gt_idx, pre_gt_pos, pre_res, in_win_pre = _associate_slices(
                    mtype, slices, b_dim, 0.0, zero_bias, gate, use_2d_ground_range=True
                )

        scales = NOMINAL_RESIDUAL_SCALES[mtype]
        rmse_norm_pre = (
            float(np.sqrt(np.mean((pre_res / scales[None, :]) ** 2))) if pre_m_idx.size > 0 else float("inf")
        )

        opt_dt = 0.0
        opt_bias = zero_bias.copy()
        se_dt = float("inf")
        se_bias = np.full(b_dim, float("inf"))
        converged = False

        if optimize_bias_and_skew and ts_s.size >= min_samples_for_opt:
            if mtype == MeasurementType.POLAR_2D:
                dt0_3d, b0_3d, obj_3d = _coarse_clock_skew_search_with_obj(
                    mtype=mtype,
                    slices=slices,
                    total_events=ts_s.size,
                    b_dim=b_dim,
                    nominal_gate=gate,
                    coarse_gate=coarse_gate,
                    max_skew_s=max_clock_skew_s,
                    use_2d_ground_range=False,
                )
                dt0_2d, b0_2d, obj_2d = _coarse_clock_skew_search_with_obj(
                    mtype=mtype,
                    slices=slices,
                    total_events=ts_s.size,
                    b_dim=b_dim,
                    nominal_gate=gate,
                    coarse_gate=coarse_gate,
                    max_skew_s=max_clock_skew_s,
                    use_2d_ground_range=True,
                )
                if np.isfinite(obj_2d) and obj_2d < obj_3d:
                    use_2d_range = True
                    range_conv = "2D_ground_range"
                    dt0, b0 = dt0_2d, b0_2d
                elif np.isfinite(obj_3d):
                    use_2d_range = False
                    range_conv = "3D_slant_range"
                    dt0, b0 = dt0_3d, b0_3d
                else:
                    dt0, b0 = 0.0, zero_bias.copy()

                pre_m_idx, pre_gt_idx, pre_gt_pos, pre_res, in_win_pre = _associate_slices(
                    mtype, slices, b_dim, 0.0, zero_bias, gate, use_2d_ground_range=use_2d_range
                )
                rmse_norm_pre = (
                    float(np.sqrt(np.mean((pre_res / scales[None, :]) ** 2)))
                    if pre_m_idx.size > 0
                    else float("inf")
                )
            else:
                dt0, b0 = _coarse_clock_skew_search_slices(
                    mtype=mtype,
                    slices=slices,
                    total_events=ts_s.size,
                    b_dim=b_dim,
                    nominal_gate=gate,
                    coarse_gate=coarse_gate,
                    max_skew_s=max_clock_skew_s,
                    use_2d_ground_range=use_2d_range,
                )

            p1_gate = gate if mtype == MeasurementType.BEARING_1D else coarse_gate
            p1_m, p1_gt, p1_gt_pos, _, _ = _associate_slices(
                mtype,
                slices,
                b_dim,
                dt0,
                b0,
                p1_gate,
                use_2d_ground_range=use_2d_range,
                reject_ambiguous_bearings=True,
            )

            if mtype == MeasurementType.POLAR_2D and p1_m.size >= 5:
                refined_conv = _detect_polar_range_convention(sensor_neu[p1_m], p1_gt_pos, z_pos[p1_m, 0])
                if refined_conv != range_conv:
                    range_conv = refined_conv
                    use_2d_range = range_conv == "2D_ground_range"
                    dt0 = dt0_2d if use_2d_range else dt0_3d
                    b0 = b0_2d if use_2d_range else b0_3d
                    p1_m, p1_gt, _, _, _ = _associate_slices(
                        mtype,
                        slices,
                        b_dim,
                        dt0,
                        b0,
                        p1_gate,
                        use_2d_ground_range=use_2d_range,
                        reject_ambiguous_bearings=True,
                    )
                    pre_m_idx, pre_gt_idx, pre_gt_pos, pre_res, in_win_pre = _associate_slices(
                        mtype, slices, b_dim, 0.0, zero_bias, gate, use_2d_ground_range=use_2d_range
                    )
                    rmse_norm_pre = (
                        float(np.sqrt(np.mean((pre_res / scales[None, :]) ** 2)))
                        if pre_m_idx.size > 0
                        else float("inf")
                    )

            if p1_m.size >= min_samples_for_opt:
                dt1, b1, se_dt, se_bias, converged = _solve_joint_least_squares(
                    mtype=mtype,
                    ts_s=ts_s[p1_m],
                    z_pos=z_pos[p1_m],
                    sensor_neu=sensor_neu[p1_m],
                    matched_gt_idx=p1_gt,
                    fast_gts=all_fast_gts,
                    init_dt=dt0,
                    init_bias=b0,
                    max_skew_s=max_clock_skew_s,
                    use_2d_ground_range=use_2d_range,
                )

                p2_m, p2_gt, _, _, _ = _associate_slices(
                    mtype,
                    slices,
                    b_dim,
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
                        fast_gts=all_fast_gts,
                        init_dt=dt1,
                        init_bias=b1,
                        max_skew_s=max_clock_skew_s,
                        use_2d_ground_range=use_2d_range,
                    )
                else:
                    opt_dt, opt_bias = dt1, b1

        # Static-bias-only robust median fallback for sparse 1 Hz UTM/Cyber feeds (5 <= N < 20)
        if not converged and optimize_bias_and_skew and ts_s.size >= 5:
            sp_m, _, _, sp_res, _ = _associate_slices(
                mtype=mtype,
                slices=slices,
                b_dim=b_dim,
                dt_s=0.0,
                bias=zero_bias,
                gate=coarse_gate,
                use_2d_ground_range=use_2d_range,
                reject_ambiguous_bearings=True,
            )
            if sp_m.size >= 5:
                b_med = _robust_median_bias(mtype, sp_res)
                centered_sp = sp_res - b_med[None, :]
                for ang_idx in ang_indices:
                    centered_sp[:, ang_idx] = wrap_angle_rad(centered_sp[:, ang_idx])
                se_med = np.empty(b_dim, dtype=np.float64)
                for j in range(b_dim):
                    mad_j = float(1.4826 * np.median(np.abs(centered_sp[:, j])))
                    se_med[j] = max(mad_j / math.sqrt(float(sp_m.size)), 1e-4)
                opt_dt = 0.0
                opt_bias = b_med
                se_dt = float("inf")
                se_bias = se_med
                converged = True

        post_m_idx, post_gt_idx, _, post_res_pos, in_win_post = _associate_slices(
            mtype=mtype,
            slices=slices,
            b_dim=b_dim,
            dt_s=opt_dt,
            bias=opt_bias,
            gate=gate,
            use_2d_ground_range=use_2d_range,
        )

        rmse_norm_post = (
            float(np.sqrt(np.mean((post_res_pos / scales[None, :]) ** 2))) if post_m_idx.size > 0 else float("inf")
        )
        is_linear_pos_type = mtype in (
            MeasurementType.POS_3D,
            MeasurementType.POS_3D_VEL_3D,
            MeasurementType.POS_3D_VEL_2D,
            MeasurementType.POS_2D,
        )
        is_clock_boundary_clamped = bool(
            converged
            and optimize_bias_and_skew
            and max_clock_skew_s > 0.0
            and abs(opt_dt) >= 0.90 * max_clock_skew_s
        )
        # Reject the entire coupled (dt, bias) fit if any linear Cartesian axis exceeds 100 m,
        # preventing zeroing one axis while keeping a coupled clock skew / orthogonal bias active.
        has_runaway_linear_bias = bool(
            converged
            and is_linear_pos_type
            and any(j not in ang_indices and abs(opt_bias[j]) > 100.0 for j in range(b_dim))
        )
        significant_rmse_drop = np.isfinite(rmse_norm_pre) and (rmse_norm_post < rmse_norm_pre * 0.85)
        min_keep = 5 if post_m_idx.size < min_samples_for_opt else min_samples_for_opt
        if is_clock_boundary_clamped or has_runaway_linear_bias or post_m_idx.size < min_keep or (
            not significant_rmse_drop and post_m_idx.size < int(0.65 * pre_m_idx.size)
        ) or (np.isfinite(rmse_norm_pre) and rmse_norm_post > rmse_norm_pre * 1.05):
            opt_dt = 0.0
            opt_bias = zero_bias.copy()
            se_dt = float("inf")
            se_bias = np.full(b_dim, float("inf"))
            converged = False
            post_m_idx, post_gt_idx, post_res_pos, in_win_post = pre_m_idx, pre_gt_idx, pre_res, in_win_pre
            rmse_norm_post = rmse_norm_pre

        apply_clock = bool(
            converged
            and np.isfinite(se_dt)
            and abs(opt_dt) > max(2.5 * se_dt, 0.03)
            and (max_clock_skew_s <= 0.0 or abs(opt_dt) < 0.90 * max_clock_skew_s)
        )
        apply_bias: List[bool] = []
        for j in range(b_dim):
            deadband = np.deg2rad(0.25) if j in ang_indices else 1.5
            sig = bool(converged and np.isfinite(se_bias[j]) and abs(opt_bias[j]) > max(2.5 * se_bias[j], deadband))
            apply_bias.append(sig)

        eff_dt = opt_dt if apply_clock else 0.0
        eff_bias = np.array([opt_bias[j] if apply_bias[j] else 0.0 for j in range(b_dim)], dtype=np.float64)
        eff_m_idx, eff_gt_idx, _, eff_res_pos, in_win_eff = _associate_slices(
            mtype=mtype,
            slices=slices,
            b_dim=b_dim,
            dt_s=eff_dt,
            bias=eff_bias,
            gate=gate,
            use_2d_ground_range=use_2d_range,
        )

        full_labels = _residual_labels(mtype)
        full_velocity_trusted = canon_id not in UNTRUSTED_VELOCITY_SENSOR_IDS
        if full_velocity_trusted:
            post_res_full = _append_velocity_residuals(
                mtype, post_m_idx, post_gt_idx, post_res_pos, ts_s, z_full, all_fast_gts, opt_dt
            )
            eff_res_full = _append_velocity_residuals(
                mtype, eff_m_idx, eff_gt_idx, eff_res_pos, ts_s, z_full, all_fast_gts, eff_dt
            )
        else:
            # Still compute velocity residuals so VKYY's large velocity error against moving GT
            # naturally inflates recommended_R_diag on the velocity components.
            post_res_full = _append_velocity_residuals(
                mtype, post_m_idx, post_gt_idx, post_res_pos, ts_s, z_full, all_fast_gts, opt_dt
            )
            eff_res_full = _append_velocity_residuals(
                mtype, eff_m_idx, eff_gt_idx, eff_res_pos, ts_s, z_full, all_fast_gts, eff_dt
            )

        qualify_ep = len(slices) > 1
        matched_drones: Dict[str, int] = defaultdict(int)
        for g_idx in eff_gt_idx:
            gt_obj = all_fast_gts[int(g_idx)]
            if qualify_ep and gt_obj.episode_key != (None, None):
                d_lbl = f"scenario_{gt_obj.scenario_id}_iteration_{gt_obj.iteration_id}:{gt_obj.drone_name}"
            else:
                d_lbl = gt_obj.drone_name
            matched_drones[d_lbl] += 1

        pre_stats = _summarize_residual_matrix(pre_res, full_labels[:b_dim], ang_indices) if pre_m_idx.size else {}
        post_stats = _summarize_residual_matrix(post_res_full, full_labels, ang_indices) if post_m_idx.size else {}
        eff_stats = _summarize_residual_matrix(eff_res_full, full_labels, ang_indices) if eff_m_idx.size else {}

        rec_r_diag: List[float] = []
        for j, lbl in enumerate(full_labels):
            floor = _physical_variance_floor(mtype, j, lbl)
            if not full_velocity_trusted and "mps" in lbl:
                floor = max(floor, float(25.0 ** 2))
            st_lbl = eff_stats.get(lbl, {})
            zero_mad_sig = st_lbl.get("zero_centered_mad_sigma")
            rmse_sig = st_lbl.get("rmse")
            if zero_mad_sig is not None:
                capped_rmse = min(float(rmse_sig or zero_mad_sig), 2.2 * float(zero_mad_sig) + 1e-3)
                eff_sig2 = 0.5 * (float(zero_mad_sig) ** 2 + capped_rmse ** 2)
                var = max(eff_sig2, floor)
            else:
                var = floor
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
            "total_events": len(raw_pairs),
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


def _weighted_valid_metric(vals: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(vals) & (vals >= 0.0)
    if not np.any(valid):
        return -1.0
    w_sub = weights[valid]
    w_sum = float(np.sum(w_sub))
    if w_sum <= 0.0:
        return -1.0
    return round(float(np.sum(w_sub * vals[valid]) / w_sum), 5)


def pool_calibration_dicts(
    cal_dicts: Sequence[Dict[str, SensorCalibrationParams]],
) -> Dict[str, SensorCalibrationParams]:
    """
    Pool SensorCalibrationParams across multiple training episodes weighted by matched_events_post.
    Enforces cross-scenario geoid divergence clearing (Math Spec §3.1 Step 3): if pooled training
    scenarios diverge in geoid undulation by > 1.0 m, geoid_undulation_m is cleared to None across
    ALL pooled channels (including single-episode channels) so validation/test episodes resolve
    their local EGM96/EGM2008 geoid height directly.
    """
    if not cal_dicts:
        return {}

    global_geoid_vals: List[float] = []
    by_channel: Dict[Tuple[str, str, str], List[SensorCalibrationParams]] = {}
    for d in cal_dicts:
        for v in d.values():
            if v.geoid_undulation_m is not None and np.isfinite(v.geoid_undulation_m):
                global_geoid_vals.append(float(v.geoid_undulation_m))
            team_u = v.team.strip().upper()
            raw_u = v.sensor_id.strip().upper()
            canon_u = (v.canonical_sensor_id or SENSOR_ID_ALIASES.get(raw_u, raw_u)).strip().upper()
            by_channel.setdefault((team_u, canon_u, v.meas_type), []).append(v)

    geoid_diverges_globally = (
        (max(global_geoid_vals) - min(global_geoid_vals) > 1.0) if len(global_geoid_vals) >= 2 else False
    )

    pooled: Dict[str, SensorCalibrationParams] = {}
    ang_rad_deadband = math.radians(0.25)

    for (team_u, canon_u, mt), records in sorted(by_channel.items()):
        display_team = team_u.title()
        canon_key = f"{display_team}_{canon_u}_{mt}"

        if len(records) == 1:
            rec = records[0]
            pooled[canon_key] = replace(
                rec,
                sensor_key=canon_key,
                team=display_team,
                canonical_sensor_id=canon_u,
                geoid_undulation_m=None if geoid_diverges_globally else rec.geoid_undulation_m,
            )
            continue

        converged = [r for r in records if r.converged]
        has_converged = len(converged) > 0
        active = converged if has_converged else records
        weights = np.array([max(int(r.matched_events_post), 1) for r in active], dtype=np.float64)
        w_norm = weights / np.sum(weights)
        base = active[0]

        dt = round(float(np.sum(w_norm * np.array([r.clock_offset_s for r in active], dtype=np.float64))), 5)
        dt_ses = np.array([r.clock_offset_se_s for r in active], dtype=np.float64)
        if np.all(np.isfinite(dt_ses) & (dt_ses >= 0.0)):
            dt_se = round(float(math.sqrt(np.sum((w_norm ** 2) * (dt_ses ** 2)))), 5)
            apply_clock = bool(has_converged and abs(dt) > max(2.5 * dt_se, 0.03))
        else:
            dt_se = -1.0
            apply_clock = False

        dim = len(base.bias)
        bias_out: List[float] = []
        bias_se_out: List[float] = []
        apply_bias_out: List[bool] = []

        for d_idx in range(dim):
            label = base.bias_labels[d_idx].lower() if d_idx < len(base.bias_labels) else ""
            vals = np.array([r.bias[d_idx] for r in active], dtype=np.float64)
            ses = np.array([r.bias_se[d_idx] for r in active], dtype=np.float64)
            is_angle = ("az" in label) or ("el" in label) or ("rad" in label)

            if is_angle:
                b_val = float(
                    wrap_angle_rad(
                        math.atan2(float(np.sum(w_norm * np.sin(vals))), float(np.sum(w_norm * np.cos(vals))))
                    )
                )
                deadband = ang_rad_deadband
            else:
                b_val = float(np.sum(w_norm * vals))
                deadband = 1.5

            b_val_rounded = round(b_val, 5)
            bias_out.append(b_val_rounded)

            if np.all(np.isfinite(ses) & (ses >= 0.0)):
                b_se = round(float(math.sqrt(np.sum((w_norm ** 2) * (ses ** 2)))), 5)
                bias_se_out.append(b_se)
                apply_bias_out.append(bool(has_converged and abs(b_val_rounded) > max(2.5 * b_se, deadband)))
            else:
                bias_se_out.append(-1.0)
                apply_bias_out.append(False)

        r_diag = np.sum(
            w_norm[:, None] * np.array([r.recommended_R_diag for r in active], dtype=np.float64),
            axis=0,
        )

        rc_votes = [r.range_convention for r in active if r.range_convention is not None]
        range_conv = Counter(rc_votes).most_common(1)[0][0] if rc_votes else None

        rmse_pre = _weighted_valid_metric(
            np.array([r.rmse_norm_pre for r in active], dtype=np.float64),
            w_norm,
        )
        rmse_post = _weighted_valid_metric(
            np.array([r.rmse_norm_post for r in active], dtype=np.float64),
            w_norm,
        )

        msl_flags = [r.msl_harmonized for r in active if r.msl_harmonized is not None]
        if not msl_flags:
            pooled_msl: Optional[bool] = None
        elif len(set(msl_flags)) == 1:
            pooled_msl = msl_flags[0]
        else:
            warnings.warn(
                f"Pooled calibration records for {canon_key} disagree on msl_harmonized; clearing flag.",
                RuntimeWarning,
            )
            pooled_msl = None

        if geoid_diverges_globally:
            pooled_und: Optional[float] = None
        else:
            und_pairs = [
                (w_norm[i], float(cast(float, r.geoid_undulation_m)))
                for i, r in enumerate(active)
                if r.geoid_undulation_m is not None and np.isfinite(r.geoid_undulation_m)
            ]
            if not und_pairs:
                pooled_und = None
            else:
                und_vals = [u for _, u in und_pairs]
                if max(und_vals) - min(und_vals) > 1.0:
                    pooled_und = None
                else:
                    w_u = np.array([w for w, _ in und_pairs], dtype=np.float64)
                    u_arr = np.array(und_vals, dtype=np.float64)
                    pooled_und = round(float(np.sum(w_u * u_arr) / np.sum(w_u)), 4)

        pooled[canon_key] = SensorCalibrationParams(
            sensor_key=canon_key,
            team=display_team,
            sensor_id=base.sensor_id,
            meas_type=base.meas_type,
            clock_offset_s=dt,
            clock_offset_se_s=dt_se,
            bias=bias_out,
            bias_se=bias_se_out,
            bias_labels=list(base.bias_labels),
            range_convention=range_conv,
            recommended_R_diag=[round(float(x), 6) for x in r_diag],
            apply_clock_offset=apply_clock,
            apply_bias=apply_bias_out,
            matched_events_pre=int(sum(r.matched_events_pre for r in active)),
            matched_events_post=int(sum(r.matched_events_post for r in active)),
            rmse_norm_pre=rmse_pre,
            rmse_norm_post=rmse_post,
            converged=has_converged,
            canonical_sensor_id=canon_u,
            msl_harmonized=pooled_msl,
            geoid_undulation_m=pooled_und,
        )

    return pooled


def build_calibration_lookup(
    cal_params: Dict[str, SensorCalibrationParams],
) -> Tuple[Dict[Tuple[str, str, str], SensorCalibrationParams], Dict[Tuple[str, str], List[SensorCalibrationParams]]]:
    """
    Build case-insensitive exact (team, sensor_id, meas_type) and deduplicated
    cross-team (sensor_id, meas_type) calibration lookup tables.
    """
    exact_map: Dict[Tuple[str, str, str], SensorCalibrationParams] = {}
    dedup_sensor_only: Dict[Tuple[str, str], Dict[str, SensorCalibrationParams]] = defaultdict(dict)

    for p in cal_params.values():
        team_u = p.team.strip().upper()
        raw_u = p.sensor_id.strip().upper()
        canon_u = (p.canonical_sensor_id or SENSOR_ID_ALIASES.get(raw_u, raw_u)).strip().upper()
        mt = p.meas_type

        exact_map[(team_u, canon_u, mt)] = p
        exact_map[(team_u, raw_u, mt)] = p
        dedup_sensor_only[(canon_u, mt)][team_u] = p
        if raw_u != canon_u:
            dedup_sensor_only[(raw_u, mt)][team_u] = p

    by_sensor_only = {k: list(team_dict.values()) for k, team_dict in dedup_sensor_only.items()}
    return exact_map, by_sensor_only


def resolve_sensor_calibration(
    m: CanonicalMeasurement,
    exact_map: Dict[Tuple[str, str, str], SensorCalibrationParams],
    by_sensor_only: Dict[Tuple[str, str], List[SensorCalibrationParams]],
) -> Optional[SensorCalibrationParams]:
    """Resolve calibration parameters for a measurement with unique cross-team fallback."""
    team_u = m.team.strip().upper()
    raw_u = m.sensor_id.strip().upper()
    canon_u = (m.canonical_sensor_id or SENSOR_ID_ALIASES.get(raw_u, raw_u)).strip().upper()
    mt = m.meas_type.value

    p = exact_map.get((team_u, canon_u, mt)) or exact_map.get((team_u, raw_u, mt))
    if p is not None:
        return p

    cands = by_sensor_only.get((canon_u, mt), [])
    if len(cands) == 1:
        return cands[0]
    cands_raw = by_sensor_only.get((raw_u, mt), [])
    if len(cands_raw) == 1:
        return cands_raw[0]
    return None


_build_calibration_lookup = build_calibration_lookup
_resolve_sensor_cal = resolve_sensor_calibration


def apply_calibration_to_measurements(
    measurements: List[CanonicalMeasurement],
    cal_params: Dict[str, SensorCalibrationParams],
    only_significant: bool = True,
    fill_missing_R: bool = True,
    reported_r_floor_ratio: float = 0.25,
    allow_cross_team_bias: bool = False,
) -> List[CanonicalMeasurement]:
    """
    Apply learned clock offsets (t_corr = t_tilde - dt_s) and spatial/angular biases
    (z_corr = z_raw - b_s) once for same-team exact matches (cross-team fallback transfers
    noise variance and range_convention only unless allow_cross_team_bias=True), and populate R from recommended_R_diag ONLY when the
    channel calibration converged on >= 20 matched events (preventing 0-match 2.0 m floors).
    Preserves Pass A frozen-hold 9x R scaling consistency by tagging R provenance when assigned here.
    """
    if not cal_params:
        return measurements

    exact_map, by_sensor_only = build_calibration_lookup(cal_params)

    for m in measurements:
        if m.calibration_applied or m.z.size == 0:
            continue

        p = resolve_sensor_calibration(m, exact_map, by_sensor_only)
        if p is None:
            continue

        is_cross_team = p.team.strip().upper() != m.team.strip().upper()
        apply_kinematic_offsets = allow_cross_team_bias or (not is_cross_team)
        if apply_kinematic_offsets:
            if p.apply_clock_offset or (not only_significant and p.converged):
                m.timestamp_ns -= int(round(p.clock_offset_s * 1e9))

            b_dim = len(p.bias)
            ang_set = set(ANGULAR_INDICES_BY_TYPE.get(m.meas_type, ()))
            for j in range(min(b_dim, m.z.size)):
                if p.apply_bias[j] or (not only_significant and p.converged):
                    m.z[j] -= p.bias[j]
                    if j in ang_set:
                        m.z[j] = float(wrap_angle_rad(m.z[j]))

        has_reliable_r = bool(
            fill_missing_R
            and len(p.recommended_R_diag) == m.z.size
            and (p.matched_events_post >= 20 or (p.converged and p.matched_events_post >= 10))
        )
        if has_reliable_r:
            rec_var = np.asarray(p.recommended_R_diag, dtype=np.float64)
            labels = _residual_labels(m.meas_type)
            phys_floors = np.array(
                [_physical_variance_floor(m.meas_type, j, labels[j]) for j in range(m.z.size)],
                dtype=np.float64,
            )
            r_min = np.maximum(phys_floors, reported_r_floor_ratio * rec_var)

            had_preexisting_r = m.R is not None and m.R.shape == (m.z.size, m.z.size)
            if had_preexisting_r:
                # If Pass A already scaled m.R by 9.0 for is_frozen_hold, enforce 9x floor so we neither
                # shrink nor double-inflate the Pass A frozen-hold covariance.
                is_frozen = isinstance(m.metadata, dict) and (
                    bool(m.metadata.get("is_frozen_hold"))
                    or "is_frozen_hold" in (m.metadata.get("preprocess_flags") or ())
                )
                eff_floor = (9.0 * r_min) if is_frozen else r_min
                m.R = cast(np.ndarray, m.R).copy()
                diag_idx = np.arange(m.z.size)
                m.R[diag_idx, diag_idx] = np.maximum(m.R[diag_idx, diag_idx], eff_floor)
            elif m.reported_stds is not None and m.reported_stds.size == m.z.size:
                has_rep = np.isfinite(m.reported_stds) & (m.reported_stds > 0.0)
                merged_var = np.where(has_rep, np.maximum(m.reported_stds ** 2, r_min), rec_var)
                m.R = np.diag(merged_var)
                if isinstance(m.metadata, dict):
                    m.metadata["r_assigned_post_pass_a"] = True
            else:
                m.R = np.diag(np.maximum(rec_var, phys_floors))
                if isinstance(m.metadata, dict):
                    m.metadata["r_assigned_post_pass_a"] = True

        m.calibration_applied = True

    has_episode_ids = any(
        (m.scenario_id is not None or m.iteration_id is not None) for m in measurements
    )
    if has_episode_ids:
        ep_order: Dict[EpisodeKey, int] = {}
        for m in measurements:
            ek = (m.scenario_id, m.iteration_id)
            if ek not in ep_order:
                ep_order[ek] = len(ep_order)
        measurements.sort(key=lambda m: (ep_order[(m.scenario_id, m.iteration_id)], m.timestamp_ns))
    else:
        measurements.sort(key=lambda m: m.timestamp_ns)
    return measurements


def _clone_measurement_for_training(m: CanonicalMeasurement) -> CanonicalMeasurement:
    return replace(
        m,
        z=m.z.copy(),
        sensor_neu=m.sensor_neu.copy(),
        R=m.R.copy() if m.R is not None else None,
        reported_stds=m.reported_stds.copy() if m.reported_stds is not None else None,
        metadata=dict(m.metadata) if isinstance(m.metadata, dict) else {},
    )


def _partition_homogeneous_scans(
    raw_scans: Sequence[Tuple[int, List[CanonicalMeasurement]]],
) -> List[Tuple[int, List[CanonicalMeasurement]]]:
    """
    Partition 25 ms scans strictly by (scenario_id, iteration_id, team_upper,
    canonical_sensor_id, meas_type, is_quarantined) with at most one occurrence
    of any non-empty raw_object_id per sub-scan (Functional Spec §3 Algorithm 3).
    """
    refined: List[Tuple[int, List[CanonicalMeasurement]]] = []
    for _, batch in raw_scans:
        if not batch:
            continue
        ordered = sorted(batch, key=lambda m: m.timestamp_ns)
        by_channel: Dict[Tuple[Optional[int], Optional[int], str, str, str, bool], List[CanonicalMeasurement]] = {}
        for m in ordered:
            canon_id = (m.canonical_sensor_id or SENSOR_ID_ALIASES.get(m.sensor_id.upper(), m.sensor_id.upper())).upper()
            ch_key = (
                m.scenario_id,
                m.iteration_id,
                m.team.strip().upper(),
                canon_id,
                m.meas_type.value,
                bool(m.is_quarantined),
            )
            by_channel.setdefault(ch_key, []).append(m)

        sub_scans: List[Tuple[int, List[CanonicalMeasurement]]] = []
        for grp in by_channel.values():
            dedup_buckets: List[List[CanonicalMeasurement]] = []
            seen_ids_per_bucket: List[set[str]] = []
            for m in grp:
                obj_id = (m.raw_object_id or "").strip() if getattr(m, "raw_object_id", None) else ""
                placed = False
                for b_idx, bucket in enumerate(dedup_buckets):
                    if not obj_id or obj_id not in seen_ids_per_bucket[b_idx]:
                        bucket.append(m)
                        if obj_id:
                            seen_ids_per_bucket[b_idx].add(obj_id)
                        placed = True
                        break
                if not placed:
                    dedup_buckets.append([m])
                    seen_ids_per_bucket.append({obj_id} if obj_id else set())
            for bucket in dedup_buckets:
                sub_scans.append((bucket[0].timestamp_ns, bucket))

        sub_scans.sort(key=lambda item: item[0])
        refined.extend(sub_scans)

    refined.sort(key=lambda item: item[0])
    return refined


def _extract_sample_uas_confidence(sample: Any) -> float:
    """Extract s_UAS = 1 - P(Clutter | Z) in [0, 1] from a NativeTrackSample, PostprocessedNativeSample, or SampledTrackState."""
    for attr_name in ("uas_confidence", "confidence", "conf_score", "identification_confidence"):
        val = getattr(sample, attr_name, None)
        if val is not None and np.isfinite(float(val)):
            return float(np.clip(float(val), 0.0, 1.0))

    attrs = getattr(sample, "attrs", None) or getattr(sample, "attributes", None)
    if attrs is not None:
        for attr_name in ("uas_confidence", "uas_prob", "confidence", "classification_confidence"):
            val = getattr(attrs, attr_name, None)
            if val is not None and np.isfinite(float(val)):
                return float(np.clip(float(val), 0.0, 1.0))
        clutter_p = getattr(attrs, "clutter_prob", None)
        if clutter_p is not None and np.isfinite(float(clutter_p)):
            return float(np.clip(1.0 - float(clutter_p), 0.0, 1.0))
        probs = getattr(attrs, "class_probs", None)
        if isinstance(probs, dict) and "Clutter" in probs:
            return float(np.clip(1.0 - float(probs["Clutter"]), 0.0, 1.0))

    return 0.5


def _extract_sample_pos_neu(sample: Any, frame: LocalNEUFrame) -> Optional[np.ndarray]:
    for attr_name in ("x_post", "state", "x", "pos_neu"):
        arr = getattr(sample, attr_name, None)
        if arr is not None:
            vec = np.asarray(arr, dtype=np.float64).ravel()
            if vec.size >= 3 and np.all(np.isfinite(vec[:3])):
                return vec[:3]
    lat = getattr(sample, "latitude_deg", None)
    lon = getattr(sample, "longitude_deg", None)
    alt = getattr(sample, "altitude_m", None)
    if lat is not None and lon is not None and alt is not None:
        return np.asarray(frame.lla_to_neu(float(lat), float(lon), float(alt)), dtype=np.float64).ravel()[:3]
    return None


def _extract_friendly_serials_from_episode(ep: IngestedEpisode) -> Set[str]:
    priors = getattr(ep, "friend_priors", None) or getattr(ep, "friendly_uas_priors", None)
    if priors is None:
        return set()
    serials = getattr(priors, "serial_numbers", ()) or ()
    return {str(s).strip().upper() for s in serials if str(s).strip()}


def _sweep_optimal_confidence_threshold_native(
    episode_emissions: Sequence[Tuple[List[Tuple[int, float, np.ndarray]], List[_FastGTTrack]]],
    threshold_grid: Sequence[float],
    gate_m: float = 50.0,
    recall_match_window_s: float = 0.55,
) -> float:
    """
    Evaluate global micro-F1 across E_train over threshold_grid counting BOTH TP and FN
    uniformly on raw 1 Hz Dronetag epochs (matching stage4.evaluate) and FP on native scans.
    """
    from scipy.optimize import linear_sum_assignment

    if not episode_emissions:
        return 0.30

    prepared_episodes: List[
        Tuple[
            List[Tuple[float, np.ndarray, float, List[int], Optional[np.ndarray], bool]],
            List[_FastGTTrack],
        ]
    ] = []
    for samples, fast_gts in episode_emissions:
        if not fast_gts:
            continue
        ep_t0 = fast_gts[0].t0_ns
        by_ts: Dict[int, List[Tuple[float, np.ndarray]]] = defaultdict(list)
        for ts_ns, conf, pos in samples:
            by_ts[ts_ns].append((conf, pos))

        sorted_ts = sorted(by_ts.keys())
        t_rels = np.array([(ts - ep_t0) * 1e-9 for ts in sorted_ts], dtype=np.float64)

        gt_interps = [gt.interp_batch(t_rels) for gt in fast_gts]
        gt_spans = [
            (float(gt.ts_s[0]), float(gt.ts_s[-1])) if gt.ts_s.size >= 2 else (1.0, -1.0)
            for gt in fast_gts
        ]

        frames: List[Tuple[float, np.ndarray, float, List[int], Optional[np.ndarray], bool]] = []
        for f_i, ts_ns in enumerate(sorted_ts):
            t_r = float(t_rels[f_i])
            items = by_ts[ts_ns]
            confs = np.array([c for c, _ in items], dtype=np.float64)
            est_all = np.vstack([p for _, p in items])
            max_c = float(np.max(confs))

            act_idx: List[int] = []
            act_pos: List[np.ndarray] = []
            any_in_span = False
            for g_i, (g_pos_arr, _, g_val_arr) in enumerate(gt_interps):
                s0, s1 = gt_spans[g_i]
                if s0 <= t_r <= s1:
                    any_in_span = True
                if bool(g_val_arr[f_i]):
                    act_idx.append(g_i)
                    act_pos.append(g_pos_arr[f_i])

            dist_full = (
                np.linalg.norm(np.vstack(act_pos)[:, None, :] - est_all[None, :, :], axis=2)
                if act_pos
                else None
            )
            frames.append((t_r, confs, max_c, act_idx, dist_full, any_in_span))
        prepared_episodes.append((frames, fast_gts))

    if not prepared_episodes:
        return 0.30

    best_tau = 0.30
    best_f1 = -1.0

    for tau in threshold_grid:
        tp_total = 0
        fp_total = 0
        fn_total = 0

        for frames, fast_gts in prepared_episodes:
            matched_gt_times: List[List[float]] = [[] for _ in fast_gts]

            for t_r, confs, max_c, act_idx, dist_full, any_in_span in frames:
                if max_c < tau:
                    continue
                keep = confs >= tau
                n_est = int(np.sum(keep))
                if n_est == 0:
                    continue

                if dist_full is None:
                    if not any_in_span:
                        fp_total += n_est
                    continue

                cost = dist_full[:, keep]
                gated_cost = np.where(cost <= gate_m, cost, 1e6)
                r_ind, c_ind = linear_sum_assignment(gated_cost)

                matched_count = 0
                for r_i, c_i in zip(r_ind, c_ind):
                    if cost[r_i, c_i] <= gate_m:
                        matched_count += 1
                        matched_gt_times[act_idx[r_i]].append(t_r)

                fp_total += n_est - matched_count

            for g_i, gt in enumerate(fast_gts):
                n_epochs = int(gt.ts_s.size)
                if n_epochs == 0:
                    continue
                m_times = np.asarray(sorted(matched_gt_times[g_i]), dtype=np.float64)
                if m_times.size == 0:
                    fn_total += n_epochs
                    continue
                idx = np.searchsorted(m_times, gt.ts_s)
                d_right = np.where(
                    idx < m_times.size,
                    np.abs(m_times[np.minimum(idx, m_times.size - 1)] - gt.ts_s),
                    np.inf,
                )
                d_left = np.where(
                    idx > 0,
                    np.abs(gt.ts_s - m_times[np.maximum(idx - 1, 0)]),
                    np.inf,
                )
                misses = int(np.sum(np.minimum(d_left, d_right) > recall_match_window_s))
                fn_total += misses
                tp_total += n_epochs - misses

        prec = tp_total / max(tp_total + fp_total, 1)
        rec = tp_total / max(tp_total + fn_total, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)

    return round(best_tau, 4)


def train_model_on_episodes(
    train_episodes: Sequence[IngestedEpisode],
    preprocess_cfg: Any,
    tracker_cfg: Any,
    *,
    postprocess_cfg: Optional[Any] = None,
    enable_track_postprocess: Optional[bool] = None,
    val_episode_ids: Sequence[str] = (),
    threshold_grid: Sequence[float] = DEFAULT_CONF_THRESHOLD_GRID,
) -> TrainedModelArtifact:
    """
    Fit pooled global and per-scenario sensor calibrations across E_train (preventing
    unconverged scenario entries from overwriting converged global entries) and sweep
    optimal_conf_threshold using v3.2 Pass A -> calibration -> Pass B -> Pass C ->
    Stage 3 -> Stage 3.5 postprocess_tracks identically to inference.
    """
    import stage2.preprocess as s2_pre
    from stage2.preprocess import sanitize_and_harmonize, score_and_mask_clutter
    from stage3.tracker import MultiTargetTracker, group_measurements_into_scans

    prune_fn = getattr(s2_pre, "prune_low_utility_outliers", None)

    postprocess_tracks_fn = None
    default_post_cfg_cls = None
    try:
        from stage3.postprocess import PostprocessConfig as _PostCfg, postprocess_tracks as _post_fn

        postprocess_tracks_fn = _post_fn
        default_post_cfg_cls = _PostCfg
    except Exception:
        pass

    if not train_episodes:
        raise ValueError("train_model_on_episodes requires at least one labeled training episode.")

    harmonized_by_ep: List[Tuple[IngestedEpisode, List[CanonicalMeasurement], Any]] = []
    per_episode_cals: List[Dict[str, SensorCalibrationParams]] = []
    per_scenario_cal_lists: Dict[int, List[Dict[str, SensorCalibrationParams]]] = defaultdict(list)

    unresolved_geoid_sources = {
        "disabled",
        "fallback_zero_missing_proj_grid",
        "not_needed_all_ellipsoidal",
    }

    origin_lats: List[float] = []
    origin_lons: List[float] = []
    origin_alts: List[float] = []

    for ep in train_episodes:
        origin_lats.append(float(ep.frame.origin_lat_deg))
        origin_lons.append(float(ep.frame.origin_lon_deg))
        origin_alts.append(float(ep.frame.origin_alt_m))

        non_empty_gts = ep.non_empty_gt_tracks
        if not non_empty_gts:
            continue
        cloned_raw = [_clone_measurement_for_training(m) for m in ep.measurements]
        meas_pass_a, pre_report = sanitize_and_harmonize(cloned_raw, ep.frame, cfg=preprocess_cfg)
        harmonized_by_ep.append((ep, meas_pass_a, pre_report))

        geoid_src = str(getattr(pre_report, "geoid_resolution_source", "disabled"))
        recorded_geoid_m = (
            getattr(pre_report, "geoid_undulation_used_m", None)
            if geoid_src not in unresolved_geoid_sources
            else None
        )
        n_msl_shifted = int(getattr(pre_report, "msl_adjusted_events", 0)) + int(
            getattr(pre_report, "sensor_msl_adjusted_events", 0)
        )
        if geoid_src in ("disabled", "fallback_zero_missing_proj_grid"):
            recorded_msl_flag: Optional[bool] = False
        elif geoid_src == "not_needed_all_ellipsoidal" or n_msl_shifted <= 0:
            recorded_msl_flag = None
        else:
            recorded_msl_flag = bool(getattr(preprocess_cfg, "apply_msl_to_wgs84", True))

        _, ep_cal = calibrate_sensors_against_gt(
            meas_pass_a,
            non_empty_gts,
            msl_harmonized=recorded_msl_flag,
            geoid_undulation_m=recorded_geoid_m,
        )
        if ep_cal:
            per_episode_cals.append(ep_cal)
            per_scenario_cal_lists[int(ep.scenario_id)].append(ep_cal)

    global_cal = pool_calibration_dicts(per_episode_cals)
    per_scenario_cal_raw: Dict[int, Dict[str, SensorCalibrationParams]] = {
        scen_id: pool_calibration_dicts(cals)
        for scen_id, cals in sorted(per_scenario_cal_lists.items())
    }

    # Resolve whether Stage 3.5 post-processing should execute during the tau_conf* sweep:
    # runs whenever postprocess_cfg is explicitly supplied, enable_track_postprocess is True,
    # or v3.2 Pass A/C flags are enabled on preprocess_cfg (keeping pure v3.1 legacy configs intact
    # unless Stage 3.5 is requested).
    if enable_track_postprocess is not None:
        run_stage35 = bool(enable_track_postprocess)
    elif postprocess_cfg is not None:
        run_stage35 = True
    else:
        run_stage35 = bool(
            getattr(preprocess_cfg, "enable_domain_gate", False)
            or getattr(preprocess_cfg, "enable_utility_pruning", False)
        )

    eff_post_cfg = postprocess_cfg
    if run_stage35 and eff_post_cfg is None and default_post_cfg_cls is not None:
        eff_post_cfg = default_post_cfg_cls()

    episode_emissions: List[Tuple[List[Tuple[int, float, np.ndarray]], List[_FastGTTrack]]] = []
    floor_ratio = float(getattr(tracker_cfg, "calibrated_r_floor_ratio", 0.75))

    for ep, meas_pass_a, pre_report in harmonized_by_ep:
        eff_cal = dict(global_cal)
        for ck, sp in per_scenario_cal_raw.get(int(ep.scenario_id), {}).items():
            gp = eff_cal.get(ck)
            if gp is None or sp.converged or not gp.converged:
                eff_cal[ck] = sp

        apply_calibration_to_measurements(
            meas_pass_a,
            eff_cal,
            only_significant=True,
            fill_missing_R=True,
            reported_r_floor_ratio=floor_ratio,
        )
        meas_pass_b, pre_report = score_and_mask_clutter(meas_pass_a, cfg=preprocess_cfg, report=pre_report)

        # Stage 2 Pass C: Low-Utility Outlier Pruning (aligned with CLI inference)
        meas_for_tracker = meas_pass_b
        if prune_fn is not None and bool(getattr(preprocess_cfg, "enable_utility_pruning", False)):
            friendly_serials = _extract_friendly_serials_from_episode(ep)
            try:
                prune_res = prune_fn(
                    meas_pass_b,
                    ep.frame,
                    cfg=preprocess_cfg,
                    cal_params=eff_cal,
                    friendly_serials=friendly_serials,
                    report=pre_report,
                )
            except TypeError:
                prune_res = prune_fn(
                    meas_pass_b,
                    cfg=preprocess_cfg,
                    friendly_serials=friendly_serials,
                    report=pre_report,
                )
            meas_for_tracker = prune_res[0] if isinstance(prune_res, tuple) else prune_res

        friendly_priors = getattr(ep, "friend_priors", None) or getattr(ep, "friendly_uas_priors", None)
        try:
            tracker = MultiTargetTracker(
                cfg=tracker_cfg,
                cal_params=eff_cal,
                friendly_priors=friendly_priors,
            )
        except TypeError:
            tracker = MultiTargetTracker(cfg=tracker_cfg, cal_params=eff_cal)

        scans = group_measurements_into_scans(
            meas_for_tracker,
            scan_window_ns=getattr(tracker_cfg, "scan_window_ns", 25_000_000),
        )

        extracted_samples: List[Tuple[int, float, np.ndarray]] = []
        can_use_stage35 = (
            run_stage35
            and postprocess_tracks_fn is not None
            and hasattr(tracker, "export_track_fragments")
        )
        has_native_api = hasattr(tracker, "collect_native_scan_emissions")

        for scan_ts_ns, scan_batch in scans:
            tracker.process_scan(scan_batch)
            if not can_use_stage35 and not has_native_api:
                for smp in tracker.sample_active_tracks(scan_ts_ns):
                    pos = _extract_sample_pos_neu(smp, ep.frame)
                    if pos is not None:
                        extracted_samples.append((scan_ts_ns, _extract_sample_uas_confidence(smp), pos))

        if hasattr(tracker, "finish"):
            tracker.finish()

        if can_use_stage35 and postprocess_tracks_fn is not None:
            raw_fragments = tracker.export_track_fragments()
            pp_sig = inspect.signature(postprocess_tracks_fn)
            pp_params = pp_sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in pp_params.values())
            pp_kw: Dict[str, Any] = {}
            if accepts_var_kw or "raw_measurements" in pp_params:
                pp_kw["raw_measurements"] = meas_for_tracker
            if accepts_var_kw or "cfg" in pp_params:
                pp_kw["cfg"] = eff_post_cfg
            if accepts_var_kw or "imm_params" in pp_params:
                pp_kw["imm_params"] = getattr(tracker_cfg, "imm", None)
            if accepts_var_kw or "time_interpolation" in pp_params:
                pp_kw["time_interpolation"] = False
            if accepts_var_kw or "tracker_cfg" in pp_params:
                pp_kw["tracker_cfg"] = tracker_cfg
            if accepts_var_kw or "frame" in pp_params:
                pp_kw["frame"] = ep.frame
            if accepts_var_kw or "cal_params" in pp_params:
                pp_kw["cal_params"] = eff_cal
            post_res = postprocess_tracks_fn(raw_fragments, **pp_kw)
            surviving_frags = post_res[0] if isinstance(post_res, tuple) else post_res
            for frag in surviving_frags:
                if hasattr(frag, "to_native_emissions"):
                    for nsmp in frag.to_native_emissions():
                        pos = _extract_sample_pos_neu(nsmp, ep.frame)
                        if pos is not None:
                            ts_val = int(getattr(nsmp, "timestamp_ns", 0))
                            extracted_samples.append((ts_val, _extract_sample_uas_confidence(nsmp), pos))
                else:
                    ts_arr = getattr(frag, "timestamps_ns", [])
                    st_arr = getattr(frag, "states_7d", [])
                    frag_conf = _extract_sample_uas_confidence(frag)
                    for ts_val, x_vec in zip(ts_arr, st_arr):
                        vec = np.asarray(x_vec, dtype=np.float64).ravel()
                        if vec.size >= 3 and np.all(np.isfinite(vec[:3])):
                            extracted_samples.append((int(ts_val), frag_conf, vec[:3]))
        elif has_native_api:
            for nsmp in tracker.collect_native_scan_emissions():
                pos = _extract_sample_pos_neu(nsmp, ep.frame)
                if pos is not None:
                    ts_val = int(getattr(nsmp, "timestamp_ns", 0))
                    extracted_samples.append((ts_val, _extract_sample_uas_confidence(nsmp), pos))

        non_empty_gts = ep.non_empty_gt_tracks
        ep_t0 = min(int(gt.df["timestamp_ns"].iloc[0]) for gt in non_empty_gts)
        fast_gts = [_FastGTTrack(gt, t0_ns=ep_t0) for gt in non_empty_gts]
        episode_emissions.append((extracted_samples, fast_gts))

    grid_list = [float(x) for x in threshold_grid]
    opt_tau = _sweep_optimal_confidence_threshold_native(episode_emissions, grid_list)

    train_ids = [ep.episode_id for ep in train_episodes]
    val_ids = list(val_episode_ids)
    pre_cfg_dict = asdict(preprocess_cfg) if hasattr(preprocess_cfg, "__dataclass_fields__") else {}
    trk_cfg_dict = asdict(tracker_cfg) if hasattr(tracker_cfg, "__dataclass_fields__") else {}
    post_cfg_dict = (
        asdict(eff_post_cfg)
        if (eff_post_cfg is not None and hasattr(eff_post_cfg, "__dataclass_fields__"))
        else {}
    )
    train_origin_prior: Optional[Tuple[float, float, float]] = (
        (
            round(float(np.median(origin_lats)), 7),
            round(float(np.median(origin_lons)), 7),
            round(float(np.median(origin_alts)), 3),
        )
        if origin_lats
        else None
    )

    artifact_fields = {f.name: f for f in fields(TrainedModelArtifact)}
    global_serialized_as_obj = dict(global_cal)
    global_serialized_as_dict = {k: asdict(v) for k, v in global_cal.items()}
    per_scen_str_obj = {str(k): v for k, v in per_scenario_cal_raw.items()}
    per_scen_str_dict = {str(k): {ck: asdict(cv) for ck, cv in v.items()} for k, v in per_scenario_cal_raw.items()}

    kwargs: Dict[str, Any] = {}
    if "train_episode_ids" in artifact_fields:
        kwargs["train_episode_ids"] = train_ids
    if "val_episode_ids" in artifact_fields:
        kwargs["val_episode_ids"] = val_ids
    if "global_cal_params" in artifact_fields:
        ann = str(artifact_fields["global_cal_params"].type)
        kwargs["global_cal_params"] = (
            global_serialized_as_obj if "SensorCalibrationParams" in ann else global_serialized_as_dict
        )
    if "per_scenario_cal_params" in artifact_fields:
        ann_ps = str(artifact_fields["per_scenario_cal_params"].type)
        kwargs["per_scenario_cal_params"] = (
            per_scen_str_obj if "SensorCalibrationParams" in ann_ps else per_scen_str_dict
        )
    if "optimal_conf_threshold" in artifact_fields:
        kwargs["optimal_conf_threshold"] = float(opt_tau)
    if "threshold_grid" in artifact_fields:
        kwargs["threshold_grid"] = grid_list
    if "train_origin_lla_prior" in artifact_fields:
        kwargs["train_origin_lla_prior"] = train_origin_prior
    for pre_field_name in ("preprocess_config", "preprocess_cfg"):
        if pre_field_name in artifact_fields:
            kwargs[pre_field_name] = pre_cfg_dict
    for trk_field_name in ("tracker_config", "tracker_cfg"):
        if trk_field_name in artifact_fields:
            kwargs[trk_field_name] = trk_cfg_dict
    for post_field_name in ("postprocess_config", "postprocess_cfg"):
        if post_field_name in artifact_fields:
            kwargs[post_field_name] = post_cfg_dict

    return TrainedModelArtifact(**kwargs)