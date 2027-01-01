#!/usr/bin/env python3
"""
Project Meridian v3.2 — Track-Connection Algorithm Benchmark & Track-Duration Inverse CDF Tool.

Benchmarks 4 post-tracking (Stage 3.5) track-connection algorithms/criteria on identical
Stage 3 TrackFragment pools and sweeps `min_track_duration_s` / `min_track_hits`:

  1. baseline_cv_greedy:
       Current v3.2-style baseline: hard spatial gate (default 450 m), greedy chronological
       linking, constant-velocity bridge RMSE <= 45 m.
  2. two_filter_glrt_hungarian:
       ALL positive-time-gap pairs (0 < t_b0 - t_a1 <= max_gap_s; no tight spatial cutoff,
       optional physics envelope). Fast exact linear-Gaussian two-filter midpoint compatibility
       (6D pos+vel Mahalanobis d2 ~ chi2_6) -> a-posteriori joint 6D RTS raw-measurement check
       (GLRT LLR + boundary normalized residual) -> exact global 1-to-1 DAG path cover via
       split-graph bipartite matching (Hungarian / sparse min-weight matching).
  3. dag_aposteriori_rts_pathcover:
       ALL positive-time-gap pairs scored DIRECTLY a posteriori by running the joint 6D Kalman-RTS
       smoother on Z_A union Z_B (no pre-filter spatial cutoff unless --max-phys-speed-mps > 0).
       Solved globally on the time-ordered DAG via split-graph bipartite matching, followed by
       full-chain a-posteriori RTS verification and recursive worst-seam splitting.
  4. iter_aposteriori_chain_merge:
       Iterative multi-hop a-posteriori merger: repeatedly merges the highest-GLRT compatible
       pair (C_i, C_j), refits the full RTS smoother over Z_{C_i} union Z_{C_j}, and re-scores
       the merged chain against remaining fragments (handles 3+ fragment maneuvers/curvature).

Also reports exact empirical Inverse CDF (Survival / CCDF: count >= tau and P(D >= tau))
of track durations (and hit counts) for:
  - Ground-truth Dronetag tracks (when labeled)
  - Pre-stitch Stage 3 fragments
  - Post-stitch chains (before short-track pruning)
  - Pruned short tracks
  - Surviving tracks

Run from top-level folder:
    python cuas_pipeline/benchmark_track_stitching.py --input "Testing datasets" --out-dir stitch_bench
    # Cache fragments once, then iterate quickly on thresholds/algorithms:
    python cuas_pipeline/benchmark_track_stitching.py --input "Testing datasets" --cache-fragments fragments_cache.pkl
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from stage1.calibrate import (
        apply_calibration_to_measurements,
        train_model_on_episodes,
    )
    from stage1.ingest import (
        discover_episodes,
        ingest_episode,
        split_labeled_episodes,
    )
    from stage1.models import CanonicalMeasurement, MeasurementType
    from stage2.preprocess import (
        PreprocessConfig,
        normalize_friendly_serial,
        prune_low_utility_outliers,
        sanitize_and_harmonize,
        score_and_mask_clutter,
    )
    from stage3.tracker import (
        MultiTargetTracker,
        TrackerConfig,
        group_measurements_into_scans,
    )
    _PIPELINE_IMPORTS_OK = True
except Exception:
    _PIPELINE_IMPORTS_OK = False


DEFAULT_DUR_GRID_S: Tuple[float, ...] = (0.0, 2.0, 4.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0, 300.0)
ALL_ALGORITHMS: Tuple[str, ...] = (
    "baseline_cv_greedy",
    "two_filter_glrt_hungarian",
    "dag_aposteriori_rts_pathcover",
    "iter_aposteriori_chain_merge",
)

_EMPTY_ATTR_TOKENS = frozenset({"", "unknown", "not applicable", "n/a", "na", "none", "null", "nan"})
_DEFAULT_R_VAR: Dict[str, np.ndarray] = {
    "pos_3d": np.array([15.0**2, 15.0**2, 20.0**2]),
    "pos_3d_vel_3d": np.array([15.0**2, 15.0**2, 20.0**2, 3.0**2, 3.0**2, 3.0**2]),
    "pos_3d_vel_2d": np.array([15.0**2, 15.0**2, 20.0**2, 3.0**2, 3.0**2]),
    "pos_2d": np.array([25.0**2, 25.0**2]),
    "spherical_3d": np.array([25.0**2, np.deg2rad(2.0)**2, np.deg2rad(2.0)**2]),
    "polar_2d": np.array([25.0**2, np.deg2rad(3.0)**2]),
    "bearing_1d": np.array([np.deg2rad(4.0)**2]),
}


def _wrap_angle(rad: float) -> float:
    return float((rad + math.pi) % (2.0 * math.pi) - math.pi)


def _ensure_spd(mat: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, floor)
    out = (eigvecs * eigvals) @ eigvecs.T
    return 0.5 * (out + out.T)


def _safe_cholesky_solve(S: np.ndarray, rhs: np.ndarray) -> Tuple[np.ndarray, float]:
    """Solve S x = rhs and return (x, log_det_S) with SPD stabilization."""
    S_spd = _ensure_spd(S, floor=1e-8)
    c, lower = cho_factor(S_spd, lower=True, check_finite=False)
    x = cho_solve((c, lower), rhs, check_finite=False)
    log_det = float(2.0 * np.sum(np.log(np.diag(c))))
    return x, log_det


def _meas_type_str(m: Any) -> str:
    mt = getattr(m, "meas_type", "")
    return str(mt.value if hasattr(mt, "value") else mt).lower()


def _is_frozen_hold(m: Any) -> bool:
    flags = getattr(m, "preprocess_flags", ()) or ()
    if "is_frozen_hold" in flags:
        return True
    meta = getattr(m, "metadata", None)
    return bool(isinstance(meta, dict) and meta.get("is_frozen_hold"))


def _trusts_velocity(m: Any) -> bool:
    meta = getattr(m, "metadata", None)
    if isinstance(meta, dict) and meta.get("trust_reported_velocity") is False:
        return False
    cid = str(getattr(m, "canonical_sensor_id", None) or getattr(m, "sensor_id", "") or "").upper()
    return cid != "VKYY"


def _effective_obs_and_R(m: Any, frozen_r_inflation: float = 9.0) -> Optional[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Extract (meas_type_str, z_vec, R_mat, sensor_neu) for kinematic smoothing, masking untrusted
    VKYY velocities and inflating frozen-hold R once if not already scaled.
    """
    mt = _meas_type_str(m)
    if mt == "metadata_only" or mt not in _DEFAULT_R_VAR:
        return None
    z = np.asarray(getattr(m, "z", []), dtype=np.float64).ravel()
    if z.size == 0 or not np.all(np.isfinite(z)):
        return None
    s_neu = np.asarray(getattr(m, "sensor_neu", [np.nan, np.nan, np.nan]), dtype=np.float64).ravel()[:3]
    if mt in ("spherical_3d", "polar_2d", "bearing_1d") and (s_neu.size < 3 or not np.all(np.isfinite(s_neu))):
        return None

    R_raw = getattr(m, "R", None)
    if R_raw is not None and np.asarray(R_raw).shape == (z.size, z.size):
        R = _ensure_spd(np.asarray(R_raw, dtype=np.float64), floor=1e-6)
        rep_stds = getattr(m, "reported_stds", None)
        if _is_frozen_hold(m) and frozen_r_inflation > 1.0:
            needs_scale = True
            if rep_stds is not None and np.asarray(rep_stds).shape == (z.size,):
                fin = np.isfinite(rep_stds) & (np.asarray(rep_stds) > 0.0)
                if np.all(fin):
                    rep_tr = float(np.sum(np.asarray(rep_stds, dtype=np.float64) ** 2))
                    if rep_tr > 1e-12 and (float(np.trace(R)) / rep_tr) >= 0.8:
                        meta = getattr(m, "metadata", None)
                        if isinstance(meta, dict) and float(meta.get("r_inflation_factor", 1.0)) > 1.0:
                            needs_scale = False
            if needs_scale:
                R = R * float(frozen_r_inflation)
    else:
        default_var = _DEFAULT_R_VAR[mt].copy()
        if len(default_var) != z.size:
            default_var = np.full(z.size, 25.0**2, dtype=np.float64)
        rep_stds = getattr(m, "reported_stds", None)
        if rep_stds is not None and np.asarray(rep_stds).shape == (z.size,):
            rs = np.asarray(rep_stds, dtype=np.float64)
            fin = np.isfinite(rs) & (rs > 0.0)
            merged = np.where(fin, np.maximum(rs**2, default_var * 0.16), default_var)
            R = np.diag(merged)
        else:
            R = np.diag(default_var)
        if _is_frozen_hold(m) and frozen_r_inflation > 1.0:
            R = R * float(frozen_r_inflation)

    # Drop untrusted velocity components (e.g. Charlie_VKYY 0.0 m/s) down to POS_3D
    if mt in ("pos_3d_vel_3d", "pos_3d_vel_2d") and not _trusts_velocity(m):
        mt = "pos_3d"
        z = z[:3].copy()
        R = R[:3, :3].copy()

    return mt, z, R, s_neu


def _cv_F_Q(dt: float, sigma_a_h: float, sigma_a_v: float) -> Tuple[np.ndarray, np.ndarray]:
    """6D constant-velocity transition matrix F(dt) and white-noise acceleration Q(dt)."""
    F = np.eye(6, dtype=np.float64)
    F[0, 3] = dt
    F[1, 4] = dt
    F[2, 5] = dt

    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    Q = np.zeros((6, 6), dtype=np.float64)
    for idx, sa in ((0, sigma_a_h), (1, sigma_a_h), (2, sigma_a_v)):
        q = sa * sa
        Q[idx, idx] = 0.25 * dt4 * q
        Q[idx, idx + 3] = 0.5 * dt3 * q
        Q[idx + 3, idx] = 0.5 * dt3 * q
        Q[idx + 3, idx + 3] = dt2 * q
    return F, Q


def _linearize_meas(
    x: np.ndarray,
    mt: str,
    z: np.ndarray,
    s_neu: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (innovation y = z - h(x), Jacobian H) for 6D state [n, e, u, vn, ve, vu]."""
    if mt == "pos_3d":
        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        return z - x[:3], H
    if mt == "pos_3d_vel_3d":
        H = np.eye(6, dtype=np.float64)
        return z - x, H
    if mt == "pos_3d_vel_2d":
        H = np.zeros((5, 6), dtype=np.float64)
        H[:5, :5] = np.eye(5, dtype=np.float64)
        return z - x[:5], H
    if mt == "pos_2d":
        H = np.zeros((2, 6), dtype=np.float64)
        H[0, 0] = H[1, 1] = 1.0
        return z - x[:2], H

    dn = float(x[0] - s_neu[0])
    de = float(x[1] - s_neu[1])
    du = float(x[2] - s_neu[2])
    rh2 = max(dn * dn + de * de, 1e-4)
    rh = math.sqrt(rh2)
    r2 = max(rh2 + du * du, 1e-4)
    r = math.sqrt(r2)
    az_pred = math.atan2(de, dn)

    if mt == "bearing_1d":
        H = np.zeros((1, 6), dtype=np.float64)
        H[0, 0] = -de / rh2
        H[0, 1] = dn / rh2
        return np.array([_wrap_angle(float(z[0]) - az_pred)], dtype=np.float64), H

    if mt == "polar_2d":
        H = np.zeros((2, 6), dtype=np.float64)
        H[0, 0] = dn / r
        H[0, 1] = de / r
        H[0, 2] = du / r
        H[1, 0] = -de / rh2
        H[1, 1] = dn / rh2
        innov = np.array([float(z[0]) - r, _wrap_angle(float(z[1]) - az_pred)], dtype=np.float64)
        return innov, H

    # spherical_3d
    el_pred = math.atan2(du, rh)
    H = np.zeros((3, 6), dtype=np.float64)
    H[0, 0] = dn / r
    H[0, 1] = de / r
    H[0, 2] = du / r
    H[1, 0] = -de / rh2
    H[1, 1] = dn / rh2
    H[2, 0] = -(dn * du) / (r2 * rh)
    H[2, 1] = -(de * du) / (r2 * rh)
    H[2, 2] = rh / r2
    innov = np.array(
        [float(z[0]) - r, _wrap_angle(float(z[1]) - az_pred), _wrap_angle(float(z[2]) - el_pred)],
        dtype=np.float64,
    )
    return innov, H


@dataclass
class StitchConfig:
    max_gap_s: float = 15.0
    max_overlap_s: float = 0.0
    # Baseline-only tight spatial gate
    baseline_max_dist_m: float = 450.0
    baseline_fit_rmse_m: float = 45.0
    # Generous physics-only pre-guard (set 0.0 to test literally ALL positive-time-gap pairs)
    max_phys_speed_mps: float = 0.0
    # 6D CV RTS smoother process noise (m/s^2)
    sigma_a_h_mps2: float = 3.0
    sigma_a_v_mps2: float = 1.5
    # Two-filter midpoint compatibility gate (chi2_6 quantile; 22.46 = 99.9%, 16.81 = 99%)
    two_filter_chi2_6: float = 22.46
    # A-posteriori joint smoother compatibility criteria
    aposteriori_max_norm_rmse: float = 2.0        # sqrt(mean(r^T R^{-1} r / m)) across chain
    aposteriori_max_boundary_rmse_m: float = 55.0 # 3D pos residual RMSE near seam (last 3 of A, first 3 of B)
    aposteriori_max_pos_rmse_m: float = 55.0      # overall 3D pos smoothed residual RMSE
    aposteriori_min_glrt_llr: float = 0.0         # LLR threshold for accepting A -> B merge
    # Dimension-invariant Bayesian H0 birth covariance (local patch vs. continuation of A)
    birth_sigma_h_m: float = 500.0                # horizontal position birth std (m)
    birth_sigma_v_m: float = 200.0                # vertical altitude birth std (m)
    birth_sigma_vh_mps: float = 30.0              # horizontal velocity birth std (m/s)
    birth_sigma_vv_mps: float = 10.0              # vertical velocity birth std (m/s)
    p_surv_per_s: float = 0.96                    # continuation probability decay per gap second
    # Anti-clutter / identity guards
    block_high_clutter_stitch: bool = True
    max_mean_clutter_prior: float = 0.55
    veto_conflicting_class: bool = True
    # Short-track pruning parameters
    min_track_duration_s: float = 4.0
    min_track_hits: int = 4
    coop_min_duration_s: float = 1.0
    coop_min_hits: int = 2
    frozen_r_inflation: float = 9.0
    # Iterative beam/merge limit
    max_iter_merges: int = 2000


@dataclass
class SimpleFragment:
    """Lightweight, picklable fragment representation for fast multi-algorithm benchmarking."""
    track_uuid: str
    timestamps_ns: np.ndarray           # (T,) int64 sorted
    states_7d: np.ndarray               # (T, 7) [n, e, u, vn, ve, vu, omega]
    covs_7d: np.ndarray                 # (T, 7, 7)
    measurements: List[Any] = field(default_factory=list)
    confirmed: bool = True
    is_cooperative: bool = False
    hit_count: int = 0
    classification: str = "Unknown"
    identity: str = "Unknown"
    serial_number: str = "Unknown"
    uas_confidence: float = 0.5
    mean_clutter_prior: float = 0.25
    sensor_keys: Set[str] = field(default_factory=set)
    raw_object_ids: Set[str] = field(default_factory=set)
    # Cached raw parsed obs tuples: (ts_ns, mt, z, R, s_neu)
    _parsed_obs: Optional[List[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray]]] = field(default=None, repr=False)

    @property
    def t_start_ns(self) -> int:
        return int(self.timestamps_ns[0])

    @property
    def t_end_ns(self) -> int:
        return int(self.timestamps_ns[-1])

    @property
    def duration_s(self) -> float:
        return float((self.t_end_ns - self.t_start_ns) * 1e-9) if self.timestamps_ns.size >= 2 else 0.0

    @property
    def effective_hits(self) -> int:
        if self.hit_count > 0:
            return int(self.hit_count)
        return int(max(len(self.measurements), len(self.timestamps_ns)))


def _convert_stage3_fragment(tf: Any) -> SimpleFragment:
    """Convert a stage3.postprocess.TrackFragment into a picklable SimpleFragment."""
    ts = np.asarray(getattr(tf, "timestamps_ns"), dtype=np.int64)
    st = np.asarray(getattr(tf, "states_7d"), dtype=np.float64).reshape(-1, 7)
    cv = np.asarray(getattr(tf, "covs_7d"), dtype=np.float64).reshape(-1, 7, 7)
    order = np.argsort(ts, kind="mergesort")
    ts, st, cv = ts[order], st[order], cv[order]

    attrs = getattr(tf, "attrs", None)
    attr_state = getattr(tf, "attr_state", None)
    meas = list(getattr(tf, "measurements", []) or [])
    non_frozen_hits = sum(1 for m in meas if not _is_frozen_hold(m))
    mean_cp = (
        float(getattr(attr_state, "mean_clutter_prior", 0.25))
        if attr_state is not None
        else float(np.mean([getattr(m, "clutter_prior", 0.25) for m in meas]) if meas else 0.25)
    )
    return SimpleFragment(
        track_uuid=str(getattr(tf, "track_uuid")),
        timestamps_ns=ts,
        states_7d=st,
        covs_7d=cv,
        measurements=meas,
        confirmed=bool(getattr(tf, "confirmed", True)),
        is_cooperative=bool(getattr(tf, "is_cooperative", False)),
        hit_count=int(non_frozen_hits if non_frozen_hits > 0 else len(ts)),
        classification=str(getattr(attrs, "classification", "Unknown")) if attrs is not None else "Unknown",
        identity=str(getattr(attrs, "identity", "Unknown")) if attrs is not None else "Unknown",
        serial_number=str(getattr(attrs, "serial_number", "Unknown")) if attrs is not None else "Unknown",
        uas_confidence=float(getattr(tf, "uas_confidence", getattr(attrs, "uas_confidence", 0.5))),
        mean_clutter_prior=mean_cp,
        sensor_keys=set(getattr(tf, "sensor_keys", ()) or ()),
        raw_object_ids=set(getattr(tf, "raw_object_ids", ()) or ()),
    )


def _get_parsed_obs(
    frag: SimpleFragment,
    frozen_r_inflation: float = 9.0,
) -> List[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Extract sorted kinematic observations from a fragment's raw measurements; if a fragment
    carries no raw measurements, synthesize 6D state observations from states_7d/covs_7d.
    """
    if frag._parsed_obs is not None:
        return frag._parsed_obs

    parsed: List[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for m in frag.measurements:
        if isinstance(m, tuple) and len(m) == 5:
            parsed.append(m)
            continue
        res = _effective_obs_and_R(m, frozen_r_inflation=frozen_r_inflation)
        if res is not None:
            mt, z, R, s_neu = res
            parsed.append((int(getattr(m, "timestamp_ns")), mt, z, R, s_neu))

    if not parsed:
        for k in range(len(frag.timestamps_ns)):
            parsed.append((
                int(frag.timestamps_ns[k]),
                "pos_3d_vel_3d",
                frag.states_7d[k, :6].copy(),
                _ensure_spd(frag.covs_7d[k, :6, :6], floor=1.0),
                np.zeros(3, dtype=np.float64),
            ))

    parsed.sort(key=lambda item: item[0])
    frag._parsed_obs = parsed
    return parsed


@dataclass
class SmoothFitResult:
    timestamps_ns: np.ndarray
    xs_smooth: np.ndarray            # (T, 6)
    Ps_smooth: np.ndarray            # (T, 6, 6)
    total_log_lik: float             # sum of predictive log-likelihoods over all steps
    tail_log_lik: float              # sum of predictive log-likelihoods excluding step 0
    norm_resid_rmse: float           # sqrt(mean(r_k^T R_k^{-1} r_k / m_k))
    pos_rmse_m: float                # overall 3D position smoothed residual RMSE (Cartesian/polar)
    mean_nis: float                  # mean forward innovation NIS / m_k (skipping diffuse init)
    per_step_pos_err_m: np.ndarray   # (T,) 3D pos residual (NaN for bearing_1d)
    per_step_norm_r2: np.ndarray     # (T,) r^T R^{-1} r / m_k


def _run_cv_kf_rts(
    obs_list: Sequence[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray]],
    x0: np.ndarray,
    P0: np.ndarray,
    *,
    sigma_a_h: float = 3.0,
    sigma_a_v: float = 1.5,
    skip_first_ll: bool = False,
) -> SmoothFitResult:
    """
    Fast exact 6D constant-velocity Kalman-EKF forward filter + RTS backward smoother
    over heterogeneous measurement types (linear POS_*, linearized SPHERICAL/POLAR/BEARING).
    Returns smoothed trajectory, predictive log-likelihood, NIS, and smoothed residual RMSE.
    """
    n_obs = len(obs_list)
    if n_obs == 0:
        return SmoothFitResult(
            timestamps_ns=np.empty(0, dtype=np.int64),
            xs_smooth=np.empty((0, 6), dtype=np.float64),
            Ps_smooth=np.empty((0, 6, 6), dtype=np.float64),
            total_log_lik=0.0,
            tail_log_lik=0.0,
            norm_resid_rmse=0.0,
            pos_rmse_m=0.0,
            mean_nis=0.0,
            per_step_pos_err_m=np.empty(0, dtype=np.float64),
            per_step_norm_r2=np.empty(0, dtype=np.float64),
        )

    ts_arr = np.array([int(o[0]) for o in obs_list], dtype=np.int64)
    x_filt = np.empty((n_obs, 6), dtype=np.float64)
    P_filt = np.empty((n_obs, 6, 6), dtype=np.float64)
    x_pred = np.empty((n_obs, 6), dtype=np.float64)
    P_pred = np.empty((n_obs, 6, 6), dtype=np.float64)
    Fs: List[np.ndarray] = []

    I6 = np.eye(6, dtype=np.float64)
    x_cur = x0.copy()
    P_cur = _ensure_spd(P0.copy(), floor=1e-4)
    prev_ts = ts_arr[0]

    total_ll = 0.0
    tail_ll = 0.0
    nis_sum = 0.0
    nis_dof = 0

    for k, (ts_ns, mt, z, R, s_neu) in enumerate(obs_list):
        if k == 0:
            F_k = I6
            x_p = x_cur.copy()
            P_p = P_cur.copy()
        else:
            dt = max((int(ts_ns) - int(prev_ts)) * 1e-9, 0.0)
            F_k, Q_k = _cv_F_Q(dt, sigma_a_h, sigma_a_v)
            x_p = F_k @ x_cur
            P_p = _ensure_spd(F_k @ P_cur @ F_k.T + Q_k, floor=1e-6)
        Fs.append(F_k)
        x_pred[k] = x_p
        P_pred[k] = P_p

        innov, H = _linearize_meas(x_p, mt, z, s_neu)
        S = H @ P_p @ H.T + R
        S_inv_innov, log_det_S = _safe_cholesky_solve(S, innov)
        d2 = float(innov @ S_inv_innov)
        m_dim = int(innov.size)

        ll_k = -0.5 * (m_dim * math.log(2.0 * math.pi) + log_det_S + d2)
        if not (k == 0 and skip_first_ll):
            total_ll += ll_k
        if k >= 1:
            tail_ll += ll_k
            nis_sum += d2
            nis_dof += m_dim

        # Kalman gain K = P_p H^T S^{-1} using cho_solve
        S_inv_HP, _ = _safe_cholesky_solve(S, H @ P_p)
        K = S_inv_HP.T
        I_KH = I6 - K @ H
        x_cur = x_p + K @ innov
        P_cur = _ensure_spd(I_KH @ P_p @ I_KH.T + K @ R @ K.T, floor=1e-6)

        x_filt[k] = x_cur
        P_filt[k] = P_cur
        prev_ts = ts_ns

    # Rauch-Tung-Striebel backward pass
    xs_sm = x_filt.copy()
    Ps_sm = P_filt.copy()
    for k in range(n_obs - 2, -1, -1):
        F_next = Fs[k + 1]
        # Gain G_k = P_filt[k] F_{k+1}^T P_pred[k+1]^{-1}
        rhs = (P_filt[k] @ F_next.T).T
        inv_rhs, _ = _safe_cholesky_solve(P_pred[k + 1], rhs)
        G_k = inv_rhs.T
        xs_sm[k] = x_filt[k] + G_k @ (xs_sm[k + 1] - x_pred[k + 1])
        Ps_sm[k] = _ensure_spd(
            P_filt[k] + G_k @ (Ps_sm[k + 1] - P_pred[k + 1]) @ G_k.T,
            floor=1e-6,
        )

    # Compute smoothed residuals against raw measurements
    per_pos_err = np.full(n_obs, np.nan, dtype=np.float64)
    per_norm_r2 = np.zeros(n_obs, dtype=np.float64)
    pos_sq_errs: List[float] = []
    norm_r2_sum = 0.0
    norm_dof = 0

    for k, (_, mt, z, R, s_neu) in enumerate(obs_list):
        r_vec, _ = _linearize_meas(xs_sm[k], mt, z, s_neu)
        R_inv_r, _ = _safe_cholesky_solve(R, r_vec)
        r2 = max(float(r_vec @ R_inv_r), 0.0)
        m_dim = int(r_vec.size)
        norm_r2_sum += r2
        norm_dof += m_dim
        per_norm_r2[k] = r2 / max(m_dim, 1)

        if mt in ("pos_3d", "pos_3d_vel_3d", "pos_3d_vel_2d"):
            pe = float(np.linalg.norm(r_vec[:3]))
            per_pos_err[k] = pe
            pos_sq_errs.append(pe * pe)
        elif mt == "pos_2d":
            pe = float(np.hypot(r_vec[0], r_vec[1]))
            per_pos_err[k] = pe
            pos_sq_errs.append(pe * pe)
        elif mt in ("spherical_3d", "polar_2d"):
            dr = float(r_vec[0])
            daz_m = float(z[0] * r_vec[1])
            del_m = float(z[0] * r_vec[2]) if mt == "spherical_3d" else 0.0
            pe = math.sqrt(dr * dr + daz_m * daz_m + del_m * del_m)
            per_pos_err[k] = pe
            pos_sq_errs.append(pe * pe)

    pos_rmse_m = math.sqrt(float(np.mean(pos_sq_errs))) if pos_sq_errs else 0.0
    norm_resid_rmse = math.sqrt(norm_r2_sum / max(norm_dof, 1)) if norm_dof > 0 else 0.0
    mean_nis = (nis_sum / max(nis_dof, 1)) if nis_dof > 0 else 0.0

    return SmoothFitResult(
        timestamps_ns=ts_arr,
        xs_smooth=xs_sm,
        Ps_smooth=Ps_sm,
        total_log_lik=float(total_ll),
        tail_log_lik=float(tail_ll),
        norm_resid_rmse=float(norm_resid_rmse),
        pos_rmse_m=float(pos_rmse_m),
        mean_nis=float(mean_nis),
        per_step_pos_err_m=per_pos_err,
        per_step_norm_r2=per_norm_r2,
    )


def _init_prior_from_fragment(frag: SimpleFragment) -> Tuple[np.ndarray, np.ndarray]:
    x0 = frag.states_7d[0, :6].copy()
    P0 = _ensure_spd(frag.covs_7d[0, :6, :6].copy(), floor=1.0)
    # Cap overly tight prior so RTS can adjust velocity cleanly across stitched seams
    diag_min = np.array([25.0, 25.0, 36.0, 4.0, 4.0, 2.0], dtype=np.float64)
    for d in range(6):
        if P0[d, d] < diag_min[d]:
            P0[d, d] = diag_min[d]
    return x0, _ensure_spd(P0, floor=1.0)


def _reverse_init_prior_from_fragment(frag: SimpleFragment) -> Tuple[np.ndarray, np.ndarray]:
    x_end = frag.states_7d[-1, :6].copy()
    P_end = _ensure_spd(frag.covs_7d[-1, :6, :6].copy(), floor=1.0)
    diag_min = np.array([25.0, 25.0, 36.0, 4.0, 4.0, 2.0], dtype=np.float64)
    for d in range(6):
        if P_end[d, d] < diag_min[d]:
            P_end[d, d] = diag_min[d]
    return x_end, _ensure_spd(P_end, floor=1.0)


def _two_filter_backward_start_state(
    frag: SimpleFragment,
    cfg: StitchConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate backward-filtered 6D state (x_B^-, P_B^-) at t_{B,0} by running the CV filter
    in reverse time from t_{B,end} back to t_{B,0} (exact linear-Gaussian two-filter formulation).
    """
    obs = _get_parsed_obs(frag, frozen_r_inflation=cfg.frozen_r_inflation)
    if len(obs) <= 1:
        x_end, P_end = _reverse_init_prior_from_fragment(frag)
        return x_end, P_end

    # Negate timestamps and flip velocity signs to run forward filter in reverse time
    t_ref = int(obs[-1][0])
    rev_obs: List[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for ts_ns, mt, z, R, s_neu in reversed(obs):
        t_rev = t_ref - int(ts_ns)
        z_rev = z.copy()
        if mt == "pos_3d_vel_3d":
            z_rev[3:6] = -z_rev[3:6]
        elif mt == "pos_3d_vel_2d":
            z_rev[3:5] = -z_rev[3:5]
        rev_obs.append((t_rev, mt, z_rev, R, s_neu))

    x_init_r = frag.states_7d[-1, :6].copy()
    x_init_r[3:6] = -x_init_r[3:6]
    _, P_init_r = _reverse_init_prior_from_fragment(frag)
    P_init_r = np.maximum(P_init_r, np.diag([25.0**2, 25.0**2, 35.0**2, 15.0**2, 15.0**2, 6.0**2]))
    P_init_r = _ensure_spd(0.5 * (P_init_r + P_init_r.T), floor=1.0)

    res = _run_cv_kf_rts(rev_obs, x_init_r, P_init_r, sigma_a_h=cfg.sigma_a_h_mps2, sigma_a_v=cfg.sigma_a_v_mps2)
    x_b = res.xs_smooth[-1].copy()
    x_b[3:6] = -x_b[3:6]
    P_b = res.Ps_smooth[-1].copy()
    # Flip position-velocity cross-covariance signs for un-reversed velocity
    P_b[:3, 3:6] = -P_b[:3, 3:6]
    P_b[3:6, :3] = -P_b[3:6, :3]
    return x_b, _ensure_spd(P_b, floor=1.0)


def _hard_attribute_veto(a: SimpleFragment, b: SimpleFragment, cfg: StitchConfig) -> bool:
    """Return True if fragments A and B are incompatible by identity/serial/class/clutter."""
    if cfg.block_high_clutter_stitch:
        if (not a.is_cooperative and a.mean_clutter_prior >= cfg.max_mean_clutter_prior) or (
            not b.is_cooperative and b.mean_clutter_prior >= cfg.max_mean_clutter_prior
        ):
            return True

    sn_a = a.serial_number.strip().upper()
    sn_b = b.serial_number.strip().upper()
    if sn_a.lower() not in _EMPTY_ATTR_TOKENS and sn_b.lower() not in _EMPTY_ATTR_TOKENS and sn_a != sn_b:
        return True

    id_a = a.identity.strip().lower()
    id_b = b.identity.strip().lower()
    if id_a in ("friendly", "hostile") and id_b in ("friendly", "hostile") and id_a != id_b:
        return True

    if cfg.veto_conflicting_class:
        cl_a = a.classification.strip().lower()
        cl_b = b.classification.strip().lower()
        if (
            cl_a in ("fixed wing uas", "rotary wing uas")
            and cl_b in ("fixed wing uas", "rotary wing uas")
            and cl_a != cl_b
        ):
            return True

    return False


def _two_filter_midpoint_d2(
    x_a_end: np.ndarray,
    P_a_end: np.ndarray,
    x_b_beg: np.ndarray,
    P_b_beg: np.ndarray,
    dt_gap_s: float,
    cfg: StitchConfig,
) -> float:
    """Exact 6D Mahalanobis distance between forward A and backward B propagated to gap midpoint."""
    half = 0.5 * max(dt_gap_s, 0.0)
    F_fwd, Q_half = _cv_F_Q(half, cfg.sigma_a_h_mps2, cfg.sigma_a_v_mps2)
    F_bwd, _ = _cv_F_Q(-half, cfg.sigma_a_h_mps2, cfg.sigma_a_v_mps2)
    xa_m = F_fwd @ x_a_end
    Pa_m = F_fwd @ P_a_end @ F_fwd.T + Q_half
    xb_m = F_bwd @ x_b_beg
    Pb_m = F_bwd @ P_b_beg @ F_bwd.T + Q_half
    diff = xa_m - xb_m
    S = Pa_m + Pb_m
    S_inv_d, _ = _safe_cholesky_solve(S, diff)
    return float(diff @ S_inv_d)


def _baseline_cv_bridge_rmse(a: SimpleFragment, b: SimpleFragment, cfg: StitchConfig) -> Tuple[bool, float, float]:
    """Current v3.2-style baseline: hard spatial gate + constant-velocity bridge RMSE."""
    dt_gap = (b.t_start_ns - a.t_end_ns) * 1e-9
    xa, va = a.states_7d[-1, :3], a.states_7d[-1, 3:6]
    xb, vb = b.states_7d[0, :3], b.states_7d[0, 3:6]
    mid_pred = 0.5 * ((xa + va * dt_gap) + (xb - vb * dt_gap))
    gap_dist = float(np.linalg.norm((xb - xa) - 0.5 * (va + vb) * dt_gap))
    if gap_dist > cfg.baseline_max_dist_m:
        return False, gap_dist, float("inf")

    t0 = a.t_start_ns
    ta = (a.timestamps_ns[-min(5, len(a.timestamps_ns)):] - t0) * 1e-9
    pa = a.states_7d[-min(5, len(a.states_7d)):, :3]
    tb = (b.timestamps_ns[:min(5, len(b.timestamps_ns))] - t0) * 1e-9
    pb = b.states_7d[:min(5, len(b.states_7d)), :3]
    ts_all = np.concatenate([ta, tb])
    ps_all = np.vstack([pa, pb])
    A_mat = np.column_stack([np.ones_like(ts_all), ts_all - ts_all.mean()])
    coef, _, _, _ = np.linalg.lstsq(A_mat, ps_all, rcond=None)
    resid = ps_all - A_mat @ coef
    rmse = math.sqrt(float(np.mean(np.sum(resid * resid, axis=1))))
    _ = mid_pred
    return (rmse <= cfg.baseline_fit_rmse_m), gap_dist, rmse


def _score_aposteriori_pair(
    a: SimpleFragment,
    b: SimpleFragment,
    cfg: StitchConfig,
    indiv_tail_ll_b: float,
    indiv_total_ll_a: float,
) -> Tuple[bool, float, SmoothFitResult, float]:
    """
    Fit joint 6D Kalman-RTS smoother across raw measurements of A union B and test
    a-posteriori compatibility:
      - GLRT LLR: L(Z_B | Z_A) - L(Z_{B,>0} | Z_{B,0}) + ln(p_surv^dt / beta_FA)
      - Boundary 3D smoothed residual RMSE across last 3 obs of A and first 3 obs of B
      - Overall normalized smoothed residual RMSE and 3D position RMSE
    """
    obs_a = _get_parsed_obs(a, frozen_r_inflation=cfg.frozen_r_inflation)
    obs_b = _get_parsed_obs(b, frozen_r_inflation=cfg.frozen_r_inflation)
    n_a = len(obs_a)
    obs_ab = obs_a + obs_b
    x0, P0 = _init_prior_from_fragment(a)
    # Match H1 diffuse init on A0 so L(Z_A) cancels identically with H0
    fit = _run_cv_kf_rts(
        obs_ab,
        x0,
        P0,
        sigma_a_h=cfg.sigma_a_h_mps2,
        sigma_a_v=cfg.sigma_a_v_mps2,
        skip_first_ll=True,
    )

    dt_gap = max((b.t_start_ns - a.t_end_ns) * 1e-9, 0.0)
    # Conditional log-likelihood L(Z_B | Z_A) = L(Z_A u Z_B) - L(Z_A)
    cond_ll_b_given_a = fit.total_log_lik - indiv_total_ll_a
    # Dimension-invariant H0 birth log-likelihood at B_0 (works identically for 1D/2D/3D/5D/6D!)
    _, mt_b0, z_b0, R_b0, s_neu_b0 = obs_b[0]
    x_b0_ref = b.states_7d[0, :6].copy()
    _, H_b0 = _linearize_meas(x_b0_ref, mt_b0, z_b0, s_neu_b0)
    P_birth = np.diag([
        cfg.birth_sigma_h_m ** 2,
        cfg.birth_sigma_h_m ** 2,
        cfg.birth_sigma_v_m ** 2,
        cfg.birth_sigma_vh_mps ** 2,
        cfg.birth_sigma_vh_mps ** 2,
        cfg.birth_sigma_vv_mps ** 2,
    ])
    S_h0 = _ensure_spd(H_b0 @ P_birth @ H_b0.T + R_b0, floor=1e-6)
    _, log_det_h0 = _safe_cholesky_solve(S_h0, np.zeros(z_b0.size, dtype=np.float64))
    ll_b0_h0 = -0.5 * (z_b0.size * math.log(2.0 * math.pi) + log_det_h0)
    p_surv = max(cfg.p_surv_per_s ** dt_gap, 1e-6)
    llr = (cond_ll_b_given_a - (ll_b0_h0 + indiv_tail_ll_b)) + math.log(p_surv)

    # Boundary RMSE across the seam (last 3 of A, first 3 of B)
    lo_idx = max(0, n_a - 3)
    hi_idx = min(len(obs_ab), n_a + 3)
    seam_errs = fit.per_step_pos_err_m[lo_idx:hi_idx]
    seam_fin = seam_errs[np.isfinite(seam_errs)]
    boundary_rmse_m = math.sqrt(float(np.mean(seam_fin * seam_fin))) if seam_fin.size > 0 else 0.0

    ok = (
        fit.norm_resid_rmse <= cfg.aposteriori_max_norm_rmse
        and fit.pos_rmse_m <= cfg.aposteriori_max_pos_rmse_m
        and boundary_rmse_m <= cfg.aposteriori_max_boundary_rmse_m
        and llr >= cfg.aposteriori_min_glrt_llr
    )
    return ok, float(llr), fit, float(boundary_rmse_m)


def _solve_dag_path_cover_bipartite(
    n_nodes: int,
    edges: Sequence[Tuple[int, int, float]],
) -> List[Tuple[int, int]]:
    """
    Find the globally maximum-total-score disjoint path cover on a DAG using exact
    split-graph bipartite assignment (each node has at most 1 outgoing and 1 incoming edge).
    `edges`: list of (u, v, score) with score > 0 and t_u_end < t_v_start.
    """
    if n_nodes <= 1 or not edges:
        return []

    BIG_NEG = 1e6
    cost = np.full((n_nodes, 2 * n_nodes), BIG_NEG, dtype=np.float64)
    for i in range(n_nodes):
        cost[i, n_nodes + i] = 0.0  # unmatched dummy edge = 0 cost
    for u, v, sc in edges:
        if sc > 0.0 and -sc < cost[u, v]:
            cost[u, v] = -float(sc)

    r_ind, c_ind = linear_sum_assignment(cost)
    chosen: List[Tuple[int, int]] = []
    for r, c in zip(r_ind, c_ind):
        if c < n_nodes and cost[r, c] < 0.0:
            chosen.append((int(r), int(c)))
    return chosen


def _build_chains_from_edges(n_nodes: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    succ: Dict[int, int] = {}
    has_pred: Set[int] = set()
    for u, v in edges:
        succ[u] = v
        has_pred.add(v)
    chains: List[List[int]] = []
    for u in range(n_nodes):
        if u not in has_pred:
            chain = [u]
            cur = u
            while cur in succ:
                nxt = succ[cur]
                if nxt in chain:
                    break
                chain.append(nxt)
                cur = nxt
            chains.append(chain)
    return chains


def _merge_fragment_chain(
    frags: Sequence[SimpleFragment],
    chain_idx: Sequence[int],
    cfg: StitchConfig,
    *,
    fit_override: Optional[SmoothFitResult] = None,
) -> SimpleFragment:
    """Merge an ordered chain of fragments into a single smoothed SimpleFragment."""
    members = [frags[i] for i in chain_idx]
    if len(members) == 1 and fit_override is None:
        return members[0]

    root = members[0]
    obs_union: List[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray]] = []
    raw_meas_union: List[Any] = []
    skeys: Set[str] = set()
    oids: Set[str] = set()
    is_coop = False
    hit_sum = 0
    best_cls = "Unknown"
    best_id = "Unknown"
    best_sn = "Unknown"
    max_conf = 0.0
    cp_w_sum = 0.0
    cp_w_tot = 0.0

    for f in members:
        obs_union.extend(_get_parsed_obs(f, frozen_r_inflation=cfg.frozen_r_inflation))
        raw_meas_union.extend(f.measurements)
        skeys |= f.sensor_keys
        oids |= f.raw_object_ids
        is_coop = is_coop or f.is_cooperative
        hit_sum += f.effective_hits
        w = max(f.effective_hits, 1)
        cp_w_sum += f.mean_clutter_prior * w
        cp_w_tot += w
        if f.uas_confidence > max_conf:
            max_conf = f.uas_confidence
        if best_cls.lower() in _EMPTY_ATTR_TOKENS and f.classification.lower() not in _EMPTY_ATTR_TOKENS:
            best_cls = f.classification
        if best_id.lower() in _EMPTY_ATTR_TOKENS and f.identity.lower() not in _EMPTY_ATTR_TOKENS:
            best_id = f.identity
        if best_sn.lower() in _EMPTY_ATTR_TOKENS and f.serial_number.lower() not in _EMPTY_ATTR_TOKENS:
            best_sn = f.serial_number

    obs_union.sort(key=lambda item: item[0])
    if fit_override is not None:
        fit = fit_override
    else:
        x0, P0 = _init_prior_from_fragment(root)
        fit = _run_cv_kf_rts(
            obs_union,
            x0,
            P0,
            sigma_a_h=cfg.sigma_a_h_mps2,
            sigma_a_v=cfg.sigma_a_v_mps2,
        )

    # Deduplicate timestamps keeping latest smoothed state
    uniq_ts, inv = np.unique(fit.timestamps_ns, return_index=False, return_inverse=True)
    n_u = len(uniq_ts)
    states_7d = np.zeros((n_u, 7), dtype=np.float64)
    covs_7d = np.zeros((n_u, 7, 7), dtype=np.float64)
    for k, ui in enumerate(inv):
        states_7d[ui, :6] = fit.xs_smooth[k]
        covs_7d[ui, :6, :6] = fit.Ps_smooth[k]
        covs_7d[ui, 6, 6] = 0.04

    # Slight multi-sensor corroboration lift matching AttributeFusionState intuition
    n_sens = max(len(skeys), 1)
    eff_conf = min(0.99 if (n_sens >= 2 or is_coop) else 0.86, max_conf)

    return SimpleFragment(
        track_uuid=root.track_uuid,
        timestamps_ns=uniq_ts.astype(np.int64),
        states_7d=states_7d,
        covs_7d=covs_7d,
        measurements=sorted(raw_meas_union, key=lambda m: int(getattr(m, "timestamp_ns", 0))),
        confirmed=any(f.confirmed for f in members),
        is_cooperative=is_coop,
        hit_count=hit_sum,
        classification=best_cls,
        identity=best_id,
        serial_number=best_sn,
        uas_confidence=float(eff_conf),
        mean_clutter_prior=float(cp_w_sum / max(cp_w_tot, 1.0)),
        sensor_keys=skeys,
        raw_object_ids=oids,
        _parsed_obs=obs_union,
    )


def _verify_and_split_chain(
    frags: Sequence[SimpleFragment],
    chain_idx: List[int],
    cfg: StitchConfig,
) -> Tuple[List[List[int]], int]:
    """
    A-posteriori full-chain RTS verification: if a multi-hop chain exhibits an inconsistent
    seam (boundary RMSE > aposteriori_max_boundary_rmse_m or chain norm RMSE > threshold),
    recursively split the chain at its worst seam.
    Returns (valid_subchains, n_splits).
    """
    if len(chain_idx) <= 1:
        return [chain_idx], 0

    obs_union: List[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray]] = []
    seam_offsets: List[int] = []
    for pos_i, fi in enumerate(chain_idx):
        obs_i = _get_parsed_obs(frags[fi], frozen_r_inflation=cfg.frozen_r_inflation)
        obs_union.extend(obs_i)
        if pos_i < len(chain_idx) - 1:
            seam_offsets.append(len(obs_union))

    x0, P0 = _init_prior_from_fragment(frags[chain_idx[0]])
    fit = _run_cv_kf_rts(obs_union, x0, P0, sigma_a_h=cfg.sigma_a_h_mps2, sigma_a_v=cfg.sigma_a_v_mps2)

    worst_seam_pos = -1
    worst_seam_rmse = 0.0
    for seam_i, off in enumerate(seam_offsets):
        lo = max(0, off - 3)
        hi = min(len(obs_union), off + 3)
        errs = fit.per_step_pos_err_m[lo:hi]
        fin = errs[np.isfinite(errs)]
        s_rmse = math.sqrt(float(np.mean(fin * fin))) if fin.size > 0 else 0.0
        if s_rmse > worst_seam_rmse:
            worst_seam_rmse = s_rmse
            worst_seam_pos = seam_i

    if worst_seam_pos >= 0 and (
        worst_seam_rmse > cfg.aposteriori_max_boundary_rmse_m
        or fit.norm_resid_rmse > cfg.aposteriori_max_norm_rmse * 1.15
    ):
        left, s1 = _verify_and_split_chain(frags, chain_idx[: worst_seam_pos + 1], cfg)
        right, s2 = _verify_and_split_chain(frags, chain_idx[worst_seam_pos + 1:], cfg)
        return left + right, s1 + s2 + 1

    return [chain_idx], 0


def _enumerate_positive_time_gap_pairs(
    frags: Sequence[SimpleFragment],
    cfg: StitchConfig,
    *,
    allow_small_overlap: bool = False,
) -> List[Tuple[int, int, float]]:
    """
    Enumerate ALL pairs (i, j) separated by small positive time gaps:
        0 < t_j_start - t_i_end <= max_gap_s
    (or -max_overlap_s <= gap <= max_gap_s when allow_small_overlap=True).
    NO tight spatial distance gate is applied here!
    """
    n = len(frags)
    order = sorted(range(n), key=lambda k: frags[k].t_start_ns)
    starts_ns = np.array([frags[k].t_start_ns for k in order], dtype=np.int64)
    min_gap_s = -cfg.max_overlap_s if allow_small_overlap else 1e-6
    max_gap_ns = int(round(cfg.max_gap_s * 1e9))
    min_gap_ns = int(round(min_gap_s * 1e9))

    pairs: List[Tuple[int, int, float]] = []
    for i in range(n):
        ti_end = frags[i].t_end_ns
        lo = int(np.searchsorted(starts_ns, ti_end + min_gap_ns, side="left"))
        hi = int(np.searchsorted(starts_ns, ti_end + max_gap_ns, side="right"))
        for pos in range(lo, hi):
            j = order[pos]
            if j == i:
                continue
            dt_s = (frags[j].t_start_ns - ti_end) * 1e-9
            if min_gap_s <= dt_s <= cfg.max_gap_s:
                if cfg.max_phys_speed_mps > 0.0:
                    dist_m = float(np.linalg.norm(frags[j].states_7d[0, :3] - frags[i].states_7d[-1, :3]))
                    if dist_m > cfg.max_phys_speed_mps * max(dt_s, 1.0) + 150.0:
                        continue
                pairs.append((i, j, float(dt_s)))
    return pairs


def _apply_short_track_pruning(
    chains: Sequence[SimpleFragment],
    min_duration_s: float,
    min_hits: int,
    *,
    coop_min_duration_s: float = 1.0,
    coop_min_hits: int = 2,
    friendly_serials: Optional[Set[str]] = None,
) -> Tuple[List[SimpleFragment], List[SimpleFragment]]:
    """Split chains into (surviving, pruned_short)."""
    fset = {s.strip().upper() for s in (friendly_serials or set()) if s.strip()}
    surviving: List[SimpleFragment] = []
    pruned: List[SimpleFragment] = []
    for tr in chains:
        is_coop_exempt = tr.is_cooperative or (tr.serial_number.strip().upper() in fset)
        req_dur = coop_min_duration_s if is_coop_exempt else min_duration_s
        req_hits = coop_min_hits if is_coop_exempt else min_hits
        if tr.duration_s + 1e-9 >= req_dur and tr.effective_hits >= req_hits:
            surviving.append(tr)
        else:
            pruned.append(tr)
    return surviving, pruned


def run_stitching_algorithm(
    fragments: Sequence[SimpleFragment],
    algorithm: str,
    cfg: StitchConfig,
    *,
    friendly_serials: Optional[Set[str]] = None,
) -> Tuple[List[SimpleFragment], Dict[str, Any]]:
    """
    Execute one of the 4 track-connection algorithms WITHOUT short-track pruning (so callers
    can sweep `min_track_duration_s` instantaneously on the post-stitch chains!).
    """
    if algorithm not in ALL_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm!r}. Choose from {ALL_ALGORITHMS}.")

    t0 = time.perf_counter()
    frags = list(fragments)
    n = len(frags)
    if n == 0:
        return [], {"runtime_s": 0.0, "n_pairs_time_eligible": 0, "n_pairs_aposteriori_tested": 0, "n_links_accepted": 0, "n_chain_splits": 0}

    # Precompute individual fragment forward/backward fits once per fragment
    indiv_total_ll = np.zeros(n, dtype=np.float64)
    indiv_tail_ll = np.zeros(n, dtype=np.float64)
    bwd_states: List[Tuple[np.ndarray, np.ndarray]] = []
    for i, f in enumerate(frags):
        obs_i = _get_parsed_obs(f, frozen_r_inflation=cfg.frozen_r_inflation)
        x0, P0 = _init_prior_from_fragment(f)
        res_i = _run_cv_kf_rts(obs_i, x0, P0, sigma_a_h=cfg.sigma_a_h_mps2, sigma_a_v=cfg.sigma_a_v_mps2, skip_first_ll=True)
        indiv_total_ll[i] = res_i.total_log_lik
        indiv_tail_ll[i] = res_i.tail_log_lik
        if algorithm == "two_filter_glrt_hungarian":
            bwd_states.append(_two_filter_backward_start_state(f, cfg))

    pairs = _enumerate_positive_time_gap_pairs(
        frags,
        cfg,
        allow_small_overlap=(algorithm == "baseline_cv_greedy" and cfg.max_overlap_s > 0.0),
    )
    n_time_eligible = len(pairs)
    n_aposteriori_tested = 0
    n_chain_splits = 0

    if algorithm == "baseline_cv_greedy":
        scored: List[Tuple[float, float, int, int]] = []
        for i, j, dt_s in pairs:
            if _hard_attribute_veto(frags[i], frags[j], cfg):
                continue
            ok, gap_dist, rmse = _baseline_cv_bridge_rmse(frags[i], frags[j], cfg)
            n_aposteriori_tested += 1
            if ok:
                scored.append((rmse, gap_dist, i, j))
        scored.sort(key=lambda t: (t[0], t[1]))
        used_out: Set[int] = set()
        used_in: Set[int] = set()
        accepted_edges: List[Tuple[int, int]] = []
        for _, _, i, j in scored:
            if i not in used_out and j not in used_in:
                used_out.add(i)
                used_in.add(j)
                accepted_edges.append((i, j))
        chains_idx = _build_chains_from_edges(n, accepted_edges)
        post_chains = [_merge_fragment_chain(frags, c, cfg) for c in chains_idx]

    elif algorithm == "two_filter_glrt_hungarian":
        scored_edges: List[Tuple[int, int, float]] = []
        for i, j, dt_s in pairs:
            if _hard_attribute_veto(frags[i], frags[j], cfg):
                continue
            x_a_end = frags[i].states_7d[-1, :6]
            P_a_end = _ensure_spd(frags[i].covs_7d[-1, :6, :6], floor=1.0)
            x_b_beg, P_b_beg = bwd_states[j]
            d2_2f = _two_filter_midpoint_d2(x_a_end, P_a_end, x_b_beg, P_b_beg, dt_s, cfg)
            if d2_2f > cfg.two_filter_chi2_6:
                continue
            n_aposteriori_tested += 1
            ok, llr, _, _ = _score_aposteriori_pair(frags[i], frags[j], cfg, indiv_tail_ll[j], indiv_total_ll[i])
            if ok:
                scored_edges.append((i, j, llr + 1e-3))

        accepted_edges = _solve_dag_path_cover_bipartite(n, scored_edges)
        raw_chains = _build_chains_from_edges(n, accepted_edges)
        final_chains_idx: List[List[int]] = []
        for c in raw_chains:
            sub_cs, sp = _verify_and_split_chain(frags, c, cfg)
            n_chain_splits += sp
            final_chains_idx.extend(sub_cs)
        post_chains = [_merge_fragment_chain(frags, c, cfg) for c in final_chains_idx]

    elif algorithm == "dag_aposteriori_rts_pathcover":
        scored_edges = []
        for i, j, _ in pairs:
            if _hard_attribute_veto(frags[i], frags[j], cfg):
                continue
            n_aposteriori_tested += 1
            ok, llr, _, _ = _score_aposteriori_pair(frags[i], frags[j], cfg, indiv_tail_ll[j], indiv_total_ll[i])
            if ok:
                scored_edges.append((i, j, llr + 1e-3))

        accepted_edges = _solve_dag_path_cover_bipartite(n, scored_edges)
        raw_chains = _build_chains_from_edges(n, accepted_edges)
        final_chains_idx = []
        for c in raw_chains:
            sub_cs, sp = _verify_and_split_chain(frags, c, cfg)
            n_chain_splits += sp
            final_chains_idx.extend(sub_cs)
        post_chains = [_merge_fragment_chain(frags, c, cfg) for c in final_chains_idx]

    else:  # iter_aposteriori_chain_merge
        active: Dict[int, SimpleFragment] = {i: frags[i] for i in range(n)}
        active_tot_ll: Dict[int, float] = {i: float(indiv_total_ll[i]) for i in range(n)}
        active_tail_ll: Dict[int, float] = {i: float(indiv_tail_ll[i]) for i in range(n)}
        bwd_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
            i: _two_filter_backward_start_state(frags[i], cfg) for i in range(n)
        }
        next_key = n

        # Cache candidate edge scores: (i, j) -> (llr, fit_res)
        edge_cache: Dict[Tuple[int, int], Tuple[float, SmoothFitResult]] = {}

        def _eval_pair(ki: int, kj: int) -> None:
            fa, fb = active[ki], active[kj]
            dt_s = (fb.t_start_ns - fa.t_end_ns) * 1e-9
            if not (1e-6 <= dt_s <= cfg.max_gap_s):
                return
            if cfg.max_phys_speed_mps > 0.0:
                dist_m = float(np.linalg.norm(fb.states_7d[0, :3] - fa.states_7d[-1, :3]))
                if dist_m > cfg.max_phys_speed_mps * max(dt_s, 1.0) + 150.0:
                    return
            if _hard_attribute_veto(fa, fb, cfg):
                return
            # Use generous 2-filter check (1.5x threshold) to keep iterative refit fast on huge episodes
            d2 = _two_filter_midpoint_d2(
                fa.states_7d[-1, :6],
                _ensure_spd(fa.covs_7d[-1, :6, :6], floor=1.0),
                bwd_cache[kj][0],
                bwd_cache[kj][1],
                dt_s,
                cfg,
            )
            if d2 > cfg.two_filter_chi2_6 * 1.5:
                return
            nonlocal n_aposteriori_tested
            n_aposteriori_tested += 1
            ok, llr, fit_res, _ = _score_aposteriori_pair(fa, fb, cfg, active_tail_ll[kj], active_tot_ll[ki])
            if ok:
                edge_cache[(ki, kj)] = (llr, fit_res)

        for i, j, _ in pairs:
            _eval_pair(i, j)

        merges_done = 0
        while edge_cache and merges_done < cfg.max_iter_merges:
            best_pair = max(edge_cache.items(), key=lambda kv: kv[1][0])[0]
            bi, bj = best_pair
            if bi not in active or bj not in active:
                edge_cache.pop(best_pair, None)
                continue
            _, best_fit = edge_cache[best_pair]
            merged = _merge_fragment_chain([active[bi], active[bj]], [0, 1], cfg, fit_override=best_fit)
            del active[bi], active[bj]
            del active_tot_ll[bi], active_tot_ll[bj]
            del active_tail_ll[bi], active_tail_ll[bj]
            del bwd_cache[bi], bwd_cache[bj]
            edge_cache = {k: v for k, v in edge_cache.items() if k[0] not in (bi, bj) and k[1] not in (bi, bj)}

            new_k = next_key
            next_key += 1
            active[new_k] = merged
            active_tot_ll[new_k] = float(best_fit.total_log_lik)
            active_tail_ll[new_k] = float(best_fit.tail_log_lik)
            bwd_cache[new_k] = _two_filter_backward_start_state(merged, cfg)
            merges_done += 1

            for other_k in list(active.keys()):
                if other_k == new_k:
                    continue
                _eval_pair(other_k, new_k)
                _eval_pair(new_k, other_k)

        post_chains = list(active.values())

    runtime_s = time.perf_counter() - t0
    meta = {
        "runtime_s": round(runtime_s, 4),
        "tracks_before_connections": int(n),
        "tracks_after_connections": int(len(post_chains)),
        "n_links_accepted": int(max(n - len(post_chains), 0)),
        "n_pairs_time_eligible": int(n_time_eligible),
        "n_pairs_aposteriori_tested": int(n_aposteriori_tested),
        "n_chain_splits": int(n_chain_splits),
    }
    return post_chains, meta


def compute_inverse_cdf(values: Sequence[float], grid: Sequence[float]) -> pd.DataFrame:
    """
    Compute empirical Inverse CDF (Survival / CCDF) at every threshold tau in `grid`:
      - count_ge: number of tracks with value >= tau
      - frac_ge:  P(value >= tau)
      - count_lt_pruned: number of tracks pruned if threshold = tau
      - frac_lt_pruned:  P(value < tau)
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    rows: List[Dict[str, Any]] = []
    for tau in grid:
        if n == 0:
            c_ge = 0
            f_ge = np.nan
        else:
            c_ge = int(np.sum(arr >= (float(tau) - 1e-9)))
            f_ge = float(c_ge / n)
        rows.append({
            "threshold": float(tau),
            "n_total": n,
            "count_ge": c_ge,
            "frac_ge": round(f_ge, 5) if np.isfinite(f_ge) else None,
            "count_lt_pruned": int(n - c_ge),
            "frac_lt_pruned": round(1.0 - f_ge, 5) if np.isfinite(f_ge) else None,
        })
    return pd.DataFrame(rows)


def evaluate_chains_against_gt_fast(
    surviving_chains: Sequence[SimpleFragment],
    gt_tracks: Sequence[Any],
    *,
    gate_m: float = 50.0,
    epoch_tol_s: float = 0.55,
    conf_threshold: float = 0.0,
) -> Dict[str, Any]:
    """
    Fast 1 Hz GT-epoch evaluator mirroring Project Meridian's native evaluation rules:
    matches surviving track emissions within +/-epoch_tol_s (0.55 s) and 3D gate_m (50.0 m)
    against Dronetag GT epochs, with >2.0 s GNSS dropout exemption for FP.
    """
    kept = [c for c in surviving_chains if c.uas_confidence + 1e-9 >= conf_threshold]
    gt_epochs: List[Tuple[int, int, np.ndarray]] = []  # (gt_idx, ts_ns, pos_neu)
    gt_windows: List[Tuple[int, int]] = []
    gt_gaps: List[List[Tuple[int, int]]] = []

    for gi, gt in enumerate(gt_tracks):
        df = gt.df
        if df.empty:
            continue
        ts = df["timestamp_ns"].to_numpy(dtype=np.int64)
        xyz = df[["n_m", "e_m", "u_m"]].to_numpy(dtype=np.float64)
        gt_windows.append((int(ts[0]), int(ts[-1])))
        gaps: List[Tuple[int, int]] = []
        if len(ts) >= 2:
            diffs = np.diff(ts)
            for idx in np.flatnonzero(diffs > 2_000_000_000):
                gaps.append((int(ts[idx]), int(ts[idx + 1])))
        gt_gaps.append(gaps)
        for k in range(len(ts)):
            gt_epochs.append((gi, int(ts[k]), xyz[k]))

    if not gt_epochs:
        return {"TP": 0, "FP": 0, "FN": 0, "Precision": np.nan, "Recall": np.nan, "F1": np.nan, "MOTA": np.nan, "IDSW": 0, "RMSE_3d_m": np.nan, "num_id_tracks": len(kept), "num_gt_tracks": 0}

    # Build per-track sorted timestamps & positions
    trk_ts: List[np.ndarray] = [c.timestamps_ns for c in kept]
    trk_xyz: List[np.ndarray] = [c.states_7d[:, :3] for c in kept]
    matched_sample_flags: List[np.ndarray] = [np.zeros(len(c.timestamps_ns), dtype=bool) for c in kept]

    # Collect unique GT timestamps (grouped 1 Hz epochs)
    by_gt_ts: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for gi, ts_ns, pos in gt_epochs:
        by_gt_ts.setdefault(ts_ns, []).append((gi, pos))

    tol_ns = int(round(epoch_tol_s * 1e9))
    tp = 0
    fn = 0
    idsw = 0
    last_trk_for_gt: Dict[int, int] = {}
    sq_errs: List[float] = []

    for ts_ns in sorted(by_gt_ts.keys()):
        g_list = by_gt_ts[ts_ns]
        cand_trk_ids: List[int] = []
        cand_pos: List[np.ndarray] = []
        cand_sidx: List[int] = []

        for ti in range(len(kept)):
            arr = trk_ts[ti]
            if arr.size == 0:
                continue
            pos = int(np.searchsorted(arr, ts_ns))
            best_k = -1
            best_dt = tol_ns + 1
            for ck in (pos - 1, pos):
                if 0 <= ck < arr.size:
                    dt = abs(int(arr[ck]) - ts_ns)
                    if dt <= tol_ns and dt < best_dt:
                        best_dt = dt
                        best_k = ck
            if best_k >= 0:
                cand_trk_ids.append(ti)
                cand_pos.append(trk_xyz[ti][best_k])
                cand_sidx.append(best_k)

        if not cand_trk_ids:
            fn += len(g_list)
            continue

        ng, nt = len(g_list), len(cand_trk_ids)
        cost = np.full((ng, nt), 1e6, dtype=np.float64)
        for a_i, (_, gpos) in enumerate(g_list):
            for b_i, tpos in enumerate(cand_pos):
                d = float(np.linalg.norm(tpos - gpos))
                if d <= gate_m:
                    cost[a_i, b_i] = d
        r_ind, c_ind = linear_sum_assignment(cost)
        matched_g = set()
        for r, c in zip(r_ind, c_ind):
            if cost[r, c] <= gate_m:
                matched_g.add(r)
                tp += 1
                err = float(cost[r, c])
                sq_errs.append(err * err)
                gi = g_list[r][0]
                ti = cand_trk_ids[c]
                matched_sample_flags[ti][cand_sidx[c]] = True
                if gi in last_trk_for_gt and last_trk_for_gt[gi] != ti:
                    idsw += 1
                last_trk_for_gt[gi] = ti
        fn += (ng - len(matched_g))

    # Count unmatched emissions as FP (exempting >2s GNSS dropout corridors)
    fp = 0
    for ti in range(len(kept)):
        arr = trk_ts[ti]
        mflags = matched_sample_flags[ti]
        for k in range(len(arr)):
            if mflags[k]:
                continue
            t_ns = int(arr[k])
            in_gap = False
            for gi, (g_s, g_e) in enumerate(gt_windows):
                if g_s <= t_ns <= g_e:
                    for gs, ge in gt_gaps[gi]:
                        if gs < t_ns < ge:
                            in_gap = True
                            break
                if in_gap:
                    break
            if not in_gap:
                fp += 1

    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    n_gt_tot = tp + fn
    mota = (1.0 - (fn + fp + idsw) / n_gt_tot) if n_gt_tot > 0 else np.nan
    rmse = math.sqrt(float(np.mean(sq_errs))) if sq_errs else np.nan
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "MOTA": round(mota, 4) if np.isfinite(mota) else np.nan,
        "IDSW": int(idsw),
        "RMSE_3d_m": round(rmse, 3) if np.isfinite(rmse) else np.nan,
        "num_id_tracks": int(len(kept)),
        "num_gt_tracks": int(len(gt_windows)),
    }


def plot_inverse_cdf(
    icdf_map: Mapping[str, pd.DataFrame],
    gt_durations_s: Sequence[float],
    out_path: Path,
    title: str,
    *,
    selected_threshold_s: Optional[float] = None,
) -> None:
    """Plot empirical Inverse CDF (CCDF: P(Duration >= tau) and count >= tau)."""
    fig, (ax_p, ax_c) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    palette = {
        "GT tracks": "#111111",
        "Pre-stitch fragments": "#7f8c8d",
        "Post-stitch chains": "#1f77b4",
        "Pruned short tracks": "#d62728",
        "Surviving tracks": "#2ca02c",
    }
    for name, df in icdf_map.items():
        if df.empty or df["frac_ge"].isna().all():
            continue
        col = palette.get(name, "#9467bd")
        ls = "--" if "Pruned" in name else "-"
        lw = 2.4 if name == "GT tracks" else 1.9
        n_tot = int(df["n_total"].iloc[0])
        ax_p.step(df["threshold"], df["frac_ge"], where="post", color=col, ls=ls, lw=lw, label=f"{name} (N={n_tot:,})")
        ax_c.step(df["threshold"], df["count_ge"], where="post", color=col, ls=ls, lw=lw, label=f"{name} (N={n_tot:,})")

    if gt_durations_s:
        gt_min = float(np.min(gt_durations_s))
        for ax in (ax_p, ax_c):
            ax.axvline(gt_min, color="#111111", ls=":", lw=1.3, alpha=0.8, label=f"GT min ({gt_min:.0f} s)")
            ax.axvline(0.5 * gt_min, color="#e67e22", ls=":", lw=1.5, alpha=0.9, label=f"0.5×GT min ({0.5*gt_min:.0f} s)")
    if selected_threshold_s is not None and selected_threshold_s > 0.0:
        for ax in (ax_p, ax_c):
            ax.axvline(selected_threshold_s, color="#c0392b", ls="-.", lw=1.4, label=f"tau={selected_threshold_s:g} s")

    ax_p.set_xlabel(r"Minimum track duration threshold $\tau$ (s)")
    ax_p.set_ylabel(r"Inverse CDF  $P(D \geq \tau)$")
    ax_p.set_title("Fraction of Tracks Surviving Threshold")
    ax_p.set_ylim(-0.02, 1.04)
    ax_p.grid(alpha=0.3)
    ax_p.legend(fontsize=8)

    ax_c.set_xlabel(r"Minimum track duration threshold $\tau$ (s)")
    ax_c.set_ylabel(r"Track count  $N(D \geq \tau)$")
    ax_c.set_title("Count of Tracks Surviving Threshold")
    ax_c.set_yscale("log")
    ax_c.grid(alpha=0.3, which="both")
    ax_c.legend(fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_algorithm_comparison(
    bench_df: pd.DataFrame,
    out_path: Path,
    title: str,
) -> None:
    """Plot 3-panel comparison of track-connection algorithms across min_track_duration_s."""
    fig, (ax_f1, ax_mota, ax_fp) = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)
    colors = {
        "baseline_cv_greedy": "#7f8c8d",
        "two_filter_glrt_hungarian": "#1f77b4",
        "dag_aposteriori_rts_pathcover": "#2ca02c",
        "iter_aposteriori_chain_merge": "#d62728",
    }
    for algo, grp in bench_df.groupby("algorithm"):
        g = grp.sort_values("min_track_duration_s")
        c = colors.get(str(algo), "#9467bd")
        ax_f1.plot(g["min_track_duration_s"], g["F1"], "-o", ms=4, lw=2, color=c, label=str(algo))
        ax_mota.plot(g["min_track_duration_s"], g["MOTA"], "-o", ms=4, lw=2, color=c, label=str(algo))
        fp_per_trk = g["FP"] / np.maximum(g["num_id_tracks"], 1)
        ax_fp.plot(g["min_track_duration_s"], fp_per_trk, "-o", ms=4, lw=2, color=c, label=str(algo))

    ax_f1.set_title("A. F1 vs. Min Duration")
    ax_f1.set_xlabel("min_track_duration_s (s)")
    ax_f1.set_ylabel("F1 Score")
    ax_f1.grid(alpha=0.3)

    ax_mota.set_title("B. MOTA vs. Min Duration")
    ax_mota.set_xlabel("min_track_duration_s (s)")
    ax_mota.set_ylabel("MOTA")
    ax_mota.axhline(0.0, color="#333333", lw=0.9)
    ax_mota.grid(alpha=0.3)

    ax_fp.set_title("C. FP Frames per Track vs. Min Duration")
    ax_fp.set_xlabel("min_track_duration_s (s)")
    ax_fp.set_ylabel("FP / Surviving Track")
    ax_fp.grid(alpha=0.3)

    ax_f1.legend(fontsize=8)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def benchmark_episodes(
    episode_bundles: Mapping[str, Tuple[List[SimpleFragment], List[Any]]],
    *,
    algorithms: Sequence[str] = ALL_ALGORITHMS,
    dur_sweep_s: Sequence[float] = (0.0, 4.0, 10.0, 20.0, 30.0, 60.0, 90.0, 120.0),
    icdf_grid_s: Sequence[float] = DEFAULT_DUR_GRID_S,
    stitch_cfg: Optional[StitchConfig] = None,
    out_dir: Path = Path("stitch_bench"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run all selected track-connection algorithms across all episodes & duration thresholds,
    saving summary CSV/MD, inverse CDF CSV, and 180-DPI diagnostic PNGs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = stitch_cfg or StitchConfig()

    all_gt_durs: List[float] = []
    all_pre_durs: List[float] = []
    for _, (frags, gts) in episode_bundles.items():
        all_pre_durs.extend(f.duration_s for f in frags)
        for gt in gts:
            if not gt.df.empty:
                ts = gt.df["timestamp_ns"].to_numpy(dtype=np.int64)
                if len(ts) >= 2:
                    all_gt_durs.append(float((ts[-1] - ts[0]) * 1e-9))

    rows: List[Dict[str, Any]] = []
    best_algo = ""
    best_f1 = -1.0
    best_post_durs: List[float] = []
    best_pruned_durs: List[float] = []
    best_surv_durs: List[float] = []
    best_tau = base_cfg.min_track_duration_s

    for algo in algorithms:
        chains_by_ep: Dict[str, List[SimpleFragment]] = {}
        meta_totals = {
            "runtime_s": 0.0,
            "tracks_before_connections": 0,
            "tracks_after_connections": 0,
            "n_links_accepted": 0,
            "n_pairs_time_eligible": 0,
            "n_pairs_aposteriori_tested": 0,
            "n_chain_splits": 0,
        }
        for ep_id, (frags, _) in episode_bundles.items():
            post_chains, meta = run_stitching_algorithm(frags, algo, base_cfg)
            chains_by_ep[ep_id] = post_chains
            for k in meta_totals:
                meta_totals[k] += meta[k]

        for dur_s in dur_sweep_s:
            min_hits = max(base_cfg.min_track_hits, int(round(dur_s * 0.25))) if dur_s >= 8.0 else base_cfg.min_track_hits
            tp = fp = fn = idsw = n_id = n_gt = n_pruned = n_surv = 0
            sq_err_sum = 0.0
            n_err_pts = 0
            cur_post_durs: List[float] = []
            cur_pruned_durs: List[float] = []
            cur_surv_durs: List[float] = []

            for ep_id, (_, gts) in episode_bundles.items():
                post_c = chains_by_ep[ep_id]
                cur_post_durs.extend(c.duration_s for c in post_c)
                surv, pruned = _apply_short_track_pruning(
                    post_c,
                    min_duration_s=float(dur_s),
                    min_hits=int(min_hits),
                    coop_min_duration_s=base_cfg.coop_min_duration_s,
                    coop_min_hits=base_cfg.coop_min_hits,
                )
                cur_pruned_durs.extend(p.duration_s for p in pruned)
                cur_surv_durs.extend(s.duration_s for s in surv)
                n_pruned += len(pruned)
                n_surv += len(surv)

                ev = evaluate_chains_against_gt_fast(surv, gts)
                tp += ev["TP"]
                fp += ev["FP"]
                fn += ev["FN"]
                idsw += ev["IDSW"]
                n_id += ev["num_id_tracks"]
                n_gt += ev["num_gt_tracks"]
                if ev["TP"] > 0 and np.isfinite(ev["RMSE_3d_m"]):
                    sq_err_sum += (ev["RMSE_3d_m"] ** 2) * ev["TP"]
                    n_err_pts += ev["TP"]

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            mota = 1.0 - (fn + fp + idsw) / (tp + fn) if (tp + fn) > 0 else np.nan
            rmse = math.sqrt(sq_err_sum / n_err_pts) if n_err_pts > 0 else np.nan

            rows.append({
                "algorithm": algo,
                "min_track_duration_s": float(dur_s),
                "min_track_hits": int(min_hits),
                "TP": int(tp),
                "FP": int(fp),
                "FN": int(fn),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1": round(f1, 4),
                "MOTA": round(mota, 4) if np.isfinite(mota) else np.nan,
                "IDSW": int(idsw),
                "RMSE_3d_m": round(rmse, 3) if np.isfinite(rmse) else np.nan,
                "num_gt_tracks": int(n_gt),
                "num_id_tracks": int(n_id),
                "tracks_before_conn": int(meta_totals["tracks_before_connections"]),
                "links_accepted": int(meta_totals["n_links_accepted"]),
                "tracks_after_conn": int(meta_totals["tracks_after_connections"]),
                "small_tracks_pruned": int(n_pruned),
                "tracks_surviving": int(n_surv),
                "n_pairs_time_eligible": int(meta_totals["n_pairs_time_eligible"]),
                "n_pairs_aposteriori_tested": int(meta_totals["n_pairs_aposteriori_tested"]),
                "n_chain_splits": int(meta_totals["n_chain_splits"]),
                "runtime_s": round(meta_totals["runtime_s"], 3),
            })
            if f1 > best_f1:
                best_f1 = f1
                best_algo = algo
                best_tau = float(dur_s)
                best_post_durs = cur_post_durs
                best_pruned_durs = cur_pruned_durs
                best_surv_durs = cur_surv_durs

    bench_df = pd.DataFrame(rows)
    bench_csv = out_dir / "stitching_benchmark_summary.csv"
    bench_df.to_csv(bench_csv, index=False)
    bench_md = out_dir / "stitching_benchmark_summary.md"
    cols_md = list(bench_df.columns)
    md_lines = [
        "| " + " | ".join(cols_md) + " |",
        "| " + " | ".join("---" for _ in cols_md) + " |",
    ]
    for _, row_md in bench_df.iterrows():
        md_lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) and np.isfinite(v) else str(v) for v in row_md.tolist()) + " |")
    bench_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Inverse CDF table & plot for the winning algorithm/threshold
    icdf_map = {
        "GT tracks": compute_inverse_cdf(all_gt_durs, icdf_grid_s),
        "Pre-stitch fragments": compute_inverse_cdf(all_pre_durs, icdf_grid_s),
        "Post-stitch chains": compute_inverse_cdf(best_post_durs, icdf_grid_s),
        "Pruned short tracks": compute_inverse_cdf(best_pruned_durs, icdf_grid_s),
        "Surviving tracks": compute_inverse_cdf(best_surv_durs, icdf_grid_s),
    }
    icdf_parts = []
    for series_name, df_s in icdf_map.items():
        tmp = df_s.copy()
        tmp.insert(0, "series", series_name)
        icdf_parts.append(tmp)
    icdf_df = pd.concat(icdf_parts, ignore_index=True)
    icdf_df.to_csv(out_dir / "track_duration_inverse_cdf.csv", index=False)

    plot_inverse_cdf(
        icdf_map,
        all_gt_durs,
        out_dir / "track_duration_inverse_cdf.png",
        f"Track-Duration Inverse CDF (best={best_algo}, tau*={best_tau:g}s, F1={best_f1:.3f})",
        selected_threshold_s=best_tau,
    )
    plot_algorithm_comparison(
        bench_df,
        out_dir / "stitching_algorithm_comparison.png",
        f"Stage 3.5 Track-Connection Benchmark ({len(episode_bundles)} episode(s))",
    )
    return bench_df, icdf_df


def _collect_episode_bundles_from_dataset(
    input_path: str,
    *,
    max_range_m: float = 5000.0,
    min_alt_m: float = -50.0,
    max_alt_m: float = 1000.0,
    max_speed_mps: float = 60.0,
    val_episodes: Optional[Sequence[str]] = None,
) -> Dict[str, Tuple[List[SimpleFragment], List[Any]]]:
    """Run Stage 1 -> Stage 2 -> Stage 3 to capture real TrackFragments + GT tracks per labeled episode."""
    if not _PIPELINE_IMPORTS_OK:
        raise RuntimeError("Project Meridian stage1/stage2/stage3 imports unavailable.")

    descs = [d for d in discover_episodes(input_path, allow_single_episode_fallback=False) if d.has_ground_truth]
    if not descs:
        raise ValueError(f"No labeled episodes discovered under {input_path!r}.")

    episodes = [ingest_episode(d, mode="train") for d in descs]
    pre_cfg = PreprocessConfig(
        enable_domain_gate=True,
        domain_max_range_m=max_range_m,
        domain_min_alt_m=min_alt_m,
        domain_max_alt_m=max_alt_m,
        domain_max_speed_mps=max_speed_mps,
        enable_utility_pruning=True,
    )
    trk_cfg = TrackerConfig(smoothing_mode="none")
    split = split_labeled_episodes(descs, val_ratio=0.0 if not val_episodes else 0.25, val_episodes=val_episodes)
    train_ids = {d.episode_id for d in split.train_descriptors}
    train_eps = [ep for ep in episodes if ep.episode_id in train_ids]
    artifact = train_model_on_episodes(train_eps, pre_cfg, trk_cfg)

    bundles: Dict[str, Tuple[List[SimpleFragment], List[Any]]] = {}
    for ep in episodes:
        cal = artifact.cal_params_for_scenario(ep.scenario_id)
        meas, rep = sanitize_and_harmonize(ep.measurements, ep.frame, cfg=pre_cfg)
        if cal:
            apply_calibration_to_measurements(meas, cal, only_significant=True, fill_missing_R=True)
        meas, rep = score_and_mask_clutter(meas, cfg=pre_cfg, report=rep)
        friendly_serials = {
            normalize_friendly_serial(sn).strip().upper()
            for sn in (getattr(getattr(ep, "friend_priors", None), "serial_numbers", ()) or ())
            if normalize_friendly_serial(sn).strip()
        }
        meas, _ = prune_low_utility_outliers(
            meas,
            frame=ep.frame,
            k_nn=pre_cfg.utility_k_nn,
            v_ref_mps=pre_cfg.utility_v_ref_mps,
            iso_min_dist_m=pre_cfg.utility_iso_min_dist_m,
            iso_quantile=pre_cfg.utility_iso_quantile,
            corridor_dt_s=pre_cfg.utility_corridor_dt_s,
            corridor_vmax_mps=pre_cfg.utility_corridor_vmax_mps,
            corridor_vu_max_mps=pre_cfg.utility_corridor_vu_max_mps,
            corridor_d0_m=pre_cfg.utility_corridor_d0_m,
            corridor_u0_m=pre_cfg.utility_corridor_u0_m,
            min_corridor_neighbors=pre_cfg.utility_min_corridor_neighbors,
            friendly_serials=friendly_serials,
        )
        try:
            trk = MultiTargetTracker(cfg=trk_cfg, cal_params=cal, friendly_priors=ep.friend_priors)
        except TypeError:
            trk = MultiTargetTracker(cfg=trk_cfg, cal_params=cal)
        for _, batch in group_measurements_into_scans(meas, scan_window_ns=trk_cfg.scan_window_ns):
            trk.process_scan(batch)
        raw_frags = trk.finish()
        bundles[ep.episode_id] = ([_convert_stage3_fragment(f) for f in raw_frags], ep.non_empty_gt_tracks)
    return bundles


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Stage 3.5 positive-time-gap track-connection algorithms & duration inverse CDF."
    )
    parser.add_argument("--input", default="Testing datasets", help="Campaign folder or .zip archive")
    parser.add_argument("--out-dir", default="stitch_bench", help="Output folder for CSV/PNG reports")
    parser.add_argument("--cache-fragments", default=None, help="Optional .pkl path to save/load Stage 3 fragments")
    parser.add_argument("--algorithms", default=",".join(ALL_ALGORITHMS), help="Comma-separated algorithm list")
    parser.add_argument("--max-gap-s", type=float, default=15.0, help="Positive time-gap window (s)")
    parser.add_argument("--max-phys-speed-mps", type=float, default=0.0, help="Optional physics speed bound (0 = ALL positive-gap pairs)")
    parser.add_argument("--sigma-a-h", type=float, default=3.0, help="Horizontal CV acceleration std (m/s^2)")
    parser.add_argument("--sigma-a-v", type=float, default=1.5, help="Vertical CV acceleration std (m/s^2)")
    parser.add_argument("--dur-sweep", default="0,4,10,20,30,60,90,120", help="Comma-separated min_track_duration_s values")
    parser.add_argument("--aposteriori-max-boundary-rmse-m", type=float, default=55.0)
    parser.add_argument("--aposteriori-max-norm-rmse", type=float, default=2.0)
    parser.add_argument("--birth-sigma-h-m", type=float, default=500.0, help="Local H0 birth horizontal position std (m)")
    parser.add_argument("--allow-high-clutter-stitch", action="store_true", default=False)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    cache_path = Path(args.cache_fragments) if args.cache_fragments else None
    if cache_path is not None and cache_path.is_file():
        print(f"[Cache] Loading Stage 3 fragments from {cache_path} ...")
        with cache_path.open("rb") as fh:
            bundles = pickle.load(fh)
    else:
        print(f"[Ingest] Running Stage 1 -> Stage 2 -> Stage 3 on {args.input!r} ...")
        bundles = _collect_episode_bundles_from_dataset(args.input)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("wb") as fh:
                pickle.dump(bundles, fh)
            print(f"[Cache] Saved Stage 3 fragments to {cache_path}")

    cfg = StitchConfig(
        max_gap_s=args.max_gap_s,
        max_phys_speed_mps=args.max_phys_speed_mps,
        sigma_a_h_mps2=args.sigma_a_h,
        sigma_a_v_mps2=args.sigma_a_v,
        aposteriori_max_boundary_rmse_m=args.aposteriori_max_boundary_rmse_m,
        aposteriori_max_norm_rmse=args.aposteriori_max_norm_rmse,
        birth_sigma_h_m=args.birth_sigma_h_m,
        block_high_clutter_stitch=not args.allow_high_clutter_stitch,
    )
    algos = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    dur_sweep = [float(x.strip()) for x in args.dur_sweep.split(",") if x.strip()]

    bench_df, _ = benchmark_episodes(
        bundles,
        algorithms=algos,
        dur_sweep_s=dur_sweep,
        stitch_cfg=cfg,
        out_dir=out_dir,
    )
    print("\n=== Top 12 Configurations by F1 ===")
    print(bench_df.sort_values("F1", ascending=False).head(12).to_string(index=False))
    print(f"\nSaved reports and 180-DPI plots to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
