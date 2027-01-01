from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.linalg import cho_solve

from stage1.geo import wrap_angle_rad
from stage1.models import CanonicalMeasurement, MeasurementType
from stage3.attributes import AttributeFusionState, TrackAttributesSnapshot

_UNSET_TOKENS = frozenset({"", "unknown", "not applicable", "none", "nan"})

# Default diagonal measurement variances matching Stage 3 registration floor baseline
_DEFAULT_R_DIAG: Dict[MeasurementType, np.ndarray] = {
    MeasurementType.POS_3D: np.array([144.0, 144.0, 225.0], dtype=np.float64),
    MeasurementType.POS_3D_VEL_3D: np.array([100.0, 100.0, 196.0, 4.0, 4.0, 4.0], dtype=np.float64),
    MeasurementType.POS_3D_VEL_2D: np.array([100.0, 100.0, 196.0, 4.0, 4.0], dtype=np.float64),
    MeasurementType.POS_2D: np.array([144.0, 144.0], dtype=np.float64),
    MeasurementType.SPHERICAL_3D: np.array([144.0, np.deg2rad(2.0) ** 2, np.deg2rad(2.5) ** 2], dtype=np.float64),
    MeasurementType.POLAR_2D: np.array([144.0, np.deg2rad(2.0) ** 2], dtype=np.float64),
    MeasurementType.BEARING_1D: np.array([np.deg2rad(3.0) ** 2], dtype=np.float64),
}

_COOP_SENSORS = frozenset({"CEQX", "STUG", "VKYY", "QTVS"})


@dataclass
class PostprocessConfig:
    """Configuration for Stage 3.5 global tracklet stitching, joint IMM-URTS refit, and short-track pruning."""

    enable_stitching: bool = True
    stitch_max_gap_s: float = 15.0
    stitch_max_overlap_s: float = 1.5
    stitch_d0_m: float = 65.0
    stitch_v_bridge_mps: float = 45.0
    stitch_max_dist_m: float = 450.0
    stitch_u0_m: float = 60.0
    stitch_vu_bridge_mps: float = 15.0
    stitch_max_vert_m: float = 180.0
    stitch_max_chord_speed_mps: float = 60.0
    stitch_chi2_gate_3d: float = 11.345  # chi^2_{3, 0.99}
    stitch_unlinked_cost: float = 12.0

    lambda_time: float = 1.5
    lambda_dist: float = 1.0
    lambda_vel: float = 0.5
    object_id_bonus: float = 2.0

    post_smooth_stitched: bool = True
    stitch_fit_rmse_m: float = 45.0
    stitch_fit_chi2_3d: float = 7.815  # chi^2_{3, 0.95}

    enable_short_track_pruning: bool = True
    min_track_duration_s: float = 4.0
    min_track_hits: int = 4
    min_coop_duration_s: float = 1.0
    min_coop_hits: int = 2
    max_export_cov_trace_m2: float = 14_000.0
    grid_step_ms: int = 100
    friendly_serials: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class PostprocessedNativeSample:
    """NativeTrackSample-compatible emission record produced after Stage 3.5 consolidation."""

    timestamp_ns: int
    track_uuid: str
    x_post: np.ndarray
    cov_pos_neu: np.ndarray
    attrs: TrackAttributesSnapshot
    uas_confidence: float


@dataclass
class TrackFragment:
    """
    Canonical Stage 3 / Stage 3.5 track fragment or consolidated stitched trajectory.
    Accepts 7D (N, 7, 7) or positional 3D (N, 3, 3) covariances (auto-promoted to 7D).
    """

    track_uuid: str
    timestamps_ns: np.ndarray
    states_7d: np.ndarray
    covs_7d: np.ndarray
    attrs: TrackAttributesSnapshot
    uas_confidence: float = 0.85
    confirmed: bool = True
    hit_count: Optional[int] = None
    raw_object_ids: Set[str] = field(default_factory=set)
    sensor_keys: Set[str] = field(default_factory=set)
    is_cooperative: bool = False
    measurement_indices: List[int] = field(default_factory=list)
    measurements: List[CanonicalMeasurement] = field(default_factory=list)
    attr_state: Optional[AttributeFusionState] = None
    stitched_from_uuids: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.timestamps_ns = np.asarray(self.timestamps_ns, dtype=np.int64).ravel()
        n = self.timestamps_ns.size
        s_arr = np.asarray(self.states_7d, dtype=np.float64)
        if s_arr.ndim == 1:
            s_arr = s_arr.reshape(1, -1)
        if s_arr.shape[1] == 3:
            pad = np.zeros((s_arr.shape[0], 4), dtype=np.float64)
            s_arr = np.hstack([s_arr, pad])
        elif s_arr.shape[1] == 6:
            pad = np.zeros((s_arr.shape[0], 1), dtype=np.float64)
            s_arr = np.hstack([s_arr, pad])
        if s_arr.shape != (n, 7):
            raise ValueError(f"TrackFragment states_7d expected shape ({n}, 7), got {s_arr.shape}")
        self.states_7d = s_arr

        c_arr = np.asarray(self.covs_7d, dtype=np.float64)
        if c_arr.ndim == 2:
            c_arr = c_arr[np.newaxis, :, :]
        if c_arr.shape == (n, 3, 3):
            c7 = np.zeros((n, 7, 7), dtype=np.float64)
            c7[:, :3, :3] = c_arr
            c7[:, 3, 3] = 25.0
            c7[:, 4, 4] = 25.0
            c7[:, 5, 5] = 9.0
            c7[:, 6, 6] = 0.09
            c_arr = c7
        if c_arr.shape != (n, 7, 7):
            raise ValueError(f"TrackFragment covs_7d expected shape ({n}, 7, 7), got {c_arr.shape}")
        self.covs_7d = c_arr

        if n > 1 and np.any(np.diff(self.timestamps_ns) < 0):
            order = np.argsort(self.timestamps_ns, kind="mergesort")
            self.timestamps_ns = self.timestamps_ns[order]
            self.states_7d = self.states_7d[order]
            self.covs_7d = self.covs_7d[order]

        if not self.stitched_from_uuids:
            self.stitched_from_uuids = [self.track_uuid]

    @property
    def start_ts_ns(self) -> int:
        return int(self.timestamps_ns[0]) if self.timestamps_ns.size else 0

    @property
    def end_ts_ns(self) -> int:
        return int(self.timestamps_ns[-1]) if self.timestamps_ns.size else 0

    @property
    def mid_ts_ns(self) -> float:
        if self.timestamps_ns.size == 0:
            return 0.0
        return 0.5 * (float(self.timestamps_ns[0]) + float(self.timestamps_ns[-1]))

    @property
    def duration_s(self) -> float:
        if self.timestamps_ns.size < 2:
            return 0.0
        return float((self.timestamps_ns[-1] - self.timestamps_ns[0]) * 1e-9)

    @property
    def effective_hits(self) -> int:
        if self.hit_count is not None:
            return int(self.hit_count)
        if self.measurements:
            return len(self.measurements)
        if self.measurement_indices:
            return len(self.measurement_indices)
        return int(self.timestamps_ns.size)

    def to_native_emissions(self) -> List[PostprocessedNativeSample]:
        """Convert consolidated track into deduplicated native event-timestamp emission samples."""
        out: List[PostprocessedNativeSample] = []
        for k in range(self.timestamps_ns.size):
            out.append(
                PostprocessedNativeSample(
                    timestamp_ns=int(self.timestamps_ns[k]),
                    track_uuid=self.track_uuid,
                    x_post=self.states_7d[k].copy(),
                    cov_pos_neu=_ensure_spd_3x3(self.covs_7d[k, :3, :3]),
                    attrs=self.attrs,
                    uas_confidence=float(self.uas_confidence),
                )
            )
        return out

    def to_grid_samples_by_slot(
        self,
        slot_timestamps_ns: Sequence[int],
    ) -> Dict[int, List[Any]]:
        """Map grid-resampled TrackFragment states onto 100 ms slot indices for write_submission_workbook."""
        try:
            from stage3.tracker import SampledTrackState as _SampledCls
        except Exception:
            @dataclass
            class _SampledCls:  # type: ignore[no-redef]
                track_uuid: str
                pos_neu: np.ndarray
                cov_pos_neu: np.ndarray
                attrs: TrackAttributesSnapshot

        ts_to_slot = {int(ts): idx for idx, ts in enumerate(slot_timestamps_ns)}
        by_slot: Dict[int, List[Any]] = {}
        for k in range(self.timestamps_ns.size):
            ts_k = int(self.timestamps_ns[k])
            slot_i = ts_to_slot.get(ts_k)
            if slot_i is None:
                continue
            by_slot.setdefault(slot_i, []).append(
                _SampledCls(
                    track_uuid=self.track_uuid,
                    pos_neu=self.states_7d[k, :3].copy(),
                    cov_pos_neu=_ensure_spd_3x3(self.covs_7d[k, :3, :3]),
                    attrs=self.attrs,
                )
            )
        return by_slot

    @classmethod
    def from_native_samples(
        cls,
        samples: Sequence[Any],
    ) -> List["TrackFragment"]:
        """Group NativeTrackSample-like objects by track_uuid into TrackFragment instances."""
        grouped: Dict[str, List[Any]] = {}
        for smp in samples:
            uid = str(getattr(smp, "track_uuid", getattr(smp, "track_id", "")))
            if uid:
                grouped.setdefault(uid, []).append(smp)

        fragments: List[TrackFragment] = []
        for uid, grp in grouped.items():
            grp_sorted = sorted(grp, key=lambda s: int(s.timestamp_ns))
            dedup_by_ts: Dict[int, Any] = {}
            for s in grp_sorted:
                dedup_by_ts[int(s.timestamp_ns)] = s
            uniq_s = [dedup_by_ts[t] for t in sorted(dedup_by_ts.keys())]
            ts_arr = np.array([int(s.timestamp_ns) for s in uniq_s], dtype=np.int64)
            st_list: List[np.ndarray] = []
            cv_list: List[np.ndarray] = []
            for s in uniq_s:
                if hasattr(s, "x_post"):
                    x = np.asarray(s.x_post, dtype=np.float64).ravel()
                else:
                    p = np.asarray(getattr(s, "pos_neu"), dtype=np.float64).ravel()[:3]
                    v = np.asarray(getattr(s, "vel_neu", np.zeros(3)), dtype=np.float64).ravel()[:3]
                    x = np.concatenate([p, v, [0.0]])
                if x.size < 7:
                    x = np.pad(x, (0, 7 - x.size))
                st_list.append(x[:7])
                c3 = np.asarray(getattr(s, "cov_pos_neu", getattr(s, "cov_target_neu", np.eye(3) * 9.0)), dtype=np.float64)[:3, :3]
                cv_list.append(c3)

            last = uniq_s[-1]
            attrs = getattr(last, "attrs", None)
            if attrs is None:
                attrs = TrackAttributesSnapshot(
                    str(getattr(last, "classification", "Unknown")),
                    float(getattr(last, "classification_confidence", 0.5)),
                    str(getattr(last, "identity", "Unknown")),
                    str(getattr(last, "uav_model", "Unknown")),
                    str(getattr(last, "protocol", "Unknown")),
                    str(getattr(last, "serial_number", "Unknown")),
                    str(getattr(last, "signal_frequency_band", "Unknown")),
                    float(1.0 - float(getattr(last, "uas_confidence", 0.85))),
                )
            uas_c = float(getattr(last, "uas_confidence", 1.0 - float(getattr(attrs, "clutter_prob", 0.15))))
            fragments.append(
                cls(
                    track_uuid=uid,
                    timestamps_ns=ts_arr,
                    states_7d=np.vstack(st_list),
                    covs_7d=np.stack(cv_list, axis=0),
                    attrs=attrs,
                    uas_confidence=uas_c,
                    confirmed=True,
                )
            )
        return fragments


@dataclass
class PostprocessReport:
    n_fragments_in: int = 0
    n_candidate_edges: int = 0
    n_links_assigned: int = 0
    n_links_accepted: int = 0
    n_links_rejected_fit: int = 0
    n_stitched_chains: int = 0
    n_tracks_after_stitch: int = 0
    n_short_tracks_dropped: int = 0
    n_high_cov_tracks_dropped: int = 0
    n_coop_tracks_exempted: int = 0
    n_tracks_out: int = 0
    n_samples_in: int = 0
    n_samples_dropped: int = 0
    n_samples_out: int = 0
    stitched_uuid_map: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _ensure_spd_3x3(P: np.ndarray, min_eig: float = 1e-4) -> np.ndarray:
    sym = 0.5 * (P + P.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, min_eig)
    out = (vecs * vals) @ vecs.T
    return 0.5 * (out + out.T)


def _ensure_spd_7x7(P: np.ndarray, min_eig: float = 1e-5) -> np.ndarray:
    sym = 0.5 * (P + P.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, min_eig)
    out = (vecs * vals) @ vecs.T
    return 0.5 * (out + out.T)


def _normalize_serial(val: Optional[str]) -> str:
    if not val:
        return ""
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return "" if s.lower() in _UNSET_TOKENS else s


# =============================================================================
# 7D 3-MODE (CV, CT, STAT) CACHED-EIGEN IMM-UKF + EXACT BACKWARD IMM-URTS
# =============================================================================
class _Joint7DIMMSmoother:
    """
    Self-contained 7D 3-Mode (CV, CT, STAT) cached-eigen IMM-UKF and exact Unscented
    Rauch-Tung-Striebel (IMM-URTS) backward smoother matching Mathematical Spec §2.1-2.2.
    """

    def __init__(self, imm_params: Optional[Any] = None) -> None:
        gen = np.array(
            [
                [-0.07, 0.05, 0.02],
                [0.12, -0.17, 0.05],
                [0.02, 0.04, -0.06],
            ],
            dtype=np.float64,
        )
        if imm_params is not None and hasattr(imm_params, "generator_matrix"):
            g_cand = np.asarray(getattr(imm_params, "generator_matrix"), dtype=np.float64)
            if g_cand.shape == (3, 3):
                gen = g_cand
        eigvals, eigvecs = np.linalg.eig(gen)
        self._eigvals = eigvals
        self._eigvecs = eigvecs
        self._eigvecs_inv = np.linalg.inv(eigvecs)
        self._pi_cache: Dict[float, np.ndarray] = {}

        # Scaled UT (n=7, alpha=1, kappa=1, beta=2 => lambda=1, positive weights)
        self._nx = 7
        lam = 1.0
        self._gamma = math.sqrt(self._nx + lam)
        wm = np.full(2 * self._nx + 1, 1.0 / (2.0 * (self._nx + lam)), dtype=np.float64)
        wc = wm.copy()
        wm[0] = lam / (self._nx + lam)
        wc[0] = wm[0] + (1.0 - 1.0 + 2.0)
        self._wm = wm
        self._wc = wc

    def transition_matrix(self, dt: float) -> np.ndarray:
        dt_c = round(max(float(dt), 0.0), 4)
        cached = self._pi_cache.get(dt_c)
        if cached is not None:
            return cached
        if dt_c <= 0.0:
            return np.eye(3, dtype=np.float64)
        exp_d = np.exp(self._eigvals * dt_c)
        raw = np.real((self._eigvecs * exp_d) @ self._eigvecs_inv)
        clipped = np.clip(raw, 1e-6, 1.0)
        pi = clipped / np.sum(clipped, axis=1, keepdims=True)
        if len(self._pi_cache) < 2048:
            self._pi_cache[dt_c] = pi
        return pi

    @staticmethod
    def _cv_F_Q(dt: float, qh: float = 1.5, qu: float = 0.4, qw: float = 0.02, tau_w: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        F = np.eye(7, dtype=np.float64)
        if dt <= 0.0:
            return F, np.zeros((7, 7), dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        bw = math.exp(-dt / tau_w)
        F[6, 6] = bw

        qa = np.array([qh, qh, qu], dtype=np.float64)
        Q = np.zeros((7, 7), dtype=np.float64)
        dt2 = dt * dt
        dt3 = dt2 * dt
        for d in range(3):
            Q[d, d] = (dt3 / 3.0) * qa[d]
            Q[d, d + 3] = (dt2 / 2.0) * qa[d]
            Q[d + 3, d] = (dt2 / 2.0) * qa[d]
            Q[d + 3, d + 3] = dt * qa[d]
        Q[6, 6] = 0.5 * qw * tau_w * (1.0 - bw * bw)
        return F, Q

    @staticmethod
    def _stat_F_Q(dt: float, qs_h: float = 0.12, qs_u: float = 0.08, qw: float = 0.01, tau_v: float = 1.0, tau_w: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        F = np.eye(7, dtype=np.float64)
        if dt <= 0.0:
            return F, np.zeros((7, 7), dtype=np.float64)
        bv = math.exp(-dt / tau_v)
        bw = math.exp(-dt / tau_w)
        pos_vel = tau_v * (1.0 - bv)
        F[0, 3] = pos_vel
        F[1, 4] = pos_vel
        F[2, 5] = pos_vel
        F[3, 3] = bv
        F[4, 4] = bv
        F[5, 5] = bv
        F[6, 6] = bw

        if dt / tau_v < 1e-3:
            c_pp = (dt ** 3) / 3.0 - (dt ** 4) / (4.0 * tau_v)
        else:
            c_pp = (tau_v ** 2) * (dt - 2.0 * tau_v * (1.0 - bv) + 0.5 * tau_v * (1.0 - bv * bv))
        c_pv = 0.5 * (tau_v ** 2) * ((1.0 - bv) ** 2)
        c_vv = 0.5 * tau_v * (1.0 - bv * bv)

        qs = np.array([qs_h, qs_h, qs_u], dtype=np.float64)
        Q = np.zeros((7, 7), dtype=np.float64)
        for d in range(3):
            Q[d, d] = c_pp * qs[d]
            Q[d, d + 3] = c_pv * qs[d]
            Q[d + 3, d] = c_pv * qs[d]
            Q[d + 3, d + 3] = c_vv * qs[d]
        Q[6, 6] = 0.5 * qw * tau_w * (1.0 - bw * bw)
        return F, Q

    @staticmethod
    def _ct_propagate_sigma(sig: np.ndarray, dt: float, tau_w: float = 6.0) -> np.ndarray:
        if dt <= 0.0:
            return sig.copy()
        n = sig[:, 0]
        e = sig[:, 1]
        u = sig[:, 2]
        vn = sig[:, 3]
        ve = sig[:, 4]
        vu = sig[:, 5]
        w = sig[:, 6]
        wdt = w * dt
        small = np.abs(wdt) < 1e-5
        w_safe = np.where(small, 1.0, w)
        s1 = np.where(small, dt * (1.0 - (wdt ** 2) / 6.0), np.sin(wdt) / w_safe)
        s2 = np.where(small, 0.5 * w * (dt ** 2) * (1.0 - (wdt ** 2) / 12.0), (1.0 - np.cos(wdt)) / w_safe)
        cw = np.cos(wdt)
        sw = np.sin(wdt)
        bw = math.exp(-dt / tau_w)

        out = np.empty_like(sig)
        out[:, 0] = n + vn * s1 - ve * s2
        out[:, 1] = e + vn * s2 + ve * s1
        out[:, 2] = u + vu * dt
        out[:, 3] = vn * cw - ve * sw
        out[:, 4] = vn * sw + ve * cw
        out[:, 5] = vu
        out[:, 6] = bw * w
        return out

    def _sigma_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        P_spd = _ensure_spd_7x7(P)
        L = np.linalg.cholesky(P_spd)
        scaled = self._gamma * L.T  # rows are displacement vectors
        sig = np.empty((2 * self._nx + 1, self._nx), dtype=np.float64)
        sig[0] = x
        sig[1 : self._nx + 1] = x + scaled
        sig[self._nx + 1 :] = x - scaled
        return sig

    def predict_mode(self, mode_idx: int, x: np.ndarray, P: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (x_pred, P_pred, cross_cov_C_x_xpred) for mode_idx in {0=CV, 1=CT, 2=STAT}."""
        if dt <= 0.0:
            P_s = _ensure_spd_7x7(P)
            return x.copy(), P_s, P_s
        if mode_idx == 0:
            F, Q = self._cv_F_Q(dt)
            xp = F @ x
            Pp = _ensure_spd_7x7(F @ P @ F.T + Q)
            C = P @ F.T
            return xp, Pp, C
        if mode_idx == 2:
            F, Q = self._stat_F_Q(dt)
            xp = F @ x
            Pp = _ensure_spd_7x7(F @ P @ F.T + Q)
            C = P @ F.T
            return xp, Pp, C

        # Mode 1: nonlinear CT via 15-point Scaled UT
        _, Q_ct = self._cv_F_Q(dt, qh=20.0, qu=6.0, qw=0.25, tau_w=6.0)
        sig = self._sigma_points(x, P)
        sig_p = self._ct_propagate_sigma(sig, dt, tau_w=6.0)
        xp = np.sum(self._wm[:, None] * sig_p, axis=0)
        dx_p = sig_p - xp
        dx_0 = sig - x
        Pp = _ensure_spd_7x7((dx_p.T * self._wc) @ dx_p + Q_ct)
        C = (dx_0.T * self._wc) @ dx_p
        return xp, Pp, C

    def predict_combined_forward(self, x: np.ndarray, P: np.ndarray, dt: float, mu: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Propagate combined 7D state forward by dt and return (x_pred, P_pred, C_cross)."""
        if dt <= 0.0:
            Ps = _ensure_spd_7x7(P)
            return x.copy(), Ps, Ps
        weights = np.array([0.45, 0.40, 0.15], dtype=np.float64) if mu is None else np.asarray(mu, dtype=np.float64)
        pi = self.transition_matrix(dt)
        w_pred = weights @ pi
        w_pred = w_pred / np.sum(w_pred)

        xps: List[np.ndarray] = []
        Pps: List[np.ndarray] = []
        Cs: List[np.ndarray] = []
        for j in range(3):
            xp_j, Pp_j, C_j = self.predict_mode(j, x, P, dt)
            xps.append(xp_j)
            Pps.append(Pp_j)
            Cs.append(C_j)

        x_comb = sum(w_pred[j] * xps[j] for j in range(3))
        P_comb = np.zeros((7, 7), dtype=np.float64)
        C_comb = np.zeros((7, 7), dtype=np.float64)
        for j in range(3):
            diff = (xps[j] - x_comb)[:, None]
            P_comb += w_pred[j] * (Pps[j] + diff @ diff.T)
            C_comb += w_pred[j] * Cs[j]
        return x_comb, _ensure_spd_7x7(P_comb), C_comb

    def predict_reverse_cv(self, x: np.ndarray, P: np.ndarray, dt_back: float) -> Tuple[np.ndarray, np.ndarray]:
        """Propagate boundary state backward in time by dt_back >= 0 via reverse CV kinematics."""
        if dt_back <= 0.0:
            return x.copy(), _ensure_spd_7x7(P)
        F_rev = np.eye(7, dtype=np.float64)
        F_rev[0, 3] = -dt_back
        F_rev[1, 4] = -dt_back
        F_rev[2, 5] = -dt_back
        F_rev[6, 6] = math.exp(-dt_back / 2.0)
        _, Q_fwd = self._cv_F_Q(dt_back, qh=4.0, qu=1.2, qw=0.05)
        xb = F_rev @ x
        Pb = _ensure_spd_7x7(F_rev @ P @ F_rev.T + Q_fwd)
        return xb, Pb

    @staticmethod
    def _project_sigmas_to_obs(
        sig: np.ndarray,
        mtype: MeasurementType,
        sensor_neu: np.ndarray,
    ) -> Tuple[np.ndarray, Tuple[int, ...]]:
        if mtype == MeasurementType.POS_3D:
            return sig[:, :3].copy(), ()
        if mtype == MeasurementType.POS_3D_VEL_3D:
            return sig[:, :6].copy(), ()
        if mtype == MeasurementType.POS_3D_VEL_2D:
            return sig[:, :5].copy(), ()
        if mtype == MeasurementType.POS_2D:
            return sig[:, :2].copy(), ()

        sn = sensor_neu if (sensor_neu.size == 3 and np.all(np.isfinite(sensor_neu))) else np.zeros(3, dtype=np.float64)
        dn = sig[:, 0] - sn[0]
        de = sig[:, 1] - sn[1]
        du = sig[:, 2] - sn[2]
        rh = np.hypot(dn, de)
        r3 = np.sqrt(dn * dn + de * de + du * du)
        az = np.arctan2(de, dn)

        if mtype == MeasurementType.BEARING_1D:
            return az[:, None], (0,)
        if mtype == MeasurementType.POLAR_2D:
            return np.column_stack([r3, az]), (1,)
        if mtype == MeasurementType.SPHERICAL_3D:
            el = np.arctan2(du, np.maximum(rh, 1e-6))
            return np.column_stack([r3, az, el]), (1, 2)
        raise ValueError(f"Unsupported measurement type in refit: {mtype}")

    @staticmethod
    def _resolve_meas_R(meas: CanonicalMeasurement) -> np.ndarray:
        base_diag = _DEFAULT_R_DIAG[meas.meas_type]
        reg_floor = 0.16 * base_diag
        dim = base_diag.size
        if meas.R is not None and meas.R.shape == (dim, dim) and np.all(np.isfinite(meas.R)):
            R_use = 0.5 * (meas.R + meas.R.T)
            diag_idx = np.arange(dim)
            R_use[diag_idx, diag_idx] = np.maximum(R_use[diag_idx, diag_idx], reg_floor)
        elif meas.reported_stds is not None and meas.reported_stds.size == dim:
            v = np.where(np.isfinite(meas.reported_stds) & (meas.reported_stds > 0.0), meas.reported_stds ** 2, base_diag)
            R_use = np.diag(np.maximum(v, 0.25 * base_diag))
        else:
            R_use = np.diag(base_diag.copy())

        is_frozen = ("is_frozen_hold" in meas.preprocess_flags) or bool(meas.metadata and meas.metadata.get("is_frozen_hold"))
        if is_frozen and meas.R is None and meas.reported_stds is None:
            kappa = float(meas.metadata.get("r_inflation_factor", 9.0)) if meas.metadata else 9.0
            R_use = R_use * max(kappa, 1.0)
        return R_use

    def _ukf_update_single_mode(
        self,
        x: np.ndarray,
        P: np.ndarray,
        meas: CanonicalMeasurement,
        R: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        sig = self._sigma_points(x, P)
        Z_sig, ang_axes = self._project_sigmas_to_obs(sig, meas.meas_type, meas.sensor_neu)
        m_dim = Z_sig.shape[1]

        z_mean = np.sum(self._wm[:, None] * Z_sig, axis=0)
        for ax in ang_axes:
            s_val = float(np.sum(self._wm * np.sin(Z_sig[:, ax])))
            c_val = float(np.sum(self._wm * np.cos(Z_sig[:, ax])))
            z_mean[ax] = math.atan2(s_val, c_val)

        dZ = Z_sig - z_mean
        for ax in ang_axes:
            dZ[:, ax] = wrap_angle_rad(dZ[:, ax])

        dX = sig - x
        S = (dZ.T * self._wc) @ dZ + R
        S = 0.5 * (S + S.T) + np.eye(m_dim, dtype=np.float64) * 1e-6
        Pxz = (dX.T * self._wc) @ dZ

        innov = meas.z[:m_dim] - z_mean
        for ax in ang_axes:
            innov[ax] = float(wrap_angle_rad(innov[ax]))

        try:
            L_S = np.linalg.cholesky(S)
            S_inv_innov = cho_solve((L_S, True), innov)
            K = cho_solve((L_S, True), Pxz.T).T
            log_det_S = 2.0 * float(np.sum(np.log(np.diag(L_S))))
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)
            S_inv_innov = S_inv @ innov
            K = Pxz @ S_inv
            sign, log_det_S = np.linalg.slogdet(S)
            if sign <= 0:
                log_det_S = 10.0

        maha2 = float(innov @ S_inv_innov)
        x_upd = x + K @ innov
        P_upd = _ensure_spd_7x7(P - K @ S @ K.T)
        log_lik = -0.5 * (m_dim * math.log(2.0 * math.pi) + log_det_S + min(maha2, 250.0))
        return x_upd, P_upd, log_lik

    def fit_and_smooth(
        self,
        measurements: Sequence[CanonicalMeasurement],
        x0: np.ndarray,
        P0: np.ndarray,
        *,
        eval_timestamps_ns: np.ndarray,
        do_rts_smooth: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run forward 3-Mode 7D IMM-UKF + optional exact backward IMM-URTS smoothing over
        the union of measurement timestamps and requested eval_timestamps_ns.
        Returns (states_7d, covs_7d) aligned strictly to eval_timestamps_ns.
        """
        usable = [
            m for m in measurements
            if m.meas_type in _DEFAULT_R_DIAG
            and m.z.size > 0
            and np.all(np.isfinite(m.z))
            and not m.is_quarantined
        ]
        usable.sort(key=lambda ev: ev.timestamp_ns)

        eval_ts = np.asarray(eval_timestamps_ns, dtype=np.int64).ravel()
        if eval_ts.size == 0:
            return np.zeros((0, 7), dtype=np.float64), np.zeros((0, 7, 7), dtype=np.float64)

        all_ts = np.unique(np.concatenate([eval_ts, np.array([m.timestamp_ns for m in usable], dtype=np.int64)]))
        meas_by_ts: Dict[int, List[CanonicalMeasurement]] = {}
        for m in usable:
            meas_by_ts.setdefault(int(m.timestamp_ns), []).append(m)

        n_epochs = all_ts.size
        mu = np.array([0.45, 0.40, 0.15], dtype=np.float64)
        mode_x = [x0.copy() for _ in range(3)]
        mode_P = [_ensure_spd_7x7(P0) for _ in range(3)]

        x_filt = np.zeros((n_epochs, 7), dtype=np.float64)
        P_filt = np.zeros((n_epochs, 7, 7), dtype=np.float64)
        mu_hist = np.zeros((n_epochs, 3), dtype=np.float64)

        for k in range(n_epochs):
            t_ns = int(all_ts[k])
            if k > 0:
                dt = max(0.0, (t_ns - int(all_ts[k - 1])) * 1e-9)
                pi = self.transition_matrix(dt)
                c_bar = np.maximum(mu @ pi, 1e-9)
                c_bar = c_bar / np.sum(c_bar)

                mixed_x: List[np.ndarray] = []
                mixed_P: List[np.ndarray] = []
                for j in range(3):
                    mu_ij = (mu * pi[:, j]) / c_bar[j]
                    xj = sum(mu_ij[i] * mode_x[i] for i in range(3))
                    Pj = np.zeros((7, 7), dtype=np.float64)
                    for i in range(3):
                        d_ij = (mode_x[i] - xj)[:, None]
                        Pj += mu_ij[i] * (mode_P[i] + d_ij @ d_ij.T)
                    xp_j, Pp_j, _ = self.predict_mode(j, xj, _ensure_spd_7x7(Pj), dt)
                    mixed_x.append(xp_j)
                    mixed_P.append(Pp_j)
                mode_x = mixed_x
                mode_P = mixed_P
                mu = c_bar

            for m_obs in meas_by_ts.get(t_ns, ()):
                R_obs = self._resolve_meas_R(m_obs)
                log_liks = np.zeros(3, dtype=np.float64)
                for j in range(3):
                    mode_x[j], mode_P[j], log_liks[j] = self._ukf_update_single_mode(mode_x[j], mode_P[j], m_obs, R_obs)
                max_ll = float(np.max(log_liks))
                liks = np.exp(np.clip(log_liks - max_ll, -60.0, 0.0))
                mu = np.maximum(mu * liks, 1e-6)
                mu = mu / np.sum(mu)

            xc = sum(mu[j] * mode_x[j] for j in range(3))
            Pc = np.zeros((7, 7), dtype=np.float64)
            for j in range(3):
                diff = (mode_x[j] - xc)[:, None]
                Pc += mu[j] * (mode_P[j] + diff @ diff.T)
            x_filt[k] = xc
            P_filt[k] = _ensure_spd_7x7(Pc)
            mu_hist[k] = mu

        if do_rts_smooth and n_epochs >= 2:
            x_sm = x_filt.copy()
            P_sm = P_filt.copy()
            for k in range(n_epochs - 2, -1, -1):
                dt = max(0.0, (int(all_ts[k + 1]) - int(all_ts[k])) * 1e-9)
                if dt <= 0.0:
                    continue
                x_pred, P_pred, C_cross = self.predict_combined_forward(x_filt[k], P_filt[k], dt, mu=mu_hist[k])
                try:
                    L_p = np.linalg.cholesky(P_pred)
                    G = cho_solve((L_p, True), C_cross.T).T
                except np.linalg.LinAlgError:
                    G = C_cross @ np.linalg.pinv(P_pred)
                x_sm[k] = x_filt[k] + G @ (x_sm[k + 1] - x_pred)
                P_sm[k] = _ensure_spd_7x7(P_filt[k] + G @ (P_sm[k + 1] - P_pred) @ G.T)
            x_out_all, P_out_all = x_sm, P_sm
        else:
            x_out_all, P_out_all = x_filt, P_filt

        idx_map = np.searchsorted(all_ts, eval_ts)
        return x_out_all[idx_map], P_out_all[idx_map]


# =============================================================================
# ATTRIBUTE MERGING, FEASIBILITY GRAPH & STITCHING HELPERS
# =============================================================================
def _has_hard_attribute_conflict(a: TrackFragment, b: TrackFragment) -> bool:
    """Veto merges when confirmed serial numbers differ or confirmed Friendly vs Hostile IFF conflicts."""
    sa = _normalize_serial(a.attrs.serial_number)
    sb = _normalize_serial(b.attrs.serial_number)
    if sa and sb and sa != sb:
        return True

    ida = str(a.attrs.identity or "").strip()
    idb = str(b.attrs.identity or "").strip()
    if {ida, idb} == {"Friendly", "Hostile"} and a.confirmed and b.confirmed:
        return True
    return False


def _attribute_disagreement_penalty(a: TrackFragment, b: TrackFragment) -> float:
    pen = 0.0
    ca = str(a.attrs.classification or "").strip()
    cb = str(b.attrs.classification or "").strip()
    specific = {"Fixed Wing UAS", "Rotary Wing UAS", "UAS Transmitter"}
    if ca in specific and cb in specific and ca != cb:
        pen += 1.5
    ma = str(a.attrs.uav_model or "").strip()
    mb = str(b.attrs.uav_model or "").strip()
    if ma.lower() not in _UNSET_TOKENS and mb.lower() not in _UNSET_TOKENS and ma != mb:
        pen += 1.0
    sa = _normalize_serial(a.attrs.serial_number)
    sb = _normalize_serial(b.attrs.serial_number)
    if sa and sb and sa == sb:
        pen -= 2.5
    return pen


def _interp_fragment_state(frag: TrackFragment, ts_ns: int) -> Tuple[np.ndarray, np.ndarray]:
    ts = frag.timestamps_ns
    if ts_ns <= int(ts[0]):
        return frag.states_7d[0].copy(), frag.covs_7d[0].copy()
    if ts_ns >= int(ts[-1]):
        return frag.states_7d[-1].copy(), frag.covs_7d[-1].copy()
    idx = int(np.searchsorted(ts, ts_ns, side="left"))
    if int(ts[idx]) == ts_ns:
        return frag.states_7d[idx].copy(), frag.covs_7d[idx].copy()
    t0, t1 = int(ts[idx - 1]), int(ts[idx])
    alpha = (ts_ns - t0) / max(float(t1 - t0), 1.0)
    x_i = (1.0 - alpha) * frag.states_7d[idx - 1] + alpha * frag.states_7d[idx]
    P_i = (1.0 - alpha) * frag.covs_7d[idx - 1] + alpha * frag.covs_7d[idx]
    return x_i, _ensure_spd_7x7(P_i)


def _merge_fragment_attributes(
    chain: Sequence[TrackFragment],
    total_hits: int,
    duration_s: float,
    sensor_keys: Set[str],
    is_coop: bool,
) -> Tuple[TrackAttributesSnapshot, Optional[AttributeFusionState], float]:
    """Merge AttributeFusionState (preserving provenance-tiered uas_confidence) or weighted snapshots."""
    norm_skeys = {
        str(sk).strip().upper().replace("_", ":")
        for sk in sensor_keys
        if str(sk).strip() and "POST:FRAG" not in str(sk).strip().upper().replace("_", ":")
    }
    merged_af: Optional[AttributeFusionState] = None
    if all(f.attr_state is not None for f in chain) and hasattr(chain[0].attr_state, "merge_from"):
        merged_af = copy.deepcopy(chain[0].attr_state)
        for f in chain[1:]:
            merged_af.merge_from(f.attr_state)  # type: ignore[union-attr]
        snap = merged_af.snapshot()  # type: ignore[union-attr]
        return snap, merged_af, float(snap.uas_confidence)

    weights = np.array([max(1, f.effective_hits) * max(0.15, f.uas_confidence) for f in chain], dtype=np.float64)
    best_idx = int(np.argmax(weights))
    base = chain[best_idx].attrs

    def _pick_field(attr_name: str, default_val: str = "Unknown") -> str:
        best_v = getattr(base, attr_name, default_val)
        best_w = -1.0
        for w, f in zip(weights, chain):
            v = str(getattr(f.attrs, attr_name, default_val) or "").strip()
            if v.lower() not in _UNSET_TOKENS and float(w) > best_w:
                best_v = v
                best_w = float(w)
        return str(best_v)

    cls_scores: Dict[str, float] = {}
    for w, f in zip(weights, chain):
        c_name = str(f.attrs.classification or "Unknown")
        cls_scores[c_name] = cls_scores.get(c_name, 0.0) + float(w) * max(0.2, float(f.attrs.classification_confidence))
    non_unk_cls = {k: v for k, v in cls_scores.items() if k not in ("Unknown", "Not Applicable")}
    win_cls = max(non_unk_cls, key=non_unk_cls.get) if non_unk_cls else _pick_field("classification")
    win_cls_conf = float(np.clip(max(float(f.attrs.classification_confidence) for f in chain), 0.0, 0.99))
    avg_clutter = float(np.clip(
        np.average([float(getattr(f.attrs, "clutter_prob", 1.0 - f.uas_confidence)) for f in chain], weights=weights),
        0.01,
        0.99,
    ))
    snap = TrackAttributesSnapshot(
        win_cls,
        round(win_cls_conf, 4),
        _pick_field("identity"),
        _pick_field("uav_model"),
        _pick_field("protocol"),
        _pick_field("serial_number"),
        _pick_field("signal_frequency_band"),
        round(avg_clutter, 4),
    )
    s_bayes = max(1.0 - avg_clutter, max(f.uas_confidence for f in chain))
    rho = 1.0 - math.exp(-float(total_hits) / 8.0 - max(duration_s, 0.0) / 6.0)
    s_cnt = max(1, len(norm_skeys))
    if s_cnt >= 2 or is_coop:
        mod = float(np.clip(0.38 + 0.62 * rho + min(0.14 * (s_cnt - 1) + (0.15 if is_coop else 0.0), 0.28), 0.20, 1.0))
        uas_conf = float(np.clip(max(s_bayes * mod, max(f.uas_confidence for f in chain)), 0.01, 0.99))
    else:
        mod = float(np.clip(0.28 + 0.58 * rho, 0.15, 0.86))
        uas_conf = float(np.clip(min(max(s_bayes * mod, max(f.uas_confidence for f in chain)), 0.86), 0.01, 0.86))

    return snap, None, uas_conf


def _collect_chain_measurements(
    chain: Sequence[TrackFragment],
    raw_measurements: Optional[Sequence[CanonicalMeasurement]],
) -> List[CanonicalMeasurement]:
    """Gather constituent raw calibrated measurements, synthesizing inflated pseudo-measurements for uncovered fragments."""
    collected: List[CanonicalMeasurement] = []
    seen_ids: Set[int] = set()

    for frag in chain:
        frag_raw: List[CanonicalMeasurement] = []
        for m in frag.measurements:
            if id(m) not in seen_ids:
                seen_ids.add(id(m))
                frag_raw.append(m)
        if raw_measurements is not None and frag.measurement_indices:
            for idx in frag.measurement_indices:
                if 0 <= idx < len(raw_measurements):
                    m = raw_measurements[idx]
                    if id(m) not in seen_ids:
                        seen_ids.add(id(m))
                        frag_raw.append(m)

        if frag_raw:
            collected.extend(frag_raw)
        else:
            # Synthesize 2x-covariance-inflated 6D pseudo-measurements from fragment posteriors
            for k in range(frag.timestamps_ns.size):
                P6 = _ensure_spd_7x7(frag.covs_7d[k])[:6, :6] * 2.0
                collected.append(
                    CanonicalMeasurement(
                        timestamp_ns=int(frag.timestamps_ns[k]),
                        sensor_id="POST_FRAG",
                        canonical_sensor_id="POST_FRAG",
                        team="MERIDIAN",
                        modality="RADAR",
                        meas_type=MeasurementType.POS_3D_VEL_3D,
                        sensor_lla=np.full(3, np.nan, dtype=np.float64),
                        sensor_neu=np.zeros(3, dtype=np.float64),
                        z=frag.states_7d[k, :6].copy(),
                        R=P6,
                    )
                )

    collected.sort(key=lambda ev: ev.timestamp_ns)
    return collected


def _evaluate_edge_cost(
    a: TrackFragment,
    b: TrackFragment,
    smoother: _Joint7DIMMSmoother,
    cfg: PostprocessConfig,
) -> Optional[float]:
    """Return directed edge assignment cost c(a -> b) if feasible, else None."""
    if b.mid_ts_ns <= a.mid_ts_ns:
        return None
    dt_ab = (b.start_ts_ns - a.end_ts_ns) * 1e-9
    if dt_ab < -cfg.stitch_max_overlap_s or dt_ab > cfg.stitch_max_gap_s:
        return None
    if _has_hard_attribute_conflict(a, b):
        return None

    same_oid = bool(a.raw_object_ids and b.raw_object_ids and (a.raw_object_ids & b.raw_object_ids))
    # Prevent long-gap (> 8 s) chaining across low-confidence uncorroborated clutter fragments
    if dt_ab > 8.0 and not same_oid and max(a.uas_confidence, b.uas_confidence) < 0.80:
        return None

    dt_pos = max(dt_ab, 0.0)
    if dt_ab >= 0.0:
        xa_end = a.states_7d[-1]
        xb_beg = b.states_7d[0]
        # Cap endpoint positional covariances inside stitch gate so inflated R cannot pass 400 m jumps
        Pa_end = a.covs_7d[-1].copy()
        Pb_beg = b.covs_7d[0].copy()
        for d_i in range(3):
            Pa_end[d_i, d_i] = min(float(Pa_end[d_i, d_i]), 35.0 ** 2)
            Pb_beg[d_i, d_i] = min(float(Pb_beg[d_i, d_i]), 35.0 ** 2)

        dp_vec = xb_beg[:3] - xa_end[:3]
        dist_3d = float(np.linalg.norm(dp_vec))
        du_abs = abs(float(dp_vec[2]))
        if dist_3d > min(cfg.stitch_max_dist_m, cfg.stitch_v_bridge_mps * dt_pos + cfg.stitch_d0_m):
            return None
        if du_abs > min(cfg.stitch_max_vert_m, cfg.stitch_vu_bridge_mps * dt_pos + cfg.stitch_u0_m):
            return None
        if (dist_3d / max(dt_ab, 0.5)) > cfg.stitch_max_chord_speed_mps:
            return None

        va_h = float(np.hypot(xa_end[3], xa_end[4]))
        vb_h = float(np.hypot(xb_beg[3], xb_beg[4]))
        turn_pen = 0.0
        if va_h >= 3.5 and vb_h >= 3.5:
            cos_h = float((xa_end[3] * xb_beg[3] + xa_end[4] * xb_beg[4]) / (va_h * vb_h))
            if cos_h < -0.35 and dt_pos < 6.0 and not same_oid:
                return None
            if cos_h < 0.0:
                turn_pen = 2.5 * (-cos_h)

        xa_to_b, Pa_to_b, _ = smoother.predict_combined_forward(xa_end, Pa_end, dt_pos)
        xb_to_a, Pb_to_a = smoother.predict_reverse_cv(xb_beg, Pb_beg, dt_pos)
        r_br = np.diag([
            4.0 + (1.5 * dt_pos) ** 2,
            4.0 + (1.5 * dt_pos) ** 2,
            4.0 + (0.8 * dt_pos) ** 2,
        ])
        Sab = _ensure_spd_3x3(Pa_to_b[:3, :3] + Pb_beg[:3, :3] + r_br)
        Sba = _ensure_spd_3x3(Pb_to_a[:3, :3] + Pa_end[:3, :3] + r_br)
        res_f = xb_beg[:3] - xa_to_b[:3]
        res_b = xa_end[:3] - xb_to_a[:3]
        d2_f = float(res_f @ np.linalg.solve(Sab, res_f))
        d2_b = float(res_b @ np.linalg.solve(Sba, res_b))
        d2_pos = 0.5 * (d2_f + d2_b)

        t_mid = int(round(0.5 * (a.end_ts_ns + b.start_ts_ns)))
        dt_m_a = max(0.0, (t_mid - a.end_ts_ns) * 1e-9)
        dt_m_b = max(0.0, (b.start_ts_ns - t_mid) * 1e-9)
        xa_m, _, _ = smoother.predict_combined_forward(xa_end, Pa_end, dt_m_a)
        xb_m, _ = smoother.predict_reverse_cv(xb_beg, Pb_beg, dt_m_b)
        mid_gap = float(np.linalg.norm(xa_m[:3] - xb_m[:3]))
        vel_jump = float(np.linalg.norm(xb_beg[3:6] - xa_end[3:6]))
    else:
        ov_start = max(a.start_ts_ns, b.start_ts_ns)
        ov_end = min(a.end_ts_ns, b.end_ts_ns)
        t_mid = int(round(0.5 * (ov_start + ov_end)))
        xa_m, Pa_m = _interp_fragment_state(a, t_mid)
        xb_m, Pb_m = _interp_fragment_state(b, t_mid)
        dp_vec = xb_m[:3] - xa_m[:3]
        dist_3d = float(np.linalg.norm(dp_vec))
        if dist_3d > cfg.stitch_d0_m or abs(float(dp_vec[2])) > cfg.stitch_u0_m:
            return None
        Sm = _ensure_spd_3x3(Pa_m[:3, :3] + Pb_m[:3, :3] + np.eye(3) * 4.0)
        d2_pos = float(dp_vec @ np.linalg.solve(Sm, dp_vec))
        mid_gap = dist_3d
        vel_jump = float(np.linalg.norm(xb_m[3:6] - xa_m[3:6]))
        turn_pen = 0.0

    if d2_pos > cfg.stitch_chi2_gate_3d:
        return None

    cost = (
        d2_pos
        + turn_pen
        + cfg.lambda_time * (dt_pos / max(cfg.stitch_max_gap_s, 1e-3))
        + cfg.lambda_dist * (mid_gap / max(cfg.stitch_d0_m, 1.0))
        + cfg.lambda_vel * (vel_jump / 15.0)
        + _attribute_disagreement_penalty(a, b)
        - (cfg.object_id_bonus if same_oid else 0.0)
    )
    return float(max(cost, -5.0))


def _build_eval_timestamps(
    native_timestamps_ns: np.ndarray,
    *,
    time_interpolation: bool,
    grid_timestamps_ns: Optional[Sequence[int]],
    step_ms: int,
) -> np.ndarray:
    uniq_nat = np.unique(np.asarray(native_timestamps_ns, dtype=np.int64))
    if not time_interpolation or uniq_nat.size == 0:
        return uniq_nat

    t_min, t_max = int(uniq_nat[0]), int(uniq_nat[-1])
    if grid_timestamps_ns is not None and len(grid_timestamps_ns) > 0:
        g_arr = np.asarray(grid_timestamps_ns, dtype=np.int64)
        in_span = g_arr[(g_arr >= t_min) & (g_arr <= t_max)]
        return np.unique(in_span) if in_span.size > 0 else uniq_nat

    step_ns = max(1, int(step_ms)) * 1_000_000
    first_slot = int(((t_min + step_ns - 1) // step_ns) * step_ns)
    last_slot = int((t_max // step_ns) * step_ns)
    if last_slot < first_slot:
        return np.array([first_slot], dtype=np.int64)
    return np.arange(first_slot, last_slot + 1, step_ns, dtype=np.int64)


def _reconstruct_and_validate_chain(
    chain: List[TrackFragment],
    edge_costs: List[float],
    raw_measurements: Optional[Sequence[CanonicalMeasurement]],
    smoother: _Joint7DIMMSmoother,
    cfg: PostprocessConfig,
    report: PostprocessReport,
    *,
    time_interpolation: bool,
    grid_timestamps_ns: Optional[Sequence[int]],
) -> List[TrackFragment]:
    """
    Jointly refit a candidate stitched chain via forward 7D IMM-UKF + backward IMM-URTS.
    Accept iff every constituent fragment satisfies e_fit <= 45.0 m OR chi2_fit <= 7.815;
    otherwise split at the highest-cost edge and recursively validate sub-chains.
    """
    if len(chain) == 1:
        f = chain[0]
        norm_single_skeys = {
            str(sk).strip().upper().replace("_", ":")
            for sk in f.sensor_keys
            if str(sk).strip()
        }
        has_raw = bool(f.measurements) or bool(raw_measurements is not None and f.measurement_indices)
        eval_ts = _build_eval_timestamps(
            f.timestamps_ns,
            time_interpolation=time_interpolation,
            grid_timestamps_ns=grid_timestamps_ns,
            step_ms=cfg.grid_step_ms,
        )
        single = copy.copy(f)
        if norm_single_skeys:
            single.sensor_keys = norm_single_skeys
        if (has_raw and cfg.post_smooth_stitched and f.timestamps_ns.size >= 2) or (
            time_interpolation and not np.array_equal(eval_ts, f.timestamps_ns)
        ):
            meas_u = _collect_chain_measurements([f], raw_measurements)
            P0 = _ensure_spd_7x7(f.covs_7d[0] * 2.0)
            xs, Ps = smoother.fit_and_smooth(
                meas_u, f.states_7d[0], P0,
                eval_timestamps_ns=eval_ts,
                do_rts_smooth=cfg.post_smooth_stitched,
            )
            single.timestamps_ns = eval_ts
            single.states_7d = xs
            single.covs_7d = Ps
        return [single]

    native_union = np.unique(np.concatenate([f.timestamps_ns for f in chain]))
    meas_union = _collect_chain_measurements(chain, raw_measurements)
    x0_init = chain[0].states_7d[0].copy()
    P0_init = _ensure_spd_7x7(chain[0].covs_7d[0] * 2.5)

    xs_nat, Ps_nat = smoother.fit_and_smooth(
        meas_union,
        x0_init,
        P0_init,
        eval_timestamps_ns=native_union,
        do_rts_smooth=cfg.post_smooth_stitched,
    )

    all_explained = True
    for frag in chain:
        idxs = np.searchsorted(native_union, frag.timestamps_ns)
        pos_diff = xs_nat[idxs, :3] - frag.states_7d[:, :3]
        sq_dists = np.sum(pos_diff * pos_diff, axis=1)
        e_fit = float(math.sqrt(float(np.mean(sq_dists))))

        chi2_vals: List[float] = []
        for loc_k, nat_i in enumerate(idxs):
            S_fit = _ensure_spd_3x3(Ps_nat[nat_i, :3, :3] + frag.covs_7d[loc_k, :3, :3])
            d_vec = pos_diff[loc_k]
            chi2_vals.append(float(d_vec @ np.linalg.solve(S_fit, d_vec)))
        mean_chi2 = float(np.mean(chi2_vals)) if chi2_vals else 0.0

        if not (e_fit <= cfg.stitch_fit_rmse_m or mean_chi2 <= cfg.stitch_fit_chi2_3d):
            all_explained = False
            break

    if not all_explained:
        worst_idx = int(np.argmax(np.asarray(edge_costs, dtype=np.float64)))
        report.n_links_rejected_fit += 1
        left = _reconstruct_and_validate_chain(
            chain[: worst_idx + 1],
            edge_costs[:worst_idx],
            raw_measurements,
            smoother,
            cfg,
            report,
            time_interpolation=time_interpolation,
            grid_timestamps_ns=grid_timestamps_ns,
        )
        right = _reconstruct_and_validate_chain(
            chain[worst_idx + 1 :],
            edge_costs[worst_idx + 1 :],
            raw_measurements,
            smoother,
            cfg,
            report,
            time_interpolation=time_interpolation,
            grid_timestamps_ns=grid_timestamps_ns,
        )
        return left + right

    report.n_links_accepted += len(chain) - 1
    report.n_stitched_chains += 1

    confirmed_frags = [f for f in chain if f.confirmed]
    if confirmed_frags:
        canon_frag = min(confirmed_frags, key=lambda f: f.start_ts_ns)
    else:
        canon_frag = max(chain, key=lambda f: (f.duration_s, f.effective_hits))
    canon_uuid = canon_frag.track_uuid

    merged_uuids: List[str] = []
    for f in chain:
        for u in f.stitched_from_uuids:
            if u not in merged_uuids:
                merged_uuids.append(u)
            if u != canon_uuid:
                report.stitched_uuid_map[u] = canon_uuid

    if time_interpolation:
        eval_ts = _build_eval_timestamps(
            native_union,
            time_interpolation=True,
            grid_timestamps_ns=grid_timestamps_ns,
            step_ms=cfg.grid_step_ms,
        )
        xs_final, Ps_final = smoother.fit_and_smooth(
            meas_union,
            x0_init,
            P0_init,
            eval_timestamps_ns=eval_ts,
            do_rts_smooth=cfg.post_smooth_stitched,
        )
    else:
        eval_ts = native_union
        xs_final, Ps_final = xs_nat, Ps_nat

    all_oids: Set[str] = set().union(*(f.raw_object_ids for f in chain))
    # Canonicalize sensor keys to TEAM:SENSOR and exclude quarantined & unsustained BEARING_1D hits
    all_skeys: Set[str] = {
        str(sk).strip().upper().replace("_", ":")
        for f in chain
        for sk in f.sensor_keys
        if str(sk).strip()
    }
    for m in meas_union:
        if (
            m.canonical_sensor_id != "POST_FRAG"
            and not m.is_quarantined
            and m.meas_type not in (MeasurementType.BEARING_1D, MeasurementType.METADATA_ONLY)
        ):
            t_u = (m.team or "").strip().upper()
            c_u = (m.canonical_sensor_id or m.sensor_id or "").strip().upper()
            if c_u:
                all_skeys.add(f"{t_u}:{c_u}" if t_u else c_u)

    total_hits = sum(f.effective_hits for f in chain)
    span_s = float((native_union[-1] - native_union[0]) * 1e-9) if native_union.size >= 2 else 0.0
    is_coop = any(f.is_cooperative for f in chain)
    merged_attrs, merged_af, merged_uas_conf = _merge_fragment_attributes(
        chain, total_hits, span_s, all_skeys, is_coop
    )
    if merged_af is not None and hasattr(merged_af, "sensor_keys"):
        corrob_keys = {str(k).strip().upper().replace("_", ":") for k in merged_af.sensor_keys if str(k).strip()}
        if corrob_keys:
            all_skeys = corrob_keys

    all_meas_idxs: List[int] = []
    for f in chain:
        all_meas_idxs.extend(f.measurement_indices)

    stitched_track = TrackFragment(
        track_uuid=canon_uuid,
        timestamps_ns=eval_ts,
        states_7d=xs_final,
        covs_7d=Ps_final,
        attrs=merged_attrs,
        uas_confidence=merged_uas_conf,
        confirmed=True,
        hit_count=total_hits,
        raw_object_ids=all_oids,
        sensor_keys=all_skeys,
        is_cooperative=is_coop,
        measurement_indices=sorted(set(all_meas_idxs)),
        measurements=[m for m in meas_union if m.canonical_sensor_id != "POST_FRAG"],
        attr_state=merged_af,
        stitched_from_uuids=merged_uuids,
    )
    return [stitched_track]


def _is_cooperative_track(frag: TrackFragment, friendly_set: FrozenSet[str]) -> bool:
    if frag.is_cooperative:
        return True
    serial = _normalize_serial(frag.attrs.serial_number)
    if serial and serial in friendly_set:
        return True
    if serial and str(frag.attrs.identity or "").strip() == "Friendly":
        return True
    for sk in frag.sensor_keys:
        parts = sk.upper().split("_")
        if any(p in _COOP_SENSORS or "UTM" in p for p in parts):
            return True
    for m in frag.measurements:
        cid = (m.canonical_sensor_id or "").strip().upper()
        mod = (m.modality or "").upper()
        if cid in _COOP_SENSORS or mod.startswith("UTM"):
            return True
    return False


def postprocess_tracks(
    fragments: Sequence[TrackFragment],
    raw_measurements: Optional[Sequence[CanonicalMeasurement]] = None,
    *,
    cfg: PostprocessConfig = PostprocessConfig(),
    imm_params: Optional[Any] = None,
    time_interpolation: bool = False,
    grid_timestamps_ns: Optional[Sequence[int]] = None,
) -> Tuple[List[TrackFragment], PostprocessReport]:
    """
    Stage 3.5 Post-Tracking Consolidation:
      1. Directed acyclic feasibility graph over fragments across [-1.5 s, +15.0 s].
      2. Global min-cost bipartite chain assignment (scipy.optimize.linear_sum_assignment).
      3. Joint 7D IMM-UKF + IMM-URTS raw-measurement refit with recursive explanation check.
      4. Mode-consistent Native union-of-timestamps vs. 100 ms UTC grid emission.
      5. Short-track, mid-air interior single-radar clutter & high-covariance pruning.
    """
    report = PostprocessReport(
        n_fragments_in=len(fragments),
        n_samples_in=sum(int(f.timestamps_ns.size) for f in fragments),
    )
    if not fragments:
        return [], report

    non_empty = [f for f in fragments if f.timestamps_ns.size > 0]
    if not non_empty:
        return [], report

    ep_min_ts_ns = min(f.start_ts_ns for f in non_empty)
    ep_max_ts_ns = max(f.end_ts_ns for f in non_empty)
    ep_span_s = (ep_max_ts_ns - ep_min_ts_ns) * 1e-9
    apply_interior_clutter_gate = len(non_empty) >= 20 and ep_span_s >= 60.0

    ordered = sorted(non_empty, key=lambda f: (f.mid_ts_ns, f.start_ts_ns, f.track_uuid))
    M = len(ordered)
    smoother = _Joint7DIMMSmoother(imm_params=imm_params)

    chains: List[Tuple[List[TrackFragment], List[float]]] = []
    if cfg.enable_stitching and M >= 2:
        BIG_COST = 1e9
        cost_mat = np.full((M, 2 * M), BIG_COST, dtype=np.float64)
        for a in range(M):
            cost_mat[a, M + a] = cfg.stitch_unlinked_cost
            for b in range(a + 1, M):
                c_ab = _evaluate_edge_cost(ordered[a], ordered[b], smoother, cfg)
                if c_ab is not None:
                    cost_mat[a, b] = c_ab
                    report.n_candidate_edges += 1

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        succ: Dict[int, Tuple[int, float]] = {}
        pred: Set[int] = set()
        for r, c in zip(row_ind, col_ind):
            if c < M and cost_mat[r, c] < cfg.stitch_unlinked_cost:
                succ[int(r)] = (int(c), float(cost_mat[r, c]))
                pred.add(int(c))
                report.n_links_assigned += 1

        for start_i in range(M):
            if start_i in pred:
                continue
            c_frags = [ordered[start_i]]
            c_costs: List[float] = []
            cur = start_i
            while cur in succ:
                nxt, edge_c = succ[cur]
                c_frags.append(ordered[nxt])
                c_costs.append(edge_c)
                cur = nxt
            chains.append((c_frags, c_costs))
    else:
        chains = [([f], []) for f in ordered]

    reconstructed: List[TrackFragment] = []
    for c_frags, c_costs in chains:
        reconstructed.extend(
            _reconstruct_and_validate_chain(
                c_frags,
                c_costs,
                raw_measurements,
                smoother,
                cfg,
                report,
                time_interpolation=time_interpolation,
                grid_timestamps_ns=grid_timestamps_ns,
            )
        )
    report.n_tracks_after_stitch = len(reconstructed)

    friendly_set = frozenset(_normalize_serial(s) for s in cfg.friendly_serials if _normalize_serial(s))
    surviving: List[TrackFragment] = []

    for trk in reconstructed:
        traces = np.trace(trk.covs_7d[:, :3, :3], axis1=1, axis2=2)
        ok_trace = traces <= cfg.max_export_cov_trace_m2
        if not np.any(ok_trace):
            report.n_high_cov_tracks_dropped += 1
            report.n_samples_dropped += int(trk.timestamps_ns.size)
            continue
        if not np.all(ok_trace):
            n_drop_tr = int(np.sum(~ok_trace))
            report.n_samples_dropped += n_drop_tr
            trk = copy.copy(trk)
            trk.timestamps_ns = trk.timestamps_ns[ok_trace]
            trk.states_7d = trk.states_7d[ok_trace]
            trk.covs_7d = trk.covs_7d[ok_trace]

        if cfg.enable_short_track_pruning:
            dur_s = trk.duration_s
            hits = trk.effective_hits
            norm_skeys = {
                str(sk).strip().upper().replace("_", ":")
                for sk in trk.sensor_keys
                if str(sk).strip()
            }
            has_colon_coop = any(
                part in _COOP_SENSORS or "UTM" in part
                for sk in norm_skeys
                for part in sk.split(":")
            )
            is_coop = _is_cooperative_track(trk, friendly_set) or has_colon_coop
            meets_std = (dur_s >= cfg.min_track_duration_s) and (hits >= cfg.min_track_hits)
            meets_coop = is_coop and (dur_s >= cfg.min_coop_duration_s) and (hits >= cfg.min_coop_hits)

            if not (meets_std or meets_coop):
                report.n_short_tracks_dropped += 1
                report.n_samples_dropped += int(trk.timestamps_ns.size)
                continue

            # Mid-episode interior single-sensor uncorroborated radar clutter gate
            if apply_interior_clutter_gate and (not is_coop) and len(norm_skeys) <= 1:
                has_spec_ev = bool(
                    trk.attr_state is not None
                    and (
                        getattr(trk.attr_state, "has_specific_uas_evidence", False)
                        or getattr(trk.attr_state, "has_rf_or_cyber_obs", False)
                        or getattr(trk.attr_state, "has_utm_obs", False)
                    )
                )
                in_time_interior = (
                    (trk.start_ts_ns - ep_min_ts_ns) * 1e-9 > 15.0
                    and (ep_max_ts_ns - trk.end_ts_ns) * 1e-9 > 15.0
                )
                net_disp_m = (
                    float(np.linalg.norm(trk.states_7d[-1, :3] - trk.states_7d[0, :3]))
                    if trk.states_7d.shape[0] >= 2
                    else 0.0
                )
                if (not has_spec_ev) and in_time_interior and (
                    dur_s < 18.0 or hits < 12 or net_disp_m < 60.0
                ):
                    report.n_short_tracks_dropped += 1
                    report.n_samples_dropped += int(trk.timestamps_ns.size)
                    continue

            if meets_coop and not meets_std:
                report.n_coop_tracks_exempted += 1

        surviving.append(trk)

    surviving.sort(key=lambda t: (t.start_ts_ns, t.track_uuid))
    report.n_tracks_out = len(surviving)
    report.n_samples_out = sum(int(t.timestamps_ns.size) for t in surviving)
    return surviving, report


def write_postprocess_report(report: PostprocessReport, out_json: Path) -> Path:
    """Serialize Stage 3.5 PostprocessReport sidecar (<stem>.postprocess.json)."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return out_json
