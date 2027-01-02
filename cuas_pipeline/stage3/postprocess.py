from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import linear_sum_assignment

from stage1.geo import wrap_angle_rad
from stage1.models import CanonicalMeasurement, MeasurementType
from stage3.attributes import AttributeFusionState, TrackAttributesSnapshot

_UNSET_TOKENS = frozenset({
    "",
    "unknown",
    "not applicable",
    "n/a",
    "na",
    "none",
    "null",
    "nan",
    "-",
})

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
_PHYSICAL_SKIN_MODALITIES = ("RADAR", "CAMERA", "EO", "IR", "OPTICAL", "ACOUSTIC", "LIDAR")
_PROTOCOL_ONLY_MODALITY_PREFIXES = ("CYBER", "PASSIVE-RF", "PASSIVE_RF", "UTM")
_PROTOCOL_ONLY_SENSOR_IDS = frozenset({
    "CEQX", "STUG", "VKYY", "QTVS", "ILYS", "MMJJ", "ORFH", "SMFS", "IKJX", "OEPS", "GTYT", "LJJX", "POST_FRAG",
})


@dataclass
class PostprocessConfig:
    """Configuration for Stage 3.5 global tracklet stitching, joint IMM-URTS refit, and topological pruning."""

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
    min_native_emission_dt_ms: int = 300
    native_gap_preserve_ms: int = 1_000
    friendly_serials: FrozenSet[str] = frozenset()

    # Stage 3.5 topological detectable-region, carrier air-split & surface-clutter pruning
    enable_topological_pruning: bool = True
    topo_min_fragments_for_gate: int = 20
    topo_min_episode_span_s: float = 60.0
    topo_n_az_bins: int = 24
    topo_omni_min_occupied_frac: float = 0.62
    topo_range_high_quantile: float = 0.95
    topo_range_low_quantile: float = 0.02
    topo_el_low_quantile: float = 0.03
    topo_el_high_quantile: float = 0.98
    topo_min_dets_per_sensor: int = 25
    topo_sensor_gap_bridge_s: float = 35.0
    topo_edge_range_band_frac: float = 0.08
    topo_edge_range_band_min_m: float = 90.0
    topo_interior_cov_threshold: float = 0.72
    topo_boundary_cov_threshold: float = 0.25
    topo_max_wrong_way_radial_mps: float = 3.5
    topo_episode_boundary_tol_s: float = 15.0
    topo_sensor_turn_on_off_tol_s: float = 15.0

    topo_direct_surface_agl_m: float = 35.0
    topo_max_surface_sigma_u_bonus_m: float = 4.0
    topo_extrap_max_agl_m: float = 85.0
    topo_min_observed_vert_rate_mps: float = 0.25
    topo_extrap_min_vert_rate_mps: float = 1.3
    topo_extrap_max_dt_s: float = 16.0
    topo_min_surface_event_duration_s: float = 6.0
    topo_min_takeoff_climb_m: float = 14.0
    topo_min_landing_descent_m: float = 14.0
    topo_min_airborne_peak_agl_m: float = 24.0
    topo_surface_clutter_p90_agl_m: float = 12.0
    topo_surface_clutter_peak_agl_m: float = 18.0
    topo_surface_clutter_max_alt_span_m: float = 11.0
    topo_surface_exempt_excursion_m: float = 120.0

    topo_split_backproj_max_s: float = 4.0
    topo_split_max_dist_m: float = 55.0
    topo_split_max_mahal_3d: float = 11.345
    topo_split_max_axis_pos_std_m: float = 25.0
    topo_split_resolution_sigma_m: float = 12.0
    topo_split_max_delta_v_mps: float = 18.0
    topo_split_min_parent_duration_s: float = 25.0
    topo_split_min_parent_hits: int = 15
    topo_split_min_parent_disp_m: float = 80.0
    topo_split_min_parent_agl_m: float = 25.0
    topo_split_min_parent_lead_s: float = 5.0
    topo_split_min_parent_continue_s: float = 5.0
    topo_split_min_child_duration_s: float = 6.0
    topo_split_min_child_hits: int = 5
    topo_split_min_post_divergence_m: float = 45.0
    topo_split_min_divergence_growth_m: float = 20.0

    topo_edge_skim_min_disp_m: float = 25.0
    topo_half_open_min_duration_s: float = 20.0
    topo_half_open_min_hits: int = 12
    topo_midair_both_min_duration_s: float = 75.0
    topo_midair_both_min_hits: int = 35
    topo_midair_both_min_disp_m: float = 180.0


@dataclass(frozen=True)
class PostprocessedNativeSample:
    """NativeTrackSample-compatible emission record produced after Stage 3.5 consolidation."""

    timestamp_ns: int
    track_uuid: str
    x_post: np.ndarray
    cov_pos_neu: np.ndarray
    attrs: TrackAttributesSnapshot
    uas_confidence: float

    @property
    def pos_neu(self) -> np.ndarray:
        return self.x_post[0:3]

    @property
    def vel_neu(self) -> np.ndarray:
        return self.x_post[3:6]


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
    has_range_or_pos_hit: bool = True
    has_3d_alt_hit: bool = True
    scenario_id: Optional[int] = None
    iteration_id: Optional[int] = None
    min_native_emission_dt_ms: int = 0
    native_gap_preserve_ms: int = 1_000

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

    def to_native_emissions(
        self,
        min_native_emission_dt_ms: Optional[int] = None,
        *,
        gap_preserve_ms: Optional[int] = None,
    ) -> List[PostprocessedNativeSample]:
        """
        Convert consolidated track into deduplicated, optionally cadence-coalesced native
        event-timestamp emission samples (preserving exact start/end and pre-gap endpoints).
        """
        eff_dt_ms = (
            self.min_native_emission_dt_ms
            if min_native_emission_dt_ms is None
            else int(min_native_emission_dt_ms)
        )
        eff_gap_ms = (
            self.native_gap_preserve_ms
            if gap_preserve_ms is None
            else int(gap_preserve_ms)
        )
        keep_indices = _coalesce_native_indices(
            self.timestamps_ns,
            min_dt_ms=eff_dt_ms,
            gap_preserve_ms=eff_gap_ms,
        )
        out: List[PostprocessedNativeSample] = []
        for k in keep_indices:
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
                vel_neu: Optional[np.ndarray] = None
                x_post: Optional[np.ndarray] = None

        ts_to_slot = {int(ts): idx for idx, ts in enumerate(slot_timestamps_ns)}
        by_slot: Dict[int, List[Any]] = {}
        for k in range(self.timestamps_ns.size):
            ts_k = int(self.timestamps_ns[k])
            slot_i = ts_to_slot.get(ts_k)
            if slot_i is None:
                continue
            cov_3 = _ensure_spd_3x3(self.covs_7d[k, :3, :3])
            try:
                smp = _SampledCls(
                    track_uuid=self.track_uuid,
                    pos_neu=self.states_7d[k, :3].copy(),
                    cov_pos_neu=cov_3,
                    attrs=self.attrs,
                    vel_neu=self.states_7d[k, 3:6].copy(),
                    x_post=self.states_7d[k].copy(),
                )
            except TypeError:
                smp = _SampledCls(
                    track_uuid=self.track_uuid,
                    pos_neu=self.states_7d[k, :3].copy(),
                    cov_pos_neu=cov_3,
                    attrs=self.attrs,
                )
            by_slot.setdefault(slot_i, []).append(smp)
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
                if hasattr(s, "x_post") and getattr(s, "x_post") is not None:
                    x = np.asarray(s.x_post, dtype=np.float64).ravel()
                else:
                    p = np.asarray(getattr(s, "pos_neu"), dtype=np.float64).ravel()[:3]
                    v_raw = getattr(s, "vel_neu", None)
                    v = np.asarray(v_raw if v_raw is not None else np.zeros(3), dtype=np.float64).ravel()[:3]
                    x = np.concatenate([p, v, [0.0]])
                if x.size < 7:
                    x = np.pad(x, (0, 7 - x.size))
                st_list.append(x[:7])
                c3 = np.asarray(
                    getattr(s, "cov_pos_neu", getattr(s, "cov_target_neu", np.eye(3) * 9.0)),
                    dtype=np.float64,
                )[:3, :3]
                cv_list.append(c3)

            last = uniq_s[-1]
            attrs = getattr(last, "attrs", None)
            if attrs is None:
                uas_fb = float(getattr(last, "uas_confidence", 0.85))
                attrs = TrackAttributesSnapshot(
                    str(getattr(last, "classification", "Unknown")),
                    float(getattr(last, "classification_confidence", 0.5)),
                    str(getattr(last, "identity", "Unknown")),
                    str(getattr(last, "uav_model", "Unknown")),
                    str(getattr(last, "protocol", "Unknown")),
                    str(getattr(last, "serial_number", "Unknown")),
                    str(getattr(last, "signal_frequency_band", "Unknown")),
                    float(1.0 - uas_fb),
                    uas_confidence=round(uas_fb, 4),
                )
            uas_c = float(
                getattr(
                    last,
                    "uas_confidence",
                    getattr(attrs, "uas_confidence", 1.0 - float(getattr(attrs, "clutter_prob", 0.15))),
                )
            )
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
    n_topological_tracks_dropped: int = 0
    n_surface_clutter_tracks_dropped: int = 0
    n_physical_sensors_modeled: int = 0
    n_native_emissions_out: int = 0
    n_native_emissions_coalesced: int = 0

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
    if val is None or isinstance(val, bool):
        return ""
    s = str(val).strip().strip("'\"").strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    if len(s) < 4 or s.lower() in _UNSET_TOKENS:
        return ""
    return s.upper()


def _coalesce_native_indices(
    timestamps_ns: np.ndarray,
    min_dt_ms: int = 0,
    gap_preserve_ms: int = 1_000,
) -> List[int]:
    """
    Return ascending indices from sorted `timestamps_ns` spaced by at least `min_dt_ms`
    inside continuous bursts while strictly preserving track start, track end, and
    the final sample immediately preceding any dropout gap > `gap_preserve_ms`.
    """
    n = int(timestamps_ns.size)
    if n == 0:
        return []
    if min_dt_ms <= 0 or n <= 2:
        return list(range(n))

    min_dt_ns = int(min_dt_ms) * 1_000_000
    gap_preserve_ns = max(min_dt_ns, int(gap_preserve_ms) * 1_000_000) if gap_preserve_ms > 0 else 0

    kept: List[int] = [0]
    last_ts = int(timestamps_ns[0])
    for k in range(1, n - 1):
        ts_k = int(timestamps_ns[k])
        dt_prev = ts_k - last_ts
        is_pre_gap = gap_preserve_ns > 0 and (int(timestamps_ns[k + 1]) - ts_k) > gap_preserve_ns
        if dt_prev >= min_dt_ns or (is_pre_gap and ts_k > last_ts):
            kept.append(k)
            last_ts = ts_k

    ts_end = int(timestamps_ns[n - 1])
    if ts_end > last_ts:
        kept.append(n - 1)
    else:
        # Replace penultimate duplicate timestamp with the latest state at the same timestamp
        kept[-1] = n - 1
    return kept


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
        scaled = self._gamma * L.T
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

        x_comb = w_pred[0] * xps[0] + w_pred[1] * xps[1] + w_pred[2] * xps[2]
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
        is_frozen = ("is_frozen_hold" in meas.preprocess_flags) or bool(meas.metadata and meas.metadata.get("is_frozen_hold"))
        is_post_frag = (meas.canonical_sensor_id or meas.sensor_id or "") == "POST_FRAG"
        is_cartesian_pos = meas.meas_type in (
            MeasurementType.POS_3D,
            MeasurementType.POS_3D_VEL_3D,
            MeasurementType.POS_3D_VEL_2D,
            MeasurementType.POS_2D,
        )
        pos_dim = 2 if meas.meas_type == MeasurementType.POS_2D else (3 if is_cartesian_pos else 0)
        ceil_var = base_diag * 4.0

        if meas.R is not None and meas.R.shape == (dim, dim) and np.all(np.isfinite(meas.R)):
            R_use = 0.5 * (meas.R + meas.R.T)
            diag_idx = np.arange(dim)
            R_use[diag_idx, diag_idx] = np.maximum(R_use[diag_idx, diag_idx], reg_floor)
            if (not is_frozen) and (not is_post_frag) and pos_dim > 0:
                pos_ratios = np.diag(R_use)[:pos_dim] / np.maximum(ceil_var[:pos_dim], 1e-6)
                if float(np.max(pos_ratios)) > 1.0:
                    s_vec = np.ones(dim, dtype=np.float64)
                    s_vec[:pos_dim] = np.minimum(1.0, 1.0 / np.sqrt(np.maximum(pos_ratios, 1.0)))
                    R_use = (R_use * s_vec[:, None]) * s_vec[None, :]
        elif meas.reported_stds is not None and meas.reported_stds.size == dim:
            v = np.where(np.isfinite(meas.reported_stds) & (meas.reported_stds > 0.0), meas.reported_stds ** 2, base_diag)
            v = np.maximum(v, 0.25 * base_diag)
            if (not is_frozen) and pos_dim > 0:
                v[:pos_dim] = np.minimum(v[:pos_dim], ceil_var[:pos_dim])
            R_use = np.diag(v)
        else:
            R_use = np.diag(base_diag.copy())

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
            dZ[:, ax] = np.asarray(wrap_angle_rad(dZ[:, ax]), dtype=np.float64)

        dX = sig - x
        S = (dZ.T * self._wc) @ dZ + R
        S = 0.5 * (S + S.T) + np.eye(m_dim, dtype=np.float64) * 1e-6
        Pxz = (dX.T * self._wc) @ dZ

        innov = meas.z[:m_dim] - z_mean
        for ax in ang_axes:
            innov[ax] = float(np.asarray(wrap_angle_rad(float(innov[ax]))).item())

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
                    xj = mu_ij[0] * mode_x[0] + mu_ij[1] * mode_x[1] + mu_ij[2] * mode_x[2]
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

            xc = mu[0] * mode_x[0] + mu[1] * mode_x[1] + mu[2] * mode_x[2]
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
            if merged_af is not None and f.attr_state is not None:
                merged_af.merge_from(f.attr_state)
        if merged_af is not None:
            snap = merged_af.snapshot()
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
    win_cls = max(non_unk_cls, key=lambda k: non_unk_cls[k]) if non_unk_cls else _pick_field("classification")
    win_cls_conf = float(np.clip(max(float(f.attrs.classification_confidence) for f in chain), 0.0, 0.99))
    avg_clutter = float(np.clip(
        np.average([float(getattr(f.attrs, "clutter_prob", 1.0 - f.uas_confidence)) for f in chain], weights=weights),
        0.01,
        0.99,
    ))
    s_bayes = max(1.0 - avg_clutter, max(f.uas_confidence for f in chain))
    rho = 1.0 - math.exp(-float(total_hits) / 8.0 - max(duration_s, 0.0) / 6.0)
    s_cnt = max(1, len(norm_skeys))
    if s_cnt >= 2 or is_coop:
        mod = float(np.clip(0.38 + 0.62 * rho + min(0.14 * (s_cnt - 1) + (0.15 if is_coop else 0.0), 0.28), 0.20, 1.0))
        uas_conf = float(np.clip(max(s_bayes * mod, max(f.uas_confidence for f in chain)), 0.01, 0.99))
    else:
        mod = float(np.clip(0.28 + 0.58 * rho, 0.15, 0.86))
        uas_conf = float(np.clip(min(max(s_bayes * mod, max(f.uas_confidence for f in chain)), 0.86), 0.01, 0.86))

    eff_clutter = float(np.clip(1.0 - uas_conf, 0.01, 0.99))
    snap = TrackAttributesSnapshot(
        win_cls,
        round(win_cls_conf, 4),
        _pick_field("identity"),
        _pick_field("uav_model"),
        _pick_field("protocol"),
        _pick_field("serial_number"),
        _pick_field("signal_frequency_band"),
        round(eff_clutter, 4),
        uas_confidence=round(uas_conf, 4),
    )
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
    if dt_ab > 8.0 and not same_oid and max(a.uas_confidence, b.uas_confidence) < 0.80:
        return None

    dt_pos = max(dt_ab, 0.0)
    if dt_ab >= 0.0:
        xa_end = a.states_7d[-1]
        xb_beg = b.states_7d[0]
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


def _fragment_has_3d_alt(frag: TrackFragment) -> bool:
    if not frag.measurements:
        return bool(frag.has_3d_alt_hit)
    if any(
        m.meas_type in (
            MeasurementType.POS_3D,
            MeasurementType.POS_3D_VEL_3D,
            MeasurementType.POS_3D_VEL_2D,
            MeasurementType.SPHERICAL_3D,
        )
        for m in frag.measurements
        if m.canonical_sensor_id != "POST_FRAG"
    ):
        return True
    return False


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
        single.has_3d_alt_hit = _fragment_has_3d_alt(f)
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

    clean_meas = [m for m in meas_union if m.canonical_sensor_id != "POST_FRAG"]
    has_pos_hit = any(f.has_range_or_pos_hit for f in chain)
    has_3d_hit = any(_fragment_has_3d_alt(f) for f in chain)
    scen_id = next((f.scenario_id for f in chain if f.scenario_id is not None), None)
    iter_id = next((f.iteration_id for f in chain if f.iteration_id is not None), None)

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
        measurements=clean_meas,
        attr_state=merged_af,
        stitched_from_uuids=merged_uuids,
        has_range_or_pos_hit=has_pos_hit,
        has_3d_alt_hit=has_3d_hit,
        scenario_id=scen_id,
        iteration_id=iter_id,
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
        parts = [p for p in sk.upper().replace(":", "_").split("_") if p]
        if any(p in _COOP_SENSORS or "UTM" in p for p in parts):
            return True
    for m in frag.measurements:
        cid = (m.canonical_sensor_id or m.sensor_id or "").strip().upper()
        mod = (m.modality or "").upper()
        if cid in _COOP_SENSORS or mod.startswith("UTM"):
            return True
    return False


# =============================================================================
# STAGE 3.5 TOPOLOGICAL DETECTABLE-REGION, AIR-SPLIT & SURFACE-CLUTTER GATE
# =============================================================================
@dataclass
class _PolarSensorEnvelope:
    sensor_key: str
    sensor_neu: np.ndarray
    active_intervals_s: List[Tuple[float, float]]
    is_omnidirectional: bool
    n_bins: int
    bin_occupied: np.ndarray
    bin_r_max_m: np.ndarray
    r_min_m: float
    el_min_rad: float
    el_max_rad: float
    has_3d_elevation: bool = True
    p_detect_interior: float = 0.88


class _TopologicalRegionEvaluator:
    """Self-contained multi-sensor polar-temporal detectable-region & ground-surface proxy for Stage 3.5."""

    def __init__(
        self,
        t0_ns: int,
        ep_start_s: float,
        ep_end_s: float,
        ground_pts_neu: np.ndarray,
        envelopes: Dict[str, _PolarSensorEnvelope],
        cfg: PostprocessConfig,
    ) -> None:
        self.t0_ns = t0_ns
        self.ep_start_s = ep_start_s
        self.ep_end_s = ep_end_s
        self.ground_pts_neu = ground_pts_neu
        self.envelopes = envelopes
        self.cfg = cfg

    def ground_u_at(self, n_m: float, e_m: float) -> float:
        if self.ground_pts_neu.shape[0] == 0:
            return 0.0
        if self.ground_pts_neu.shape[0] == 1:
            return float(self.ground_pts_neu[0, 2])
        d_h = np.hypot(self.ground_pts_neu[:, 0] - n_m, self.ground_pts_neu[:, 1] - e_m)
        w = 1.0 / np.maximum(d_h, 35.0) ** 2
        return float(np.sum(w * self.ground_pts_neu[:, 2]) / np.sum(w))

    def agl_batch(self, pts_neu: np.ndarray) -> np.ndarray:
        if self.ground_pts_neu.shape[0] == 0:
            return pts_neu[:, 2].copy()
        if self.ground_pts_neu.shape[0] == 1:
            return pts_neu[:, 2] - float(self.ground_pts_neu[0, 2])
        d_h = np.hypot(
            pts_neu[:, 0:1] - self.ground_pts_neu[:, 0],
            pts_neu[:, 1:2] - self.ground_pts_neu[:, 1],
        )
        w = 1.0 / np.maximum(d_h, 35.0) ** 2
        g_u = np.sum(w * self.ground_pts_neu[:, 2], axis=-1) / np.sum(w, axis=-1)
        return pts_neu[:, 2] - g_u

    def query_endpoint(
        self,
        pos_neu: np.ndarray,
        t_rel_s: float,
        vel_neu: np.ndarray,
        *,
        has_3d_alt: bool,
    ) -> Dict[str, Any]:
        cfg = self.cfg
        agl = float(pos_neu[2]) - self.ground_u_at(float(pos_neu[0]), float(pos_neu[1]))
        p_miss_prod = 1.0
        any_edge_hit = False
        any_strict_interior = False
        any_preexisting_interior = False
        any_continuing_interior = False
        cand_turn_on = False
        cand_turn_off = False

        best_cs = -1.0
        best_on_outer_edge = False
        best_rad_v: Optional[float] = None
        v_h_speed = float(math.hypot(float(vel_neu[0]), float(vel_neu[1])))

        for env in self.envelopes.values():
            is_time_active = False
            just_turned_on = False
            just_turning_off = False
            for t_on, t_off in env.active_intervals_s:
                if (t_on - 1.0) <= t_rel_s <= (t_off + 1.0):
                    is_time_active = True
                    if abs(t_rel_s - t_on) <= cfg.topo_sensor_turn_on_off_tol_s and t_on > (
                        self.ep_start_s + cfg.topo_episode_boundary_tol_s
                    ):
                        just_turned_on = True
                    if abs(t_off - t_rel_s) <= cfg.topo_sensor_turn_on_off_tol_s and t_off < (
                        self.ep_end_s - cfg.topo_episode_boundary_tol_s
                    ):
                        just_turning_off = True
                    break

            dp = pos_neu - env.sensor_neu
            rh = float(math.hypot(float(dp[0]), float(dp[1])))
            r3 = float(math.sqrt(rh * rh + float(dp[2]) ** 2))
            if r3 < 1.0:
                continue
            az = math.atan2(float(dp[1]), float(dp[0]))
            el = math.atan2(float(dp[2]), max(rh, 1e-3))

            b_idx = int(((az + math.pi) / (2.0 * math.pi)) * env.n_bins) % env.n_bins
            az_in = bool(env.is_omnidirectional or env.bin_occupied[b_idx])
            prev_b = (b_idx - 1) % env.n_bins
            next_b = (b_idx + 1) % env.n_bins
            az_near_sector_edge = (not env.is_omnidirectional) and az_in and (
                (not env.bin_occupied[prev_b]) or (not env.bin_occupied[next_b])
            )

            r_lim = float(env.bin_r_max_m[b_idx])
            edge_band_m = max(cfg.topo_edge_range_band_min_m, cfg.topo_edge_range_band_frac * r_lim)

            if not is_time_active:
                if az_in and r3 <= r_lim * 1.05:
                    for t_on, t_off in env.active_intervals_s:
                        if abs(t_rel_s - t_on) <= cfg.topo_sensor_turn_on_off_tol_s and t_on > (
                            self.ep_start_s + cfg.topo_episode_boundary_tol_s
                        ):
                            cand_turn_on = True
                        if abs(t_off - t_rel_s) <= cfg.topo_sensor_turn_on_off_tol_s and t_off < (
                            self.ep_end_s - cfg.topo_episode_boundary_tol_s
                        ):
                            cand_turn_off = True
                continue

            if just_turned_on and az_in and r3 <= r_lim * 1.05:
                cand_turn_on = True
            if just_turning_off and az_in and r3 <= r_lim * 1.05:
                cand_turn_off = True

            if not az_in:
                if (env.bin_occupied[prev_b] or env.bin_occupied[next_b]) and r3 <= r_lim * 1.05:
                    any_edge_hit = True
                continue

            sensor_on_edge = False
            on_outer_edge = False
            if r3 <= max(env.r_min_m, r_lim - edge_band_m):
                c_r = 1.0
            elif r3 <= r_lim + 0.5 * edge_band_m:
                c_r = float(np.clip((r_lim + 0.5 * edge_band_m - r3) / (1.5 * edge_band_m), 0.0, 1.0))
                sensor_on_edge = True
                on_outer_edge = True
            else:
                c_r = 0.0

            if env.has_3d_elevation:
                el_margin_rad = math.radians(1.5)
                if el < env.el_min_rad - el_margin_rad or el > env.el_max_rad + math.radians(4.0):
                    c_el = 0.15
                    if c_r > 0.0:
                        sensor_on_edge = True
                elif el < env.el_min_rad + el_margin_rad or el > env.el_max_rad - math.radians(3.0):
                    c_el = 0.65
                    sensor_on_edge = True
                else:
                    c_el = 1.0
            else:
                c_el = 1.0

            c_az = 0.65 if az_near_sector_edge else 1.0
            if az_near_sector_edge and c_r > 0.0:
                sensor_on_edge = True

            c_s = c_r * c_el * c_az
            if c_s > best_cs:
                best_cs = c_s
                best_on_outer_edge = on_outer_edge
                if on_outer_edge and rh > 10.0:
                    best_rad_v = float((dp[0] * vel_neu[0] + dp[1] * vel_neu[1]) / rh)
                else:
                    best_rad_v = None

            if sensor_on_edge:
                any_edge_hit = True
            elif c_s >= 0.99:
                any_strict_interior = True
                if not just_turned_on:
                    any_preexisting_interior = True
                if not just_turning_off:
                    any_continuing_interior = True

            p_miss_prod *= (1.0 - env.p_detect_interior * c_s)

        p_cov = float(1.0 - p_miss_prod)
        near_turn_on = bool(cand_turn_on and not any_preexisting_interior)
        near_turn_off = bool(cand_turn_off and not any_continuing_interior)
        near_spatial_boundary = bool(
            (not any_strict_interior) and (any_edge_hit or p_cov < cfg.topo_interior_cov_threshold)
        )
        above_surface = (not has_3d_alt) or (agl > cfg.topo_direct_surface_agl_m)
        is_interior = (
            (any_strict_interior or p_cov >= cfg.topo_interior_cov_threshold)
            and not near_spatial_boundary
            and above_surface
            and not near_turn_on
            and not near_turn_off
        )

        rad_v = float(best_rad_v) if best_rad_v is not None else 0.0
        enforce_flux = bool(
            best_on_outer_edge
            and best_rad_v is not None
            and above_surface
            and p_cov >= cfg.topo_boundary_cov_threshold
            and v_h_speed >= 3.0
        )
        can_enter = bool((not is_interior) and ((not enforce_flux) or rad_v <= cfg.topo_max_wrong_way_radial_mps))
        can_exit = bool((not is_interior) and ((not enforce_flux) or rad_v >= -cfg.topo_max_wrong_way_radial_mps))

        return {
            "p_cov": p_cov,
            "agl_m": agl,
            "is_interior": is_interior,
            "can_enter": can_enter,
            "can_exit": can_exit,
            "near_turn_on": near_turn_on,
            "near_turn_off": near_turn_off,
        }


def _is_physical_skin_channel(skey: str, modality: str) -> bool:
    mod_u = modality.strip().upper()
    if any(mod_u.startswith(pref) for pref in _PROTOCOL_ONLY_MODALITY_PREFIXES):
        return False
    parts = [p for p in skey.strip().upper().replace(":", "_").split("_") if p]
    sid = parts[-1] if parts else ""
    if sid in _PROTOCOL_ONLY_SENSOR_IDS:
        return False
    if any(tok in mod_u for tok in _PHYSICAL_SKIN_MODALITIES):
        return True
    return sid == "YXAB"


def _project_meas_3d_for_topo(m: CanonicalMeasurement) -> Optional[Tuple[np.ndarray, bool]]:
    mt = m.meas_type
    z = np.asarray(m.z, dtype=np.float64).ravel()
    if mt in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D):
        if z.size >= 3 and np.all(np.isfinite(z[:3])):
            return z[:3].copy(), True
        return None
    if mt == MeasurementType.SPHERICAL_3D:
        if z.size >= 3 and np.all(np.isfinite(z[:3])) and m.sensor_neu.size >= 3 and np.all(np.isfinite(m.sensor_neu[:3])):
            r, az, el = float(z[0]), float(z[1]), float(z[2])
            if 2.0 <= r <= 25_000.0:
                rh = r * math.cos(el)
                return np.array([m.sensor_neu[0] + rh * math.cos(az), m.sensor_neu[1] + rh * math.sin(az), m.sensor_neu[2] + r * math.sin(el)]), True
        return None
    if mt == MeasurementType.POLAR_2D:
        if z.size >= 2 and np.all(np.isfinite(z[:2])) and m.sensor_neu.size >= 3 and np.all(np.isfinite(m.sensor_neu[:3])):
            r, az = float(z[0]), float(z[1])
            if 2.0 <= r <= 25_000.0:
                return np.array([m.sensor_neu[0] + r * math.cos(az), m.sensor_neu[1] + r * math.sin(az), m.sensor_neu[2] + 50.0]), False
    return None


def _build_topological_region_from_episode(
    fragments: Sequence[TrackFragment],
    raw_measurements: Optional[Sequence[CanonicalMeasurement]],
    t0_ns: int,
    ep_end_s: float,
    cfg: PostprocessConfig,
) -> Optional[_TopologicalRegionEvaluator]:
    """Fit multi-sensor polar-temporal detectable region from raw or fragment-attached calibrated detections."""
    pooled: List[CanonicalMeasurement] = []
    seen_ids: Set[int] = set()
    if raw_measurements:
        for m in raw_measurements:
            mid = id(m)
            if mid not in seen_ids:
                seen_ids.add(mid)
                pooled.append(m)
    for f in fragments:
        for m in f.measurements:
            mid = id(m)
            if mid not in seen_ids:
                seen_ids.add(mid)
                pooled.append(m)

    if len(pooled) < cfg.topo_min_dets_per_sensor:
        return None

    by_sensor: Dict[str, List[Tuple[str, float, np.ndarray, np.ndarray, bool]]] = {}
    sensor_ground_pts: List[np.ndarray] = []
    home_pts: List[np.ndarray] = []
    terrain_3d_pts: List[np.ndarray] = []
    seen_skeys: Set[str] = set()

    for m in pooled:
        if m.is_quarantined or (m.canonical_sensor_id or "") == "POST_FRAG":
            continue
        p_res = _project_meas_3d_for_topo(m)
        if p_res is None:
            continue
        p3, has_3d = p_res
        flags = m.preprocess_flags or ()
        if "home_ground_station" in flags:
            home_pts.append(p3)
            continue
        if float(getattr(m, "clutter_prior", 0.25)) >= 0.70:
            continue

        t_u = (m.team or "").strip().upper()
        c_u = (m.canonical_sensor_id or m.sensor_id or "").strip().upper()
        skey = f"{t_u}_{c_u}" if t_u else c_u
        s_arr = np.asarray(m.sensor_neu, dtype=np.float64).ravel()[:3]
        if s_arr.size == 3 and np.all(np.isfinite(s_arr)) and abs(float(s_arr[2])) < 5_000.0:
            if not (abs(float(s_arr[0])) < 1e-3 and abs(float(s_arr[1])) < 1e-3 and abs(float(s_arr[2])) > 50.0):
                if skey not in seen_skeys:
                    sensor_ground_pts.append(s_arr.copy())
                    seen_skeys.add(skey)
        t_rel_s = (int(m.timestamp_ns) - t0_ns) * 1e-9
        by_sensor.setdefault(skey, []).append((str(m.modality or "").upper(), t_rel_s, s_arr, p3, has_3d))
        if has_3d and -25.0 <= float(p3[2]) <= 35.0:
            terrain_3d_pts.append(p3)

    base_ground = sensor_ground_pts + home_pts
    base_arr = np.asarray(base_ground, dtype=np.float64).reshape(-1, 3) if base_ground else np.empty((0, 3), dtype=np.float64)

    # Cap any sub-sensor terrain depression at <= 8.0 m below local sensor ground so radar multipath never sinks pads
    valley_anchors: List[np.ndarray] = []
    if len(terrain_3d_pts) >= 24 and base_arr.shape[0] > 0:
        t_mat = np.vstack(terrain_3d_pts)
        gx = np.floor(t_mat[:, 0] / 250.0).astype(np.int64)
        gy = np.floor(t_mat[:, 1] / 250.0).astype(np.int64)
        buckets: Dict[Tuple[int, int], List[int]] = {}
        for idx_pt in range(t_mat.shape[0]):
            buckets.setdefault((int(gx[idx_pt]), int(gy[idx_pt])), []).append(idx_pt)
        for idxs in buckets.values():
            if len(idxs) < 16:
                continue
            sub = t_mat[idxs]
            cn, ce = float(np.median(sub[:, 0])), float(np.median(sub[:, 1]))
            d_h = np.hypot(base_arr[:, 0] - cn, base_arr[:, 1] - ce)
            w = 1.0 / np.maximum(d_h, 35.0) ** 2
            u_ref = float(np.sum(w * base_arr[:, 2]) / np.sum(w))
            u_q10 = float(np.quantile(sub[:, 2], 0.10))
            if u_q10 < u_ref - 3.0:
                valley_anchors.append(np.array([cn, ce, max(u_q10, u_ref - 8.0)], dtype=np.float64))

    all_ground = base_ground + valley_anchors
    ground_arr = np.asarray(all_ground, dtype=np.float64).reshape(-1, 3) if all_ground else np.empty((0, 3), dtype=np.float64)

    envelopes: Dict[str, _PolarSensorEnvelope] = {}
    B = cfg.topo_n_az_bins
    for skey, items in by_sensor.items():
        if len(items) < cfg.topo_min_dets_per_sensor:
            continue
        mod = items[0][0]
        if not _is_physical_skin_channel(skey, mod):
            continue

        valid_s = [it[2] for it in items if it[2].size == 3 and np.all(np.isfinite(it[2]))]
        if valid_s:
            s_origin = np.median(np.vstack(valid_s), axis=0)
        else:
            pts_all = np.vstack([it[3] for it in items])
            med_ne = np.median(pts_all[:, :2], axis=0)
            s_origin = np.array([float(med_ne[0]), float(med_ne[1]), 0.0], dtype=np.float64)

        ts_sorted = np.sort(np.array([it[1] for it in items], dtype=np.float64))
        if ts_sorted.size <= 1:
            intervals = [(float(ts_sorted[0]), float(ts_sorted[0]))] if ts_sorted.size == 1 else []
        else:
            diffs = np.diff(ts_sorted)
            pos_d = diffs[diffs > 1e-3]
            adap = float(np.quantile(pos_d, 0.98) * 6.0) if pos_d.size >= 10 else cfg.topo_sensor_gap_bridge_s
            b_gap = max(cfg.topo_sensor_gap_bridge_s, min(adap, 120.0))
            cuts = np.flatnonzero(diffs > b_gap) + 1
            intervals = [(float(s[0]), float(s[-1])) for s in np.split(ts_sorted, cuts) if s.size > 0]

        pts = np.vstack([it[3] for it in items])
        flags_3d = np.array([it[4] for it in items], dtype=bool)
        dp = pts - s_origin[None, :]
        rh = np.hypot(dp[:, 0], dp[:, 1])
        r3 = np.sqrt(rh * rh + dp[:, 2] ** 2)
        keep = r3 >= 2.0
        if int(np.sum(keep)) < cfg.topo_min_dets_per_sensor:
            continue
        dp, rh, r3, flags_3d = dp[keep], rh[keep], r3[keep], flags_3d[keep]
        az = np.arctan2(dp[:, 1], dp[:, 0])
        el = np.arctan2(dp[:, 2], np.maximum(rh, 1e-3))

        has_3d_el = bool(np.mean(flags_3d) >= 0.50)
        r_min = float(np.quantile(r3, cfg.topo_range_low_quantile))
        r_g95 = float(np.quantile(r3, cfg.topo_range_high_quantile))
        el_3d = el[flags_3d] if np.any(flags_3d) else el
        el_min = float(np.quantile(el_3d, cfg.topo_el_low_quantile)) if has_3d_el else math.radians(-10.0)
        el_max = float(np.quantile(el_3d, cfg.topo_el_high_quantile)) if has_3d_el else math.radians(80.0)

        b_idx = np.floor(((az + math.pi) / (2.0 * math.pi)) * B).astype(int) % B
        bin_counts = np.bincount(b_idx, minlength=B)
        raw_occ = bin_counts >= max(2, int(0.005 * len(r3)))
        closed_occ = raw_occ.copy()
        for b in range(B):
            if not raw_occ[b] and raw_occ[(b - 1) % B] and raw_occ[(b + 1) % B]:
                closed_occ[b] = True

        is_omni = float(np.mean(closed_occ)) >= cfg.topo_omni_min_occupied_frac
        bin_r = np.full(B, r_g95, dtype=np.float64)
        for b in range(B):
            in_b = r3[b_idx == b]
            if in_b.size >= 8:
                bin_r[b] = float(np.quantile(in_b, cfg.topo_range_high_quantile))
            elif is_omni:
                bin_r[b] = r_g95
            elif closed_occ[b]:
                nbrs = r3[(b_idx == ((b - 1) % B)) | (b_idx == b) | (b_idx == ((b + 1) % B))]
                bin_r[b] = float(np.quantile(nbrs, cfg.topo_range_high_quantile)) if nbrs.size >= 5 else r_g95
            else:
                bin_r[b] = 0.0

        sm_r = bin_r.copy()
        for b in range(B):
            if is_omni or closed_occ[b]:
                vals = [bin_r[b], bin_r[b], bin_r[b]]
                for nb in ((b - 1) % B, (b + 1) % B):
                    if is_omni or closed_occ[nb]:
                        vals.append(bin_r[nb])
                sm_r[b] = min(float(np.mean(vals)), 1.25 * r_g95)

        envelopes[skey] = _PolarSensorEnvelope(
            sensor_key=skey,
            sensor_neu=s_origin,
            active_intervals_s=intervals,
            is_omnidirectional=is_omni,
            n_bins=B,
            bin_occupied=np.ones(B, dtype=bool) if is_omni else closed_occ,
            bin_r_max_m=sm_r,
            r_min_m=r_min,
            el_min_rad=el_min,
            el_max_rad=el_max,
            has_3d_elevation=has_3d_el,
        )

    if not envelopes:
        return None

    return _TopologicalRegionEvaluator(
        t0_ns=t0_ns,
        ep_start_s=0.0,
        ep_end_s=ep_end_s,
        ground_pts_neu=ground_arr,
        envelopes=envelopes,
        cfg=cfg,
    )


def _endpoint_vert_rate(ts_s: np.ndarray, u_m: np.ndarray, state_vu: float, *, at_start: bool) -> float:
    n = ts_s.size
    if n < 2:
        return float(state_vu)
    if at_start:
        hi = max(int(np.searchsorted(ts_s, float(ts_s[0]) + 6.0, side="right")), min(n, 4))
        tw, uw = ts_s[:hi], u_m[:hi]
    else:
        lo = min(int(np.searchsorted(ts_s, float(ts_s[-1]) - 6.0, side="left")), max(0, n - 4))
        tw, uw = ts_s[lo:], u_m[lo:]
    span = float(tw[-1] - tw[0]) if tw.size >= 2 else 0.0
    if span >= 1.0 and tw.size >= 2:
        tc = tw - float(np.mean(tw))
        denom = float(np.dot(tc, tc))
        if denom > 1e-9:
            vu_reg = float(np.dot(tc, uw - float(np.mean(uw))) / denom)
            if abs(float(state_vu)) > 1e-3 and np.isfinite(state_vu) and (vu_reg * float(state_vu) >= 0.0):
                return 0.65 * vu_reg + 0.35 * float(state_vu)
            return vu_reg
    if span > 0.2:
        return float((uw[-1] - uw[0]) / span)
    return float(state_vu)


def _liftoff_idx(ts_s: np.ndarray, pos: np.ndarray) -> int:
    p0 = pos[0]
    k_lift = 0
    for k in range(1, pos.shape[0]):
        if math.hypot(float(pos[k, 0] - p0[0]), float(pos[k, 1] - p0[1])) <= 25.0 and abs(float(pos[k, 2] - p0[2])) <= 5.0:
            k_lift = k
        else:
            break
    return min(k_lift, max(0, len(ts_s) - 2))


def _touchdown_idx(ts_s: np.ndarray, pos: np.ndarray) -> int:
    p1 = pos[-1]
    k_td = pos.shape[0] - 1
    for k in range(pos.shape[0] - 2, -1, -1):
        if math.hypot(float(pos[k, 0] - p1[0]), float(pos[k, 1] - p1[1])) <= 25.0 and abs(float(pos[k, 2] - p1[2])) <= 5.0:
            k_td = k
        else:
            break
    return max(k_td, min(1, len(ts_s) - 1))


def _has_valid_takeoff(
    ts_s: np.ndarray,
    states_7d: np.ndarray,
    covs_7d: np.ndarray,
    agl_series: np.ndarray,
    has_3d_alt: bool,
    region: _TopologicalRegionEvaluator,
) -> Optional[str]:
    cfg = region.cfg
    dur = float(ts_s[-1] - ts_s[0]) if ts_s.size >= 2 else 0.0
    if (not has_3d_alt) or dur < cfg.topo_min_surface_event_duration_s:
        return None
    agl0 = float(agl_series[0])
    peak_agl = float(np.max(agl_series))
    net_climb = peak_agl - agl0
    if net_climb < cfg.topo_min_takeoff_climb_m or (
        peak_agl < cfg.topo_min_airborne_peak_agl_m and net_climb < 1.25 * cfg.topo_min_takeoff_climb_m
    ):
        return None

    k_lift = _liftoff_idx(ts_s, states_7d[:, :3])
    t_lift = float(ts_s[k_lift])
    agl_lift = float(agl_series[k_lift])
    sig_bonus = min(0.5 * math.sqrt(max(float(covs_7d[k_lift, 2, 2]), 4.0)), cfg.topo_max_surface_sigma_u_bonus_m)
    vu_eff = _endpoint_vert_rate(ts_s[k_lift:], states_7d[k_lift:, 2], float(states_7d[k_lift, 5]), at_start=True)
    had_dwell = (t_lift - float(ts_s[0])) >= 4.0

    if -45.0 <= agl_lift <= (cfg.topo_direct_surface_agl_m + sig_bonus) and (
        vu_eff >= cfg.topo_min_observed_vert_rate_mps or had_dwell
    ):
        return "observed_low_agl"
    if 0.0 < agl_lift <= cfg.topo_extrap_max_agl_m and vu_eff >= cfg.topo_extrap_min_vert_rate_mps:
        dt_c = agl_lift / vu_eff
        if dt_c <= cfg.topo_extrap_max_dt_s and (t_lift - dt_c) >= (region.ep_start_s - 10.0):
            return "kinematic_extrapolated"
    return None


def _has_valid_landing(
    ts_s: np.ndarray,
    states_7d: np.ndarray,
    covs_7d: np.ndarray,
    agl_series: np.ndarray,
    has_3d_alt: bool,
    region: _TopologicalRegionEvaluator,
) -> Optional[str]:
    cfg = region.cfg
    dur = float(ts_s[-1] - ts_s[0]) if ts_s.size >= 2 else 0.0
    if (not has_3d_alt) or dur < cfg.topo_min_surface_event_duration_s:
        return None
    agl1 = float(agl_series[-1])
    peak_agl = float(np.max(agl_series))
    net_descent = peak_agl - agl1
    if net_descent < cfg.topo_min_landing_descent_m or (
        peak_agl < cfg.topo_min_airborne_peak_agl_m and net_descent < 1.25 * cfg.topo_min_landing_descent_m
    ):
        return None

    k_td = _touchdown_idx(ts_s, states_7d[:, :3])
    t_td = float(ts_s[k_td])
    agl_td = float(agl_series[k_td])
    sig_bonus = min(0.5 * math.sqrt(max(float(covs_7d[k_td, 2, 2]), 4.0)), cfg.topo_max_surface_sigma_u_bonus_m)
    vu_eff = _endpoint_vert_rate(ts_s[: k_td + 1], states_7d[: k_td + 1, 2], float(states_7d[k_td, 5]), at_start=False)
    had_dwell = (float(ts_s[-1]) - t_td) >= 4.0

    if -45.0 <= agl_td <= (cfg.topo_direct_surface_agl_m + sig_bonus) and (
        vu_eff <= -cfg.topo_min_observed_vert_rate_mps or had_dwell
    ):
        return "observed_low_agl"
    if 0.0 < agl_td <= cfg.topo_extrap_max_agl_m and vu_eff <= -cfg.topo_extrap_min_vert_rate_mps:
        dt_c = agl_td / (-vu_eff)
        if dt_c <= cfg.topo_extrap_max_dt_s and (t_td + dt_c) <= (region.ep_end_s + 10.0):
            return "kinematic_extrapolated"
    return None


def _cap_pos_cov_3x3(P3: np.ndarray, max_std: float) -> np.ndarray:
    out = 0.5 * (P3 + P3.T)
    mv = max_std * max_std
    for d_i in range(3):
        if out[d_i, d_i] > mv:
            s = math.sqrt(mv / float(out[d_i, d_i]))
            out[d_i, :] *= s
            out[:, d_i] *= s
    return out


def _interp_pos_s(ts_s: np.ndarray, states_7d: np.ndarray, tq: float) -> np.ndarray:
    idx = int(np.searchsorted(ts_s, tq))
    if idx <= 0:
        return states_7d[0, :3] + states_7d[0, 3:6] * float(tq - ts_s[0])
    if idx >= ts_s.size:
        return states_7d[-1, :3] + states_7d[-1, 3:6] * float(tq - ts_s[-1])
    t0, t1 = float(ts_s[idx - 1]), float(ts_s[idx])
    a = (tq - t0) / max(t1 - t0, 1e-6)
    return (1.0 - a) * states_7d[idx - 1, :3] + a * states_7d[idx, :3]


def _interp_6d_s(ts_s: np.ndarray, states_7d: np.ndarray, covs_7d: np.ndarray, tq: float) -> Tuple[np.ndarray, np.ndarray]:
    idx = int(np.searchsorted(ts_s, tq))
    if idx <= 0:
        dt = float(tq - ts_s[0])
        x = states_7d[0, :6].copy()
        x[:3] += x[3:6] * dt
        P = covs_7d[0, :6, :6].copy()
        P[:3, :3] += (dt * dt) * P[3:6, 3:6]
        return x, P
    if idx >= ts_s.size:
        dt = float(tq - ts_s[-1])
        x = states_7d[-1, :6].copy()
        x[:3] += x[3:6] * dt
        P = covs_7d[-1, :6, :6].copy()
        P[:3, :3] += (dt * dt) * P[3:6, 3:6]
        return x, P
    t0, t1 = float(ts_s[idx - 1]), float(ts_s[idx])
    a = (tq - t0) / max(t1 - t0, 1e-6)
    x = (1.0 - a) * states_7d[idx - 1, :6] + a * states_7d[idx, :6]
    P = (1.0 - a) * covs_7d[idx - 1, :6, :6] + a * covs_7d[idx, :6, :6]
    return x, P


def _has_carrier_split_or_merge(
    child_idx: int,
    tracks: Sequence[TrackFragment],
    ts_rel_list: Sequence[np.ndarray],
    t0_arr: np.ndarray,
    t1_arr: np.ndarray,
    excursions: np.ndarray,
    region: _TopologicalRegionEvaluator,
    *,
    is_split: bool,
) -> bool:
    cfg = region.cfg
    child = tracks[child_idx]
    if child.duration_s < cfg.topo_split_min_child_duration_s or child.effective_hits < cfg.topo_split_min_child_hits:
        return False

    ts_c = ts_rel_list[child_idx]
    tb0, tb1 = float(t0_arr[child_idx]), float(t1_arr[child_idx])
    t_ref = tb0 if is_split else tb1
    xb = child.states_7d[0, :6] if is_split else child.states_7d[-1, :6]
    Pb_pos = _cap_pos_cov_3x3(
        child.covs_7d[0, :3, :3] if is_split else child.covs_7d[-1, :3, :3],
        cfg.topo_split_max_axis_pos_std_m,
    )
    Pb_vel = np.minimum(
        child.covs_7d[0, 3:6, 3:6] if is_split else child.covs_7d[-1, 3:6, 3:6],
        np.eye(3) * 64.0,
    )

    cand_idxs = np.flatnonzero(
        (t0_arr <= (t_ref - cfg.topo_split_min_parent_lead_s))
        & (t1_arr >= (t_ref + cfg.topo_split_min_parent_continue_s))
    )
    if cand_idxs.size == 0:
        return False

    coarse_rad = cfg.topo_split_max_dist_m + cfg.topo_split_max_delta_v_mps * cfg.topo_split_backproj_max_s + 50.0
    tau_grid = np.linspace(0.0, cfg.topo_split_backproj_max_s, 9)
    res_eye = (cfg.topo_split_resolution_sigma_m ** 2) * np.eye(3)

    for p_idx in cand_idxs:
        p_i = int(p_idx)
        if p_i == child_idx:
            continue
        parent = tracks[p_i]
        if (
            parent.duration_s < cfg.topo_split_min_parent_duration_s
            or parent.effective_hits < cfg.topo_split_min_parent_hits
            or float(excursions[p_i]) < cfg.topo_split_min_parent_disp_m
        ):
            continue
        ts_p = ts_rel_list[p_i]
        p_par_now = _interp_pos_s(ts_p, parent.states_7d, t_ref)
        if float(np.linalg.norm(xb[:3] - p_par_now)) > coarse_rad:
            continue
        if (float(p_par_now[2]) - region.ground_u_at(float(p_par_now[0]), float(p_par_now[1]))) < cfg.topo_split_min_parent_agl_m:
            continue

        ta0, ta1 = float(t0_arr[p_i]), float(t1_arr[p_i])
        if is_split:
            ov_start, ov_end = tb0, min(ta1, tb1)
        else:
            ov_start, ov_end = max(ta0, tb0), tb1
        if ov_end <= ov_start + 2.5:
            continue

        probe_ts = np.linspace(ov_start, ov_end, min(10, max(4, int(ov_end - ov_start) + 1)))
        seps = np.array([
            float(np.linalg.norm(_interp_pos_s(ts_c, child.states_7d, float(tp)) - _interp_pos_s(ts_p, parent.states_7d, float(tp))))
            for tp in probe_ts
        ], dtype=np.float64)
        q75_sep = float(np.quantile(seps, 0.75))
        sep_delta = float(seps[-1] - seps[0]) if is_split else float(seps[0] - seps[-1])
        if q75_sep < cfg.topo_split_min_post_divergence_m or sep_delta < cfg.topo_split_min_divergence_growth_m:
            continue

        for dt_off in tau_grid:
            tau = (tb0 - float(dt_off)) if is_split else (tb1 + float(dt_off))
            if tau < ta0 or tau > ta1:
                continue
            xp, Pp = _interp_6d_s(ts_p, parent.states_7d, parent.covs_7d, tau)
            pc_tau = (xb[:3] - xb[3:6] * float(dt_off)) if is_split else (xb[:3] + xb[3:6] * float(dt_off))
            diff_p = pc_tau - xp[:3]
            if float(np.linalg.norm(diff_p)) > cfg.topo_split_max_dist_m:
                continue
            if float(np.linalg.norm(xb[3:6] - xp[3:6])) > cfg.topo_split_max_delta_v_mps:
                continue
            Pp_pos = _cap_pos_cov_3x3(Pp[:3, :3], cfg.topo_split_max_axis_pos_std_m)
            Pc_pos = Pb_pos + (dt_off ** 2) * Pb_vel + res_eye
            S_pos = _ensure_spd_3x3(Pc_pos + Pp_pos)
            if float(diff_p @ np.linalg.solve(S_pos, diff_p)) <= cfg.topo_split_max_mahal_3d:
                return True
    return False


def _filter_tracks_by_topological_lifecycle(
    tracks: Sequence[TrackFragment],
    coop_flags: Sequence[bool],
    norm_skeys_list: Sequence[Set[str]],
    region: _TopologicalRegionEvaluator,
    cfg: PostprocessConfig,
    report: PostprocessReport,
) -> List[TrackFragment]:
    """Filter consolidated Stage 3.5 chains via detectable-region boundary consistency & surface-clutter rejection."""
    if not tracks:
        return []

    ts_rel_list = [(trk.timestamps_ns - region.t0_ns) * 1e-9 for trk in tracks]
    t0_arr = np.array([float(ts[0]) for ts in ts_rel_list], dtype=np.float64)
    t1_arr = np.array([float(ts[-1]) for ts in ts_rel_list], dtype=np.float64)
    excursions = np.array([
        float(np.max(np.linalg.norm(trk.states_7d[:, :3] - trk.states_7d[0, :3], axis=1)))
        if trk.states_7d.shape[0] >= 2
        else 0.0
        for trk in tracks
    ], dtype=np.float64)

    kept: List[TrackFragment] = []
    for idx, trk in enumerate(tracks):
        if coop_flags[idx]:
            kept.append(trk)
            continue

        ts_s = ts_rel_list[idx]
        t0, t1 = float(t0_arr[idx]), float(t1_arr[idx])
        has_3d = bool(trk.has_3d_alt_hit)
        cov0 = region.query_endpoint(trk.states_7d[0, :3], t0, trk.states_7d[0, 3:6], has_3d_alt=has_3d)
        cov1 = region.query_endpoint(trk.states_7d[-1, :3], t1, trk.states_7d[-1, 3:6], has_3d_alt=has_3d)

        agl_series = region.agl_batch(trk.states_7d[:, :3])
        peak_agl = float(np.max(agl_series)) if agl_series.size else 0.0
        p90_agl = float(np.percentile(agl_series, 90)) if agl_series.size else 0.0
        u_span = (
            float(np.percentile(trk.states_7d[:, 2], 98) - np.percentile(trk.states_7d[:, 2], 2))
            if trk.states_7d.shape[0] >= 2
            else 0.0
        )
        excursion = float(excursions[idx])
        is_surface_bound = bool(
            has_3d
            and p90_agl < cfg.topo_surface_clutter_p90_agl_m
            and peak_agl < cfg.topo_surface_clutter_peak_agl_m
            and u_span < cfg.topo_surface_clutter_max_alt_span_m
            and excursion < cfg.topo_surface_exempt_excursion_m
        )

        to_method = _has_valid_takeoff(ts_s, trk.states_7d, trk.covs_7d, agl_series, has_3d, region)
        ld_method = _has_valid_landing(ts_s, trk.states_7d, trk.covs_7d, agl_series, has_3d, region)

        if to_method == "observed_low_agl":
            birth_mode = "TAKEOFF"
        elif t0 <= (region.ep_start_s + cfg.topo_episode_boundary_tol_s):
            birth_mode = "EPISODE_START"
        elif _has_carrier_split_or_merge(idx, tracks, ts_rel_list, t0_arr, t1_arr, excursions, region, is_split=True):
            birth_mode = "AIR_SPLIT"
        elif to_method is not None:
            birth_mode = "TAKEOFF"
        elif cov0["near_turn_on"]:
            birth_mode = "SENSOR_TURN_ON"
        elif is_surface_bound:
            birth_mode = "SURFACE_CLUTTER"
        elif cov0["can_enter"]:
            birth_mode = "COVERAGE_ENTRY"
        else:
            birth_mode = "MIDAIR_INTERIOR_ANOMALY"

        if ld_method == "observed_low_agl":
            death_mode = "LANDING"
        elif t1 >= (region.ep_end_s - cfg.topo_episode_boundary_tol_s):
            death_mode = "EPISODE_END"
        elif _has_carrier_split_or_merge(idx, tracks, ts_rel_list, t0_arr, t1_arr, excursions, region, is_split=False):
            death_mode = "AIR_MERGE"
        elif ld_method is not None:
            death_mode = "LANDING"
        elif cov1["near_turn_off"]:
            death_mode = "SENSOR_TURN_OFF"
        elif is_surface_bound:
            death_mode = "SURFACE_CLUTTER"
        elif cov1["can_exit"]:
            death_mode = "COVERAGE_EXIT"
        else:
            death_mode = "MIDAIR_INTERIOR_ANOMALY"

        birth_valid = birth_mode not in ("MIDAIR_INTERIOR_ANOMALY", "SURFACE_CLUTTER")
        death_valid = death_mode not in ("MIDAIR_INTERIOR_ANOMALY", "SURFACE_CLUTTER")
        dur_s = trk.duration_s
        hits = trk.effective_hits
        multi_sensor = len(norm_skeys_list[idx]) >= 2

        drop_track = False
        drop_surface = False
        if is_surface_bound:
            drop_track = True
            drop_surface = True
        elif birth_valid and death_valid:
            if (
                birth_mode == "COVERAGE_ENTRY"
                and death_mode == "COVERAGE_EXIT"
                and dur_s < 15.0
                and excursion < cfg.topo_edge_skim_min_disp_m
            ):
                drop_track = True
        elif birth_valid ^ death_valid:
            if dur_s + 1e-9 < cfg.topo_half_open_min_duration_s or hits < cfg.topo_half_open_min_hits:
                drop_track = True
        else:
            if (
                dur_s + 1e-9 < cfg.topo_midair_both_min_duration_s
                or hits < cfg.topo_midair_both_min_hits
                or (excursion < cfg.topo_midair_both_min_disp_m and not multi_sensor)
            ):
                drop_track = True

        if drop_track:
            report.n_short_tracks_dropped += 1
            report.n_topological_tracks_dropped += 1
            if drop_surface:
                report.n_surface_clutter_tracks_dropped += 1
            report.n_samples_dropped += int(trk.timestamps_ns.size)
        else:
            kept.append(trk)

    return kept


def postprocess_tracks(
    fragments: Sequence[TrackFragment],
    raw_measurements: Optional[Sequence[CanonicalMeasurement]] = None,
    *,
    cfg: Optional[PostprocessConfig] = None,
    imm_params: Optional[Any] = None,
    time_interpolation: bool = False,
    grid_timestamps_ns: Optional[Sequence[int]] = None,
    tracker_cfg: Optional[Any] = None,
    frame: Optional[Any] = None,
) -> Tuple[List[TrackFragment], PostprocessReport]:
    """
    Stage 3.5 Post-Tracking Consolidation:
      1. Directed acyclic feasibility graph over fragments across [-1.5 s, +15.0 s].
      2. Global min-cost bipartite chain assignment (scipy.optimize.linear_sum_assignment).
      3. Joint 7D IMM-UKF + IMM-URTS raw-measurement refit with recursive explanation check.
      4. Mode-consistent Native cadence-coalesced timestamps vs. 100 ms UTC grid emission.
      5. Short-track, topological detectable-region / carrier air-split / surface-clutter, and
         high-covariance pruning (exempting cooperative UTM / Cyber / FriendDroneList beacons).
    """
    _ = frame
    eff_cfg = cfg if cfg is not None else PostprocessConfig()
    eff_imm = imm_params if imm_params is not None else getattr(tracker_cfg, "imm", None)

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
    apply_episode_clutter_gate = (
        len(non_empty) >= eff_cfg.topo_min_fragments_for_gate
        and ep_span_s >= eff_cfg.topo_min_episode_span_s
    )

    ordered = sorted(non_empty, key=lambda f: (f.mid_ts_ns, f.start_ts_ns, f.track_uuid))
    M = len(ordered)
    smoother = _Joint7DIMMSmoother(imm_params=eff_imm)

    chains: List[Tuple[List[TrackFragment], List[float]]] = []
    if eff_cfg.enable_stitching and M >= 2:
        BIG_COST = 1e9
        cost_mat = np.full((M, 2 * M), BIG_COST, dtype=np.float64)
        for a in range(M):
            cost_mat[a, M + a] = eff_cfg.stitch_unlinked_cost
            for b in range(a + 1, M):
                c_ab = _evaluate_edge_cost(ordered[a], ordered[b], smoother, eff_cfg)
                if c_ab is not None:
                    cost_mat[a, b] = c_ab
                    report.n_candidate_edges += 1

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        succ: Dict[int, Tuple[int, float]] = {}
        pred: Set[int] = set()
        for r, c in zip(row_ind, col_ind):
            if c < M and cost_mat[r, c] < eff_cfg.stitch_unlinked_cost:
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
                eff_cfg,
                report,
                time_interpolation=time_interpolation,
                grid_timestamps_ns=grid_timestamps_ns,
            )
        )
    report.n_tracks_after_stitch = len(reconstructed)

    friendly_set = frozenset(_normalize_serial(s) for s in eff_cfg.friendly_serials if _normalize_serial(s))
    basic_surviving: List[TrackFragment] = []
    basic_coop_flags: List[bool] = []
    basic_skeys_list: List[Set[str]] = []

    for trk in reconstructed:
        traces = np.trace(trk.covs_7d[:, :3, :3], axis1=1, axis2=2)
        ok_trace = traces <= eff_cfg.max_export_cov_trace_m2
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

        if eff_cfg.enable_short_track_pruning:
            dur_s = trk.duration_s
            hits = trk.effective_hits
            meets_std = (dur_s >= eff_cfg.min_track_duration_s) and (hits >= eff_cfg.min_track_hits)
            meets_coop = is_coop and (dur_s >= eff_cfg.min_coop_duration_s) and (hits >= eff_cfg.min_coop_hits)

            if not (meets_std or meets_coop):
                report.n_short_tracks_dropped += 1
                report.n_samples_dropped += int(trk.timestamps_ns.size)
                continue
            if meets_coop and not meets_std:
                report.n_coop_tracks_exempted += 1

        basic_surviving.append(trk)
        basic_coop_flags.append(is_coop)
        basic_skeys_list.append(norm_skeys)

    # Topological detectable-region, carrier air-split & low-AGL surface-clutter pruning
    if (
        eff_cfg.enable_short_track_pruning
        and eff_cfg.enable_topological_pruning
        and apply_episode_clutter_gate
        and basic_surviving
    ):
        topo_region = _build_topological_region_from_episode(
            non_empty, raw_measurements, ep_min_ts_ns, ep_span_s, eff_cfg
        )
        if topo_region is not None:
            report.n_physical_sensors_modeled = len(topo_region.envelopes)
            surviving = _filter_tracks_by_topological_lifecycle(
                basic_surviving, basic_coop_flags, basic_skeys_list, topo_region, eff_cfg, report
            )
        else:
            # Fallback time-interior single-sensor clutter gate when no physical sensor envelope is available
            surviving = []
            for trk, is_coop, norm_skeys in zip(basic_surviving, basic_coop_flags, basic_skeys_list):
                if (not is_coop) and len(norm_skeys) <= 1:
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
                    excursion = (
                        float(np.max(np.linalg.norm(trk.states_7d[:, :3] - trk.states_7d[0, :3], axis=1)))
                        if trk.states_7d.shape[0] >= 2
                        else 0.0
                    )
                    if (not has_spec_ev) and in_time_interior and (
                        trk.duration_s < 18.0 or trk.effective_hits < 12 or excursion < 60.0
                    ):
                        report.n_short_tracks_dropped += 1
                        report.n_samples_dropped += int(trk.timestamps_ns.size)
                        continue
                surviving.append(trk)
    else:
        surviving = basic_surviving

    surviving.sort(key=lambda t: (t.start_ts_ns, t.track_uuid))
    eff_emit_dt_ms = 0 if time_interpolation else max(0, int(eff_cfg.min_native_emission_dt_ms))
    eff_gap_ms = max(0, int(eff_cfg.native_gap_preserve_ms))
    final_surviving: List[TrackFragment] = []
    n_native_out = 0
    for trk in surviving:
        trk_out = copy.copy(trk)
        trk_out.min_native_emission_dt_ms = eff_emit_dt_ms
        trk_out.native_gap_preserve_ms = eff_gap_ms
        n_native_out += len(
            _coalesce_native_indices(
                trk_out.timestamps_ns,
                min_dt_ms=eff_emit_dt_ms,
                gap_preserve_ms=eff_gap_ms,
            )
        )
        final_surviving.append(trk_out)

    surviving = final_surviving
    report.n_tracks_out = len(surviving)
    report.n_samples_out = sum(int(t.timestamps_ns.size) for t in surviving)
    report.n_native_emissions_out = n_native_out
    report.n_native_emissions_coalesced = max(0, report.n_samples_out - n_native_out)
    return surviving, report


def write_postprocess_report(report: PostprocessReport, out_json: Path) -> Path:
    """Serialize Stage 3.5 PostprocessReport sidecar (<stem>.postprocess.json)."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return out_json
