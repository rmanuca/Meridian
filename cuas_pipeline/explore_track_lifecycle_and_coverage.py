#!/usr/bin/env python3
"""
Project Meridian v3.2 — Detectable Space-Time Coverage Proxy, Air-Split Detection,
Take-Off / Landing Point Acquisition, and Topological Stage 3.5 Track Pruning Explorer.

Tests and validates four coupled Stage 3.5 lifecycle problems on real or synthetic episodes:
  1. Detectable Region Proxy D_hat(p, t) from the set of all detections:
       - Per-sensor active time intervals T_s (handles late sensor turn-on, reboots, early shut-off).
       - Per-sensor polar-elevation envelopes C_s(r, az, el) from physical 3D/2D skin-tracking
         sensors (RADAR / range-reporting EO-IR), avoiding survivorship bias of Cartesian hulls
         and excluding protocol-selective Cyber/RF feeds from non-cooperative coverage claims.
       - Built-in empirical GT validation (checks P(sensor hit | P_cov) and GT endpoint labels).
  2. In-Air Track Split Detection (carrier UAV launching a sub-drone / payload):
       - Back-projects child track B by delta_t in [0, split_backproj_s] to overcome initial
         radar resolution-cell merging, requires parent track A to pre-exist and continue,
         enforces bounded ejection delta-v, and vetoes parallel sensor-bias duplicates.
  3. Take-Off & Landing Point Acquisition and Reporting (without ground-turnaround reconnection):
       - Estimates local ground surface u_ground(n, e) from ground sensor poses & 'home' cues.
       - Acquires direct low-AGL take-offs/landings AND terrain-masked climb/descent extrapolations
         with propagated 2D horizontal covariance (sigma_n, sigma_e) and WGS 84 LLA coordinates.
       - Clusters shared launch/landing pads into tactical site_ids while intentionally NEVER
         reconnecting landed tracks to subsequent take-offs.
  4. Topological Stage 3.5 Track Pruning:
       - Replaces naive (duration >= 4 s, hits >= 4) with boundary-consistent lifecycle gating:
         interior mid-air -> mid-air anomalies require much stricter survival evidence or are
         pruned, whereas short boundary-consistent tracks (take-off, landing, coverage entry/exit,
         carrier air-split, cooperative FriendDroneList) are preserved.

Run from top-level folder:
    python cuas_pipeline/explore_track_lifecycle_and_coverage.py \
        --input "Testing datasets" \
        --out-dir lifecycle_audit
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from stage1.calibrate import apply_calibration_to_measurements, train_model_on_episodes
    from stage1.geo import LocalNEUFrame
    from stage1.ingest import discover_episodes, ingest_episode, split_labeled_episodes
    from stage1.models import CanonicalMeasurement, MeasurementType
    from stage2.preprocess import (
        PreprocessConfig,
        normalize_friendly_serial,
        prune_low_utility_outliers,
        sanitize_and_harmonize,
        score_and_mask_clutter,
    )
    from stage3.tracker import MultiTargetTracker, TrackerConfig, group_measurements_into_scans
    _PIPELINE_OK = True
except Exception:
    _PIPELINE_OK = False


# Modalities capable of detecting non-cooperative / RF-silent airframes physically
_PHYSICAL_SKIN_MODALITIES = ("RADAR", "CAMERA", "EO", "IR", "OPTICAL", "ACOUSTIC", "LIDAR")


def _wrap_rad(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass
class LifecycleConfig:
    # Sensor temporal liveness & polar coverage envelope parameters
    n_az_bins: int = 24                           # 15-deg azimuth sectors per sensor
    omnidirectional_min_occupied_frac: float = 0.62
    range_high_quantile: float = 0.96             # robust outer range R_96 (resists far outlier spikes)
    range_low_quantile: float = 0.02              # inner blind zone R_02
    el_low_quantile: float = 0.03                 # lower terrain horizon phi_03
    el_high_quantile: float = 0.98                # upper cone-of-silence phi_98
    min_dets_for_polar_sensor: int = 25
    sensor_gap_bridge_min_s: float = 35.0         # bridge normal silent gaps in sensor timeline
    edge_range_band_frac: float = 0.14            # outer 14% of R_96 treated as COVERAGE_ENTRY/EXIT zone
    edge_range_band_min_m: float = 140.0
    edge_az_band_deg: float = 12.0
    interior_cov_threshold: float = 0.72          # P_cov >= 0.72 => deep inside detectable interior
    boundary_cov_threshold: float = 0.22          # P_cov < 0.72 => near boundary or outside coverage

    # Temporal episode / sensor-turn-on boundary tolerances
    episode_boundary_tol_s: float = 15.0
    sensor_turn_on_off_tol_s: float = 15.0

    # Take-off & landing acquisition thresholds
    direct_surface_agl_m: float = 35.0            # direct near-ground threshold (+ 1.5*sigma_u)
    extrap_max_agl_m: float = 95.0                # max first/last detection AGL for ground extrapolation
    extrap_min_vert_rate_mps: float = 1.2         # min climb (+vu) or descent (-vu) rate for extrapolation
    extrap_max_dt_s: float = 18.0                 # max back/forward extrapolation time to ground
    sigma_a_horiz_mps2: float = 2.5               # horizontal accel std for extrapolated pad uncertainty
    home_corroboration_radius_m: float = 120.0
    pad_cluster_radius_m: float = 60.0            # cluster radius for shared launch/landing site_id

    # In-air split / merge (carrier drone deployment) thresholds
    split_backproj_max_s: float = 4.0             # radar resolution separation delay back-projection
    split_max_dist_m: float = 85.0                # max 3D separation at release instant tau*
    split_max_mahal_3d: float = 18.5              # chi2_3 gate including resolution-cell inflation
    split_resolution_sigma_m: float = 20.0
    split_max_delta_v_mps: float = 32.0           # max relative ejection speed ||v_child - v_parent||
    split_min_parent_lead_s: float = 3.0          # parent must exist >= 3 s prior to split
    split_min_parent_continue_s: float = 2.0      # parent must continue (or overlap) >= 2 s
    split_min_post_divergence_m: float = 40.0     # anti-duplicate guard: tracks must diverge > 40 m

    # Topological Stage 3.5 pruning thresholds
    boundary_valid_min_duration_s: float = 4.0    # track with valid birth AND valid death
    boundary_valid_min_hits: int = 4
    half_open_min_duration_s: float = 20.0        # track with 1 valid end and 1 mid-air anomaly end
    half_open_min_hits: int = 12
    midair_both_min_duration_s: float = 75.0      # mid-air birth AND mid-air death deep in interior!
    midair_both_min_hits: int = 35
    midair_both_min_disp_m: float = 180.0         # stationary/drifting mid-air clutter ghosts rejected
    coop_min_duration_s: float = 1.0
    coop_min_hits: int = 2


@dataclass
class SensorPolarEnvelope:
    sensor_key: str
    modality: str
    sensor_neu: np.ndarray                        # (3,)
    active_intervals_s: List[Tuple[float, float]] # [(t_on, t_off), ...] in episode-relative seconds
    is_omnidirectional: bool
    n_bins: int
    bin_occupied: np.ndarray                      # (B,) bool
    bin_r_max_m: np.ndarray                       # (B,) smoothed outer range
    r_min_m: float
    r_global_q96_m: float
    el_min_rad: float
    el_max_rad: float
    p_detect_interior: float = 0.88


@dataclass
class GroundSurfaceModel:
    ground_pts_neu: np.ndarray                    # (M, 3) known sensor + home surface points
    home_pts_neu: np.ndarray                      # (H, 3) SAPIENT home / ground-station points
    fallback_u_m: float = 0.0

    def ground_u_at(self, n_m: float, e_m: float) -> float:
        if self.ground_pts_neu.shape[0] == 0:
            return float(self.fallback_u_m)
        if self.ground_pts_neu.shape[0] == 1:
            return float(self.ground_pts_neu[0, 2])
        d_h = np.hypot(self.ground_pts_neu[:, 0] - n_m, self.ground_pts_neu[:, 1] - e_m)
        w = 1.0 / np.maximum(d_h, 25.0) ** 2
        return float(np.sum(w * self.ground_pts_neu[:, 2]) / np.sum(w))

    def agl_m(self, pos_neu: np.ndarray) -> float:
        return float(pos_neu[2]) - self.ground_u_at(float(pos_neu[0]), float(pos_neu[1]))

    def nearest_home_dist_m(self, n_m: float, e_m: float) -> Optional[float]:
        if self.home_pts_neu.shape[0] == 0:
            return None
        dists = np.hypot(self.home_pts_neu[:, 0] - n_m, self.home_pts_neu[:, 1] - e_m)
        return float(np.min(dists))


@dataclass
class DetectableRegionModel:
    t0_ns: int
    ep_start_s: float
    ep_end_s: float
    ground: GroundSurfaceModel
    envelopes: Dict[str, SensorPolarEnvelope]
    cfg: LifecycleConfig

    def query_coverage(self, pos_neu: np.ndarray, t_rel_s: float) -> Dict[str, Any]:
        """
        Evaluate physical detectability of the multi-sensor union D(t) = Union_s C_s(t) at (pos_neu, t_rel_s).
        Uses the exact set-union boundary identity:
            partial(Union_s C_s) subset.eq (Union_s partial C_s) / (Union_s int(C_s))
        so a point lying near Sensor 1's outer edge while strictly inside Sensor 2's active interior
        is classified as INTERIOR (handoff), NOT as a network COVERAGE_ENTRY / COVERAGE_EXIT.
        """
        agl = self.ground.agl_m(pos_neu)
        p_miss_prod = 1.0
        any_edge_hit = False
        any_strict_interior = False
        any_preexisting_interior = False
        any_continuing_interior = False
        cand_turn_on = False
        cand_turn_off = False
        n_active_covering = 0

        for env in self.envelopes.values():
            is_time_active = False
            just_turned_on = False
            just_turning_off = False
            for t_on, t_off in env.active_intervals_s:
                if (t_on - 1.0) <= t_rel_s <= (t_off + 1.0):
                    is_time_active = True
                    if abs(t_rel_s - t_on) <= self.cfg.sensor_turn_on_off_tol_s and t_on > (
                        self.ep_start_s + self.cfg.episode_boundary_tol_s
                    ):
                        just_turned_on = True
                    if abs(t_off - t_rel_s) <= self.cfg.sensor_turn_on_off_tol_s and t_off < (
                        self.ep_end_s - self.cfg.episode_boundary_tol_s
                    ):
                        just_turning_off = True
                    break

            dp = pos_neu - env.sensor_neu
            rh = float(math.hypot(dp[0], dp[1]))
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
            edge_band_m = max(self.cfg.edge_range_band_min_m, self.cfg.edge_range_band_frac * r_lim)

            if not is_time_active:
                if az_in and r3 <= r_lim * 1.05:
                    for t_on, t_off in env.active_intervals_s:
                        if abs(t_rel_s - t_on) <= self.cfg.sensor_turn_on_off_tol_s and t_on > (
                            self.ep_start_s + self.cfg.episode_boundary_tol_s
                        ):
                            cand_turn_on = True
                        if abs(t_off - t_rel_s) <= self.cfg.sensor_turn_on_off_tol_s and t_off < (
                            self.ep_end_s - self.cfg.episode_boundary_tol_s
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
            if r3 <= max(env.r_min_m, r_lim - edge_band_m):
                c_r = 1.0
            elif r3 <= r_lim + 0.5 * edge_band_m:
                c_r = float(np.clip((r_lim + 0.5 * edge_band_m - r3) / (1.5 * edge_band_m), 0.0, 1.0))
                sensor_on_edge = True
            else:
                c_r = 0.0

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

            c_az = 0.65 if az_near_sector_edge else 1.0
            if az_near_sector_edge and c_r > 0.0:
                sensor_on_edge = True

            c_s = c_r * c_el * c_az
            if c_s > 0.25:
                n_active_covering += 1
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
            (not any_strict_interior) and (any_edge_hit or p_cov < self.cfg.interior_cov_threshold)
        )
        is_interior = (
            (any_strict_interior or p_cov >= self.cfg.interior_cov_threshold)
            and not near_spatial_boundary
            and agl > self.cfg.direct_surface_agl_m
            and not near_turn_on
            and not near_turn_off
        )
        return {
            "p_cov": round(p_cov, 4),
            "agl_m": round(agl, 2),
            "is_interior": bool(is_interior),
            "near_spatial_boundary": near_spatial_boundary,
            "near_sensor_turn_on": near_turn_on,
            "near_sensor_turn_off": near_turn_off,
            "n_active_covering_sensors": int(n_active_covering),
        }


@dataclass
class SurfaceEndpointEvent:
    event_type: str                     # "TAKEOFF" or "LANDING"
    method: str                         # "observed_low_agl" or "kinematic_extrapolated"
    timestamp_s: float
    pos_neu_m: np.ndarray               # [n_m, e_m, u_ground_m]
    horiz_std_ne_m: Tuple[float, float] # (sigma_n_m, sigma_e_m)
    agl_at_track_end_m: float
    vert_rate_mps: float
    extrap_dt_s: float
    corroborated_by_home: bool = False
    site_id: Optional[str] = None
    lat_deg: Optional[float] = None
    lon_deg: Optional[float] = None
    alt_m: Optional[float] = None


@dataclass
class SplitMergeLink:
    relation: str                       # "AIR_SPLIT" or "AIR_MERGE"
    parent_uuid: str
    event_time_s: float
    backproj_dt_s: float
    sep_dist_m: float
    mahal_d2_3d: float
    delta_v_mps: float
    post_max_divergence_m: float


@dataclass
class TrackCandidate:
    track_uuid: str
    timestamps_s: np.ndarray            # (T,) float64 episode-relative seconds
    states_6d: np.ndarray               # (T, 6) [n, e, u, vn, ve, vu]
    covs_6d: np.ndarray                 # (T, 6, 6)
    hit_count: int
    is_cooperative: bool = False
    has_friendly_serial: bool = False
    uas_confidence: float = 0.85
    mean_clutter_prior: float = 0.20
    sensor_keys: Set[str] = field(default_factory=set)
    classification: str = "Unknown"
    serial_number: str = "Unknown"

    @property
    def duration_s(self) -> float:
        return float(self.timestamps_s[-1] - self.timestamps_s[0]) if self.timestamps_s.size >= 2 else 0.0

    @property
    def net_displacement_m(self) -> float:
        if self.states_6d.shape[0] < 2:
            return 0.0
        return float(np.linalg.norm(self.states_6d[-1, :3] - self.states_6d[0, :3]))


@dataclass
class TrackLifecycleVerdict:
    track_uuid: str
    duration_s: float
    hit_count: int
    net_displacement_m: float
    birth_mode: str                     # EPISODE_START | TAKEOFF | AIR_SPLIT | COVERAGE_ENTRY | SENSOR_TURN_ON | MIDAIR_INTERIOR_ANOMALY
    death_mode: str                     # EPISODE_END | LANDING | AIR_MERGE | COVERAGE_EXIT | SENSOR_TURN_OFF | MIDAIR_INTERIOR_ANOMALY
    birth_valid: bool
    death_valid: bool
    birth_p_cov: float
    death_p_cov: float
    birth_agl_m: float
    death_agl_m: float
    takeoff_event: Optional[SurfaceEndpointEvent] = None
    landing_event: Optional[SurfaceEndpointEvent] = None
    split_link: Optional[SplitMergeLink] = None
    merge_link: Optional[SplitMergeLink] = None
    keep_track: bool = True
    prune_reason: str = "kept"


def _build_active_intervals(ts_sorted: np.ndarray, min_gap_s: float) -> List[Tuple[float, float]]:
    if ts_sorted.size == 0:
        return []
    if ts_sorted.size == 1:
        t0 = float(ts_sorted[0])
        return [(t0, t0)]
    diffs = np.diff(ts_sorted)
    pos_diffs = diffs[diffs > 1e-3]
    adaptive_gap = float(np.quantile(pos_diffs, 0.98) * 6.0) if pos_diffs.size >= 10 else min_gap_s
    bridge_gap = max(min_gap_s, min(adaptive_gap, 120.0))

    cuts = np.flatnonzero(diffs > bridge_gap) + 1
    segs = np.split(ts_sorted, cuts)
    return [(float(s[0]), float(s[-1])) for s in segs if s.size > 0]


def fit_detectable_region_from_detections(
    det_rows: Sequence[Tuple[str, str, float, np.ndarray, np.ndarray]],
    *,
    t0_ns: int = 0,
    ep_start_s: Optional[float] = None,
    ep_end_s: Optional[float] = None,
    home_pts_neu: Optional[np.ndarray] = None,
    fallback_ground_u_m: float = 0.0,
    cfg: Optional[LifecycleConfig] = None,
) -> DetectableRegionModel:
    """
    Build DetectableRegionModel purely from observed detections:
      det_rows: sequence of (sensor_key, modality, t_rel_s, sensor_neu_3d, det_pos_neu_3d)
    Only physical skin-tracking modalities (RADAR / range-reporting CAMERA / ACOUSTIC) contribute
    to non-cooperative volumetric interior coverage so RF-silent targets are never falsely pruned
    inside Cyber-only sectors.
    """
    cfg = cfg or LifecycleConfig()
    all_ts = [float(r[2]) for r in det_rows]
    t_min = float(min(all_ts)) if (ep_start_s is None and all_ts) else float(ep_start_s or 0.0)
    t_max = float(max(all_ts)) if (ep_end_s is None and all_ts) else float(ep_end_s or 0.0)

    by_sensor: Dict[str, List[Tuple[str, float, np.ndarray, np.ndarray]]] = {}
    sensor_ground_pts: List[np.ndarray] = []
    seen_skeys: Set[str] = set()

    for skey, mod, t_s, s_neu, p_neu in det_rows:
        s_arr = np.asarray(s_neu, dtype=np.float64).ravel()[:3]
        p_arr = np.asarray(p_neu, dtype=np.float64).ravel()[:3]
        if s_arr.size == 3 and np.all(np.isfinite(s_arr)) and abs(float(s_arr[2])) < 5_000.0:
            if skey not in seen_skeys:
                sensor_ground_pts.append(s_arr.copy())
                seen_skeys.add(skey)
        if p_arr.size == 3 and np.all(np.isfinite(p_arr)):
            by_sensor.setdefault(skey, []).append((str(mod).upper(), float(t_s), s_arr, p_arr))

    h_pts = (
        np.asarray(home_pts_neu, dtype=np.float64).reshape(-1, 3)
        if (home_pts_neu is not None and len(home_pts_neu) > 0)
        else np.empty((0, 3), dtype=np.float64)
    )
    all_ground = sensor_ground_pts + ([p for p in h_pts] if h_pts.shape[0] > 0 else [])
    ground_arr = np.asarray(all_ground, dtype=np.float64).reshape(-1, 3) if all_ground else np.empty((0, 3))
    ground_model = GroundSurfaceModel(
        ground_pts_neu=ground_arr,
        home_pts_neu=h_pts,
        fallback_u_m=fallback_ground_u_m,
    )

    envelopes: Dict[str, SensorPolarEnvelope] = {}
    B = cfg.n_az_bins
    for skey, items in by_sensor.items():
        if len(items) < cfg.min_dets_for_polar_sensor:
            continue
        mod = items[0][0]
        if not any(tok in mod for tok in _PHYSICAL_SKIN_MODALITIES):
            continue

        valid_s = [it[2] for it in items if it[2].size == 3 and np.all(np.isfinite(it[2]))]
        if valid_s:
            s_origin = np.median(np.vstack(valid_s), axis=0)
        else:
            # Fallback for pose-less physical tracker (e.g. VKYY): use horizontal medoid + local ground
            pts_all = np.vstack([it[3] for it in items])
            med_ne = np.median(pts_all[:, :2], axis=0)
            s_origin = np.array([med_ne[0], med_ne[1], ground_model.ground_u_at(cast(float, med_ne[0]), cast(float, med_ne[1]))])

        ts_arr = np.sort(np.array([it[1] for it in items], dtype=np.float64))
        intervals = _build_active_intervals(ts_arr, cast(LifecycleConfig, cfg).sensor_gap_bridge_min_s)

        pts = np.vstack([it[3] for it in items])
        dp = pts - s_origin[None, :]
        rh = np.hypot(dp[:, 0], dp[:, 1])
        r3 = np.sqrt(rh * rh + dp[:, 2] ** 2)
        keep = r3 >= 2.0
        if int(np.sum(keep)) < cfg.min_dets_for_polar_sensor:
            continue
        dp, rh, r3 = dp[keep], rh[keep], r3[keep]
        az = np.arctan2(dp[:, 1], dp[:, 0])
        el = np.arctan2(dp[:, 2], np.maximum(rh, 1e-3))

        r_min = float(np.quantile(r3, cfg.range_low_quantile))
        r_g96 = float(np.quantile(r3, cfg.range_high_quantile))
        el_min = float(np.quantile(el, cfg.el_low_quantile))
        el_max = float(np.quantile(el, cfg.el_high_quantile))

        b_idx = np.floor(((az + math.pi) / (2.0 * math.pi)) * B).astype(int) % B
        bin_counts = np.bincount(b_idx, minlength=B)
        min_bin_hits = max(2, int(0.005 * len(r3)))
        raw_occ = bin_counts >= min_bin_hits
        # Close single-bin azimuthal gaps caused by sparse flight corridors
        closed_occ = raw_occ.copy()
        for b in range(B):
            if not raw_occ[b] and raw_occ[(b - 1) % B] and raw_occ[(b + 1) % B]:
                closed_occ[b] = True

        occ_frac = float(np.mean(closed_occ))
        is_omni = occ_frac >= cfg.omnidirectional_min_occupied_frac

        bin_r = np.full(B, r_g96, dtype=np.float64)
        for b in range(B):
            in_b = r3[b_idx == b]
            if in_b.size >= 8:
                bin_r[b] = float(np.quantile(in_b, cfg.range_high_quantile))
            elif is_omni:
                bin_r[b] = r_g96
            elif closed_occ[b]:
                nbrs = r3[(b_idx == ((b - 1) % B)) | (b_idx == b) | (b_idx == ((b + 1) % B))]
                bin_r[b] = float(np.quantile(nbrs, cfg.range_high_quantile)) if nbrs.size >= 5 else r_g96
            else:
                bin_r[b] = 0.0

        # Smooth bin_r circularly across occupied neighbors (0.2, 0.6, 0.2) & cap against 1.25 * r_g96
        sm_r = bin_r.copy()
        for b in range(B):
            if is_omni or closed_occ[b]:
                vals = [bin_r[b], bin_r[b], bin_r[b]]
                for nb in ((b - 1) % B, (b + 1) % B):
                    if is_omni or closed_occ[nb]:
                        vals.append(bin_r[nb])
                sm_r[b] = min(float(np.mean(vals)), 1.25 * r_g96)

        envelopes[skey] = SensorPolarEnvelope(
            sensor_key=skey,
            modality=mod,
            sensor_neu=s_origin,
            active_intervals_s=intervals,
            is_omnidirectional=is_omni,
            n_bins=B,
            bin_occupied=np.ones(B, dtype=bool) if is_omni else closed_occ,
            bin_r_max_m=sm_r,
            r_min_m=r_min,
            r_global_q96_m=r_g96,
            el_min_rad=el_min,
            el_max_rad=el_max,
        )

    return DetectableRegionModel(
        t0_ns=t0_ns,
        ep_start_s=t_min,
        ep_end_s=t_max,
        ground=ground_model,
        envelopes=envelopes,
        cfg=cast(LifecycleConfig, cfg),
    )


def _interp_track_6d(
    tr: TrackCandidate,
    t_query_s: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate (or linearly extrapolate near boundary) 6D state & covariance of track."""
    ts = tr.timestamps_s
    idx = int(np.searchsorted(ts, t_query_s))
    if idx <= 0:
        dt = float(t_query_s - ts[0])
        x = tr.states_6d[0].copy()
        x[:3] = x[:3] + x[3:6] * dt
        P = tr.covs_6d[0].copy()
        P[:3, :3] += (dt * dt) * P[3:6, 3:6]
        return x, P
    if idx >= len(ts):
        dt = float(t_query_s - ts[-1])
        x = tr.states_6d[-1].copy()
        x[:3] = x[:3] + x[3:6] * dt
        P = tr.covs_6d[-1].copy()
        P[:3, :3] += (dt * dt) * P[3:6, 3:6]
        return x, P
    t0, t1 = float(ts[idx - 1]), float(ts[idx])
    alpha = (t_query_s - t0) / max(t1 - t0, 1e-6)
    x = (1.0 - alpha) * tr.states_6d[idx - 1] + alpha * tr.states_6d[idx]
    P = (1.0 - alpha) * tr.covs_6d[idx - 1] + alpha * tr.covs_6d[idx]
    return x, P


def _detect_air_split_for_child(
    child: TrackCandidate,
    all_tracks: Sequence[TrackCandidate],
    cfg: LifecycleConfig,
) -> Optional[SplitMergeLink]:
    """
    Check if `child` branched in mid-air from an already-established, continuing parent track
    (e.g. sub-drone launched from a carrier UAV), searching tau in [t_b0 - split_backproj_max_s, t_b0]
    to account for radar resolution-cell separation delay.
    """
    tb0 = float(child.timestamps_s[0])
    xb0 = child.states_6d[0]
    Pb0 = child.covs_6d[0]

    best_link: Optional[SplitMergeLink] = None
    best_score = float("inf")

    tau_grid = np.linspace(0.0, cfg.split_backproj_max_s, 9)
    for parent in all_tracks:
        if parent.track_uuid == child.track_uuid:
            continue
        ta0, ta1 = float(parent.timestamps_s[0]), float(parent.timestamps_s[-1])
        # Parent must pre-date child and continue after child's birth (distinguishes split from stitch!)
        if ta0 > (tb0 - cfg.split_min_parent_lead_s):
            continue
        if ta1 < (tb0 + cfg.split_min_parent_continue_s):
            continue

        # Anti-duplicate check: verify parent and child genuinely diverge after t_b0
        t_ov_end = min(ta1, float(child.timestamps_s[-1]))
        if t_ov_end > tb0 + 0.5:
            probe_ts = np.linspace(tb0, t_ov_end, min(10, max(2, int(t_ov_end - tb0) + 1)))
            seps = []
            for tp in probe_ts:
                xp, _ = _interp_track_6d(parent, float(tp))
                xc, _ = _interp_track_6d(child, float(tp))
                seps.append(float(np.linalg.norm(xc[:3] - xp[:3])))
            max_div = max(seps) if seps else 0.0
        else:
            max_div = float("inf")
        if max_div < cfg.split_min_post_divergence_m:
            continue

        for dt_back in tau_grid:
            tau = tb0 - float(dt_back)
            if tau < ta0:
                continue
            xp, Pp = _interp_track_6d(parent, tau)
            # Back-project child to release instant tau
            pc_tau = xb0[:3] - xb0[3:6] * float(dt_back)
            Pc_pos = (
                Pb0[:3, :3]
                + (dt_back ** 2) * Pb0[3:6, 3:6]
                + (cfg.split_resolution_sigma_m ** 2) * np.eye(3)
            )
            diff_p = pc_tau - xp[:3]
            dist_m = float(np.linalg.norm(diff_p))
            if dist_m > cfg.split_max_dist_m:
                continue
            S_pos = 0.5 * ((Pc_pos + Pp[:3, :3]) + (Pc_pos + Pp[:3, :3]).T) + 1e-4 * np.eye(3)
            d2 = float(diff_p @ np.linalg.solve(S_pos, diff_p))
            dv = float(np.linalg.norm(xb0[3:6] - xp[3:6]))
            if d2 <= cfg.split_max_mahal_3d and dv <= cfg.split_max_delta_v_mps:
                if d2 < best_score:
                    best_score = d2
                    best_link = SplitMergeLink(
                        relation="AIR_SPLIT",
                        parent_uuid=parent.track_uuid,
                        event_time_s=round(tau, 3),
                        backproj_dt_s=round(float(dt_back), 3),
                        sep_dist_m=round(dist_m, 2),
                        mahal_d2_3d=round(d2, 3),
                        delta_v_mps=round(dv, 2),
                        post_max_divergence_m=round(max_div if math.isfinite(max_div) else -1.0, 2),
                    )
    return best_link


def _detect_air_merge_for_child(
    child: TrackCandidate,
    all_tracks: Sequence[TrackCandidate],
    cfg: LifecycleConfig,
) -> Optional[SplitMergeLink]:
    """Symmetric check for a track terminating by merging/docking into a continuing carrier track."""
    tb1 = float(child.timestamps_s[-1])
    xb1 = child.states_6d[-1]
    Pb1 = child.covs_6d[-1]
    tb0 = float(child.timestamps_s[0])

    best_link: Optional[SplitMergeLink] = None
    best_score = float("inf")
    tau_grid = np.linspace(0.0, cfg.split_backproj_max_s, 9)

    for host in all_tracks:
        if host.track_uuid == child.track_uuid:
            continue
        ta0, ta1 = float(host.timestamps_s[0]), float(host.timestamps_s[-1])
        if ta0 > tb1 - 1.0 or ta1 < tb1 + cfg.split_min_parent_continue_s:
            continue

        t_ov_start = max(ta0, tb0)
        if tb1 <= t_ov_start + 2.0:
            continue
        probe_ts = np.linspace(t_ov_start, tb1, min(10, max(2, int(tb1 - t_ov_start) + 1)))
        max_div = max(
            float(np.linalg.norm(_interp_track_6d(child, float(tp))[0][:3] - _interp_track_6d(host, float(tp))[0][:3]))
            for tp in probe_ts
        )
        if max_div < cfg.split_min_post_divergence_m:
            continue

        for dt_fwd in tau_grid:
            tau = tb1 + float(dt_fwd)
            if tau > ta1:
                continue
            xh, Ph = _interp_track_6d(host, tau)
            pc_tau = xb1[:3] + xb1[3:6] * float(dt_fwd)
            Pc_pos = (
                Pb1[:3, :3]
                + (dt_fwd ** 2) * Pb1[3:6, 3:6]
                + (cfg.split_resolution_sigma_m ** 2) * np.eye(3)
            )
            diff_p = pc_tau - xh[:3]
            dist_m = float(np.linalg.norm(diff_p))
            if dist_m > cfg.split_max_dist_m:
                continue
            S_pos = 0.5 * ((Pc_pos + Ph[:3, :3]) + (Pc_pos + Ph[:3, :3]).T) + 1e-4 * np.eye(3)
            d2 = float(diff_p @ np.linalg.solve(S_pos, diff_p))
            dv = float(np.linalg.norm(xb1[3:6] - xh[3:6]))
            if d2 <= cfg.split_max_mahal_3d and dv <= cfg.split_max_delta_v_mps:
                if d2 < best_score:
                    best_score = d2
                    best_link = SplitMergeLink(
                        relation="AIR_MERGE",
                        parent_uuid=host.track_uuid,
                        event_time_s=round(tau, 3),
                        backproj_dt_s=round(float(dt_fwd), 3),
                        sep_dist_m=round(dist_m, 2),
                        mahal_d2_3d=round(d2, 3),
                        delta_v_mps=round(dv, 2),
                        post_max_divergence_m=round(max_div if math.isfinite(max_div) else -1.0, 2),
                    )
    return best_link


def _estimate_takeoff_event(
    tr: TrackCandidate,
    region: DetectableRegionModel,
    frame: Optional[Any] = None,
) -> Optional[SurfaceEndpointEvent]:
    cfg = region.cfg
    x0 = tr.states_6d[0]
    P0 = tr.covs_6d[0]
    t0 = float(tr.timestamps_s[0])
    u_g = region.ground.ground_u_at(float(x0[0]), float(x0[1]))
    agl0 = float(x0[2] - u_g)
    sigma_u0 = math.sqrt(max(float(P0[2, 2]), 4.0))

    # Estimate robust initial vertical rate over first min(5 steps, track)
    k_win = min(len(tr.timestamps_s) - 1, 4)
    if k_win >= 1 and (tr.timestamps_s[k_win] - t0) > 0.2:
        vu_est = float((tr.states_6d[k_win, 2] - x0[2]) / (tr.timestamps_s[k_win] - t0))
        vu_eff = 0.5 * (float(x0[5]) + vu_est)
    else:
        vu_eff = float(x0[5])

    method: Optional[str] = None
    dt_ext = 0.0
    pad_n, pad_e = float(x0[0]), float(x0[1])

    if agl0 <= (cfg.direct_surface_agl_m + 1.5 * sigma_u0) and vu_eff >= -1.2:
        method = "observed_low_agl"
        if vu_eff > 0.5 and agl0 > 0.0:
            dt_ext = min(agl0 / vu_eff, 6.0)
            pad_n -= 0.5 * float(x0[3]) * dt_ext
            pad_e -= 0.5 * float(x0[4]) * dt_ext
    elif 0.0 < agl0 <= cfg.extrap_max_agl_m and vu_eff >= cfg.extrap_min_vert_rate_mps:
        dt_cand = agl0 / vu_eff
        if dt_cand <= cfg.extrap_max_dt_s and (t0 - dt_cand) >= (region.ep_start_s - 10.0):
            method = "kinematic_extrapolated"
            dt_ext = float(dt_cand)
            pad_n -= float(x0[3]) * dt_ext
            pad_e -= float(x0[4]) * dt_ext

    if method is None:
        return None

    u_pad = region.ground.ground_u_at(pad_n, pad_e)
    var_n = float(P0[0, 0]) + (dt_ext ** 2) * float(P0[3, 3]) + 0.25 * (cfg.sigma_a_horiz_mps2 ** 2) * (dt_ext ** 4)
    var_e = float(P0[1, 1]) + (dt_ext ** 2) * float(P0[4, 4]) + 0.25 * (cfg.sigma_a_horiz_mps2 ** 2) * (dt_ext ** 4)
    home_d = region.ground.nearest_home_dist_m(pad_n, pad_e)
    corroborated = bool(home_d is not None and home_d <= cfg.home_corroboration_radius_m)

    lat_d = lon_d = alt_d = None
    if frame is not None and hasattr(frame, "neu_to_lla"):
        lla = np.asarray(frame.neu_to_lla(np.array([pad_n, pad_e, u_pad])), dtype=np.float64).ravel()
        lat_d, lon_d, alt_d = round(float(lla[0]), 7), round(float(lla[1]), 7), round(float(lla[2]), 2)

    return SurfaceEndpointEvent(
        event_type="TAKEOFF",
        method=method,
        timestamp_s=round(t0 - dt_ext, 3),
        pos_neu_m=np.array([round(pad_n, 2), round(pad_e, 2), round(u_pad, 2)]),
        horiz_std_ne_m=(round(math.sqrt(max(var_n, 1.0)), 2), round(math.sqrt(max(var_e, 1.0)), 2)),
        agl_at_track_end_m=round(agl0, 2),
        vert_rate_mps=round(vu_eff, 2),
        extrap_dt_s=round(dt_ext, 2),
        corroborated_by_home=corroborated,
        lat_deg=lat_d,
        lon_deg=lon_d,
        alt_m=alt_d,
    )


def _estimate_landing_event(
    tr: TrackCandidate,
    region: DetectableRegionModel,
    frame: Optional[Any] = None,
) -> Optional[SurfaceEndpointEvent]:
    cfg = region.cfg
    x1 = tr.states_6d[-1]
    P1 = tr.covs_6d[-1]
    t1 = float(tr.timestamps_s[-1])
    u_g = region.ground.ground_u_at(float(x1[0]), float(x1[1]))
    agl1 = float(x1[2] - u_g)
    sigma_u1 = math.sqrt(max(float(P1[2, 2]), 4.0))

    k_back = max(0, len(tr.timestamps_s) - 5)
    if (len(tr.timestamps_s) - 1) > k_back and (t1 - tr.timestamps_s[k_back]) > 0.2:
        vu_est = float((x1[2] - tr.states_6d[k_back, 2]) / (t1 - tr.timestamps_s[k_back]))
        vu_eff = 0.5 * (float(x1[5]) + vu_est)
    else:
        vu_eff = float(x1[5])

    method: Optional[str] = None
    dt_ext = 0.0
    pad_n, pad_e = float(x1[0]), float(x1[1])

    if agl1 <= (cfg.direct_surface_agl_m + 1.5 * sigma_u1) and vu_eff <= 1.2:
        method = "observed_low_agl"
        if vu_eff < -0.5 and agl1 > 0.0:
            dt_ext = min(agl1 / (-vu_eff), 6.0)
            pad_n += 0.5 * float(x1[3]) * dt_ext
            pad_e += 0.5 * float(x1[4]) * dt_ext
    elif 0.0 < agl1 <= cfg.extrap_max_agl_m and vu_eff <= -cfg.extrap_min_vert_rate_mps:
        dt_cand = agl1 / (-vu_eff)
        if dt_cand <= cfg.extrap_max_dt_s and (t1 + dt_cand) <= (region.ep_end_s + 10.0):
            method = "kinematic_extrapolated"
            dt_ext = float(dt_cand)
            pad_n += float(x1[3]) * dt_ext
            pad_e += float(x1[4]) * dt_ext

    if method is None:
        return None

    u_pad = region.ground.ground_u_at(pad_n, pad_e)
    var_n = float(P1[0, 0]) + (dt_ext ** 2) * float(P1[3, 3]) + 0.25 * (cfg.sigma_a_horiz_mps2 ** 2) * (dt_ext ** 4)
    var_e = float(P1[1, 1]) + (dt_ext ** 2) * float(P1[4, 4]) + 0.25 * (cfg.sigma_a_horiz_mps2 ** 2) * (dt_ext ** 4)
    home_d = region.ground.nearest_home_dist_m(pad_n, pad_e)
    corroborated = bool(home_d is not None and home_d <= cfg.home_corroboration_radius_m)

    lat_d = lon_d = alt_d = None
    if frame is not None and hasattr(frame, "neu_to_lla"):
        lla = np.asarray(frame.neu_to_lla(np.array([pad_n, pad_e, u_pad])), dtype=np.float64).ravel()
        lat_d, lon_d, alt_d = round(float(lla[0]), 7), round(float(lla[1]), 7), round(float(lla[2]), 2)

    return SurfaceEndpointEvent(
        event_type="LANDING",
        method=method,
        timestamp_s=round(t1 + dt_ext, 3),
        pos_neu_m=np.array([round(pad_n, 2), round(pad_e, 2), round(u_pad, 2)]),
        horiz_std_ne_m=(round(math.sqrt(max(var_n, 1.0)), 2), round(math.sqrt(max(var_e, 1.0)), 2)),
        agl_at_track_end_m=round(agl1, 2),
        vert_rate_mps=round(vu_eff, 2),
        extrap_dt_s=round(dt_ext, 2),
        corroborated_by_home=corroborated,
        lat_deg=lat_d,
        lon_deg=lon_d,
        alt_m=alt_d,
    )


def _cluster_takeoff_and_landing_sites(
    verdicts: Sequence[TrackLifecycleVerdict],
    cluster_radius_m: float,
) -> List[Dict[str, Any]]:
    """
    Associate take-off and landing points to shared physical pad site_ids (SITE_01, SITE_02, ...)
    purely for tactical reporting — intentionally NEVER merging or reconnecting separate tracks!
    """
    events: List[Tuple[str, SurfaceEndpointEvent]] = []
    for v in verdicts:
        if not v.keep_track:
            continue
        if v.takeoff_event is not None:
            events.append((v.track_uuid, v.takeoff_event))
        if v.landing_event is not None:
            events.append((v.track_uuid, v.landing_event))

    clusters: List[Dict[str, Any]] = []
    for tr_uid, ev in events:
        placed = False
        for cl in clusters:
            dist = math.hypot(float(ev.pos_neu_m[0]) - cl["n_m"], float(ev.pos_neu_m[1]) - cl["e_m"])
            if dist <= cluster_radius_m:
                cl["events"].append((tr_uid, ev))
                pts = np.vstack([e[1].pos_neu_m for e in cl["events"]])
                cl["n_m"] = float(np.mean(pts[:, 0]))
                cl["e_m"] = float(np.mean(pts[:, 1]))
                cl["u_m"] = float(np.mean(pts[:, 2]))
                placed = True
                break
        if not placed:
            clusters.append({
                "n_m": float(ev.pos_neu_m[0]),
                "e_m": float(ev.pos_neu_m[1]),
                "u_m": float(ev.pos_neu_m[2]),
                "events": [(tr_uid, ev)],
            })

    clusters.sort(key=lambda c: -len(c["events"]))
    site_summaries: List[Dict[str, Any]] = []
    for idx, cl in enumerate(clusters, 1):
        sid = f"SITE_{idx:02d}"
        to_tracks = []
        ldg_tracks = []
        for tr_uid, ev in cl["events"]:
            ev.site_id = sid
            if ev.event_type == "TAKEOFF":
                to_tracks.append(tr_uid)
            else:
                ldg_tracks.append(tr_uid)
        site_summaries.append({
            "site_id": sid,
            "center_n_m": round(cl["n_m"], 2),
            "center_e_m": round(cl["e_m"], 2),
            "center_u_m": round(cl["u_m"], 2),
            "total_events": len(cl["events"]),
            "takeoff_count": len(to_tracks),
            "landing_count": len(ldg_tracks),
            "takeoff_track_uuids": to_tracks,
            "landing_track_uuids": ldg_tracks,
            "note": "Shared pad reported only; landed -> takeoff tracks intentionally NOT reconnected.",
        })
    return site_summaries


def evaluate_topological_lifecycle_and_pruning(
    tracks: Sequence[TrackCandidate],
    region: DetectableRegionModel,
    *,
    frame: Optional[Any] = None,
) -> Tuple[List[TrackLifecycleVerdict], List[Dict[str, Any]]]:
    """
    Classify every track's birth and death mechanism against DetectableRegionModel,
    detect carrier air-splits / air-merges, acquire take-off & landing coordinates,
    apply boundary-consistent topological Stage 3.5 pruning, and cluster launch/landing pads.
    """
    cfg = region.cfg
    verdicts: List[TrackLifecycleVerdict] = []

    for tr in tracks:
        t0, t1 = float(tr.timestamps_s[0]), float(tr.timestamps_s[-1])
        p0, p1 = tr.states_6d[0, :3], tr.states_6d[-1, :3]
        cov0 = region.query_coverage(p0, t0)
        cov1 = region.query_coverage(p1, t1)

        to_ev = _estimate_takeoff_event(tr, region, frame=frame)
        ldg_ev = _estimate_landing_event(tr, region, frame=frame)
        split_lk = _detect_air_split_for_child(tr, tracks, cfg)
        merge_lk = _detect_air_merge_for_child(tr, tracks, cfg)

        # Priority order for physical birth classification:
        #   1. Observed low-AGL TAKEOFF (informative even near episode start!)
        #   2. EPISODE_START (already airborne at recording start)
        #   3. AIR_SPLIT (launched from continuing parent track)
        #   4. Extrapolated TAKEOFF (climbing from ground below radar horizon)
        #   5. SENSOR_TURN_ON (sensor covering p0 just activated)
        #   6. COVERAGE_ENTRY (at spatial range/sector/elevation boundary of D_hat)
        #   7. MIDAIR_INTERIOR_ANOMALY (unexplained birth in empty mid-air inside active coverage!)
        if to_ev is not None and to_ev.method == "observed_low_agl":
            birth_mode = "TAKEOFF"
        elif t0 <= (region.ep_start_s + cfg.episode_boundary_tol_s):
            birth_mode = "EPISODE_START"
            to_ev = None
        elif split_lk is not None:
            birth_mode = "AIR_SPLIT"
            to_ev = None
        elif to_ev is not None:
            birth_mode = "TAKEOFF"
        elif cov0["near_sensor_turn_on"]:
            birth_mode = "SENSOR_TURN_ON"
        elif cov0["near_spatial_boundary"] or not cov0["is_interior"]:
            birth_mode = "COVERAGE_ENTRY"
        else:
            birth_mode = "MIDAIR_INTERIOR_ANOMALY"

        # Symmetric priority order for physical death classification
        if ldg_ev is not None and ldg_ev.method == "observed_low_agl":
            death_mode = "LANDING"
        elif t1 >= (region.ep_end_s - cfg.episode_boundary_tol_s):
            death_mode = "EPISODE_END"
            ldg_ev = None
        elif merge_lk is not None:
            death_mode = "AIR_MERGE"
            ldg_ev = None
        elif ldg_ev is not None:
            death_mode = "LANDING"
        elif cov1["near_sensor_turn_off"]:
            death_mode = "SENSOR_TURN_OFF"
        elif cov1["near_spatial_boundary"] or not cov1["is_interior"]:
            death_mode = "COVERAGE_EXIT"
        else:
            death_mode = "MIDAIR_INTERIOR_ANOMALY"

        birth_valid = birth_mode != "MIDAIR_INTERIOR_ANOMALY"
        death_valid = death_mode != "MIDAIR_INTERIOR_ANOMALY"

        dur = tr.duration_s
        hits = tr.hit_count
        disp = tr.net_displacement_m
        is_coop = tr.is_cooperative or tr.has_friendly_serial

        keep = True
        reason = "kept_boundary_consistent"
        if is_coop:
            if dur + 1e-9 < cfg.coop_min_duration_s or hits < cfg.coop_min_hits:
                keep = False
                reason = "pruned_coop_below_1s_2hits"
            else:
                reason = "kept_cooperative_exempt"
        elif birth_valid and death_valid:
            if dur + 1e-9 < cfg.boundary_valid_min_duration_s or hits < cfg.boundary_valid_min_hits:
                keep = False
                reason = "pruned_micro_fragment_below_4s_4hits"
        elif birth_valid ^ death_valid:
            # One endpoint explained (e.g. took off, then lost in clutter), one unexplained mid-air
            if dur + 1e-9 < cfg.half_open_min_duration_s or hits < cfg.half_open_min_hits:
                keep = False
                reason = (
                    "pruned_half_open_midair_birth"
                    if not birth_valid
                    else "pruned_half_open_midair_death"
                )
            else:
                reason = "kept_long_half_open_track"
        else:
            # BOTH birth AND death occurred in empty mid-air deep inside active detectable coverage!
            multi_sensor = len(tr.sensor_keys) >= 2
            if (
                dur + 1e-9 < cfg.midair_both_min_duration_s
                or hits < cfg.midair_both_min_hits
                or (disp < cfg.midair_both_min_disp_m and not multi_sensor)
            ):
                keep = False
                reason = "pruned_midair_interior_birth_and_death_anomaly"
            else:
                reason = "kept_long_multisensor_despite_interior_endpoints"

        verdicts.append(
            TrackLifecycleVerdict(
                track_uuid=tr.track_uuid,
                duration_s=round(dur, 2),
                hit_count=int(hits),
                net_displacement_m=round(disp, 2),
                birth_mode=birth_mode,
                death_mode=death_mode,
                birth_valid=birth_valid,
                death_valid=death_valid,
                birth_p_cov=cov0["p_cov"],
                death_p_cov=cov1["p_cov"],
                birth_agl_m=cov0["agl_m"],
                death_agl_m=cov1["agl_m"],
                takeoff_event=to_ev,
                landing_event=ldg_ev,
                split_link=split_lk,
                merge_link=merge_lk,
                keep_track=keep,
                prune_reason=reason,
            )
        )

    sites = _cluster_takeoff_and_landing_sites(verdicts, cfg.pad_cluster_radius_m)
    return verdicts, sites


def validate_coverage_proxy_against_gt(
    gt_tracks: Sequence[Any],
    det_rows: Sequence[Tuple[str, str, float, np.ndarray, np.ndarray]],
    region: DetectableRegionModel,
    *,
    hit_time_tol_s: float = 1.25,
) -> Dict[str, Any]:
    """
    Empirically test whether the detection-derived DetectableRegionModel D_hat(p, t) is a
    faithful proxy for physical detectability on labeled Dronetag ground-truth episodes:
      1. Measures actual sensor detection recall P(any physical sensor detection within +/-1.25 s)
         across P_cov bins: low (<0.25), boundary ([0.25, 0.72)), interior (>=0.72).
      2. Evaluates GT track birth/death classifications to check what fraction of true GT tracks
         would ever look like MIDAIR_INTERIOR_ANOMALY.
    """
    phys_ts = np.sort(
        np.array(
            [float(r[2]) for r in det_rows if any(tok in str(r[1]).upper() for tok in _PHYSICAL_SKIN_MODALITIES)],
            dtype=np.float64,
        )
    )

    bin_hits: Dict[str, List[int]] = {"outside_lt_0.25": [], "boundary_0.25_0.72": [], "interior_ge_0.72": []}
    gt_candidates: List[TrackCandidate] = []

    for gi, gt in enumerate(gt_tracks):
        df = getattr(gt, "df", None)
        if df is None or df.empty or len(df) < 2:
            continue
        ts_s = (df["timestamp_ns"].to_numpy(dtype=np.int64) - region.t0_ns) * 1e-9
        pos = df[["n_m", "e_m", "u_m"]].to_numpy(dtype=np.float64)
        if all(c in df.columns for c in ("vn_mps", "ve_mps", "vu_mps")):
            vel = df[["vn_mps", "ve_mps", "vu_mps"]].to_numpy(dtype=np.float64)
        else:
            vel = np.gradient(pos, np.maximum(ts_s, 1e-3), axis=0)

        states_6d = np.hstack([pos, vel])
        covs_6d = np.tile(np.diag([9.0, 9.0, 16.0, 2.25, 2.25, 2.25]), (len(ts_s), 1, 1))
        gt_candidates.append(
            TrackCandidate(
                track_uuid=f"GT_{gi+1}_{getattr(gt, 'drone_name', 'UAV')}",
                timestamps_s=ts_s,
                states_6d=states_6d,
                covs_6d=covs_6d,
                hit_count=len(ts_s),
            )
        )

        # Subsample 1 Hz GT epochs every 2 steps for fast empirical coverage-bin recall audit
        for k in range(0, len(ts_s), 2):
            cov = region.query_coverage(pos[k], float(ts_s[k]))
            pc = float(cov["p_cov"])
            idx = int(np.searchsorted(phys_ts, ts_s[k]))
            has_det = False
            for ck in (idx - 1, idx):
                if 0 <= ck < phys_ts.size and abs(float(phys_ts[ck]) - float(ts_s[k])) <= hit_time_tol_s:
                    has_det = True
                    break
            bkey = (
                "interior_ge_0.72"
                if pc >= region.cfg.interior_cov_threshold
                else ("boundary_0.25_0.72" if pc >= 0.25 else "outside_lt_0.25")
            )
            bin_hits[bkey].append(1 if has_det else 0)

    gt_verdicts, _ = evaluate_topological_lifecycle_and_pruning(gt_candidates, region)
    gt_midair_both = sum(1 for v in gt_verdicts if (not v.birth_valid) and (not v.death_valid))
    gt_kept = sum(1 for v in gt_verdicts if v.keep_track)

    recall_by_bin = {
        k: {
            "n_gt_epochs": len(v),
            "empirical_sensor_activity_rate": round(float(np.mean(v)), 4) if v else None,
        }
        for k, v in bin_hits.items()
    }
    return {
        "gt_tracks_evaluated": len(gt_verdicts),
        "gt_tracks_kept_by_topological_rule": int(gt_kept),
        "gt_tracks_with_both_ends_midair_anomaly": int(gt_midair_both),
        "gt_birth_modes": dict(pd.Series([v.birth_mode for v in gt_verdicts]).value_counts().items()) if gt_verdicts else {},
        "gt_death_modes": dict(pd.Series([v.death_mode for v in gt_verdicts]).value_counts().items()) if gt_verdicts else {},
        "recall_by_p_cov_bin": recall_by_bin,
    }


def plot_lifecycle_and_coverage_overview(
    region: DetectableRegionModel,
    tracks: Sequence[TrackCandidate],
    verdicts: Sequence[TrackLifecycleVerdict],
    sites: Sequence[Mapping[str, Any]],
    out_path: Path,
    title: str,
    *,
    slice_agl_m: float = 120.0,
    slice_time_s: Optional[float] = None,
) -> None:
    """
    Render a 2-panel diagnostic figure (180 DPI):
      Panel A: 2D horizontal NEU map of P_cov(n, e) at altitude slice_agl_m, sensor poses & sectors,
               surviving vs. pruned tracks, carrier air-split markers, and clustered TAKEOFF/LANDING pads.
      Panel B: Altitude AGL vs. Time lifecycle timeline showing ground horizon, sensor turn-on markers,
               take-off/landing ground extrapolations, carrier air-split branch, and pruned mid-air ghosts.
    """
    t_eval = float(slice_time_s) if slice_time_s is not None else 0.5 * (region.ep_start_s + region.ep_end_s)

    # Determine spatial plot bounds
    all_ne = []
    for env in region.envelopes.values():
        r_cap = min(env.r_global_q96_m, 3500.0)
        all_ne.append(env.sensor_neu[:2] + np.array([r_cap, r_cap]))
        all_ne.append(env.sensor_neu[:2] - np.array([r_cap, r_cap]))
    for tr in tracks:
        all_ne.append(tr.states_6d[:, :2])
    if all_ne:
        stacked = np.vstack([a.reshape(-1, 2) for a in all_ne])
        e_min, e_max = float(np.min(stacked[:, 1])) - 150.0, float(np.max(stacked[:, 1])) + 150.0
        n_min, n_max = float(np.min(stacked[:, 0])) - 150.0, float(np.max(stacked[:, 0])) + 150.0
    else:
        e_min, e_max, n_min, n_max = -2000.0, 2000.0, -2000.0, 2000.0

    grid_e = np.linspace(e_min, e_max, 85)
    grid_n = np.linspace(n_min, n_max, 85)
    EE, NN = np.meshgrid(grid_e, grid_n)
    PC = np.zeros_like(EE)
    for i in range(NN.shape[0]):
        for j in range(NN.shape[1]):
            u_pt = region.ground.ground_u_at(float(NN[i, j]), float(EE[i, j])) + slice_agl_m
            PC[i, j] = region.query_coverage(np.array([NN[i, j], EE[i, j], u_pt]), t_eval)["p_cov"]

    fig, (ax_map, ax_alt) = plt.subplots(1, 2, figsize=(15.6, 6.6), constrained_layout=True)

    cf = ax_map.contourf(EE, NN, PC, levels=np.linspace(0.0, 1.0, 11), cmap="Blues", alpha=0.45)
    ax_map.contour(
        EE, NN, PC,
        levels=[region.cfg.interior_cov_threshold],
        colors=["#1b4f72"],
        linewidths=1.4,
        linestyles="--",
    )
    cbar = fig.colorbar(cf, ax=ax_map, shrink=0.84, pad=0.02)
    cbar.set_label(f"Detectable Coverage Proxy $P_{{\\mathrm{{cov}}}}$ @ {slice_agl_m:.0f}m AGL, t={t_eval:.0f}s")

    for env in region.envelopes.values():
        ax_map.scatter(env.sensor_neu[1], env.sensor_neu[0], marker="^", s=95, color="#111111", zorder=6)
        ax_map.annotate(
            env.sensor_key,
            (env.sensor_neu[1], env.sensor_neu[0]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
        )

    v_by_uid = {v.track_uuid: v for v in verdicts}
    used_labels: Set[str] = set()
    placed_b_anchors: List[Tuple[float, float, int]] = []

    def _lbl_once(lbl: str) -> Optional[str]:
        if lbl in used_labels:
            return None
        used_labels.add(lbl)
        return lbl

    for tr in tracks:
        v = v_by_uid[tr.track_uuid]
        e_tr = tr.states_6d[:, 1]
        n_tr = tr.states_6d[:, 0]
        agl_tr = np.array([region.ground.agl_m(tr.states_6d[k, :3]) for k in range(len(tr.timestamps_s))])

        if v.keep_track:
            col = "#1e8449" if v.split_link is None else "#8e44ad"
            lw = 2.1
            ls = "-"
            cat_lbl = "Kept carrier-split child" if v.split_link is not None else "Kept valid track"
        else:
            col = "#c0392b"
            lw = 1.7
            ls = "--"
            cat_lbl = "Pruned mid-air/half-open anomaly"

        ax_map.plot(e_tr, n_tr, color=col, lw=lw, ls=ls, label=_lbl_once(cat_lbl), zorder=4)
        ax_alt.plot(tr.timestamps_s, agl_tr, color=col, lw=lw, ls=ls, label=_lbl_once(cat_lbl), zorder=4)

        short_tag = tr.track_uuid.split("_")[0]
        mid_k = len(e_tr) // 2
        ax_map.annotate(
            short_tag,
            (float(e_tr[mid_k]), float(n_tr[mid_k])),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8.0,
            color=col,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72),
        )
        # Stagger Panel B label anchor along track to avoid mid-panel label collisions
        frac_anchor = 0.18 + 0.64 * ((len(placed_b_anchors) * 0.37) % 1.0)
        anc_k = min(len(tr.timestamps_s) - 1, max(0, int(round(frac_anchor * (len(tr.timestamps_s) - 1)))))
        tx_b, ty_b = float(tr.timestamps_s[anc_k]), float(agl_tr[anc_k])
        dy_pts = 8
        for px_b, py_b, pdy in placed_b_anchors:
            if abs(tx_b - px_b) < 160.0 and abs((ty_b + dy_pts * 0.7) - (py_b + pdy * 0.7)) < 16.0:
                dy_pts = -14 if dy_pts > 0 else (20 if pdy < 0 else -24)
        placed_b_anchors.append((tx_b, ty_b, dy_pts))
        short_bm = v.birth_mode.replace("MIDAIR_INTERIOR_ANOMALY", "MIDAIR_ANOM")
        short_dm = v.death_mode.replace("MIDAIR_INTERIOR_ANOMALY", "MIDAIR_ANOM")
        ax_alt.annotate(
            f"{short_tag}: {short_bm}->{short_dm}",
            (tx_b, ty_b),
            xytext=(0, dy_pts),
            textcoords="offset points",
            ha="center",
            fontsize=6.8,
            color=col,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78),
        )

        if v.keep_track and v.takeoff_event is not None:
            to = v.takeoff_event
            ax_map.scatter(to.pos_neu_m[1], to.pos_neu_m[0], marker="P", s=95, color="#2ecc71", edgecolors="#111", zorder=7, label=_lbl_once("Take-off point"))
            ax_alt.plot([to.timestamp_s, float(tr.timestamps_s[0])], [0.0, float(agl_tr[0])], ":", color="#2ecc71", lw=1.6)
            ax_alt.scatter(to.timestamp_s, 0.0, marker="P", s=85, color="#2ecc71", edgecolors="#111", zorder=7, label=_lbl_once("Take-off point"))

        if v.keep_track and v.landing_event is not None:
            ld = v.landing_event
            ax_map.scatter(ld.pos_neu_m[1], ld.pos_neu_m[0], marker="X", s=95, color="#e67e22", edgecolors="#111", zorder=7, label=_lbl_once("Landing point"))
            ax_alt.plot([float(tr.timestamps_s[-1]), ld.timestamp_s], [float(agl_tr[-1]), 0.0], ":", color="#e67e22", lw=1.6)
            ax_alt.scatter(ld.timestamp_s, 0.0, marker="X", s=85, color="#e67e22", edgecolors="#111", zorder=7, label=_lbl_once("Landing point"))

        if v.split_link is not None:
            ax_map.scatter(e_tr[0], n_tr[0], marker="*", s=145, color="#8e44ad", edgecolors="#111", zorder=8, label=_lbl_once("In-air split point"))
            ax_alt.scatter(float(tr.timestamps_s[0]), float(agl_tr[0]), marker="*", s=135, color="#8e44ad", edgecolors="#111", zorder=8, label=_lbl_once("In-air split point"))

        if not v.keep_track:
            ax_map.scatter([e_tr[0], e_tr[-1]], [n_tr[0], n_tr[-1]], marker="x", s=55, color="#c0392b", zorder=6)
            ax_alt.scatter([float(tr.timestamps_s[0]), float(tr.timestamps_s[-1])], [float(agl_tr[0]), float(agl_tr[-1])], marker="x", s=55, color="#c0392b", zorder=6)

    for st in sites:
        circle = plt.Circle(
            (float(st["center_e_m"]), float(st["center_n_m"])),
            region.cfg.pad_cluster_radius_m,
            fill=False,
            ec="#d35400",
            ls=":",
            lw=1.5,
        )
        ax_map.add_patch(circle)
        ax_map.annotate(
            f"{st['site_id']} (TO={st['takeoff_count']}, LDG={st['landing_count']})",
            (float(st["center_e_m"]), float(st["center_n_m"])),
            xytext=(6, 8),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            color="#a04000",
        )

    ax_map.set_xlabel("East (m)")
    ax_map.set_ylabel("North (m)")
    ax_map.set_title("A. Spatial Detectable Proxy $P_{\\mathrm{cov}}$, Lifecycle Endpoints & Pads")
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.grid(alpha=0.28)
    ax_map.legend(fontsize=7.6, loc="lower right")

    ax_alt.axhline(0.0, color="#5d4037", lw=1.6, label="Ground surface (0 m AGL)")
    ax_alt.axhspan(0.0, region.cfg.direct_surface_agl_m, color="#a5d6a7", alpha=0.22, label=f"Direct surface band (<={region.cfg.direct_surface_agl_m:.0f}m)")
    for env in region.envelopes.values():
        for t_on, _ in env.active_intervals_s:
            if t_on > region.ep_start_s + region.cfg.episode_boundary_tol_s:
                ax_alt.axvline(t_on, color="#2980b9", ls=":", lw=1.4, label=_lbl_once(f"{env.sensor_key} turn-on ({t_on:.0f}s)"))

    ax_alt.set_xlabel("Episode Time (s)")
    ax_alt.set_ylabel("Height Above Ground Level — AGL (m)")
    ax_alt.set_title("B. Altitude-Time Lifecycle, Surface Extrapolations & Mid-Air Pruning")
    ax_alt.grid(alpha=0.3)
    ax_alt.legend(fontsize=7.6, loc="upper right")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def verdicts_to_dataframe(
    verdicts: Sequence[TrackLifecycleVerdict],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for v in verdicts:
        to = v.takeoff_event
        ld = v.landing_event
        sp = v.split_link
        rows.append({
            "track_uuid": v.track_uuid,
            "keep_track": v.keep_track,
            "prune_reason": v.prune_reason,
            "duration_s": v.duration_s,
            "hit_count": v.hit_count,
            "net_disp_m": v.net_displacement_m,
            "birth_mode": v.birth_mode,
            "death_mode": v.death_mode,
            "birth_p_cov": v.birth_p_cov,
            "death_p_cov": v.death_p_cov,
            "birth_agl_m": v.birth_agl_m,
            "death_agl_m": v.death_agl_m,
            "split_parent_uuid": sp.parent_uuid if sp is not None else None,
            "split_time_s": sp.event_time_s if sp is not None else None,
            "split_sep_m": sp.sep_dist_m if sp is not None else None,
            "takeoff_method": to.method if to is not None else None,
            "takeoff_time_s": to.timestamp_s if to is not None else None,
            "takeoff_n_m": float(to.pos_neu_m[0]) if to is not None else None,
            "takeoff_e_m": float(to.pos_neu_m[1]) if to is not None else None,
            "takeoff_std_ne_m": f"{to.horiz_std_ne_m[0]:.1f},{to.horiz_std_ne_m[1]:.1f}" if to is not None else None,
            "takeoff_home_corroborated": to.corroborated_by_home if to is not None else None,
            "takeoff_site_id": to.site_id if to is not None else None,
            "landing_method": ld.method if ld is not None else None,
            "landing_time_s": ld.timestamp_s if ld is not None else None,
            "landing_n_m": float(ld.pos_neu_m[0]) if ld is not None else None,
            "landing_e_m": float(ld.pos_neu_m[1]) if ld is not None else None,
            "landing_std_ne_m": f"{ld.horiz_std_ne_m[0]:.1f},{ld.horiz_std_ne_m[1]:.1f}" if ld is not None else None,
            "landing_home_corroborated": ld.corroborated_by_home if ld is not None else None,
            "landing_site_id": ld.site_id if ld is not None else None,
        })
    return pd.DataFrame(rows)


def _project_meas_3d_for_coverage(m: Any) -> Optional[np.ndarray]:
    mt = str(getattr(m.meas_type, "value", m.meas_type)).lower()
    z = np.asarray(m.z, dtype=np.float64).ravel()
    if mt in ("pos_3d", "pos_3d_vel_3d", "pos_3d_vel_2d") and z.size >= 3 and np.all(np.isfinite(z[:3])):
        return z[:3].copy()
    if mt == "spherical_3d" and z.size >= 3 and np.all(np.isfinite(z[:3])) and np.all(np.isfinite(m.sensor_neu[:3])):
        r, az, el = float(z[0]), float(z[1]), float(z[2])
        if 2.0 <= r <= 25_000.0:
            rh = r * math.cos(el)
            return np.array([m.sensor_neu[0] + rh * math.cos(az), m.sensor_neu[1] + rh * math.sin(az), m.sensor_neu[2] + r * math.sin(el)])
    if mt == "polar_2d" and z.size >= 2 and np.all(np.isfinite(z[:2])) and np.all(np.isfinite(m.sensor_neu[:3])):
        r, az = float(z[0]), float(z[1])
        if 2.0 <= r <= 25_000.0:
            return np.array([m.sensor_neu[0] + r * math.cos(az), m.sensor_neu[1] + r * math.sin(az), m.sensor_neu[2] + 50.0])
    return None


def _run_on_campaign_dataset(input_path: str, out_dir: Path, cfg: LifecycleConfig) -> None:
    if not _PIPELINE_OK:
        raise RuntimeError("Project Meridian stage1/stage2/stage3 packages are required for --input dataset audit.")
    out_dir.mkdir(parents=True, exist_ok=True)
    descs = discover_episodes(input_path, allow_single_episode_fallback=False)
    labeled = [d for d in descs if d.has_ground_truth]
    target_descs = labeled if labeled else descs

    episodes = [ingest_episode(d, mode="train" if d.has_ground_truth else "test") for d in target_descs]
    pre_cfg = PreprocessConfig(enable_domain_gate=True, enable_utility_pruning=True)
    trk_cfg = TrackerConfig(smoothing_mode="none")
    artifact = train_model_on_episodes([e for e in episodes if e.non_empty_gt_tracks], pre_cfg, trk_cfg) if labeled else None

    summary_rows: List[Dict[str, Any]] = []
    for ep in episodes:
        cal = artifact.cal_params_for_scenario(ep.scenario_id) if artifact is not None else {}
        meas, rep = sanitize_and_harmonize(ep.measurements, ep.frame, cfg=pre_cfg)
        if cal:
            apply_calibration_to_measurements(meas, cal, only_significant=True, fill_missing_R=True)
        meas, rep = score_and_mask_clutter(meas, cfg=pre_cfg, report=rep)
        friendly_serials = {
            normalize_friendly_serial(sn).strip().upper()
            for sn in (getattr(getattr(ep, "friend_priors", None), "serial_numbers", ()) or ())
            if normalize_friendly_serial(sn).strip()
        }
        meas, _ = prune_low_utility_outliers(meas, frame=ep.frame, friendly_serials=friendly_serials)

        if not meas:
            continue
        t0_ns = min(m.timestamp_ns for m in meas)
        t_end_s = (max(m.timestamp_ns for m in meas) - t0_ns) * 1e-9

        det_rows: List[Tuple[str, str, float, np.ndarray, np.ndarray]] = []
        home_pts: List[np.ndarray] = []
        for m in meas:
            if m.is_quarantined:
                continue
            p3 = _project_meas_3d_for_coverage(m)
            if p3 is None:
                continue
            if "home_ground_station" in (m.preprocess_flags or ()):
                home_pts.append(p3)
                continue
            skey = f"{(m.team or '').strip().upper()}_{(m.canonical_sensor_id or m.sensor_id or '').strip().upper()}"
            det_rows.append((skey, str(m.modality or ""), (m.timestamp_ns - t0_ns) * 1e-9, m.sensor_neu, p3))

        region = fit_detectable_region_from_detections(
            det_rows,
            t0_ns=t0_ns,
            ep_start_s=0.0,
            ep_end_s=t_end_s,
            home_pts_neu=np.vstack(home_pts) if home_pts else None,
            cfg=cfg,
        )

        trk = MultiTargetTracker(cfg=trk_cfg, cal_params=cal, friendly_priors=ep.friend_priors)
        for _, batch in group_measurements_into_scans(meas, scan_window_ns=trk_cfg.scan_window_ns):
            trk.process_scan(batch)
        raw_frags = trk.finish()

        cands: List[TrackCandidate] = []
        for f in raw_frags:
            if not bool(getattr(f, "confirmed", True)):
                continue
            ts_f = (np.asarray(f.timestamps_ns, dtype=np.int64) - t0_ns) * 1e-9
            st_f = np.asarray(f.states_7d, dtype=np.float64)[:, :6]
            cv_f = np.asarray(f.covs_7d, dtype=np.float64)[:, :6, :6]
            attrs = getattr(f, "attrs", None)
            sn = str(getattr(attrs, "serial_number", "Unknown")) if attrs is not None else "Unknown"
            n_hits = sum(1 for m in (getattr(f, "measurements", []) or []) if "is_frozen_hold" not in getattr(m, "preprocess_flags", ()))
            cands.append(
                TrackCandidate(
                    track_uuid=str(f.track_uuid),
                    timestamps_s=ts_f,
                    states_6d=st_f,
                    covs_6d=cv_f,
                    hit_count=max(n_hits, len(ts_f)),
                    is_cooperative=bool(getattr(f, "is_cooperative", False)),
                    has_friendly_serial=(sn.strip().upper() in friendly_serials),
                    uas_confidence=float(getattr(f, "uas_confidence", 0.85)),
                    sensor_keys=set(getattr(f, "sensor_keys", ()) or ()),
                    classification=str(getattr(attrs, "classification", "Unknown")) if attrs is not None else "Unknown",
                    serial_number=sn,
                )
            )

        verdicts, sites = evaluate_topological_lifecycle_and_pruning(cands, region, frame=ep.frame)
        v_df = verdicts_to_dataframe(verdicts)
        v_df.to_csv(out_dir / f"{ep.episode_id}.lifecycle_events.csv", index=False)
        (out_dir / f"{ep.episode_id}.sites.json").write_text(json.dumps(sites, indent=2), encoding="utf-8")

        gt_val = validate_coverage_proxy_against_gt(ep.non_empty_gt_tracks, det_rows, region) if ep.non_empty_gt_tracks else {}
        (out_dir / f"{ep.episode_id}.coverage_validation.json").write_text(json.dumps(gt_val, indent=2), encoding="utf-8")

        plot_lifecycle_and_coverage_overview(
            region,
            cands,
            verdicts,
            sites,
            out_dir / f"{ep.episode_id}.lifecycle_overview.png",
            f"{ep.display_name} — Detectable Proxy, Splits, Take-Off/Landing & Topological Pruning",
        )
        n_kept = sum(1 for v in verdicts if v.keep_track)
        n_to = sum(1 for v in verdicts if v.keep_track and v.takeoff_event is not None)
        n_ld = sum(1 for v in verdicts if v.keep_track and v.landing_event is not None)
        n_sp = sum(1 for v in verdicts if v.keep_track and v.split_link is not None)
        summary_rows.append({
            "episode_id": ep.episode_id,
            "physical_sensors_modeled": len(region.envelopes),
            "confirmed_tracks_in": len(verdicts),
            "tracks_kept": n_kept,
            "tracks_pruned": len(verdicts) - n_kept,
            "takeoffs_reported": n_to,
            "landings_reported": n_ld,
            "air_splits_detected": n_sp,
            "clustered_pads": len(sites),
            "gt_tracks": gt_val.get("gt_tracks_evaluated", 0),
            "gt_midair_false_anomalies": gt_val.get("gt_tracks_with_both_ends_midair_anomaly", 0),
        })

    if summary_rows:
        sum_df = pd.DataFrame(summary_rows)
        sum_df.to_csv(out_dir / "lifecycle_campaign_summary.csv", index=False)
        print("\n=== Topological Lifecycle & Coverage Audit Summary ===")
        print(sum_df.to_string(index=False))


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Audit detectable space-time region proxy, carrier air-splits, take-off/landing sites, and topological track pruning."
    )
    parser.add_argument("--input", default="Testing datasets", help="Campaign folder or .zip archive")
    parser.add_argument("--out-dir", default="lifecycle_audit", help="Output directory for CSV/JSON/PNG reports")
    args = parser.parse_args(argv)
    _run_on_campaign_dataset(args.input, Path(args.out_dir), LifecycleConfig())


if __name__ == "__main__":
    main()
