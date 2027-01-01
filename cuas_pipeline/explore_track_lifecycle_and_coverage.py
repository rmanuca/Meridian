#!/usr/bin/env python3
"""
Project Meridian v3.2 — Fast Detectable Space-Time Coverage Proxy, Air-Split Detection,
Take-Off / Landing Point Acquisition, and Topological Stage 3.5 Track Pruning Explorer.

Optimized for full multi-episode campaigns:
  - Auto-loads existing `trained_model_params.json` (or `--model-params`) to skip redundant training.
  - Optional `--candidates-dir` loads tracks directly from `run_pipeline.py`'s `<episode>.candidates.csv`
    sidecars so all 6 episodes complete in ~15-30 seconds without re-running Stage 3 JPDA.
  - Vectorized O(1) temporal/spatial pre-gating for O(M^2) air-split & air-merge checks.
  - Vectorized 2D coverage grid + Matplotlib `LineCollection` batching (sub-second rendering on 2,500+ tracks).
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
import zipfile

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from stage1.calibrate import (
        apply_calibration_to_measurements,
        calibrate_sensors_against_gt,
        pool_calibration_dicts,
    )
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
    from stage3.tracker import (
        MultiTargetTracker,
        TrackerConfig,
        group_measurements_into_scans,
        resolve_episode_cal_params,
    )
    _PIPELINE_OK = True
except Exception:
    _PIPELINE_OK = False


_PHYSICAL_SKIN_MODALITIES = ("RADAR", "CAMERA", "EO", "IR", "OPTICAL", "ACOUSTIC", "LIDAR")


@dataclass
class LifecycleConfig:
    n_az_bins: int = 24
    omnidirectional_min_occupied_frac: float = 0.62
    range_high_quantile: float = 0.96
    range_low_quantile: float = 0.02
    el_low_quantile: float = 0.03
    el_high_quantile: float = 0.98
    min_dets_for_polar_sensor: int = 25
    sensor_gap_bridge_min_s: float = 35.0
    edge_range_band_frac: float = 0.14
    edge_range_band_min_m: float = 140.0
    edge_az_band_deg: float = 12.0
    interior_cov_threshold: float = 0.72
    boundary_cov_threshold: float = 0.22

    episode_boundary_tol_s: float = 15.0
    sensor_turn_on_off_tol_s: float = 15.0

    direct_surface_agl_m: float = 35.0
    extrap_max_agl_m: float = 95.0
    extrap_min_vert_rate_mps: float = 1.2
    extrap_max_dt_s: float = 18.0
    sigma_a_horiz_mps2: float = 2.5
    home_corroboration_radius_m: float = 120.0
    pad_cluster_radius_m: float = 60.0

    split_backproj_max_s: float = 4.0
    split_max_dist_m: float = 85.0
    split_max_mahal_3d: float = 18.5
    split_resolution_sigma_m: float = 20.0
    split_max_delta_v_mps: float = 32.0
    split_min_parent_lead_s: float = 3.0
    split_min_parent_continue_s: float = 2.0
    split_min_post_divergence_m: float = 40.0

    boundary_valid_min_duration_s: float = 4.0
    boundary_valid_min_hits: int = 4
    half_open_min_duration_s: float = 20.0
    half_open_min_hits: int = 12
    midair_both_min_duration_s: float = 75.0
    midair_both_min_hits: int = 35
    midair_both_min_disp_m: float = 180.0
    coop_min_duration_s: float = 1.0
    coop_min_hits: int = 2


@dataclass
class SensorPolarEnvelope:
    sensor_key: str
    modality: str
    sensor_neu: np.ndarray
    active_intervals_s: List[Tuple[float, float]]
    is_omnidirectional: bool
    n_bins: int
    bin_occupied: np.ndarray
    bin_r_max_m: np.ndarray
    r_min_m: float
    r_global_q96_m: float
    el_min_rad: float
    el_max_rad: float
    p_detect_interior: float = 0.88


@dataclass
class GroundSurfaceModel:
    ground_pts_neu: np.ndarray
    home_pts_neu: np.ndarray
    fallback_u_m: float = 0.0

    def ground_u_at(self, n_m: float, e_m: float) -> float:
        if self.ground_pts_neu.shape[0] == 0:
            return float(self.fallback_u_m)
        if self.ground_pts_neu.shape[0] == 1:
            return float(self.ground_pts_neu[0, 2])
        d_h = np.hypot(self.ground_pts_neu[:, 0] - n_m, self.ground_pts_neu[:, 1] - e_m)
        w = 1.0 / np.maximum(d_h, 25.0) ** 2
        return float(np.sum(w * self.ground_pts_neu[:, 2]) / np.sum(w))

    def ground_u_grid(self, nn: np.ndarray, ee: np.ndarray) -> np.ndarray:
        if self.ground_pts_neu.shape[0] == 0:
            return np.full_like(nn, float(self.fallback_u_m), dtype=np.float64)
        if self.ground_pts_neu.shape[0] == 1:
            return np.full_like(nn, float(self.ground_pts_neu[0, 2]), dtype=np.float64)
        d_h = np.hypot(
            nn[..., None] - self.ground_pts_neu[:, 0],
            ee[..., None] - self.ground_pts_neu[:, 1],
        )
        w = 1.0 / np.maximum(d_h, 25.0) ** 2
        return np.sum(w * self.ground_pts_neu[:, 2], axis=-1) / np.sum(w, axis=-1)

    def agl_m(self, pos_neu: np.ndarray) -> float:
        return float(pos_neu[2]) - self.ground_u_at(float(pos_neu[0]), float(pos_neu[1]))

    def agl_batch(self, pts_neu: np.ndarray) -> np.ndarray:
        return pts_neu[:, 2] - self.ground_u_grid(pts_neu[:, 0], pts_neu[:, 1])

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
        """Evaluate multi-sensor union D(t) = Union_s C_s(t) at (pos_neu, t_rel_s)."""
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

    def query_p_cov_grid_2d(self, nn: np.ndarray, ee: np.ndarray, slice_agl_m: float, t_rel_s: float) -> np.ndarray:
        """Vectorized 2D horizontal grid evaluation of P_cov(n, e) at fixed slice_agl_m and t_rel_s."""
        uu = self.ground.ground_u_grid(nn, ee) + float(slice_agl_m)
        p_miss_prod = np.ones_like(nn, dtype=np.float64)
        el_margin_rad = math.radians(1.5)

        for env in self.envelopes.values():
            if not any((t_on - 1.0) <= t_rel_s <= (t_off + 1.0) for t_on, t_off in env.active_intervals_s):
                continue
            dn = nn - float(env.sensor_neu[0])
            de = ee - float(env.sensor_neu[1])
            du = uu - float(env.sensor_neu[2])
            rh = np.hypot(dn, de)
            r3 = np.sqrt(rh * rh + du * du)
            az = np.arctan2(de, dn)
            el = np.arctan2(du, np.maximum(rh, 1e-3))

            b_idx = np.floor(((az + math.pi) / (2.0 * math.pi)) * env.n_bins).astype(int) % env.n_bins
            az_in = np.ones_like(b_idx, dtype=bool) if env.is_omnidirectional else env.bin_occupied[b_idx]
            r_lim = env.bin_r_max_m[b_idx]
            edge_band = np.maximum(self.cfg.edge_range_band_min_m, self.cfg.edge_range_band_frac * r_lim)

            c_r = np.where(
                r3 <= np.maximum(env.r_min_m, r_lim - edge_band),
                1.0,
                np.where(
                    r3 <= r_lim + 0.5 * edge_band,
                    np.clip((r_lim + 0.5 * edge_band - r3) / (1.5 * edge_band), 0.0, 1.0),
                    0.0,
                ),
            )
            c_el = np.where(
                (el < env.el_min_rad - el_margin_rad) | (el > env.el_max_rad + math.radians(4.0)),
                0.15,
                np.where(
                    (el < env.el_min_rad + el_margin_rad) | (el > env.el_max_rad - math.radians(3.0)),
                    0.65,
                    1.0,
                ),
            )
            if env.is_omnidirectional:
                c_az = 1.0
            else:
                prev_b = (b_idx - 1) % env.n_bins
                next_b = (b_idx + 1) % env.n_bins
                az_edge = az_in & ((~env.bin_occupied[prev_b]) | (~env.bin_occupied[next_b]))
                c_az = np.where(az_edge, 0.65, 1.0)

            c_s = np.where(az_in & (r3 >= 1.0), c_r * c_el * c_az, 0.0)
            p_miss_prod *= (1.0 - env.p_detect_interior * c_s)

        return 1.0 - p_miss_prod


@dataclass
class SurfaceEndpointEvent:
    event_type: str
    method: str
    timestamp_s: float
    pos_neu_m: np.ndarray
    horiz_std_ne_m: Tuple[float, float]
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
    relation: str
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
    timestamps_s: np.ndarray
    states_6d: np.ndarray
    covs_6d: np.ndarray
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
    birth_mode: str
    death_mode: str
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
            pts_all = np.vstack([it[3] for it in items])
            med_ne = np.median(pts_all[:, :2], axis=0)
            s_origin = np.array([med_ne[0], med_ne[1], ground_model.ground_u_at(med_ne[0], med_ne[1])])

        ts_arr = np.sort(np.array([it[1] for it in items], dtype=np.float64))
        intervals = _build_active_intervals(ts_arr, cfg.sensor_gap_bridge_min_s)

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
        closed_occ = raw_occ.copy()
        for b in range(B):
            if not raw_occ[b] and raw_occ[(b - 1) % B] and raw_occ[(b + 1) % B]:
                closed_occ[b] = True

        is_omni = float(np.mean(closed_occ)) >= cfg.omnidirectional_min_occupied_frac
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
        cfg=cfg,
    )


def _interp_track_pos_only(tr: TrackCandidate, t_query_s: float) -> np.ndarray:
    ts = tr.timestamps_s
    idx = int(np.searchsorted(ts, t_query_s))
    if idx <= 0:
        dt = float(t_query_s - ts[0])
        return tr.states_6d[0, :3] + tr.states_6d[0, 3:6] * dt
    if idx >= len(ts):
        dt = float(t_query_s - ts[-1])
        return tr.states_6d[-1, :3] + tr.states_6d[-1, 3:6] * dt
    t0, t1 = float(ts[idx - 1]), float(ts[idx])
    alpha = (t_query_s - t0) / max(t1 - t0, 1e-6)
    return (1.0 - alpha) * tr.states_6d[idx - 1, :3] + alpha * tr.states_6d[idx, :3]


def _interp_track_6d(tr: TrackCandidate, t_query_s: float) -> Tuple[np.ndarray, np.ndarray]:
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
    child_idx: int,
    all_tracks: Sequence[TrackCandidate],
    t0_arr: np.ndarray,
    t1_arr: np.ndarray,
    cfg: LifecycleConfig,
) -> Optional[SplitMergeLink]:
    child = all_tracks[child_idx]
    tb0 = float(t0_arr[child_idx])
    xb0 = child.states_6d[0]
    Pb0 = child.covs_6d[0]

    cand_idxs = np.flatnonzero(
        (t0_arr <= (tb0 - cfg.split_min_parent_lead_s))
        & (t1_arr >= (tb0 + cfg.split_min_parent_continue_s))
    )
    if cand_idxs.size == 0:
        return None

    coarse_rad_m = cfg.split_max_dist_m + cfg.split_max_delta_v_mps * cfg.split_backproj_max_s + 75.0
    best_link: Optional[SplitMergeLink] = None
    best_score = float("inf")
    tau_grid = np.linspace(0.0, cfg.split_backproj_max_s, 9)
    res_eye = (cfg.split_resolution_sigma_m ** 2) * np.eye(3)

    for p_idx in cand_idxs:
        p_i = int(p_idx)
        if p_i == child_idx:
            continue
        parent = all_tracks[p_i]
        p_parent_now = _interp_track_pos_only(parent, tb0)
        if float(np.linalg.norm(xb0[:3] - p_parent_now)) > coarse_rad_m:
            continue

        ta0, ta1 = float(t0_arr[p_i]), float(t1_arr[p_i])
        t_ov_end = min(ta1, float(child.timestamps_s[-1]))
        if t_ov_end > tb0 + 0.5:
            probe_ts = np.linspace(tb0, t_ov_end, min(8, max(2, int(t_ov_end - tb0) + 1)))
            max_div = max(
                float(np.linalg.norm(_interp_track_pos_only(child, float(tp)) - _interp_track_pos_only(parent, float(tp))))
                for tp in probe_ts
            )
        else:
            max_div = float("inf")
        if max_div < cfg.split_min_post_divergence_m:
            continue

        for dt_back in tau_grid:
            tau = tb0 - float(dt_back)
            if tau < ta0:
                continue
            xp, Pp = _interp_track_6d(parent, tau)
            pc_tau = xb0[:3] - xb0[3:6] * float(dt_back)
            diff_p = pc_tau - xp[:3]
            dist_m = float(np.linalg.norm(diff_p))
            if dist_m > cfg.split_max_dist_m:
                continue
            dv = float(np.linalg.norm(xb0[3:6] - xp[3:6]))
            if dv > cfg.split_max_delta_v_mps:
                continue
            Pc_pos = Pb0[:3, :3] + (dt_back ** 2) * Pb0[3:6, 3:6] + res_eye
            S_pos = 0.5 * ((Pc_pos + Pp[:3, :3]) + (Pc_pos + Pp[:3, :3]).T) + 1e-4 * np.eye(3)
            d2 = float(diff_p @ np.linalg.solve(S_pos, diff_p))
            if d2 <= cfg.split_max_mahal_3d and d2 < best_score:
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
    child_idx: int,
    all_tracks: Sequence[TrackCandidate],
    t0_arr: np.ndarray,
    t1_arr: np.ndarray,
    cfg: LifecycleConfig,
) -> Optional[SplitMergeLink]:
    child = all_tracks[child_idx]
    tb0 = float(t0_arr[child_idx])
    tb1 = float(t1_arr[child_idx])
    xb1 = child.states_6d[-1]
    Pb1 = child.covs_6d[-1]

    cand_idxs = np.flatnonzero(
        (t0_arr <= (tb1 - 1.0))
        & (t1_arr >= (tb1 + cfg.split_min_parent_continue_s))
    )
    if cand_idxs.size == 0:
        return None

    coarse_rad_m = cfg.split_max_dist_m + cfg.split_max_delta_v_mps * cfg.split_backproj_max_s + 75.0
    best_link: Optional[SplitMergeLink] = None
    best_score = float("inf")
    tau_grid = np.linspace(0.0, cfg.split_backproj_max_s, 9)
    res_eye = (cfg.split_resolution_sigma_m ** 2) * np.eye(3)

    for h_idx in cand_idxs:
        h_i = int(h_idx)
        if h_i == child_idx:
            continue
        ta0, ta1 = float(t0_arr[h_i]), float(t1_arr[h_i])
        t_ov_start = max(ta0, tb0)
        if tb1 <= t_ov_start + 2.0:
            continue
        host = all_tracks[h_i]
        p_host_now = _interp_track_pos_only(host, tb1)
        if float(np.linalg.norm(xb1[:3] - p_host_now)) > coarse_rad_m:
            continue

        probe_ts = np.linspace(t_ov_start, tb1, min(8, max(2, int(tb1 - t_ov_start) + 1)))
        max_div = max(
            float(np.linalg.norm(_interp_track_pos_only(child, float(tp)) - _interp_track_pos_only(host, float(tp))))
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
            diff_p = pc_tau - xh[:3]
            dist_m = float(np.linalg.norm(diff_p))
            if dist_m > cfg.split_max_dist_m:
                continue
            dv = float(np.linalg.norm(xb1[3:6] - xh[3:6]))
            if dv > cfg.split_max_delta_v_mps:
                continue
            Pc_pos = Pb1[:3, :3] + (dt_fwd ** 2) * Pb1[3:6, 3:6] + res_eye
            S_pos = 0.5 * ((Pc_pos + Ph[:3, :3]) + (Pc_pos + Ph[:3, :3]).T) + 1e-4 * np.eye(3)
            d2 = float(diff_p @ np.linalg.solve(S_pos, diff_p))
            if d2 <= cfg.split_max_mahal_3d and d2 < best_score:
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
        to_tracks: List[str] = []
        ldg_tracks: List[str] = []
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
    cfg = region.cfg
    if not tracks:
        return [], []

    t0_arr = np.array([float(tr.timestamps_s[0]) for tr in tracks], dtype=np.float64)
    t1_arr = np.array([float(tr.timestamps_s[-1]) for tr in tracks], dtype=np.float64)
    verdicts: List[TrackLifecycleVerdict] = []

    for idx, tr in enumerate(tracks):
        t0, t1 = float(t0_arr[idx]), float(t1_arr[idx])
        p0, p1 = tr.states_6d[0, :3], tr.states_6d[-1, :3]
        cov0 = region.query_coverage(p0, t0)
        cov1 = region.query_coverage(p1, t1)

        to_ev = _estimate_takeoff_event(tr, region, frame=frame)
        ldg_ev = _estimate_landing_event(tr, region, frame=frame)
        split_lk = _detect_air_split_for_child(idx, tracks, t0_arr, t1_arr, cfg)
        merge_lk = _detect_air_merge_for_child(idx, tracks, t0_arr, t1_arr, cfg)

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
            if dur + 1e-9 < cfg.half_open_min_duration_s or hits < cfg.half_open_min_hits:
                keep = False
                reason = "pruned_half_open_midair_birth" if not birth_valid else "pruned_half_open_midair_death"
            else:
                reason = "kept_long_half_open_track"
        else:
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

        for k in range(0, len(ts_s), 2):
            cov = region.query_coverage(pos[k], float(ts_s[k]))
            pc = float(cov["p_cov"])
            idx = int(np.searchsorted(phys_ts, ts_s[k]))
            has_det = any(
                0 <= ck < phys_ts.size and abs(float(phys_ts[ck]) - float(ts_s[k])) <= hit_time_tol_s
                for ck in (idx - 1, idx)
            )
            bkey = (
                "interior_ge_0.72"
                if pc >= region.cfg.interior_cov_threshold
                else ("boundary_0.25_0.72" if pc >= 0.25 else "outside_lt_0.25")
            )
            bin_hits[bkey].append(1 if has_det else 0)

    gt_verdicts, _ = evaluate_topological_lifecycle_and_pruning(gt_candidates, region)
    gt_midair_both = sum(1 for v in gt_verdicts if (not v.birth_valid) and (not v.death_valid))
    gt_kept = sum(1 for v in gt_verdicts if v.keep_track)

    return {
        "gt_tracks_evaluated": len(gt_verdicts),
        "gt_tracks_kept_by_topological_rule": int(gt_kept),
        "gt_tracks_with_both_ends_midair_anomaly": int(gt_midair_both),
        "gt_birth_modes": dict(pd.Series([v.birth_mode for v in gt_verdicts]).value_counts().items()) if gt_verdicts else {},
        "gt_death_modes": dict(pd.Series([v.death_mode for v in gt_verdicts]).value_counts().items()) if gt_verdicts else {},
        "recall_by_p_cov_bin": {
            k: {
                "n_gt_epochs": len(v),
                "empirical_sensor_activity_rate": round(float(np.mean(v)), 4) if v else None,
            }
            for k, v in bin_hits.items()
        },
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
    max_annotated_tracks: int = 18,
) -> None:
    """Fast LineCollection-batched 2-panel diagnostic figure (sub-second even for 2,500+ tracks)."""
    t_eval = float(slice_time_s) if slice_time_s is not None else 0.5 * (region.ep_start_s + region.ep_end_s)

    all_ne = []
    for env in region.envelopes.values():
        r_cap = min(env.r_global_q96_m, 3500.0)
        all_ne.append(env.sensor_neu[:2] + np.array([r_cap, r_cap]))
        all_ne.append(env.sensor_neu[:2] - np.array([r_cap, r_cap]))
    for tr in tracks:
        all_ne.append(tr.states_6d[:, :2])
    if all_ne:
        stacked = np.vstack([a.reshape(-1, 2) for a in all_ne])
        e_min, e_max = float(np.clip(np.min(stacked[:, 1]) - 150.0, -6000.0, 6000.0)), float(np.clip(np.max(stacked[:, 1]) + 150.0, -6000.0, 6000.0))
        n_min, n_max = float(np.clip(np.min(stacked[:, 0]) - 150.0, -6000.0, 6000.0)), float(np.clip(np.max(stacked[:, 0]) + 150.0, -6000.0, 6000.0))
    else:
        e_min, e_max, n_min, n_max = -2000.0, 2000.0, -2000.0, 2000.0

    grid_e = np.linspace(e_min, e_max, 85)
    grid_n = np.linspace(n_min, n_max, 85)
    EE, NN = np.meshgrid(grid_e, grid_n)
    PC = region.query_p_cov_grid_2d(NN, EE, slice_agl_m=slice_agl_m, t_rel_s=t_eval)

    fig, (ax_map, ax_alt) = plt.subplots(1, 2, figsize=(15.6, 6.6))

    cf = ax_map.contourf(EE, NN, PC, levels=np.linspace(0.0, 1.0, 11), cmap="Blues", alpha=0.45)
    if float(np.min(PC)) < region.cfg.interior_cov_threshold < float(np.max(PC)):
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
        ax_map.scatter(env.sensor_neu[1], env.sensor_neu[0], marker="^", s=85, color="#111111", zorder=6)
        ax_map.annotate(
            env.sensor_key,
            (env.sensor_neu[1], env.sensor_neu[0]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
        )

    v_by_uid = {v.track_uuid: v for v in verdicts}
    kept_map_segs, kept_alt_segs = [], []
    split_map_segs, split_alt_segs = [], []
    pruned_map_segs, pruned_alt_segs = [], []
    pruned_end_ne, pruned_end_ta = [], []
    to_ne, to_ta, to_ext_segs = [], [], []
    ld_ne, ld_ta, ld_ext_segs = [], [], []
    sp_ne, sp_ta = [], []
    agl_by_uid: Dict[str, np.ndarray] = {}

    for tr in tracks:
        v = v_by_uid[tr.track_uuid]
        e_tr = tr.states_6d[:, 1]
        n_tr = tr.states_6d[:, 0]
        agl_tr = region.ground.agl_batch(tr.states_6d[:, :3])
        agl_by_uid[tr.track_uuid] = agl_tr

        if len(e_tr) >= 2:
            seg_m = np.column_stack([e_tr, n_tr])
            seg_a = np.column_stack([tr.timestamps_s, agl_tr])
            if v.keep_track and v.split_link is not None:
                split_map_segs.append(seg_m)
                split_alt_segs.append(seg_a)
            elif v.keep_track:
                kept_map_segs.append(seg_m)
                kept_alt_segs.append(seg_a)
            else:
                pruned_map_segs.append(seg_m)
                pruned_alt_segs.append(seg_a)

        if v.keep_track and v.takeoff_event is not None:
            to = v.takeoff_event
            to_ne.append([float(to.pos_neu_m[1]), float(to.pos_neu_m[0])])
            to_ta.append([float(to.timestamp_s), 0.0])
            to_ext_segs.append(np.array([[to.timestamp_s, 0.0], [float(tr.timestamps_s[0]), float(agl_tr[0])]]))
        if v.keep_track and v.landing_event is not None:
            ld = v.landing_event
            ld_ne.append([float(ld.pos_neu_m[1]), float(ld.pos_neu_m[0])])
            ld_ta.append([float(ld.timestamp_s), 0.0])
            ld_ext_segs.append(np.array([[float(tr.timestamps_s[-1]), float(agl_tr[-1])], [ld.timestamp_s, 0.0]]))
        if v.split_link is not None:
            sp_ne.append([float(e_tr[0]), float(n_tr[0])])
            sp_ta.append([float(tr.timestamps_s[0]), float(agl_tr[0])])
        if not v.keep_track:
            pruned_end_ne.append([float(e_tr[0]), float(n_tr[0])])
            pruned_end_ne.append([float(e_tr[-1]), float(n_tr[-1])])
            pruned_end_ta.append([float(tr.timestamps_s[0]), float(agl_tr[0])])
            pruned_end_ta.append([float(tr.timestamps_s[-1]), float(agl_tr[-1])])

    if pruned_map_segs:
        alpha_p = 0.28 if len(pruned_map_segs) > 40 else 0.75
        ax_map.add_collection(LineCollection(pruned_map_segs, colors="#c0392b", linewidths=1.1, linestyles="--", alpha=alpha_p, zorder=3, label=f"Pruned anomalies ({len(pruned_map_segs)})"))
        ax_alt.add_collection(LineCollection(pruned_alt_segs, colors="#c0392b", linewidths=1.1, linestyles="--", alpha=alpha_p, zorder=3, label=f"Pruned anomalies ({len(pruned_alt_segs)})"))
    if kept_map_segs:
        alpha_k = 0.55 if len(kept_map_segs) > 50 else 0.90
        ax_map.add_collection(LineCollection(kept_map_segs, colors="#1e8449", linewidths=1.8, alpha=alpha_k, zorder=4, label=f"Kept valid tracks ({len(kept_map_segs)})"))
        ax_alt.add_collection(LineCollection(kept_alt_segs, colors="#1e8449", linewidths=1.8, alpha=alpha_k, zorder=4, label=f"Kept valid tracks ({len(kept_alt_segs)})"))
    if split_map_segs:
        ax_map.add_collection(LineCollection(split_map_segs, colors="#8e44ad", linewidths=2.1, zorder=5, label=f"Kept carrier-split ({len(split_map_segs)})"))
        ax_alt.add_collection(LineCollection(split_alt_segs, colors="#8e44ad", linewidths=2.1, zorder=5, label=f"Kept carrier-split ({len(split_alt_segs)})"))
    if to_ext_segs:
        ax_alt.add_collection(LineCollection(to_ext_segs, colors="#2ecc71", linewidths=1.4, linestyles=":", zorder=4))
    if ld_ext_segs:
        ax_alt.add_collection(LineCollection(ld_ext_segs, colors="#e67e22", linewidths=1.4, linestyles=":", zorder=4))

    if pruned_end_ne and len(pruned_end_ne) <= 400:
        p_ne = np.asarray(pruned_end_ne)
        p_ta = np.asarray(pruned_end_ta)
        ax_map.scatter(p_ne[:, 0], p_ne[:, 1], marker="x", s=28, color="#c0392b", alpha=0.55, zorder=5)
        ax_alt.scatter(p_ta[:, 0], p_ta[:, 1], marker="x", s=28, color="#c0392b", alpha=0.55, zorder=5)
    if to_ne:
        arr = np.asarray(to_ne); arr_t = np.asarray(to_ta)
        ax_map.scatter(arr[:, 0], arr[:, 1], marker="P", s=85, color="#2ecc71", edgecolors="#111", zorder=7, label="Take-off point")
        ax_alt.scatter(arr_t[:, 0], arr_t[:, 1], marker="P", s=80, color="#2ecc71", edgecolors="#111", zorder=7, label="Take-off point")
    if ld_ne:
        arr = np.asarray(ld_ne); arr_t = np.asarray(ld_ta)
        ax_map.scatter(arr[:, 0], arr[:, 1], marker="X", s=85, color="#e67e22", edgecolors="#111", zorder=7, label="Landing point")
        ax_alt.scatter(arr_t[:, 0], arr_t[:, 1], marker="X", s=80, color="#e67e22", edgecolors="#111", zorder=7, label="Landing point")
    if sp_ne:
        arr = np.asarray(sp_ne); arr_t = np.asarray(sp_ta)
        ax_map.scatter(arr[:, 0], arr[:, 1], marker="*", s=135, color="#8e44ad", edgecolors="#111", zorder=8, label="In-air split point")
        ax_alt.scatter(arr_t[:, 0], arr_t[:, 1], marker="*", s=130, color="#8e44ad", edgecolors="#111", zorder=8, label="In-air split point")

    # Annotate only top-K priority tracks so text layout stays readable and instant
    ranked_tracks = sorted(
        tracks,
        key=lambda t: (
            v_by_uid[t.track_uuid].split_link is not None,
            v_by_uid[t.track_uuid].keep_track,
            t.duration_s,
        ),
        reverse=True,
    )[:max_annotated_tracks]

    placed_b_anchors: List[Tuple[float, float, int]] = []
    for tr in ranked_tracks:
        v = v_by_uid[tr.track_uuid]
        col = "#8e44ad" if (v.keep_track and v.split_link is not None) else ("#1e8449" if v.keep_track else "#c0392b")
        short_tag = tr.track_uuid.split("-")[0][:6] if "-" in tr.track_uuid else tr.track_uuid.split("_")[0]
        mid_k = len(tr.timestamps_s) // 2
        agl_tr = agl_by_uid[tr.track_uuid]
        ax_map.annotate(
            short_tag,
            (float(tr.states_6d[mid_k, 1]), float(tr.states_6d[mid_k, 0])),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
            color=col,
            fontweight="bold",
        )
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
            fontsize=6.6,
            color=col,
            fontweight="bold",
        )

    for st in sites[:20]:
        circle = plt.Circle(
            (float(st["center_e_m"]), float(st["center_n_m"])),
            region.cfg.pad_cluster_radius_m,
            fill=False,
            ec="#d35400",
            ls=":",
            lw=1.4,
        )
        ax_map.add_patch(circle)
        ax_map.annotate(
            f"{st['site_id']} (TO={st['takeoff_count']}, LDG={st['landing_count']})",
            (float(st["center_e_m"]), float(st["center_n_m"])),
            xytext=(5, 6),
            textcoords="offset points",
            fontsize=7.2,
            fontweight="bold",
            color="#a04000",
        )

    ax_map.set_xlim(e_min, e_max)
    ax_map.set_ylim(n_min, n_max)
    ax_map.set_xlabel("East (m)")
    ax_map.set_ylabel("North (m)")
    ax_map.set_title("A. Spatial Detectable Proxy $P_{\\mathrm{cov}}$, Lifecycle Endpoints & Pads")
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.grid(alpha=0.28)
    ax_map.legend(fontsize=7.5, loc="lower right")

    ax_alt.set_xlim(region.ep_start_s - 15.0, region.ep_end_s + 15.0)
    ax_alt.axhline(0.0, color="#5d4037", lw=1.6, label="Ground surface (0 m AGL)")
    ax_alt.axhspan(0.0, region.cfg.direct_surface_agl_m, color="#a5d6a7", alpha=0.22, label=f"Direct surface (<={region.cfg.direct_surface_agl_m:.0f}m)")
    used_turn_lbls: Set[str] = set()
    for env in region.envelopes.values():
        for t_on, _ in env.active_intervals_s:
            if t_on > region.ep_start_s + region.cfg.episode_boundary_tol_s:
                lbl = f"{env.sensor_key} turn-on ({t_on:.0f}s)"
                ax_alt.axvline(t_on, color="#2980b9", ls=":", lw=1.3, label=None if lbl in used_turn_lbls else lbl)
                used_turn_lbls.add(lbl)

    ax_alt.set_xlabel("Episode Time (s)")
    ax_alt.set_ylabel("Height Above Ground Level — AGL (m)")
    ax_alt.set_title("B. Altitude-Time Lifecycle, Surface Extrapolations & Mid-Air Pruning")
    ax_alt.grid(alpha=0.3)
    ax_alt.legend(fontsize=7.5, loc="upper right")

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def verdicts_to_dataframe(verdicts: Sequence[TrackLifecycleVerdict]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for v in verdicts:
        to, ld, sp = v.takeoff_event, v.landing_event, v.split_link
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


def _auto_find_model_params(explicit_path: Optional[str]) -> Optional[Path]:
    if explicit_path:
        p = Path(explicit_path)
        return p if p.is_file() else None
    search_roots = [Path.cwd(), _ROOT, _ROOT.parent]
    rel_candidates = [
        "trained_model_params.json",
        "output_both/trained_model_params.json",
        "output_pre/trained_model_params.json",
        "output/trained_model_params.json",
    ]
    for base in search_roots:
        for rel in rel_candidates:
            cand = base / rel
            if cand.is_file():
                return cand
    return None


def _load_cal_map_for_scenario(raw_artifact_json: Optional[Mapping[str, Any]], scenario_id: int) -> Dict[str, Any]:
    if not raw_artifact_json:
        return {}
    g_cal = raw_artifact_json.get("global_cal_params") or raw_artifact_json.get("cal_params") or {}
    ps_cal = raw_artifact_json.get("per_scenario_cal_params") or {}
    return resolve_episode_cal_params(g_cal, ps_cal, scenario_id=scenario_id)


def _load_candidates_from_csv(
    csv_path: Path,
    frame: Any,
    t0_ns: int,
    friendly_serials: Set[str],
    min_uas_conf: float,
) -> List[TrackCandidate]:
    """Reconstruct TrackCandidates directly from run_pipeline.py's exported .candidates.csv / .csv."""
    df = pd.read_csv(csv_path)
    if df.empty or "track_id" not in df.columns:
        return []

    if "timestamp_ns" in df.columns:
        ts_ns_all = df["timestamp_ns"].to_numpy(dtype=np.int64)
    elif "unix_timestamp" in df.columns:
        ts_ns_all = np.round(df["unix_timestamp"].to_numpy(dtype=np.float64) * 1e6).astype(np.int64)
    else:
        ts_ns_all = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ns").astype("int64").to_numpy()
    df = df.assign(_ts_ns=ts_ns_all)

    cands: List[TrackCandidate] = []
    for uid, grp in df.groupby("track_id", sort=False):
        g = grp.sort_values("_ts_ns").drop_duplicates(subset=["_ts_ns"], keep="last")
        if len(g) < 2:
            continue
        uas_c = float(g["uas_confidence"].iloc[-1]) if "uas_confidence" in g.columns else float(g["classification_confidence"].iloc[-1])
        if uas_c < min_uas_conf:
            continue

        ts_s = (g["_ts_ns"].to_numpy(dtype=np.int64) - t0_ns) * 1e-9
        if all(c in g.columns for c in ("n_m", "e_m", "u_m")):
            pos = g[["n_m", "e_m", "u_m"]].to_numpy(dtype=np.float64)
        else:
            lla = g[["latitude", "longitude", "altitude_m"]].to_numpy(dtype=np.float64)
            pos = np.asarray(frame.lla_to_neu(lla[:, 0], lla[:, 1], lla[:, 2]), dtype=np.float64).reshape(-1, 3)

        if all(c in g.columns for c in ("vn_mps", "ve_mps", "vu_mps")):
            vel = g[["vn_mps", "ve_mps", "vu_mps"]].to_numpy(dtype=np.float64)
        else:
            vel = np.zeros_like(pos)
            dt = np.diff(ts_s)
            valid_dt = np.maximum(dt, 1e-2)[:, None]
            seg_v = np.diff(pos, axis=0) / valid_dt
            vel[0] = seg_v[0]
            vel[-1] = seg_v[-1]
            if len(pos) > 2:
                vel[1:-1] = 0.5 * (seg_v[:-1] + seg_v[1:])

        covs_6d = np.tile(np.diag([25.0, 25.0, 36.0, 4.0, 4.0, 4.0]), (len(ts_s), 1, 1))
        if all(c in g.columns for c in ("C_nn", "C_ee", "C_uu")):
            covs_6d[:, 0, 0] = np.maximum(g["C_nn"].to_numpy(dtype=np.float64), 1.0)
            covs_6d[:, 1, 1] = np.maximum(g["C_ee"].to_numpy(dtype=np.float64), 1.0)
            covs_6d[:, 2, 2] = np.maximum(g["C_uu"].to_numpy(dtype=np.float64), 1.0)

        sn = str(g["serial_number"].iloc[-1]) if "serial_number" in g.columns else "Unknown"
        cls_name = str(g["classification"].iloc[-1]) if "classification" in g.columns else "Unknown"
        id_name = str(g["identity"].iloc[-1]) if "identity" in g.columns else "Unknown"
        is_coop = (sn.strip().upper() in friendly_serials) or (id_name.strip() == "Friendly" and sn.strip().lower() not in ("", "unknown", "not applicable", "nan"))

        cands.append(
            TrackCandidate(
                track_uuid=str(uid),
                timestamps_s=ts_s,
                states_6d=np.hstack([pos, vel]),
                covs_6d=covs_6d,
                hit_count=len(ts_s),
                is_cooperative=is_coop,
                has_friendly_serial=(sn.strip().upper() in friendly_serials),
                uas_confidence=uas_c,
                classification=cls_name,
                serial_number=sn,
            )
        )
    return cands


def _run_on_campaign_dataset(
    input_path: str,
    out_dir: Path,
    cfg: LifecycleConfig,
    *,
    model_params_path: Optional[str] = None,
    candidates_dir: Optional[str] = None,
    episodes_filter: Optional[Set[str]] = None,
    min_uas_conf: float = 0.0,
    skip_calibration: bool = False,
) -> None:
    if not _PIPELINE_OK:
        raise RuntimeError("Project Meridian stage1/stage2/stage3 packages are required for --input dataset audit.")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_global_start = time.perf_counter()

    descs = discover_episodes(input_path, allow_single_episode_fallback=True)
    labeled = [d for d in descs if d.has_ground_truth]
    target_descs = labeled if labeled else descs
    if episodes_filter:
        target_descs = [d for d in target_descs if d.episode_id in episodes_filter]
        if not target_descs:
            raise ValueError(f"No episodes matched --episodes={sorted(episodes_filter)}")

    pre_cfg = PreprocessConfig(enable_domain_gate=True, enable_utility_pruning=True)
    trk_cfg = TrackerConfig(smoothing_mode="none")

    resolved_mp = _auto_find_model_params(model_params_path)
    raw_art_json: Optional[Dict[str, Any]] = None
    if resolved_mp is not None:
        print(f"[Cal] Loaded existing calibration parameters from {resolved_mp} (0.0s, skipped re-training!)", flush=True)
        raw_art_json = json.loads(resolved_mp.read_text(encoding="utf-8"))

    cand_root = Path(candidates_dir) if candidates_dir else None
    summary_rows: List[Dict[str, Any]] = []

    with ExitStack() as stack:
        shared_zf = (
            stack.enter_context(zipfile.ZipFile(target_descs[0].root_path, "r"))
            if (target_descs and target_descs[0].is_zip)
            else None
        )

        # Lightweight NLLS-only calibration fallback (NO Stage 3 / Stage 3.5 threshold-sweep pass!)
        learned_per_scen: Dict[int, Dict[str, Any]] = {}
        learned_global: Dict[str, Any] = {}
        if raw_art_json is None and (not skip_calibration) and labeled and cand_root is None:
            t_cal0 = time.perf_counter()
            split = split_labeled_episodes(labeled, val_ratio=0.25 if len(labeled) >= 4 else 0.0)
            print(f"[Cal] No trained_model_params.json found; fitting fast NLLS sensor calibration on {[d.episode_id for d in split.train_descriptors]} ...", flush=True)
            per_ep_cals = []
            by_scen_cals: Dict[int, List[Dict[str, Any]]] = {}
            for td in split.train_descriptors:
                ep_tr = ingest_episode(td, mode="train", _open_zf=shared_zf) if shared_zf is not None else ingest_episode(td, mode="train")
                san_tr, _ = sanitize_and_harmonize(ep_tr.measurements, ep_tr.frame, cfg=pre_cfg)
                c_dict = calibrate_sensors_against_gt(san_tr, ep_tr.non_empty_gt_tracks, ep_tr.frame)
                per_ep_cals.append(c_dict)
                by_scen_cals.setdefault(td.scenario_id, []).append(c_dict)
            learned_global = pool_calibration_dicts(per_ep_cals)
            learned_per_scen = {sid: pool_calibration_dicts(c_list) for sid, c_list in by_scen_cals.items()}
            print(f"[Cal] Finished fast NLLS calibration in {time.perf_counter() - t_cal0:.1f}s", flush=True)

        for ep_idx, desc in enumerate(target_descs, 1):
            t_ep0 = time.perf_counter()
            print(f"\n[{ep_idx}/{len(target_descs)}] Auditing {desc.episode_id} ...", flush=True)

            ep = (
                ingest_episode(desc, mode="train" if desc.has_ground_truth else "test", _open_zf=shared_zf)
                if shared_zf is not None
                else ingest_episode(desc, mode="train" if desc.has_ground_truth else "test")
            )
            t_ing = time.perf_counter()

            if raw_art_json is not None:
                cal = _load_cal_map_for_scenario(raw_art_json, ep.scenario_id)
            elif learned_global or learned_per_scen:
                cal = resolve_episode_cal_params(learned_global, learned_per_scen, scenario_id=ep.scenario_id)
            else:
                cal = {}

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
            t_s2 = time.perf_counter()
            if not meas:
                print(f"  [Skip] No post-Stage-2 measurements in {ep.episode_id}", flush=True)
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
            t_cov = time.perf_counter()
            print(
                f"  Stage 1+2: {len(meas):,} kept meas ({t_s2 - t_ep0:.1f}s) | "
                f"Fitted {len(region.envelopes)} physical sensor envelopes ({t_cov - t_s2:.2f}s)",
                flush=True,
            )

            # Fast path: load pre-computed tracks from --candidates-dir if available
            cand_csv: Optional[Path] = None
            if cand_root is not None:
                for pat in (
                    f"{ep.episode_id}.candidates.csv",
                    f"{ep.episode_id}_both.candidates.csv",
                    f"{ep.episode_id}_pre.candidates.csv",
                    f"{ep.episode_id}.csv",
                ):
                    p_try = cand_root / pat
                    if p_try.is_file():
                        cand_csv = p_try
                        break

            cands: List[TrackCandidate] = []
            if cand_csv is not None:
                cands = _load_candidates_from_csv(cand_csv, ep.frame, t0_ns, friendly_serials, min_uas_conf)
                t_trk = time.perf_counter()
                print(f"  Loaded {len(cands)} tracks from {cand_csv.name} ({t_trk - t_cov:.2f}s)", flush=True)
            else:
                trk = MultiTargetTracker(cfg=trk_cfg, cal_params=cal, friendly_priors=ep.friend_priors)
                scans = group_measurements_into_scans(meas, scan_window_ns=trk_cfg.scan_window_ns)
                n_scans = len(scans)
                step_log = max(1, n_scans // 5)
                for s_idx, (_, batch) in enumerate(scans, 1):
                    trk.process_scan(batch)
                    if s_idx % step_log == 0 or s_idx == n_scans:
                        print(
                            f"    Stage 3 scan {s_idx:,}/{n_scans:,} ({100.0 * s_idx / max(n_scans, 1):.0f}%) "
                            f"| active_tracks={len(trk.tracks)} | elapsed={time.perf_counter() - t_cov:.1f}s",
                            flush=True,
                        )
                raw_frags = trk.finish()
                for f in raw_frags:
                    if not bool(getattr(f, "confirmed", True)):
                        continue
                    u_conf = float(getattr(f, "uas_confidence", 0.85))
                    if u_conf < min_uas_conf:
                        continue
                    ts_f = (np.asarray(f.timestamps_ns, dtype=np.int64) - t0_ns) * 1e-9
                    if ts_f.size < 2:
                        continue
                    st_f = np.asarray(f.states_7d, dtype=np.float64)[:, :6]
                    cv_f = np.asarray(f.covs_7d, dtype=np.float64)[:, :6, :6]
                    attrs = getattr(f, "attrs", None)
                    sn = str(getattr(attrs, "serial_number", "Unknown")) if attrs is not None else "Unknown"
                    n_hits = sum(
                        1 for m in (getattr(f, "measurements", []) or [])
                        if "is_frozen_hold" not in getattr(m, "preprocess_flags", ())
                    )
                    cands.append(
                        TrackCandidate(
                            track_uuid=str(f.track_uuid),
                            timestamps_s=ts_f,
                            states_6d=st_f,
                            covs_6d=cv_f,
                            hit_count=max(n_hits, len(ts_f)),
                            is_cooperative=bool(getattr(f, "is_cooperative", False)),
                            has_friendly_serial=(sn.strip().upper() in friendly_serials),
                            uas_confidence=u_conf,
                            sensor_keys=set(getattr(f, "sensor_keys", ()) or ()),
                            classification=str(getattr(attrs, "classification", "Unknown")) if attrs is not None else "Unknown",
                            serial_number=sn,
                        )
                    )
                t_trk = time.perf_counter()

            verdicts, sites = evaluate_topological_lifecycle_and_pruning(cands, region, frame=ep.frame)
            v_df = verdicts_to_dataframe(verdicts)
            v_df.to_csv(out_dir / f"{ep.episode_id}.lifecycle_events.csv", index=False)
            (out_dir / f"{ep.episode_id}.sites.json").write_text(json.dumps(sites, indent=2), encoding="utf-8")

            gt_val = validate_coverage_proxy_against_gt(ep.non_empty_gt_tracks, det_rows, region) if ep.non_empty_gt_tracks else {}
            (out_dir / f"{ep.episode_id}.coverage_validation.json").write_text(json.dumps(gt_val, indent=2), encoding="utf-8")
            t_eval = time.perf_counter()

            plot_lifecycle_and_coverage_overview(
                region,
                cands,
                verdicts,
                sites,
                out_dir / f"{ep.episode_id}.lifecycle_overview.png",
                f"{ep.display_name} — Detectable Proxy, Splits, Take-Off/Landing & Topological Pruning",
            )
            t_plt = time.perf_counter()

            n_kept = sum(1 for v in verdicts if v.keep_track)
            n_to = sum(1 for v in verdicts if v.keep_track and v.takeoff_event is not None)
            n_ld = sum(1 for v in verdicts if v.keep_track and v.landing_event is not None)
            n_sp = sum(1 for v in verdicts if v.keep_track and v.split_link is not None)
            print(
                f"  Lifecycle ({t_eval - t_trk:.2f}s) + Plot ({t_plt - t_eval:.2f}s): "
                f"in={len(verdicts)} -> kept={n_kept}, pruned={len(verdicts) - n_kept} | "
                f"TO={n_to}, LDG={n_ld}, splits={n_sp}, pads={len(sites)} | "
                f"GT_midair_false_anom={gt_val.get('gt_tracks_with_both_ends_midair_anomaly', 0)}/{gt_val.get('gt_tracks_evaluated', 0)}",
                flush=True,
            )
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
                "wall_time_s": round(t_plt - t_ep0, 2),
            })

    if summary_rows:
        sum_df = pd.DataFrame(summary_rows)
        sum_df.to_csv(out_dir / "lifecycle_campaign_summary.csv", index=False)
        print(f"\n=== Topological Lifecycle & Coverage Audit Summary (total={time.perf_counter() - t_global_start:.1f}s) ===", flush=True)
        print(sum_df.to_string(index=False), flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Fast audit of detectable space-time coverage proxy, carrier air-splits, take-off/landing sites, and topological pruning."
    )
    parser.add_argument("--input", default="Testing datasets", help="Campaign folder or .zip archive")
    parser.add_argument("--out-dir", default="lifecycle_audit", help="Output directory for CSV/JSON/PNG reports")
    parser.add_argument("--model-params", default=None, help="Optional path to trained_model_params.json (auto-detected if omitted)")
    parser.add_argument("--candidates-dir", default="output_pre", help="Optional run_pipeline output dir with <episode>.candidates.csv to skip Stage 3 tracking")
    parser.add_argument("--episodes", default=None, help="Optional comma-separated episode IDs (e.g. scenario_3_iteration_1,scenario_3_iteration_2)")
    parser.add_argument("--min-uas-conf", type=float, default=0.0, help="Minimum uas_confidence filter on tracks (e.g. 0.85)")
    parser.add_argument("--skip-calibration", action="store_true", default=False, help="Skip sensor calibration when no trained_model_params.json exists")
    args = parser.parse_args(argv)

    ep_filter = {e.strip() for e in args.episodes.split(",") if e.strip()} if args.episodes else None
    _run_on_campaign_dataset(
        args.input,
        Path(args.out_dir),
        LifecycleConfig(),
        model_params_path=args.model_params,
        candidates_dir=args.candidates_dir,
        episodes_filter=ep_filter,
        min_uas_conf=float(args.min_uas_conf),
        skip_calibration=bool(args.skip_calibration),
    )


if __name__ == "__main__":
    main()
