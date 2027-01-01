#!/usr/bin/env python3
"""
Project Meridian v3.2 — Fast Detectable Space-Time Coverage Proxy, Air-Split Detection,
Take-Off / Landing Point Acquisition, and Topological Stage 3.5 Track Pruning Explorer.

Key capabilities & v3.2 fixes:
  - Strict static-type & PyCharm inspection hygiene (`_unpack_detection_row` avoids heterogeneous
    tuple-union key/set warnings; `TYPE_CHECKING` + `_CAL_PARAM_CLS: Optional[type]` avoids `Any`
    in `isinstance` checks; `calibrate_sensors_against_gt` 2-tuple unpacking).
  - Auto-loads `trained_model_params.json` and prefers post-Stage-3.5 `output_both` tracks (or runs
    Stage 3 + Stage 3.5 `postprocess_tracks` in-process when `--fresh-stage3` is passed), enriching
    CSV-loaded tracks with localized `sensor_keys` and `has_3d_alt_hit` via a 4D `cKDTree`.
  - Valley-aware `GroundSurfaceModel`, stationary pad-dwell liftoff/touchdown trimming, closed-loop
    round-trip `max_excursion_m`, and mast-elevation-safe `is_surface_bound` checks so true low-AGL
    and pad-dwelling UAV sorties are preserved while flat road/surface clutter is pruned.
  - Carrier-qualified `AIR_SPLIT` / `AIR_MERGE` detection with covariance capping and progressive
    divergence checks, plus primary-sensor radial-flux checks on `COVERAGE_ENTRY` / `COVERAGE_EXIT`.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import dataclasses
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, TYPE_CHECKING, Tuple, Union, cast
import zipfile

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

if TYPE_CHECKING:
    from stage1.calibrate import SensorCalibrationParams
    from stage1.geo import LocalNEUFrame
    from stage1.models import (
        CanonicalMeasurement,
        FriendlyUASPriors,
        GroundTruthTrack,
        IngestedEpisode,
        IngestionMode,
    )
    from stage3.postprocess import TrackFragment

_CAL_PARAM_CLS: Optional[type] = None

try:
    from stage1.calibrate import (
        SensorCalibrationParams as _RuntimeSensorCalParams,
        apply_calibration_to_measurements,
        calibrate_sensors_against_gt,
        pool_calibration_dicts,
    )
    from stage1.ingest import (
        discover_episodes,
        ingest_episode,
        load_friend_drone_priors,
        split_labeled_episodes,
    )
    from stage2.preprocess import (
        PreprocessConfig,
        normalize_friendly_serial,
        prune_low_utility_outliers,
        sanitize_and_harmonize,
        score_and_mask_clutter,
    )
    from stage3.postprocess import (
        PostprocessConfig,
        postprocess_tracks,
    )
    from stage3.tracker import (
        MultiTargetTracker,
        TrackerConfig,
        group_measurements_into_scans,
        resolve_episode_cal_params,
    )
    _CAL_PARAM_CLS = _RuntimeSensorCalParams
    _PIPELINE_OK = True
except Exception:
    _PIPELINE_OK = False


_PHYSICAL_SKIN_MODALITIES = ("RADAR", "CAMERA", "EO", "IR", "OPTICAL", "ACOUSTIC", "LIDAR")
_PROTOCOL_ONLY_MODALITY_PREFIXES = ("CYBER", "PASSIVE-RF", "PASSIVE_RF", "UTM")
_PROTOCOL_ONLY_SENSOR_IDS = frozenset({
    "CEQX", "STUG", "VKYY", "QTVS", "ILYS", "MMJJ", "ORFH", "SMFS", "IKJX", "OEPS", "GTYT", "LJJX",
})
_UNSET_SERIAL_TOKENS = frozenset({
    "", "unknown", "not applicable", "n/a", "na", "none", "null", "nan", "-",
})

DetectionRow = Union[
    Tuple[str, str, float, np.ndarray, np.ndarray],
    Tuple[str, str, float, np.ndarray, np.ndarray, bool],
]


def _unpack_detection_row(
    row: Sequence[Any],
) -> Tuple[str, str, float, np.ndarray, np.ndarray, bool]:
    """Unpack a 5-element or 6-element detection tuple with concrete static types."""
    skey = str(row[0])
    mod = str(row[1])
    t_s = float(row[2])
    s_arr = np.asarray(row[3], dtype=np.float64).ravel()[:3]
    p_arr = np.asarray(row[4], dtype=np.float64).ravel()[:3]
    has_3d = bool(row[5]) if len(row) >= 6 else True
    return skey, mod, t_s, s_arr, p_arr, has_3d


def _clean_serial(raw_val: Any) -> str:
    """Type-safe serial normalizer tolerant of both `str` and `Optional[str]` upstream helpers."""
    if raw_val is None or isinstance(raw_val, bool):
        return ""
    norm_val: Optional[str]
    if _PIPELINE_OK:
        norm_val = normalize_friendly_serial(raw_val)
    else:
        norm_val = str(raw_val)
    s = (norm_val or "").strip().strip("'\"").strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    if len(s) < 4 or s.lower() in _UNSET_SERIAL_TOKENS:
        return ""
    return s.upper()


def _estimate_smooth_velocities(
    ts_s: np.ndarray,
    pos: np.ndarray,
    *,
    half_window_s: float = 1.5,
) -> np.ndarray:
    """
    Estimate 3D velocities via local linear regression over `[t_k - W, t_k + W]` (avoiding
    division by zero on negative relative timestamps and damping 10-50 ms asynchronous sensor jitter).
    """
    t_arr = np.asarray(ts_s, dtype=np.float64).ravel()
    p_arr = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    n = t_arr.size
    vel = np.zeros_like(p_arr)
    if n < 2:
        return vel

    for k in range(n):
        tk = float(t_arr[k])
        lo = int(np.searchsorted(t_arr, tk - half_window_s, side="left"))
        hi = int(np.searchsorted(t_arr, tk + half_window_s, side="right"))
        if hi - lo < 3:
            lo = max(0, k - 2)
            hi = min(n, k + 3)
        tw = t_arr[lo:hi]
        pw = p_arr[lo:hi]
        dt_span = float(tw[-1] - tw[0]) if tw.size >= 2 else 0.0
        if dt_span >= 0.25 and tw.size >= 2:
            tc = tw - float(np.mean(tw))
            denom = float(np.dot(tc, tc))
            if denom > 1e-9:
                vel[k] = (tc @ (pw - np.mean(pw, axis=0))) / denom
                continue
        k0 = max(0, k - 1)
        k1 = min(n - 1, k + 1)
        dt_pair = max(float(t_arr[k1] - t_arr[k0]), 0.1)
        vel[k] = (p_arr[k1] - p_arr[k0]) / dt_pair
    return vel


def _estimate_endpoint_vertical_rate(
    ts_s: np.ndarray,
    u_m: np.ndarray,
    state_vu_mps: float,
    *,
    at_start: bool,
    min_window_s: float = 1.0,
    max_window_s: float = 6.0,
) -> float:
    """Fit robust vertical rate vu (m/s) across the initial or final `[1.0 s, 6.0 s]` active flight segment."""
    n = ts_s.size
    if n < 2:
        return float(state_vu_mps)

    if at_start:
        t_ref = float(ts_s[0])
        hi = int(np.searchsorted(ts_s, t_ref + max_window_s, side="right"))
        hi = max(hi, min(n, 4))
        tw = ts_s[:hi]
        uw = u_m[:hi]
    else:
        t_ref = float(ts_s[-1])
        lo = int(np.searchsorted(ts_s, t_ref - max_window_s, side="left"))
        lo = min(lo, max(0, n - 4))
        tw = ts_s[lo:]
        uw = u_m[lo:]

    span = float(tw[-1] - tw[0]) if tw.size >= 2 else 0.0
    if span >= min_window_s and tw.size >= 2:
        tc = tw - float(np.mean(tw))
        denom = float(np.dot(tc, tc))
        if denom > 1e-9:
            vu_reg = float(np.dot(tc, uw - float(np.mean(uw))) / denom)
            if abs(float(state_vu_mps)) > 1e-3 and np.isfinite(state_vu_mps):
                if vu_reg * float(state_vu_mps) >= 0.0:
                    return 0.65 * vu_reg + 0.35 * float(state_vu_mps)
            return vu_reg
    if span > 0.2:
        return float((uw[-1] - uw[0]) / span)
    return float(state_vu_mps)


def _find_liftoff_index(ts_s: np.ndarray, pos_neu: np.ndarray) -> int:
    """Skip initial stationary pad dwell (<= 25 m horiz & <= 5 m vertical from start) to locate liftoff."""
    p0 = pos_neu[0]
    k_lift = 0
    for k in range(1, pos_neu.shape[0]):
        dh = float(math.hypot(float(pos_neu[k, 0] - p0[0]), float(pos_neu[k, 1] - p0[1])))
        du = abs(float(pos_neu[k, 2] - p0[2]))
        if dh <= 25.0 and du <= 5.0:
            k_lift = k
        else:
            break
    return min(k_lift, max(0, len(ts_s) - 2))


def _find_touchdown_index(ts_s: np.ndarray, pos_neu: np.ndarray) -> int:
    """Skip final stationary pad dwell (<= 25 m horiz & <= 5 m vertical from end) to locate touchdown."""
    p1 = pos_neu[-1]
    k_td = pos_neu.shape[0] - 1
    for k in range(pos_neu.shape[0] - 2, -1, -1):
        dh = float(math.hypot(float(pos_neu[k, 0] - p1[0]), float(pos_neu[k, 1] - p1[1])))
        du = abs(float(pos_neu[k, 2] - p1[2]))
        if dh <= 25.0 and du <= 5.0:
            k_td = k
        else:
            break
    return max(k_td, min(1, len(ts_s) - 1))


@dataclass
class LifecycleConfig:
    n_az_bins: int = 24
    omnidirectional_min_occupied_frac: float = 0.62
    range_high_quantile: float = 0.95
    range_low_quantile: float = 0.02
    el_low_quantile: float = 0.03
    el_high_quantile: float = 0.98
    min_dets_for_polar_sensor: int = 25
    sensor_gap_bridge_min_s: float = 35.0
    edge_range_band_frac: float = 0.08
    edge_range_band_min_m: float = 90.0
    edge_az_band_deg: float = 10.0
    interior_cov_threshold: float = 0.72
    boundary_cov_threshold: float = 0.25
    max_wrong_way_radial_speed_mps: float = 3.5

    episode_boundary_tol_s: float = 15.0
    sensor_turn_on_off_tol_s: float = 15.0

    # Take-off, landing & low-AGL surface clutter thresholds
    direct_surface_agl_m: float = 35.0
    max_surface_sigma_u_bonus_m: float = 4.0
    extrap_max_agl_m: float = 85.0
    min_observed_vert_rate_mps: float = 0.25
    extrap_min_vert_rate_mps: float = 1.3
    extrap_max_dt_s: float = 16.0
    min_surface_event_duration_s: float = 6.0
    min_takeoff_climb_m: float = 14.0
    min_landing_descent_m: float = 14.0
    min_airborne_peak_agl_m: float = 24.0
    surface_clutter_p90_agl_m: float = 12.0
    surface_clutter_peak_agl_m: float = 18.0
    surface_clutter_max_alt_span_m: float = 11.0
    sigma_a_horiz_mps2: float = 2.5
    home_corroboration_radius_m: float = 120.0
    pad_cluster_radius_m: float = 60.0

    # Carrier air-split & air-merge thresholds
    split_backproj_max_s: float = 4.0
    split_max_dist_m: float = 55.0
    split_max_mahal_3d: float = 11.345
    split_max_axis_pos_std_m: float = 25.0
    split_resolution_sigma_m: float = 12.0
    split_max_delta_v_mps: float = 18.0
    split_min_parent_duration_s: float = 25.0
    split_min_parent_hits: int = 15
    split_min_parent_disp_m: float = 80.0
    split_min_parent_agl_m: float = 25.0
    split_min_parent_lead_s: float = 5.0
    split_min_parent_continue_s: float = 5.0
    split_min_child_duration_s: float = 6.0
    split_min_child_hits: int = 5
    split_min_post_divergence_m: float = 45.0
    split_min_divergence_growth_m: float = 20.0

    # Topological Stage 3.5 survival floors
    boundary_valid_min_duration_s: float = 4.0
    boundary_valid_min_hits: int = 4
    edge_skim_min_disp_m: float = 25.0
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
    has_3d_elevation: bool = True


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
        w = 1.0 / np.maximum(d_h, 35.0) ** 2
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
        w = 1.0 / np.maximum(d_h, 35.0) ** 2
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

    def query_coverage(
        self,
        pos_neu: np.ndarray,
        t_rel_s: float,
        vel_neu: Optional[np.ndarray] = None,
        *,
        has_3d_alt: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate multi-sensor union D(t) = Union_s C_s(t) and primary-sensor radial flux at (pos_neu, t_rel_s)."""
        agl = self.ground.agl_m(pos_neu)
        p_miss_prod = 1.0
        any_edge_hit = False
        any_strict_interior = False
        any_preexisting_interior = False
        any_continuing_interior = False
        cand_turn_on = False
        cand_turn_off = False
        n_active_covering = 0

        best_cs = -1.0
        best_on_outer_range_edge = False
        best_rad_v: Optional[float] = None

        v_arr = (
            np.asarray(vel_neu, dtype=np.float64).ravel()[:3]
            if vel_neu is not None
            else None
        )
        v_h_speed = float(math.hypot(v_arr[0], v_arr[1])) if (v_arr is not None and v_arr.size >= 2) else 0.0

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
            on_outer_range_edge = False
            if r3 <= max(env.r_min_m, r_lim - edge_band_m):
                c_r = 1.0
            elif r3 <= r_lim + 0.5 * edge_band_m:
                c_r = float(np.clip((r_lim + 0.5 * edge_band_m - r3) / (1.5 * edge_band_m), 0.0, 1.0))
                sensor_on_edge = True
                on_outer_range_edge = True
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
                best_on_outer_range_edge = on_outer_range_edge
                if on_outer_range_edge and v_arr is not None and rh > 10.0:
                    best_rad_v = float((dp[0] * v_arr[0] + dp[1] * v_arr[1]) / rh)
                else:
                    best_rad_v = None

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
        above_surface_layer = (not has_3d_alt) or (agl > self.cfg.direct_surface_agl_m)
        is_interior = (
            (any_strict_interior or p_cov >= self.cfg.interior_cov_threshold)
            and not near_spatial_boundary
            and above_surface_layer
            and not near_turn_on
            and not near_turn_off
        )

        # Apply directional radial-flux veto only on airborne outer-range-rim points (never on low-AGL surface points)
        rad_v = float(best_rad_v) if best_rad_v is not None else 0.0
        enforce_outer_flux = bool(
            best_on_outer_range_edge
            and best_rad_v is not None
            and above_surface_layer
            and p_cov >= self.cfg.boundary_cov_threshold
            and v_h_speed >= 3.0
        )
        can_enter = bool((not is_interior) and ((not enforce_outer_flux) or rad_v <= self.cfg.max_wrong_way_radial_speed_mps))
        can_exit = bool((not is_interior) and ((not enforce_outer_flux) or rad_v >= -self.cfg.max_wrong_way_radial_speed_mps))

        return {
            "p_cov": round(p_cov, 4),
            "agl_m": round(agl, 2),
            "is_interior": bool(is_interior),
            "near_spatial_boundary": near_spatial_boundary,
            "can_coverage_enter": can_enter,
            "can_coverage_exit": can_exit,
            "radial_vel_mps": round(rad_v, 2),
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
            if env.has_3d_elevation:
                c_el = np.where(
                    (el < env.el_min_rad - el_margin_rad) | (el > env.el_max_rad + math.radians(4.0)),
                    0.15,
                    np.where(
                        (el < env.el_min_rad + el_margin_rad) | (el > env.el_max_rad - math.radians(3.0)),
                        0.65,
                        1.0,
                    ),
                )
            else:
                c_el = 1.0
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
    has_3d_alt_hit: bool = True

    @property
    def duration_s(self) -> float:
        return float(self.timestamps_s[-1] - self.timestamps_s[0]) if self.timestamps_s.size >= 2 else 0.0

    @property
    def net_displacement_m(self) -> float:
        if self.states_6d.shape[0] < 2:
            return 0.0
        return float(np.linalg.norm(self.states_6d[-1, :3] - self.states_6d[0, :3]))

    @property
    def max_excursion_m(self) -> float:
        if self.states_6d.shape[0] < 2:
            return 0.0
        diffs = self.states_6d[:, :3] - self.states_6d[0, :3]
        return float(np.max(np.linalg.norm(diffs, axis=1)))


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


def _is_physical_coverage_sensor(skey: str, modality: str) -> bool:
    """Exclude protocol-only Cyber/Passive-RF/UTM feeds while retaining physical skin/optical/acoustic sensors."""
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


def fit_detectable_region_from_detections(
    det_rows: Sequence[DetectionRow],
    *,
    t0_ns: int = 0,
    ep_start_s: Optional[float] = None,
    ep_end_s: Optional[float] = None,
    home_pts_neu: Optional[np.ndarray] = None,
    fallback_ground_u_m: float = 0.0,
    cfg: Optional[LifecycleConfig] = None,
) -> DetectableRegionModel:
    cfg = cfg or LifecycleConfig()
    unpacked_rows = [_unpack_detection_row(r) for r in det_rows]
    all_ts = [r[2] for r in unpacked_rows]
    t_min = float(min(all_ts)) if (ep_start_s is None and all_ts) else float(ep_start_s or 0.0)
    t_max = float(max(all_ts)) if (ep_end_s is None and all_ts) else float(ep_end_s or 0.0)

    by_sensor: Dict[str, List[Tuple[str, float, np.ndarray, np.ndarray, bool]]] = {}
    sensor_ground_pts: List[np.ndarray] = []
    terrain_3d_pts: List[np.ndarray] = []
    seen_skeys: Set[str] = set()

    for skey, mod, t_s, s_arr, p_arr, has_3d in unpacked_rows:
        if s_arr.size == 3 and np.all(np.isfinite(s_arr)) and abs(float(s_arr[2])) < 5_000.0:
            if not (abs(float(s_arr[0])) < 1e-3 and abs(float(s_arr[1])) < 1e-3 and abs(float(s_arr[2])) > 50.0):
                if skey not in seen_skeys:
                    sensor_ground_pts.append(s_arr.copy())
                    seen_skeys.add(skey)
        if p_arr.size == 3 and np.all(np.isfinite(p_arr)):
            by_sensor.setdefault(skey, []).append((mod.upper(), t_s, s_arr, p_arr, has_3d))
            if has_3d and -25.0 <= float(p_arr[2]) <= 35.0:
                terrain_3d_pts.append(p_arr)

    h_pts = (
        np.asarray(home_pts_neu, dtype=np.float64).reshape(-1, 3)
        if (home_pts_neu is not None and len(home_pts_neu) > 0)
        else np.empty((0, 3), dtype=np.float64)
    )
    base_ground_list = sensor_ground_pts + ([p for p in h_pts] if h_pts.shape[0] > 0 else [])
    base_ground_arr = (
        np.asarray(base_ground_list, dtype=np.float64).reshape(-1, 3)
        if base_ground_list
        else np.empty((0, 3), dtype=np.float64)
    )
    base_ground_model = GroundSurfaceModel(
        ground_pts_neu=base_ground_arr,
        home_pts_neu=h_pts,
        fallback_u_m=fallback_ground_u_m,
    )

    # Cap any sub-sensor terrain depression at <= 8.0 m below local sensor ground so radar multipath cannot sink pads
    valley_anchors: List[np.ndarray] = []
    if len(terrain_3d_pts) >= 24 and base_ground_arr.shape[0] > 0:
        t_mat = np.vstack(terrain_3d_pts)
        cell_m = 250.0
        gx = np.floor(t_mat[:, 0] / cell_m).astype(np.int64)
        gy = np.floor(t_mat[:, 1] / cell_m).astype(np.int64)
        cell_buckets: Dict[Tuple[int, int], List[int]] = {}
        for idx_pt in range(t_mat.shape[0]):
            cell_buckets.setdefault((int(gx[idx_pt]), int(gy[idx_pt])), []).append(idx_pt)
        for indices in cell_buckets.values():
            if len(indices) < 16:
                continue
            sub = t_mat[indices]
            cn = float(np.median(sub[:, 0]))
            ce = float(np.median(sub[:, 1]))
            u_floor = float(np.quantile(sub[:, 2], 0.10))
            u_ref = base_ground_model.ground_u_at(cn, ce)
            if u_floor < u_ref - 3.0:
                valley_anchors.append(np.array([cn, ce, max(u_floor, u_ref - 8.0)], dtype=np.float64))

    all_ground = base_ground_list + valley_anchors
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
        if not _is_physical_coverage_sensor(skey, mod):
            continue

        valid_s = [it[2] for it in items if it[2].size == 3 and np.all(np.isfinite(it[2]))]
        if valid_s:
            s_origin = np.median(np.vstack(valid_s), axis=0)
        else:
            pts_all = np.vstack([it[3] for it in items])
            med_ne = np.median(pts_all[:, :2], axis=0)
            s_origin = np.array([med_ne[0], med_ne[1], ground_model.ground_u_at(float(med_ne[0]), float(med_ne[1]))])

        ts_arr = np.sort(np.array([it[1] for it in items], dtype=np.float64))
        intervals = _build_active_intervals(ts_arr, cfg.sensor_gap_bridge_min_s)

        pts = np.vstack([it[3] for it in items])
        flags_3d = np.array([it[4] for it in items], dtype=bool)
        dp = pts - s_origin[None, :]
        rh = np.hypot(dp[:, 0], dp[:, 1])
        r3 = np.sqrt(rh * rh + dp[:, 2] ** 2)
        keep = r3 >= 2.0
        if int(np.sum(keep)) < cfg.min_dets_for_polar_sensor:
            continue
        dp, rh, r3, flags_3d = dp[keep], rh[keep], r3[keep], flags_3d[keep]
        az = np.arctan2(dp[:, 1], dp[:, 0])
        el = np.arctan2(dp[:, 2], np.maximum(rh, 1e-3))

        has_3d_el = bool(np.mean(flags_3d) >= 0.50)
        r_min = float(np.quantile(r3, cfg.range_low_quantile))
        r_g96 = float(np.quantile(r3, cfg.range_high_quantile))
        el_3d = el[flags_3d] if np.any(flags_3d) else el
        el_min = float(np.quantile(el_3d, cfg.el_low_quantile)) if has_3d_el else math.radians(-10.0)
        el_max = float(np.quantile(el_3d, cfg.el_high_quantile)) if has_3d_el else math.radians(80.0)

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
            has_3d_elevation=has_3d_el,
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


def _cap_3x3_pos_cov(P_pos: np.ndarray, max_std_m: float) -> np.ndarray:
    out = 0.5 * (P_pos + P_pos.T)
    max_var = max_std_m * max_std_m
    for d_i in range(3):
        if out[d_i, d_i] > max_var:
            s = math.sqrt(max_var / float(out[d_i, d_i]))
            out[d_i, :] *= s
            out[:, d_i] *= s
    return out


def _detect_air_split_for_child(
    child_idx: int,
    all_tracks: Sequence[TrackCandidate],
    t0_arr: np.ndarray,
    t1_arr: np.ndarray,
    cfg: LifecycleConfig,
    ground: Optional[GroundSurfaceModel] = None,
) -> Optional[SplitMergeLink]:
    child = all_tracks[child_idx]
    if child.duration_s < cfg.split_min_child_duration_s or child.hit_count < cfg.split_min_child_hits:
        return None

    tb0 = float(t0_arr[child_idx])
    xb0 = child.states_6d[0]
    Pb0_pos = _cap_3x3_pos_cov(child.covs_6d[0, :3, :3], cfg.split_max_axis_pos_std_m)
    Pb0_vel = np.minimum(child.covs_6d[0, 3:6, 3:6], np.eye(3) * (8.0 ** 2))

    cand_idxs = np.flatnonzero(
        (t0_arr <= (tb0 - cfg.split_min_parent_lead_s))
        & (t1_arr >= (tb0 + cfg.split_min_parent_continue_s))
    )
    if cand_idxs.size == 0:
        return None

    coarse_rad_m = cfg.split_max_dist_m + cfg.split_max_delta_v_mps * cfg.split_backproj_max_s + 50.0
    best_link: Optional[SplitMergeLink] = None
    best_score = float("inf")
    tau_grid = np.linspace(0.0, cfg.split_backproj_max_s, 9)
    res_eye = (cfg.split_resolution_sigma_m ** 2) * np.eye(3)

    for p_idx in cand_idxs:
        p_i = int(p_idx)
        if p_i == child_idx:
            continue
        parent = all_tracks[p_i]
        parent_exc = max(parent.net_displacement_m, parent.max_excursion_m)
        if (
            parent.duration_s < cfg.split_min_parent_duration_s
            or parent.hit_count < cfg.split_min_parent_hits
            or parent_exc < cfg.split_min_parent_disp_m
        ):
            continue

        p_parent_now = _interp_track_pos_only(parent, tb0)
        if float(np.linalg.norm(xb0[:3] - p_parent_now)) > coarse_rad_m:
            continue
        if ground is not None and ground.agl_m(p_parent_now) < cfg.split_min_parent_agl_m:
            continue

        ta0, ta1 = float(t0_arr[p_i]), float(t1_arr[p_i])
        t_ov_end = min(ta1, float(child.timestamps_s[-1]))
        if t_ov_end <= tb0 + 2.5:
            continue

        probe_ts = np.linspace(tb0, t_ov_end, min(10, max(4, int(t_ov_end - tb0) + 1)))
        seps = np.array([
            float(np.linalg.norm(_interp_track_pos_only(child, float(tp)) - _interp_track_pos_only(parent, float(tp))))
            for tp in probe_ts
        ], dtype=np.float64)
        late_sep = float(np.quantile(seps, 0.75))
        sep_growth = float(seps[-1] - seps[0])
        if late_sep < cfg.split_min_post_divergence_m or sep_growth < cfg.split_min_divergence_growth_m:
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

            Pp_pos = _cap_3x3_pos_cov(Pp[:3, :3], cfg.split_max_axis_pos_std_m)
            Pc_pos = Pb0_pos + (dt_back ** 2) * Pb0_vel + res_eye
            S_pos = 0.5 * ((Pc_pos + Pp_pos) + (Pc_pos + Pp_pos).T) + 1e-4 * np.eye(3)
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
                    post_max_divergence_m=round(float(np.max(seps)), 2),
                )
    return best_link


def _detect_air_merge_for_child(
    child_idx: int,
    all_tracks: Sequence[TrackCandidate],
    t0_arr: np.ndarray,
    t1_arr: np.ndarray,
    cfg: LifecycleConfig,
    ground: Optional[GroundSurfaceModel] = None,
) -> Optional[SplitMergeLink]:
    child = all_tracks[child_idx]
    if child.duration_s < cfg.split_min_child_duration_s or child.hit_count < cfg.split_min_child_hits:
        return None

    tb0 = float(t0_arr[child_idx])
    tb1 = float(t1_arr[child_idx])
    xb1 = child.states_6d[-1]
    Pb1_pos = _cap_3x3_pos_cov(child.covs_6d[-1, :3, :3], cfg.split_max_axis_pos_std_m)
    Pb1_vel = np.minimum(child.covs_6d[-1, 3:6, 3:6], np.eye(3) * (8.0 ** 2))

    cand_idxs = np.flatnonzero(
        (t0_arr <= (tb1 - cfg.split_min_parent_lead_s))
        & (t1_arr >= (tb1 + cfg.split_min_parent_continue_s))
    )
    if cand_idxs.size == 0:
        return None

    coarse_rad_m = cfg.split_max_dist_m + cfg.split_max_delta_v_mps * cfg.split_backproj_max_s + 50.0
    best_link: Optional[SplitMergeLink] = None
    best_score = float("inf")
    tau_grid = np.linspace(0.0, cfg.split_backproj_max_s, 9)
    res_eye = (cfg.split_resolution_sigma_m ** 2) * np.eye(3)

    for h_idx in cand_idxs:
        h_i = int(h_idx)
        if h_i == child_idx:
            continue
        host = all_tracks[h_i]
        host_exc = max(host.net_displacement_m, host.max_excursion_m)
        if (
            host.duration_s < cfg.split_min_parent_duration_s
            or host.hit_count < cfg.split_min_parent_hits
            or host_exc < cfg.split_min_parent_disp_m
        ):
            continue

        ta0, ta1 = float(t0_arr[h_i]), float(t1_arr[h_i])
        t_ov_start = max(ta0, tb0)
        if tb1 <= t_ov_start + 2.5:
            continue
        p_host_now = _interp_track_pos_only(host, tb1)
        if float(np.linalg.norm(xb1[:3] - p_host_now)) > coarse_rad_m:
            continue
        if ground is not None and ground.agl_m(p_host_now) < cfg.split_min_parent_agl_m:
            continue

        probe_ts = np.linspace(t_ov_start, tb1, min(10, max(4, int(tb1 - t_ov_start) + 1)))
        seps = np.array([
            float(np.linalg.norm(_interp_track_pos_only(child, float(tp)) - _interp_track_pos_only(host, float(tp))))
            for tp in probe_ts
        ], dtype=np.float64)
        early_sep = float(np.quantile(seps, 0.75))
        sep_convergence = float(seps[0] - seps[-1])
        if early_sep < cfg.split_min_post_divergence_m or sep_convergence < cfg.split_min_divergence_growth_m:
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

            Ph_pos = _cap_3x3_pos_cov(Ph[:3, :3], cfg.split_max_axis_pos_std_m)
            Pc_pos = Pb1_pos + (dt_fwd ** 2) * Pb1_vel + res_eye
            S_pos = 0.5 * ((Pc_pos + Ph_pos) + (Pc_pos + Ph_pos).T) + 1e-4 * np.eye(3)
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
                    post_max_divergence_m=round(float(np.max(seps)), 2),
                )
    return best_link


def _estimate_takeoff_event(
    tr: TrackCandidate,
    region: DetectableRegionModel,
    frame: Optional[LocalNEUFrame] = None,
) -> Optional[SurfaceEndpointEvent]:
    cfg = region.cfg
    if not tr.has_3d_alt_hit or tr.duration_s < cfg.min_surface_event_duration_s:
        return None

    agl_series = region.ground.agl_batch(tr.states_6d[:, :3])
    agl0 = float(agl_series[0])
    peak_agl = float(np.max(agl_series))
    net_climb = peak_agl - agl0
    if net_climb < cfg.min_takeoff_climb_m or (
        peak_agl < cfg.min_airborne_peak_agl_m and net_climb < 1.25 * cfg.min_takeoff_climb_m
    ):
        return None

    k_lift = _find_liftoff_index(tr.timestamps_s, tr.states_6d[:, :3])
    x0 = tr.states_6d[k_lift]
    P0 = tr.covs_6d[k_lift]
    t0 = float(tr.timestamps_s[k_lift])
    agl_lift = float(agl_series[k_lift])
    sigma_u0 = math.sqrt(max(float(P0[2, 2]), 4.0))
    sigma_bonus = min(0.5 * sigma_u0, cfg.max_surface_sigma_u_bonus_m)
    vu_eff = _estimate_endpoint_vertical_rate(
        tr.timestamps_s[k_lift:], tr.states_6d[k_lift:, 2], float(x0[5]), at_start=True
    )
    had_pad_dwell = (t0 - float(tr.timestamps_s[0])) >= 4.0

    method: Optional[str] = None
    dt_ext = 0.0
    pad_n, pad_e = float(x0[0]), float(x0[1])

    if -45.0 <= agl_lift <= (cfg.direct_surface_agl_m + sigma_bonus) and (
        vu_eff >= cfg.min_observed_vert_rate_mps or had_pad_dwell
    ):
        method = "observed_low_agl"
        if vu_eff > 0.5 and agl_lift > 0.0 and not had_pad_dwell:
            dt_ext = min(agl_lift / vu_eff, 6.0)
            pad_n -= 0.5 * float(x0[3]) * dt_ext
            pad_e -= 0.5 * float(x0[4]) * dt_ext
    elif 0.0 < agl_lift <= cfg.extrap_max_agl_m and vu_eff >= cfg.extrap_min_vert_rate_mps:
        dt_cand = agl_lift / vu_eff
        if dt_cand <= cfg.extrap_max_dt_s and (t0 - dt_cand) >= (region.ep_start_s - 10.0):
            method = "kinematic_extrapolated"
            dt_ext = float(dt_cand)
            pad_n -= float(x0[3]) * dt_ext
            pad_e -= float(x0[4]) * dt_ext

    if method is None:
        return None

    u_pad = region.ground.ground_u_at(pad_n, pad_e)
    var_n = min(float(P0[0, 0]), 35.0 ** 2) + (dt_ext ** 2) * min(float(P0[3, 3]), 15.0 ** 2) + 0.25 * (cfg.sigma_a_horiz_mps2 ** 2) * (dt_ext ** 4)
    var_e = min(float(P0[1, 1]), 35.0 ** 2) + (dt_ext ** 2) * min(float(P0[4, 4]), 15.0 ** 2) + 0.25 * (cfg.sigma_a_horiz_mps2 ** 2) * (dt_ext ** 4)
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
        agl_at_track_end_m=round(agl_lift, 2),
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
    frame: Optional[LocalNEUFrame] = None,
) -> Optional[SurfaceEndpointEvent]:
    cfg = region.cfg
    if not tr.has_3d_alt_hit or tr.duration_s < cfg.min_surface_event_duration_s:
        return None

    agl_series = region.ground.agl_batch(tr.states_6d[:, :3])
    agl1 = float(agl_series[-1])
    peak_agl = float(np.max(agl_series))
    net_descent = peak_agl - agl1
    if net_descent < cfg.min_landing_descent_m or (
        peak_agl < cfg.min_airborne_peak_agl_m and net_descent < 1.25 * cfg.min_landing_descent_m
    ):
        return None

    k_td = _find_touchdown_index(tr.timestamps_s, tr.states_6d[:, :3])
    x1 = tr.states_6d[k_td]
    P1 = tr.covs_6d[k_td]
    t1 = float(tr.timestamps_s[k_td])
    agl_td = float(agl_series[k_td])
    sigma_u1 = math.sqrt(max(float(P1[2, 2]), 4.0))
    sigma_bonus = min(0.5 * sigma_u1, cfg.max_surface_sigma_u_bonus_m)
    vu_eff = _estimate_endpoint_vertical_rate(
        tr.timestamps_s[: k_td + 1], tr.states_6d[: k_td + 1, 2], float(x1[5]), at_start=False
    )
    had_pad_dwell = (float(tr.timestamps_s[-1]) - t1) >= 4.0

    method: Optional[str] = None
    dt_ext = 0.0
    pad_n, pad_e = float(x1[0]), float(x1[1])

    if -45.0 <= agl_td <= (cfg.direct_surface_agl_m + sigma_bonus) and (
        vu_eff <= -cfg.min_observed_vert_rate_mps or had_pad_dwell
    ):
        method = "observed_low_agl"
        if vu_eff < -0.5 and agl_td > 0.0 and not had_pad_dwell:
            dt_ext = min(agl_td / (-vu_eff), 6.0)
            pad_n += 0.5 * float(x1[3]) * dt_ext
            pad_e += 0.5 * float(x1[4]) * dt_ext
    elif 0.0 < agl_td <= cfg.extrap_max_agl_m and vu_eff <= -cfg.extrap_min_vert_rate_mps:
        dt_cand = agl_td / (-vu_eff)
        if dt_cand <= cfg.extrap_max_dt_s and (t1 + dt_cand) <= (region.ep_end_s + 10.0):
            method = "kinematic_extrapolated"
            dt_ext = float(dt_cand)
            pad_n += float(x1[3]) * dt_ext
            pad_e += float(x1[4]) * dt_ext

    if method is None:
        return None

    u_pad = region.ground.ground_u_at(pad_n, pad_e)
    var_n = min(float(P1[0, 0]), 35.0 ** 2) + (dt_ext ** 2) * min(float(P1[3, 3]), 15.0 ** 2) + 0.25 * (cfg.sigma_a_horiz_mps2 ** 2) * (dt_ext ** 4)
    var_e = min(float(P1[1, 1]), 35.0 ** 2) + (dt_ext ** 2) * min(float(P1[4, 4]), 15.0 ** 2) + 0.25 * (cfg.sigma_a_horiz_mps2 ** 2) * (dt_ext ** 4)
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
        agl_at_track_end_m=round(agl_td, 2),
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
    frame: Optional[LocalNEUFrame] = None,
) -> Tuple[List[TrackLifecycleVerdict], List[Dict[str, Any]]]:
    cfg = region.cfg
    if not tracks:
        return [], []

    t0_arr = np.array([float(tr.timestamps_s[0]) for tr in tracks], dtype=np.float64)
    t1_arr = np.array([float(tr.timestamps_s[-1]) for tr in tracks], dtype=np.float64)
    verdicts: List[TrackLifecycleVerdict] = []

    for idx, tr in enumerate(tracks):
        t0, t1 = float(t0_arr[idx]), float(t1_arr[idx])
        p0, v0 = tr.states_6d[0, :3], tr.states_6d[0, 3:6]
        p1, v1 = tr.states_6d[-1, :3], tr.states_6d[-1, 3:6]
        cov0 = region.query_coverage(p0, t0, vel_neu=v0, has_3d_alt=tr.has_3d_alt_hit)
        cov1 = region.query_coverage(p1, t1, vel_neu=v1, has_3d_alt=tr.has_3d_alt_hit)

        agl_series = region.ground.agl_batch(tr.states_6d[:, :3])
        peak_agl = float(np.max(agl_series)) if agl_series.size else 0.0
        p90_agl = float(np.percentile(agl_series, 90)) if agl_series.size else 0.0
        u_span = (
            float(np.percentile(tr.states_6d[:, 2], 98) - np.percentile(tr.states_6d[:, 2], 2))
            if tr.states_6d.shape[0] >= 2
            else 0.0
        )
        disp = tr.net_displacement_m
        excursion = max(disp, tr.max_excursion_m)
        is_surface_bound = bool(
            tr.has_3d_alt_hit
            and p90_agl < cfg.surface_clutter_p90_agl_m
            and peak_agl < cfg.surface_clutter_peak_agl_m
            and u_span < cfg.surface_clutter_max_alt_span_m
            and excursion < 120.0
        )

        to_ev = _estimate_takeoff_event(tr, region, frame=frame)
        ldg_ev = _estimate_landing_event(tr, region, frame=frame)
        split_lk = _detect_air_split_for_child(idx, tracks, t0_arr, t1_arr, cfg, ground=region.ground)
        merge_lk = _detect_air_merge_for_child(idx, tracks, t0_arr, t1_arr, cfg, ground=region.ground)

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
        elif is_surface_bound:
            birth_mode = "SURFACE_CLUTTER"
        elif cov0["can_coverage_enter"]:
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
        elif is_surface_bound:
            death_mode = "SURFACE_CLUTTER"
        elif cov1["can_coverage_exit"]:
            death_mode = "COVERAGE_EXIT"
        else:
            death_mode = "MIDAIR_INTERIOR_ANOMALY"

        birth_valid = birth_mode not in ("MIDAIR_INTERIOR_ANOMALY", "SURFACE_CLUTTER")
        death_valid = death_mode not in ("MIDAIR_INTERIOR_ANOMALY", "SURFACE_CLUTTER")

        dur = tr.duration_s
        hits = tr.hit_count
        is_coop = tr.is_cooperative or tr.has_friendly_serial

        keep = True
        reason = "kept_boundary_consistent"
        if is_coop:
            if dur + 1e-9 < cfg.coop_min_duration_s or hits < cfg.coop_min_hits:
                keep = False
                reason = "pruned_coop_below_1s_2hits"
            else:
                reason = "kept_cooperative_exempt"
        elif is_surface_bound:
            keep = False
            reason = "pruned_low_agl_surface_clutter"
        elif birth_valid and death_valid:
            if dur + 1e-9 < cfg.boundary_valid_min_duration_s or hits < cfg.boundary_valid_min_hits:
                keep = False
                reason = "pruned_micro_fragment_below_4s_4hits"
            elif (
                birth_mode == "COVERAGE_ENTRY"
                and death_mode == "COVERAGE_EXIT"
                and dur < 15.0
                and excursion < cfg.edge_skim_min_disp_m
            ):
                keep = False
                reason = "pruned_stationary_edge_clutter"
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
                or (excursion < cfg.midair_both_min_disp_m and not multi_sensor)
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
    gt_tracks: Sequence[GroundTruthTrack],
    det_rows: Sequence[DetectionRow],
    region: DetectableRegionModel,
    *,
    hit_time_tol_s: float = 1.25,
) -> Dict[str, Any]:
    unpacked_det = [_unpack_detection_row(r) for r in det_rows]
    phys_ts = np.sort(
        np.array(
            [r[2] for r in unpacked_det if _is_physical_coverage_sensor(r[0], r[1])],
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
            vel = _estimate_smooth_velocities(ts_s, pos, half_window_s=1.5)

        states_6d = np.hstack([pos, vel])
        covs_6d = np.tile(np.diag([9.0, 9.0, 16.0, 2.25, 2.25, 2.25]), (len(ts_s), 1, 1))
        gt_candidates.append(
            TrackCandidate(
                track_uuid=f"GT_{gi+1}_{getattr(gt, 'drone_name', 'UAV')}",
                timestamps_s=ts_s,
                states_6d=states_6d,
                covs_6d=covs_6d,
                hit_count=len(ts_s),
                has_3d_alt_hit=True,
            )
        )

        for k in range(0, len(ts_s), 2):
            cov = region.query_coverage(pos[k], float(ts_s[k]), vel_neu=vel[k])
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

    birth_counts = (
        {str(k): int(c) for k, c in pd.Series([v.birth_mode for v in gt_verdicts]).value_counts().items()}
        if gt_verdicts
        else {}
    )
    death_counts = (
        {str(k): int(c) for k, c in pd.Series([v.death_mode for v in gt_verdicts]).value_counts().items()}
        if gt_verdicts
        else {}
    )

    return {
        "gt_tracks_evaluated": len(gt_verdicts),
        "gt_tracks_kept_by_topological_rule": int(gt_kept),
        "gt_tracks_with_both_ends_midair_anomaly": int(gt_midair_both),
        "gt_birth_modes": birth_counts,
        "gt_death_modes": death_counts,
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
        e_min = float(np.clip(np.min(stacked[:, 1]) - 150.0, -6000.0, 6000.0))
        e_max = float(np.clip(np.max(stacked[:, 1]) + 150.0, -6000.0, 6000.0))
        n_min = float(np.clip(np.min(stacked[:, 0]) - 150.0, -6000.0, 6000.0))
        n_max = float(np.clip(np.max(stacked[:, 0]) + 150.0, -6000.0, 6000.0))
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
        if v.keep_track and v.split_link is not None:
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

    ranked_tracks = sorted(
        tracks,
        key=lambda t: (
            v_by_uid[t.track_uuid].keep_track and v_by_uid[t.track_uuid].split_link is not None,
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

    all_agls = [agl_by_uid[u] for u in agl_by_uid if agl_by_uid[u].size > 0]
    y_max_agl = max(180.0, min(1150.0, float(np.max(np.concatenate(all_agls))) * 1.12)) if all_agls else 220.0
    y_min_agl = min(-12.0, max(-120.0, float(np.min(np.concatenate(all_agls))) - 10.0)) if all_agls else -12.0

    ax_alt.set_xlim(region.ep_start_s - 15.0, region.ep_end_s + 15.0)
    ax_alt.set_ylim(y_min_agl, y_max_agl)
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
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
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


def _project_meas_3d_with_alt_flag(m: CanonicalMeasurement) -> Optional[Tuple[np.ndarray, bool]]:
    mt = str(getattr(m.meas_type, "value", m.meas_type)).lower()
    z = np.asarray(m.z, dtype=np.float64).ravel()
    if mt in ("pos_3d", "pos_3d_vel_3d", "pos_3d_vel_2d") and z.size >= 3 and np.all(np.isfinite(z[:3])):
        return z[:3].copy(), True
    if mt == "spherical_3d" and z.size >= 3 and np.all(np.isfinite(z[:3])) and np.all(np.isfinite(m.sensor_neu[:3])):
        r, az, el = float(z[0]), float(z[1]), float(z[2])
        if 2.0 <= r <= 25_000.0:
            rh = r * math.cos(el)
            p = np.array([m.sensor_neu[0] + rh * math.cos(az), m.sensor_neu[1] + rh * math.sin(az), m.sensor_neu[2] + r * math.sin(el)])
            return p, True
    if mt == "polar_2d" and z.size >= 2 and np.all(np.isfinite(z[:2])) and np.all(np.isfinite(m.sensor_neu[:3])):
        r, az = float(z[0]), float(z[1])
        if 2.0 <= r <= 25_000.0:
            p = np.array([m.sensor_neu[0] + r * math.cos(az), m.sensor_neu[1] + r * math.sin(az), m.sensor_neu[2] + 50.0])
            return p, False
    return None


def _project_meas_3d_for_coverage(m: CanonicalMeasurement) -> Optional[np.ndarray]:
    res = _project_meas_3d_with_alt_flag(m)
    return res[0] if res is not None else None


def _auto_find_model_params(explicit_path: Optional[str]) -> Optional[Path]:
    if explicit_path:
        p = Path(explicit_path)
        return p if p.is_file() else None
    search_roots = [Path.cwd(), _ROOT, _ROOT.parent]
    rel_candidates = [
        "output_both/trained_model_params.json",
        "output/trained_model_params.json",
        "trained_model_params.json",
        "output_pre/trained_model_params.json",
    ]
    for base in search_roots:
        for rel in rel_candidates:
            cand = base / rel
            if cand.is_file():
                return cand
    return None


def _auto_find_candidates_dir(explicit_dir: Optional[str]) -> Optional[Path]:
    if explicit_dir is None:
        return None
    val = explicit_dir.strip()
    if not val or val.lower() in ("none", "fresh", "off", "false"):
        return None
    if val.lower() != "auto":
        p = Path(val)
        return p if p.is_dir() else None
    for base in (Path.cwd(), _ROOT, _ROOT.parent):
        for rel in ("output_both", "output", "output_pre"):
            cand = base / rel
            if cand.is_dir() and any(cand.glob("scenario_*_iteration_*.candidates.csv")):
                return cand
    return None


def _coerce_cal_entry_dict(raw_map: Any) -> Dict[str, SensorCalibrationParams]:
    """Type-safe coercion handling raw JSON dicts and both `stage1.models` / `stage1.calibrate` dataclasses."""
    if not raw_map or not isinstance(raw_map, Mapping) or _CAL_PARAM_CLS is None:
        return {}
    out: Dict[str, SensorCalibrationParams] = {}
    from_dict_fn = getattr(_CAL_PARAM_CLS, "from_dict", None)
    for k, v in raw_map.items():
        if isinstance(v, _CAL_PARAM_CLS):
            out[str(k)] = cast("SensorCalibrationParams", v)
        elif dataclasses.is_dataclass(v) and not isinstance(v, type) and callable(from_dict_fn):
            out[str(k)] = cast("SensorCalibrationParams", from_dict_fn(dataclasses.asdict(v)))
        elif isinstance(v, Mapping) and callable(from_dict_fn):
            out[str(k)] = cast("SensorCalibrationParams", from_dict_fn(dict(v)))
    return out


def _load_cal_map_for_scenario(
    raw_artifact_json: Optional[Mapping[str, Any]],
    scenario_id: int,
) -> Dict[str, SensorCalibrationParams]:
    if not raw_artifact_json:
        return {}
    g_raw = raw_artifact_json.get("global_cal_params") or raw_artifact_json.get("cal_params") or {}
    ps_raw = raw_artifact_json.get("per_scenario_cal_params") or {}
    g_cal = _coerce_cal_entry_dict(g_raw)
    ps_cal: Dict[str, Dict[str, SensorCalibrationParams]] = {}
    if isinstance(ps_raw, Mapping):
        for sk, sv in ps_raw.items():
            ps_cal[str(sk)] = _coerce_cal_entry_dict(sv)
    return resolve_episode_cal_params(g_cal, ps_cal, scenario_id=scenario_id)


def _enrich_candidates_from_stage2_detections(
    cands: List[TrackCandidate],
    meas: Sequence[CanonicalMeasurement],
    t0_ns: int,
    *,
    v_ref_mps: float = 12.0,
    match_rad_4d_m: float = 42.0,
) -> None:
    """
    Recover localized `sensor_keys`, `has_3d_alt_hit`, non-frozen `hit_count`, and `mean_clutter_prior`
    on CSV-loaded TrackCandidates via a vectorized 4D space-time `cKDTree` over Stage 2 detections.
    """
    if not cands or not meas:
        return

    det_pts_4d: List[List[float]] = []
    det_skeys: List[str] = []
    det_is_3d: List[bool] = []
    det_non_frozen: List[bool] = []
    det_cp: List[float] = []

    for m in meas:
        if m.is_quarantined:
            continue
        mt = str(getattr(m.meas_type, "value", m.meas_type)).lower()
        if mt in ("bearing_1d", "metadata_only"):
            continue
        p_res = _project_meas_3d_with_alt_flag(m)
        pos_3d: Optional[np.ndarray] = None
        is_3d = False
        if p_res is not None:
            pos_3d, is_3d = p_res
        elif mt == "pos_2d" and m.z.size >= 2 and np.all(np.isfinite(m.z[:2])):
            pos_3d = np.array([float(m.z[0]), float(m.z[1]), 85.0], dtype=np.float64)
            is_3d = False
        if pos_3d is None:
            continue

        t_s = (int(m.timestamp_ns) - t0_ns) * 1e-9
        det_pts_4d.append([float(pos_3d[0]), float(pos_3d[1]), float(pos_3d[2]), v_ref_mps * t_s])
        t_u = (m.team or "").strip().upper()
        c_u = (m.canonical_sensor_id or m.sensor_id or "").strip().upper()
        det_skeys.append(f"{t_u}:{c_u}" if t_u else c_u)
        det_is_3d.append(is_3d)
        det_non_frozen.append("is_frozen_hold" not in (m.preprocess_flags or ()))
        det_cp.append(float(getattr(m, "clutter_prior", 0.25)))

    if len(det_pts_4d) < 4:
        return

    tree = cKDTree(np.asarray(det_pts_4d, dtype=np.float64))
    for tr in cands:
        step = max(1, len(tr.timestamps_s) // 80)
        q_pts = np.column_stack([
            tr.states_6d[::step, 0],
            tr.states_6d[::step, 1],
            tr.states_6d[::step, 2],
            v_ref_mps * tr.timestamps_s[::step],
        ])
        nbr_lists = tree.query_ball_point(q_pts, r=match_rad_4d_m)
        matched_ids: Set[int] = set()
        for lst in nbr_lists:
            matched_ids.update(int(i) for i in lst)
        if not matched_ids:
            tr.has_3d_alt_hit = False
            continue

        skeys = {det_skeys[i] for i in matched_ids if det_skeys[i]}
        if skeys:
            tr.sensor_keys |= skeys
        tr.has_3d_alt_hit = any(det_is_3d[i] for i in matched_ids)
        nf_cnt = sum(1 for i in matched_ids if det_non_frozen[i])
        if nf_cnt > 0:
            tr.hit_count = max(nf_cnt, min(tr.hit_count, nf_cnt))
        tr.mean_clutter_prior = float(np.mean([det_cp[i] for i in matched_ids]))


def _load_candidates_from_csv(
    csv_path: Path,
    frame: LocalNEUFrame,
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
        uas_c = (
            float(g["uas_confidence"].max())
            if "uas_confidence" in g.columns
            else float(g["classification_confidence"].max())
        )
        if uas_c + 1e-9 < min_uas_conf:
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
            vel = _estimate_smooth_velocities(ts_s, pos, half_window_s=1.5)

        covs_6d = np.tile(np.diag([25.0, 25.0, 36.0, 4.0, 4.0, 4.0]), (len(ts_s), 1, 1))
        if all(c in g.columns for c in ("C_nn", "C_ee", "C_uu")):
            covs_6d[:, 0, 0] = np.clip(g["C_nn"].to_numpy(dtype=np.float64), 1.0, 65.0 ** 2)
            covs_6d[:, 1, 1] = np.clip(g["C_ee"].to_numpy(dtype=np.float64), 1.0, 65.0 ** 2)
            covs_6d[:, 2, 2] = np.clip(g["C_uu"].to_numpy(dtype=np.float64), 1.0, 65.0 ** 2)

        sn_raw = str(g["serial_number"].iloc[-1]) if "serial_number" in g.columns else "Unknown"
        sn_clean = _clean_serial(sn_raw)
        cls_name = str(g["classification"].iloc[-1]) if "classification" in g.columns else "Unknown"
        id_name = str(g["identity"].iloc[-1]) if "identity" in g.columns else "Unknown"
        has_friendly_sn = bool(sn_clean and sn_clean in friendly_serials)
        is_coop = has_friendly_sn or bool(sn_clean and id_name.strip() == "Friendly")

        cands.append(
            TrackCandidate(
                track_uuid=str(uid),
                timestamps_s=ts_s,
                states_6d=np.hstack([pos, vel]),
                covs_6d=covs_6d,
                hit_count=len(ts_s),
                is_cooperative=is_coop,
                has_friendly_serial=has_friendly_sn,
                uas_confidence=uas_c,
                classification=cls_name,
                serial_number=sn_raw,
                has_3d_alt_hit=True,
            )
        )
    return cands


def _extract_episode_friendly_serials(
    ep: IngestedEpisode,
    shared_zf: Optional[zipfile.ZipFile],
) -> Set[str]:
    priors: Optional[FriendlyUASPriors] = getattr(ep, "friendly_uas_priors", None) or getattr(ep, "friend_priors", None)
    if (priors is None or getattr(priors, "is_empty", False)) and getattr(ep, "descriptor", None) is not None:
        try:
            priors = load_friend_drone_priors(ep.descriptor, _open_zf=shared_zf)
        except Exception:
            pass
    raw_sns = getattr(priors, "serial_numbers", ()) or ()
    return {s for raw in raw_sns if (s := _clean_serial(raw))}


def _run_on_campaign_dataset(
    input_path: str,
    out_dir: Path,
    cfg: LifecycleConfig,
    *,
    model_params_path: Optional[str] = None,
    candidates_dir: Optional[str] = "auto",
    episodes_filter: Optional[Set[str]] = None,
    min_uas_conf: float = -1.0,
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
    learned_tau = 0.95
    if resolved_mp is not None:
        raw_art_json = json.loads(resolved_mp.read_text(encoding="utf-8"))
        if isinstance(raw_art_json, dict) and raw_art_json.get("optimal_conf_threshold") is not None:
            learned_tau = float(raw_art_json["optimal_conf_threshold"])
        print(
            f"[Cal] Loaded calibration parameters from {resolved_mp} "
            f"(learned optimal_conf_threshold={learned_tau:.2f})",
            flush=True,
        )

    eff_min_conf = learned_tau if min_uas_conf < 0.0 else float(min_uas_conf)
    cand_root = _auto_find_candidates_dir(candidates_dir)
    if cand_root is not None:
        print(f"[Source] Using pre-exported tracks from {cand_root} (min_uas_conf={eff_min_conf:.2f})", flush=True)
    else:
        print(f"[Source] Running Stage 3 + Stage 3.5 postprocess_tracks in-process (min_uas_conf={eff_min_conf:.2f})", flush=True)

    summary_rows: List[Dict[str, Any]] = []

    with ExitStack() as stack:
        shared_zf = (
            stack.enter_context(zipfile.ZipFile(target_descs[0].root_path, "r"))
            if (target_descs and target_descs[0].is_zip)
            else None
        )

        learned_per_scen: Dict[int, Dict[str, SensorCalibrationParams]] = {}
        learned_global: Dict[str, SensorCalibrationParams] = {}
        if raw_art_json is None and (not skip_calibration) and labeled and cand_root is None:
            t_cal0 = time.perf_counter()
            split = split_labeled_episodes(labeled, val_ratio=0.25 if len(labeled) >= 4 else 0.0)
            print(
                f"[Cal] No trained_model_params.json found; fitting fast NLLS sensor calibration on "
                f"{[d.episode_id for d in split.train_descriptors]} ...",
                flush=True,
            )
            per_ep_cals: List[Dict[str, SensorCalibrationParams]] = []
            by_scen_cals: Dict[int, List[Dict[str, SensorCalibrationParams]]] = {}
            train_mode = cast("IngestionMode", "train")
            for td in split.train_descriptors:
                ep_tr = (
                    ingest_episode(td, mode=train_mode, _open_zf=shared_zf)
                    if shared_zf is not None
                    else ingest_episode(td, mode=train_mode)
                )
                san_tr, _ = sanitize_and_harmonize(ep_tr.measurements, ep_tr.frame, cfg=pre_cfg)
                _, c_dict = calibrate_sensors_against_gt(san_tr, ep_tr.non_empty_gt_tracks)
                per_ep_cals.append(c_dict)
                by_scen_cals.setdefault(td.scenario_id, []).append(c_dict)
            learned_global = pool_calibration_dicts(per_ep_cals)
            learned_per_scen = {sid: pool_calibration_dicts(c_list) for sid, c_list in by_scen_cals.items()}
            print(f"[Cal] Finished fast NLLS calibration in {time.perf_counter() - t_cal0:.1f}s", flush=True)

        for ep_idx, desc in enumerate(target_descs, 1):
            t_ep0 = time.perf_counter()
            print(f"\n[{ep_idx}/{len(target_descs)}] Auditing {desc.episode_id} ...", flush=True)

            ep_mode = cast("IngestionMode", "train" if desc.has_ground_truth else "test")
            ep = (
                ingest_episode(desc, mode=ep_mode, _open_zf=shared_zf)
                if shared_zf is not None
                else ingest_episode(desc, mode=ep_mode)
            )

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
            friendly_serials = _extract_episode_friendly_serials(ep, shared_zf)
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

            det_rows: List[DetectionRow] = []
            home_pts: List[np.ndarray] = []
            for m in meas:
                if m.is_quarantined:
                    continue
                p_res = _project_meas_3d_with_alt_flag(m)
                if p_res is None:
                    continue
                p3, has_3d = p_res
                if "home_ground_station" in (m.preprocess_flags or ()):
                    home_pts.append(p3)
                    continue
                p_c = float(getattr(m, "clutter_prior", 0.25))
                if p_c >= 0.70:
                    continue
                skey = f"{(m.team or '').strip().upper()}_{(m.canonical_sensor_id or m.sensor_id or '').strip().upper()}"
                det_rows.append((skey, str(m.modality or ""), (m.timestamp_ns - t0_ns) * 1e-9, m.sensor_neu, p3, has_3d))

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
                cands = _load_candidates_from_csv(cand_csv, ep.frame, t0_ns, friendly_serials, eff_min_conf)
                _enrich_candidates_from_stage2_detections(cands, meas, t0_ns)
                t_trk = time.perf_counter()
                print(
                    f"  Loaded & 4D-enriched {len(cands)} tracks (>= {eff_min_conf:.2f}) from {cand_csv.name} ({t_trk - t_cov:.2f}s)",
                    flush=True,
                )
            else:
                trk = MultiTargetTracker(cfg=trk_cfg, cal_params=cal, friendly_priors=ep.friendly_uas_priors)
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
                raw_frags: List[TrackFragment] = trk.finish()
                post_cfg = PostprocessConfig(friendly_serials=frozenset(friendly_serials))
                consolidated_frags, _ = postprocess_tracks(
                    raw_frags, cfg=post_cfg, imm_params=trk_cfg.imm, time_interpolation=False
                )
                for f in consolidated_frags:
                    if not bool(getattr(f, "confirmed", True)):
                        continue
                    u_conf = float(getattr(f, "uas_confidence", 0.85))
                    if u_conf + 1e-9 < eff_min_conf:
                        continue
                    ts_f = (np.asarray(f.timestamps_ns, dtype=np.int64) - t0_ns) * 1e-9
                    if ts_f.size < 2:
                        continue
                    st_f = np.asarray(f.states_7d, dtype=np.float64)[:, :6]
                    cv_f = np.asarray(f.covs_7d, dtype=np.float64)[:, :6, :6]
                    attrs = getattr(f, "attrs", None)
                    sn = str(getattr(attrs, "serial_number", "Unknown")) if attrs is not None else "Unknown"
                    sn_clean = _clean_serial(sn)
                    f_meas = getattr(f, "measurements", []) or []
                    n_hits = sum(1 for m in f_meas if "is_frozen_hold" not in (m.preprocess_flags or ()))
                    has_3d_hit = bool(
                        getattr(f, "has_3d_alt_hit", False)
                        or any(
                            str(getattr(m.meas_type, "value", m.meas_type)).lower()
                            in ("pos_3d", "pos_3d_vel_3d", "pos_3d_vel_2d", "spherical_3d")
                            for m in f_meas
                        )
                        or not f_meas
                    )
                    cands.append(
                        TrackCandidate(
                            track_uuid=str(f.track_uuid),
                            timestamps_s=ts_f,
                            states_6d=st_f,
                            covs_6d=cv_f,
                            hit_count=max(n_hits, int(getattr(f, "effective_hits", len(ts_f)))),
                            is_cooperative=bool(getattr(f, "is_cooperative", False)),
                            has_friendly_serial=bool(sn_clean and sn_clean in friendly_serials),
                            uas_confidence=u_conf,
                            sensor_keys={str(k) for k in (getattr(f, "sensor_keys", ()) or ()) if str(k)},
                            classification=str(getattr(attrs, "classification", "Unknown")) if attrs is not None else "Unknown",
                            serial_number=sn,
                            has_3d_alt_hit=has_3d_hit,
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
                f"{ep.display_name} — Detectable Proxy, Splits, Take-Off/Landing & Topological Pruning (conf>={eff_min_conf:.2f})",
            )
            t_plt = time.perf_counter()

            n_kept = sum(1 for v in verdicts if v.keep_track)
            n_to = sum(1 for v in verdicts if v.keep_track and v.takeoff_event is not None)
            n_ld = sum(1 for v in verdicts if v.keep_track and v.landing_event is not None)
            n_sp = sum(1 for v in verdicts if v.keep_track and v.split_link is not None)
            n_surf_pruned = sum(1 for v in verdicts if v.prune_reason == "pruned_low_agl_surface_clutter")
            print(
                f"  Lifecycle ({t_eval - t_trk:.2f}s) + Plot ({t_plt - t_eval:.2f}s): "
                f"in={len(verdicts)} -> kept={n_kept}, pruned={len(verdicts) - n_kept} (surface_clutter={n_surf_pruned}) | "
                f"TO={n_to}, LDG={n_ld}, splits={n_sp}, pads={len(sites)} | "
                f"GT_kept={gt_val.get('gt_tracks_kept_by_topological_rule', 0)}/{gt_val.get('gt_tracks_evaluated', 0)}, "
                f"GT_midair_false_anom={gt_val.get('gt_tracks_with_both_ends_midair_anomaly', 0)}",
                flush=True,
            )
            summary_rows.append({
                "episode_id": ep.episode_id,
                "min_uas_conf": round(eff_min_conf, 2),
                "physical_sensors_modeled": len(region.envelopes),
                "confirmed_tracks_in": len(verdicts),
                "tracks_kept": n_kept,
                "tracks_pruned": len(verdicts) - n_kept,
                "surface_clutter_pruned": n_surf_pruned,
                "takeoffs_reported": n_to,
                "landings_reported": n_ld,
                "air_splits_detected": n_sp,
                "clustered_pads": len(sites),
                "gt_tracks": gt_val.get("gt_tracks_evaluated", 0),
                "gt_tracks_kept": gt_val.get("gt_tracks_kept_by_topological_rule", 0),
                "gt_midair_false_anomalies": gt_val.get("gt_tracks_with_both_ends_midair_anomaly", 0),
                "wall_time_s": round(t_plt - t_ep0, 2),
            })

    if summary_rows:
        sum_df = pd.DataFrame(summary_rows)
        sum_df.to_csv(out_dir / "lifecycle_campaign_summary.csv", index=False)
        print(f"\n=== Topological Lifecycle & Coverage Audit Summary (total={time.perf_counter() - t_global_start:.1f}s) ===", flush=True)
        print(sum_df.to_string(index=False), flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    poststitch: bool = True
    parser = argparse.ArgumentParser(
        description="Fast audit of detectable space-time coverage proxy, carrier air-splits, take-off/landing sites, and topological pruning."
    )
    parser.add_argument("--input", default="Testing datasets", help="Campaign folder or .zip archive")
    parser.add_argument("--out-dir", default="lifecycle_audit_all_poststitch" if poststitch else "lifecycle_audit",
                        help="Output directory for CSV/JSON/PNG reports")
    parser.add_argument("--model-params", default=None, help="Optional path to trained_model_params.json (auto-detected if omitted)")
    parser.add_argument(
        "--candidates-dir",
        default="output_both" if poststitch else "auto",
        help="Pipeline output dir with <episode>.candidates.csv ('auto' prefers output_both -> output -> output_pre; pass 'none' or --fresh-stage3 to run Stage 3+3.5 live)",
    )
    parser.add_argument("--fresh-stage3", action="store_true", default=False, help="Force live Stage 3 + Stage 3.5 tracking instead of reading .candidates.csv")
    parser.add_argument("--episodes", default=None, help="Optional comma-separated episode IDs (e.g. scenario_3_iteration_1,scenario_3_iteration_2)")
    parser.add_argument(
        "--min-uas-conf",
        type=float,
        default=0.0 if poststitch else -1.0,
        help="Minimum uas_confidence filter on tracks (default -1 = auto-use learned optimal_conf_threshold from trained_model_params.json; pass 0.0 for all tracks)",
    )
    parser.add_argument("--skip-calibration", action="store_true", default=False, help="Skip sensor calibration when no trained_model_params.json exists")
    args = parser.parse_args(argv)

    ep_filter = {e.strip() for e in args.episodes.split(",") if e.strip()} if args.episodes else None
    eff_cand_dir = None if args.fresh_stage3 else args.candidates_dir
    _run_on_campaign_dataset(
        args.input,
        Path(args.out_dir),
        LifecycleConfig(),
        model_params_path=args.model_params,
        candidates_dir=eff_cand_dir,
        episodes_filter=ep_filter,
        min_uas_conf=float(args.min_uas_conf),
        skip_calibration=bool(args.skip_calibration),
    )


if __name__ == "__main__":
    main()
