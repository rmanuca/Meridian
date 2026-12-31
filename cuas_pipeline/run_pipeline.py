from __future__ import annotations

import argparse
from contextlib import ExitStack
import dataclasses
from dataclasses import asdict, is_dataclass, replace
import inspect
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, cast
import warnings
import zipfile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage1.calibrate import (
    SensorCalibrationParams,
    apply_calibration_to_measurements,
    pool_calibration_dicts,
    train_model_on_episodes,
)
from stage1.geo import LocalNEUFrame, lla_to_ecef
from stage1.ingest import (
    SENSOR_ID_ALIASES,
    compute_scenario_origin,
    discover_episodes,
    ingest_episode,
    parse_sensor_filename,
    select_test_episodes,
    split_labeled_episodes,
)
from stage1.models import (
    CanonicalMeasurement,
    DatasetSplit,
    EpisodeDescriptor,
    FriendlyUASPriors,
    GroundTruthTrack,
    IngestedEpisode,
    IngestionMode,
    MeasurementType,
    TrainedModelArtifact,
)
from stage2.preprocess import (
    PreprocessConfig,
    normalize_friendly_serial,
    prune_low_utility_outliers,
    sanitize_and_harmonize,
    score_and_mask_clutter,
)
from stage3.attributes import (
    CLASSIFICATION_ENUM,
    FREQ_BAND_ENUM,
    IDENTITY_ENUM,
    PROTOCOL_ENUM,
    SERIAL_NUMBER_ENUM,
    UAV_MODEL_ENUM,
)
from stage3.postprocess import (
    PostprocessConfig,
    PostprocessReport,
    TrackFragment,
    postprocess_tracks,
    write_postprocess_report,
)
from stage3.tracker import (
    MultiTargetTracker,
    SampledTrackState,
    TrackerConfig,
    group_measurements_into_scans,
)
import stage4.evaluate as s4_eval
import stage4.exporter as s4_export
import stage4.plot_tracks as s4_plots


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays, Paths, and non-finite floats for strict JSON output."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        try:
            return _sanitize_for_json(obj.to_dict())
        except TypeError:
            pass
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_sanitize_for_json(v) for v in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        return _sanitize_for_json(asdict(obj))
    return obj


def _json_dumps(payload: Any) -> str:
    return json.dumps(_sanitize_for_json(payload), indent=2)


def _clone_measurements(measurements: Sequence[CanonicalMeasurement]) -> List[CanonicalMeasurement]:
    """Deep-copy mutable arrays, metadata dicts, and flag lists on CanonicalMeasurement before Stage 2 mutation."""
    cloned: List[CanonicalMeasurement] = []
    for m in measurements:
        fields = dict(m.__dict__)
        fields["z"] = m.z.copy()
        fields["sensor_neu"] = m.sensor_neu.copy()
        if "sensor_lla" in fields and fields["sensor_lla"] is not None:
            fields["sensor_lla"] = fields["sensor_lla"].copy()
        if "R" in fields and fields["R"] is not None:
            fields["R"] = fields["R"].copy()
        if "reported_stds" in fields and fields["reported_stds"] is not None:
            fields["reported_stds"] = fields["reported_stds"].copy()
        if "preprocess_flags" in fields and fields["preprocess_flags"] is not None:
            fields["preprocess_flags"] = list(fields["preprocess_flags"])
        if "metadata" in fields and isinstance(fields["metadata"], dict):
            fields["metadata"] = dict(fields["metadata"])
        cloned.append(CanonicalMeasurement(**fields))
    return cloned


def _is_pre_cleaning_enabled(args: argparse.Namespace) -> bool:
    """Resolve master Stage 2 preprocessing data-cleaning state from CLI flags."""
    if bool(getattr(args, "disable_pre_cleaning", False)):
        return False
    return bool(getattr(args, "pre_cleaning", True))


def _is_post_cleaning_enabled(args: argparse.Namespace) -> bool:
    """Resolve master Stage 3.5 postprocessing track-cleaning state from CLI flags."""
    if bool(getattr(args, "disable_post_cleaning", False)) or bool(
        getattr(args, "disable_track_postprocess", False)
    ):
        return False
    return bool(getattr(args, "post_cleaning", True))


def _sensor_channel_key(team: str, sensor_id: str) -> str:
    t_clean = (team or "UNK").strip().upper()
    s_raw = (sensor_id or "UNK").strip().upper()
    s_canon = SENSOR_ID_ALIASES.get(s_raw, s_raw)
    return f"{t_clean}_{s_canon}"


def _measurement_sensor_key(meas: CanonicalMeasurement) -> str:
    return _sensor_channel_key(meas.team, meas.canonical_sensor_id or meas.sensor_id)


def _project_measurement_to_3d_neu(
    meas: CanonicalMeasurement,
) -> Optional[Tuple[float, float, float]]:
    """Project spatial CanonicalMeasurement into (n_m, e_m, u_m) for 4D space-time clustering metrics."""
    mt = meas.meas_type
    if mt in (MeasurementType.METADATA_ONLY, MeasurementType.BEARING_1D) or meas.z.size < 2:
        return None
    if not np.all(np.isfinite(meas.z[:2])):
        return None
    if mt in (
        MeasurementType.POS_3D,
        MeasurementType.POS_3D_VEL_3D,
        MeasurementType.POS_3D_VEL_2D,
    ):
        if meas.z.size < 3 or not np.isfinite(meas.z[2]):
            return None
        n_m, e_m, u_m = float(meas.z[0]), float(meas.z[1]), float(meas.z[2])
    elif mt == MeasurementType.POS_2D:
        n_m, e_m, u_m = float(meas.z[0]), float(meas.z[1]), 0.0
    elif mt in (MeasurementType.SPHERICAL_3D, MeasurementType.POLAR_2D):
        if meas.sensor_neu.size < 3 or not np.all(np.isfinite(meas.sensor_neu[:3])):
            return None
        rng, az = float(meas.z[0]), float(meas.z[1])
        if rng <= 0.0 or rng > 100_000.0:
            return None
        if mt == MeasurementType.SPHERICAL_3D and meas.z.size >= 3 and np.isfinite(meas.z[2]):
            el = float(meas.z[2])
            r_h = rng * math.cos(el)
            n_m = float(meas.sensor_neu[0] + r_h * math.cos(az))
            e_m = float(meas.sensor_neu[1] + r_h * math.sin(az))
            u_m = float(meas.sensor_neu[2] + rng * math.sin(el))
        else:
            n_m = float(meas.sensor_neu[0] + rng * math.cos(az))
            e_m = float(meas.sensor_neu[1] + rng * math.sin(az))
            u_m = float(meas.sensor_neu[2])
    else:
        return None

    if not (math.isfinite(n_m) and math.isfinite(e_m) and math.isfinite(u_m)):
        return None
    if math.hypot(n_m, e_m) > 500_000.0 or abs(u_m) > 100_000.0:
        return None
    return (n_m, e_m, u_m)


def _compute_spacetime_clustering_metrics(
    measurements: Sequence[CanonicalMeasurement],
    *,
    k_nn: int = 10,
    v_ref_mps: float = 12.0,
    cluster_eps_m: float = 120.0,
    cluster_min_samples: int = 8,
    max_eval_pts: int = 20_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute 4D space-time [n_m, e_m, u_m, v_ref * t_rel_s] clustering metrics before vs. after
    Stage 2 data cleaning:
      - median_knn_4d_m, mean_knn_4d_m, p95_knn_4d_m (lower = tighter trajectory clusters)
      - hopkins_4d in [0, 1] (higher -> 1.0 = stronger cluster tendency)
      - dense_cluster_frac in [0, 1] (fraction of detections with >=8 neighbors within 120 m)
    """
    coords: List[Tuple[float, float, float, int]] = []
    for m in measurements:
        if m.is_quarantined or (m.state and m.state.strip().lower() == "lost"):
            continue
        if m.timestamp_ns <= 0:
            continue
        proj = _project_measurement_to_3d_neu(m)
        if proj is not None:
            coords.append((proj[0], proj[1], proj[2], int(m.timestamp_ns)))

    n_total = len(coords)
    if n_total < 4:
        return {
            "n_spatial_points": int(n_total),
            "median_knn_4d_m": None,
            "mean_knn_4d_m": None,
            "p95_knn_4d_m": None,
            "hopkins_4d": None,
            "dense_cluster_frac": None,
        }

    t0_ns = min(c[3] for c in coords)
    pts_all = np.array(
        [[c[0], c[1], c[2], v_ref_mps * ((c[3] - t0_ns) * 1e-9)] for c in coords],
        dtype=np.float64,
    )

    if n_total > max_eval_pts:
        rng_sub = np.random.default_rng(seed)
        sub_idx = np.sort(rng_sub.choice(n_total, size=max_eval_pts, replace=False))
        pts = pts_all[sub_idx]
    else:
        pts = pts_all

    n_pts = len(pts)
    k_eff = max(1, min(k_nn, n_pts - 1))
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=k_eff + 1)
    mean_per_pt = np.mean(dists[:, 1:], axis=1) if k_eff > 1 else dists[:, 1]
    med_knn = float(np.median(mean_per_pt))
    mean_knn = float(np.mean(mean_per_pt))
    p95_knn = float(np.quantile(mean_per_pt, 0.95))

    nbr_counts = np.asarray(tree.query_ball_point(pts, r=cluster_eps_m, return_length=True))
    eff_min_samples = min(cluster_min_samples, max(2, n_pts // 3))
    dense_frac = float(np.mean(nbr_counts >= eff_min_samples))

    hopkins_val: Optional[float] = None
    if n_pts >= 20:
        rng = np.random.default_rng(seed)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = hi - lo
        active = span > 1e-9
        if np.any(active):
            pts_a = pts[:, active]
            lo_a, hi_a = lo[active], hi[active]
            d_eff = int(pts_a.shape[1])
            kd_a = tree if bool(np.all(active)) else cKDTree(pts_a)
            m_q = int(min(200, max(20, int(0.10 * n_pts)), n_pts // 2))
            h_trials: List[float] = []
            for _ in range(3):
                q_idx = rng.choice(n_pts, size=m_q, replace=False)
                w_d, _ = kd_a.query(pts_a[q_idx], k=2)
                w = w_d[:, 1]
                u_pts = rng.uniform(lo_a, hi_a, size=(m_q, d_eff))
                u_d = kd_a.query(u_pts, k=1)[0]
                scale = max(float(np.median(u_d)), float(np.median(w)), 1e-12)
                us = float(np.sum((u_d / scale) ** d_eff))
                ws = float(np.sum((w / scale) ** d_eff))
                if (us + ws) > 0.0:
                    h_trials.append(us / (us + ws))
            if h_trials:
                hopkins_val = float(np.mean(h_trials))

    return {
        "n_spatial_points": int(n_total),
        "median_knn_4d_m": round(med_knn, 3),
        "mean_knn_4d_m": round(mean_knn, 3),
        "p95_knn_4d_m": round(p95_knn, 3),
        "hopkins_4d": round(hopkins_val, 4) if hopkins_val is not None else None,
        "dense_cluster_frac": round(dense_frac, 4),
    }


def _summarize_sensor_cleaning_effect(
    episode: IngestedEpisode,
    raw_measurements: Sequence[CanonicalMeasurement],
    cleaned_measurements: Sequence[CanonicalMeasurement],
    trk_cfg: TrackerConfig,
) -> Dict[str, Any]:
    """
    Compare discovered/ingested input sensor channels against active kinematic sensor channels
    entering Stage 3 after Stage 2 preprocessing, detailing removed and range-downgraded sensors.
    """
    discovered_sensors: Set[str] = set()
    desc = getattr(episode, "descriptor", None)
    for member in getattr(desc, "sensor_members", ()) or ():
        fname = Path(str(member)).name
        try:
            s_meta = parse_sensor_filename(fname)
            discovered_sensors.add(_sensor_channel_key(s_meta.team, s_meta.canonical_sensor_id))
        except Exception:
            parts = fname.split("_")
            if len(parts) >= 2:
                discovered_sensors.add(_sensor_channel_key(parts[0], parts[1]))

    raw_counts: Dict[str, int] = {}
    raw_quarantined: Set[str] = set()
    raw_kinematic: Set[str] = set()
    for m in raw_measurements:
        sk = _measurement_sensor_key(m)
        discovered_sensors.add(sk)
        raw_counts[sk] = raw_counts.get(sk, 0) + 1
        if m.is_quarantined:
            raw_quarantined.add(sk)
        is_lost = bool(m.state and m.state.strip().lower() == "lost")
        if not is_lost and m.meas_type != MeasurementType.METADATA_ONLY and m.z.size > 0:
            raw_kinematic.add(sk)

    active_kinematic_after: Set[str] = set()
    downgraded_const_range_sensors: Set[str] = set()
    alt0_downcast_sensors: Set[str] = set()
    after_counts: Dict[str, int] = {}

    for m in cleaned_measurements:
        sk = _measurement_sensor_key(m)
        flags = getattr(m, "preprocess_flags", ()) or ()
        if "placeholder_const_range_downgraded" in flags:
            downgraded_const_range_sensors.add(sk)
        if "alt0_cyber_rf_downcast_pos2d" in flags:
            alt0_downcast_sensors.add(sk)

        is_lost = bool(m.state and m.state.strip().lower() == "lost")
        if is_lost or m.meas_type == MeasurementType.METADATA_ONLY or m.z.size == 0:
            continue
        if m.is_quarantined and not trk_cfg.use_quarantined_for_kinematics:
            continue
        active_kinematic_after.add(sk)
        after_counts[sk] = after_counts.get(sk, 0) + 1

    removed_sensors: Dict[str, str] = {}
    for sk in sorted(discovered_sensors):
        if sk in active_kinematic_after:
            continue
        if sk not in raw_counts:
            removed_sensors[sk] = "empty_or_unusable_at_ingest"
        elif sk in raw_quarantined and not trk_cfg.use_quarantined_for_kinematics:
            removed_sensors[sk] = "quarantined_fusion_node"
        elif sk not in raw_kinematic:
            removed_sensors[sk] = "metadata_or_lost_only"
        else:
            removed_sensors[sk] = "all_rows_pruned_by_cleaning"

    return {
        "input_sensors_total": int(len(discovered_sensors)),
        "input_sensors_active_after_cleaning": int(len(active_kinematic_after)),
        "input_sensors_removed_count": int(len(removed_sensors)),
        "input_sensors_removed": removed_sensors,
        "sensors_const_range_downgraded_count": int(len(downgraded_const_range_sensors)),
        "sensors_const_range_downgraded": sorted(downgraded_const_range_sensors),
        "sensors_alt0_downcast_pos2d": sorted(alt0_downcast_sensors),
        "active_sensor_row_counts": {k: int(after_counts[k]) for k in sorted(after_counts)},
    }


def _extract_friendly_serials(friendly_priors: Optional[Any]) -> Set[str]:
    """Extract whitespace-normalized uppercase serial strings from FriendlyUASPriors / FriendDroneList."""
    serials: Set[str] = set()
    if friendly_priors is None:
        return serials

    ignored = {"", "unknown", "not applicable", "n/a", "na", "none", "null", "nan", "-"}

    def _add(raw_val: Any) -> None:
        if raw_val is None or isinstance(raw_val, bool):
            return
        sn = normalize_friendly_serial(raw_val).strip("\"'").strip()
        if len(sn) >= 4 and sn.lower() not in ignored:
            serials.add(sn.upper())

    def _iter_items(val: Any) -> Iterable[Any]:
        if val is None or isinstance(val, bool):
            return ()
        if isinstance(val, (str, bytes, Mapping)):
            return (val,)
        if isinstance(val, Iterable):
            return val
        return (val,)

    def _harvest(node: Any) -> None:
        if node is None or isinstance(node, bool):
            return
        if isinstance(node, str):
            _add(node)
            return
        if isinstance(node, Mapping):
            for raw_k, val in node.items():
                if val is None or isinstance(val, bool):
                    continue
                k = str(raw_k).strip().lower()
                if any(tok in k for tok in ("entr", "record", "row", "drone", "item", "platform_list")):
                    for sub in _iter_items(val):
                        _harvest(sub)
                elif "serial" in k or k in {"sn", "sns", "uas_id", "drone_id"}:
                    for sub in _iter_items(val):
                        _add(sub)
            return
        if is_dataclass(node) and not isinstance(node, type):
            _harvest({f.name: getattr(node, f.name) for f in dataclasses.fields(node)})
            return
        if isinstance(node, (set, frozenset, list, tuple)):
            for item in node:
                _harvest(item)
            return
        if hasattr(node, "__dict__") and not isinstance(node, type):
            _harvest(vars(node))

    _harvest(friendly_priors)
    return serials


def _partition_scans_homogeneous(
    raw_scans: Sequence[Tuple[int, List[CanonicalMeasurement]]],
    boundary_timestamps_ns: Optional[Sequence[int]] = None,
) -> List[Tuple[int, List[CanonicalMeasurement]]]:
    """
    Functional Spec §3 Algorithm 3 & Tech Suite §4.4:
      1. Group detections within 25 ms strictly inside
         (scenario_id, iteration_id, team_upper, canonical_sensor_id, meas_type, is_quarantined).
      2. Ensure at most one occurrence of any non-empty raw_object_id per sub-scan so 1-to-1 JPDA
         never drops duplicate same-target detections within a micro-window.
      3. When --time-interpolation is enabled, additionally slice scans at 100 ms grid boundaries
         (and fixed-lag smoothing horizon boundaries).
    """
    boundaries = sorted(set(int(t) for t in boundary_timestamps_ns)) if boundary_timestamps_ns else []
    n_bounds = len(boundaries)
    b_ptr = 0

    refined: List[Tuple[int, List[CanonicalMeasurement]]] = []

    for _, batch in raw_scans:
        if not batch:
            continue
        ordered = sorted(batch, key=lambda m: m.timestamp_ns)

        if n_bounds > 0:
            while b_ptr < n_bounds and boundaries[b_ptr] < ordered[0].timestamp_ns:
                b_ptr += 1

            time_slices: List[List[CanonicalMeasurement]] = []
            cur_slice: List[CanonicalMeasurement] = []
            local_b = b_ptr

            for m in ordered:
                while local_b < n_bounds and m.timestamp_ns > boundaries[local_b]:
                    if cur_slice:
                        time_slices.append(cur_slice)
                        cur_slice = []
                    local_b += 1
                cur_slice.append(m)
            if cur_slice:
                time_slices.append(cur_slice)
        else:
            time_slices = [ordered]

        for sl in time_slices:
            by_channel: Dict[
                Tuple[Optional[int], Optional[int], str, str, str, bool],
                List[CanonicalMeasurement],
            ] = {}
            for m in sl:
                canon_id = (
                    m.canonical_sensor_id
                    or SENSOR_ID_ALIASES.get(m.sensor_id.upper(), m.sensor_id.upper())
                ).upper()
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
                buckets: List[List[CanonicalMeasurement]] = []
                seen_ids: List[set[str]] = []
                for m in grp:
                    obj_id = (m.raw_object_id or "").strip() if getattr(m, "raw_object_id", None) else ""
                    placed = False
                    for idx, bkt in enumerate(buckets):
                        if not obj_id or obj_id not in seen_ids[idx]:
                            bkt.append(m)
                            if obj_id:
                                seen_ids[idx].add(obj_id)
                            placed = True
                            break
                    if not placed:
                        buckets.append([m])
                        seen_ids.append({obj_id} if obj_id else set())

                for bkt in buckets:
                    sub_scans.append((bkt[0].timestamp_ns, bkt))

            sub_scans.sort(key=lambda item: item[0])
            refined.extend(sub_scans)

    refined.sort(key=lambda item: item[0])
    return refined


def _extract_inherited_geoid_undulation_same_scenario(
    cal_params: Dict[str, SensorCalibrationParams],
    is_same_scenario: bool,
) -> Optional[float]:
    if not is_same_scenario:
        return None
    recorded = [float(p.geoid_undulation_m) for p in cal_params.values() if p.geoid_undulation_m is not None]
    if not recorded:
        return None
    if max(recorded) - min(recorded) > 1.0:
        return None
    return float(pd.Series(recorded).median())


def _validate_loaded_cal_msl_consistency(
    cal_params: Dict[str, SensorCalibrationParams],
    apply_msl_to_wgs84: bool,
    geoid_undulation_used_m: float,
    *,
    same_scenario_cal: bool = True,
    geoid_resolution_source: str = "",
) -> None:
    recorded_msl = [p.msl_harmonized for p in cal_params.values() if p.msl_harmonized is not None]
    if recorded_msl and any(flag != apply_msl_to_wgs84 for flag in recorded_msl):
        warnings.warn(
            f"Loaded calibration parameters were fit with apply_msl_to_wgs84={recorded_msl[0]}, "
            f"but current run uses apply_msl_to_wgs84={apply_msl_to_wgs84}. Vertical biases may be shifted!",
            RuntimeWarning,
        )

    unresolved_sources = {
        "disabled",
        "fallback_zero_missing_proj_grid",
        "not_needed_all_ellipsoidal",
    }
    if not same_scenario_cal or geoid_resolution_source in unresolved_sources:
        return

    recorded_und = [float(p.geoid_undulation_m) for p in cal_params.values() if p.geoid_undulation_m is not None]
    if (
        apply_msl_to_wgs84
        and recorded_und
        and (max(recorded_und) - min(recorded_und) <= 1.0)
        and abs(float(pd.Series(recorded_und).median()) - geoid_undulation_used_m) > 1.0
    ):
        warnings.warn(
            f"Loaded calibration geoid undulation ({pd.Series(recorded_und).median():+.2f} m) "
            f"differs from current episode ({geoid_undulation_used_m:+.2f} m) by > 1.0 m.",
            RuntimeWarning,
        )


def _gt_grid_bounds(gt_tracks: Sequence[GroundTruthTrack]) -> Optional[Tuple[int, int]]:
    starts: List[int] = []
    ends: List[int] = []
    for gt in gt_tracks:
        if gt.raw_start_ts_ns is not None and gt.raw_end_ts_ns is not None:
            starts.append(int(gt.raw_start_ts_ns))
            ends.append(int(gt.raw_end_ts_ns))
        elif not gt.df.empty:
            starts.append(int(gt.df["timestamp_ns"].iloc[0]))
            ends.append(int(gt.df["timestamp_ns"].iloc[-1]))
    if not starts:
        return None
    return min(starts), max(ends)


def _coerce_cal_dict(raw_map: Any) -> Dict[str, SensorCalibrationParams]:
    if not raw_map or not isinstance(raw_map, dict):
        return {}
    out: Dict[str, SensorCalibrationParams] = {}
    for k, v in raw_map.items():
        if isinstance(v, SensorCalibrationParams):
            out[str(k)] = v
        elif isinstance(v, dict):
            out[str(k)] = SensorCalibrationParams.from_dict(v)
    return out


def _select_calibration_for_scenario(
    artifact: TrainedModelArtifact,
    scenario_id: int,
) -> Tuple[Dict[str, SensorCalibrationParams], bool]:
    per_scen = getattr(artifact, "per_scenario_cal_params", None) or {}
    scen_entry = per_scen.get(scenario_id)
    if scen_entry is None:
        scen_entry = per_scen.get(str(scenario_id))
    if scen_entry is None:
        scen_entry = per_scen.get(f"scenario_{scenario_id}")
    scen_cal = _coerce_cal_dict(scen_entry)
    global_cal = _coerce_cal_dict(getattr(artifact, "global_cal_params", None))

    noise_only_global: Dict[str, SensorCalibrationParams] = {}
    for gk, gp in global_cal.items():
        noise_only_global[gk] = replace(
            gp,
            apply_clock_offset=False,
            apply_bias=[False] * len(gp.bias),
            geoid_undulation_m=None,
        )

    if scen_cal:
        merged = dict(noise_only_global)
        merged.update(scen_cal)
        has_scen_geoid = any(p.geoid_undulation_m is not None for p in scen_cal.values())
        return merged, has_scen_geoid

    return noise_only_global, False


def _extract_dataclass_overrides(
    artifact: Optional[TrainedModelArtifact],
    attr_names: Sequence[str],
    cls: Any,
) -> Dict[str, Any]:
    if artifact is None or not hasattr(cls, "__dataclass_fields__"):
        return {}
    valid_fields = set(cls.__dataclass_fields__.keys())
    for name in attr_names:
        sub = getattr(artifact, name, None)
        if sub is None:
            continue
        if isinstance(sub, cls):
            return {k: getattr(sub, k) for k in valid_fields}
        if is_dataclass(sub) and not isinstance(sub, type):
            return {k: v for k, v in asdict(sub).items() if k in valid_fields}
        if isinstance(sub, dict):
            return {k: v for k, v in sub.items() if k in valid_fields}
    return {}


def _set_first_matching_field(
    kw: Dict[str, Any],
    valid_fields: Set[str],
    candidates: Sequence[str],
    value: Any,
) -> None:
    for name in candidates:
        if name in valid_fields:
            kw[name] = value
            return


def _build_preprocess_config(
    artifact: Optional[TrainedModelArtifact],
    args: argparse.Namespace,
    eff_geoid_m: Optional[float],
) -> PreprocessConfig:
    """
    Construct v3.2 PreprocessConfig for CLI runs:
    - When `--pre-cleaning` is active (default), enables domain gate, placeholder camera downgrade,
      alt=0 Cyber/RF POS_2D downcast, exact deduplication, frozen-hold R-inflation, and Pass C
      low-utility outlier pruning (unless individually disabled via `--disable-domain-gate` or
      `--disable-utility-pruning`).
    - When `--no-pre-cleaning` (or `--disable-pre-cleaning`) is passed, disables all v3.2 Stage 2
      data-cleaning passes for direct A/B baseline comparison while retaining core coordinate/MSL
      harmonization.
    """
    valid_fields = set(PreprocessConfig.__dataclass_fields__.keys())
    kw = _extract_dataclass_overrides(
        artifact,
        ("preprocess_cfg", "preprocess_config"),
        PreprocessConfig,
    )
    pre_clean_on = _is_pre_cleaning_enabled(args)

    _set_first_matching_field(
        kw, valid_fields, ("apply_msl_to_wgs84",), not getattr(args, "disable_msl_harmonization", False)
    )
    _set_first_matching_field(kw, valid_fields, ("geoid_undulation_m",), eff_geoid_m)
    _set_first_matching_field(
        kw, valid_fields, ("enable_static_clutter_map",), not getattr(args, "disable_static_clutter_map", False)
    )
    _set_first_matching_field(
        kw, valid_fields, ("drop_lost_state",), not getattr(args, "preserve_lost_cues", False)
    )
    _set_first_matching_field(
        kw, valid_fields, ("drop_quarantined",), bool(getattr(args, "drop_quarantined", False))
    )

    eff_domain_gate = pre_clean_on and (not bool(getattr(args, "disable_domain_gate", False)))
    eff_utility_pruning = pre_clean_on and (not bool(getattr(args, "disable_utility_pruning", False)))

    _set_first_matching_field(kw, valid_fields, ("enable_domain_gate",), eff_domain_gate)
    _set_first_matching_field(
        kw, valid_fields, ("domain_max_range_m", "max_range_m"), float(getattr(args, "max_range_m", 5000.0))
    )
    _set_first_matching_field(
        kw, valid_fields, ("domain_min_alt_m", "min_alt_m"), float(getattr(args, "min_alt_m", -50.0))
    )
    _set_first_matching_field(
        kw, valid_fields, ("domain_max_alt_m", "max_alt_m"), float(getattr(args, "max_alt_m", 1000.0))
    )
    _set_first_matching_field(
        kw, valid_fields, ("domain_max_speed_mps", "max_speed_mps"), float(getattr(args, "max_speed_mps", 60.0))
    )
    _set_first_matching_field(kw, valid_fields, ("enable_utility_pruning",), eff_utility_pruning)
    _set_first_matching_field(
        kw, valid_fields, ("force_swap_lat_lon", "swap_lat_lon"), bool(getattr(args, "swap_lat_lon", False))
    )
    _set_first_matching_field(kw, valid_fields, ("downgrade_placeholder_const_range",), pre_clean_on)
    _set_first_matching_field(kw, valid_fields, ("downcast_alt0_cyber_rf",), pre_clean_on)
    _set_first_matching_field(kw, valid_fields, ("enable_exact_dedup",), pre_clean_on)
    _set_first_matching_field(kw, valid_fields, ("enable_frozen_hold_tagging",), pre_clean_on)

    return PreprocessConfig(**{k: v for k, v in kw.items() if k in valid_fields})


def _build_tracker_config(
    artifact: Optional[TrainedModelArtifact],
    args: argparse.Namespace,
    conf_threshold: float,
    is_labeled_split: bool,
) -> TrackerConfig:
    kw = _extract_dataclass_overrides(
        artifact,
        ("tracker_cfg", "tracker_config"),
        TrackerConfig,
    )
    time_interp = bool(getattr(args, "time_interpolation", False))
    post_clean_on = _is_post_cleaning_enabled(args)
    smoothing_arg = str(getattr(args, "smoothing", "none"))
    kw["smoothing_mode"] = (
        smoothing_arg
        if (time_interp and not post_clean_on)
        else ("none" if not time_interp else smoothing_arg)
    )
    kw["smoothing_lag_s"] = float(getattr(args, "lag_s", 2.0))
    kw["smooth_attributes"] = not bool(getattr(args, "causal_attributes", False))
    kw["retroactive_confirm_export"] = bool(getattr(args, "retroactive_confirm", False))
    if "conf_threshold" in TrackerConfig.__dataclass_fields__:
        kw["conf_threshold"] = (
            min(float(conf_threshold), 0.05) if is_labeled_split else float(conf_threshold)
        )

    for field_name, field_obj in TrackerConfig.__dataclass_fields__.items():
        if field_name in kw and isinstance(kw[field_name], dict):
            ann = field_obj.type
            if isinstance(ann, str):
                nested_cls = None
                for candidate in ("IMMConfig", "IMMUKFConfig", "ImmConfig"):
                    try:
                        import stage3.imm_ukf as imm_mod
                        nested_cls = getattr(imm_mod, candidate, None)
                        if nested_cls and is_dataclass(nested_cls):
                            break
                    except ImportError:
                        pass
                if nested_cls and is_dataclass(nested_cls):
                    nested_valid = {f.name for f in nested_cls.__dataclass_fields__.values()}
                    filtered = {k: v for k, v in kw[field_name].items() if k in nested_valid}
                    try:
                        kw[field_name] = nested_cls(**filtered)
                    except Exception:
                        pass

    return TrackerConfig(**kw)


def _build_postprocess_config(
    artifact: Optional[TrainedModelArtifact],
    args: argparse.Namespace,
    trk_cfg: Optional[TrackerConfig] = None,
    friendly_serials: Iterable[str] = (),
) -> PostprocessConfig:
    """
    Build Stage 3.5 PostprocessConfig from artifact defaults + v3.2 CLI flags + FriendDroneList serials.
    When `--no-post-cleaning` is set, also zeroes stitching & short-track pruning thresholds so any
    downstream caller (such as `train_model_on_episodes`) behaves as a no-op pass-through.
    """
    valid_fields = set(PostprocessConfig.__dataclass_fields__.keys())
    kw = _extract_dataclass_overrides(
        artifact,
        ("postprocess_cfg", "postprocess_config"),
        PostprocessConfig,
    )
    post_clean_on = _is_post_cleaning_enabled(args)

    _set_first_matching_field(
        kw,
        valid_fields,
        ("enabled", "enable_track_postprocess", "enable_postprocess"),
        post_clean_on,
    )
    if post_clean_on:
        _set_first_matching_field(
            kw, valid_fields, ("stitch_max_gap_s", "max_gap_s"), float(getattr(args, "stitch_max_gap_s", 15.0))
        )
        _set_first_matching_field(
            kw, valid_fields, ("stitch_max_overlap_s", "max_overlap_s"), float(getattr(args, "stitch_max_overlap_s", 1.5))
        )
        _set_first_matching_field(
            kw, valid_fields, ("stitch_max_dist_m", "max_dist_m"), float(getattr(args, "stitch_max_dist_m", 450.0))
        )
        _set_first_matching_field(
            kw, valid_fields, ("stitch_fit_rmse_m", "fit_rmse_m", "max_fit_rmse_m"), float(getattr(args, "stitch_fit_rmse_m", 45.0))
        )
        _set_first_matching_field(
            kw, valid_fields, ("post_smooth_stitched", "joint_smooth_stitched", "refit_stitched"), bool(getattr(args, "post_smooth_stitched", False))
        )
        _set_first_matching_field(
            kw, valid_fields, ("min_track_duration_s", "min_duration_s"), float(getattr(args, "min_track_duration_s", 4.0))
        )
        _set_first_matching_field(
            kw, valid_fields, ("min_track_hits", "min_hits"), int(getattr(args, "min_track_hits", 4))
        )
    else:
        _set_first_matching_field(kw, valid_fields, ("stitch_max_gap_s", "max_gap_s"), 0.0)
        _set_first_matching_field(kw, valid_fields, ("stitch_max_overlap_s", "max_overlap_s"), 0.0)
        _set_first_matching_field(kw, valid_fields, ("stitch_max_dist_m", "max_dist_m"), 0.0)
        _set_first_matching_field(kw, valid_fields, ("post_smooth_stitched", "joint_smooth_stitched", "refit_stitched"), False)
        _set_first_matching_field(kw, valid_fields, ("min_track_duration_s", "min_duration_s"), 0.0)
        _set_first_matching_field(kw, valid_fields, ("min_track_hits", "min_hits"), 1)

    _set_first_matching_field(
        kw,
        valid_fields,
        ("friendly_serials",),
        frozenset(friendly_serials),
    )
    if trk_cfg is not None:
        _set_first_matching_field(
            kw, valid_fields, ("class_conf_threshold",), float(trk_cfg.class_conf_threshold)
        )
        _set_first_matching_field(
            kw, valid_fields, ("id_conf_threshold",), float(trk_cfg.id_conf_threshold)
        )
        _set_first_matching_field(
            kw, valid_fields, ("max_export_cov_trace_m2",), float(trk_cfg.max_export_cov_trace_m2)
        )
        _set_first_matching_field(
            kw, valid_fields, ("clutter_suppress_threshold",), float(trk_cfg.clutter_suppress_threshold)
        )
    return PostprocessConfig(**{k: v for k, v in kw.items() if k in valid_fields})


def _compute_campaign_origin_prior(
    episodes: Sequence[IngestedEpisode],
) -> Optional[Tuple[float, float, float]]:
    lats: List[float] = []
    lons: List[float] = []
    alts: List[float] = []
    for ep in episodes:
        fr = getattr(ep, "frame", None)
        if fr is None:
            continue
        lat0 = getattr(fr, "origin_lat_deg", getattr(fr, "lat0_deg", getattr(fr, "lat0", None)))
        lon0 = getattr(fr, "origin_lon_deg", getattr(fr, "lon0_deg", getattr(fr, "lon0", None)))
        alt0 = getattr(fr, "origin_alt_m", getattr(fr, "alt0_m", getattr(fr, "alt0", 0.0)))
        if lat0 is not None and lon0 is not None and np.isfinite(float(lat0)) and np.isfinite(float(lon0)):
            lats.append(float(lat0))
            lons.append(float(lon0))
            alts.append(float(alt0) if (alt0 is not None and np.isfinite(float(alt0))) else 0.0)
    if not lats:
        return None
    return (
        float(np.median(lats)),
        float(np.median(lons)),
        float(np.median(alts)),
    )


def _extract_origin_prior_from_artifact(
    artifact: Optional[TrainedModelArtifact],
) -> Optional[Tuple[float, float, float]]:
    if artifact is None:
        return None
    for attr in ("train_origin_lla_prior", "origin_lla_prior", "campaign_origin_lla"):
        val = getattr(artifact, attr, None)
        if isinstance(val, (tuple, list)) and len(val) >= 2:
            try:
                lat0 = float(val[0])
                lon0 = float(val[1])
                alt0 = float(val[2]) if len(val) >= 3 and val[2] is not None else 0.0
                if math.isfinite(lat0) and math.isfinite(lon0):
                    return (lat0, lon0, alt0 if math.isfinite(alt0) else 0.0)
            except (TypeError, ValueError):
                pass
    return None


def _attach_origin_prior_to_artifact(
    artifact: TrainedModelArtifact,
    origin_prior: Optional[Tuple[float, float, float]],
) -> TrainedModelArtifact:
    if origin_prior is None:
        return artifact
    if is_dataclass(artifact) and "train_origin_lla_prior" in getattr(artifact, "__dataclass_fields__", {}):
        current = getattr(artifact, "train_origin_lla_prior", None)
        if current is None:
            try:
                return replace(artifact, train_origin_lla_prior=origin_prior)
            except Exception:
                pass
    return artifact


def _invoke_prune_low_utility_outliers(
    measurements: List[CanonicalMeasurement],
    *,
    pre_cfg: PreprocessConfig,
    pre_report: Any,
    frame: LocalNEUFrame,
    friendly_serials: Set[str],
) -> Tuple[List[CanonicalMeasurement], Any, Dict[str, Any]]:
    """
    Invoke Stage 2 Pass C (`prune_low_utility_outliers`) forwarding all `utility_*` thresholds
    from `PreprocessConfig` and updating `pre_report.dropped_counts` with separate keys for
    statistical outliers (`low_utility_outlier`) vs. hard-invalid/duplicate rows
    (`pass_c_hard_invalid_or_dup`).
    """
    n_before = len(measurements)
    pruned_meas, util_stats = prune_low_utility_outliers(
        measurements,
        frame=frame,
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
    n_after = len(pruned_meas)
    total_pass_c_removed = int(max(n_before - n_after, 0))
    dropped_stat_outliers = int(util_stats.get("dropped_low_utility_outliers", 0))
    dropped_hard_invalid = int(util_stats.get("dropped_hard_invalid", 0))
    dropped_pass_c_other = int(
        max(total_pass_c_removed - dropped_stat_outliers - dropped_hard_invalid, 0)
    )

    if hasattr(pre_report, "utility_pruning_stats"):
        pre_report.utility_pruning_stats = dict(util_stats)
    if hasattr(pre_report, "output_events"):
        pre_report.output_events = n_after
    if hasattr(pre_report, "dropped_counts") and isinstance(pre_report.dropped_counts, dict):
        if dropped_stat_outliers > 0:
            pre_report.dropped_counts["low_utility_outlier"] = (
                int(pre_report.dropped_counts.get("low_utility_outlier", 0))
                + dropped_stat_outliers
            )
        if dropped_hard_invalid > 0:
            pre_report.dropped_counts["pass_c_hard_invalid_or_dup"] = (
                int(pre_report.dropped_counts.get("pass_c_hard_invalid_or_dup", 0))
                + dropped_hard_invalid
            )
        if dropped_pass_c_other > 0:
            pre_report.dropped_counts["pass_c_other"] = (
                int(pre_report.dropped_counts.get("pass_c_other", 0))
                + dropped_pass_c_other
            )

    summary: Dict[str, Any] = {
        **dict(util_stats),
        "enabled": True,
        "input_measurements": int(n_before),
        "retained_measurements": int(n_after),
        "pruned_measurements": int(total_pass_c_removed),
        "dropped_statistical_outliers": int(dropped_stat_outliers),
        "dropped_hard_invalid_or_dup": int(dropped_hard_invalid),
        "dropped_pass_c_other": int(dropped_pass_c_other),
        "friendly_serials_count": int(len(friendly_serials)),
    }
    return pruned_meas, pre_report, summary


def _invoke_postprocess_tracks(
    fragments: Sequence[TrackFragment],
    *,
    post_cfg: PostprocessConfig,
    trk_cfg: TrackerConfig,
    cal_params: Dict[str, SensorCalibrationParams],
    friendly_priors: Optional[FriendlyUASPriors],
    friendly_serials: Set[str],
    frame: LocalNEUFrame,
    time_interpolation: bool,
    grid_timestamps_ns: Optional[Sequence[int]],
) -> Tuple[List[TrackFragment], Any]:
    """
    Invoke Stage 3.5 `postprocess_tracks(...)` matching its declared parameter signature and
    returning `(consolidated_fragments, postprocess_report)`.
    """
    sig = inspect.signature(postprocess_tracks)
    params = sig.parameters

    candidate_kw: Dict[str, Any] = {
        "cfg": post_cfg,
        "config": post_cfg,
        "post_cfg": post_cfg,
        "postprocess_cfg": post_cfg,
        "tracker_cfg": trk_cfg,
        "cal_params": cal_params,
        "friendly_priors": friendly_priors,
        "friendly_serials": friendly_serials,
        "frame": frame,
        "time_interpolation": bool(time_interpolation),
        "grid_timestamps_ns": list(grid_timestamps_ns) if grid_timestamps_ns is not None else None,
    }
    call_kw: Dict[str, Any] = {}
    pos_names = [
        p.name
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    first_param = pos_names[0] if pos_names else ""
    for k, v in candidate_kw.items():
        if k in params and k != first_param:
            call_kw[k] = v

    res = postprocess_tracks(list(fragments), **call_kw)
    if isinstance(res, tuple) and len(res) >= 2:
        surviving_raw, report = list(res[0]), res[1]
    elif isinstance(res, list):
        surviving_raw, report = res, None
    else:
        surviving_raw = list(
            getattr(res, "tracks", getattr(res, "fragments", getattr(res, "surviving_tracks", [])))
        )
        report = getattr(res, "report", res)

    # Guard against standalone unconfirmed non-cooperative fragments that never stitched onto a confirmed track
    confirmed_input_uuids = {
        str(getattr(f, "track_uuid", ""))
        for f in fragments
        if bool(getattr(f, "confirmed", True))
    }
    uuid_map: Mapping[str, str] = getattr(report, "stitched_uuid_map", {}) or {}
    confirmed_root_uuids = set(confirmed_input_uuids)
    for child_uid, root_uid in uuid_map.items():
        if child_uid in confirmed_input_uuids:
            confirmed_root_uuids.add(str(root_uid))

    surviving: List[TrackFragment] = []
    n_unconfirmed_dropped = 0
    for tr_frag in surviving_raw:
        uid = str(getattr(tr_frag, "track_uuid", ""))
        is_conf = bool(getattr(tr_frag, "confirmed", True)) or (uid in confirmed_root_uuids)
        is_coop = bool(getattr(tr_frag, "is_cooperative", False))
        attrs_obj = getattr(tr_frag, "attrs", None)
        sn_str = str(getattr(attrs_obj, "serial_number", "")).strip().upper()
        has_friendly_sn = bool(sn_str and sn_str in friendly_serials)
        if is_conf or is_coop or has_friendly_sn:
            surviving.append(tr_frag)
        else:
            n_unconfirmed_dropped += 1

    if n_unconfirmed_dropped > 0 and report is not None and hasattr(report, "n_short_tracks_dropped"):
        try:
            report.n_short_tracks_dropped = int(report.n_short_tracks_dropped) + n_unconfirmed_dropped
        except Exception:
            pass

    return surviving, report


def _write_postprocess_sidecar(report: Any, out_post_path: Path, fallback_payload: Dict[str, Any]) -> None:
    out_post_path.parent.mkdir(parents=True, exist_ok=True)
    if report is not None and callable(write_postprocess_report):
        try:
            write_postprocess_report(report, out_post_path)
            if out_post_path.is_file():
                return
        except TypeError:
            try:
                write_postprocess_report(out_post_path, report)
                if out_post_path.is_file():
                    return
            except Exception:
                pass
        except Exception:
            pass

    payload = report if report is not None else fallback_payload
    out_post_path.write_text(_json_dumps(payload), encoding="utf-8")


def _sample_passes_export_hygiene(sample: Any, trk_cfg: TrackerConfig) -> bool:
    """Enforce v3.1/v3.2 positional covariance trace and clutter suppression bounds on emitted samples."""
    try:
        cov = s4_export._extract_sample_cov_pos_neu(sample)
        if float(np.trace(cov)) > float(trk_cfg.max_export_cov_trace_m2):
            return False
    except Exception:
        pass
    try:
        attrs = s4_export._extract_sample_attrs(sample)
        clutter_p = getattr(attrs, "clutter_prob", None)
        if clutter_p is not None and float(clutter_p) >= float(trk_cfg.clutter_suppress_threshold):
            return False
    except Exception:
        pass
    return True


def _fragments_to_native_emissions(
    fragments: Sequence[Any],
    trk_cfg: TrackerConfig,
) -> List[Any]:
    """Convert consolidated Stage 3.5 TrackFragments into sorted, trace-bounded native emissions."""
    native_samples: List[Any] = []
    for frag in fragments:
        fn = getattr(frag, "to_native_emissions", None)
        if not callable(fn):
            continue
        sig = inspect.signature(fn)
        kw: Dict[str, Any] = {}
        for k, v in (
            ("class_conf_threshold", trk_cfg.class_conf_threshold),
            ("id_conf_threshold", trk_cfg.id_conf_threshold),
            ("max_export_cov_trace_m2", trk_cfg.max_export_cov_trace_m2),
            ("clutter_suppress_threshold", trk_cfg.clutter_suppress_threshold),
        ):
            if k in sig.parameters:
                kw[k] = v
        emitted = fn(**kw)
        if emitted:
            for smp in emitted:
                if _sample_passes_export_hygiene(smp, trk_cfg):
                    native_samples.append(smp)
    native_samples.sort(key=lambda s: int(getattr(s, "timestamp_ns", 0)))
    return native_samples


def _fragments_to_grid_samples_by_slot(
    fragments: Sequence[Any],
    slot_ts: Sequence[int],
    trk_cfg: TrackerConfig,
) -> Dict[int, List[Any]]:
    """Convert consolidated Stage 3.5 TrackFragments onto 100 ms UTC grid slots."""
    merged_by_slot: Dict[int, List[Any]] = {}
    for frag in fragments:
        fn = getattr(frag, "to_grid_samples_by_slot", None)
        if not callable(fn):
            continue
        sig = inspect.signature(fn)
        kw: Dict[str, Any] = {}
        for k, v in (
            ("class_conf_threshold", trk_cfg.class_conf_threshold),
            ("id_conf_threshold", trk_cfg.id_conf_threshold),
            ("max_export_cov_trace_m2", trk_cfg.max_export_cov_trace_m2),
            ("clutter_suppress_threshold", trk_cfg.clutter_suppress_threshold),
            ("max_coast_s", trk_cfg.max_coast_s),
        ):
            if k in sig.parameters:
                kw[k] = v
        frag_slots = fn(slot_ts, **kw)
        if isinstance(frag_slots, Mapping):
            for slot_idx, items in frag_slots.items():
                if items:
                    valid_items = [it for it in items if _sample_passes_export_hygiene(it, trk_cfg)]
                    if valid_items:
                        merged_by_slot.setdefault(int(slot_idx), []).extend(valid_items)
    return merged_by_slot


def _materialize_template_for_episode(
    desc: EpisodeDescriptor,
    template_dir: Optional[str],
    shared_zf: Optional[zipfile.ZipFile],
    scratch_dir: Path,
) -> Optional[Path]:
    if template_dir:
        cand = Path(template_dir) / desc.submission_filename
        if cand.is_file():
            return cand

    tpl_member = getattr(desc, "template_member", None)
    if not tpl_member:
        return None

    if desc.is_zip:
        zf = shared_zf
        if zf is not None:
            dest = scratch_dir / f"tpl_{desc.episode_id}_{Path(tpl_member).name}"
            with zf.open(tpl_member, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            return dest
        with zipfile.ZipFile(desc.root_path, "r") as local_zf:
            dest = scratch_dir / f"tpl_{desc.episode_id}_{Path(tpl_member).name}"
            with local_zf.open(tpl_member, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            return dest

    cand_fs = Path(desc.root_path) / tpl_member
    if cand_fs.is_file():
        return cand_fs
    cand_direct = Path(tpl_member)
    if cand_direct.is_file():
        return cand_direct
    return None


def _load_friendly_priors_if_needed(
    episode: IngestedEpisode,
    shared_zf: Optional[zipfile.ZipFile],
) -> Optional[FriendlyUASPriors]:
    for attr_name in ("friendly_uas_priors", "friend_priors"):
        existing = getattr(episode, attr_name, None)
        if existing is not None and not getattr(existing, "is_empty", False):
            return existing

    desc = getattr(episode, "descriptor", None)
    members = getattr(desc, "friend_drone_list_members", ()) if desc is not None else ()
    if not members:
        return getattr(episode, "friend_priors", None)

    import stage1.ingest as s1_ingest

    for fn_name in ("load_friend_drone_priors", "load_friendly_uas_priors", "parse_friend_drone_list"):
        loader = getattr(s1_ingest, fn_name, None)
        if callable(loader):
            try:
                return loader(desc, _open_zf=shared_zf)
            except TypeError:
                return loader(desc)
    return getattr(episode, "friend_priors", None)


def _save_trained_artifact(
    artifact: TrainedModelArtifact,
    out_path: Path,
    *,
    origin_lla_prior: Optional[Tuple[float, float, float]] = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(artifact, "to_json") and callable(artifact.to_json):
        try:
            res = artifact.to_json(out_path)
        except TypeError:
            res = artifact.to_json()
        if isinstance(res, str) and not out_path.is_file():
            out_path.write_text(res, encoding="utf-8")
        if origin_prior := (origin_lla_prior or _extract_origin_prior_from_artifact(artifact)):
            try:
                payload = json.loads(out_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and payload.get("train_origin_lla_prior") is None:
                    payload["train_origin_lla_prior"] = list(origin_prior)
                    out_path.write_text(_json_dumps(payload), encoding="utf-8")
            except Exception:
                pass
        return

    payload = asdict(artifact) if is_dataclass(artifact) else dict(vars(artifact))
    if origin_lla_prior is not None and payload.get("train_origin_lla_prior") is None:
        payload["train_origin_lla_prior"] = list(origin_lla_prior)
    out_path.write_text(_json_dumps(payload), encoding="utf-8")


def _load_trained_artifact(
    model_path: Path,
) -> Tuple[TrainedModelArtifact, Optional[Tuple[float, float, float]]]:
    raw_text = model_path.read_text(encoding="utf-8")
    raw_dict = json.loads(raw_text)

    json_origin_prior: Optional[Tuple[float, float, float]] = None
    if isinstance(raw_dict, dict):
        for key in ("train_origin_lla_prior", "origin_lla_prior", "campaign_origin_lla"):
            val = raw_dict.get(key)
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                try:
                    lat0 = float(val[0])
                    lon0 = float(val[1])
                    alt0 = float(val[2]) if len(val) >= 3 and val[2] is not None else 0.0
                    if math.isfinite(lat0) and math.isfinite(lon0):
                        json_origin_prior = (lat0, lon0, alt0 if math.isfinite(alt0) else 0.0)
                        break
                except (TypeError, ValueError):
                    pass

    if hasattr(TrainedModelArtifact, "from_json") and callable(TrainedModelArtifact.from_json):
        try:
            art = TrainedModelArtifact.from_json(model_path)
        except (TypeError, OSError):
            art = TrainedModelArtifact.from_json(raw_text)
        eff_prior = _extract_origin_prior_from_artifact(art) or json_origin_prior
        return art, eff_prior

    if hasattr(TrainedModelArtifact, "__dataclass_fields__") and isinstance(raw_dict, dict):
        valid = set(TrainedModelArtifact.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw_dict.items() if k in valid}
        art = TrainedModelArtifact(**filtered)
    else:
        art = TrainedModelArtifact(**raw_dict)
    eff_prior = _extract_origin_prior_from_artifact(art) or json_origin_prior
    return art, eff_prior


def _write_dataframe_csv_and_md(df: pd.DataFrame, stem_path: Path) -> Tuple[Path, Path]:
    writer = getattr(s4_eval, "write_sweep_or_summary_table", None)
    if callable(writer):
        return cast(Tuple[Path, Path], writer(df, stem_path))

    csv_path = stem_path.with_suffix(".csv")
    md_path = stem_path.with_suffix(".md")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [header, sep]
    for _, row in df.iterrows():
        cells: List[str] = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(f"{float(v):.4f}" if pd.notna(v) and np.isfinite(float(v)) else "NaN")
            elif v is None:
                cells.append("None")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return csv_path, md_path


def _extract_sample_vel_neu(sample: Any) -> Optional[np.ndarray]:
    vel = getattr(sample, "vel_neu", None)
    if vel is not None:
        arr = np.asarray(vel, dtype=np.float64)[:3].copy()
        return arr if np.all(np.isfinite(arr)) else None
    for vec_attr in ("x_post", "x", "state"):
        vec = getattr(sample, vec_attr, None)
        if vec is not None and len(vec) >= 6:
            arr = np.asarray(vec, dtype=np.float64)[3:6].copy()
            return arr if np.all(np.isfinite(arr)) else None
    return None


def _to_eval_track_sample(
    sample: Any,
    ts_ns: int,
    frame: LocalNEUFrame,
    allowed_enums: Optional[Dict[int, Sequence[str]]] = None,
) -> Optional[Any]:
    eval_cls = getattr(s4_eval, "EvalTrackSample", None)
    if eval_cls is None:
        return None

    uas_conf = float(s4_export._extract_sample_uas_confidence(sample))
    if uas_conf <= 0.0:
        return None

    uid = s4_export._extract_sample_uuid(sample)
    pos_neu_raw = s4_export._extract_sample_pos_neu(sample)
    cov_pos_neu = s4_export._extract_sample_cov_pos_neu(sample)
    lla = frame.neu_to_lla(pos_neu_raw)
    lat_deg = round(float(lla[0]), 8)
    lon_deg = round(float(lla[1]), 8)
    alt_m = round(float(lla[2]), 3)

    pos_neu = np.asarray(frame.lla_to_neu(lat_deg, lon_deg, alt_m), dtype=np.float64)
    pos_ecef = np.asarray(lla_to_ecef(lat_deg, lon_deg, alt_m), dtype=np.float64)

    C_neu = frame.rotate_cov_to_target_neu(cov_pos_neu, lat_deg, lon_deg)
    c_nn, c_ne, c_nu, c_ee, c_eu, c_uu = s4_export._round_spd_upper_triangle(C_neu, decimals=6)
    cov_target_neu = np.array(
        [[c_nn, c_ne, c_nu], [c_ne, c_ee, c_eu], [c_nu, c_eu, c_uu]],
        dtype=np.float64,
    )

    enums = allowed_enums or s4_export.DEFAULT_CATEGORICAL_ENUMS
    attrs = s4_export._extract_sample_attrs(sample)
    raw_cls_conf = s4_export._safe_float(getattr(attrs, "classification_confidence", None))
    cls_conf = round(float(np.clip(raw_cls_conf if raw_cls_conf is not None else uas_conf, 0.0, 1.0)), 4)

    return eval_cls(
        track_id=uid,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        alt_m=alt_m,
        pos_neu=pos_neu,
        pos_ecef=pos_ecef,
        cov_target_neu=cov_target_neu,
        classification=s4_export._harmonize_enum_value(
            str(getattr(attrs, "classification", "Unknown")),
            cast(Sequence[str], enums.get(12, CLASSIFICATION_ENUM)),
        ),
        classification_confidence=cls_conf,
        identity=s4_export._harmonize_enum_value(
            str(getattr(attrs, "identity", "Unknown")),
            cast(Sequence[str], enums.get(14, IDENTITY_ENUM)),
        ),
        uav_model=s4_export._harmonize_enum_value(
            str(getattr(attrs, "uav_model", "Unknown")),
            cast(Sequence[str], enums.get(15, UAV_MODEL_ENUM)),
        ),
        protocol=s4_export._harmonize_enum_value(
            str(getattr(attrs, "protocol", "Unknown")),
            cast(Sequence[str], enums.get(16, PROTOCOL_ENUM)),
        ),
        serial_number=s4_export._harmonize_enum_value(
            str(getattr(attrs, "serial_number", "Unknown")),
            cast(Sequence[str], enums.get(17, SERIAL_NUMBER_ENUM)),
        ),
        signal_frequency_band=s4_export._harmonize_enum_value(
            str(getattr(attrs, "signal_frequency_band", "Unknown")),
            cast(Sequence[str], enums.get(18, FREQ_BAND_ENUM)),
        ),
        timestamp_ns=int(ts_ns),
        vel_neu=_extract_sample_vel_neu(sample),
        uas_confidence=round(float(np.clip(uas_conf, 0.0, 1.0)), 4),
    )


def _build_native_eval_samples(
    native_samples: Sequence[Any],
    frame: LocalNEUFrame,
) -> List[Any]:
    indexed = sorted(
        enumerate(native_samples),
        key=lambda pair: (int(getattr(pair[1], "timestamp_ns", 0)), pair[0]),
    )
    grouped: Dict[int, List[Any]] = {}
    ts_order: List[int] = []
    for _, smp in indexed:
        ts_ns = int(getattr(smp, "timestamp_ns", 0))
        if ts_ns not in grouped:
            grouped[ts_ns] = []
            ts_order.append(ts_ns)
        grouped[ts_ns].append(smp)

    out: List[Any] = []
    for ts_ns in ts_order:
        for smp in s4_export._dedup_samples_by_uuid_keep_latest(grouped[ts_ns]):
            ev_smp = _to_eval_track_sample(smp, ts_ns, frame)
            if ev_smp is not None:
                out.append(ev_smp)
    return out


def _build_grid_eval_samples(
    slots: Sequence[s4_export.GridSlot],
    samples_by_slot: Mapping[int, Sequence[Any]],
    frame: LocalNEUFrame,
    allowed_enums: Optional[Dict[int, Sequence[str]]] = None,
) -> List[Any]:
    out: List[Any] = []
    for slot_idx, slot in enumerate(slots):
        slot_samples = samples_by_slot.get(slot_idx, [])
        if not slot_samples:
            continue
        for smp in s4_export._dedup_samples_by_uuid_keep_latest(list(slot_samples)):
            ev_smp = _to_eval_track_sample(
                smp,
                int(slot.timestamp_ns),
                frame,
                allowed_enums=allowed_enums,
            )
            if ev_smp is not None:
                out.append(ev_smp)
    return out


def _invoke_plot_pr(
    plot_pr_fn: Any,
    sweep_df: pd.DataFrame,
    out_dir: Path,
    title_prefix: str,
    operating_conf_threshold: float,
    show: bool,
) -> None:
    try:
        plot_pr_fn(
            sweep_df,
            out_dir,
            title_prefix,
            operating_conf_threshold=operating_conf_threshold,
            show=show,
        )
    except TypeError:
        plot_pr_fn(sweep_df, out_dir, title_prefix)


def _emit_pruning_and_cleaning_summaries(
    pruning_records: Sequence[Dict[str, Any]],
    out_root_dir: Path,
    lb: str,
) -> Path:
    """
    Write `pruning_summary<lb>.json` plus human-readable `cleaning_effect_summary<lb>.csv` and
    `cleaning_effect_summary<lb>.md` with baseline sanity/lost drops separated from v3.2
    pre-cleaning drops and Pass C statistical outliers.
    """
    total_raw = sum(int(r.get("raw_input_measurements", 0)) for r in pruning_records)
    total_after_pass_a = sum(int(r.get("after_pass_a_measurements", 0)) for r in pruning_records)
    total_after_stage2 = sum(int(r.get("final_stage2_measurements", 0)) for r in pruning_records)
    total_dropped = sum(int(r.get("total_dropped_measurements", 0)) for r in pruning_records)
    total_sanity_or_lost = sum(int(r.get("removed_sanity_or_lost", 0)) for r in pruning_records)
    total_domain_gate = sum(int(r.get("removed_domain_gate", 0)) for r in pruning_records)
    total_exact_dups = sum(int(r.get("removed_exact_duplicates", 0)) for r in pruning_records)
    total_pass_c_hard_inv = sum(
        int(r.get("removed_pass_c_hard_invalid_or_dup", 0)) for r in pruning_records
    )
    total_pass_c_other = sum(int(r.get("removed_pass_c_other", 0)) for r in pruning_records)
    total_v32_outliers = sum(int(r.get("v32_outliers_removed", 0)) for r in pruning_records)
    total_v32_preclean = sum(int(r.get("v32_preclean_removed_total", 0)) for r in pruning_records)
    total_unaccounted = sum(int(r.get("unaccounted_dropped", 0)) for r in pruning_records)
    total_pass_c_pruned = sum(
        int(r.get("utility_pruning", {}).get("pruned_measurements", 0))
        for r in pruning_records
        if isinstance(r.get("utility_pruning"), Mapping)
    )
    total_sensors_in = sum(int(r.get("input_sensors_total", 0)) for r in pruning_records)
    total_sensors_removed = sum(int(r.get("input_sensors_removed_count", 0)) for r in pruning_records)
    total_tracks_before_conn = sum(int(r.get("tracks_before_connections", 0)) for r in pruning_records)
    total_tracks_after_conn = sum(int(r.get("tracks_after_connections", 0)) for r in pruning_records)
    total_tracks_after_small = sum(int(r.get("tracks_after_small_removal", 0)) for r in pruning_records)
    total_tracks_exported = sum(int(r.get("tracks_exported_above_conf", 0)) for r in pruning_records)

    dropped_counts_totals: Dict[str, int] = {}
    for r in pruning_records:
        dc = r.get("dropped_counts", {}) or {}
        if isinstance(dc, Mapping):
            for k, v in dc.items():
                ks = str(k)
                dropped_counts_totals[ks] = dropped_counts_totals.get(ks, 0) + int(v)
    dropped_counts_totals = dict(sorted(dropped_counts_totals.items()))

    denom = float(total_raw) if total_raw > 0 else 1.0
    payload = {
        "episodes_count": int(len(pruning_records)),
        "totals": {
            "input_sensors_total": int(total_sensors_in),
            "input_sensors_removed_count": int(total_sensors_removed),
            "raw_input_measurements": int(total_raw),
            "after_pass_a_measurements": int(total_after_pass_a),
            "pass_a_removed_measurements": int(max(total_raw - total_after_pass_a, 0)),
            "pass_c_pruned_measurements": int(total_pass_c_pruned),
            "final_stage2_measurements": int(total_after_stage2),
            "total_dropped_measurements": int(total_dropped),
            "total_dropped_pct": round(100.0 * total_dropped / denom, 2) if total_raw > 0 else 0.0,
            "removed_sanity_or_lost": int(total_sanity_or_lost),
            "removed_sanity_or_lost_pct": (
                round(100.0 * total_sanity_or_lost / denom, 2) if total_raw > 0 else 0.0
            ),
            "v32_preclean_removed_total": int(total_v32_preclean),
            "v32_preclean_removed_pct": (
                round(100.0 * total_v32_preclean / denom, 2) if total_raw > 0 else 0.0
            ),
            "removed_domain_gate": int(total_domain_gate),
            "removed_exact_duplicates": int(total_exact_dups),
            "removed_pass_c_hard_invalid_or_dup": int(total_pass_c_hard_inv),
            "removed_pass_c_other": int(total_pass_c_other),
            "v32_outliers_removed": int(total_v32_outliers),
            "v32_outliers_removed_pct": (
                round(100.0 * total_v32_outliers / denom, 2) if total_raw > 0 else 0.0
            ),
            "unaccounted_dropped": int(total_unaccounted),
            "dropped_counts_totals": dropped_counts_totals,
            "tracks_before_connections": int(total_tracks_before_conn),
            "tracks_after_connections": int(total_tracks_after_conn),
            "tracks_after_small_removal": int(total_tracks_after_small),
            "tracks_exported_above_conf": int(total_tracks_exported),
        },
        "episodes": list(pruning_records),
    }
    out_path = out_root_dir / ("pruning_summary%s.json" % lb)
    out_path.write_text(_json_dumps(payload), encoding="utf-8")

    table_rows: List[Dict[str, Any]] = []
    for r in pruning_records:
        cb = r.get("clustering_before", {}) or {}
        ca = r.get("clustering_after", {}) or {}
        removed_map = r.get("input_sensors_removed", {}) or {}
        removed_str = "; ".join(f"{k}:{v}" for k, v in removed_map.items()) if removed_map else "none"
        downgraded_list = r.get("sensors_const_range_downgraded", []) or []
        downgraded_str = "; ".join(str(x) for x in downgraded_list) if downgraded_list else "none"
        dc_ep = r.get("dropped_counts", {}) or {}

        table_rows.append({
            "split": "validation" if r.get("split") == "val" else r.get("split"),
            "episode_id": r.get("episode_id"),
            "pre_cleaning": bool(r.get("pre_cleaning_enabled", True)),
            "post_cleaning": bool(r.get("post_cleaning_enabled", True)),
            "input_sensors_total": int(r.get("input_sensors_total", 0)),
            "input_sensors_removed_count": int(r.get("input_sensors_removed_count", 0)),
            "input_sensors_removed": removed_str,
            "sensors_range_downgraded": downgraded_str,
            "raw_measurements_in": int(r.get("raw_input_measurements", 0)),
            "total_dropped_measurements": int(r.get("total_dropped_measurements", 0)),
            "total_dropped_pct": float(r.get("total_dropped_pct", 0.0)),
            "removed_sanity_or_lost": int(r.get("removed_sanity_or_lost", 0)),
            "removed_sanity_or_lost_pct": float(r.get("removed_sanity_or_lost_pct", 0.0)),
            "v32_preclean_removed_total": int(r.get("v32_preclean_removed_total", 0)),
            "v32_preclean_removed_pct": float(r.get("v32_preclean_removed_pct", 0.0)),
            "removed_domain_gate": int(r.get("removed_domain_gate", 0)),
            "removed_exact_duplicates": int(r.get("removed_exact_duplicates", 0)),
            "removed_pass_c_hard_invalid_or_dup": int(r.get("removed_pass_c_hard_invalid_or_dup", 0)),
            "removed_pass_c_other": int(r.get("removed_pass_c_other", 0)),
            "v32_outliers_removed": int(r.get("v32_outliers_removed", 0)),
            "v32_outliers_removed_pct": float(r.get("v32_outliers_removed_pct", 0.0)),
            "dropped_counts": json.dumps(dict(sorted(dc_ep.items()))),
            "clustering_before_median_knn_m": cb.get("median_knn_4d_m"),
            "clustering_after_median_knn_m": ca.get("median_knn_4d_m"),
            "clustering_before_mean_knn_m": cb.get("mean_knn_4d_m"),
            "clustering_after_mean_knn_m": ca.get("mean_knn_4d_m"),
            "clustering_before_hopkins": cb.get("hopkins_4d"),
            "clustering_after_hopkins": ca.get("hopkins_4d"),
            "clustering_before_dense_frac": cb.get("dense_cluster_frac"),
            "clustering_after_dense_frac": ca.get("dense_cluster_frac"),
            "tracks_before_connections": int(r.get("tracks_before_connections", 0)),
            "track_connections_made": int(r.get("track_connections_made", 0)),
            "tracks_after_connections": int(r.get("tracks_after_connections", 0)),
            "small_tracks_removed": int(r.get("small_tracks_removed", 0)),
            "tracks_after_small_removal": int(r.get("tracks_after_small_removal", 0)),
            "tracks_exported_above_conf": int(r.get("tracks_exported_above_conf", 0)),
        })

    if table_rows:
        df_clean = pd.DataFrame(table_rows)
        csv_p, md_p = _write_dataframe_csv_and_md(df_clean, out_root_dir / ("cleaning_effect_summary%s" % lb))
        print(f"\n=== Pre/Post Cleaning Effect Summary ({csv_p.name} / {md_p.name}) ===")
        print(md_p.read_text(encoding="utf-8"))

    return out_path


def _run_episode_inference_and_eval(
    episode: IngestedEpisode,
    split_name: str,
    out_xlsx_path: Path,
    out_root_dir: Path,
    lb: str,
    args: argparse.Namespace,
    artifact: Optional[TrainedModelArtifact],
    cal_params: Dict[str, SensorCalibrationParams],
    same_scenario_cal: bool,
    conf_threshold: float,
    template_path: Optional[Path],
    friendly_priors: Optional[FriendlyUASPriors],
) -> Tuple[Dict[str, Any], Any, Dict[str, Any]]:
    """
    Execute Stage 2 (Pass A -> Calibrate -> Pass B -> Pass C) -> Stage 3 -> Stage 3.5 -> Stage 4
    export, evaluation/sweeps (for train & val), trajectory/PR plots, and detailed pre/post
    cleaning effect telemetry for one episode.
    """
    out_xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    raw_measurements = _clone_measurements(episode.measurements)
    n_raw_input = len(raw_measurements)
    gt_tracks = episode.gt_tracks
    non_empty_gts = episode.non_empty_gt_tracks
    frame = episode.frame

    is_labeled_split = split_name in ("train", "val") and bool(non_empty_gts)
    display_split = "validation" if split_name == "val" else split_name

    eff_geoid_m = args.geoid_undulation_m
    if cal_params and eff_geoid_m is None and not args.disable_msl_harmonization:
        eff_geoid_m = _extract_inherited_geoid_undulation_same_scenario(cal_params, same_scenario_cal)

    pre_clean_on = _is_pre_cleaning_enabled(args)
    post_clean_on = _is_post_cleaning_enabled(args)

    friendly_serials = _extract_friendly_serials(friendly_priors)
    pre_cfg = _build_preprocess_config(artifact, args, eff_geoid_m)
    cfg = _build_tracker_config(artifact, args, conf_threshold, is_labeled_split)
    post_cfg = _build_postprocess_config(
        artifact,
        args,
        trk_cfg=cfg,
        friendly_serials=friendly_serials,
    )
    floor_ratio = float(getattr(cfg, "calibrated_r_floor_ratio", 0.75))

    # Measure 4D space-time clustering BEFORE Stage 2 cleaning (after mirror-swap rescue only so coordinates are in-frame)
    raw_for_clustering = _clone_measurements(raw_measurements)
    if pre_cfg.enable_per_file_mirror_swap or pre_cfg.force_swap_lat_lon:
        from stage2.preprocess import rescue_mirror_swap_by_file
        rescue_mirror_swap_by_file(raw_for_clustering, frame, force_swap=pre_cfg.force_swap_lat_lon)
    clustering_before = _compute_spacetime_clustering_metrics(
        raw_for_clustering,
        k_nn=pre_cfg.utility_k_nn,
        v_ref_mps=pre_cfg.utility_v_ref_mps,
    )

    # Stage 2 Pass A: domain gate, mirror-swap rescue, exact dedup, frozen-hold tagging, MSL harmonization
    measurements, pre_report = sanitize_and_harmonize(raw_measurements, frame, cfg=pre_cfg)
    n_after_pass_a = len(measurements)

    # Calibration transfer
    if cal_params:
        _validate_loaded_cal_msl_consistency(
            cal_params,
            apply_msl_to_wgs84=pre_cfg.apply_msl_to_wgs84,
            geoid_undulation_used_m=pre_report.geoid_undulation_used_m,
            same_scenario_cal=same_scenario_cal,
            geoid_resolution_source=pre_report.geoid_resolution_source,
        )
        apply_calibration_to_measurements(
            measurements,
            cal_params,
            only_significant=True,
            fill_missing_R=True,
            reported_r_floor_ratio=floor_ratio,
        )

    # Stage 2 Pass B: static clutter voxel scoring & masking
    measurements, pre_report = score_and_mask_clutter(measurements, cfg=pre_cfg, report=pre_report)
    n_after_pass_b = len(measurements)

    # Stage 2 Pass C: low-utility outlier pruning (protecting FriendDroneList serials)
    pass_c_enabled = bool(pre_clean_on and getattr(pre_cfg, "enable_utility_pruning", False))
    if pass_c_enabled:
        measurements, pre_report, pass_c_summary = _invoke_prune_low_utility_outliers(
            measurements,
            pre_cfg=pre_cfg,
            pre_report=pre_report,
            frame=frame,
            friendly_serials=friendly_serials,
        )
    else:
        pass_c_summary = {
            "enabled": False,
            "input_measurements": int(n_after_pass_b),
            "retained_measurements": int(n_after_pass_b),
            "pruned_measurements": 0,
            "dropped_statistical_outliers": 0,
            "dropped_hard_invalid_or_dup": 0,
            "dropped_pass_c_other": 0,
            "friendly_serials_count": int(len(friendly_serials)),
        }

    # Measure 4D space-time clustering AFTER Stage 2 cleaning & summarize sensor removal
    clustering_after = _compute_spacetime_clustering_metrics(
        measurements,
        k_nn=pre_cfg.utility_k_nn,
        v_ref_mps=pre_cfg.utility_v_ref_mps,
    )
    sensor_cleaning = _summarize_sensor_cleaning_effect(
        episode, raw_measurements, measurements, cfg
    )

    # Separate v3.1 baseline sanity/lost drops from v3.2 pre-cleaning & Pass C statistical outliers
    raw_dropped_counts = getattr(pre_report, "dropped_counts", {}) or {}
    dropped_counts = {str(k): int(v) for k, v in sorted(raw_dropped_counts.items())}
    v32_drop_keys = frozenset({
        "domain_gate",
        "exact_duplicate",
        "low_utility_outlier",
        "pass_c_hard_invalid_or_dup",
        "pass_c_other",
    })
    sanity_dropped_counts = {k: v for k, v in dropped_counts.items() if k not in v32_drop_keys}
    v32_dropped_counts = {k: v for k, v in dropped_counts.items() if k in v32_drop_keys}

    removed_domain_gate = int(dropped_counts.get("domain_gate", 0))
    removed_exact_dups = int(
        dropped_counts.get("exact_duplicate", getattr(pre_report, "exact_duplicates_removed", 0))
    )
    removed_pass_c_hard_invalid = int(
        dropped_counts.get("pass_c_hard_invalid_or_dup", pass_c_summary.get("dropped_hard_invalid", 0))
    )
    removed_pass_c_other = int(
        dropped_counts.get("pass_c_other", pass_c_summary.get("dropped_pass_c_other", 0))
    )
    v32_outliers_removed = int(
        dropped_counts.get("low_utility_outlier", pass_c_summary.get("dropped_low_utility_outliers", 0))
    )
    v32_preclean_removed_total = (
        removed_domain_gate
        + removed_exact_dups
        + removed_pass_c_hard_invalid
        + removed_pass_c_other
        + v32_outliers_removed
    )
    removed_sanity_or_lost = int(sum(sanity_dropped_counts.values()))
    total_dropped_measurements = int(max(n_raw_input - len(measurements), 0))
    unaccounted_dropped = int(
        total_dropped_measurements - (removed_sanity_or_lost + v32_preclean_removed_total)
    )

    denom = float(n_raw_input) if n_raw_input > 0 else 1.0
    total_dropped_pct = round(100.0 * total_dropped_measurements / denom, 2) if n_raw_input > 0 else 0.0
    removed_sanity_or_lost_pct = (
        round(100.0 * removed_sanity_or_lost / denom, 2) if n_raw_input > 0 else 0.0
    )
    v32_preclean_removed_pct = (
        round(100.0 * v32_preclean_removed_total / denom, 2) if n_raw_input > 0 else 0.0
    )
    v32_outliers_removed_pct = (
        round(100.0 * v32_outliers_removed / denom, 2) if n_raw_input > 0 else 0.0
    )

    dg_stats = dict(getattr(pre_report, "domain_gate_stats", {}) or {})
    dg_detail = ""
    if removed_domain_gate > 0 and dg_stats:
        dg_detail = (
            f" (non-exclusive: range={int(dg_stats.get('dropped_range', 0)):,}, "
            f"alt_low={int(dg_stats.get('dropped_alt_low', 0)):,}, "
            f"alt_high={int(dg_stats.get('dropped_alt_high', 0)):,}, "
            f"speed={int(dg_stats.get('dropped_speed', 0)):,})"
        )

    stage2_dict = pre_report.to_dict() if hasattr(pre_report, "to_dict") else {}
    if isinstance(stage2_dict, dict):
        stage2_dict["dropped_counts"] = dropped_counts
        stage2_dict["baseline_sanity_dropped_counts"] = sanity_dropped_counts
        stage2_dict["v32_dropped_counts"] = v32_dropped_counts
        stage2_dict["total_dropped_measurements"] = int(total_dropped_measurements)
        stage2_dict["total_dropped_pct"] = float(total_dropped_pct)
        stage2_dict["removed_sanity_or_lost"] = int(removed_sanity_or_lost)
        stage2_dict["removed_sanity_or_lost_pct"] = float(removed_sanity_or_lost_pct)
        stage2_dict["v32_preclean_removed_total"] = int(v32_preclean_removed_total)
        stage2_dict["v32_preclean_removed_pct"] = float(v32_preclean_removed_pct)
        stage2_dict["v32_outliers_removed"] = int(v32_outliers_removed)
        stage2_dict["v32_outliers_removed_pct"] = float(v32_outliers_removed_pct)
        stage2_dict["unaccounted_dropped"] = int(unaccounted_dropped)
        stage2_dict["pre_cleaning_enabled"] = pre_clean_on
        stage2_dict["utility_pruning"] = pass_c_summary
        stage2_dict["sensor_cleaning"] = sensor_cleaning
        stage2_dict["clustering_before"] = clustering_before
        stage2_dict["clustering_after"] = clustering_after
    out_xlsx_path.with_suffix(".stage2%s.json" % lb).write_text(
        _json_dumps(stage2_dict),
        encoding="utf-8",
    )

    try:
        tracker = MultiTargetTracker(cfg=cfg, cal_params=cal_params, friendly_priors=friendly_priors)
    except TypeError:
        tracker = MultiTargetTracker(cfg=cfg, cal_params=cal_params)

    raw_scans = group_measurements_into_scans(measurements, scan_window_ns=cfg.scan_window_ns)
    use_postprocess = post_clean_on
    postprocess_sidecar_path = out_xlsx_path.with_suffix(".postprocess.json")
    post_report_obj: Any = None

    print(
        f"\n=== [{episode.display_name} | split={display_split} | "
        f"pre_clean={'on' if pre_clean_on else 'off'} | "
        f"post_clean={'on' if use_postprocess else 'off'} | "
        f"interp={'100ms_grid' if args.time_interpolation else 'native_timestamps'} | "
        f"tau_conf={conf_threshold:.2f}] ==="
    )

    eval_raw_samples: List[Any] = []
    tracks_before_connections = 0
    tracks_stage3_confirmed = 0
    tracks_stage3_tentative = 0
    track_connections_made = 0
    tracks_after_connections = 0
    small_tracks_removed = 0
    tracks_after_small_removal = 0

    if not args.time_interpolation:
        scans = _partition_scans_homogeneous(raw_scans, boundary_timestamps_ns=None)
        for _, scan_batch in scans:
            tracker.process_scan(scan_batch)

        fragments = (
            tracker.finish()
            if hasattr(tracker, "finish")
            else (tracker.export_track_fragments() if hasattr(tracker, "export_track_fragments") else [])
        )
        tracks_stage3_confirmed = sum(1 for f in fragments if bool(getattr(f, "confirmed", True)))
        tracks_stage3_tentative = len(fragments) - tracks_stage3_confirmed

        if use_postprocess:
            tracks_before_connections = len(fragments)
            consolidated_tracks, post_report_obj = _invoke_postprocess_tracks(
                fragments,
                post_cfg=post_cfg,
                trk_cfg=cfg,
                cal_params=cal_params,
                friendly_priors=friendly_priors,
                friendly_serials=friendly_serials,
                frame=frame,
                time_interpolation=False,
                grid_timestamps_ns=None,
            )
            track_connections_made = int(getattr(post_report_obj, "n_links_accepted", 0) or 0)
            small_tracks_removed = int(getattr(post_report_obj, "n_short_tracks_dropped", 0) or 0)
            tracks_after_small_removal = len(consolidated_tracks)
            tracks_after_connections = tracks_after_small_removal + small_tracks_removed

            _write_postprocess_sidecar(
                post_report_obj,
                postprocess_sidecar_path,
                fallback_payload={
                    "enabled": True,
                    "episode_id": episode.episode_id,
                    "tracks_before_connections": tracks_before_connections,
                    "track_connections_made": track_connections_made,
                    "tracks_after_connections": tracks_after_connections,
                    "small_tracks_removed": small_tracks_removed,
                    "tracks_after_small_removal": tracks_after_small_removal,
                },
            )
            native_samples = _fragments_to_native_emissions(consolidated_tracks, cfg)
        else:
            tracks_before_connections = tracks_stage3_confirmed
            track_connections_made = 0
            tracks_after_connections = tracks_stage3_confirmed
            small_tracks_removed = 0
            tracks_after_small_removal = tracks_stage3_confirmed

            _write_postprocess_sidecar(
                None,
                postprocess_sidecar_path,
                fallback_payload={
                    "enabled": False,
                    "episode_id": episode.episode_id,
                    "tracks_before_connections": tracks_before_connections,
                    "track_connections_made": 0,
                    "tracks_after_connections": tracks_after_connections,
                    "small_tracks_removed": 0,
                    "tracks_after_small_removal": tracks_after_small_removal,
                },
            )
            if not hasattr(tracker, "collect_native_scan_emissions"):
                raise RuntimeError(
                    "stage3.tracker.MultiTargetTracker is missing v3.0 collect_native_scan_emissions()."
                )
            native_samples = tracker.collect_native_scan_emissions()

        write_native_fn = getattr(s4_export, "write_native_tracks_workbook", None)
        if not callable(write_native_fn):
            raise RuntimeError(
                "stage4.exporter is missing v3.0 write_native_tracks_workbook()."
            )

        try:
            export_stats = write_native_fn(
                native_samples,
                frame,
                out_xlsx_path,
                conf_threshold=conf_threshold,
                write_csv=bool(args.write_csv),
                write_candidates_sidecar=is_labeled_split,
            )
        except TypeError:
            export_stats = write_native_fn(
                native_samples,
                frame,
                out_xlsx_path,
                conf_threshold=conf_threshold,
            )

        if is_labeled_split and native_samples:
            eval_raw_samples = _build_native_eval_samples(native_samples, frame)
    else:
        if template_path is not None:
            wb, slots = s4_export.load_template_grid(template_path)
        else:
            gt_bounds = _gt_grid_bounds(gt_tracks) if is_labeled_split else None
            if gt_bounds is not None:
                t_start, t_end = gt_bounds
            elif measurements:
                t_start = min(m.timestamp_ns for m in measurements)
                t_end = max(m.timestamp_ns for m in measurements)
            elif raw_measurements:
                t_start = min(m.timestamp_ns for m in raw_measurements)
                t_end = max(m.timestamp_ns for m in raw_measurements)
            else:
                raise ValueError(
                    f"Cannot construct synthetic 100 ms grid for {episode.display_name}: no sensor events."
                )
            wb, slots = s4_export.build_synthetic_grid(t_start, t_end, step_ms=100)

        slot_ts = [int(slot.timestamp_ns) for slot in slots]
        boundary_ts = list(slot_ts)
        lag_bound_ns: Optional[int] = None
        if cfg.smoothing_mode == "fixed_lag" and slots:
            lag_bound_ns = slots[-1].timestamp_ns + int(round(cfg.smoothing_lag_s * 1e9))
            boundary_ts.append(cast(int, lag_bound_ns))

        scans = _partition_scans_homogeneous(raw_scans, boundary_timestamps_ns=boundary_ts)
        samples_by_slot: Dict[int, List[Any]] = {}

        if use_postprocess:
            for _, scan_batch in scans:
                tracker.process_scan(scan_batch)
            fragments = (
                tracker.finish()
                if hasattr(tracker, "finish")
                else (tracker.export_track_fragments() if hasattr(tracker, "export_track_fragments") else [])
            )
            tracks_stage3_confirmed = sum(1 for f in fragments if bool(getattr(f, "confirmed", True)))
            tracks_stage3_tentative = len(fragments) - tracks_stage3_confirmed
            tracks_before_connections = len(fragments)

            consolidated_tracks, post_report_obj = _invoke_postprocess_tracks(
                fragments,
                post_cfg=post_cfg,
                trk_cfg=cfg,
                cal_params=cal_params,
                friendly_priors=friendly_priors,
                friendly_serials=friendly_serials,
                frame=frame,
                time_interpolation=True,
                grid_timestamps_ns=slot_ts,
            )
            track_connections_made = int(getattr(post_report_obj, "n_links_accepted", 0) or 0)
            small_tracks_removed = int(getattr(post_report_obj, "n_short_tracks_dropped", 0) or 0)
            tracks_after_small_removal = len(consolidated_tracks)
            tracks_after_connections = tracks_after_small_removal + small_tracks_removed

            _write_postprocess_sidecar(
                post_report_obj,
                postprocess_sidecar_path,
                fallback_payload={
                    "enabled": True,
                    "episode_id": episode.episode_id,
                    "tracks_before_connections": tracks_before_connections,
                    "track_connections_made": track_connections_made,
                    "tracks_after_connections": tracks_after_connections,
                    "small_tracks_removed": small_tracks_removed,
                    "tracks_after_small_removal": tracks_after_small_removal,
                },
            )
            samples_by_slot = _fragments_to_grid_samples_by_slot(consolidated_tracks, slot_ts, cfg)
        else:
            scan_idx = 0
            n_scans = len(scans)
            for slot_idx, slot in enumerate(slots):
                while scan_idx < n_scans and scans[scan_idx][0] <= slot.timestamp_ns:
                    tracker.process_scan(scans[scan_idx][1])
                    scan_idx += 1
                if cfg.smoothing_mode == "none":
                    active = tracker.sample_active_tracks(slot.timestamp_ns)
                    if active:
                        samples_by_slot[slot_idx] = list(active)
                else:
                    tracker.step_grid_tick(slot_idx, slot.timestamp_ns)

            if cfg.smoothing_mode != "none":
                while scan_idx < n_scans and (lag_bound_ns is None or scans[scan_idx][0] <= lag_bound_ns):
                    tracker.process_scan(scans[scan_idx][1])
                    scan_idx += 1
                samples_by_slot = cast(Dict[int, List[Any]], tracker.finalize_smoothing())
            else:
                while scan_idx < n_scans:
                    tracker.process_scan(scans[scan_idx][1])
                    scan_idx += 1

            fragments = (
                tracker.export_track_fragments()
                if hasattr(tracker, "export_track_fragments")
                else []
            )
            tracks_stage3_confirmed = sum(1 for f in fragments if bool(getattr(f, "confirmed", True)))
            tracks_stage3_tentative = len(fragments) - tracks_stage3_confirmed
            tracks_before_connections = tracks_stage3_confirmed
            track_connections_made = 0
            tracks_after_connections = tracks_stage3_confirmed
            small_tracks_removed = 0
            tracks_after_small_removal = tracks_stage3_confirmed

            _write_postprocess_sidecar(
                None,
                postprocess_sidecar_path,
                fallback_payload={
                    "enabled": False,
                    "episode_id": episode.episode_id,
                    "tracks_before_connections": tracks_before_connections,
                    "track_connections_made": 0,
                    "tracks_after_connections": tracks_after_connections,
                    "small_tracks_removed": 0,
                    "tracks_after_small_removal": tracks_after_small_removal,
                },
            )

        allowed_enums = cast(
            Dict[int, Sequence[str]],
            s4_export.extract_workbook_dropdown_enums(wb),
        )
        try:
            export_stats = s4_export.write_submission_workbook(
                wb,
                slots,
                samples_by_slot,
                frame,
                out_xlsx_path,
                conf_threshold=conf_threshold,
                allowed_enums=allowed_enums,
                write_csv=bool(args.write_csv),
                write_candidates_sidecar=is_labeled_split,
            )
        except TypeError:
            try:
                export_stats = s4_export.write_submission_workbook(
                    wb,
                    slots,
                    samples_by_slot,
                    frame,
                    out_xlsx_path,
                    conf_threshold=conf_threshold,
                )
            except TypeError:
                export_stats = s4_export.write_submission_workbook(
                    wb,
                    slots,
                    samples_by_slot,
                    frame,
                    out_xlsx_path,
                )

        if is_labeled_split and samples_by_slot:
            eval_raw_samples = _build_grid_eval_samples(
                slots,
                samples_by_slot,
                frame,
                allowed_enums=allowed_enums,
            )

    tracks_exported_above_conf = int(
        export_stats.get("unique_confirmed_tracks", tracks_after_small_removal)
        if isinstance(export_stats, Mapping)
        else tracks_after_small_removal
    )

    # Print explicit per-episode Cleaning & Consolidation Effect report with unambiguous labels
    med_b = clustering_before.get("median_knn_4d_m")
    med_a = clustering_after.get("median_knn_4d_m")
    mean_b = clustering_before.get("mean_knn_4d_m")
    mean_a = clustering_after.get("mean_knn_4d_m")
    hop_b = clustering_before.get("hopkins_4d")
    hop_a = clustering_after.get("hopkins_4d")
    den_b = clustering_before.get("dense_cluster_frac")
    den_a = clustering_after.get("dense_cluster_frac")
    removed_sens_map = sensor_cleaning["input_sensors_removed"]
    removed_sens_txt = (
        ", ".join(f"{k} ({v})" for k, v in removed_sens_map.items())
        if removed_sens_map
        else "none"
    )
    downgraded_txt = (
        ", ".join(sensor_cleaning["sensors_const_range_downgraded"])
        if sensor_cleaning["sensors_const_range_downgraded"]
        else "none"
    )
    print(
        f"  [Cleaning Effect — {episode.episode_id}]\n"
        f"    1. Input sensors: {sensor_cleaning['input_sensors_total']} total -> "
        f"{sensor_cleaning['input_sensors_active_after_cleaning']} active | "
        f"removed={sensor_cleaning['input_sensors_removed_count']} [{removed_sens_txt}] | "
        f"const-range downgraded={sensor_cleaning['sensors_const_range_downgraded_count']} [{downgraded_txt}]\n"
        f"    2. Dropped measurements: {total_dropped_measurements:,} / {n_raw_input:,} "
        f"({total_dropped_pct:.2f}%) -> {len(measurements):,} kept\n"
        f"       - Baseline sanity/lost (v3.1): {removed_sanity_or_lost:,} "
        f"({removed_sanity_or_lost_pct:.2f}%) {sanity_dropped_counts}\n"
        f"       - v3.2 pre-cleaning: {v32_preclean_removed_total:,} "
        f"({v32_preclean_removed_pct:.2f}%) "
        f"[domain_gate={removed_domain_gate:,}{dg_detail}, "
        f"exact_duplicates={removed_exact_dups:,}, "
        f"pass_c_hard_invalid_or_dup={removed_pass_c_hard_invalid:,}, "
        f"pass_c_other={removed_pass_c_other:,}, "
        f"v32_outliers_removed={v32_outliers_removed:,} ({v32_outliers_removed_pct:.2f}%)]\n"
        f"       - Exact dropped_counts: {dropped_counts}"
        + (f"\n       - Unaccounted diff: {unaccounted_dropped:,}" if unaccounted_dropped != 0 else "")
        + "\n"
        f"    3. 4D Clustering (before -> after): "
        f"median_kNN={med_b}m -> {med_a}m | mean_kNN={mean_b}m -> {mean_a}m | "
        f"Hopkins={hop_b} -> {hop_a} | dense_frac={den_b} -> {den_a}\n"
        f"    4. Tracks consolidation: before_connections={tracks_before_connections} "
        f"(confirmed={tracks_stage3_confirmed}, tentative={tracks_stage3_tentative}) -> "
        f"after_connections={tracks_after_connections} (links={track_connections_made}) -> "
        f"after_small_removal={tracks_after_small_removal} (small_removed={small_tracks_removed}) -> "
        f"exported(>={conf_threshold:.2f})={tracks_exported_above_conf}"
    )

    pruning_record: Dict[str, Any] = {
        "split": split_name,
        "episode_id": episode.episode_id,
        "scenario_id": episode.scenario_id,
        "iteration_id": episode.iteration_id,
        "pre_cleaning_enabled": pre_clean_on,
        "post_cleaning_enabled": use_postprocess,
        "domain_gate_enabled": bool(pre_cfg.enable_domain_gate),
        "utility_pruning_enabled": bool(pass_c_enabled),
        **sensor_cleaning,
        "raw_input_measurements": int(n_raw_input),
        "after_pass_a_measurements": int(n_after_pass_a),
        "after_pass_b_measurements": int(n_after_pass_b),
        "final_stage2_measurements": int(len(measurements)),
        "total_dropped_measurements": int(total_dropped_measurements),
        "total_dropped_pct": float(total_dropped_pct),
        "removed_sanity_or_lost": int(removed_sanity_or_lost),
        "removed_sanity_or_lost_pct": float(removed_sanity_or_lost_pct),
        "v32_preclean_removed_total": int(v32_preclean_removed_total),
        "v32_preclean_removed_pct": float(v32_preclean_removed_pct),
        "removed_domain_gate": int(removed_domain_gate),
        "removed_exact_duplicates": int(removed_exact_dups),
        "removed_pass_c_hard_invalid_or_dup": int(removed_pass_c_hard_invalid),
        "removed_pass_c_other": int(removed_pass_c_other),
        "v32_outliers_removed": int(v32_outliers_removed),
        "v32_outliers_removed_pct": float(v32_outliers_removed_pct),
        "unaccounted_dropped": int(unaccounted_dropped),
        "dropped_counts": dropped_counts,
        "baseline_sanity_dropped_counts": sanity_dropped_counts,
        "v32_dropped_counts": v32_dropped_counts,
        "clustering_before": clustering_before,
        "clustering_after": clustering_after,
        "tracks_stage3_confirmed": int(tracks_stage3_confirmed),
        "tracks_stage3_tentative": int(tracks_stage3_tentative),
        "tracks_before_connections": int(tracks_before_connections),
        "track_connections_made": int(track_connections_made),
        "tracks_after_connections": int(tracks_after_connections),
        "small_tracks_removed": int(small_tracks_removed),
        "tracks_after_small_removal": int(tracks_after_small_removal),
        "tracks_exported_above_conf": int(tracks_exported_above_conf),
        "utility_pruning": pass_c_summary,
        "stage2_report": stage2_dict,
    }

    ep_record: Dict[str, Any] = {
        "split": split_name,
        "episode_id": episode.episode_id,
        "scenario_id": episode.scenario_id,
        "iteration_id": episode.iteration_id,
        "interpolation_mode": "time_interpolated_100ms" if args.time_interpolation else "native_no_interpolation",
        "pre_cleaning_enabled": pre_clean_on,
        "track_postprocess_enabled": use_postprocess,
        "operating_conf_threshold": conf_threshold,
        "workbook_path": str(out_xlsx_path),
        "postprocess_report_path": str(postprocess_sidecar_path),
        "export": export_stats,
        "cleaning_effect": {
            "input_sensors_total": sensor_cleaning["input_sensors_total"],
            "input_sensors_removed_count": sensor_cleaning["input_sensors_removed_count"],
            "input_sensors_removed": sensor_cleaning["input_sensors_removed"],
            "sensors_const_range_downgraded": sensor_cleaning["sensors_const_range_downgraded"],
            "raw_measurements_in": int(n_raw_input),
            "total_dropped_measurements": int(total_dropped_measurements),
            "total_dropped_pct": float(total_dropped_pct),
            "removed_sanity_or_lost": int(removed_sanity_or_lost),
            "removed_sanity_or_lost_pct": float(removed_sanity_or_lost_pct),
            "v32_preclean_removed_total": int(v32_preclean_removed_total),
            "v32_preclean_removed_pct": float(v32_preclean_removed_pct),
            "removed_domain_gate": int(removed_domain_gate),
            "removed_exact_duplicates": int(removed_exact_dups),
            "removed_pass_c_hard_invalid_or_dup": int(removed_pass_c_hard_invalid),
            "removed_pass_c_other": int(removed_pass_c_other),
            "v32_outliers_removed": int(v32_outliers_removed),
            "v32_outliers_removed_pct": float(v32_outliers_removed_pct),
            "unaccounted_dropped": int(unaccounted_dropped),
            "dropped_counts": dropped_counts,
            "baseline_sanity_dropped_counts": sanity_dropped_counts,
            "v32_dropped_counts": v32_dropped_counts,
            "clustering_before": clustering_before,
            "clustering_after": clustering_after,
            "tracks_before_connections": tracks_before_connections,
            "track_connections_made": track_connections_made,
            "tracks_after_connections": tracks_after_connections,
            "small_tracks_removed": small_tracks_removed,
            "tracks_after_small_removal": tracks_after_small_removal,
            "tracks_exported_above_conf": tracks_exported_above_conf,
        },
    }
    if post_report_obj is not None:
        ep_record["postprocess"] = _sanitize_for_json(post_report_obj)

    ep_eval_obj: Any = None
    ep_plot_dir = out_root_dir / "plots" / split_name / episode.episode_id

    if is_labeled_split:
        eval_sweeps_fn = getattr(s4_eval, "evaluate_episode_and_sweeps", None)
        if callable(eval_sweeps_fn):
            try:
                ep_eval_obj = eval_sweeps_fn(
                    out_xlsx_path,
                    non_empty_gts,
                    frame,
                    time_interpolated=bool(args.time_interpolation),
                    operating_conf_threshold=conf_threshold,
                    episode_id=episode.episode_id,
                    scenario_id=episode.scenario_id,
                    iteration_id=episode.iteration_id,
                    raw_samples=eval_raw_samples if eval_raw_samples else None,
                )
            except TypeError:
                try:
                    ep_eval_obj = eval_sweeps_fn(
                        out_xlsx_path,
                        non_empty_gts,
                        frame,
                        time_interpolated=bool(args.time_interpolation),
                        operating_conf_threshold=conf_threshold,
                        episode_id=episode.episode_id,
                        scenario_id=episode.scenario_id,
                        iteration_id=episode.iteration_id,
                    )
                except TypeError:
                    ep_eval_obj = eval_sweeps_fn(
                        out_xlsx_path,
                        non_empty_gts,
                        frame,
                        time_interpolated=bool(args.time_interpolation),
                    )

            sweeps_dir = out_root_dir / "sweeps" / split_name
            sweeps_dir.mkdir(parents=True, exist_ok=True)
            conf_df = _extract_sweep_df(ep_eval_obj, "confidence")
            gate_df = _extract_sweep_df(ep_eval_obj, "gate")

            if conf_df is not None:
                _write_dataframe_csv_and_md(
                    conf_df,
                    sweeps_dir / f"{episode.episode_id}_threshold_sweep_confidence{lb}",
                )
            if gate_df is not None:
                _write_dataframe_csv_and_md(
                    gate_df,
                    sweeps_dir / f"{episode.episode_id}_threshold_sweep_gate{lb}",
                )

            summary_dict = _extract_eval_summary_dict(ep_eval_obj)
            ep_record["evaluation"] = summary_dict
            out_xlsx_path.with_suffix(".eval.json").write_text(
                _json_dumps(summary_dict),
                encoding="utf-8",
            )

            if not args.no_plots and conf_df is not None:
                plot_pr_fn = getattr(s4_plots, "plot_precision_recall_and_extensions", None)
                if callable(plot_pr_fn):
                    ep_plot_dir.mkdir(parents=True, exist_ok=True)
                    _invoke_plot_pr(
                        plot_pr_fn,
                        conf_df,
                        ep_plot_dir,
                        f"{display_split.upper()} — {episode.display_name}",
                        operating_conf_threshold=conf_threshold,
                        show=bool(args.show_plots),
                    )
        else:
            legacy_eval = s4_eval.evaluate_submission(
                out_xlsx_path,
                non_empty_gts,
                frame,
                scenario_id=episode.scenario_id,
                iteration_id=episode.iteration_id,
                time_interpolated=bool(args.time_interpolation),
                operating_conf_threshold=conf_threshold,
            )
            ep_record["evaluation"] = legacy_eval
            out_xlsx_path.with_suffix(".eval.json").write_text(
                _json_dumps(legacy_eval),
                encoding="utf-8",
            )

    if not args.no_plots:
        ep_plot_dir.mkdir(parents=True, exist_ok=True)
        plot_geoid_m = 0.0 if args.disable_msl_harmonization else float(pre_report.geoid_undulation_used_m)
        plot_traj_fn = getattr(s4_plots, "plot_trajectories_gt_and_identified", None)
        if callable(plot_traj_fn):
            try:
                plot_traj_fn(
                    out_xlsx_path,
                    episode,
                    ep_plot_dir,
                    ellipse_step_s=args.ellipse_step_s,
                    max_legend_tracks=args.max_legend_tracks,
                    geoid_undulation_m=plot_geoid_m,
                    show=bool(args.show_plots),
                )
            except TypeError:
                plot_traj_fn(out_xlsx_path, episode, ep_plot_dir)
        else:
            s4_plots.plot_all(
                submission_xlsx=out_xlsx_path,
                input_archive=args.input,
                out_dir=ep_plot_dir,
                ellipse_step_s=args.ellipse_step_s,
                max_legend_tracks=args.max_legend_tracks,
                geoid_undulation_m=plot_geoid_m,
                show=args.show_plots,
                episode=episode,
            )
        ep_record["plots_dir"] = str(ep_plot_dir)

    return ep_record, ep_eval_obj, pruning_record


def _extract_sweep_df(obj: Any, kind: str) -> Optional[pd.DataFrame]:
    cand_names = (
        ("conf_sweep_df", "confidence_sweep_df", "confidence_sweep")
        if kind == "confidence"
        else ("gate_sweep_df", "spatial_gate_sweep_df", "gate_sweep")
    )
    for name in cand_names:
        val = getattr(obj, name, None)
        if val is None and isinstance(obj, dict):
            val = obj.get(name)
        if isinstance(val, pd.DataFrame):
            return val
        if isinstance(val, list) and val and isinstance(val[0], dict):
            return pd.DataFrame(val)
    return None


def _extract_eval_summary_dict(eval_obj: Any) -> Dict[str, Any]:
    if hasattr(eval_obj, "to_dict") and callable(eval_obj.to_dict):
        return cast(Dict[str, Any], eval_obj.to_dict())
    if isinstance(eval_obj, dict):
        return eval_obj
    for attr in ("summary", "metrics", "operating_metrics"):
        sub = getattr(eval_obj, attr, None)
        if isinstance(sub, dict):
            return sub
    if hasattr(eval_obj, "__dataclass_fields__"):
        raw = {}
        for k in eval_obj.__dataclass_fields__:
            v = getattr(eval_obj, k)
            if isinstance(v, pd.DataFrame):
                continue
            raw[k] = v
        return raw
    return {}


def _emit_split_and_global_summaries(
    split_evals: Dict[str, List[Any]],
    episode_records: List[Dict[str, Any]],
    out_root_dir: Path,
    lb: str,
    no_plots: bool,
    *,
    operating_conf_threshold: float = 0.30,
    show_plots: bool = False,
) -> None:
    """
    Aggregate per-(Scenario, Iteration) & Global summary statistics across train and val splits,
    enriching performance_summary<lb>.{json,csv,md} with per-episode cleaning & track-consolidation
    counts (separating baseline sanity/lost drops from v3.2 pre-cleaning and statistical outliers).
    """
    agg_fn = getattr(s4_eval, "aggregate_split_evaluations", None)
    plot_pr_fn = getattr(s4_plots, "plot_precision_recall_and_extensions", None)

    clean_by_ep: Dict[str, Dict[str, Any]] = {}
    for rec in episode_records:
        ep_id = str(rec.get("episode_id", ""))
        ce = rec.get("cleaning_effect", {}) or {}
        cb = ce.get("clustering_before", {}) or {}
        ca = ce.get("clustering_after", {}) or {}
        clean_by_ep[ep_id] = {
            "pre_cleaning": bool(rec.get("pre_cleaning_enabled", True)),
            "post_cleaning": bool(rec.get("track_postprocess_enabled", True)),
            "input_sensors_removed": int(ce.get("input_sensors_removed_count", 0)),
            "raw_measurements_in": int(
                ce.get("raw_measurements_in", ce.get("raw_input_measurements", 0))
            ),
            "total_dropped_measurements": int(ce.get("total_dropped_measurements", 0)),
            "total_dropped_pct": float(ce.get("total_dropped_pct", 0.0)),
            "removed_sanity_or_lost": int(ce.get("removed_sanity_or_lost", 0)),
            "v32_preclean_removed_total": int(ce.get("v32_preclean_removed_total", 0)),
            "removed_domain_gate": int(ce.get("removed_domain_gate", 0)),
            "removed_exact_duplicates": int(ce.get("removed_exact_duplicates", 0)),
            "v32_outliers_removed": int(ce.get("v32_outliers_removed", 0)),
            "v32_outliers_removed_pct": float(ce.get("v32_outliers_removed_pct", 0.0)),
            "knn4d_median_before_m": cb.get("median_knn_4d_m"),
            "knn4d_median_after_m": ca.get("median_knn_4d_m"),
            "knn4d_mean_before_m": cb.get("mean_knn_4d_m"),
            "knn4d_mean_after_m": ca.get("mean_knn_4d_m"),
            "tracks_before_connections": int(ce.get("tracks_before_connections", 0)),
            "tracks_after_connections": int(ce.get("tracks_after_connections", 0)),
            "tracks_after_small_removal": int(ce.get("tracks_after_small_removal", 0)),
        }

    summary_payload: Dict[str, Any] = {"splits": {}, "episodes": episode_records}
    flat_rows: List[Dict[str, Any]] = []

    for split_name, results in split_evals.items():
        if not results:
            continue
        display_split = "validation" if split_name == "val" else split_name
        if callable(agg_fn):
            split_sum = agg_fn(results, display_split)
            split_dict = _extract_eval_summary_dict(split_sum)
            summary_payload["splits"][display_split] = split_dict

            split_ep_ids: List[str] = []
            for ep_row in split_dict.get("per_episode", []):
                if isinstance(ep_row, dict):
                    eid = str(ep_row.get("episode_id", "episode"))
                    split_ep_ids.append(eid)
                    flat_rows.append({
                        "split": display_split,
                        "scope": eid,
                        **ep_row,
                        **clean_by_ep.get(eid, {}),
                    })
            glob_metrics = split_dict.get("global", split_dict.get("global_summary"))
            if isinstance(glob_metrics, dict):
                sub_ce = [clean_by_ep[e] for e in split_ep_ids if e in clean_by_ep]
                glob_clean: Dict[str, Any] = {}
                if sub_ce:
                    sum_raw = sum(int(x["raw_measurements_in"]) for x in sub_ce)
                    sum_tot_drop = sum(int(x["total_dropped_measurements"]) for x in sub_ce)
                    sum_v32_out = sum(int(x["v32_outliers_removed"]) for x in sub_ce)
                    glob_clean = {
                        "pre_cleaning": sub_ce[0]["pre_cleaning"],
                        "post_cleaning": sub_ce[0]["post_cleaning"],
                        "input_sensors_removed": sum(int(x["input_sensors_removed"]) for x in sub_ce),
                        "raw_measurements_in": sum_raw,
                        "total_dropped_measurements": sum_tot_drop,
                        "total_dropped_pct": (
                            round(100.0 * sum_tot_drop / sum_raw, 2) if sum_raw > 0 else 0.0
                        ),
                        "removed_sanity_or_lost": sum(int(x["removed_sanity_or_lost"]) for x in sub_ce),
                        "v32_preclean_removed_total": sum(
                            int(x["v32_preclean_removed_total"]) for x in sub_ce
                        ),
                        "removed_domain_gate": sum(int(x["removed_domain_gate"]) for x in sub_ce),
                        "removed_exact_duplicates": sum(int(x["removed_exact_duplicates"]) for x in sub_ce),
                        "v32_outliers_removed": sum_v32_out,
                        "v32_outliers_removed_pct": (
                            round(100.0 * sum_v32_out / sum_raw, 2) if sum_raw > 0 else 0.0
                        ),
                        "knn4d_median_before_m": round(
                            float(np.mean([x["knn4d_median_before_m"] for x in sub_ce if x["knn4d_median_before_m"] is not None])), 3
                        ) if any(x["knn4d_median_before_m"] is not None for x in sub_ce) else None,
                        "knn4d_median_after_m": round(
                            float(np.mean([x["knn4d_median_after_m"] for x in sub_ce if x["knn4d_median_after_m"] is not None])), 3
                        ) if any(x["knn4d_median_after_m"] is not None for x in sub_ce) else None,
                        "knn4d_mean_before_m": round(
                            float(np.mean([x["knn4d_mean_before_m"] for x in sub_ce if x["knn4d_mean_before_m"] is not None])), 3
                        ) if any(x["knn4d_mean_before_m"] is not None for x in sub_ce) else None,
                        "knn4d_mean_after_m": round(
                            float(np.mean([x["knn4d_mean_after_m"] for x in sub_ce if x["knn4d_mean_after_m"] is not None])), 3
                        ) if any(x["knn4d_mean_after_m"] is not None for x in sub_ce) else None,
                        "tracks_before_connections": sum(int(x["tracks_before_connections"]) for x in sub_ce),
                        "tracks_after_connections": sum(int(x["tracks_after_connections"]) for x in sub_ce),
                        "tracks_after_small_removal": sum(int(x["tracks_after_small_removal"]) for x in sub_ce),
                    }
                flat_rows.append({"split": display_split, "scope": "GLOBAL", **glob_metrics, **glob_clean})

            conf_df = _extract_sweep_df(split_sum, "confidence")
            gate_df = _extract_sweep_df(split_sum, "gate")
            sweeps_dir = out_root_dir / "sweeps" / split_name
            sweeps_dir.mkdir(parents=True, exist_ok=True)
            if conf_df is not None:
                _write_dataframe_csv_and_md(
                    conf_df,
                    sweeps_dir / f"{display_split}_global_threshold_sweep_confidence{lb}",
                )
            if gate_df is not None:
                _write_dataframe_csv_and_md(
                    gate_df,
                    sweeps_dir / f"{display_split}_global_threshold_sweep_gate{lb}",
                )
            if not no_plots and conf_df is not None and callable(plot_pr_fn):
                split_plot_dir = out_root_dir / "plots" / split_name
                split_plot_dir.mkdir(parents=True, exist_ok=True)
                _invoke_plot_pr(
                    plot_pr_fn,
                    conf_df,
                    split_plot_dir,
                    f"{display_split.upper()} SPLIT (GLOBAL)",
                    operating_conf_threshold=operating_conf_threshold,
                    show=show_plots,
                )

    if not flat_rows:
        for rec in episode_records:
            ev = rec.get("evaluation")
            if isinstance(ev, dict):
                eid = str(rec["episode_id"])
                row: Dict[str, Any] = {
                    "split": "validation" if rec["split"] == "val" else rec["split"],
                    "episode_id": eid,
                    "interpolation_mode": rec["interpolation_mode"],
                    "operating_conf_threshold": rec["operating_conf_threshold"],
                }
                for k, v in ev.items():
                    if isinstance(v, (int, float, str, bool)) or v is None:
                        row[k] = v
                row.update(clean_by_ep.get(eid, {}))
                flat_rows.append(row)

    (out_root_dir / ("performance_summary%s.json" % lb)).write_text(
        _json_dumps(summary_payload),
        encoding="utf-8",
    )
    if flat_rows:
        df_sum = pd.DataFrame(flat_rows)
        csv_p, md_p = _write_dataframe_csv_and_md(df_sum, out_root_dir / ("performance_summary%s" % lb))
        print(f"\n=== Performance Summary ({csv_p.name} / {md_p.name}) ===")
        print(md_p.read_text(encoding="utf-8"))


def _ingest_one_descriptor(
    desc: EpisodeDescriptor,
    mode_for_ingest: IngestionMode,
    shared_frame: Optional[LocalNEUFrame],
    shared_zf: Optional[zipfile.ZipFile],
    *,
    origin_lla_prior: Optional[Tuple[float, float, float]] = None,
    swap_lat_lon: bool = False,
) -> IngestedEpisode:
    sig = inspect.signature(ingest_episode)
    params = sig.parameters

    extra_kw: Dict[str, Any] = {}
    if "_open_zf" in params:
        extra_kw["_open_zf"] = shared_zf
    if "frame" in params:
        extra_kw["frame"] = shared_frame
    if origin_lla_prior is not None:
        for p_name in ("origin_lla_prior", "train_origin_lla_prior", "origin_prior_lla", "reference_origin_lla"):
            if p_name in params:
                extra_kw[p_name] = origin_lla_prior
                break
    if swap_lat_lon:
        for s_name in ("swap_lat_lon", "force_swap_lat_lon"):
            if s_name in params:
                extra_kw[s_name] = True
                break

    if "mode" in params:
        try:
            return ingest_episode(desc, mode=mode_for_ingest, **extra_kw)
        except ValueError:
            if str(mode_for_ingest) == "test":
                return ingest_episode(
                    desc,
                    mode=cast(IngestionMode, "extrapolate"),
                    **extra_kw,
                )
            raise
    return ingest_episode(desc, **extra_kw)


def _ingest_active_descriptors(
    active_descs: Sequence[EpisodeDescriptor],
    mode_for_ingest: IngestionMode,
    share_scenario_origin: bool,
    shared_zf: Optional[zipfile.ZipFile],
    *,
    origin_lla_prior: Optional[Tuple[float, float, float]] = None,
    swap_lat_lon: bool = False,
) -> Dict[str, IngestedEpisode]:
    ordered = sorted(active_descs, key=lambda d: (d.scenario_id, d.iteration_id))
    scenario_frames: Dict[int, LocalNEUFrame] = {}
    ingested_by_id: Dict[str, IngestedEpisode] = {}

    for desc in ordered:
        shared_frame = scenario_frames.get(desc.scenario_id) if share_scenario_origin else None
        ep = _ingest_one_descriptor(
            desc,
            mode_for_ingest,
            shared_frame,
            shared_zf,
            origin_lla_prior=origin_lla_prior,
            swap_lat_lon=swap_lat_lon,
        )
        if share_scenario_origin and shared_frame is None:
            scenario_frames[desc.scenario_id] = ep.frame
        ingested_by_id[desc.episode_id] = ep

    return ingested_by_id


def _invoke_train_model_on_episodes(
    train_episodes: Sequence[IngestedEpisode],
    pre_cfg_train: PreprocessConfig,
    trk_cfg_train: TrackerConfig,
    post_cfg_train: Optional[PostprocessConfig],
    val_ep_ids: Sequence[str],
    enable_post_cleaning: bool,
) -> TrainedModelArtifact:
    """
    Invoke `train_model_on_episodes` forwarding `postprocess_cfg` (either active Stage 3.5 config
    or pass-through no-op config when `--no-post-cleaning` is set) and `val_episode_ids`.
    """
    sig = inspect.signature(train_model_on_episodes)
    params = sig.parameters

    kw: Dict[str, Any] = {}
    if "val_episode_ids" in params:
        kw["val_episode_ids"] = list(val_ep_ids)
    if post_cfg_train is not None:
        for p_name in ("postprocess_cfg", "post_cfg", "postprocess_config"):
            if p_name in params:
                kw[p_name] = post_cfg_train
                break
    if "enable_track_postprocess" in params:
        kw["enable_track_postprocess"] = bool(enable_post_cleaning)

    artifact = train_model_on_episodes(list(train_episodes), pre_cfg_train, trk_cfg_train, **kw)
    if (
        "val_episode_ids" not in kw
        and is_dataclass(artifact)
        and "val_episode_ids" in getattr(artifact, "__dataclass_fields__", {})
    ):
        try:
            artifact = replace(artifact, val_episode_ids=tuple(val_ep_ids))
        except Exception:
            pass
    return artifact


def _ignored_episode_ids(split_obj: DatasetSplit) -> List[str]:
    for attr in ("ignored_descriptors", "ignored_unlabeled_descriptors", "ignored_labeled_descriptors"):
        val = getattr(split_obj, attr, None)
        if val:
            return [d.episode_id for d in val]
    return []


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Project Meridian v3.2 — Multi-Sensor C-UAS Fusion, Stage 2/3.5 Consolidation & Analytics"
    )
    parser.add_argument(
        "--input",
        default="Testing datasets",
        help="Campaign .zip archive or root directory organized in Scenario <N>/Iteration <M>",
    )
    parser.add_argument(
        "--out-dir",
        default="output",
        help="Output root for track workbooks, trained_model_params.json, summary tables, and plots",
    )
    parser.add_argument(
        "--mode",
        choices=["train_val", "train", "test"],
        default="train_val",
        help=(
            "train_val: extract labeled only, split disjointly by (scenario, iteration), train on train, validate on val; "
            "train: fit on labeled data; "
            "test: ignore labeled data completely, run inference on unlabeled data only."
        ),
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=None,
        help="Fraction of labeled (scenario, iteration) episodes held out for validation (default: 0.25 in train_val, 0.0 in train)",
    )
    parser.add_argument(
        "--val-episodes",
        default=None,
        help="Optional comma-separated validation episode IDs (e.g., scenario_3_iteration_3); overrides --val-ratio",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Deterministic seed for stratified episode-disjoint train/validation partitioning",
    )
    parser.add_argument(
        "--model-params",
        default=None,
        help="Path to trained_model_params.json (loaded in --mode test; optional output override in train_val/train)",
    )

    interp_group = parser.add_mutually_exclusive_group()
    interp_group.add_argument(
        "--time-interpolation",
        dest="time_interpolation",
        action="store_true",
        default=False,
        help=(
            "Resample tracks onto 100 ms UTC grid (using ResultTemplate/ or synthetic 100 ms grid). "
            "Default (off): emit target identification & tracking at native sensor timestamps."
        ),
    )
    interp_group.add_argument(
        "--no-time-interpolation",
        dest="time_interpolation",
        action="store_false",
        help="Emit target identification & tracking at native sensor timestamps without 100 ms grid interpolation.",
    )

    parser.add_argument(
        "--smoothing",
        choices=["none", "fixed_lag", "batch"],
        default="batch",
        help="Active when --time-interpolation is passed (none = causal grid prediction; fixed_lag/batch = IMM-URTS)",
    )
    parser.add_argument(
        "--lag-s",
        type=float,
        default=2.0,
        help="Fixed-lag URTS window in seconds when --time-interpolation --smoothing fixed_lag is used",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=None,
        help="Optional override for target identification confidence threshold tau_conf (defaults to learned tau_conf*)",
    )
    parser.add_argument(
        "--share-scenario-origin",
        action="store_true",
        default=False,
        help="Share one LocalNEUFrame origin across iterations of the same Scenario <N>",
    )
    parser.add_argument(
        "--template-dir",
        default=None,
        help="Optional override directory of scenario_<N>_iteration_<M>.xlsx templates when --time-interpolation is set",
    )
    parser.add_argument(
        "--write-csv",
        action="store_true",
        default=False,
        help="Emit companion 19-column .csv track file alongside each scenario_<N>_iteration_<M>.xlsx workbook",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        default=False,
        help="Disable automatic generation of PR/extension sweep PNGs and GT/identified trajectory PNGs",
    )
    parser.add_argument("--ellipse-step-s", type=float, default=3.0)
    parser.add_argument("--max-legend-tracks", type=int, default=10)
    parser.add_argument("--show-plots", action="store_true", default=False)
    parser.add_argument("--retroactive-confirm", action="store_true", default=False)
    parser.add_argument("--causal-attributes", action="store_true", default=False)
    parser.add_argument("--geoid-undulation-m", type=float, default=None)
    parser.add_argument("--disable-msl-harmonization", action="store_true", default=False)
    parser.add_argument("--disable-static-clutter-map", action="store_true", default=False)
    parser.add_argument("--preserve-lost-cues", action="store_true", default=False)
    parser.add_argument("--drop-quarantined", action="store_true", default=False)

    # Master A/B switches for Stage 2 Pre-Cleaning & Stage 3.5 Post-Cleaning
    parser.add_argument(
        "--pre-cleaning",
        default=True,
        action=argparse.BooleanOptionalAction,
        help=(
            "Master switch for v3.2 Stage 2 preprocessing data cleaning: domain gate, constant-range "
            "camera downgrade, alt=0 Cyber/RF POS_2D downcast, exact dedup, frozen-hold R-inflation, "
            "and Pass C low-utility outlier pruning (default: --pre-cleaning; pass --no-pre-cleaning to disable)."
        ),
    )
    parser.add_argument(
        "--disable-pre-cleaning",
        action="store_true",
        default=False,
        help="Alias for --no-pre-cleaning (disables all v3.2 Stage 2 preprocessing cleaning for A/B comparison).",
    )
    parser.add_argument(
        "--post-cleaning",
        default=True,
        action=argparse.BooleanOptionalAction,
        help=(
            "Master switch for v3.2 Stage 3.5 postprocessing track consolidation: fragment stitching, "
            "optional joint URTS re-smoothing, and short/unconfirmed tracklet removal "
            "(default: --post-cleaning; pass --no-post-cleaning to disable)."
        ),
    )
    parser.add_argument(
        "--disable-post-cleaning",
        action="store_true",
        default=False,
        help="Alias for --no-post-cleaning (disables Stage 3.5 track stitching and short-track pruning).",
    )

    # Granular Project Meridian v3.2 Stage 2 & Stage 3.5 CLI flags
    parser.add_argument(
        "--disable-domain-gate",
        action="store_true",
        default=False,
        help="Disable Stage 2 Pass A physical C-UAS operational envelope domain gate",
    )
    parser.add_argument(
        "--max-range-m",
        type=float,
        default=5000.0,
        help="Maximum horizontal/3D operational C-UAS domain range in meters from scenario origin (default: 5000.0)",
    )
    parser.add_argument(
        "--min-alt-m",
        type=float,
        default=-50.0,
        help="Minimum WGS 84 altitude in meters for Stage 2 domain gate (default: -50.0)",
    )
    parser.add_argument(
        "--max-alt-m",
        type=float,
        default=1000.0,
        help="Maximum WGS 84 altitude in meters for Stage 2 domain gate (default: 1000.0)",
    )
    parser.add_argument(
        "--max-speed-mps",
        type=float,
        default=60.0,
        help="Maximum trusted target speed in m/s for Stage 2 domain gate (default: 60.0)",
    )
    parser.add_argument(
        "--disable-utility-pruning",
        action="store_true",
        default=False,
        help="Disable Stage 2 Pass C low-utility outlier pruning",
    )
    parser.add_argument(
        "--swap-lat-lon",
        action="store_true",
        default=False,
        help="Force (lat, lon) mirror-swap rescue during ingestion and Stage 2 preprocessing",
    )
    parser.add_argument(
        "--disable-track-postprocess",
        action="store_true",
        default=False,
        help="Alias for --no-post-cleaning: disable Stage 3.5 tracklet stitching and micro-tracklet pruning",
    )
    parser.add_argument(
        "--stitch-max-gap-s",
        type=float,
        default=15.0,
        help="Maximum temporal gap in seconds for Stage 3.5 tracklet stitching (default: 15.0)",
    )
    parser.add_argument(
        "--stitch-max-overlap-s",
        type=float,
        default=1.5,
        help="Maximum temporal overlap in seconds for Stage 3.5 tracklet stitching (default: 1.5)",
    )
    parser.add_argument(
        "--stitch-max-dist-m",
        type=float,
        default=450.0,
        help="Maximum kinematic gap distance in meters for Stage 3.5 tracklet stitching (default: 450.0)",
    )
    parser.add_argument(
        "--stitch-fit-rmse-m",
        type=float,
        default=45.0,
        help="Maximum constant-velocity bridge RMSE in meters for Stage 3.5 stitching (default: 45.0)",
    )
    parser.add_argument(
        "--post-smooth-stitched",
        action="store_true",
        default=False,
        help="Run joint 7D IMM-URTS raw-measurement re-smoothing across stitched Stage 3.5 tracklet chains",
    )
    parser.add_argument(
        "--min-track-duration-s",
        type=float,
        default=4.0,
        help="Minimum track duration in seconds to survive Stage 3.5 pruning (default: 4.0)",
    )
    parser.add_argument(
        "--min-track-hits",
        type=int,
        default=4,
        help="Minimum non-frozen track hits to survive Stage 3.5 pruning (default: 4)",
    )
    parser.add_argument(
        "--no-suffix",
        action="store_true",
        default=False,
        help="Do not use suffix in folder and file names (default: False)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    pre_clean_on = _is_pre_cleaning_enabled(args)
    post_clean_on = _is_post_cleaning_enabled(args)
    lb: str = "" if args.no_suffix else (("_both" if post_clean_on else "_pre") if pre_clean_on else ("_post" if post_clean_on else "_none"))
    out_root_dir = Path(args.out_dir.rstrip('/') + lb)
    out_root_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Config] pre_cleaning={'ENABLED' if pre_clean_on else 'DISABLED'} | "
        f"post_cleaning={'ENABLED' if post_clean_on else 'DISABLED'} | "
        f"time_interpolation={'100ms_grid' if args.time_interpolation else 'native'}"
    )

    descriptors = discover_episodes(args.input, allow_single_episode_fallback=False)
    if not descriptors:
        raise ValueError(f"No Scenario <N>/Iteration <M> episodes discovered under {args.input!r}.")

    explicit_val_eps = (
        [tok.strip() for tok in args.val_episodes.split(",") if tok.strip()]
        if args.val_episodes
        else None
    )

    if args.mode in ("train_val", "train"):
        if args.val_ratio is not None:
            eff_val_ratio = float(args.val_ratio)
        else:
            eff_val_ratio = 0.0 if (args.mode == "train" and explicit_val_eps is None) else 0.25

        dataset_split: DatasetSplit = split_labeled_episodes(
            descriptors,
            val_ratio=eff_val_ratio,
            val_episodes=explicit_val_eps,
            seed=args.split_seed,
        )
        train_descs = list(dataset_split.train_descriptors)
        val_descs = list(dataset_split.val_descriptors)
        if not train_descs:
            raise ValueError(f"No labeled training episodes found in {args.input!r} for --mode {args.mode}.")

        train_keys = {(d.scenario_id, d.iteration_id) for d in train_descs}
        val_keys = {(d.scenario_id, d.iteration_id) for d in val_descs}
        if not train_keys.isdisjoint(val_keys):
            raise AssertionError(f"Disjoint split violation: overlap={train_keys & val_keys}")

        active_descs = train_descs + val_descs
        print(
            f"[Split] mode={args.mode} | train={[d.episode_id for d in train_descs]} | "
            f"val={[d.episode_id for d in val_descs]} | "
            f"ignored_unlabeled={_ignored_episode_ids(dataset_split)}"
        )

        with ExitStack() as stack:
            shared_zf: Optional[zipfile.ZipFile] = None
            if active_descs and active_descs[0].is_zip:
                shared_zf = stack.enter_context(zipfile.ZipFile(active_descs[0].root_path, "r"))
            scratch_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="meridian_tpl_")))

            ingested_map = _ingest_active_descriptors(
                active_descs,
                mode_for_ingest=cast(IngestionMode, "train"),
                share_scenario_origin=args.share_scenario_origin,
                shared_zf=shared_zf,
                swap_lat_lon=bool(args.swap_lat_lon),
            )

            train_episodes = [ingested_map[d.episode_id] for d in train_descs]
            val_episodes = [ingested_map[d.episode_id] for d in val_descs]

            pre_cfg_train = _build_preprocess_config(None, args, args.geoid_undulation_m)
            trk_cfg_train = TrackerConfig(
                smoothing_mode="none",
                smoothing_lag_s=args.lag_s,
                smooth_attributes=not args.causal_attributes,
                retroactive_confirm_export=args.retroactive_confirm,
            )
            post_cfg_train = _build_postprocess_config(None, args, trk_cfg=trk_cfg_train)

            val_ep_ids = [d.episode_id for d in val_descs]
            print(f"[Train] Fitting TrainedModelArtifact across {len(train_episodes)} training episode(s) ...")
            artifact = _invoke_train_model_on_episodes(
                train_episodes=train_episodes,
                pre_cfg_train=pre_cfg_train,
                trk_cfg_train=trk_cfg_train,
                post_cfg_train=post_cfg_train,
                val_ep_ids=val_ep_ids,
                enable_post_cleaning=post_clean_on,
            )
            campaign_origin_prior = (
                _extract_origin_prior_from_artifact(artifact)
                or _compute_campaign_origin_prior(train_episodes)
            )
            artifact = _attach_origin_prior_to_artifact(artifact, campaign_origin_prior)

            model_out_path = (
                Path(args.model_params)
                if args.model_params
                else (out_root_dir / "trained_model_params.json")
            )
            _save_trained_artifact(artifact, model_out_path, origin_lla_prior=campaign_origin_prior)
            if model_out_path.resolve() != (out_root_dir / "trained_model_params.json").resolve():
                _save_trained_artifact(
                    artifact,
                    out_root_dir / "trained_model_params.json",
                    origin_lla_prior=campaign_origin_prior,
                )

            learned_tau = float(getattr(artifact, "optimal_conf_threshold", 0.30))
            eff_tau = float(args.conf_threshold) if args.conf_threshold is not None else learned_tau
            print(
                f"[Train] Saved {model_out_path} | learned optimal_conf_threshold={learned_tau:.2f} "
                f"(active={eff_tau:.2f})"
            )

            split_evals: Dict[str, List[Any]] = {"train": [], "val": []}
            episode_records: List[Dict[str, Any]] = []
            pruning_records: List[Dict[str, Any]] = []

            for split_label, desc_list, ep_list in (
                ("train", train_descs, train_episodes),
                ("val", val_descs, val_episodes),
            ):
                for desc, ep in zip(desc_list, ep_list):
                    cal_for_ep, same_scen = _select_calibration_for_scenario(artifact, desc.scenario_id)
                    tpl_path = (
                        _materialize_template_for_episode(desc, args.template_dir, shared_zf, scratch_dir)
                        if args.time_interpolation
                        else None
                    )
                    priors = _load_friendly_priors_if_needed(ep, shared_zf)
                    out_xlsx = out_root_dir / desc.submission_filename
                    rec, ev_obj, prune_rec = _run_episode_inference_and_eval(
                        episode=ep,
                        split_name=split_label,
                        out_xlsx_path=out_xlsx,
                        out_root_dir=out_root_dir,
                        lb=lb,
                        args=args,
                        artifact=artifact,
                        cal_params=cal_for_ep,
                        same_scenario_cal=same_scen,
                        conf_threshold=eff_tau,
                        template_path=tpl_path,
                        friendly_priors=priors,
                    )
                    episode_records.append(rec)
                    pruning_records.append(prune_rec)
                    if ev_obj is not None:
                        split_evals[split_label].append(ev_obj)

            _emit_pruning_and_cleaning_summaries(pruning_records, out_root_dir, lb)
            _emit_split_and_global_summaries(
                split_evals,
                episode_records,
                out_root_dir,
                lb,
                args.no_plots,
                operating_conf_threshold=eff_tau,
                show_plots=bool(args.show_plots),
            )

    elif args.mode == "test":
        test_split = select_test_episodes(descriptors)
        test_descs = list(test_split.test_descriptors)
        if not test_descs:
            raise ValueError(f"No unlabeled test episodes found under {args.input!r} for --mode test.")

        model_in_path = (
            Path(args.model_params)
            if args.model_params
            else (out_root_dir / "trained_model_params.json")
        )
        if not model_in_path.is_file():
            raise FileNotFoundError(
                f"--mode test requires a trained model artifact at {model_in_path}. "
                f"Run --mode train_val first or pass --model-params <trained_model_params.json>."
            )
        artifact, train_origin_prior = _load_trained_artifact(model_in_path)
        learned_tau = float(getattr(artifact, "optimal_conf_threshold", 0.30))
        eff_tau = float(args.conf_threshold) if args.conf_threshold is not None else learned_tau

        print(
            f"[Test] Loaded {model_in_path} | test_episodes={[d.episode_id for d in test_descs]} | "
            f"ignored_labeled={_ignored_episode_ids(test_split)} | "
            f"origin_prior={train_origin_prior} | "
            f"tau_conf={eff_tau:.2f}"
        )

        with ExitStack() as stack:
            shared_zf = (
                stack.enter_context(zipfile.ZipFile(test_descs[0].root_path, "r"))
                if test_descs[0].is_zip
                else None
            )
            scratch_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="meridian_tpl_")))

            ingested_map = _ingest_active_descriptors(
                test_descs,
                mode_for_ingest=cast(IngestionMode, "test"),
                share_scenario_origin=args.share_scenario_origin,
                shared_zf=shared_zf,
                origin_lla_prior=train_origin_prior,
                swap_lat_lon=bool(args.swap_lat_lon),
            )

            test_records: List[Dict[str, Any]] = []
            pruning_records: List[Dict[str, Any]] = []
            for desc in test_descs:
                ep = ingested_map[desc.episode_id]
                cal_for_ep, same_scen = _select_calibration_for_scenario(artifact, desc.scenario_id)
                tpl_path = (
                    _materialize_template_for_episode(desc, args.template_dir, shared_zf, scratch_dir)
                    if args.time_interpolation
                    else None
                )
                priors = _load_friendly_priors_if_needed(ep, shared_zf)
                out_xlsx = out_root_dir / desc.submission_filename
                rec, _, prune_rec = _run_episode_inference_and_eval(
                    episode=ep,
                    split_name="test",
                    out_xlsx_path=out_xlsx,
                    out_root_dir=out_root_dir,
                    lb=lb,
                    args=args,
                    artifact=artifact,
                    cal_params=cal_for_ep,
                    same_scenario_cal=same_scen,
                    conf_threshold=eff_tau,
                    template_path=tpl_path,
                    friendly_priors=priors,
                )
                test_records.append(rec)
                pruning_records.append(prune_rec)

            _emit_pruning_and_cleaning_summaries(pruning_records, out_root_dir, lb)
            (out_root_dir / "test_episodes_summary.json").write_text(
                _json_dumps({"episodes": test_records}),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
