from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, is_dataclass, replace
import json
import math
from pathlib import Path
import shutil
import sys
from os.path import join
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast
import warnings
import zipfile

import numpy as np
import pandas as pd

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
    TrainedModelArtifact,
)
from stage2.preprocess import PreprocessConfig, sanitize_and_harmonize, score_and_mask_clutter
from stage3.attributes import (
    CLASSIFICATION_ENUM,
    FREQ_BAND_ENUM,
    IDENTITY_ENUM,
    PROTOCOL_ENUM,
    SERIAL_NUMBER_ENUM,
    UAV_MODEL_ENUM,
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
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_for_json(v) for v in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        return _sanitize_for_json(asdict(obj))
    return obj


def _json_dumps(payload: Any) -> str:
    return json.dumps(_sanitize_for_json(payload), indent=2)


def _clone_measurements(measurements: Sequence[CanonicalMeasurement]) -> List[CanonicalMeasurement]:
    """Deep-copy mutable arrays and flag lists on CanonicalMeasurement before Stage 2 mutation."""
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
        cloned.append(CanonicalMeasurement(**fields))
    return cloned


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
    """
    Only inherit a training geoid undulation when calibration parameters originate from the
    same Scenario <N> and show <= 1.0 m divergence. Geographically distinct test scenarios
    resolve their own local EGM96/EGM2008 geoid height directly (Math Spec §3.1 Step 3).
    """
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
    """
    Use exact same-scenario calibration biases/clocks when Scenario <N> was present in training.
    For sensors only seen in OTHER scenarios (global_cal fallback), inherit empirical noise
    floors (recommended_R_diag & range_convention) without transferring site/mounting biases.
    """
    per_scen = getattr(artifact, "per_scenario_cal_params", None) or {}
    scen_entry = per_scen.get(scenario_id)
    if scen_entry is None:
        scen_entry = per_scen.get(str(scenario_id))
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


def _extract_dataclass_overrides(artifact: Optional[TrainedModelArtifact], attr_names: Sequence[str], cls: Any) -> Dict[str, Any]:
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


def _build_preprocess_config(
    artifact: Optional[TrainedModelArtifact],
    args: argparse.Namespace,
    eff_geoid_m: Optional[float],
) -> PreprocessConfig:
    kw = _extract_dataclass_overrides(
        artifact,
        ("preprocess_cfg", "preprocess_config"),
        PreprocessConfig,
    )
    kw["apply_msl_to_wgs84"] = not args.disable_msl_harmonization
    kw["geoid_undulation_m"] = eff_geoid_m
    kw["enable_static_clutter_map"] = not args.disable_static_clutter_map
    kw["drop_lost_state"] = not args.preserve_lost_cues
    kw["drop_quarantined"] = args.drop_quarantined
    return PreprocessConfig(**kw)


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
    kw["smoothing_mode"] = args.smoothing if args.time_interpolation else "none"
    kw["smoothing_lag_s"] = args.lag_s
    kw["smooth_attributes"] = not args.causal_attributes
    kw["retroactive_confirm_export"] = args.retroactive_confirm
    if "conf_threshold" in TrackerConfig.__dataclass_fields__:
        kw["conf_threshold"] = (
            min(float(conf_threshold), 0.05) if is_labeled_split else float(conf_threshold)
        )

    # Reconstruct nested dataclass fields that were flattened to dicts by asdict()
    for field_name, field_obj in TrackerConfig.__dataclass_fields__.items():
        if field_name in kw and isinstance(kw[field_name], dict):
            # Try to reconstruct using the field's declared type
            from stage3.tracker import TrackerConfig as TC
            ann = field_obj.type
            # Check if the annotation refers to a dataclass
            if isinstance(ann, str):
                # Resolve common nested config types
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


def _materialize_template_for_episode(
    desc: EpisodeDescriptor,
    template_dir: Optional[str],
    shared_zf: Optional[zipfile.ZipFile],
    scratch_dir: Path,
) -> Optional[Path]:
    """
    Resolve ResultTemplate workbook for --time-interpolation:
      1. External --template-dir override if present.
      2. Embedded ResultTemplate/scenario_<N>_iteration_<M>.xlsx discovered on EpisodeDescriptor.
    """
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
    """Retrieve FriendlyUASPriors parsed by ingest_episode or parse FriendDroneList members if present."""
    for attr_name in ("friendly_uas_priors", "friend_priors"):
        existing = getattr(episode, attr_name, None)
        if existing is not None:
            return existing

    desc = getattr(episode, "descriptor", None)
    members = getattr(desc, "friend_drone_list_members", ()) if desc is not None else ()
    if not members:
        return None

    import stage1.ingest as s1_ingest

    for fn_name in ("load_friend_drone_priors", "load_friendly_uas_priors", "parse_friend_drone_list"):
        loader = getattr(s1_ingest, fn_name, None)
        if callable(loader):
            try:
                return loader(desc, _open_zf=shared_zf)
            except TypeError:
                return loader(desc)
    return None


def _save_trained_artifact(artifact: TrainedModelArtifact, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(artifact, "to_json") and callable(artifact.to_json):
        try:
            res = artifact.to_json(out_path)
        except TypeError:
            res = artifact.to_json()
        if isinstance(res, str) and not out_path.is_file():
            out_path.write_text(res, encoding="utf-8")
        return
    out_path.write_text(_json_dumps(asdict(artifact)), encoding="utf-8")


def _load_trained_artifact(model_path: Path) -> TrainedModelArtifact:
    if hasattr(TrainedModelArtifact, "from_json") and callable(TrainedModelArtifact.from_json):
        try:
            return TrainedModelArtifact.from_json(model_path)
        except (TypeError, OSError):
            return TrainedModelArtifact.from_json(model_path.read_text(encoding="utf-8"))
    raw = json.loads(model_path.read_text(encoding="utf-8"))
    if hasattr(TrainedModelArtifact, "__dataclass_fields__"):
        valid = set(TrainedModelArtifact.__dataclass_fields__.keys())
        raw = {k: v for k, v in raw.items() if k in valid}
    return TrainedModelArtifact(**raw)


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
    """
    Build an in-memory `stage4.evaluate.EvalTrackSample` aligned with `stage4.exporter` rounding
    while preserving exact 3D NEU filter velocities and unthresholded `uas_confidence` scores.
    """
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
    samples_by_slot: Dict[int, List[SampledTrackState]],
    frame: LocalNEUFrame,
    allowed_enums: Optional[Dict[int, Sequence[str]]] = None,
) -> List[Any]:
    out: List[Any] = []
    for slot_idx, slot in enumerate(slots):
        slot_samples = samples_by_slot.get(slot_idx, [])
        if not slot_samples:
            continue
        for smp in s4_export._dedup_samples_by_uuid_keep_latest(slot_samples):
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


def _run_episode_inference_and_eval(
    episode: IngestedEpisode,
    split_name: str,
    out_xlsx_path: Path,
    out_root_dir: Path,
    args: argparse.Namespace,
    artifact: Optional[TrainedModelArtifact],
    cal_params: Dict[str, SensorCalibrationParams],
    same_scenario_cal: bool,
    conf_threshold: float,
    template_path: Optional[Path],
    friendly_priors: Optional[FriendlyUASPriors],
) -> Tuple[Dict[str, Any], Any]:
    """
    Execute Stage 2 -> Stage 3 -> Stage 4 export, evaluation/sweeps (for train & val),
    and trajectory/PR plots for one episode.
    """
    out_xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    raw_measurements = _clone_measurements(episode.measurements)
    gt_tracks = episode.gt_tracks
    non_empty_gts = episode.non_empty_gt_tracks
    frame = episode.frame

    is_labeled_split = split_name in ("train", "val") and bool(non_empty_gts)
    display_split = "validation" if split_name == "val" else split_name

    eff_geoid_m = args.geoid_undulation_m
    if cal_params and eff_geoid_m is None and not args.disable_msl_harmonization:
        eff_geoid_m = _extract_inherited_geoid_undulation_same_scenario(cal_params, same_scenario_cal)

    pre_cfg = _build_preprocess_config(artifact, args, eff_geoid_m)
    cfg = _build_tracker_config(artifact, args, conf_threshold, is_labeled_split)
    floor_ratio = float(getattr(cfg, "calibrated_r_floor_ratio", 0.75))

    measurements, pre_report = sanitize_and_harmonize(raw_measurements, frame, cfg=pre_cfg)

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

    measurements, pre_report = score_and_mask_clutter(measurements, cfg=pre_cfg, report=pre_report)
    out_xlsx_path.with_suffix(".stage2.json").write_text(
        _json_dumps(pre_report.to_dict()),
        encoding="utf-8",
    )

    try:
        tracker = MultiTargetTracker(cfg=cfg, cal_params=cal_params, friendly_priors=friendly_priors)
    except TypeError:
        tracker = MultiTargetTracker(cfg=cfg, cal_params=cal_params)

    raw_scans = group_measurements_into_scans(measurements, scan_window_ns=cfg.scan_window_ns)

    print(
        f"\n=== [{episode.display_name} | split={display_split} | "
        f"interp={'100ms_grid' if args.time_interpolation else 'native_timestamps'} | "
        f"tau_conf={conf_threshold:.2f}] ==="
    )

    eval_raw_samples: List[Any] = []

    if not args.time_interpolation:
        scans = _partition_scans_homogeneous(raw_scans, boundary_timestamps_ns=None)
        for _, scan_batch in scans:
            tracker.process_scan(scan_batch)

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

        boundary_ts = [slot.timestamp_ns for slot in slots]
        lag_bound_ns: Optional[int] = None
        if cfg.smoothing_mode == "fixed_lag" and slots:
            lag_bound_ns = slots[-1].timestamp_ns + int(round(cfg.smoothing_lag_s * 1e9))
            boundary_ts.append(cast(int, lag_bound_ns))

        scans = _partition_scans_homogeneous(raw_scans, boundary_timestamps_ns=boundary_ts)
        samples_by_slot: Dict[int, List[SampledTrackState]] = {}
        scan_idx = 0
        n_scans = len(scans)

        for slot_idx, slot in enumerate(slots):
            while scan_idx < n_scans and scans[scan_idx][0] <= slot.timestamp_ns:
                tracker.process_scan(scans[scan_idx][1])
                scan_idx += 1
            if cfg.smoothing_mode == "none":
                active = tracker.sample_active_tracks(slot.timestamp_ns)
                if active:
                    samples_by_slot[slot_idx] = active
            else:
                tracker.step_grid_tick(slot_idx, slot.timestamp_ns)

        if cfg.smoothing_mode != "none":
            while scan_idx < n_scans and (lag_bound_ns is None or scans[scan_idx][0] <= lag_bound_ns):
                tracker.process_scan(scans[scan_idx][1])
                scan_idx += 1
            samples_by_slot = tracker.finalize_smoothing()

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

    ep_record: Dict[str, Any] = {
        "split": split_name,
        "episode_id": episode.episode_id,
        "scenario_id": episode.scenario_id,
        "iteration_id": episode.iteration_id,
        "interpolation_mode": "time_interpolated_100ms" if args.time_interpolation else "native_no_interpolation",
        "operating_conf_threshold": conf_threshold,
        "workbook_path": str(out_xlsx_path),
        "export": export_stats,
    }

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
                    sweeps_dir / f"{episode.episode_id}_threshold_sweep_confidence",
                )
            if gate_df is not None:
                _write_dataframe_csv_and_md(
                    gate_df,
                    sweeps_dir / f"{episode.episode_id}_threshold_sweep_gate",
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

    return ep_record, ep_eval_obj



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
    no_plots: bool,
    *,
    operating_conf_threshold: float = 0.30,
    show_plots: bool = False,
) -> None:
    """
    Aggregate per-(Scenario, Iteration) & Global summary statistics across train and val splits,
    write performance_summary.{json,csv,md}, global sweep tables, and global PR/extension plots.
    """
    agg_fn = getattr(s4_eval, "aggregate_split_evaluations", None)
    plot_pr_fn = getattr(s4_plots, "plot_precision_recall_and_extensions", None)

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

            for ep_row in split_dict.get("per_episode", []):
                if isinstance(ep_row, dict):
                    flat_rows.append({"split": display_split, "scope": ep_row.get("episode_id", "episode"), **ep_row})
            glob_metrics = split_dict.get("global", split_dict.get("global_summary"))
            if isinstance(glob_metrics, dict):
                flat_rows.append({"split": display_split, "scope": "GLOBAL", **glob_metrics})

            conf_df = _extract_sweep_df(split_sum, "confidence")
            gate_df = _extract_sweep_df(split_sum, "gate")
            sweeps_dir = out_root_dir / "sweeps" / split_name
            sweeps_dir.mkdir(parents=True, exist_ok=True)
            if conf_df is not None:
                _write_dataframe_csv_and_md(
                    conf_df,
                    sweeps_dir / f"{display_split}_global_threshold_sweep_confidence",
                )
            if gate_df is not None:
                _write_dataframe_csv_and_md(
                    gate_df,
                    sweeps_dir / f"{display_split}_global_threshold_sweep_gate",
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
                row: Dict[str, Any] = {
                    "split": "validation" if rec["split"] == "val" else rec["split"],
                    "episode_id": rec["episode_id"],
                    "interpolation_mode": rec["interpolation_mode"],
                    "operating_conf_threshold": rec["operating_conf_threshold"],
                }
                for k, v in ev.items():
                    if isinstance(v, (int, float, str, bool)) or v is None:
                        row[k] = v
                flat_rows.append(row)

    (out_root_dir / "performance_summary.json").write_text(
        _json_dumps(summary_payload),
        encoding="utf-8",
    )
    if flat_rows:
        df_sum = pd.DataFrame(flat_rows)
        csv_p, md_p = _write_dataframe_csv_and_md(df_sum, out_root_dir / "performance_summary")
        print(f"\n=== Performance Summary ({csv_p.name} / {md_p.name}) ===")
        print(md_p.read_text(encoding="utf-8"))


def _ingest_one_descriptor(
    desc: EpisodeDescriptor,
    mode_for_ingest: IngestionMode,
    shared_frame: Optional[LocalNEUFrame],
    shared_zf: Optional[zipfile.ZipFile],
) -> IngestedEpisode:
    try:
        return ingest_episode(desc, mode=mode_for_ingest, frame=shared_frame, _open_zf=shared_zf)
    except ValueError:
        if str(mode_for_ingest) == "test":
            return ingest_episode(
                desc,
                mode=cast(IngestionMode, "extrapolate"),
                frame=shared_frame,
                _open_zf=shared_zf,
            )
        raise
    except TypeError:
        return ingest_episode(desc, frame=shared_frame, _open_zf=shared_zf)


def _ingest_active_descriptors(
    active_descs: Sequence[EpisodeDescriptor],
    mode_for_ingest: IngestionMode,
    share_scenario_origin: bool,
    shared_zf: Optional[zipfile.ZipFile],
) -> Dict[str, IngestedEpisode]:
    """
    Ingest each active descriptor AT MOST ONCE.
    When --share-scenario-origin is enabled, scenarios are ingested in ascending iteration order
    so the earliest active iteration's LocalNEUFrame is reused directly without double CSV parsing.
    """
    ordered = sorted(active_descs, key=lambda d: (d.scenario_id, d.iteration_id))
    scenario_frames: Dict[int, LocalNEUFrame] = {}
    ingested_by_id: Dict[str, IngestedEpisode] = {}

    for desc in ordered:
        shared_frame = scenario_frames.get(desc.scenario_id) if share_scenario_origin else None
        ep = _ingest_one_descriptor(desc, mode_for_ingest, shared_frame, shared_zf)
        if share_scenario_origin and shared_frame is None:
            scenario_frames[desc.scenario_id] = ep.frame
        ingested_by_id[desc.episode_id] = ep

    return ingested_by_id


def _ignored_episode_ids(split_obj: DatasetSplit) -> List[str]:
    for attr in ("ignored_descriptors", "ignored_unlabeled_descriptors", "ignored_labeled_descriptors"):
        val = getattr(split_obj, attr, None)
        if val:
            return [d.episode_id for d in val]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project Meridian v3.0 — Multi-Sensor C-UAS Fusion, Disjoint Train/Val/Test & Analytics"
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
    parser.add_argument(
        "--no-time-interpolation",
        action="store_false",
        default=True,  # False
        help=(
            "Default (off): emit target identification & tracking at native sensor timestamps without interpolation. "
            "When passed: resample onto 100 ms UTC grid (using ResultTemplate/ or synthetic 100 ms grid)."
        ),
    )
    parser.add_argument(
        "--smoothing",
        choices=["none", "fixed_lag", "batch"],
        default="batch",  # "none"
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

    args = parser.parse_args()

    out_root_dir = Path(args.out_dir)
    out_root_dir.mkdir(parents=True, exist_ok=True)

    # Functional Spec §2.1 & §5.1: allow_single_episode_fallback defaults to False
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

        # Enforce disjointness contract explicitly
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

            # Unlabeled episodes are NEVER opened here
            ingested_map = _ingest_active_descriptors(
                active_descs,
                mode_for_ingest=cast(IngestionMode, "train"),
                share_scenario_origin=args.share_scenario_origin,
                shared_zf=shared_zf,
            )

            train_episodes = [ingested_map[d.episode_id] for d in train_descs]
            val_episodes = [ingested_map[d.episode_id] for d in val_descs]

            pre_cfg_train = PreprocessConfig(
                apply_msl_to_wgs84=not args.disable_msl_harmonization,
                geoid_undulation_m=args.geoid_undulation_m,
                enable_static_clutter_map=not args.disable_static_clutter_map,
                drop_lost_state=not args.preserve_lost_cues,
                drop_quarantined=args.drop_quarantined,
            )
            trk_cfg_train = TrackerConfig(
                smoothing_mode="none",
                smoothing_lag_s=args.lag_s,
                smooth_attributes=not args.causal_attributes,
                retroactive_confirm_export=args.retroactive_confirm,
            )

            val_ep_ids = [d.episode_id for d in val_descs]
            print(f"[Train] Fitting TrainedModelArtifact across {len(train_episodes)} training episode(s) ...")
            try:
                artifact = train_model_on_episodes(
                    train_episodes,
                    pre_cfg_train,
                    trk_cfg_train,
                    val_episode_ids=val_ep_ids,
                )
            except TypeError:
                artifact = train_model_on_episodes(
                    train_episodes,
                    pre_cfg_train,
                    trk_cfg_train,
                )
                if is_dataclass(artifact) and "val_episode_ids" in getattr(artifact, "__dataclass_fields__", {}):
                    try:
                        artifact = replace(artifact, val_episode_ids=tuple(val_ep_ids))
                    except Exception:
                        pass

            model_out_path = (
                Path(args.model_params)
                if args.model_params
                else (out_root_dir / "trained_model_params.json")
            )
            _save_trained_artifact(artifact, model_out_path)
            if model_out_path.resolve() != (out_root_dir / "trained_model_params.json").resolve():
                _save_trained_artifact(artifact, out_root_dir / "trained_model_params.json")

            learned_tau = float(getattr(artifact, "optimal_conf_threshold", 0.30))
            eff_tau = float(args.conf_threshold) if args.conf_threshold is not None else learned_tau
            print(
                f"[Train] Saved {model_out_path} | learned optimal_conf_threshold={learned_tau:.2f} "
                f"(active={eff_tau:.2f})"
            )

            split_evals: Dict[str, List[Any]] = {"train": [], "val": []}
            episode_records: List[Dict[str, Any]] = []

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
                    rec, ev_obj = _run_episode_inference_and_eval(
                        episode=ep,
                        split_name=split_label,
                        out_xlsx_path=out_xlsx,
                        out_root_dir=out_root_dir,
                        args=args,
                        artifact=artifact,
                        cal_params=cal_for_ep,
                        same_scenario_cal=same_scen,
                        conf_threshold=eff_tau,
                        template_path=tpl_path,
                        friendly_priors=priors,
                    )
                    episode_records.append(rec)
                    if ev_obj is not None:
                        split_evals[split_label].append(ev_obj)

            _emit_split_and_global_summaries(
                split_evals,
                episode_records,
                out_root_dir,
                args.no_plots,
                operating_conf_threshold=eff_tau,
                show_plots=bool(args.show_plots),
            )

    elif args.mode == "test":
        # Functional Spec §2.2: strictly extract ONLY unlabeled episodes; labeled episodes remain completely unopened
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
        artifact = _load_trained_artifact(model_in_path)
        learned_tau = float(getattr(artifact, "optimal_conf_threshold", 0.30))
        eff_tau = float(args.conf_threshold) if args.conf_threshold is not None else learned_tau

        print(
            f"[Test] Loaded {model_in_path} | test_episodes={[d.episode_id for d in test_descs]} | "
            f"ignored_labeled={_ignored_episode_ids(test_split)} | "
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
            )

            test_records: List[Dict[str, Any]] = []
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
                rec, _ = _run_episode_inference_and_eval(
                    episode=ep,
                    split_name="test",
                    out_xlsx_path=out_xlsx,
                    out_root_dir=out_root_dir,
                    args=args,
                    artifact=artifact,
                    cal_params=cal_for_ep,
                    same_scenario_cal=same_scen,
                    conf_threshold=eff_tau,
                    template_path=tpl_path,
                    friendly_priors=priors,
                )
                test_records.append(rec)

            (out_root_dir / "test_episodes_summary.json").write_text(
                _json_dumps({"episodes": test_records}),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
