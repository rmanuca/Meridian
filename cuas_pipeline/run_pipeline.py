from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from os.path import join
from typing import Dict, List, Optional, Sequence, Tuple, cast
import warnings

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage1.calibrate import (
    SensorCalibrationParams,
    apply_calibration_to_measurements,
    calibrate_sensors_against_gt,
)
from stage1.ingest import (
    compute_scenario_origin,
    ingest_sensor_dataframe,
    iter_csv_sources,
    load_ground_truth,
    parse_sensor_filename,
)
from stage1.models import CanonicalMeasurement, GroundTruthTrack
from stage2.preprocess import PreprocessConfig, sanitize_and_harmonize, score_and_mask_clutter
from stage3.tracker import (
    MultiTargetTracker,
    SampledTrackState,
    TrackerConfig,
    group_measurements_into_scans,
)
from stage4.evaluate import evaluate_submission
from stage4.exporter import build_synthetic_grid, load_template_grid, write_submission_workbook


def _partition_scans_for_jpda_and_grid(
    raw_scans: Sequence[Tuple[int, List[CanonicalMeasurement]]],
    boundary_timestamps_ns: Sequence[int],
) -> List[Tuple[int, List[CanonicalMeasurement]]]:
    """
    Refine grouped measurement scans to guarantee two invariants:
      1. Grid Causality: No scan straddles a 100 ms evaluation slot (or fixed-lag horizon) boundary,
         preventing future detections (t > t_slot) from leaking into causal state sampling or causing dt < 0.
      2. Sensor-Homogeneous JPDA Batches: Measurements from distinct sensors or distinct MeasurementTypes
         within the same micro-window are split into separate sequential sub-scans so JPDA operates on
         homogeneous measurement spaces and respects single-sensor target exclusivity.
    """
    boundaries = sorted(set(int(t) for t in boundary_timestamps_ns))
    n_bounds = len(boundaries)
    b_ptr = 0

    refined: List[Tuple[int, List[CanonicalMeasurement]]] = []

    for _, batch in raw_scans:
        if not batch:
            continue
        ordered = sorted(batch, key=lambda m: m.timestamp_ns)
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

        for sl in time_slices:
            by_channel: Dict[Tuple[str, str, str], List[CanonicalMeasurement]] = {}
            for m in sl:
                ch_key = (m.team.strip().upper(), m.canonical_sensor_id, m.meas_type.value)
                by_channel.setdefault(ch_key, []).append(m)
            sub_scans = [(grp[0].timestamp_ns, grp) for grp in by_channel.values()]
            sub_scans.sort(key=lambda item: item[0])
            refined.extend(sub_scans)

    refined.sort(key=lambda item: item[0])
    return refined


def _extract_inherited_geoid_undulation(
    cal_params: Dict[str, SensorCalibrationParams],
) -> Optional[float]:
    recorded = [p.geoid_undulation_m for p in cal_params.values() if p.geoid_undulation_m is not None]
    if recorded:
        return float(recorded[0])
    return None


def _validate_loaded_cal_msl_consistency(
    cal_params: Dict[str, SensorCalibrationParams],
    apply_msl_to_wgs84: bool,
    geoid_undulation_used_m: float,
) -> None:
    recorded_msl = [p.msl_harmonized for p in cal_params.values() if p.msl_harmonized is not None]
    if recorded_msl and any(flag != apply_msl_to_wgs84 for flag in recorded_msl):
        warnings.warn(
            f"Loaded calibration parameters were fit with apply_msl_to_wgs84={recorded_msl[0]}, "
            f"but current run uses apply_msl_to_wgs84={apply_msl_to_wgs84}. Vertical biases may be shifted!",
            RuntimeWarning,
        )
    recorded_und = [p.geoid_undulation_m for p in cal_params.values() if p.geoid_undulation_m is not None]
    if apply_msl_to_wgs84 and recorded_und and abs(recorded_und[0] - geoid_undulation_used_m) > 1.0:
        warnings.warn(
            f"Loaded calibration geoid undulation ({recorded_und[0]:+.2f} m) differs from current run "
            f"({geoid_undulation_used_m:+.2f} m) by > 1.0 m.",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-End C-UAS Multi-Sensor Fusion Pipeline")
    parser.add_argument("--input", default=join("Testing datasets", "Scenario 1", "Iteration 1"), help="Path to Iteration .zip archive or folder")
    parser.add_argument("--template", default=None, help="Optional official scenario_<N>_iteration_<M>.xlsx template")
    parser.add_argument("--out-xlsx", default=join("output", "pred.xlsx"), help="Destination .xlsx submission path")
    parser.add_argument("--cal-params", default=None, help="Optional pre-computed calibration_params.json for blind eval")
    parser.add_argument("--calibrate-from-gt", action="store_true", help="Fit clock-skew/bias calibration using GT in archive")
    parser.add_argument("--evaluate", action="store_true", help="Run offline GOSPA/MOTA/NEES evaluation if GT is present")
    parser.add_argument("--smoothing", choices=["none", "fixed_lag", "batch"], default="none")
    parser.add_argument("--lag-s", type=float, default=2.0, help="Fixed-lag smoother window in seconds")
    parser.add_argument("--retroactive-confirm", action="store_true", help="Export pre-confirmation smoothed ticks once confirmed")
    parser.add_argument("--causal-attributes", action="store_true", help="Use causal tick attributes instead of smoothed attributes")
    parser.add_argument("--geoid-undulation-m", type=float, default=None, help="Manual N = h_WGS84 - H_MSL offset (m)")
    parser.add_argument("--disable-msl-harmonization", action="store_true", help="Disable Stage 2 MSL-to-WGS84 altitude correction")
    parser.add_argument("--disable-static-clutter-map", action="store_true", help="Disable Stage 2 radar clutter map")
    parser.add_argument("--preserve-lost-cues", action="store_true", help="Retain state=='lost' rows as non-kinematic track-drop cues")
    parser.add_argument("--drop-quarantined", action="store_true", help="Drop quarantined FUSION-NODE events during Stage 2 Pass A")
    args = parser.parse_args()

    out_xlsx_path = Path(args.out_xlsx)
    out_xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    total_steps = 6 if args.evaluate else 5

    print(f"[1/{total_steps}] Ingesting archive: {args.input}")
    raw_datasets = list(iter_csv_sources(args.input))
    frame = compute_scenario_origin(raw_datasets)

    gt_tracks: List[GroundTruthTrack] = []
    measurements: List[CanonicalMeasurement] = []
    for cat, basename, df in raw_datasets:
        if cat == "ground_truth":
            gt_tracks.append(load_ground_truth(basename, df, frame))
        else:
            meta = parse_sensor_filename(basename)
            measurements.extend(ingest_sensor_dataframe(meta, df, frame))

    measurements.sort(key=lambda m: m.timestamp_ns)
    non_empty_gts = [gt for gt in gt_tracks if not gt.df.empty]
    print(f"      Loaded {len(measurements):,} sensor events and {len(non_empty_gts)} non-empty ground-truth tracks.")

    print(f"[2/{total_steps}] Running Stage 2 Pass A (sanity filtering & MSL->WGS84 harmonization) + calibration ...")
    cal_params: Dict[str, SensorCalibrationParams] = {}
    eff_geoid_m = args.geoid_undulation_m
    if args.cal_params:
        raw_cal = json.loads(Path(args.cal_params).read_text(encoding="utf-8"))
        cal_params = {k: SensorCalibrationParams.from_dict(v) for k, v in raw_cal.items()}
        if eff_geoid_m is None and not args.disable_msl_harmonization:
            eff_geoid_m = _extract_inherited_geoid_undulation(cal_params)

    pre_cfg = PreprocessConfig(
        apply_msl_to_wgs84=not args.disable_msl_harmonization,
        geoid_undulation_m=eff_geoid_m,
        enable_static_clutter_map=not args.disable_static_clutter_map,
        drop_lost_state=not args.preserve_lost_cues,
        drop_quarantined=args.drop_quarantined,
    )
    measurements, pre_report = sanitize_and_harmonize(measurements, frame, cfg=pre_cfg)

    if cal_params:
        _validate_loaded_cal_msl_consistency(
            cal_params,
            apply_msl_to_wgs84=pre_cfg.apply_msl_to_wgs84,
            geoid_undulation_used_m=pre_report.geoid_undulation_used_m,
        )
        apply_calibration_to_measurements(measurements, cal_params, only_significant=True, fill_missing_R=True)
        print(f"      Applied loaded calibration parameters for {len(cal_params)} sensor channels.")
    elif args.calibrate_from_gt and non_empty_gts:
        cal_summary, cal_params = calibrate_sensors_against_gt(
            measurements,
            non_empty_gts,
            msl_harmonized=pre_cfg.apply_msl_to_wgs84,
            geoid_undulation_m=pre_report.geoid_undulation_used_m,
        )
        apply_calibration_to_measurements(measurements, cal_params, only_significant=True, fill_missing_R=True)
        cal_params_path = out_xlsx_path.with_suffix(".calibration_params.json")
        cal_summary_path = out_xlsx_path.with_suffix(".calibration_summary.json")
        cal_params_path.write_text(
            json.dumps({k: asdict(v) for k, v in cal_params.items()}, indent=2),
            encoding="utf-8",
        )
        cal_summary_path.write_text(json.dumps(cal_summary, indent=2), encoding="utf-8")
        print(f"      Calibrated & applied offsets for {len(cal_params)} sensor channels from GT.")

    # Stage 2 Pass B runs AFTER calibration so cross-modality static-clutter whitelisting aligns spatially
    measurements, pre_report = score_and_mask_clutter(measurements, cfg=pre_cfg, report=pre_report)
    pre_report_path = out_xlsx_path.with_suffix(".stage2.json")
    pre_report_path.write_text(json.dumps(pre_report.to_dict(), indent=2), encoding="utf-8")
    print(
        f"      Retained {pre_report.output_events:,}/{pre_report.input_events:,} events | "
        f"MSLAdjusted={pre_report.msl_adjusted_events:,} (SensorMSL={pre_report.sensor_msl_adjusted_events:,}, "
        f"N={pre_report.geoid_undulation_used_m:+.2f}m [{pre_report.geoid_resolution_source}]) | "
        f"Dropped={pre_report.dropped_counts} | "
        f"StaticClutterCells={pre_report.static_clutter_cells} | "
        f"BlockedInit={pre_report.blocked_init_events:,}"
    )

    print(f"[3/{total_steps}] Preparing 100 ms submission grid ...")
    if args.template:
        wb, slots = load_template_grid(args.template)
    else:
        gt_bounds = _gt_grid_bounds(gt_tracks)
        if gt_bounds is not None:
            t_start, t_end = gt_bounds
        elif measurements:
            t_start, t_end = measurements[0].timestamp_ns, measurements[-1].timestamp_ns
        else:
            raise ValueError("Cannot construct synthetic submission grid: no valid GT tracks or sensor measurements.")
        wb, slots = build_synthetic_grid(t_start, t_end, step_ms=100)
    print(f"      Grid contains {len(slots):,} timestamps at 100 ms spacing.")

    mode_desc = "causal IMM-UKF" if args.smoothing == "none" else f"IMM-UKF + {args.smoothing} URTS smoother"
    print(f"[4/{total_steps}] Running {mode_desc} + JPDA fusion & 100 ms grid sampling ...")
    cfg = TrackerConfig(
        smoothing_mode=args.smoothing,
        smoothing_lag_s=args.lag_s,
        smooth_attributes=not args.causal_attributes,
        retroactive_confirm_export=args.retroactive_confirm,
    )
    tracker = MultiTargetTracker(cfg=cfg, cal_params=cal_params)
    raw_scans = group_measurements_into_scans(measurements, scan_window_ns=cfg.scan_window_ns)

    boundary_ts = [slot.timestamp_ns for slot in slots]
    lag_bound_ns: Optional[int] = None
    if cfg.smoothing_mode == "fixed_lag" and slots:
        lag_bound_ns = slots[-1].timestamp_ns + int(round(cfg.smoothing_lag_s * 1e9))
        boundary_ts.append(cast(int, lag_bound_ns))

    scans = _partition_scans_for_jpda_and_grid(raw_scans, boundary_ts)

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

    print(f"[5/{total_steps}] Validating & exporting submission workbook to {args.out_xlsx} ...")
    stats = write_submission_workbook(wb, slots, samples_by_slot, frame, args.out_xlsx)
    print(json.dumps(stats, indent=2))

    if args.evaluate:
        if not non_empty_gts:
            print(f"[6/{total_steps}] Skipping evaluation: no non-empty GroundTruthData tracks present.")
        else:
            print(f"[6/{total_steps}] Evaluating generated submission against GroundTruthData/ ...")
            eval_report = evaluate_submission(args.out_xlsx, non_empty_gts, frame)
            eval_path = out_xlsx_path.with_suffix(".eval.json")
            eval_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
            print(
                f"      GOSPA={eval_report['gospa']['mean_gospa_m']} m | "
                f"MOTA={eval_report['clear_mot']['MOTA']} | "
                f"MOTP={eval_report['clear_mot']['MOTP_m']} m | "
                f"IDSW={eval_report['clear_mot']['ID_switches']} | "
                f"1Hz NEES(3D)={eval_report['covariance_nees']['nees_3d_subsampled_1hz'].get('mean_nees')}"
            )


if __name__ == "__main__":
    main()
