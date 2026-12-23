from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import List
import pandas as pd

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage1.calibrate import apply_calibration_to_measurements, calibrate_sensors_against_gt
from stage1.ingest import (
    compute_scenario_origin,
    ingest_sensor_dataframe,
    iter_csv_sources,
    load_ground_truth,
    parse_sensor_filename,
)
from stage1.models import CanonicalMeasurement, GroundTruthTrack
from stage1.profiler import profile_archive
from stage2.preprocess import PreprocessConfig, sanitize_and_harmonize

# Usage:
#   python run_stage1.py --input "Iteration 1.zip" --out artifacts/iter1
#
# Key diagnostic outputs in artifacts/iter1/:
#   1. schema_profile.json:
#      Column lists, coordinate systems, MSL vs. WGS 84 ellipsoidal datums, and
#      degree-vs-radian warnings across all sensor and ground-truth CSVs.
#   2. calibration_summary.json -> pre/post residual stats & range_convention_hint:
#      Verifies vertical bias residuals after Stage 2 Pass A MSL->WGS84 harmonization,
#      identifies 2D ground range vs. 3D slant range on POLAR_2D sensors, and derives
#      robust MAD-based measurement noise diagonals R_s.
#   3. calibration_params.json:
#      Reusable clock-skew and spatial/angular bias parameters compatible with
#      `run_pipeline.py --cal-params`.


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: C-UAS Ingestion, Schema Profiler & Residual Calibrator")
    parser.add_argument("--input", required=True, help="Path to Iteration .zip archive or extracted folder")
    parser.add_argument("--out", default="artifacts/stage1", help="Output directory for reports and canonical stream")
    parser.add_argument("--pos-gate-m", type=float, default=150.0, help="Position gating radius (m) for GT calibration")
    parser.add_argument("--bearing-gate-deg", type=float, default=15.0, help="Bearing gate (deg) for azimuth-only GT calibration")
    parser.add_argument("--max-clock-skew-s", type=float, default=3.0, help="Max |clock_offset| bound in seconds")
    parser.add_argument("--geoid-undulation-m", type=float, default=None, help="Manual N = h_WGS84 - H_MSL offset (m)")
    parser.add_argument("--disable-msl-harmonization", action="store_true", help="Disable Stage 2 Pass A MSL-to-WGS84 harmonization before calibration")
    parser.add_argument("--apply-calibration", action="store_true", help="Write calibrated timestamps/z to canonical_events.csv")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading CSVs from {args.input} ...")
    raw_datasets = list(iter_csv_sources(args.input))
    print(f"      Loaded {len(raw_datasets)} CSV files.")

    print("[2/5] Profiling schemas & checking data anomalies ...")
    profile = profile_archive(raw_datasets)
    (out_dir / "schema_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    for w in profile["warnings"]:
        print(f"      WARNING: {w}")

    print("[3/5] Computing scenario-origin NEU frame, loading GT & running Pass A harmonization ...")
    frame = compute_scenario_origin(raw_datasets)
    origin_info = {
        "origin_lat_deg": frame.origin_lat_deg,
        "origin_lon_deg": frame.origin_lon_deg,
        "origin_alt_m": frame.origin_alt_m,
    }
    (out_dir / "neu_origin.json").write_text(json.dumps(origin_info, indent=2), encoding="utf-8")

    gt_tracks: List[GroundTruthTrack] = []
    measurements: List[CanonicalMeasurement] = []

    for cat, basename, df in raw_datasets:
        if cat == "ground_truth":
            gt_tracks.append(load_ground_truth(basename, df, frame))
        else:
            meta = parse_sensor_filename(basename)
            measurements.extend(ingest_sensor_dataframe(meta, df, frame))

    measurements.sort(key=lambda m: m.timestamp_ns)
    raw_count = len(measurements)

    # Harmonize MSL->WGS84 and drop corrupted poses prior to calibration so calibration_params.json
    # aligns consistently with run_pipeline.py --cal-params (preventing double geoid correction).
    pre_cfg = PreprocessConfig(
        apply_msl_to_wgs84=not args.disable_msl_harmonization,
        geoid_undulation_m=args.geoid_undulation_m,
        enable_static_clutter_map=False,
    )
    measurements, pre_report = sanitize_and_harmonize(measurements, frame, cfg=pre_cfg)
    (out_dir / "stage2_pass_a_report.json").write_text(json.dumps(pre_report.to_dict(), indent=2), encoding="utf-8")

    non_empty_gts = [gt for gt in gt_tracks if not gt.df.empty]
    print(
        f"      Parsed {len(non_empty_gts)} non-empty GT UAV tracks and "
        f"{len(measurements):,}/{raw_count:,} sanitized sensor events "
        f"(MSL adjusted: {pre_report.msl_adjusted_events:,}, N={pre_report.geoid_undulation_used_m:+.2f}m)."
    )

    print("[4/5] Running clock-skew & sensor-bias calibration against Dronetag ground truth ...")
    cal_summary, cal_params = calibrate_sensors_against_gt(
        measurements=measurements,
        gt_tracks=non_empty_gts,
        pos_gate_m=args.pos_gate_m,
        bearing_gate_deg=args.bearing_gate_deg,
        optimize_bias_and_skew=True,
        max_clock_skew_s=args.max_clock_skew_s,
    )
    (out_dir / "calibration_summary.json").write_text(json.dumps(cal_summary, indent=2), encoding="utf-8")
    (out_dir / "calibration_params.json").write_text(
        json.dumps({k: asdict(v) for k, v in cal_params.items()}, indent=2),
        encoding="utf-8",
    )

    for k, p in cal_params.items():
        print(
            f"      {k}: dt={p.clock_offset_s:+.3f}s (apply={p.apply_clock_offset}), "
            f"bias={p.bias} (apply={p.apply_bias}), "
            f"norm_rmse {p.rmse_norm_pre:.3f} -> {p.rmse_norm_post:.3f}"
        )

    if args.apply_calibration:
        print("      Applying statistically significant calibration offsets to canonical stream ...")
        apply_calibration_to_measurements(measurements, cal_params, only_significant=True, fill_missing_R=True)

    print("[5/5] Writing canonical measurement index ...")
    rows = [
        {
            "timestamp_ns": m.timestamp_ns,
            "team": m.team,
            "sensor_id": m.sensor_id,
            "canonical_sensor_id": m.canonical_sensor_id,
            "modality": m.modality,
            "meas_type": m.meas_type.value,
            "is_quarantined": m.is_quarantined,
            "calibration_applied": m.calibration_applied,
            "raw_object_id": m.raw_object_id,
            "state": m.state,
            "raw_classification": m.raw_classification,
            "detection_confidence": m.detection_confidence,
            "sensor_n_m": m.sensor_neu[0],
            "sensor_e_m": m.sensor_neu[1],
            "sensor_u_m": m.sensor_neu[2],
            "z_json": json.dumps(m.z.tolist()),
        }
        for m in measurements
    ]
    pd.DataFrame(rows).to_csv(out_dir / "canonical_events.csv", index=False)
    print(f"Done. Artifacts written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()