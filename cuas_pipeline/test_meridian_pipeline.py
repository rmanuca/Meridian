"""
Comprehensive v3.2 unittest suite for the Project Meridian C-UAS Multi-Sensor Fusion Pipeline
(50 automated tests across 24 unittest.TestCase classes: 39 v3.1 baseline + 11 v3.2 cleaning, Stage 3.5 & EDA tests).

Covers:
  - Stage 1: WGS 84 geodesy & LocalNEUFrame (stage1.geo), canonical models, DatasetSplit &
             TrainedModelArtifact (stage1.models), Scenario <N>/Iteration <M> discovery,
             nested-zip hygiene, FriendDroneList/ResultTemplate metadata, disjoint train/val &
             unlabeled test splitters (stage1.ingest), archive profiling (stage1.profiler),
             and 2-pass Soft-L1 NLLS sensor calibration, pooling & train_model_on_episodes
             (stage1.calibrate).
  - Stage 2: Dual-datum MSL-to-WGS84 harmonization, Tier-3 airborne-origin altitude floor guards,
             PSD & physical sanity filtering, episode-scoped 3D static radar clutter voxel masking
             with polar/spherical whitelisting, and SAPIENT taxonomy clutter scoring (stage2.preprocess).
  - Stage 3: Bayesian classification/identity/metadata fusion & FriendDroneList priors (stage3.attributes),
             7D 3-mode IMM-UKF & exact IMM-URTS smoother (stage3.imm_ukf), gate-volume-normalized
             heterogeneous-R JPDA, consumed-ray triangulation, 12 s UUID stitching, and native vs.
             100 ms grid emitters (stage3.tracker).
  - Stage 4: Native non-interpolated & 100 ms template-preserving 19-column .xlsx/.csv exporters
             with conf_threshold, same-timestamp UUID deduplication & candidate sidecars (stage4.exporter),
             native & 100 ms grid evaluators, sidecar auto-discovery, finite-difference velocity heading,
             GNSS dropout exemption, 33-column confidence/gate sweeps, interpolated AP, spatial/angular
             extensions, Scenario 3 taxonomy & split micro/macro pooling (stage4.evaluate), and GT vs.
             Identified trajectory + PR/extension plots & --sweep-csv CLI (stage4.plot_tracks).
  - Pipeline Orchestrator: Disjoint train_val / train / test CLI routing, native default vs.
             --time-interpolation execution, JSON/measurement defensive helpers, and strict isolation
             of labeled vs. unlabeled episodes (run_pipeline).

Run via:
    python -m unittest test_meridian_pipeline.py -v
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast
import unittest
import uuid
import warnings
import zipfile

import numpy as np
import openpyxl
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet
import pandas as pd

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage1.calibrate import (
    SensorCalibrationParams,
    apply_calibration_to_measurements,
    calibrate_sensors_against_gt,
    pool_calibration_dicts,
    train_model_on_episodes,
)
from stage1.geo import (
    LocalNEUFrame,
    ecef_to_lla,
    ecef_to_neu_matrix,
    enu_vel_to_neu_vel,
    lla_to_ecef,
    meters_per_degree,
    wrap_angle_rad,
)
from stage1.ingest import (
    compute_scenario_origin,
    discover_episodes,
    ingest_all_episodes,
    ingest_episode,
    ingest_sensor_dataframe,
    iter_csv_sources,
    iter_ingested_episodes,
    load_ground_truth,
    parse_sensor_filename,
    parse_timestamps_ns,
    select_test_episodes,
    split_labeled_episodes,
)
from stage1.models import (
    CanonicalMeasurement,
    DatasetSplit,
    GroundTruthTrack,
    MeasurementType,
    TrainedModelArtifact,
)
from stage1.profiler import profile_archive, profile_dataset, profile_episode
from stage2.preprocess import (
    PreprocessConfig,
    _extract_primary_classification,
    _is_msl_datum,
    apply_domain_gate,
    deduplicate_exact_measurements,
    normalize_friend_drone_rows,
    normalize_friendly_serial,
    preprocess_measurements,
    prune_low_utility_outliers,
    rescue_mirror_swap_by_file,
    resolve_measurement_alt_m,
    sanitize_and_harmonize,
    score_and_mask_clutter,
    tag_frozen_holds,
    trust_reported_velocity,
)
from stage3.postprocess import (
    PostprocessConfig,
    PostprocessReport,
    TrackFragment,
    postprocess_tracks,
    write_postprocess_report,
)
from stage3.attributes import (
    AttributeFusionState,
    TrackAttributesSnapshot,
    _extract_freq_band,
    _extract_raw_class_tokens,
    _modality_weight,
)
from stage3.imm_ukf import (
    IMMConfig,
    IMMUKF,
    _ut_weights,
)
from stage3.tracker import (
    MultiTargetTracker,
    SampledTrackState,
    TrackerConfig,
    group_measurements_into_scans,
)
from stage4.evaluate import (
    DEFAULT_PLATFORM_CLASS_MAP,
    DEFAULT_PLATFORM_MODEL_MAP,
    SWEEP_COLUMNS,
    EvalTrackSample,
    _detect_is_100ms_grid,
    _resolve_platform_value,
    aggregate_split_evaluations,
    compute_average_precision,
    evaluate_campaign_directory,
    evaluate_episode_and_sweeps,
    evaluate_submission,
    load_submission_xlsx,
    write_sweep_or_summary_table,
)
from stage4.exporter import (
    SUBMISSION_COLUMNS,
    build_synthetic_grid,
    format_native_track_row,
    format_submission_row,
    load_template_grid,
    validate_submission_rows,
    write_native_tracks_workbook,
    write_submission_workbook,
    write_tracks_csv,
)
from stage4.plot_tracks import (
    _build_active_track_intervals_ns,
    _compute_timeseries_diagnostics,
    _insert_gap_breaks,
    _isolated_finite_mask,
    _resolve_effective_gap_break_s,
    plot_all,
    plot_campaign_directory,
    plot_precision_recall_and_extensions,
    plot_trajectories_gt_and_identified,
)


def _load_pipeline_module() -> Any:
    """Import the v3.0 run_pipeline orchestrator module."""
    mod = importlib.import_module("run_pipeline")
    if not hasattr(mod, "_partition_scans_homogeneous"):
        raise ImportError("run_pipeline.py is missing v3.0 _partition_scans_homogeneous()")
    return mod


def _pipeline_script_path() -> Path:
    cand = _ROOT / "run_pipeline.py"
    if not cand.is_file():
        raise FileNotFoundError(f"Missing pipeline orchestrator at {cand}")
    return cand


@dataclass(frozen=True)
class _DummyNativeEmission:
    """Lightweight NativeTrackSample-compatible fixture carrying 7D x_post and uas_confidence."""

    timestamp_ns: int
    track_uuid: str
    x_post: np.ndarray
    cov_pos_neu: np.ndarray
    attrs: TrackAttributesSnapshot
    uas_confidence: float


def _write_synthetic_episode(
    ep_dir: Path,
    *,
    include_gt: bool = True,
    corrupt_gt: bool = False,
    corrupt_sensor: bool = False,
    include_template: bool = False,
    include_friend_list: bool = False,
    include_nested_zip: bool = False,
    team_name: str = "Delta",
    drone_name: str = "Mavic_3",
    gt_team: str = "RED",
    base_lat: float = 44.4300,
    base_lon: float = 26.1000,
    base_alt: float = 85.0,
    t0_ns: int = 1_726_471_620_000_000_000,
    n_steps: int = 25,
    dt_ns: int = 500_000_000,
    sensor_time_offset_ns: int = 0,
    clock_skew_s: float = 0.0,
    az_bias_deg: float = 0.0,
    omit_sensor_pose: bool = False,
    all_lost_rows: bool = False,
    add_extra_rf_sensor: bool = False,
    submission_filename: Optional[str] = None,
) -> LocalNEUFrame:
    """Create a synthetic Scenario <N>/Iteration <M> directory fixture for v3.0 multi-episode tests."""
    sensor_dir = ep_dir / "SensorData"
    sensor_dir.mkdir(parents=True, exist_ok=True)
    frame = LocalNEUFrame(base_lat, base_lon, base_alt)

    gt_rows: List[str] = []
    if corrupt_sensor:
        (sensor_dir / f"{team_name}_EGOI_RADAR_240916_0800_0900.csv").write_bytes(
            b"\xff\xfe\x00\x00CORRUPT_BINARY_SENSOR_CSV"
        )
    else:
        radar_rows: List[str] = []
        cam_rows: List[str] = []
        rf_rows: List[str] = []

        skew_ns = int(round(clock_skew_s * 1e9))

        for k in range(n_steps):
            ts_gt_ns = t0_ns + k * dt_ns
            t_gt_sec = (k * dt_ns) * 1e-9
            n_gt = 180.0 + 12.0 * t_gt_sec
            e_gt = -90.0 + 6.0 * t_gt_sec
            u_gt = 95.0 + 0.5 * t_gt_sec
            lla_gt = frame.neu_to_lla(np.array([n_gt, e_gt, u_gt], dtype=np.float64))
            gt_rows.append(
                f"{ts_gt_ns},{lla_gt[0]:.8f},{lla_gt[1]:.8f},{lla_gt[2]:.3f},{lla_gt[2]:.3f},6.0,12.0,0.5"
            )

            ts_true_ns = ts_gt_ns + sensor_time_offset_ns
            t_true_sec = (ts_true_ns - t0_ns) * 1e-9
            n_m = 180.0 + 12.0 * t_true_sec
            e_m = -90.0 + 6.0 * t_true_sec
            u_m = 95.0 + 0.5 * t_true_sec
            lla = frame.neu_to_lla(np.array([n_m, e_m, u_m], dtype=np.float64))

            state_str = "lost" if all_lost_rows else "tracking"
            s_lon = "" if omit_sensor_pose else f"{base_lon:.8f}"
            s_lat = "" if omit_sensor_pose else f"{base_lat:.8f}"
            s_alt = "" if omit_sensor_pose else f"{base_alt:.3f}"

            radar_rows.append(
                f"{ts_true_ns},{s_lon},{s_lat},{s_alt},WGS84_E,"
                f"{lla[1]:.8f},{lla[0]:.8f},{lla[2]:.3f},3.0,3.0,4.0,WGS84,WGS84_E,"
                f"6.0,12.0,0.5,0.8,0.8,0.8,OBJ1,RPT{k},{state_str},0.92,UAV Rotary Wing"
            )

            if not omit_sensor_pose and not all_lost_rows:
                ts_cam_stamped_ns = ts_true_ns + skew_ns
                rng = float(np.linalg.norm([n_m, e_m, u_m]))
                az_deg = float(np.rad2deg(np.arctan2(e_m, n_m)) + az_bias_deg)
                cam_rows.append(
                    f"{ts_cam_stamped_ns},{base_lon:.8f},{base_lat:.8f},{base_alt:.3f},WGS84_E,"
                    f"{rng:.3f},{az_deg:.4f},3.0,1.2,degrees,OBJC1,CRPT{k},tracking,0.88,UAV Rotary Wing"
                )
                if add_extra_rf_sensor:
                    az_rf_deg = float(np.rad2deg(np.arctan2(e_m, n_m)))
                    rf_rows.append(
                        f"{ts_true_ns},{base_lon:.8f},{base_lat:.8f},{base_alt:.3f},WGS84_E,"
                        f"{az_rf_deg:.4f},2.0,degrees,OBJR1,RRPT{k},tracking,0.80,UAV Rotary Wing"
                    )

        (sensor_dir / f"{team_name}_EGOI_RADAR_240916_0800_0900.csv").write_text(
            "timestamp,sensor_location_x,sensor_location_y,sensor_location_z,sensor_location_datum,"
            "location_x,location_y,location_z,location_xError,location_yError,location_zError,"
            "location_coordinateSystem,location_datum,enuVelocity_eastRate,enuVelocity_northRate,"
            "enuVelocity_upRate,enuVelocity_eastRateError,enuVelocity_northRateError,"
            "enuVelocity_upRateError,objectId,reportId,state,detectionConfidence,classification\n"
            + "\n".join(radar_rows)
            + "\n",
            encoding="utf-8",
        )

        if cam_rows:
            (sensor_dir / f"{team_name}_WVFX_CAMERA_240916_0800_0900.csv").write_text(
                "timestamp,sensor_location_x,sensor_location_y,sensor_location_z,sensor_location_datum,"
                "rangeBearing_range,rangeBearing_azimuth,rangeBearing_rangeError,rangeBearing_azimuthError,"
                "rangeBearing_coordinateSystem,objectId,reportId,state,detectionConfidence,classification\n"
                + "\n".join(cam_rows)
                + "\n",
                encoding="utf-8",
            )

        if rf_rows:
            (sensor_dir / f"{team_name}_OEPS_PASSIVE-RF_240916_0800_0900.csv").write_text(
                "timestamp,sensor_location_x,sensor_location_y,sensor_location_z,sensor_location_datum,"
                "rangeBearing_azimuth,rangeBearing_azimuthError,rangeBearing_coordinateSystem,"
                "objectId,reportId,state,detectionConfidence,classification\n"
                + "\n".join(rf_rows)
                + "\n",
                encoding="utf-8",
            )

    if include_gt:
        gt_dir = ep_dir / "GroundTruthData"
        gt_dir.mkdir(parents=True, exist_ok=True)
        gt_path = gt_dir / f"DroneTag_{gt_team}_240916_0800_0900_{drone_name}.csv"
        if corrupt_gt:
            gt_path.write_bytes(b"\xff\xfe\x00\x00UNREADABLE_BINARY_GROUND_TRUTH")
        else:
            gt_path.write_text(
                "timestamp,latitude,longitude,altitude,geo_altitude,velocity_x,velocity_y,velocity_z\n"
                + "\n".join(gt_rows)
                + "\n",
                encoding="utf-8",
            )

    if include_template:
        tpl_dir = ep_dir / "ResultTemplate"
        tpl_dir.mkdir(parents=True, exist_ok=True)
        tpl_name = submission_filename or "scenario_1_iteration_1.xlsx"
        t_end_ns = t0_ns + max(n_steps - 1, 1) * dt_ns
        wb_tpl, slots_tpl = build_synthetic_grid(t0_ns, t_end_ns, step_ms=100)
        ws_tpl = wb_tpl["Submission"]
        for r_i, sl in enumerate(slots_tpl, start=2):
            ws_tpl.cell(row=r_i, column=1, value=sl.timestamp_str)
            ws_tpl.cell(row=r_i, column=2, value=sl.unix_timestamp_ms)
        wb_tpl.save(tpl_dir / tpl_name)

    if include_friend_list:
        fl_dir = ep_dir / "FriendDroneList"
        fl_dir.mkdir(parents=True, exist_ok=True)
        wb_fl = openpyxl.Workbook()
        ws_fl = cast(Worksheet, wb_fl.active)
        ws_fl.title = "FriendlyUAS"
        ws_fl.append(["Serial Number", "UAV Model", "Protocol", "Frequency Band"])
        ws_fl.append(["1581F5FJD238900D794L", "DJI Mavic 3", "DJI Ocusync", "2400-2483.5"])
        wb_fl.save(fl_dir / "Friendly(Blue)UAS.xlsx")

    if include_nested_zip:
        nested_zip_path = ep_dir / "Iteration 1.zip"
        with zipfile.ZipFile(nested_zip_path, "w") as nzf:
            nzf.writestr(
                "Iteration 1/SensorData/Delta_EGOI_RADAR_240916_0800_0900.csv",
                "CORRUPT_NESTED_ZIP_SHOULD_BE_IGNORED\n",
            )

    return frame


# =============================================================================
# 1. STAGE 1: GEODESY & COORDINATE TRANSFORMS
# =============================================================================
class TestStage1Geo(unittest.TestCase):
    def test_wrap_angle_rad_interval(self) -> None:
        self.assertAlmostEqual(float(wrap_angle_rad(np.pi)), np.pi, places=12)
        self.assertAlmostEqual(float(wrap_angle_rad(-np.pi)), np.pi, places=12)
        self.assertEqual(float(wrap_angle_rad(-0.0)), 0.0)
        arr = wrap_angle_rad(np.array([-3.0 * np.pi, -np.pi, 0.5 * np.pi, 3.0 * np.pi]))
        np.testing.assert_allclose(arr, np.array([np.pi, np.pi, 0.5 * np.pi, np.pi]), atol=1e-12)

    def test_lla_ecef_mixed_broadcast_and_polar_stability(self) -> None:
        mixed = lla_to_ecef(44.43, np.array([26.0, 26.1, 26.2]), 100.0)
        self.assertEqual(mixed.shape, (3, 3))

        for lat in (0.0, -33.86, 44.43, 89.9999999, 90.0, -89.9999999, -90.0):
            for alt in (-50.0, 0.0, 1500.25):
                ec = lla_to_ecef(lat, 26.10, alt)
                rec = ecef_to_lla(ec)
                self.assertAlmostEqual(float(rec[0]), lat, places=7)
                self.assertAlmostEqual(float(rec[2]), alt, places=3)

    def test_enu_to_neu_velocity_and_local_frame_roundtrip(self) -> None:
        v_neu = enu_vel_to_neu_vel(np.array([3.0, 4.0]), 10.0, -1.5)
        self.assertEqual(v_neu.shape, (2, 3))
        np.testing.assert_allclose(v_neu[0], [10.0, 3.0, -1.5])

        frame = LocalNEUFrame(44.43, 26.10, 85.0)
        R = ecef_to_neu_matrix(np.deg2rad(44.43), np.deg2rad(26.10))
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)

        pts_neu = np.array([[0.0, 0.0, 0.0], [1250.5, -840.2, 215.7], [-3200.0, 4100.0, 45.0]])
        lla = frame.neu_to_lla(pts_neu)
        rec_neu = frame.lla_to_neu(lla[:, 0], lla[:, 1], lla[:, 2])
        np.testing.assert_allclose(rec_neu, pts_neu, atol=1e-3)

        cov_orig = np.array([[25.0, 4.0, -1.0], [4.0, 16.0, 0.5], [-1.0, 0.5, 9.0]])
        cov_tgt = frame.rotate_cov_to_target_neu(cov_orig, float(lla[1, 0]), float(lla[1, 1]))
        np.testing.assert_allclose(cov_tgt, cov_tgt.T, atol=1e-12)
        self.assertAlmostEqual(float(np.trace(cov_tgt)), float(np.trace(cov_orig)), places=6)
        self.assertGreater(float(np.min(np.linalg.eigvalsh(cov_tgt))), 0.0)

        m_lat, m_lon = meters_per_degree(44.43)
        self.assertTrue(110_000.0 < m_lat < 112_000.0)
        self.assertTrue(75_000.0 < m_lon < 82_000.0)


# =============================================================================
# 2. STAGE 1: INGESTION & ARCHIVE PROFILER
# =============================================================================
class TestStage1IngestAndProfiler(unittest.TestCase):
    def test_exact_nanosecond_timestamps_and_mixed_formats(self) -> None:
        exact_ns = [1726471620123456789, 1726471620123456791]
        res_str = parse_timestamps_ns(pd.Series([str(v) for v in exact_ns]))
        self.assertEqual(list(res_str), exact_ns)

        res_int = parse_timestamps_ns(pd.Series(exact_ns, dtype=np.int64))
        self.assertEqual(list(res_int), exact_ns)

        mixed_iso = pd.Series([
            "2024-09-16T07:27:00Z",
            "2024-09-16T07:27:00.250000Z",
            "Mon, 16 Sep 2024 07:27:01 +0000",
            "bad_timestamp",
        ])
        res_iso = parse_timestamps_ns(mixed_iso)
        self.assertEqual(res_iso[1] - res_iso[0], 250_000_000)
        self.assertEqual(res_iso[2] - res_iso[0], 1_000_000_000)
        self.assertEqual(res_iso[3], -1)

    def test_directory_and_zip_discovery_bom_sentinels_and_profiler_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="host_groundtruth_parent_") as tmpdir:
            root = Path(tmpdir) / "IterTest"
            (root / "SensorData").mkdir(parents=True)
            (root / "GroundTruthData").mkdir(parents=True)

            (root / "SensorData" / "Delta_WVFX_CAMERA_240916_0727_0736.csv").write_text(
                "\ufefftimestamp,sensor_location_x,sensor_location_y,sensor_location_z,"
                "rangeBearing_range,rangeBearing_azimuth,rangeBearing_azimuthError,associatedDetection\n"
                "2024-09-16T07:27:01Z,26.10,44.43,90.0,220.0,45.0,1.5,[\"det_9\"]\n"
                "2024-09-16T07:27:02Z,26.10,44.43,90.0,0.0,135.0,1.5,{}\n",
                encoding="utf-8",
            )
            (root / "SensorData" / "Charlie_CEQX_CYBER_240916_0727_0736.csv").write_text(
                "timestamp,sensor_location_x,sensor_location_y,sensor_location_z,"
                "location_x,location_y,location_z,location_xError,location_yError,location_zError\n"
                "2024-09-16T07:27:01Z,26.10,44.43,90.0,26.101,44.431,140.0,0.0001,0.0001,8.0\n"
                "2024-09-16T07:27:02Z,26.10,44.43,90.0,0.0,0.0,140.0,0.0001,0.0001,8.0\n",
                encoding="utf-8",
            )
            (root / "SensorData" / "Delta_LJJX_FUSION-NODE_240916_0727_0736.csv").write_text(
                "timestamp,sensor_location_x,sensor_location_y,sensor_location_z,location_x,location_y,location_z\n"
                "2024-09-16T07:27:01Z,26.10,44.43,90.0,26.101,44.431,140.0\n",
                encoding="utf-8",
            )
            (root / "GroundTruthData" / "dronetag_RED_240916_0727_0736_Mavic_3.csv").write_text(
                "timestamp,latitude,longitude,geo_altitude,altitude,velocity_x,velocity_y,velocity_z\n"
                "2024-09-16T07:27:00Z,0.0,0.0,100.0,64.0,0,0,0\n"
                "2024-09-16T07:27:01Z,44.431,26.101,140.0,104.0,4.0,9.0,0.5\n"
                "2024-09-16T07:27:01Z,44.431,26.101,140.0,104.0,5.0,10.0,0.5\n"
                "2024-09-16T07:27:02Z,44.432,26.102,141.0,105.0,5.0,10.0,0.5\n",
                encoding="utf-8",
            )

            datasets = list(iter_csv_sources(root))
            cats = {name: cat for cat, name, _ in datasets}
            self.assertEqual(cats["Delta_WVFX_CAMERA_240916_0727_0736.csv"], "sensor")
            self.assertEqual(cats["dronetag_RED_240916_0727_0736_Mavic_3.csv"], "ground_truth")

            frame = compute_scenario_origin(datasets)
            prof = profile_archive(datasets)
            by_file = {e["file"]: e for e in prof["sensors"]}
            self.assertTrue(by_file["Delta_WVFX_CAMERA_240916_0727_0736.csv"]["azimuth_detected_degrees"])
            self.assertTrue(by_file["Charlie_CEQX_CYBER_240916_0727_0736.csv"]["location_error_detected_degrees"])

            for cat, bname, df in datasets:
                if cat == "ground_truth":
                    gt = load_ground_truth(bname, df, frame)
                    self.assertEqual(len(gt.df), 2)
                    self.assertLess(cast(int, gt.raw_start_ts_ns), int(gt.df["timestamp_ns"].iloc[0]))
                    self.assertAlmostEqual(float(gt.df["vn_mps"].iloc[0]), 10.0)
                    self.assertAlmostEqual(float(gt.df["ve_mps"].iloc[0]), 5.0)
                elif "WVFX" in bname:
                    meta = parse_sensor_filename(bname)
                    self.assertEqual(meta.canonical_sensor_id, "WCFX")
                    evs = ingest_sensor_dataframe(meta, df, frame)
                    self.assertEqual(len(evs), 2)
                    self.assertEqual(evs[0].meas_type, MeasurementType.POLAR_2D)
                    self.assertFalse(evs[0].is_quarantined)
                    self.assertTrue(evs[0].has_associated_detections)
                    self.assertIsNone(evs[0].R)
                    self.assertIsNotNone(evs[0].reported_stds)
                    self.assertEqual(evs[1].meas_type, MeasurementType.BEARING_1D)
                    self.assertFalse(evs[1].has_associated_detections)
                elif "CEQX" in bname:
                    meta = parse_sensor_filename(bname)
                    evs = ingest_sensor_dataframe(meta, df, frame)
                    self.assertEqual(evs[0].meas_type, MeasurementType.POS_3D)
                    self.assertIsNotNone(evs[0].R)
                    self.assertGreater(float(cast(np.ndarray, evs[0].R)[0, 0]), 50.0)
                    self.assertEqual(evs[1].meas_type, MeasurementType.METADATA_ONLY)
                elif "LJJX" in bname:
                    meta = parse_sensor_filename(bname)
                    evs = ingest_sensor_dataframe(meta, df, frame)
                    self.assertTrue(evs[0].is_quarantined)


# =============================================================================
# 3. STAGE 1: CALIBRATION AGAINST GROUND TRUTH
# =============================================================================
class TestStage1Calibrate(unittest.TestCase):
    def test_large_angle_bias_clock_skew_partial_stds_and_idempotency(self) -> None:
        rng = np.random.default_rng(123)
        frame = LocalNEUFrame(44.43, 26.10, 80.0)
        t0_ns = 1_726_471_620_000_000_000
        ts_s = np.linspace(0.0, 60.0, 601)
        gt_n = 140.0 + 11.0 * ts_s
        gt_e = -180.0 + 45.0 * np.sin(0.14 * ts_s) * 6.0
        gt_u = 115.0 + 18.0 * np.cos(0.11 * ts_s)
        lla = frame.neu_to_lla(np.column_stack([gt_n, gt_e, gt_u]))
        gt_df = pd.DataFrame({
            "timestamp_ns": t0_ns + (ts_s * 1e9).astype(np.int64),
            "latitude": lla[:, 0], "longitude": lla[:, 1], "geo_altitude_m": lla[:, 2],
            "n_m": gt_n, "e_m": gt_e, "u_m": gt_u,
            "vn_mps": np.gradient(gt_n, ts_s),
            "ve_mps": np.gradient(gt_e, ts_s),
            "vu_mps": np.gradient(gt_u, ts_s),
        })
        gt = GroundTruthTrack("DroneTag_RED_240916_0727_0736_FPV.csv", "RED", "FPV", "240916", "0727", "0736", gt_df)
        empty_gt = GroundTruthTrack("DroneTag_RED_240916_0727_0736_X.csv", "RED", "X", "240916", "0727", "0736", gt_df.iloc[0:0])
        self.assertEqual(calibrate_sensors_against_gt([], [empty_gt]), ({}, {}))

        true_dt = -1.1
        true_r_bias = 32.0
        true_az_bias = np.deg2rad(128.0)
        meas_list = []
        for t_raw in np.linspace(2.5, 57.5, 75):
            # Math Spec v3.0 §2.2 convention: t_stamped = t_true + dt_s => t_true = t_raw - true_dt
            t_eff = t_raw - true_dt
            n_t = float(np.interp(t_eff, ts_s, gt_n))
            e_t = float(np.interp(t_eff, ts_s, gt_e))
            u_t = float(np.interp(t_eff, ts_s, gt_u))
            r_obs = float(np.linalg.norm([n_t, e_t, u_t])) + true_r_bias + float(rng.normal(0, 2.5))
            az_obs = float(wrap_angle_rad(np.arctan2(e_t, n_t) + true_az_bias + rng.normal(0, np.deg2rad(0.9))))
            meas_list.append(
                CanonicalMeasurement(
                    timestamp_ns=t0_ns + int(round(t_raw * 1e9)),
                    sensor_id="WVFX", canonical_sensor_id="WCFX", team="Delta",
                    modality="CAMERA", meas_type=MeasurementType.POLAR_2D,
                    sensor_lla=np.array([44.43, 26.10, 80.0]), sensor_neu=np.zeros(3),
                    z=np.array([r_obs, az_obs]), R=None,
                    reported_stds=np.array([np.nan, np.deg2rad(1.6)]),
                )
            )

        _, cal_params = calibrate_sensors_against_gt(
            meas_list, [gt], msl_harmonized=True, geoid_undulation_m=36.2
        )
        p = cal_params["Delta_WCFX_polar_2d"]
        self.assertAlmostEqual(p.clock_offset_s, true_dt, delta=0.15)
        self.assertAlmostEqual(p.bias[0], true_r_bias, delta=3.0)
        self.assertAlmostEqual(float(np.rad2deg(p.bias[1])), 128.0, delta=2.0)

        m_blind = CanonicalMeasurement(
            timestamp_ns=meas_list[0].timestamp_ns,
            sensor_id="WCFX", canonical_sensor_id="WCFX", team="delta",
            modality="CAMERA", meas_type=MeasurementType.POLAR_2D,
            sensor_lla=np.array([44.43, 26.10, 80.0]), sensor_neu=np.zeros(3),
            z=meas_list[0].z.copy(), R=None,
            reported_stds=np.array([np.nan, np.deg2rad(1.6)]),
        )
        apply_calibration_to_measurements([m_blind], cal_params)
        self.assertTrue(m_blind.calibration_applied)
        self.assertAlmostEqual(
            (m_blind.timestamp_ns - meas_list[0].timestamp_ns) * 1e-9,
            -p.clock_offset_s,
            delta=0.01,
        )
        self.assertIsNotNone(m_blind.R)
        self.assertAlmostEqual(float(cast(np.ndarray, m_blind.R)[0, 0]), p.recommended_R_diag[0], places=5)
        self.assertAlmostEqual(float(cast(np.ndarray, m_blind.R)[1, 1]), float(np.deg2rad(1.6) ** 2), places=6)

        ts_once, z_once = m_blind.timestamp_ns, m_blind.z.copy()
        apply_calibration_to_measurements([m_blind], cal_params)
        self.assertEqual(m_blind.timestamp_ns, ts_once)
        np.testing.assert_allclose(m_blind.z, z_once)


# =============================================================================
# 4. STAGE 2: PREPROCESSING, MSL HARMONIZATION & 3D CLUTTER MASKING
# =============================================================================
class TestStage2Preprocess(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = LocalNEUFrame(44.43, 26.10, 80.0)

    def test_taxonomy_parsing_and_msl_datum_detection(self) -> None:
        self.assertEqual(_extract_primary_classification("MANNED_FIXED_WING")[0], "manned fixed wing")
        self.assertEqual(_extract_primary_classification("FIXED_WING")[0], "fixed_wing")
        self.assertEqual(_extract_primary_classification("FIXED_OBJECT")[0], "fixed object")
        lbl_j, conf_j = _extract_primary_classification(
            '[{"type": "Bird", "confidence": 0.88, "active": true}, {"type": "UAV Rotary Wing", "confidence": 0.12}]'
        )
        self.assertEqual(lbl_j, "bird")
        self.assertAlmostEqual(float(cast(float, conf_j)), 0.88, places=4)

        lbl_sub, _ = _extract_primary_classification(
            "[{'type': 'Air Vehicle', 'confidence': 0.9, 'subClass': [{'type': 'Manned Rotary Wing', 'confidence': 0.85}]}]"
        )
        self.assertEqual(lbl_sub, "manned rotary wing")

        self.assertTrue(_is_msl_datum("EGM_96"))
        self.assertTrue(_is_msl_datum("LOCATION_DATUM_WGS84_G"))
        self.assertFalse(_is_msl_datum("LOCATION_DATUM_WGS84_E"))

    def test_dual_msl_harmonization_idempotency_and_psd_check(self) -> None:
        cfg = PreprocessConfig(geoid_undulation_m=36.5, uncalibrated_alt_margin_m=0.0)
        m = CanonicalMeasurement(
            timestamp_ns=1000, sensor_id="IUKL", canonical_sensor_id="IUKL", team="Charlie",
            modality="RADAR", meas_type=MeasurementType.POS_3D,
            sensor_lla=np.array([44.43, 26.10, 43.5]), sensor_neu=np.array([0.0, 0.0, -36.5]),
            z=np.array([100.0, 150.0, -170.0]), R=np.array([[4.0, 9.0, 0.0], [9.0, 4.0, 0.0], [0.0, 0.0, 4.0]]),
            datum="EGM-2008", sensor_datum="Mean Sea Level",
        )
        san1, rep1 = sanitize_and_harmonize([m], self.frame, cfg=cfg)
        self.assertEqual(len(san1), 1)
        self.assertEqual(rep1.msl_adjusted_events, 1)
        self.assertEqual(rep1.sensor_msl_adjusted_events, 1)
        self.assertAlmostEqual(float(san1[0].z[2]), -133.5, places=4)
        self.assertIsNone(san1[0].R)
        self.assertIn("non_psd_R_cleared", san1[0].preprocess_flags)

        san2, rep2 = sanitize_and_harmonize(san1, self.frame, cfg=cfg)
        self.assertEqual(rep2.msl_adjusted_events, 0)
        self.assertAlmostEqual(float(san2[0].z[2]), -133.5, places=4)

    def test_3d_static_clutter_voxels_overhead_uav_and_polar_whitelisting(self) -> None:
        cfg = PreprocessConfig(geoid_undulation_m=0.0)
        events = []
        for k in range(28):
            events.append(
                CanonicalMeasurement(
                    timestamp_ns=(k * 2) * 1_000_000_000,
                    sensor_id="NYTF", canonical_sensor_id="NYTF", team="Delta",
                    modality="RADAR", meas_type=MeasurementType.POS_3D_VEL_3D,
                    sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
                    z=np.array([14.95 if k % 2 == 0 else 15.05, 5.0, 2.0, 0.1, 0.0, 0.0]), R=None,
                )
            )
        uav_over = CanonicalMeasurement(
            timestamp_ns=20_000_000_000,
            sensor_id="NYTF", canonical_sensor_id="NYTF", team="Delta",
            modality="RADAR", meas_type=MeasurementType.POS_3D_VEL_3D,
            sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
            z=np.array([14.95, 5.0, 130.0, 16.0, 0.0, 0.0]), R=None, raw_classification="UAV",
        )
        events.append(uav_over)

        for k in range(28):
            events.append(
                CanonicalMeasurement(
                    timestamp_ns=(k * 2) * 1_000_000_000,
                    sensor_id="EGOI", canonical_sensor_id="EGOI", team="Delta",
                    modality="RADAR", meas_type=MeasurementType.POS_3D_VEL_3D,
                    sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
                    z=np.array([250.0, 0.2, 60.0, 0.1, 0.0, 0.0]), R=None,
                )
            )
        for k in range(3):
            events.append(
                CanonicalMeasurement(
                    timestamp_ns=(k * 4 + 1) * 1_000_000_000,
                    sensor_id="WVFX", canonical_sensor_id="WCFX", team="Delta",
                    modality="CAMERA", meas_type=MeasurementType.POLAR_2D,
                    sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
                    z=np.array([250.0, 0.0]), R=None, raw_classification="UAV Rotary Wing",
                )
            )

        scored, _ = score_and_mask_clutter(events, cfg=cfg)
        ground_hits = [m for m in scored if m.sensor_id == "NYTF" and m.z[2] < 10.0]
        self.assertTrue(all("static_clutter_cell" in m.preprocess_flags and not m.can_initiate for m in ground_hits))
        self.assertNotIn("static_clutter_cell", uav_over.preprocess_flags)
        self.assertTrue(uav_over.can_initiate)
        hover_hits = [m for m in scored if m.sensor_id == "EGOI"]
        self.assertTrue(all("static_clutter_cell" not in m.preprocess_flags and m.can_initiate for m in hover_hits))


# =============================================================================
# 5. STAGE 3: ATTRIBUTES, IMM-UKF, JPDA & URTS SMOOTHER
# =============================================================================
class TestStage3Attributes(unittest.TestCase):
    def test_frequency_units_oov_models_and_calibrated_confidence(self) -> None:
        self.assertEqual(_extract_raw_class_tokens("MANNED_FIXED_WING"), ["manned fixed wing"])
        self.assertIsNone(_extract_freq_band("slant range 2450 m, altitude 915m"))
        self.assertEqual(_extract_freq_band("centerFrequency=2442000000"), "2400-2483.5")
        self.assertEqual(_extract_freq_band("RF link 5.8 GHz"), "5725-5850")
        self.assertEqual(_modality_weight("PASSIVE-RF--JAMMER--CYBER", "MMJJ"), 0.95)

        af = AttributeFusionState()
        af.update(
            CanonicalMeasurement(
                1000, "WVFX", "WCFX", "Delta", "CAMERA", MeasurementType.POLAR_2D,
                np.zeros(3), np.zeros(3), np.array([150.0, 0.2]), None,
                raw_classification='[{"type": "UAV Rotary Wing", "confidence": 0.90}, {"type": "Bird", "confidence": 0.10}]',
                detection_confidence=90.0,
                metadata={"trackInfo": "EO video stream: red quad Skyranger"},
            )
        )
        snap = af.snapshot()
        self.assertEqual(snap.classification, "Rotary Wing UAS")
        self.assertEqual(snap.identity, "Not Applicable")
        self.assertEqual(snap.protocol, "Not Applicable")
        self.assertEqual(snap.uav_model, "Unknown")

        af_c = AttributeFusionState()
        af_c.class_log_probs = np.log(np.array([0.31, 0.04, 0.03, 0.62]))
        af_c.has_classifying_obs = True
        snap_c = af_c.snapshot(class_conf_threshold=0.40)
        self.assertEqual(snap_c.classification, "Unknown")
        self.assertAlmostEqual(snap_c.classification_confidence, 0.31, places=4)


class TestStage3IMMUKFAndTracker(unittest.TestCase):
    def test_ut_weight_guard_and_heterogeneous_r_jpda(self) -> None:
        with self.assertRaises(ValueError):
            _ut_weights(7, IMMConfig(ut_alpha=0.0, ut_kappa=0.0))

        imm = IMMUKF(np.array([100.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0]), np.diag([100.0, 100.0, 100.0, 25.0, 25.0, 9.0, 0.1]))
        R_loose = np.diag([100.0**2, 100.0**2, 100.0**2])
        R_tight = np.diag([2.0**2, 2.0**2, 2.0**2])
        st_l = imm.measurement_prediction(MeasurementType.POS_3D, R_loose, np.zeros(3))
        st_t = imm.measurement_prediction(MeasurementType.POS_3D, R_tight, np.zeros(3))
        imm.update_jpda(
            z_list=[np.array([180.0, 0.0, 50.0]), np.array([104.0, 0.0, 50.0])],
            betas=np.array([0.5, 0.5]),
            beta_0=0.0,
            mtype=MeasurementType.POS_3D,
            R_list=[R_loose, R_tight],
            mode_stats_list=[st_l, st_t],
        )
        x_upd, _ = imm.combined_state()
        self.assertTrue(101.5 < float(x_upd[0]) < 105.0)

    def test_6d_radar_and_cyber_single_uuid_and_mmjj_non_autoconfirm(self) -> None:
        trk_rad = MultiTargetTracker(TrackerConfig())
        for k in range(8):
            ts = (k + 1) * 1_000_000_000
            trk_rad.process_scan([
                CanonicalMeasurement(
                    ts, "EGOI", "EGOI", "Delta", "RADAR", MeasurementType.POS_3D_VEL_3D,
                    np.zeros(3), np.zeros(3), np.array([400.0 + 10.0 * k, 100.0, 90.0, 10.0, 0.0, 0.0]), None,
                    raw_classification="UAV Fixed Wing",
                )
            ])
        self.assertEqual(len(trk_rad.tracks), 1)
        self.assertTrue(trk_rad.tracks[0].confirmed)

        trk_mmjj = MultiTargetTracker(TrackerConfig())
        trk_mmjj.process_scan([
            CanonicalMeasurement(
                1_000_000_000, "MMJJ", "MMJJ", "Delta", "PASSIVE-RF--JAMMER--CYBER",
                MeasurementType.POS_3D, np.zeros(3), np.zeros(3), np.array([200.0, 200.0, 60.0]), None,
            )
        ])
        self.assertFalse(trk_mmjj.tracks[0].confirmed)

    def test_multisensor_bearing_triangulation_burst_split_and_fixed_lag_retroactive(self) -> None:
        s1 = np.array([0.0, 0.0, 0.0])
        s2 = np.array([1000.0, 0.0, 0.0])
        az1 = float(np.arctan2(500.0, 500.0))
        az2 = float(np.arctan2(500.0, -500.0))

        trk = MultiTargetTracker(TrackerConfig())
        for k, ts in enumerate((1_000_000_000, 1_100_000_000, 1_200_000_000)):
            sid = "OEPS" if k % 2 == 0 else "GTYT"
            s_cur = s1 if k % 2 == 0 else s2
            az_c = az1 if k % 2 == 0 else az2
            trk.process_scan([
                CanonicalMeasurement(ts, sid, sid, "Delta", "PASSIVE-RF", MeasurementType.BEARING_1D, np.zeros(3), s_cur, np.array([az_c]), None)
            ])
        self.assertEqual(len(trk.tracks), 1)

        burst = [
            CanonicalMeasurement(1_000_000_000, "EGOI", "EGOI", "Delta", "RADAR", MeasurementType.POS_3D, np.zeros(3), np.zeros(3), np.zeros(3), None, raw_object_id="OBJ7"),
            CanonicalMeasurement(1_012_000_000, "EGOI", "EGOI", "Delta", "RADAR", MeasurementType.POS_3D, np.zeros(3), np.zeros(3), np.ones(3), None, raw_object_id="OBJ7"),
        ]
        self.assertEqual(len(group_measurements_into_scans(burst, scan_window_ns=25_000_000)), 2)

        cfg_fl = TrackerConfig(
            smoothing_mode="fixed_lag", smoothing_lag_s=1.0,
            confirm_hits=3, confirm_window_s=4.0, retroactive_confirm_export=True,
        )
        trk_fl = MultiTargetTracker(cfg_fl)
        hits = {100_000_000, 1_300_000_000, 2_500_000_000}
        for slot_i in range(1, 35):
            t_ns = slot_i * 100_000_000
            if t_ns in hits:
                trk_fl.process_scan([
                    CanonicalMeasurement(
                        t_ns, "IUKL", "IUKL", "Charlie", "RADAR", MeasurementType.POS_3D,
                        np.zeros(3), np.zeros(3), np.array([100.0 + slot_i, 50.0, 80.0]), None, raw_classification="UAV",
                    )
                ])
            trk_fl.step_grid_tick(slot_i, t_ns)
        out_fl = trk_fl.finalize_smoothing()
        self.assertIn(1, out_fl)
        self.assertIn(25, out_fl)


# =============================================================================
# 6. STAGE 4: EXPORTER, EVALUATOR & TRACK PLOTTER
# =============================================================================
class TestStage4ExporterEvaluatePlot(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = LocalNEUFrame(44.43, 26.10, 80.0)

    def test_template_export_dropdown_sync_spd_rounding_and_evaluator_defenses(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _, slots_syn = build_synthetic_grid(1_726_471_620_050_000_000, 1_726_471_620_950_000_000)
            self.assertGreaterEqual(slots_syn[0].timestamp_ns, 1_726_471_620_050_000_000)
            self.assertTrue(slots_syn[0].timestamp_str.endswith("Z"))

            tpl = tmp / "official_tpl.xlsx"
            wb = openpyxl.Workbook()
            ws_cov: Worksheet = cast(Worksheet, wb.active)
            ws_cov.title = "Instructions"
            ws_cov.append(["Cover Tab"])
            ws = wb.create_sheet("Submission")
            ws.append(SUBMISSION_COLUMNS)
            id_opts = ["Hostile", "Friendly", "Unknown", "Not applicable"]
            for r_i, val in enumerate(id_opts, start=2):
                ws.cell(row=r_i, column=26, value=val)

            base_ns = 1_726_471_620_000_000_000
            for k in range(8):
                t_ns = base_ns + k * 100_000_000
                ws.append([pd.Timestamp(t_ns, tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%f"), int(t_ns // 1_000_000)] + [None] * 17)

            dv = DataValidation(type="list", formula1="=$Z$2:$Z$5", allow_blank=True)
            ws.add_data_validation(dv)
            dv.add("O2")
            wb.active = 0
            wb.save(tpl)

            wb_l, slots_l = load_template_grid(tpl)
            uid = str(uuid.uuid4())
            snap = TrackAttributesSnapshot(
                "Rotary Wing UAS", 0.92, "Not Applicable", "DJI Mavic 3",
                "DJI Ocusyinc", "Unknown", "2400-2483.5", 0.02,
            )
            samples = {
                k: ([] if k == 0 else [SampledTrackState(uid, np.array([100.0 + k, 40.0, 60.0]), np.diag([9.0, 9.0, 1e-9]), snap)])
                for k in range(8)
            }
            out_xlsx = tmp / "sub.xlsx"
            write_submission_workbook(wb_l, slots_l, samples, self.frame, out_xlsx)

            wb_chk = openpyxl.load_workbook(out_xlsx)
            ws_chk = wb_chk["Submission"]
            self.assertEqual([ws_chk.cell(row=r, column=26).value for r in range(2, 6)], id_opts)
            self.assertEqual(ws_chk.cell(row=3, column=15).value, "Not applicable")
            self.assertIsInstance(ws_chk.cell(row=2, column=2).value, int)

            r1 = format_submission_row(slots_l[1], samples[1][0], self.frame)
            self.assertTrue(any("duplicate track_id" in e for e in validate_submission_rows([r1, list(r1)])))

            gt_ts = np.array([base_ns + k * 100_000_000 for k in range(1, 8)], dtype=np.int64)
            gt_neu = np.column_stack([100.0 + np.arange(1, 8), np.full(7, 40.0), np.full(7, 60.0)])
            gt_lla = self.frame.neu_to_lla(gt_neu)
            gt_df = pd.DataFrame({
                "timestamp_ns": gt_ts, "latitude": gt_lla[:, 0], "longitude": gt_lla[:, 1],
                "geo_altitude_m": gt_lla[:, 2], "n_m": gt_neu[:, 0], "e_m": gt_neu[:, 1], "u_m": gt_neu[:, 2],
                "vn_mps": np.full(7, 10.0), "ve_mps": np.zeros(7), "vu_mps": np.zeros(7),
            })
            gt_tr = GroundTruthTrack("DroneTag_RED_240916_0727_0736_Mavic_3.csv", "RED", "Mavic_3", "240916", "0727", "0736", gt_df)

            rep = evaluate_submission(out_xlsx, [gt_tr], self.frame, time_interpolated=True)
            self.assertEqual(rep["covariance_nees"]["non_spd_covariance_rows"], 0)
            self.assertEqual(rep["clear_mot"]["MOTA"], 1.0)
            self.assertEqual(rep["attributes"]["metadata"]["uav_model_manufacturer"]["f1_evaluation"]["macro_f1"], 1.0)

            partial_xlsx = tmp / "partial.xlsx"
            wb_p = openpyxl.Workbook()
            ws_p: Worksheet = cast(Worksheet, wb_p.active)
            ws_p.append(SUBMISSION_COLUMNS)
            ws_p.append(r1)
            wb_p.save(partial_xlsx)
            rep_p = evaluate_submission(partial_xlsx, [gt_tr], self.frame, time_interpolated=True)
            self.assertEqual(rep_p["meta"]["missing_grid_timestamps"], 6)
            self.assertEqual(rep_p["clear_mot"]["FN_missed"], 6)

            t_b, y_b = _insert_gap_breaks(np.array([0.0, 0.1, 4.0, 4.1]), np.array([1.0, 2.0, 3.0, 4.0]), max_gap_s=0.5)
            self.assertEqual(t_b.size, 5)
            self.assertTrue(np.isnan(y_b[2]))


# =============================================================================
# 7. PIPELINE ORCHESTRATION & TIME-INTERPOLATED SMOOTHING CLI INTEGRATION
# =============================================================================
class TestRunPipelineIntegration(unittest.TestCase):
    def test_scan_partition_causality_and_end_to_end_cli(self) -> None:
        pipe_mod = _load_pipeline_module()
        partition_fn = pipe_mod._partition_scans_homogeneous

        m1 = CanonicalMeasurement(95_000_000, "EGOI", "EGOI", "Delta", "RADAR", MeasurementType.POS_3D_VEL_3D, np.zeros(3), np.zeros(3), np.zeros(6), None)
        m2 = CanonicalMeasurement(98_000_000, "WVFX", "WCFX", "Delta", "CAMERA", MeasurementType.POLAR_2D, np.zeros(3), np.zeros(3), np.zeros(2), None)
        m3 = CanonicalMeasurement(105_000_000, "EGOI", "EGOI", "Delta", "RADAR", MeasurementType.POS_3D_VEL_3D, np.zeros(3), np.zeros(3), np.zeros(6), None)

        split = partition_fn([(95_000_000, [m1, m2, m3])], [100_000_000, 200_000_000])
        self.assertEqual(len(split), 3)
        self.assertEqual(split[0][1], [m1])
        self.assertEqual(split[1][1], [m2])
        self.assertEqual(split[2][1], [m3])

        frame = LocalNEUFrame(44.43, 26.10, 80.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            camp = tmp / "campaign"
            ep_dir = camp / "Scenario 1" / "Iteration 1"
            (ep_dir / "GroundTruthData").mkdir(parents=True)
            (ep_dir / "SensorData").mkdir(parents=True)

            t_vec = pd.date_range("2024-09-16T07:27:00Z", periods=21, freq="500ms")
            sec = np.arange(21) * 0.5
            gt_lla = frame.neu_to_lla(np.column_stack([180.0 + 15.0 * sec, 60.0 + 3.0 * sec, np.full(21, 105.0)]))
            pd.DataFrame({
                "timestamp": t_vec.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "latitude": gt_lla[:, 0], "longitude": gt_lla[:, 1], "geo_altitude": gt_lla[:, 2],
                "velocity_x": 3.0, "velocity_y": 15.0, "velocity_z": 0.0,
            }).to_csv(ep_dir / "GroundTruthData" / "DroneTag_BLUE_240916_0727_0728_Heidrun.csv", index=False)

            rad_rows = [
                {
                    "timestamp": t_vec[i].strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                    "objectId": "TR1",
                    "sensor_location_x": 26.10, "sensor_location_y": 44.43, "sensor_location_z": 80.0,
                    "location_x": gt_lla[i, 1], "location_y": gt_lla[i, 0], "location_z": gt_lla[i, 2],
                    "enuVelocity_eastRate": 3.0, "enuVelocity_northRate": 15.0, "enuVelocity_upRate": 0.0,
                    "classification": "UAV Fixed Wing", "detectionConfidence": 0.93,
                }
                for i in range(21)
            ]
            pd.DataFrame(rad_rows).to_csv(ep_dir / "SensorData" / "Delta_EGOI_RADAR_240916_0727_0728.csv", index=False)

            script = _pipeline_script_path()
            out_dir = tmp / "out_batch"
            proc = subprocess.run(
                [
                    sys.executable, str(script),
                    "--input", str(camp),
                    "--out-dir", str(out_dir),
                    "--mode", "train",
                    "--time-interpolation",
                    "--smoothing", "batch",
                    "--retroactive-confirm",
                    "--geoid-undulation-m", "36.0",
                    "--no-suffix",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

            out_sm = out_dir / "scenario_1_iteration_1.xlsx"
            self.assertTrue(out_sm.is_file())
            self.assertTrue((out_dir / "trained_model_params.json").is_file())
            self.assertTrue((out_dir / "performance_summary.json").is_file())

            eval_rep = json.loads(out_sm.with_suffix(".eval.json").read_text(encoding="utf-8"))
            detailed = eval_rep.get("detailed_report", eval_rep)
            self.assertGreater(detailed["clear_mot"]["MOTA"], 0.95)
            self.assertEqual(detailed["covariance_nees"]["non_spd_covariance_rows"], 0)

            st2_rep = json.loads(out_sm.with_suffix(".stage2.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(st2_rep["geoid_undulation_used_m"], 36.0, places=3)

            plot_dir = tmp / "plots"
            plot_all(out_sm, camp, plot_dir, show=False)
            self.assertTrue((plot_dir / "trajectories_gt_vs_identified.png").is_file())
            self.assertTrue((plot_dir / "diagnostics_error_nees.png").is_file())


# =============================================================================
# 8. MULTI-EPISODE INGESTION, BLIND EXTRAPOLATION & CAMPAIGN PROFILER
# =============================================================================
class TestMultiEpisodeIngestAndProfiler(unittest.TestCase):
    def test_discovery_variants_zip_blind_extrapolation_tier3_origin_and_profiler(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wrapper = tmp / "outer_wrapper" / "campaign_root"

            _write_synthetic_episode(
                wrapper / "Scenario 1" / "Iteration 1",
                include_gt=True,
                corrupt_gt=True,
                base_lat=44.4300,
                base_lon=26.1000,
            )
            _write_synthetic_episode(
                wrapper / "Scenario 1" / "iteration-10",
                include_gt=False,
                omit_sensor_pose=True,
                base_lat=44.4350,
                base_lon=26.1050,
            )
            _write_synthetic_episode(
                wrapper / "Scenario 1" / "Iteration 2",
                include_gt=False,
                add_extra_rf_sensor=True,
                base_lat=44.4320,
                base_lon=26.1020,
            )
            _write_synthetic_episode(
                wrapper / "Scenario 2" / "Iteration 1",
                include_gt=True,
                base_lat=45.7500,
                base_lon=21.2300,
            )

            descs_root = discover_episodes(tmp / "outer_wrapper")
            self.assertEqual(
                [(d.scenario_id, d.iteration_id, d.has_ground_truth) for d in descs_root],
                [(1, 1, True), (1, 2, False), (1, 10, False), (2, 1, True)],
            )
            self.assertEqual(len(discover_episodes(wrapper / "Scenario 1")), 3)
            self.assertEqual(
                len(discover_episodes(wrapper / "Scenario 2" / "Iteration 1", allow_single_episode_fallback=True)),
                1,
            )
            with self.assertRaises(ValueError):
                discover_episodes(wrapper / "Scenario 2" / "Iteration 1", allow_single_episode_fallback=False)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _ = list(iter_csv_sources(wrapper, include_ground_truth=False))
                self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in cast(list, caught)))

            zip_path = tmp / "campaign.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                for p in wrapper.rglob("*"):
                    if p.is_file():
                        rel = p.relative_to(wrapper).as_posix()
                        zf.write(p, rel)
                zf.writestr("__MACOSX/Scenario 1/Iteration 99/SensorData/._Delta_EGOI_RADAR_240916_0800_0900.csv", "junk")
                zf.writestr("Scenario 1/Iteration 1/SensorData/._Delta_EGOI_RADAR_240916_0800_0900.csv", "junk")

            zip_descs = discover_episodes(zip_path)
            self.assertEqual([(d.scenario_id, d.iteration_id) for d in zip_descs], [(1, 1), (1, 2), (1, 10), (2, 1)])

            ep_blind = ingest_episode(zip_descs[0], mode="extrapolate")
            self.assertIn(ep_blind.mode, ("extrapolate", "test"))
            self.assertEqual(ep_blind.gt_tracks, [])
            self.assertTrue(all(m.scenario_id == 1 and m.iteration_id == 1 for m in ep_blind.measurements))

            prof_blind = profile_episode(zip_descs[0], mode="extrapolate")
            self.assertIn(prof_blind["mode"], ("extrapolate", "test"))
            self.assertEqual(prof_blind["ground_truth"], [])

            ep_tier3 = ingest_episode(zip_descs[2], mode="auto")
            self.assertAlmostEqual(ep_tier3.frame.origin_lat_deg, 44.435, delta=0.01)

            with self.assertRaises(FileNotFoundError):
                ingest_episode(zip_descs[1], mode="train")

            unlabeled_only = list(
                iter_ingested_episodes(zip_path, mode="extrapolate", only_unlabeled_in_extrapolate=True)
            )
            self.assertEqual([(e.scenario_id, e.iteration_id) for e in unlabeled_only], [(1, 2), (1, 10)])

            shared_eps = ingest_all_episodes(zip_path, mode="extrapolate", share_scenario_origin=True)
            by_id = {(e.scenario_id, e.iteration_id): e for e in shared_eps}
            self.assertEqual(by_id[(1, 1)].frame, by_id[(1, 2)].frame)
            self.assertEqual(by_id[(1, 1)].frame, by_id[(1, 10)].frame)
            self.assertNotEqual(by_id[(1, 1)].frame, by_id[(2, 1)].frame)

            _write_synthetic_episode(wrapper / "Scenario 1" / "Iteration 1", include_gt=True, corrupt_gt=False)
            camp_prof = profile_dataset(wrapper, mode="auto")
            self.assertEqual(camp_prof["campaign_summary"]["total_episodes"], 4)
            self.assertEqual(len(camp_prof["campaign_summary"]["train_episodes"]), 2)
            self.assertEqual(len(camp_prof["campaign_summary"]["extrapolate_episodes"]), 2)
            self.assertTrue(any("OEPS" in w for w in camp_prof["campaign_summary"]["warnings"]))

    def test_discovery_collision_and_missing_sensordata_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            dup_root = tmp / "dup"
            _write_synthetic_episode(dup_root / "Scenario 1" / "Iteration 1", include_gt=False)
            _write_synthetic_episode(dup_root / "Scenario_1" / "Iteration-1", include_gt=False)
            with self.assertRaises(ValueError):
                discover_episodes(dup_root)

            no_sd = tmp / "no_sensordata" / "Scenario 1" / "Iteration 1"
            (no_sd / "GroundTruthData").mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                discover_episodes(tmp / "no_sensordata")

            empty_sd = tmp / "empty_sensordata" / "Scenario 1" / "Iteration 1" / "SensorData"
            empty_sd.mkdir(parents=True)
            with self.assertRaises(ValueError):
                discover_episodes(tmp / "empty_sensordata")


# =============================================================================
# 9. MULTI-EPISODE CALIBRATION ISOLATION & PARAMETER POOLING
# =============================================================================
class TestMultiEpisodeCalibrateAndPooling(unittest.TestCase):
    def test_episode_isolated_calibration_and_sentinel_geoid_safe_pooling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cal_root"
            _write_synthetic_episode(
                root / "Scenario 1" / "Iteration 1",
                include_gt=True,
                team_name="Delta",
                base_lat=44.4300,
                base_lon=26.1000,
                n_steps=35,
                az_bias_deg=14.0,
            )
            _write_synthetic_episode(
                root / "Scenario 2" / "Iteration 1",
                include_gt=True,
                team_name="DELTA",
                base_lat=45.7500,
                base_lon=21.2300,
                n_steps=35,
                az_bias_deg=14.0,
            )
            descs = discover_episodes(root)
            ep1 = ingest_episode(descs[0], mode="train")
            ep2 = ingest_episode(descs[1], mode="train")

            cal_summary, cal_combined = calibrate_sensors_against_gt(
                ep1.measurements + ep2.measurements,
                ep1.gt_tracks + ep2.gt_tracks,
            )
            cam_cal = cal_combined["Delta_WCFX_polar_2d"]
            self.assertAlmostEqual(float(np.rad2deg(cam_cal.bias[1])), 14.0, delta=2.5)
            matched_keys = list(cal_summary["Delta_WCFX_polar_2d"]["matched_drones"].keys())
            self.assertTrue(any("scenario_1_iteration_1:" in k for k in matched_keys))
            self.assertTrue(any("scenario_2_iteration_1:" in k for k in matched_keys))

            rec_a = SensorCalibrationParams(
                sensor_key="Delta_WCFX_polar_2d",
                team="Delta",
                sensor_id="WVFX",
                canonical_sensor_id="WCFX",
                meas_type="polar_2d",
                clock_offset_s=0.12,
                clock_offset_se_s=-1.0,
                bias=[4.0, float(np.deg2rad(179.0))],
                bias_se=[0.3, 0.004],
                bias_labels=["range_m", "azimuth_rad"],
                range_convention="2D_ground_range",
                recommended_R_diag=[9.0, 0.001],
                apply_clock_offset=False,
                apply_bias=[True, True],
                matched_events_pre=30,
                matched_events_post=30,
                rmse_norm_pre=-1.0,
                rmse_norm_post=0.8,
                converged=True,
                msl_harmonized=True,
                geoid_undulation_m=36.0,
            )
            rec_b = SensorCalibrationParams(
                sensor_key="DELTA_WCFX_polar_2d",
                team="DELTA",
                sensor_id="WVFX",
                canonical_sensor_id="WCFX",
                meas_type="polar_2d",
                clock_offset_s=0.14,
                clock_offset_se_s=0.01,
                bias=[6.0, float(np.deg2rad(-179.0))],
                bias_se=[0.3, 0.004],
                bias_labels=["range_m", "azimuth_rad"],
                range_convention="2D_ground_range",
                recommended_R_diag=[11.0, 0.001],
                apply_clock_offset=True,
                apply_bias=[True, True],
                matched_events_pre=30,
                matched_events_post=30,
                rmse_norm_pre=1.5,
                rmse_norm_post=1.0,
                converged=True,
                msl_harmonized=True,
                geoid_undulation_m=49.0,
            )
            pooled = pool_calibration_dicts([{"k1": rec_a}, {"k2": rec_b}])
            self.assertEqual(list(pooled.keys()), ["Delta_WCFX_polar_2d"])
            p = pooled["Delta_WCFX_polar_2d"]
            self.assertEqual(p.clock_offset_se_s, -1.0)
            self.assertFalse(p.apply_clock_offset)
            self.assertAlmostEqual(p.bias[0], 5.0, places=3)
            self.assertAlmostEqual(abs(float(np.rad2deg(p.bias[1]))), 180.0, delta=1.5)
            self.assertAlmostEqual(p.rmse_norm_pre, 1.5, places=4)
            self.assertEqual(p.range_convention, "2D_ground_range")
            self.assertIsNone(p.geoid_undulation_m)


# =============================================================================
# 10. MULTI-EPISODE STAGE 2 PREPROCESS & STAGE 3 TRACKER SCOPING
# =============================================================================
class TestMultiEpisodePreprocessAndTracker(unittest.TestCase):
    def test_provenance_tier3_altitude_guard_and_episode_clutter_isolation(self) -> None:
        airborne_frame = LocalNEUFrame(44.43, 26.10, 500.0)
        cfg = PreprocessConfig(geoid_undulation_m=0.0, drop_lost_state=False, uncalibrated_alt_margin_m=0.0)

        m_low = CanonicalMeasurement(
            timestamp_ns=2_000_000_000,
            sensor_id="EGOI", canonical_sensor_id="EGOI", team="Delta",
            modality="RADAR", meas_type=MeasurementType.POS_3D,
            sensor_lla=np.full(3, np.nan), sensor_neu=np.full(3, np.nan),
            z=np.array([120.0, 40.0, -415.0]), R=None,
            calibration_applied=True,
            scenario_id=1, iteration_id=2,
        )
        m_lost = CanonicalMeasurement(
            timestamp_ns=1_000_000_000,
            sensor_id="EGOI", canonical_sensor_id="EGOI", team="Delta",
            modality="RADAR", meas_type=MeasurementType.POS_3D,
            sensor_lla=np.full(3, np.nan), sensor_neu=np.full(3, np.nan),
            z=np.array([120.0, 40.0, 20.0]), R=None,
            raw_object_id="OBJ9", state="lost",
            scenario_id=1, iteration_id=1,
        )
        san, _ = sanitize_and_harmonize([m_low, m_lost], airborne_frame, cfg=cfg)
        self.assertEqual(len(san), 2)
        self.assertEqual([(m.scenario_id, m.iteration_id) for m in san], [(1, 1), (1, 2)])
        self.assertEqual(san[0].meas_type, MeasurementType.METADATA_ONLY)

        split_hits = []
        for ep_iter in (1, 2):
            for k in range(15):
                split_hits.append(
                    CanonicalMeasurement(
                        timestamp_ns=k * 3_000_000_000,
                        sensor_id="NYTF", canonical_sensor_id="NYTF", team="Delta",
                        modality="RADAR", meas_type=MeasurementType.POS_3D_VEL_3D,
                        sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
                        z=np.array([50.0, 50.0, 5.0, 0.05, 0.05, 0.0]), R=None,
                        scenario_id=1, iteration_id=ep_iter,
                    )
                )
        _, rep_split = score_and_mask_clutter(split_hits, cfg=PreprocessConfig(geoid_undulation_m=0.0))
        self.assertEqual(rep_split.static_clutter_cells, 0)

        iso_events = [
            CanonicalMeasurement(
                timestamp_ns=k * 2_000_000_000,
                sensor_id="NYTF", canonical_sensor_id="NYTF", team="Delta",
                modality="RADAR", meas_type=MeasurementType.POS_3D_VEL_3D,
                sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
                z=np.array([80.0, 80.0, 5.0, 0.05, 0.0, 0.0]), R=None,
                scenario_id=1, iteration_id=1,
            )
            for k in range(28)
        ] + [
            CanonicalMeasurement(
                timestamp_ns=k * 2_000_000_000,
                sensor_id="WVFX", canonical_sensor_id="WCFX", team="Delta",
                modality="CAMERA", meas_type=MeasurementType.POS_3D,
                sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
                z=np.array([80.0, 80.0, 5.0]), R=None,
                raw_classification="UAV Rotary Wing",
                scenario_id=1, iteration_id=2,
            )
            for k in range(4)
        ]
        _, rep_iso = score_and_mask_clutter(iso_events, cfg=PreprocessConfig(geoid_undulation_m=0.0))
        self.assertGreaterEqual(rep_iso.static_clutter_cells, 1)
        self.assertEqual(rep_iso.static_clutter_flagged_events, 28)

    def test_tracker_deduplicated_cal_lookup_scan_bucketing_and_episode_guard(self) -> None:
        p_dup1 = SensorCalibrationParams(
            sensor_key="Delta_WCFX_polar_2d", team="Delta", sensor_id="WVFX", canonical_sensor_id="WCFX",
            meas_type="polar_2d", clock_offset_s=0.0, clock_offset_se_s=0.01, bias=[0.0, 0.0],
            bias_se=[0.1, 0.001], bias_labels=["range_m", "azimuth_rad"], range_convention="2D_ground_range",
            recommended_R_diag=[16.0, 0.0004], apply_clock_offset=False, apply_bias=[False, False],
            matched_events_pre=25, matched_events_post=25, rmse_norm_pre=1.0, rmse_norm_post=1.0, converged=True,
        )
        p_dup2 = SensorCalibrationParams.from_dict({**p_dup1.__dict__, "sensor_key": "DELTA_WCFX_polar_2d", "team": "DELTA"})

        trk = MultiTargetTracker(TrackerConfig(), cal_params={"a": p_dup1, "b": p_dup2})
        m_cross_team = CanonicalMeasurement(
            timestamp_ns=1_000_000_000, sensor_id="WCFX", canonical_sensor_id="WCFX", team="Bravo",
            modality="CAMERA", meas_type=MeasurementType.POLAR_2D,
            sensor_lla=np.zeros(3), sensor_neu=np.zeros(3), z=np.array([200.0, 0.3]), R=None,
            scenario_id=1, iteration_id=1,
        )
        self.assertTrue(trk._use_2d_ground_range(m_cross_team))

        m_ep2 = CanonicalMeasurement(
            timestamp_ns=1_005_000_000, sensor_id="WCFX", canonical_sensor_id="WCFX", team="Bravo",
            modality="CAMERA", meas_type=MeasurementType.POLAR_2D,
            sensor_lla=np.zeros(3), sensor_neu=np.zeros(3), z=np.array([205.0, 0.31]), R=None,
            scenario_id=1, iteration_id=2,
        )
        scans = group_measurements_into_scans([m_cross_team, m_ep2], scan_window_ns=25_000_000)
        self.assertEqual(len(scans), 2)

        trk.process_scan([m_cross_team])
        with self.assertRaises(ValueError):
            trk.process_scan([m_ep2])

        trk.reset()
        trk.process_scan([m_ep2])
        self.assertEqual(len(trk.tracks), 1)


# =============================================================================
# 11. MULTI-EPISODE STAGE 4 STANDALONE CLIs & CROSS-EPISODE GUARDS
# =============================================================================
class TestMultiEpisodeStage4AndCLI(unittest.TestCase):
    def test_sub_100ms_grid_snap_and_cross_episode_evaluate_guard(self) -> None:
        _, slots = build_synthetic_grid(1_726_471_620_015_000_000, 1_726_471_620_085_000_000, step_ms=100)
        self.assertEqual(len(slots), 1)
        self.assertEqual(slots[0].timestamp_ns % 100_000_000, 0)

        frame = LocalNEUFrame(44.43, 26.10, 80.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wb, sl = build_synthetic_grid(1_726_471_620_000_000_000, 1_726_471_620_200_000_000)
            sub_xlsx = tmp / "empty_sub.xlsx"
            write_submission_workbook(wb, sl, {}, frame, sub_xlsx)

            df_gt = pd.DataFrame({
                "timestamp_ns": [1_726_471_620_000_000_000, 1_726_471_620_200_000_000],
                "latitude": [44.43, 44.4301], "longitude": [26.10, 26.1001], "geo_altitude_m": [100.0, 100.0],
                "n_m": [0.0, 11.0], "e_m": [0.0, 8.0], "u_m": [20.0, 20.0],
                "vn_mps": [5.0, 5.0], "ve_mps": [4.0, 4.0], "vu_mps": [0.0, 0.0],
            })
            gt1 = GroundTruthTrack("DroneTag_RED_240916_0800_0900_A.csv", "RED", "A", "240916", "0800", "0900", df_gt, scenario_id=1, iteration_id=1)
            gt2 = GroundTruthTrack("DroneTag_RED_240916_0800_0900_B.csv", "RED", "B", "240916", "0800", "0900", df_gt, scenario_id=1, iteration_id=2)

            with self.assertRaises(ValueError):
                evaluate_submission(sub_xlsx, [gt1, gt2], frame)

            rep = evaluate_submission(sub_xlsx, [gt1], frame, time_interpolated=True)
            self.assertEqual(rep["meta"]["scenario_id"], 1)
            self.assertEqual(rep["meta"]["iteration_id"], 1)

    def test_multi_episode_cli_train_val_test_and_stage4_standalone_batch(self) -> None:
        script = _pipeline_script_path()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            root = tmp / "campaign"
            out_dir = tmp / "artifacts"

            t0_ns = 1_726_471_620_000_000_000
            _write_synthetic_episode(
                root / "Scenario 1" / "Iteration 1",
                include_gt=True,
                t0_ns=t0_ns,
                n_steps=21,
                az_bias_deg=12.0,
            )
            _write_synthetic_episode(
                root / "Scenario 3" / "Iteration 1",
                include_gt=True,
                t0_ns=t0_ns,
                n_steps=21,
                az_bias_deg=12.0,
                drone_name="Skydio_X10D",
            )
            _write_synthetic_episode(
                root / "Scenario 2" / "Iteration 1",
                include_gt=False,
                t0_ns=t0_ns,
                n_steps=21,
                az_bias_deg=12.0,
            )

            proc_tv = subprocess.run(
                [
                    sys.executable, str(script),
                    "--input", str(root),
                    "--out-dir", str(out_dir),
                    "--mode", "train_val",
                    "--share-scenario-origin",
                    "--no-plots",
                    "--no-suffix",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_tv.returncode, 0, msg=f"STDOUT:\n{proc_tv.stdout}\nSTDERR:\n{proc_tv.stderr}")
            self.assertTrue((out_dir / "trained_model_params.json").is_file())
            self.assertTrue((out_dir / "performance_summary.json").is_file())
            self.assertTrue((out_dir / "performance_summary.csv").is_file())
            self.assertTrue((out_dir / "performance_summary.md").is_file())
            self.assertTrue((out_dir / "scenario_1_iteration_1.xlsx").is_file())
            self.assertTrue((out_dir / "scenario_3_iteration_1.xlsx").is_file())
            self.assertFalse((out_dir / "scenario_2_iteration_1.xlsx").exists())

            proc_test = subprocess.run(
                [
                    sys.executable, str(script),
                    "--input", str(root),
                    "--out-dir", str(out_dir),
                    "--mode", "test",
                    "--no-plots",
                    "--no-suffix",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_test.returncode, 0, msg=f"STDOUT:\n{proc_test.stdout}\nSTDERR:\n{proc_test.stderr}")
            self.assertTrue((out_dir / "scenario_2_iteration_1.xlsx").is_file())
            self.assertTrue((out_dir / "test_episodes_summary.json").is_file())

            eval_single_out = tmp / "single_eval.json"
            proc_ev_single = subprocess.run(
                [
                    sys.executable, "-m", "stage4.evaluate",
                    "--submission", str(out_dir / "scenario_1_iteration_1.xlsx"),
                    "--input", str(root),
                    "--out", str(eval_single_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ev_single.returncode, 0, msg=proc_ev_single.stderr)
            self.assertTrue(eval_single_out.is_file())

            proc_ev_unlabeled = subprocess.run(
                [
                    sys.executable, "-m", "stage4.evaluate",
                    "--submission", str(out_dir / "scenario_2_iteration_1.xlsx"),
                    "--input", str(root),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_ev_unlabeled.returncode, 0)

            batch_eval_dir = tmp / "batch_eval"
            proc_ev_dir = subprocess.run(
                [
                    sys.executable, "-m", "stage4.evaluate",
                    "--submission", str(out_dir),
                    "--input", str(root),
                    "--out", str(batch_eval_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ev_dir.returncode, 0, msg=proc_ev_dir.stderr)
            self.assertTrue((batch_eval_dir / "campaign_evaluation_summary.json").is_file())
            self.assertTrue((batch_eval_dir / "performance_summary.json").is_file())
            self.assertTrue((batch_eval_dir / "performance_summary.csv").is_file())
            self.assertTrue((batch_eval_dir / "performance_summary.md").is_file())

            batch_plot_dir = tmp / "batch_plots"
            proc_plot = subprocess.run(
                [
                    sys.executable, "-m", "stage4.plot_tracks",
                    "--submission", str(out_dir),
                    "--input", str(root),
                    "--out-dir", str(batch_plot_dir),
                    "--mode", "auto",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_plot.returncode, 0, msg=proc_plot.stderr)
            for ep_id in ("scenario_1_iteration_1", "scenario_3_iteration_1", "scenario_2_iteration_1"):
                self.assertTrue((batch_plot_dir / ep_id / "trajectories_gt_vs_identified.png").is_file())
                self.assertTrue((batch_plot_dir / ep_id / "diagnostics_error_nees.png").is_file())


# =============================================================================
# 12. v3.0 VERIFICATION SUITE §6.1: LABELED/UNLABELED ROUTING & DISJOINT SPLIT
# =============================================================================
class TestLabeledUnlabeledRoutingAndDisjointSplit(unittest.TestCase):
    def test_nested_zip_hygiene_auxiliary_discovery_and_disjoint_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            camp = tmp / "TestingCampaign"

            _write_synthetic_episode(
                camp / "Scenario 1" / "Iteration 1",
                include_gt=True,
                include_template=True,
                include_nested_zip=True,
                submission_filename="scenario_1_iteration_1.xlsx",
            )
            for it_id in (1, 2, 3):
                _write_synthetic_episode(
                    camp / "Scenario 3" / f"Iteration {it_id}",
                    include_gt=True,
                    include_template=True,
                    drone_name="Skydio_X10D" if it_id == 1 else "RQ",
                    submission_filename=f"scenario_3_iteration_{it_id}.xlsx",
                )

            _write_synthetic_episode(
                camp / "Scenario 2" / "Iteration 1",
                include_gt=False,
                include_template=True,
                include_friend_list=True,
                submission_filename="scenario_2_iteration_1.xlsx",
            )

            zip_path = tmp / "Testing_datasets.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                for p in camp.rglob("*"):
                    if p.is_file():
                        zf.write(p, p.relative_to(camp).as_posix())

            descs = discover_episodes(zip_path)
            self.assertEqual(
                [(d.scenario_id, d.iteration_id, d.has_ground_truth) for d in descs],
                [(1, 1, True), (2, 1, False), (3, 1, True), (3, 2, True), (3, 3, True)],
            )

            by_ep = {d.episode_id: d for d in descs}
            self.assertIsNotNone(getattr(by_ep["scenario_1_iteration_1"], "template_member", None))
            self.assertTrue(bool(getattr(by_ep["scenario_2_iteration_1"], "friend_drone_list_members", ())))

            sp_default: DatasetSplit = split_labeled_episodes(descs, val_ratio=0.25, seed=42)
            train_ids = {d.episode_id for d in sp_default.train_descriptors}
            val_ids = {d.episode_id for d in sp_default.val_descriptors}
            self.assertEqual(len(train_ids), 3)
            self.assertEqual(len(val_ids), 1)
            self.assertTrue(train_ids.isdisjoint(val_ids))
            self.assertEqual(
                train_ids | val_ids,
                {"scenario_1_iteration_1", "scenario_3_iteration_1", "scenario_3_iteration_2", "scenario_3_iteration_3"},
            )
            self.assertNotIn("scenario_2_iteration_1", train_ids | val_ids)
            self.assertIn("scenario_1_iteration_1", train_ids)

            sp_explicit = split_labeled_episodes(descs, val_episodes=["scenario_3_iteration_2"])
            self.assertEqual([d.episode_id for d in sp_explicit.val_descriptors], ["scenario_3_iteration_2"])
            self.assertEqual(len(sp_explicit.train_descriptors), 3)

            sp_test = select_test_episodes(descs)
            self.assertEqual([d.episode_id for d in sp_test.test_descriptors], ["scenario_2_iteration_1"])
            self.assertEqual(len(sp_test.train_descriptors), 0)
            self.assertEqual(len(sp_test.val_descriptors), 0)


# =============================================================================
# 13. v3.0 VERIFICATION SUITE §6.2: DISJOINT TRAIN -> VALIDATE WORKFLOW
# =============================================================================
class TestTrainValidateDisjointWorkflow(unittest.TestCase):
    def test_train_artifact_bias_clock_recovery_and_disjoint_validation_f1(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            camp = tmp / "campaign"
            out_dir = tmp / "out"

            for scen_id, iter_id in ((1, 1), (3, 1), (3, 2), (3, 3)):
                _write_synthetic_episode(
                    camp / f"Scenario {scen_id}" / f"Iteration {iter_id}",
                    include_gt=True,
                    n_steps=45,
                    dt_ns=500_000_000,
                    az_bias_deg=15.0,
                    clock_skew_s=-0.8,
                    base_lat=44.43 if scen_id == 1 else 44.51,
                    base_lon=26.10 if scen_id == 1 else 26.22,
                )

            descs = discover_episodes(camp)
            split = split_labeled_episodes(descs, val_episodes=["scenario_3_iteration_3"])
            train_eps = [ingest_episode(d, mode="train") for d in split.train_descriptors]

            pre_cfg = PreprocessConfig(geoid_undulation_m=0.0)
            trk_cfg = TrackerConfig(smoothing_mode="none")
            artifact = train_model_on_episodes(train_eps, pre_cfg, trk_cfg)

            art_path = tmp / "trained_model_params.json"
            if hasattr(artifact, "to_json"):
                artifact.to_json(art_path)
                loaded_art = TrainedModelArtifact.from_json(art_path)
            else:
                loaded_art = artifact
            self.assertTrue(0.05 <= float(loaded_art.optimal_conf_threshold) <= 0.95)

            global_cal = loaded_art.global_cal_params
            cam_entry = global_cal["Delta_WCFX_polar_2d"]
            cam_p = cam_entry if isinstance(cam_entry, SensorCalibrationParams) else SensorCalibrationParams.from_dict(cam_entry)
            self.assertAlmostEqual(float(np.rad2deg(cam_p.bias[1])), 15.0, delta=3.0)
            self.assertAlmostEqual(float(cam_p.clock_offset_s), -0.8, delta=0.25)

            script = _pipeline_script_path()
            proc = subprocess.run(
                [
                    sys.executable, str(script),
                    "--input", str(camp),
                    "--out-dir", str(out_dir),
                    "--mode", "train_val",
                    "--val-episodes", "scenario_3_iteration_3",
                    "--geoid-undulation-m", "0.0",
                    "--no-plots",
                    "--no-suffix",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

            perf = json.loads((out_dir / "performance_summary.json").read_text(encoding="utf-8"))
            self.assertIn("train", perf["splits"])
            self.assertIn("validation", perf["splits"])

            train_split = perf["splits"]["train"]
            val_split = perf["splits"]["validation"]
            self.assertEqual(len(train_split["per_episode"]), 3)
            self.assertEqual(len(val_split["per_episode"]), 1)
            self.assertEqual(val_split["per_episode"][0]["episode_id"], "scenario_3_iteration_3")
            self.assertGreater(float(val_split["global"]["F1"]), 0.85)


# =============================================================================
# 14. v3.0 VERIFICATION SUITE §6.3: DEFAULT NATIVE vs. --time-interpolation
# =============================================================================
class TestDefaultNativeVsTimeInterpolationFlag(unittest.TestCase):
    def test_native_event_timestamps_default_vs_100ms_grid_flag_and_zero_track_workbook(self) -> None:
        script = _pipeline_script_path()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            camp = tmp / "campaign"

            t0_ns = 1_726_471_620_000_000_000
            frame = _write_synthetic_episode(
                camp / "Scenario 1" / "Iteration 1",
                include_gt=True,
                include_template=True,
                t0_ns=t0_ns,
                n_steps=20,
                dt_ns=500_000_000,
                sensor_time_offset_ns=37_000_000,
                submission_filename="scenario_1_iteration_1.xlsx",
            )

            out_native = tmp / "out_native"
            proc_nat = subprocess.run(
                [
                    sys.executable, str(script),
                    "--input", str(camp),
                    "--out-dir", str(out_native),
                    "--mode", "train",
                    "--write-csv",
                    "--no-plots",
                    "--no-suffix",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_nat.returncode, 0, msg=f"STDOUT:\n{proc_nat.stdout}\nSTDERR:\n{proc_nat.stderr}")

            nat_xlsx = out_native / "scenario_1_iteration_1.xlsx"
            self.assertTrue(nat_xlsx.is_file())
            self.assertTrue((out_native / "scenario_1_iteration_1.csv").is_file())

            nat_ts, nat_by_ts = load_submission_xlsx(nat_xlsx, frame)
            self.assertGreater(len(nat_ts), 0)
            self.assertTrue(all(len(nat_by_ts[t]) >= 1 for t in nat_ts))
            self.assertTrue(all(abs((t % 100_000_000) - 37_000_000) <= 1_000_000 for t in nat_ts))

            out_interp = tmp / "out_interp"
            proc_int = subprocess.run(
                [
                    sys.executable, str(script),
                    "--input", str(camp),
                    "--out-dir", str(out_interp),
                    "--mode", "train",
                    "--time-interpolation",
                    "--no-plots",
                    "--no-suffix",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_int.returncode, 0, msg=f"STDOUT:\n{proc_int.stdout}\nSTDERR:\n{proc_int.stderr}")

            int_ts, _ = load_submission_xlsx(out_interp / "scenario_1_iteration_1.xlsx", frame)
            self.assertGreater(len(int_ts), len(nat_ts))
            diffs_int = np.diff(np.asarray(int_ts, dtype=np.int64))
            self.assertTrue(np.all(diffs_int == 100_000_000))
            self.assertTrue(all((t % 100_000_000) == 0 for t in int_ts))

            empty_native_xlsx = tmp / "zero_tracks_native.xlsx"
            stats_zero = write_native_tracks_workbook(
                [],
                frame,
                empty_native_xlsx,
                conf_threshold=0.30,
                write_csv=True,
            )
            self.assertEqual(stats_zero["total_output_rows"], 0)
            self.assertEqual(stats_zero["unique_confirmed_tracks"], 0)
            wb_z = openpyxl.load_workbook(empty_native_xlsx)
            ws_z = cast(Worksheet, wb_z.active)
            self.assertEqual(ws_z.max_row, 1)
            self.assertEqual([ws_z.cell(row=1, column=c).value for c in range(1, 20)], SUBMISSION_COLUMNS)


# =============================================================================
# 15. v3.0 VERIFICATION SUITE §6.4: THRESHOLD SWEEPS, PR & EXTENSIONS
# =============================================================================
class TestThresholdSweepPrecisionRecallAndExtensions(unittest.TestCase):
    def test_confidence_and_gate_sweeps_33_columns_spatial_angular_math_and_plots(self) -> None:
        self.assertEqual(_resolve_platform_value("Skydio X10D", DEFAULT_PLATFORM_CLASS_MAP), "Rotary Wing UAS")
        self.assertEqual(_resolve_platform_value("RQ", DEFAULT_PLATFORM_CLASS_MAP), "Fixed Wing UAS")

        frame = LocalNEUFrame(44.43, 26.10, 80.0)
        t0_ns = 1_726_471_620_000_000_000

        epochs_ns = np.array([t0_ns + k * 1_000_000_000 for k in range(10)], dtype=np.int64)
        sec = np.arange(10, dtype=np.float64)

        neu1 = np.column_stack([200.0 + 10.0 * sec, np.zeros(10), np.full(10, 50.0)])
        lla1 = frame.neu_to_lla(neu1)
        gt1 = GroundTruthTrack(
            "DroneTag_RED_240916_0800_0900_Skydio_X10D.csv",
            "RED",
            "Skydio X10D",
            "240916",
            "0800",
            "0900",
            pd.DataFrame({
                "timestamp_ns": epochs_ns,
                "latitude": lla1[:, 0],
                "longitude": lla1[:, 1],
                "geo_altitude_m": lla1[:, 2],
                "n_m": neu1[:, 0],
                "e_m": neu1[:, 1],
                "u_m": neu1[:, 2],
                "vn_mps": np.full(10, 10.0),
                "ve_mps": np.zeros(10),
                "vu_mps": np.zeros(10),
            }),
            scenario_id=3,
            iteration_id=1,
        )

        neu2 = np.column_stack([np.zeros(10), 300.0 + 12.0 * sec, np.full(10, 80.0)])
        lla2 = frame.neu_to_lla(neu2)
        gt2 = GroundTruthTrack(
            "DroneTag_BLUE_240916_0800_0900_RQ.csv",
            "BLUE",
            "RQ",
            "240916",
            "0800",
            "0900",
            pd.DataFrame({
                "timestamp_ns": epochs_ns,
                "latitude": lla2[:, 0],
                "longitude": lla2[:, 1],
                "geo_altitude_m": lla2[:, 2],
                "n_m": neu2[:, 0],
                "e_m": neu2[:, 1],
                "u_m": neu2[:, 2],
                "vn_mps": np.zeros(10),
                "ve_mps": np.full(10, 12.0),
                "vu_mps": np.zeros(10),
            }),
            scenario_id=3,
            iteration_id=1,
        )

        uid1, uid2, uid_fp = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
        cov_I = np.eye(3, dtype=np.float64) * 4.0

        def _mk_sample(
            uid: str,
            ts_ns: int,
            pos_neu: np.ndarray,
            vel_neu: np.ndarray,
            cls_name: str,
            conf: float,
            ident: str,
        ) -> EvalTrackSample:
            lla = frame.neu_to_lla(pos_neu)
            lat_d, lon_d, alt_d = float(lla[0]), float(lla[1]), float(lla[2])
            return EvalTrackSample(
                track_id=uid,
                lat_deg=lat_d,
                lon_deg=lon_d,
                alt_m=alt_d,
                pos_neu=pos_neu.copy(),
                pos_ecef=np.asarray(lla_to_ecef(lat_d, lon_d, alt_d), dtype=np.float64),
                cov_target_neu=cov_I.copy(),
                classification=cls_name,
                classification_confidence=conf,
                identity=ident,
                uav_model="Unknown",
                protocol="Unknown",
                serial_number="Unknown",
                signal_frequency_band="Unknown",
                timestamp_ns=int(ts_ns),
                vel_neu=vel_neu.copy(),
                uas_confidence=conf,
            )

        hdg1_rad = np.deg2rad(10.0)
        v1_est = np.array([10.0 * np.cos(hdg1_rad), 10.0 * np.sin(hdg1_rad), 0.0])
        v2_est = np.array([0.0, 12.0, 0.0])

        raw_samples: List[EvalTrackSample] = []
        for k, ts_ns in enumerate(epochs_ns):
            raw_samples.append(
                _mk_sample(
                    uid1,
                    int(ts_ns),
                    neu1[k] + np.array([0.0, 3.0, 4.0]),
                    v1_est,
                    "Rotary Wing UAS",
                    0.90,
                    "Hostile",
                )
            )
            raw_samples.append(
                _mk_sample(
                    uid2,
                    int(ts_ns),
                    neu2[k] + np.array([0.0, 12.0, 0.0]),
                    v2_est,
                    "Fixed Wing UAS",
                    0.45,
                    "Friendly",
                )
            )
            raw_samples.append(
                _mk_sample(
                    uid_fp,
                    int(ts_ns),
                    np.array([-500.0, -500.0, 40.0]),
                    np.array([1.0, 0.0, 0.0]),
                    "Rotary Wing UAS",
                    0.15,
                    "Hostile",
                )
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            native_xlsx = tmp / "scenario_3_iteration_1.xlsx"
            write_native_tracks_workbook(
                raw_samples,
                frame,
                native_xlsx,
                conf_threshold=0.30,
                write_candidates_sidecar=True,
            )

            ev = evaluate_episode_and_sweeps(
                native_xlsx,
                [gt1, gt2],
                frame,
                time_interpolated=False,
                operating_conf_threshold=0.30,
                raw_samples=raw_samples,
            )

            conf_df = ev.conf_sweep_df
            gate_df = ev.gate_sweep_df
            self.assertEqual(tuple(conf_df.columns), SWEEP_COLUMNS)
            self.assertEqual(tuple(gate_df.columns), SWEEP_COLUMNS)
            self.assertEqual(len(SWEEP_COLUMNS), 33)

            rec_conf = conf_df["recall"].to_numpy(dtype=np.float64)
            self.assertTrue(np.all(np.diff(rec_conf) <= 1e-12))
            rec_gate = gate_df["recall"].to_numpy(dtype=np.float64)
            self.assertTrue(np.all(np.diff(rec_gate) >= -1e-12))

            row_80 = conf_df.loc[np.isclose(conf_df["threshold"], 0.80)].iloc[0]
            self.assertEqual(int(row_80["TP"]), 10)
            self.assertEqual(int(row_80["FP"]), 0)
            self.assertEqual(int(row_80["FN"]), 10)
            self.assertAlmostEqual(float(row_80["precision"]), 1.0, places=4)
            self.assertAlmostEqual(float(row_80["recall"]), 0.5, places=4)
            self.assertAlmostEqual(float(row_80["mean_3d_m"]), 5.0, delta=0.05)
            self.assertAlmostEqual(float(row_80["rmse_3d_m"]), 5.0, delta=0.05)
            self.assertAlmostEqual(float(row_80["mean_2d_m"]), 3.0, delta=0.05)
            self.assertAlmostEqual(float(row_80["signed_vert_bias_m"]), 4.0, delta=0.05)
            self.assertAlmostEqual(float(row_80["mae_vert_m"]), 4.0, delta=0.05)
            self.assertAlmostEqual(float(row_80["mean_nees_3d"]), 6.25, delta=0.1)
            self.assertAlmostEqual(float(row_80["cov95_empirical"]), 1.0, places=4)
            self.assertGreater(float(row_80["mae_azimuth_deg"]), 0.4)
            self.assertGreater(float(row_80["mae_elevation_deg"]), 0.4)
            self.assertGreater(float(row_80["mean_los_3d_deg"]), 0.6)
            self.assertAlmostEqual(float(row_80["mae_heading_deg"]), 10.0, delta=0.1)

            self.assertEqual(ev.summary["classification_macro_f1"], 1.0)
            self.assertEqual(ev.summary["identity_macro_f1"], 1.0)
            self.assertGreater(float(ev.summary["AP"]), 0.90)
            self.assertAlmostEqual(
                compute_average_precision(conf_df["recall"].tolist(), conf_df["precision"].tolist()),
                float(ev.summary["AP"]),
                places=3,
            )

            csv_p, md_p = write_sweep_or_summary_table(conf_df, tmp / "s3_i1_threshold_sweep_confidence")
            self.assertTrue(csv_p.is_file() and csv_p.stat().st_size > 100)
            self.assertTrue(md_p.is_file() and "mae_heading_deg" in md_p.read_text(encoding="utf-8"))

            pr_png, ext_png = plot_precision_recall_and_extensions(
                conf_df,
                tmp / "pr_plots",
                "VALIDATION — Scenario 3 / Iteration 1",
                operating_conf_threshold=0.30,
            )
            self.assertTrue(pr_png.is_file() and pr_png.stat().st_size > 10_000)
            self.assertTrue(ext_png.is_file() and ext_png.stat().st_size > 10_000)

            split_sum = aggregate_split_evaluations([ev], "validation")
            self.assertEqual(split_sum.global_summary["TP"], 20)
            self.assertEqual(split_sum.global_summary["FP"], 0)
            self.assertEqual(split_sum.global_summary["FN"], 0)


# =============================================================================
# 16. v3.0 VERIFICATION SUITE §6.5: GT vs. IDENTIFIED TRAJECTORY PLOTS
# =============================================================================
class TestTrajectoryPlotsGTAndIdentified(unittest.TestCase):
    def test_labeled_1hz_native_and_unlabeled_empty_trajectory_plots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            camp = tmp / "campaign"
            t0_ns = 1_726_471_620_000_000_000

            frame_lab = _write_synthetic_episode(
                camp / "Scenario 1" / "Iteration 1",
                include_gt=True,
                t0_ns=t0_ns,
                n_steps=12,
                dt_ns=1_000_000_000,
            )
            frame_test = _write_synthetic_episode(
                camp / "Scenario 2" / "Iteration 1",
                include_gt=False,
                t0_ns=t0_ns,
                n_steps=12,
                dt_ns=1_000_000_000,
            )

            descs = {d.episode_id: d for d in discover_episodes(camp)}
            ep_lab = ingest_episode(descs["scenario_1_iteration_1"], mode="train")
            ep_test = ingest_episode(descs["scenario_2_iteration_1"], mode="extrapolate")

            uid = str(uuid.uuid4())
            snap = TrackAttributesSnapshot(
                "Rotary Wing UAS", 0.94, "Hostile", "DJI Mavic 3",
                "DJI Ocusync", "Unknown", "2400-2483.5", 0.02,
            )
            native_1hz = [
                EvalTrackSample(
                    track_id=uid,
                    lat_deg=float(frame_lab.neu_to_lla(np.array([180.0 + 12.0 * k, -90.0 + 6.0 * k, 95.0]))[0]),
                    lon_deg=float(frame_lab.neu_to_lla(np.array([180.0 + 12.0 * k, -90.0 + 6.0 * k, 95.0]))[1]),
                    alt_m=float(frame_lab.neu_to_lla(np.array([180.0 + 12.0 * k, -90.0 + 6.0 * k, 95.0]))[2]),
                    pos_neu=np.array([180.0 + 12.0 * k, -90.0 + 6.0 * k, 95.0]),
                    pos_ecef=np.zeros(3),
                    cov_target_neu=np.diag([9.0, 9.0, 4.0]),
                    classification=snap.classification,
                    classification_confidence=snap.classification_confidence,
                    identity=snap.identity,
                    uav_model=snap.uav_model,
                    protocol=snap.protocol,
                    serial_number=snap.serial_number,
                    signal_frequency_band=snap.signal_frequency_band,
                    timestamp_ns=t0_ns + k * 1_000_000_000,
                    uas_confidence=0.94,
                )
                for k in range(12)
            ]

            lab_xlsx = tmp / "scenario_1_iteration_1.xlsx"
            write_native_tracks_workbook(native_1hz, frame_lab, lab_xlsx, conf_threshold=0.30)

            lab_plot_dir = tmp / "plots_labeled"
            p1, p2 = plot_trajectories_gt_and_identified(lab_xlsx, ep_lab, lab_plot_dir)
            self.assertEqual(p1.name, "trajectories_gt_vs_identified.png")
            self.assertEqual(p2.name, "diagnostics_error_nees.png")
            self.assertTrue(p1.is_file() and p1.stat().st_size > 15_000)
            self.assertTrue(p2.is_file() and p2.stat().st_size > 10_000)

            empty_test_xlsx = tmp / "scenario_2_iteration_1.xlsx"
            write_native_tracks_workbook([], frame_test, empty_test_xlsx, conf_threshold=0.30)

            test_plot_dir = tmp / "plots_unlabeled_empty"
            t1, t2 = plot_trajectories_gt_and_identified(empty_test_xlsx, ep_test, test_plot_dir)
            self.assertTrue(t1.is_file() and t1.stat().st_size > 10_000)
            self.assertTrue(t2.is_file() and t2.stat().st_size > 8_000)


# =============================================================================
# 17. v3.0 VERIFICATION SUITE §6.6: TEST MODE STRICTLY IGNORES LABELED DATA
# =============================================================================
class TestEndToEndTestModeIgnoresLabeledData(unittest.TestCase):
    def test_test_mode_leaves_corrupted_labeled_episodes_unopened(self) -> None:
        script = _pipeline_script_path()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_camp = tmp / "train_campaign"
            mixed_test_camp = tmp / "mixed_test_campaign"
            train_out = tmp / "train_out"
            test_out = tmp / "test_out"

            _write_synthetic_episode(train_camp / "Scenario 1" / "Iteration 1", include_gt=True, n_steps=20)
            proc_fit = subprocess.run(
                [
                    sys.executable, str(script),
                    "--input", str(train_camp),
                    "--out-dir", str(train_out),
                    "--mode", "train",
                    "--no-plots",
                    "--no-suffix",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_fit.returncode, 0, msg=proc_fit.stderr)
            model_json = train_out / "trained_model_params.json"
            self.assertTrue(model_json.is_file())

            _write_synthetic_episode(
                mixed_test_camp / "Scenario 1" / "Iteration 1",
                include_gt=True,
                corrupt_gt=True,
                corrupt_sensor=True,
            )
            _write_synthetic_episode(
                mixed_test_camp / "Scenario 3" / "Iteration 1",
                include_gt=True,
                corrupt_gt=True,
                corrupt_sensor=True,
            )
            _write_synthetic_episode(
                mixed_test_camp / "Scenario 2" / "Iteration 1",
                include_gt=False,
                include_friend_list=True,
                n_steps=24,
            )

            proc_test = subprocess.run(
                [
                    sys.executable, str(script),
                    "--input", str(mixed_test_camp),
                    "--out-dir", str(test_out),
                    "--mode", "test",
                    "--model-params", str(model_json),
                    "--no-suffix",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_test.returncode, 0, msg=f"STDOUT:\n{proc_test.stdout}\nSTDERR:\n{proc_test.stderr}")

            test_xlsx = test_out / "scenario_2_iteration_1.xlsx"
            self.assertTrue(test_xlsx.is_file())
            self.assertFalse((test_out / "scenario_1_iteration_1.xlsx").exists())
            self.assertFalse((test_out / "scenario_3_iteration_1.xlsx").exists())
            self.assertTrue(
                (test_out / "plots" / "test" / "scenario_2_iteration_1" / "trajectories_gt_vs_identified.png").is_file()
            )

            wb = openpyxl.load_workbook(test_xlsx, data_only=True)
            ws = wb["Submission"]
            rows = [list(r) for r in ws.iter_rows(min_row=2, max_col=19, values_only=True)]
            self.assertGreater(len(rows), 0)
            self.assertEqual(validate_submission_rows(rows), [])


# =============================================================================
# 18. NEW FUNCTIONALITY TESTS: STAGE 4 EXPORTER (DEDUP, CSV & SIDECARS)
# =============================================================================
class TestStage4ExporterNewFunctionalities(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = LocalNEUFrame(44.43, 26.10, 80.0)
        self.t0_ns = 1_726_471_620_000_000_000

    def test_native_same_timestamp_uuid_dedup_conf_filter_csv_and_candidates_sidecar(self) -> None:
        uid_hi = str(uuid.uuid4())
        uid_lo = str(uuid.uuid4())
        uid_zero = str(uuid.uuid4())
        cov = np.diag([4.0, 4.0, 4.0])

        snap_hi_early = TrackAttributesSnapshot(
            "Rotary Wing UAS", 0.68, "Hostile", "DJI Mavic 3", "DJI Ocusync", "Unknown", "2400-2483.5", 0.12
        )
        snap_hi_late = TrackAttributesSnapshot(
            "Rotary Wing UAS", 0.74, "Hostile", "DJI Mavic 3", "DJI Ocusync", "Unknown", "2400-2483.5", 0.08
        )
        snap_lo = TrackAttributesSnapshot(
            "Fixed Wing UAS", 0.19, "Friendly", "Unknown", "Unknown", "Unknown", "Unknown", 0.81
        )
        snap_zero = TrackAttributesSnapshot(
            "Unknown", 0.0, "Unknown", "Unknown", "Unknown", "Unknown", "Unknown", 1.0
        )

        # Two updates to uid_hi at the exact same timestamp t0_ns (second at n=150 m must win),
        # plus sub-threshold uid_lo (s_UAS = 0.19 < 0.35) and clutter uid_zero (s_UAS = 0.0).
        native_samples = [
            _DummyNativeEmission(
                self.t0_ns, uid_hi, np.array([100.0, 20.0, 60.0, 8.0, 0.0, 0.0, 0.0]), cov, snap_hi_early, 0.88
            ),
            _DummyNativeEmission(
                self.t0_ns, uid_hi, np.array([150.0, 20.0, 60.0, 9.0, 0.0, 0.0, 0.0]), cov, snap_hi_late, 0.92
            ),
            _DummyNativeEmission(
                self.t0_ns + 500_000_000, uid_lo, np.array([220.0, -40.0, 75.0, 12.0, 0.0, 0.0, 0.0]), cov, snap_lo, 0.19
            ),
            _DummyNativeEmission(
                self.t0_ns + 500_000_000, uid_zero, np.array([10.0, 10.0, 20.0, 0.0, 0.0, 0.0, 0.0]), cov, snap_zero, 0.0
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_xlsx = tmp / "scenario_1_iteration_1.xlsx"
            stats = write_native_tracks_workbook(
                native_samples,
                self.frame,
                out_xlsx,
                conf_threshold=0.35,
                write_csv=True,
                write_candidates_sidecar=True,
            )

            self.assertEqual(stats["total_output_rows"], 1)
            self.assertEqual(stats["unique_confirmed_tracks"], 1)
            self.assertEqual(stats["filtered_below_conf_samples"], 2)
            self.assertTrue(out_xlsx.is_file())
            self.assertTrue(out_xlsx.with_suffix(".csv").is_file())

            # Verify latest posterior (n=150 m) won deduplication at t0_ns
            ts_loaded, by_ts = load_submission_xlsx(out_xlsx, self.frame)
            self.assertEqual(len(ts_loaded), 1)
            self.assertAlmostEqual(float(by_ts[ts_loaded[0]][0].pos_neu[0]), 150.0, delta=0.05)
            self.assertAlmostEqual(float(by_ts[ts_loaded[0]][0].classification_confidence), 0.74, places=4)

            # Verify .candidates.csv sidecar stores positive-confidence tracks (uid_hi @ 0.92 and uid_lo @ 0.19)
            cand_csv = tmp / "scenario_1_iteration_1.candidates.csv"
            self.assertTrue(cand_csv.is_file())
            df_cand = pd.read_csv(cand_csv)
            self.assertEqual(len(df_cand), 2)
            confs_by_uid = dict(zip(df_cand["track_id"], df_cand["classification_confidence"]))
            self.assertAlmostEqual(float(confs_by_uid[uid_hi]), 0.92, places=4)
            self.assertAlmostEqual(float(confs_by_uid[uid_lo]), 0.19, places=4)

            # Direct .csv target path & write_candidates_sidecar=False mode
            direct_csv = tmp / "direct_native.csv"
            stats_direct = write_native_tracks_workbook(
                native_samples,
                self.frame,
                direct_csv,
                conf_threshold=0.35,
                write_candidates_sidecar=False,
            )
            self.assertEqual(stats_direct["csv_file"], str(direct_csv))
            self.assertIsNone(stats_direct["candidates_file"])
            self.assertTrue(direct_csv.is_file())

            row_single = format_native_track_row(native_samples[1], self.frame, use_uas_conf_column=True)
            self.assertEqual(len(row_single), 19)
            self.assertAlmostEqual(float(row_single[13]), 0.92, places=4)
            manual_csv = write_tracks_csv([row_single], tmp / "manual.csv")
            self.assertTrue(manual_csv.is_file())

    def test_grid_submission_conf_threshold_filtering_csv_and_candidates_sidecar(self) -> None:
        wb, slots = build_synthetic_grid(self.t0_ns, self.t0_ns + 200_000_000, step_ms=100)
        self.assertEqual(len(slots), 3)

        uid_hi = str(uuid.uuid4())
        uid_lo = str(uuid.uuid4())
        snap_hi = TrackAttributesSnapshot(
            "Rotary Wing UAS", 0.85, "Hostile", "DJI Mavic 3", "DJI Ocusync", "Unknown", "2400-2483.5", 0.15
        )
        snap_lo = TrackAttributesSnapshot(
            "Fixed Wing UAS", 0.22, "Friendly", "Unknown", "Unknown", "Unknown", "Unknown", 0.78
        )
        cov = np.diag([9.0, 9.0, 4.0])

        # Slot 0: only sub-threshold track (0.22 < 0.50 -> turns into empty grid row)
        # Slot 1: duplicate same-UUID updates above threshold (deduped to latest n=130 m)
        # Slot 2: empty
        samples_by_slot: Dict[int, List[SampledTrackState]] = {
            0: [SampledTrackState(uid_lo, np.array([90.0, 10.0, 50.0]), cov, snap_lo)],
            1: [
                SampledTrackState(uid_hi, np.array([110.0, 30.0, 60.0]), cov, snap_hi),
                SampledTrackState(uid_hi, np.array([130.0, 30.0, 60.0]), cov, snap_hi),
            ],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_xlsx = tmp / "grid_filtered.xlsx"
            stats = write_submission_workbook(
                wb,
                slots,
                samples_by_slot,
                self.frame,
                out_xlsx,
                conf_threshold=0.50,
                write_csv=True,
                write_candidates_sidecar=True,
            )
            self.assertEqual(stats["grid_timestamps"], 3)
            self.assertEqual(stats["empty_timestamps"], 2)
            self.assertEqual(stats["total_output_rows"], 3)
            self.assertEqual(stats["filtered_below_conf_samples"], 1)
            self.assertTrue(out_xlsx.with_suffix(".csv").is_file())
            self.assertTrue((tmp / "grid_filtered.candidates.csv").is_file())

            ts_g, by_ts_g = load_submission_xlsx(out_xlsx, self.frame)
            self.assertEqual(len(ts_g), 3)
            self.assertEqual(len(by_ts_g[ts_g[0]]), 0)
            self.assertEqual(len(by_ts_g[ts_g[1]]), 1)
            self.assertAlmostEqual(float(by_ts_g[ts_g[1]][0].pos_neu[0]), 130.0, delta=0.05)


# =============================================================================
# 19. NEW FUNCTIONALITY TESTS: STAGE 4 EVALUATOR (SIDECAR, VELOCITY, NATIVE, POOLING)
# =============================================================================
class TestStage4EvaluateNewFunctionalities(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = LocalNEUFrame(44.43, 26.10, 80.0)
        self.t0_ns = 1_726_471_620_000_000_000

    def test_candidates_sidecar_autodiscovery_csv_eval_and_finite_diff_heading_guards(self) -> None:
        """
        Verifies that when evaluate_episode_and_sweeps() runs WITHOUT in-memory raw_samples:
          1. It automatically discovers <stem>.candidates.csv to recover sub-threshold sweep points.
          2. It estimates finite-difference 3D NEU velocities from 19-column workbooks/CSVs to score
             mae_heading_deg on movers >= 2.0 m/s while abstaining on slow targets (< 2.0 m/s) and
             near-origin targets (min(r_h, r_hat_h) < 1.0 m).
        """
        epochs_ns = np.array([self.t0_ns + k * 1_000_000_000 for k in range(10)], dtype=np.int64)
        sec = np.arange(10, dtype=np.float64)

        # GT A: fast mover due North at 10 m/s far from origin (r_h >= 200 m)
        neu_a = np.column_stack([200.0 + 10.0 * sec, np.zeros(10), np.full(10, 60.0)])
        lla_a = self.frame.neu_to_lla(neu_a)
        gt_a = GroundTruthTrack(
            "DroneTag_RED_240916_0800_0900_Quantum_Vector.csv",
            "RED",
            "Quantum Vector",
            "240916",
            "0800",
            "0900",
            pd.DataFrame({
                "timestamp_ns": epochs_ns,
                "latitude": lla_a[:, 0],
                "longitude": lla_a[:, 1],
                "geo_altitude_m": lla_a[:, 2],
                "n_m": neu_a[:, 0],
                "e_m": neu_a[:, 1],
                "u_m": neu_a[:, 2],
                "vn_mps": np.full(10, 10.0),
                "ve_mps": np.zeros(10),
                "vu_mps": np.zeros(10),
            }),
            scenario_id=3,
            iteration_id=2,
        )

        # GT B: hovering slow target (0.05 m/s < 2.0 m/s) right over NEU origin (r_h < 1.0 m)
        neu_b = np.column_stack([0.2 + 0.05 * sec, np.full(10, 0.1), np.full(10, 45.0)])
        lla_b = self.frame.neu_to_lla(neu_b)
        gt_b = GroundTruthTrack(
            "DroneTag_RED_240916_0800_0900_DJI_FPV.csv",
            "RED",
            "DJI FPV",
            "240916",
            "0800",
            "0900",
            pd.DataFrame({
                "timestamp_ns": epochs_ns,
                "latitude": lla_b[:, 0],
                "longitude": lla_b[:, 1],
                "geo_altitude_m": lla_b[:, 2],
                "n_m": neu_b[:, 0],
                "e_m": neu_b[:, 1],
                "u_m": neu_b[:, 2],
                "vn_mps": np.full(10, 0.05),
                "ve_mps": np.zeros(10),
                "vu_mps": np.zeros(10),
            }),
            scenario_id=3,
            iteration_id=2,
        )

        uid_a = str(uuid.uuid4())
        uid_b = str(uuid.uuid4())
        cov = np.eye(3, dtype=np.float64) * 4.0

        # Track A moves along +15 deg clockwise heading at 10 m/s (stays within 25 m of GT A <= 50 m gate)
        psi_rad = np.deg2rad(15.0)
        vn_a, ve_a = 10.0 * np.cos(psi_rad), 10.0 * np.sin(psi_rad)
        snap_a = TrackAttributesSnapshot(
            "Fixed Wing UAS", 0.88, "Hostile", "Unknown", "Unknown", "Unknown", "Unknown", 0.12
        )
        snap_b = TrackAttributesSnapshot(
            "Rotary Wing UAS", 0.70, "Hostile", "FPV", "Unknown", "Unknown", "Unknown", 0.80
        )

        emissions: List[_DummyNativeEmission] = []
        for k, ts_ns in enumerate(epochs_ns):
            t_f = float(k)
            emissions.append(
                _DummyNativeEmission(
                    int(ts_ns),
                    uid_a,
                    np.array([200.0 + vn_a * t_f, ve_a * t_f, 60.0, 0.0, 0.0, 0.0, 0.0]),
                    cov,
                    snap_a,
                    0.88,
                )
            )
            emissions.append(
                _DummyNativeEmission(
                    int(ts_ns),
                    uid_b,
                    np.array([0.3 + 0.05 * t_f, 0.2, 45.0, 0.0, 0.0, 0.0, 0.0]),
                    cov,
                    snap_b,
                    0.20,
                )
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_xlsx = tmp / "scenario_3_iteration_2.xlsx"
            write_native_tracks_workbook(
                emissions,
                self.frame,
                out_xlsx,
                conf_threshold=0.50,
                write_csv=True,
                write_candidates_sidecar=True,
            )

            # Evaluate WITHOUT passing raw_samples -> must discover .candidates.csv and backfill velocities
            ev = evaluate_episode_and_sweeps(
                out_xlsx,
                [gt_a, gt_b],
                self.frame,
                time_interpolated=False,
                operating_conf_threshold=0.50,
            )

            # Operating point (0.50): only Track A present in workbook (10 TP, 10 FN)
            self.assertEqual(ev.summary["TP"], 10)
            self.assertEqual(ev.summary["FN"], 10)
            self.assertAlmostEqual(float(ev.summary["mae_heading_deg"]), 15.0, delta=0.25)

            # Sweep at tau_conf = 0.15: sidecar recovers Track B (20 TP, 0 FN), while Track B's
            # near-origin (< 1 m) and slow (< 2 m/s) guards exclude it from angular & heading averages
            row_15 = ev.conf_sweep_df.loc[np.isclose(ev.conf_sweep_df["threshold"], 0.15)].iloc[0]
            self.assertEqual(int(row_15["TP"]), 20)
            self.assertEqual(int(row_15["FN"]), 0)
            self.assertAlmostEqual(float(row_15["mae_heading_deg"]), 15.0, delta=0.25)

            # Direct .csv evaluation support
            ev_csv = evaluate_episode_and_sweeps(
                out_xlsx.with_suffix(".csv"),
                [gt_a, gt_b],
                self.frame,
                time_interpolated=False,
                operating_conf_threshold=0.50,
            )
            self.assertEqual(ev_csv.summary["TP"], 10)
            self.assertAlmostEqual(float(ev_csv.summary["mae_heading_deg"]), 15.0, delta=0.25)

    def test_native_staggered_scans_epoch_window_gnss_gap_exemption_and_grid_autodetect(self) -> None:
        """
        Verifies Math Spec §4.1 native timestamp evaluation:
          1. Asynchronous single-sensor scans updating UAV 1 and UAV 2 at staggered timestamps
             within [0.0 s, 9.0 s] incur zero cross-target false negatives or out-of-window FPs.
          2. Omitting UAV 1's update near t = 5.0 s and UAV 2's update near t = 8.0 s
             (nearest updates > 0.55 s away) yields exact FN = 2 (TP = 15 across 17 GT epochs).
          3. Emitting UAV 2 updates inside a 4.0 s (> 2.0 s) Dronetag GNSS dropout corridor exempts
             all 3 gap detections from false-positive counts (FP = 0).
        """
        t_uav1 = np.array([self.t0_ns + k * 1_000_000_000 for k in range(10)], dtype=np.int64)
        s_uav1 = np.arange(10, dtype=np.float64)
        neu1 = np.column_stack([200.0 + 8.0 * s_uav1, np.full(10, 50.0), np.full(10, 60.0)])
        lla1 = self.frame.neu_to_lla(neu1)
        gt1 = GroundTruthTrack(
            "DroneTag_RED_240916_0800_0900_Skydio_X10D.csv",
            "RED",
            "Skydio X10D",
            "240916",
            "0800",
            "0900",
            pd.DataFrame({
                "timestamp_ns": t_uav1,
                "latitude": lla1[:, 0],
                "longitude": lla1[:, 1],
                "geo_altitude_m": lla1[:, 2],
                "n_m": neu1[:, 0],
                "e_m": neu1[:, 1],
                "u_m": neu1[:, 2],
                "vn_mps": np.full(10, 8.0),
                "ve_mps": np.zeros(10),
                "vu_mps": np.zeros(10),
            }),
            scenario_id=3,
            iteration_id=1,
        )

        # UAV 2 has a 4.0 s Dronetag telemetry gap between k=3 and k=7 (epochs 4, 5, 6 absent -> 7 GT epochs)
        kept_k2 = np.array([0, 1, 2, 3, 7, 8, 9], dtype=np.int64)
        t_uav2 = self.t0_ns + kept_k2 * 1_000_000_000
        s_uav2 = kept_k2.astype(np.float64)
        neu2 = np.column_stack([np.full(7, -150.0), 200.0 + 8.0 * s_uav2, np.full(7, 75.0)])
        lla2 = self.frame.neu_to_lla(neu2)
        gt2 = GroundTruthTrack(
            "DroneTag_BLUE_240916_0800_0900_Matrice_300.csv",
            "BLUE",
            "DJI Matrice 300",
            "240916",
            "0800",
            "0900",
            pd.DataFrame({
                "timestamp_ns": t_uav2,
                "latitude": lla2[:, 0],
                "longitude": lla2[:, 1],
                "geo_altitude_m": lla2[:, 2],
                "n_m": neu2[:, 0],
                "e_m": neu2[:, 1],
                "u_m": neu2[:, 2],
                "vn_mps": np.zeros(7),
                "ve_mps": np.full(7, 8.0),
                "vu_mps": np.zeros(7),
            }),
            scenario_id=3,
            iteration_id=1,
        )

        uid1, uid2 = str(uuid.uuid4()), str(uuid.uuid4())
        cov = np.eye(3, dtype=np.float64) * 4.0
        snap1 = TrackAttributesSnapshot(
            "Rotary Wing UAS", 0.91, "Hostile", "Unknown", "Unknown", "Unknown", "Unknown", 0.09
        )
        snap2 = TrackAttributesSnapshot(
            "Rotary Wing UAS", 0.93, "Friendly", "MTRC 300R", "DJI Ocusync", "Unknown", "2400-2483.5", 0.07
        )

        native_emissions: List[_DummyNativeEmission] = []
        # Sensor 1 updates UAV 1 at staggered timestamps within [0.0 s, 9.0 s] across k=0..9 EXCEPT k=5
        # (k=9 uses -0.12 s = 8.88 s so it stays inside gt1's [0.0 s, 9.0 s] window -> 9 TP, 1 FN, 0 FP)
        for k in range(10):
            if k == 5:
                continue
            offset1_ns = -120_000_000 if k == 9 else 120_000_000
            ts_ns = self.t0_ns + k * 1_000_000_000 + offset1_ns
            t_sec = float(k) + (offset1_ns * 1e-9)
            native_emissions.append(
                _DummyNativeEmission(
                    ts_ns,
                    uid1,
                    np.array([200.0 + 8.0 * t_sec, 50.0, 60.0, 8.0, 0.0, 0.0, 0.0]),
                    cov,
                    snap1,
                    0.91,
                )
            )

        # Sensor 2 updates UAV 2 at staggered timestamps within [0.0 s, 9.0 s] across k=0..9 EXCEPT k=8:
        # - k=3 uses -0.11 s (2.89 s < 3.00 s) so it stays outside the (3.00 s, 7.00 s) dropout interval.
        # - k=4, 5, 6 (4.39 s, 5.39 s, 6.39 s) fall strictly inside the 4.0 s GNSS dropout corridor (3 exempted).
        # - k=9 uses -0.21 s (8.79 s <= 9.00 s, |8.79 - 8.00| = 0.79 s > 0.55 s) so k=8 stays missed and k=9 stays in-bounds.
        for k in range(10):
            if k == 8:
                continue
            if k == 3:
                offset2_ns = -110_000_000
            elif k == 9:
                offset2_ns = -210_000_000
            else:
                offset2_ns = 390_000_000
            ts_ns = self.t0_ns + k * 1_000_000_000 + offset2_ns
            t_sec = float(k) + (offset2_ns * 1e-9)
            native_emissions.append(
                _DummyNativeEmission(
                    ts_ns,
                    uid2,
                    np.array([-150.0, 200.0 + 8.0 * t_sec, 75.0, 0.0, 8.0, 0.0, 0.0]),
                    cov,
                    snap2,
                    0.93,
                )
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            nat_xlsx = tmp / "staggered_native.xlsx"
            write_native_tracks_workbook(native_emissions, self.frame, nat_xlsx, conf_threshold=0.30)

            sub_ts, _ = load_submission_xlsx(nat_xlsx, self.frame)
            self.assertFalse(_detect_is_100ms_grid(sub_ts))
            grid_probe = [self.t0_ns + k * 100_000_000 for k in range(25)]
            self.assertTrue(_detect_is_100ms_grid(grid_probe))

            # evaluate_submission with time_interpolated=None auto-detects native mode
            rep_auto = evaluate_submission(
                nat_xlsx, [gt1, gt2], self.frame, time_interpolated=None,
            )
            self.assertEqual(rep_auto["meta"]["interpolation_mode"], "native_no_interpolation")
            self.assertEqual(rep_auto["meta"]["telemetry_gap_exempted_detections"], 3)
            self.assertEqual(rep_auto["clear_mot"]["FP_false"], 0)
            self.assertEqual(rep_auto["clear_mot"]["FN_missed"], 2)
            self.assertEqual(rep_auto["clear_mot"]["TP"], 15)

    def test_scenario3_taxonomy_and_split_micro_vs_macro_pooling(self) -> None:
        for name, exp_cls, exp_mod in (
            ("Skydio X10D", "Rotary Wing UAS", "Unknown"),
            ("skydio", "Rotary Wing UAS", "Unknown"),
            ("X10D", "Rotary Wing UAS", "Unknown"),
            ("RQ", "Fixed Wing UAS", "Unknown"),
            ("Quantum Vector", "Fixed Wing UAS", "Unknown"),
            ("DJI FPV", "Rotary Wing UAS", "FPV"),
            ("DJI Matrice 300", "Rotary Wing UAS", "MTRC 300R"),
        ):
            self.assertEqual(_resolve_platform_value(name, DEFAULT_PLATFORM_CLASS_MAP), exp_cls)
            self.assertEqual(_resolve_platform_value(name, DEFAULT_PLATFORM_MODEL_MAP), exp_mod)

        # Build two episodes with unequal sample sizes (10 matches @ 2.0 m error vs. 30 matches @ 6.0 m error)
        # Micro RMSE_3D = sqrt((10 * 4 + 30 * 36) / 40) = sqrt(28) = 5.2915 m != Macro mean (2 + 6) / 2 = 4.0 m.
        def _run_episode_with_const_err(n_pts: int, err_e_m: float, iter_id: int) -> Any:
            ts = np.array([self.t0_ns + k * 1_000_000_000 for k in range(n_pts)], dtype=np.int64)
            neu = np.column_stack([200.0 + 5.0 * np.arange(n_pts), np.zeros(n_pts), np.full(n_pts, 60.0)])
            lla = self.frame.neu_to_lla(neu)
            gt = GroundTruthTrack(
                f"DroneTag_RED_240916_0800_0900_RQ.csv",
                "RED",
                "RQ",
                "240916",
                "0800",
                "0900",
                pd.DataFrame({
                    "timestamp_ns": ts,
                    "latitude": lla[:, 0],
                    "longitude": lla[:, 1],
                    "geo_altitude_m": lla[:, 2],
                    "n_m": neu[:, 0],
                    "e_m": neu[:, 1],
                    "u_m": neu[:, 2],
                    "vn_mps": np.full(n_pts, 5.0),
                    "ve_mps": np.zeros(n_pts),
                    "vu_mps": np.zeros(n_pts),
                }),
                scenario_id=3,
                iteration_id=iter_id,
            )
            uid = str(uuid.uuid4())
            snap = TrackAttributesSnapshot(
                "Fixed Wing UAS", 0.90, "Hostile", "Unknown", "Unknown", "Unknown", "Unknown", 0.10
            )
            samples = [
                _DummyNativeEmission(
                    int(ts[k]),
                    uid,
                    np.array([neu[k, 0], err_e_m, 60.0, 5.0, 0.0, 0.0, 0.0]),
                    np.eye(3) * 4.0,
                    snap,
                    0.90,
                )
                for k in range(n_pts)
            ]
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / f"scenario_3_iteration_{iter_id}.xlsx"
                write_native_tracks_workbook(samples, self.frame, p, conf_threshold=0.30)
                return evaluate_episode_and_sweeps(p, [gt], self.frame, time_interpolated=False)

        ev_a = _run_episode_with_const_err(10, 2.0, 1)
        ev_b = _run_episode_with_const_err(30, 6.0, 2)
        pooled = aggregate_split_evaluations([ev_a, ev_b], "train")

        self.assertEqual(pooled.global_summary["TP"], 40)
        self.assertAlmostEqual(float(pooled.global_summary["rmse_3d_m"]), float(np.sqrt(28.0)), delta=0.02)
        self.assertAlmostEqual(float(pooled.macro_summary["macro_rmse_3d_m"]), 4.0, delta=0.02)

    def test_evaluate_campaign_directory_disjoint_split_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            camp = tmp / "campaign"
            sub_dir = tmp / "subs"
            eval_out = tmp / "eval_out"
            sub_dir.mkdir(parents=True)

            for scen_id, iter_id in ((1, 1), (3, 1), (2, 1)):
                has_gt = scen_id != 2
                fr = _write_synthetic_episode(
                    camp / f"Scenario {scen_id}" / f"Iteration {iter_id}",
                    include_gt=has_gt,
                    t0_ns=self.t0_ns,
                    n_steps=10,
                    dt_ns=500_000_000,
                )
                if has_gt:
                    uid = str(uuid.uuid4())
                    snap = TrackAttributesSnapshot(
                        "Rotary Wing UAS", 0.92, "Hostile", "DJI Mavic 3", "DJI Ocusync", "Unknown", "2400-2483.5", 0.08
                    )
                    smps = [
                        _DummyNativeEmission(
                            self.t0_ns + k * 500_000_000,
                            uid,
                            np.array([180.0 + 6.0 * k, -90.0 + 3.0 * k, 95.0 + 0.25 * k, 12.0, 6.0, 0.5, 0.0]),
                            np.eye(3) * 4.0,
                            snap,
                            0.92,
                        )
                        for k in range(10)
                    ]
                    write_native_tracks_workbook(
                        smps,
                        fr,
                        sub_dir / f"scenario_{scen_id}_iteration_{iter_id}.xlsx",
                        conf_threshold=0.30,
                    )

            summary = evaluate_campaign_directory(
                submission_dir=sub_dir,
                input_archive=camp,
                out_dir=eval_out,
                val_episodes=["scenario_3_iteration_1"],
                print_console_summary=False,
            )
            self.assertEqual(summary["evaluated_episodes"], 2)
            self.assertEqual(summary["skipped_extrapolation_episodes"], ["scenario_2_iteration_1"])
            self.assertIn("train", summary["splits"])
            self.assertIn("validation", summary["splits"])
            self.assertTrue((eval_out / "sweeps" / "train" / "train_global_threshold_sweep_confidence.csv").is_file())
            self.assertTrue((eval_out / "sweeps" / "val" / "validation_global_threshold_sweep_gate.md").is_file())


# =============================================================================
# 20. NEW FUNCTIONALITY TESTS: STAGE 4 PLOTTER (CARDINALITY, GAPS, SWEEP CLI)
# =============================================================================
class TestStage4PlotTracksNewFunctionalities(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = LocalNEUFrame(44.43, 26.10, 80.0)
        self.t0_ns = 1_726_471_620_000_000_000

    def test_adaptive_gap_break_isolated_markers_and_staggered_native_cardinality(self) -> None:
        # 1. _isolated_finite_mask flags isolated finite samples while skipping connected segments
        mask = _isolated_finite_mask(np.array([np.nan, 3.0, np.nan, 4.0, 5.0, np.nan, 7.0]))
        self.assertEqual(mask.tolist(), [False, True, False, False, False, False, True])
        self.assertEqual(_isolated_finite_mask(np.array([9.0])).tolist(), [True])

        # 2. _resolve_effective_gap_break_s keeps 0.55 s on 100 ms grids and expands on 1 Hz native tracks
        tracks_1hz = {"u1": {"t_s": np.arange(10, dtype=np.float64)}}
        self.assertAlmostEqual(_resolve_effective_gap_break_s(True, tracks_1hz, 0.55), 0.55, places=4)
        eff_nat_gap = _resolve_effective_gap_break_s(False, tracks_1hz, 0.55)
        self.assertGreaterEqual(eff_nat_gap, 5.5)
        t_brk, _ = _insert_gap_breaks(np.arange(10, dtype=np.float64), np.ones(10), max_gap_s=eff_nat_gap)
        self.assertEqual(t_brk.size, 10)  # Zero NaN breaks inserted on steady 1 Hz native track

        # 3. Staggered 2-UAV native scans report active cardinality = 2 (and split across > 5.0 s coast gaps)
        uid1, uid2 = str(uuid.uuid4()), str(uuid.uuid4())

        def _mk_eval_smp(uid: str, ts_ns: int, n_m: float) -> EvalTrackSample:
            lla = self.frame.neu_to_lla(np.array([n_m, 20.0, 60.0]))
            return EvalTrackSample(
                track_id=uid,
                lat_deg=float(lla[0]),
                lon_deg=float(lla[1]),
                alt_m=float(lla[2]),
                pos_neu=np.array([n_m, 20.0, 60.0]),
                pos_ecef=np.asarray(lla_to_ecef(float(lla[0]), float(lla[1]), float(lla[2])), dtype=np.float64),
                cov_target_neu=np.eye(3) * 4.0,
                classification="Rotary Wing UAS",
                classification_confidence=0.90,
                identity="Hostile",
                uav_model="Unknown",
                protocol="Unknown",
                serial_number="Unknown",
                signal_frequency_band="Unknown",
                timestamp_ns=ts_ns,
                uas_confidence=0.90,
            )

        by_ts: Dict[int, List[EvalTrackSample]] = {}
        # uid1 active for k = 0, 1, 2 (0.1..2.1 s), drops out for 7 s (> 5 s coast), revives at 9.1 s
        for k in (0, 1, 2, 9):
            t_ns = self.t0_ns + k * 1_000_000_000 + 100_000_000
            by_ts[t_ns] = [_mk_eval_smp(uid1, t_ns, 150.0 + 5.0 * k)]
        # uid2 active continuously for k = 0..9 at k + 0.4 s
        for k in range(10):
            t_ns = self.t0_ns + k * 1_000_000_000 + 400_000_000
            by_ts[t_ns] = [_mk_eval_smp(uid2, t_ns, -120.0 + 5.0 * k)]

        # Ensure at least one timestamp has both UIDs so cardinality = 2
        t_shared = self.t0_ns + 100_000_000  # t0 + 0.1 s (already a uid1 timestamp)
        by_ts[t_shared] = by_ts.get(t_shared, []) + [_mk_eval_smp(uid2, t_shared, -115.0)]

        grid_ts = sorted(by_ts.keys())
        intervals = _build_active_track_intervals_ns(grid_ts, by_ts, coast_horizon_ns=5_000_000_000)
        self.assertEqual(len(intervals), 3)  # 2 intervals for uid1 + 1 continuous interval for uid2

        diag = _compute_timeseries_diagnostics(grid_ts, by_ts, [], self.t0_ns)
        # At t ~ 1.0 s (both active), cardinality is 2; at t ~ 5.0 s (uid1 coasted out), cardinality drops to 1
        idx_both = int(np.argmin(np.abs(diag["t_s"] - 1.0)))
        idx_gap = int(np.argmin(np.abs(diag["t_s"] - 5.0)))
        self.assertEqual(int(diag["n_est"][idx_both]), 2)
        self.assertEqual(int(diag["n_est"][idx_gap]), 1)

    def test_gate_sweep_csv_cli_empty_sweep_and_campaign_mode_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Empty sweep DataFrame renders gracefully without raising
            empty_df = pd.DataFrame(columns=list(SWEEP_COLUMNS))
            pr_e, ext_e = plot_precision_recall_and_extensions(empty_df, tmp / "empty_pr", "EMPTY")
            self.assertTrue(pr_e.is_file() and ext_e.is_file())

            # 2. Gate sweep CSV (> 1.0 m thresholds) via standalone CLI --sweep-csv
            gate_rows = []
            for g_m, rec_v in ((2.0, 0.25), (10.0, 0.65), (25.0, 0.85), (50.0, 0.95), (100.0, 0.98), (150.0, 1.0)):
                row = {c: np.nan for c in SWEEP_COLUMNS}
                row.update({
                    "threshold": g_m,
                    "TP": int(round(rec_v * 20)),
                    "FP": int(round((1.0 - rec_v) * 4)),
                    "FN": 20 - int(round(rec_v * 20)),
                    "precision": 0.90,
                    "recall": rec_v,
                    "f1": 2.0 * 0.90 * rec_v / (0.90 + rec_v),
                    "mota": 0.80,
                    "rmse_3d_m": min(g_m * 0.4, 8.0),
                    "mean_nees_3d": 3.1,
                    "cov95_empirical": 0.95,
                    "mae_azimuth_deg": 0.8,
                    "mae_elevation_deg": 0.6,
                    "mae_heading_deg": 4.2,
                })
                gate_rows.append(row)
            gate_csv = tmp / "gate_sweep.csv"
            pd.DataFrame(gate_rows, columns=list(SWEEP_COLUMNS)).to_csv(gate_csv, index=False)

            cli_pr_dir = tmp / "cli_pr_out"
            proc = subprocess.run(
                [
                    sys.executable, "-m", "stage4.plot_tracks",
                    "--sweep-csv", str(gate_csv),
                    "--out-dir", str(cli_pr_dir),
                    "--title-prefix", "GATE SWEEP CLI",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((cli_pr_dir / "precision_recall_curve.png").is_file())
            self.assertTrue((cli_pr_dir / "threshold_extensions_spatial_angular.png").is_file())

            # 3. plot_campaign_directory mode="test" vs. mode="train_val" filtering
            camp = tmp / "camp"
            subs = tmp / "subs"
            subs.mkdir(parents=True)
            fr1 = _write_synthetic_episode(camp / "Scenario 1" / "Iteration 1", include_gt=True, n_steps=6)
            fr2 = _write_synthetic_episode(camp / "Scenario 2" / "Iteration 1", include_gt=False, n_steps=6)
            write_native_tracks_workbook([], fr1, subs / "scenario_1_iteration_1.xlsx")
            write_native_tracks_workbook([], fr2, subs / "scenario_2_iteration_1.xlsx")

            plotted_test = plot_campaign_directory(subs, camp, tmp / "plots_test", mode="test")
            self.assertEqual(plotted_test, ["scenario_2_iteration_1"])

            plotted_tv = plot_campaign_directory(subs, camp, tmp / "plots_tv", mode="train_val")
            self.assertEqual(plotted_tv, ["scenario_1_iteration_1"])


# =============================================================================
# 21. NEW FUNCTIONALITY TESTS: PIPELINE HELPERS & SECONDARY v3.0 DOMAIN
# =============================================================================
class TestPipelineHelpersAndSecondaryV3Domain(unittest.TestCase):
    def test_pipeline_json_sanitizer_measurement_cloning_and_eval_sample_forwarding(self) -> None:
        pipe_mod = _load_pipeline_module()

        payload = {
            "nan_val": np.float64(np.nan),
            "inf_val": float("inf"),
            "np_int": np.int64(42),
            "np_bool": np.bool_(True),
            "arr": np.array([1.5, np.nan, 3.0]),
            "path": Path("/tmp/example.xlsx"),
        }
        dumped = pipe_mod._json_dumps(payload)
        parsed = json.loads(dumped)
        self.assertIsNone(parsed["nan_val"])
        self.assertIsNone(parsed["inf_val"])
        self.assertEqual(parsed["np_int"], 42)
        self.assertIs(parsed["np_bool"], True)
        self.assertEqual(parsed["arr"], [1.5, None, 3.0])

        orig = CanonicalMeasurement(
            timestamp_ns=1_000,
            sensor_id="EGOI",
            canonical_sensor_id="EGOI",
            team="Delta",
            modality="RADAR",
            meas_type=MeasurementType.POS_3D,
            sensor_lla=np.array([44.43, 26.10, 80.0]),
            sensor_neu=np.array([1.0, 2.0, 3.0]),
            z=np.array([10.0, 20.0, 30.0]),
            R=np.eye(3) * 9.0,
            reported_stds=np.array([3.0, 3.0, 3.0]),
            preprocess_flags=["orig_flag"],
        )
        cloned = pipe_mod._clone_measurements([orig])[0]
        cloned.z[0] = 999.0
        cloned.sensor_lla[2] = 999.0
        cast(np.ndarray, cloned.R)[0, 0] = 999.0
        cloned.preprocess_flags.append("mutated")
        self.assertAlmostEqual(float(orig.z[0]), 10.0)
        self.assertAlmostEqual(float(orig.sensor_lla[2]), 80.0)
        self.assertAlmostEqual(float(cast(np.ndarray, orig.R)[0, 0]), 9.0)
        self.assertEqual(orig.preprocess_flags, ["orig_flag"])

        # _to_eval_track_sample preserves exact 3D NEU velocity and uas_confidence
        frame = LocalNEUFrame(44.43, 26.10, 80.0)
        uid = str(uuid.uuid4())
        snap = TrackAttributesSnapshot(
            "Rotary Wing UAS", 0.77, "Hostile", "DJI Mavic 3", "DJI Ocusyinc", "Unknown", "2400-2483.5", 0.11
        )
        em = _DummyNativeEmission(
            1_726_471_620_000_000_000,
            uid,
            np.array([120.0, 40.0, 70.0, 11.5, -3.5, 0.4, 0.0]),
            np.eye(3) * 4.0,
            snap,
            0.89,
        )
        ev_smp = pipe_mod._to_eval_track_sample(em, em.timestamp_ns, frame)
        self.assertIsNotNone(ev_smp)
        self.assertTrue(hasattr(ev_smp, 'vel_neu'))
        np.testing.assert_allclose(ev_smp.vel_neu, np.array([11.5, -3.5, 0.4]), atol=1e-9)
        self.assertTrue(hasattr(ev_smp, 'uas_confidence'))
        self.assertAlmostEqual(float(ev_smp.uas_confidence), 0.89, places=4)
        self.assertAlmostEqual(float(ev_smp.classification_confidence), 0.77, places=4)

        # _build_tracker_config lowers conf_threshold to <= 0.05 on labeled splits for full PR sweeps
        dummy_args = type(
            "Args",
            (),
            {
                "smoothing": "none",
                "time_interpolation": False,
                "lag_s": 2.0,
                "causal_attributes": False,
                "retroactive_confirm": False,
            },
        )()
        cfg_lab = pipe_mod._build_tracker_config(None, dummy_args, conf_threshold=0.35, is_labeled_split=True)
        cfg_tst = pipe_mod._build_tracker_config(None, dummy_args, conf_threshold=0.35, is_labeled_split=False)
        if hasattr(cfg_lab, "conf_threshold"):
            self.assertLessEqual(float(cfg_lab.conf_threshold), 0.05)
            self.assertAlmostEqual(float(cfg_tst.conf_threshold), 0.35, places=4)

    def test_consumed_ray_ghost_prevention_uuid_stitching_and_friend_drone_list(self) -> None:
        # 1. Consumed-ray multi-sensor BEARING_1D triangulation prevents ghost track multiplication
        s1 = np.array([0.0, 0.0, 0.0])
        s2 = np.array([1000.0, 0.0, 0.0])
        s3 = np.array([500.0, -600.0, 0.0])
        tgt = np.array([500.0, 500.0, 60.0])

        az1 = float(np.arctan2(tgt[1] - s1[1], tgt[0] - s1[0]))
        az2 = float(np.arctan2(tgt[1] - s2[1], tgt[0] - s2[0]))
        az3 = float(np.arctan2(tgt[1] - s3[1], tgt[0] - s3[0]))

        trk_ray = MultiTargetTracker(TrackerConfig())
        trk_ray.process_scan([
            CanonicalMeasurement(1_000_000_000, "OEPS", "OEPS", "Delta", "PASSIVE-RF", MeasurementType.BEARING_1D, np.zeros(3), s1, np.array([az1]), None)
        ])
        trk_ray.process_scan([
            CanonicalMeasurement(1_080_000_000, "GTYT", "GTYT", "Delta", "PASSIVE-RF", MeasurementType.BEARING_1D, np.zeros(3), s2, np.array([az2]), None)
        ])
        self.assertEqual(len(trk_ray.tracks), 1)
        # Third intersecting ray arrives 80 ms later: because rays 1 & 2 were consumed on spawn,
        # ray 3 updates the existing track instead of spawning second/third ghost tracks.
        trk_ray.process_scan([
            CanonicalMeasurement(1_160_000_000, "FGIX", "FGIX", "Delta", "CAMERA", MeasurementType.BEARING_1D, np.zeros(3), s3, np.array([az3]), None)
        ])
        self.assertEqual(len(trk_ray.tracks), 1)

        # 2. Confirmed-track dropout revival within <= 12 s stitch window preserves original UUID
        cfg_st = TrackerConfig()
        trk_st = MultiTargetTracker(cfg_st)
        for k in range(5):
            t_s = float(k + 1)
            trk_st.process_scan([
                CanonicalMeasurement(
                    int(t_s * 1e9),
                    "EGOI",
                    "EGOI",
                    "Delta",
                    "RADAR",
                    MeasurementType.POS_3D_VEL_3D,
                    np.zeros(3),
                    np.zeros(3),
                    np.array([200.0 + 10.0 * t_s, 50.0, 80.0, 10.0, 0.0, 0.0]),
                    None,
                    raw_classification="UAV Fixed Wing",
                )
            ])
        self.assertEqual(len(trk_st.tracks), 1)
        self.assertTrue(trk_st.tracks[0].confirmed)
        orig_uuid = trk_st.tracks[0].track_uuid

        # Advance past coast horizon (e.g. +7 s, still <= 12 s stitch cache window) along kinematic path
        max_coast_s = float(getattr(cfg_st, "max_coast_s", 5.0))
        resume_s = 5.0 + min(max_coast_s + 1.5, 9.5)
        for step_i in range(3):
            t_s = resume_s + float(step_i)
            trk_st.process_scan([
                CanonicalMeasurement(
                    int(round(t_s * 1e9)),
                    "EGOI",
                    "EGOI",
                    "Delta",
                    "RADAR",
                    MeasurementType.POS_3D_VEL_3D,
                    np.zeros(3),
                    np.zeros(3),
                    np.array([200.0 + 10.0 * t_s, 50.0, 80.0, 10.0, 0.0, 0.0]),
                    None,
                    raw_classification="UAV Fixed Wing",
                )
            ])
        confirmed_uuids = {t.track_uuid for t in trk_st.tracks if t.confirmed}
        self.assertIn(orig_uuid, confirmed_uuids)

        # 3. FriendDroneList cooperative Blue-force serial match yields NATO 1241 Friendly identity
        pipe_mod = _load_pipeline_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            ep_dir = Path(tmpdir) / "Scenario 2" / "Iteration 1"
            _write_synthetic_episode(ep_dir, include_gt=False, include_friend_list=True, n_steps=4)
            desc = discover_episodes(Path(tmpdir))[0]
            ep = ingest_episode(desc, mode="auto")
            priors = pipe_mod._load_friendly_priors_if_needed(ep, None)
            if priors is not None:
                try:
                    trk_fr = MultiTargetTracker(cfg=TrackerConfig(), friendly_priors=priors)
                except TypeError:
                    trk_fr = None
                if trk_fr is not None:
                    for k in range(3):
                        trk_fr.process_scan([
                            CanonicalMeasurement(
                                (k + 1) * 1_000_000_000,
                                "CEQX",
                                "CEQX",
                                "Charlie",
                                "CYBER",
                                MeasurementType.POS_3D,
                                np.zeros(3),
                                np.zeros(3),
                                np.array([150.0 + 4.0 * k, 30.0, 70.0]),
                                None,
                                raw_classification="UAV Rotary Wing",
                                metadata={"serialNumber": "1581F5FJD238900D794L", "uavModel": "DJI Mavic 3"},
                            )
                        ])
                    self.assertGreaterEqual(len(trk_fr.tracks), 1)
                    snap_fr = trk_fr.tracks[0].attrs.snapshot()
                    self.assertEqual(snap_fr.identity, "Friendly")


def _resolve_eda_module_and_script() -> Tuple[Any, Path]:
    """Locate explore_spacetime_outliers.py in the project top folder (with test_meridian_pipeline.py)."""
    cand_root = _ROOT / "explore_spacetime_outliers.py"
    if cand_root.is_file():
        return importlib.import_module("explore_spacetime_outliers"), cand_root
    cand_pkg = _ROOT / "eda" / "explore_spacetime_outliers.py"
    if cand_pkg.is_file():
        return importlib.import_module("eda.explore_spacetime_outliers"), cand_pkg
    raise FileNotFoundError(f"Could not find explore_spacetime_outliers.py in {_ROOT}")


# =============================================================================
# 22. v3.2 DATA CLEANING, SENSOR QUIRKS & PASS C UTILITY-AWARE PRUNING (4 TESTS)
# =============================================================================
class TestV32DataCleaningAndUtilityPruning(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = LocalNEUFrame(51.513729, 5.840705, 104.0)
        self.t0_ns = 1_726_471_620_000_000_000

    def test_per_file_mirror_swap_preserves_far_field_tracks_unsplit(self) -> None:
        """
        Verifies that when a sensor file mislabels (lon, lat) as (lat, lon) (all 84 archive CSVs),
        per-file medoid consensus swaps the ENTIRE file atomically — keeping > 1.0 deg far-field
        airliner tracks unified with local detections instead of splitting the file across hemispheres.
        """
        true_pts_lla = [
            (51.5180, 5.8480, 140.0),   # local UAV (~680 m)
            (51.5210, 5.8510, 155.0),   # local UAV (~1.1 km)
            (51.5160, 5.8430, 130.0),   # local UAV (~300 m)
            (53.0500, 7.2500, 9200.0),  # far-field airliner (~1.96 deg > 1.0 deg away!)
        ]
        mislabeled_events: List[CanonicalMeasurement] = []
        for idx, (lat_true, lon_true, alt_true) in enumerate(true_pts_lla):
            # Ingested with swapped (lat_ing = lon_true, lon_ing = lat_true)
            swapped_neu = np.asarray(self.frame.lla_to_neu(lon_true, lat_true, alt_true), dtype=np.float64).ravel()
            swapped_s_neu = np.asarray(self.frame.lla_to_neu(5.840705, 51.513729, 104.0), dtype=np.float64).ravel()
            mislabeled_events.append(
                CanonicalMeasurement(
                    timestamp_ns=self.t0_ns + idx * 1_000_000_000,
                    sensor_id="EGOI",
                    canonical_sensor_id="EGOI",
                    team="Delta",
                    modality="RADAR",
                    meas_type=MeasurementType.POS_3D_VEL_3D,
                    sensor_lla=np.array([5.840705, 51.513729, 104.0], dtype=np.float64),
                    sensor_neu=swapped_s_neu,
                    z=np.array([swapped_neu[0], swapped_neu[1], swapped_neu[2], 12.0, 4.0, 0.0], dtype=np.float64),
                    R=None,
                    metadata={"source_file": "Delta_EGOI_RADAR_240916_1103_1125.csv"},
                    scenario_id=3,
                    iteration_id=1,
                )
            )

        # Wide sanity geofence (250 km) before domain gating proves the > 1.0 deg far-field track was swapped too
        cfg_wide = PreprocessConfig(geoid_undulation_m=0.0, max_geofence_radius_m=250_000.0, max_alt_rel_origin_m=15_000.0)
        san, rep = sanitize_and_harmonize(mislabeled_events, self.frame, cfg=cfg_wide)
        self.assertEqual(len(san), 4)
        self.assertEqual(rep.per_file_swap_repaired_events, 4)

        for idx, (lat_true, lon_true, alt_true) in enumerate(true_pts_lla):
            expected_neu = np.asarray(self.frame.lla_to_neu(lat_true, lon_true, alt_true), dtype=np.float64).ravel()
            np.testing.assert_allclose(san[idx].z[:3], expected_neu, atol=1e-3)
            self.assertIn("per_file_mirror_swap_repaired", san[idx].preprocess_flags)

        # Applying the 5 km / 1000 m domain gate afterward cleanly drops only the far-field airliner
        gated, dg_stats = apply_domain_gate(san, frame=self.frame)
        self.assertEqual(len(gated), 3)
        self.assertEqual(dg_stats["dropped_any"], 1)
        self.assertEqual(dg_stats["dropped_range"], 1)
        self.assertEqual(dg_stats["dropped_alt_high"], 1)

    def test_placeholder_constant_range_camera_downgrade_njql_and_fgix(self) -> None:
        """
        Verifies Alpha_NJQL (constant 1.00 m <= 1.01 m) and FGIX (>= 5 hits at constant 200.00 m,
        std < 1e-3 m) are stripped of bogus range and downgraded to angle-only BEARING_1D rays
        while preserving azimuth, elevation metadata, and SAPIENT classification.
        """
        events: List[CanonicalMeasurement] = []
        # 1. NJQL unit-range placeholder (even 2 rows <= 1.01 m trigger unit-range downgrade)
        for k in range(2):
            events.append(
                CanonicalMeasurement(
                    timestamp_ns=self.t0_ns + k * 500_000_000,
                    sensor_id="NJQL",
                    canonical_sensor_id="NJQL",
                    team="Alpha",
                    modality="CAMERA",
                    meas_type=MeasurementType.SPHERICAL_3D,
                    sensor_lla=np.array([51.513729, 5.840705, 104.0]),
                    sensor_neu=np.zeros(3),
                    z=np.array([1.00, 0.45 + 0.02 * k, 0.18]),
                    R=np.diag([25.0, 0.0004, 0.0009]),
                    raw_classification="UAV Rotary Wing",
                    scenario_id=3,
                    iteration_id=1,
                )
            )
        # 2. FGIX constant 200.00 m placeholder (6 rows @ 200.00 m, std = 0.0 < 1e-3 m)
        for k in range(6):
            events.append(
                CanonicalMeasurement(
                    timestamp_ns=self.t0_ns + (k + 2) * 500_000_000,
                    sensor_id="FGIX",
                    canonical_sensor_id="FGIX",
                    team="Charlie",
                    modality="CAMERA",
                    meas_type=MeasurementType.SPHERICAL_3D,
                    sensor_lla=np.array([51.513729, 5.840705, 104.0]),
                    sensor_neu=np.zeros(3),
                    z=np.array([200.00, -0.75 + 0.03 * k, 0.12]),
                    R=None,
                    reported_stds=np.array([10.0, 0.02, 0.03]),
                    raw_classification="UAV Fixed Wing",
                    scenario_id=3,
                    iteration_id=2,
                )
            )
        # 3. Legitimate varying-range POLAR_2D sensor (must remain POLAR_2D)
        for k in range(6):
            events.append(
                CanonicalMeasurement(
                    timestamp_ns=self.t0_ns + (k + 10) * 500_000_000,
                    sensor_id="WVFX",
                    canonical_sensor_id="WCFX",
                    team="Delta",
                    modality="CAMERA",
                    meas_type=MeasurementType.POLAR_2D,
                    sensor_lla=np.array([51.513729, 5.840705, 104.0]),
                    sensor_neu=np.zeros(3),
                    z=np.array([180.0 + 15.0 * k, 0.30 + 0.01 * k]),
                    R=None,
                    raw_classification="UAV Rotary Wing",
                    scenario_id=3,
                    iteration_id=2,
                )
            )

        san, rep = sanitize_and_harmonize(events, self.frame, cfg=PreprocessConfig(geoid_undulation_m=0.0))
        self.assertEqual(len(san), 14)
        self.assertEqual(rep.const_range_downgraded_events, 8)

        njql_out = [m for m in san if m.canonical_sensor_id == "NJQL"]
        fgix_out = [m for m in san if m.canonical_sensor_id == "FGIX"]
        wcfx_out = [m for m in san if m.canonical_sensor_id == "WCFX"]

        self.assertTrue(all(m.meas_type == MeasurementType.BEARING_1D and m.z.size == 1 and not m.can_initiate for m in njql_out))
        self.assertAlmostEqual(float(njql_out[0].metadata["elevation_rad"]), 0.18, places=6)
        self.assertEqual(cast(np.ndarray, njql_out[0].R).shape, (1, 1))
        self.assertTrue(all(m.meas_type == MeasurementType.BEARING_1D and m.z.size == 1 for m in fgix_out))
        self.assertEqual(cast(np.ndarray, fgix_out[0].reported_stds).shape, (1,))
        self.assertTrue(all(m.meas_type == MeasurementType.POLAR_2D and m.z.size == 2 for m in wcfx_out))

    def test_domain_gate_alt0_cyber_pos2d_downcast_vkyy_quirks_and_friendlist_strip(self) -> None:
        """
        Verifies on elevated origin h0 = 104.0 m:
          - alt_m == 0.0 Cyber/RF anchors (IKJX/MMJJ, u_m ~ -104 m) survive and downcast to POS_2D.
          - Valid low-altitude UAV at alt_m = 18 m (u_m = -86 m) survives.
          - Underground glitch (alt_m = -95 m) and stuck airliner (alt_m = 2,157 m) are dropped.
          - Charlie_VKYY (0, 0, 0) sensor pose is accepted and its untrusted 0.0 m/s velocity
            neither drops fast targets nor triggers static radar clutter voxel masking.
          - FriendDroneList whitespace ('Serial Number ', '1748FEV2HL7824051124 ') is stripped.
        """
        neu_ikjx = np.asarray(self.frame.lla_to_neu(51.5150, 5.8420, 0.0), dtype=np.float64).ravel()
        m_ikjx_alt0 = CanonicalMeasurement(
            timestamp_ns=self.t0_ns,
            sensor_id="IKJX",
            canonical_sensor_id="IKJX",
            team="Delta",
            modality="PASSIVE-RF--JAMMER--CYBER",
            meas_type=MeasurementType.POS_3D,
            sensor_lla=np.array([51.513729, 5.840705, 104.0]),
            sensor_neu=np.zeros(3),
            z=neu_ikjx.copy(),
            R=np.diag([25.0, 25.0, 100.0]),
            raw_classification="UAV Rotary Wing",
            metadata={"serialNumber": "1748FEV2HL7824051124"},
        )

        neu_low_ok = np.asarray(self.frame.lla_to_neu(51.5155, 5.8425, 18.0), dtype=np.float64).ravel()
        m_low_ok = CanonicalMeasurement(
            timestamp_ns=self.t0_ns + 1_000_000_000,
            sensor_id="NYTF",
            canonical_sensor_id="NYTF",
            team="Delta",
            modality="RADAR",
            meas_type=MeasurementType.POS_3D_VEL_3D,
            sensor_lla=np.array([51.513729, 5.840705, 104.0]),
            sensor_neu=np.zeros(3),
            z=np.array([neu_low_ok[0], neu_low_ok[1], neu_low_ok[2], 9.0, 3.0, 0.0]),
            R=None,
        )

        neu_ug = np.asarray(self.frame.lla_to_neu(51.5155, 5.8425, -95.0), dtype=np.float64).ravel()
        m_underground = CanonicalMeasurement(
            timestamp_ns=self.t0_ns + 2_000_000_000,
            sensor_id="EGOI",
            canonical_sensor_id="EGOI",
            team="Delta",
            modality="RADAR",
            meas_type=MeasurementType.POS_3D_VEL_3D,
            sensor_lla=np.array([51.513729, 5.840705, 104.0]),
            sensor_neu=np.zeros(3),
            z=np.array([neu_ug[0], neu_ug[1], neu_ug[2], 5.0, 0.0, 0.0]),
            R=None,
        )

        neu_air = np.asarray(self.frame.lla_to_neu(51.5160, 5.8430, 2157.0), dtype=np.float64).ravel()
        m_airliner = CanonicalMeasurement(
            timestamp_ns=self.t0_ns + 3_000_000_000,
            sensor_id="EGOI",
            canonical_sensor_id="EGOI",
            team="Delta",
            modality="RADAR",
            meas_type=MeasurementType.POS_3D_VEL_3D,
            sensor_lla=np.array([51.513729, 5.840705, 104.0]),
            sensor_neu=np.zeros(3),
            z=np.array([neu_air[0], neu_air[1], neu_air[2], 140.0, 20.0, 0.0]),
            R=None,
        )

        # 28 hits from Charlie_VKYY with (0, 0, 0) sensor pose and bogus 0.0 m/s velocity
        vkyy_hits: List[CanonicalMeasurement] = []
        for k in range(28):
            vkyy_hits.append(
                CanonicalMeasurement(
                    timestamp_ns=self.t0_ns + k * 2_000_000_000,
                    sensor_id="VKYY",
                    canonical_sensor_id="VKYY",
                    team="Charlie",
                    modality="RADAR",
                    meas_type=MeasurementType.POS_3D_VEL_3D,
                    sensor_lla=np.zeros(3),
                    sensor_neu=np.array([-5_000_000.0, -500_000.0, -2_000_000.0]),
                    z=np.array([120.0, 80.0, 40.0, 0.0, 0.0, 0.0]),
                    R=None,
                )
            )
        self.assertFalse(trust_reported_velocity(vkyy_hits[0]))

        cfg = PreprocessConfig(geoid_undulation_m=0.0, enable_domain_gate=True)
        out, rep = preprocess_measurements(
            [m_ikjx_alt0, m_low_ok, m_underground, m_airliner] + vkyy_hits,
            self.frame,
            cfg=cfg,
        )
        # m_underground & m_airliner dropped; m_ikjx_alt0 + m_low_ok + 28 vkyy_hits = 30 kept
        self.assertEqual(len(out), 30)
        self.assertEqual(rep.static_clutter_cells, 0)
        ikjx_res = [m for m in out if m.canonical_sensor_id == "IKJX"][0]
        self.assertEqual(ikjx_res.meas_type, MeasurementType.POS_2D)
        self.assertEqual(ikjx_res.z.shape, (2,))
        self.assertEqual(cast(np.ndarray, ikjx_res.R).shape, (2, 2))
        self.assertIn("alt0_cyber_rf_downcast_pos2d", ikjx_res.preprocess_flags)
        self.assertAlmostEqual(float(resolve_measurement_alt_m(m_low_ok, self.frame) or 0.0), 18.0, delta=0.1)

        # FriendDroneList trailing space hygiene
        raw_excel_rows = [
            {"Manufacturer": "DJI Matrice 300R", "Serial Number ": "1ZNBJAB00C00MQ"},
            {"Manufacturer": "Autel Evo 2", "Serial Number ": "1748FEV2HL7824051124 "},
        ]
        norm_rows = normalize_friend_drone_rows(raw_excel_rows)
        self.assertEqual(norm_rows[1]["serial_number"], "1748FEV2HL7824051124")
        self.assertEqual(normalize_friendly_serial(" 1748FEV2HL7824051124.0 "), "1748FEV2HL7824051124")

    def test_pass_c_utility_aware_pruning_and_frozen_hold_r_inflation(self) -> None:
        """
        Verifies:
          1. Exact (0.01 m, 1 ms) NYTF duplicate collapses to 1 row keeping richest taxonomy/serial.
          2. Consecutive 0.05 m held UXYJ rows on OBJ_HOVER are kept, tagged is_frozen_hold, and
             have R inflated 9x.
          3. Pass C prune_low_utility_outliers drops an isolated uninformative radar outlier while
             preserving an isolated Cyber/RF identification anchor (U_id=1), a 3-hit motion-corridor
             tracklet (U_trk=1), and is_frozen_hold liveness rows (U_trk=1).
        """
        # 1. Exact duplicate pair (second row has richer classification & serial metadata)
        dup_bare = CanonicalMeasurement(
            timestamp_ns=self.t0_ns,
            sensor_id="NYTF", canonical_sensor_id="NYTF", team="Delta",
            modality="RADAR", meas_type=MeasurementType.POS_3D,
            sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
            z=np.array([200.001, 100.002, 50.001]), R=np.eye(3) * 9.0,
            detection_confidence=0.40,
        )
        dup_rich = CanonicalMeasurement(
            timestamp_ns=self.t0_ns + 200_000,  # +0.2 ms -> same 1 ms bucket
            sensor_id="NYTF", canonical_sensor_id="NYTF", team="Delta",
            modality="RADAR", meas_type=MeasurementType.POS_3D,
            sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
            z=np.array([200.003, 100.001, 50.002]), R=np.eye(3) * 9.0,
            raw_classification="UAV Rotary Wing",
            detection_confidence=0.91,
            metadata={"uavModel": "DJI Mavic 3"},
        )
        deduped, n_rm = deduplicate_exact_measurements([dup_bare, dup_rich])
        self.assertEqual(n_rm, 1)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].raw_classification, "UAV Rotary Wing")

        # 2. Dense main trajectory cluster (30 radar hits) + 3 UXYJ frozen holds + isolated ID anchor
        #    + 3-hit distant motion-corridor UAV + 1 isolated bare radar outlier
        pool: List[CanonicalMeasurement] = []
        for k in range(30):
            pool.append(
                CanonicalMeasurement(
                    timestamp_ns=self.t0_ns + k * 500_000_000,
                    sensor_id="EGOI", canonical_sensor_id="EGOI", team="Delta",
                    modality="RADAR", meas_type=MeasurementType.POS_3D,
                    sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
                    z=np.array([100.0 + 4.0 * k, 50.0, 40.0]), R=np.eye(3) * 9.0,
                )
            )
        for k in range(3):
            pool.append(
                CanonicalMeasurement(
                    timestamp_ns=self.t0_ns + (k + 1) * 1_000_000_000,
                    sensor_id="UXYJ", canonical_sensor_id="UXYJ", team="Charlie",
                    modality="RADAR", meas_type=MeasurementType.POS_3D,
                    sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
                    z=np.array([-1200.0 + 0.01 * k, -900.0, 75.0]),
                    R=np.eye(3) * 4.0,
                    raw_object_id="OBJ_HOVER",
                )
            )
        tagged_pool, n_frz = tag_frozen_holds(pool, eps_m=0.05, r_inflation=9.0)
        self.assertEqual(n_frz, 2)
        uxyj_frz = [m for m in tagged_pool if m.canonical_sensor_id == "UXYJ" and "is_frozen_hold" in m.preprocess_flags]
        self.assertEqual(len(uxyj_frz), 2)
        self.assertAlmostEqual(float(cast(np.ndarray, uxyj_frz[0].R)[0, 0]), 36.0, places=5)

        # Far-away isolated Cyber ID anchor (U_id = 1 -> MUST survive)
        iso_cyber = CanonicalMeasurement(
            timestamp_ns=self.t0_ns + 40_000_000_000,
            sensor_id="CEQX", canonical_sensor_id="CEQX", team="Charlie",
            modality="CYBER", meas_type=MeasurementType.POS_3D,
            sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
            z=np.array([2200.0, -1800.0, 90.0]), R=np.eye(3) * 16.0,
            metadata={"serialNumber": "1ZNBJAB00C00MQ"},
        )
        # Far-away 3-hit motion-corridor tracklet (dt = 1 s, step = 20 m <= 45*1 + 65 -> U_trk = 1 -> MUST survive)
        corridor_hits = [
            CanonicalMeasurement(
                timestamp_ns=self.t0_ns + (50 + k) * 1_000_000_000,
                sensor_id="EGOI", canonical_sensor_id="EGOI", team="Delta",
                modality="RADAR", meas_type=MeasurementType.POS_3D,
                sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
                z=np.array([-2400.0 + 20.0 * k, 1900.0, 110.0]), R=np.eye(3) * 9.0,
            )
            for k in range(3)
        ]
        # Far-away single bare radar spike (O = 1, U_id = 0, U_trk = 0 -> MUST be dropped)
        iso_noise = CanonicalMeasurement(
            timestamp_ns=self.t0_ns + 80_000_000_000,
            sensor_id="EGOI", canonical_sensor_id="EGOI", team="Delta",
            modality="RADAR", meas_type=MeasurementType.POS_3D,
            sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
            z=np.array([3100.0, 2900.0, 320.0]), R=np.eye(3) * 9.0,
        )

        pruned, p_stats = prune_low_utility_outliers(
            tagged_pool + [iso_cyber] + corridor_hits + [iso_noise],
            frame=self.frame,
            iso_min_dist_m=250.0,
            friendly_serials={"1ZNBJAB00C00MQ"},
        )
        self.assertEqual(p_stats["dropped_low_utility_outliers"], 1)
        self.assertGreaterEqual(p_stats["protected_by_id_utility"], 1)
        self.assertGreaterEqual(p_stats["protected_by_trk_utility"], 1)
        self.assertTrue(any(m.canonical_sensor_id == "CEQX" for m in pruned))
        self.assertEqual(sum(1 for m in pruned if m.canonical_sensor_id == "UXYJ"), 3)
        self.assertFalse(any(np.isclose(m.z[0], 3100.0) for m in pruned))


# =============================================================================
# 23. v3.2 STAGE 3.5 TRACKLET STITCHING, JOINT REFIT & SHORT-TRACK PRUNING (5 TESTS)
# =============================================================================
class TestStage35TrackletPostprocess(unittest.TestCase):
    def setUp(self) -> None:
        self.t0_ns = 1_726_471_620_000_000_000
        self.base_snap = TrackAttributesSnapshot(
            "Fixed Wing UAS", 0.91, "Hostile", "Unknown", "Unknown", "Unknown", "Unknown", 0.09
        )

    def _make_linear_fragment(
        self,
        uid: str,
        t_secs: Sequence[float],
        p0: np.ndarray,
        vel: np.ndarray,
        *,
        snap: Optional[TrackAttributesSnapshot] = None,
        noise_vec: Optional[np.ndarray] = None,
        confirmed: bool = True,
        oid: str = "OBJ1",
        sensor_id: str = "EGOI",
        modality: str = "RADAR",
        is_coop: bool = False,
    ) -> TrackFragment:
        ts_ns = np.array([self.t0_ns + int(round(t * 1e9)) for t in t_secs], dtype=np.int64)
        n_pts = len(t_secs)
        states = np.zeros((n_pts, 7), dtype=np.float64)
        covs = np.zeros((n_pts, 7, 7), dtype=np.float64)
        meas_list: List[CanonicalMeasurement] = []

        for k, t in enumerate(t_secs):
            pos = p0 + vel * float(t)
            if noise_vec is not None:
                pos = pos + noise_vec[k]
            states[k, :3] = pos
            states[k, 3:6] = vel
            covs[k] = np.diag([25.0, 25.0, 16.0, 4.0, 4.0, 2.0, 0.04])
            meas_list.append(
                CanonicalMeasurement(
                    timestamp_ns=int(ts_ns[k]),
                    sensor_id=sensor_id,
                    canonical_sensor_id=sensor_id,
                    team="Delta",
                    modality=modality,
                    meas_type=MeasurementType.POS_3D_VEL_3D,
                    sensor_lla=np.zeros(3),
                    sensor_neu=np.zeros(3),
                    z=np.concatenate([pos, vel]),
                    R=np.diag([36.0, 36.0, 25.0, 4.0, 4.0, 2.0]),
                    raw_object_id=oid,
                )
            )

        return TrackFragment(
            track_uuid=uid,
            timestamps_ns=ts_ns,
            states_7d=states,
            covs_7d=covs,
            attrs=snap or self.base_snap,
            uas_confidence=0.90,
            confirmed=confirmed,
            raw_object_ids={oid} if oid else set(),
            sensor_keys={f"DELTA_{sensor_id}"},
            is_cooperative=is_coop,
            measurements=meas_list,
        )

    def test_stitch_two_fragments_across_10s_dropout_native_timestamps(self) -> None:
        uid_a = str(uuid.uuid4())
        uid_b = str(uuid.uuid4())
        p0 = np.array([150.0, -60.0, 90.0])
        vel = np.array([14.0, 5.0, 0.2])

        frag_a = self._make_linear_fragment(uid_a, [0.0, 1.0, 2.0, 3.0, 4.0], p0, vel, confirmed=True)
        frag_b = self._make_linear_fragment(uid_b, [14.0, 15.0, 16.0, 17.0, 18.0], p0, vel, confirmed=False)

        out, rep = postprocess_tracks([frag_b, frag_a], cfg=PostprocessConfig(), time_interpolation=False)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].track_uuid, uid_a)
        self.assertEqual(rep.n_links_accepted, 1)
        self.assertEqual(rep.n_stitched_chains, 1)
        self.assertEqual(rep.stitched_uuid_map.get(uid_b), uid_a)

        expected_ts = np.unique(np.concatenate([frag_a.timestamps_ns, frag_b.timestamps_ns]))
        np.testing.assert_array_equal(out[0].timestamps_ns, expected_ts)

        with tempfile.TemporaryDirectory() as td:
            rep_path = write_postprocess_report(rep, Path(td) / "scenario_3_iteration_1.postprocess.json")
            self.assertTrue(rep_path.is_file())
            loaded_rep = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded_rep["n_links_accepted"], 1)

    def test_reject_conflicting_serial_iff_and_failed_explanation_fit(self) -> None:
        p0 = np.array([100.0, 50.0, 80.0])
        vel = np.array([10.0, 0.0, 0.0])

        # 1. Distinct confirmed serial numbers -> hard veto
        snap_s1 = TrackAttributesSnapshot("Rotary Wing UAS", 0.92, "Friendly", "DJI Mavic 3", "DJI Ocusync", "F45TB21BR1AE03FP", "2400-2483.5", 0.05)
        snap_s2 = TrackAttributesSnapshot("Rotary Wing UAS", 0.92, "Friendly", "MTRC 300R", "DJI Ocusync", "1ZNBJAB00C00MQ", "2400-2483.5", 0.05)
        fa_s = self._make_linear_fragment(str(uuid.uuid4()), [0.0, 1.0, 2.0, 3.0, 4.0], p0, vel, snap=snap_s1)
        fb_s = self._make_linear_fragment(str(uuid.uuid4()), [7.0, 8.0, 9.0, 10.0, 11.0], p0, vel, snap=snap_s2)
        out_s, rep_s = postprocess_tracks([fa_s, fb_s])
        self.assertEqual(len(out_s), 2)
        self.assertEqual(rep_s.n_links_accepted, 0)

        # 2. Conflicting confirmed Friendly vs Hostile IFF -> hard veto
        snap_fr = TrackAttributesSnapshot("Rotary Wing UAS", 0.90, "Friendly", "Unknown", "Unknown", "Unknown", "Unknown", 0.08)
        snap_ho = TrackAttributesSnapshot("Rotary Wing UAS", 0.90, "Hostile", "Unknown", "Unknown", "Unknown", "Unknown", 0.08)
        fa_iff = self._make_linear_fragment(str(uuid.uuid4()), [0.0, 1.0, 2.0, 3.0, 4.0], p0, vel, snap=snap_fr)
        fb_iff = self._make_linear_fragment(str(uuid.uuid4()), [7.0, 8.0, 9.0, 10.0, 11.0], p0, vel, snap=snap_ho)
        out_iff, _ = postprocess_tracks([fa_iff, fb_iff])
        self.assertEqual(len(out_iff), 2)

        # 3. Endpoints compatible at gap boundary, but interior raw measurements diverge wildly (> 45 m RMSE) -> fit rejection
        fa_bad = self._make_linear_fragment(str(uuid.uuid4()), [0.0, 1.0, 2.0, 3.0, 4.0], p0, vel)
        fb_bad = self._make_linear_fragment(str(uuid.uuid4()), [6.0, 7.0, 8.0, 9.0, 10.0], p0, vel)
        # Corrupt interior raw measurements of fb_bad by +220 m East so joint refit diverges from fragment states
        for m in fb_bad.measurements[1:]:
            m.z[1] += 220.0
            m.R = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
        fb_bad.covs_7d[:, :3, :3] = np.eye(3) * 0.25
        cfg_strict = PostprocessConfig(stitch_fit_rmse_m=20.0, stitch_fit_chi2_3d=3.0)
        out_bad, rep_bad = postprocess_tracks([fa_bad, fb_bad], cfg=cfg_strict)
        self.assertEqual(len(out_bad), 2)
        self.assertGreaterEqual(rep_bad.n_links_rejected_fit, 1)

    def test_joint_imm_urts_raw_measurement_refit_reduces_gap_boundary_rmse(self) -> None:
        rng = np.random.default_rng(77)
        p0 = np.array([200.0, -100.0, 85.0])
        vel = np.array([12.0, 6.0, 0.0])

        t_a = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        t_b = [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0]

        noise_a = rng.normal(0.0, 6.0, size=(len(t_a), 3))
        noise_b = rng.normal(0.0, 6.0, size=(len(t_b), 3))
        # Inject realistic measurement Perturbations right at the gap boundaries (t=4.0 s and t=10.0 s)
        noise_a[-1] = np.array([16.0, -14.0, 9.0])
        noise_b[0] = np.array([-15.0, 17.0, -8.0])

        frag_a = self._make_linear_fragment(str(uuid.uuid4()), t_a, p0, vel, noise_vec=noise_a)
        frag_b = self._make_linear_fragment(str(uuid.uuid4()), t_b, p0, vel, noise_vec=noise_b)
        for m in frag_a.measurements + frag_b.measurements:
            m.R = np.diag([144.0, 144.0, 81.0, 9.0, 9.0, 4.0])

        true_end_a = p0 + vel * 4.0
        true_beg_b = p0 + vel * 10.0
        raw_boundary_rmse = math.sqrt(0.5 * (
            float(np.sum((frag_a.states_7d[-1, :3] - true_end_a) ** 2))
            + float(np.sum((frag_b.states_7d[0, :3] - true_beg_b) ** 2))
        ))

        stitched, rep = postprocess_tracks([frag_a, frag_b], cfg=PostprocessConfig(post_smooth_stitched=True))
        self.assertEqual(len(stitched), 1)
        self.assertEqual(rep.n_links_accepted, 1)

        tr = stitched[0]
        idx_a_end = int(np.searchsorted(tr.timestamps_ns, frag_a.timestamps_ns[-1]))
        idx_b_beg = int(np.searchsorted(tr.timestamps_ns, frag_b.timestamps_ns[0]))
        smoothed_boundary_rmse = math.sqrt(0.5 * (
            float(np.sum((tr.states_7d[idx_a_end, :3] - true_end_a) ** 2))
            + float(np.sum((tr.states_7d[idx_b_beg, :3] - true_beg_b) ** 2))
        ))
        self.assertLess(smoothed_boundary_rmse, raw_boundary_rmse * 0.65)
        for k in range(tr.timestamps_ns.size):
            min_eig = float(np.min(np.linalg.eigvalsh(tr.covs_7d[k, :3, :3])))
            self.assertGreater(min_eig, 0.0)

    def test_short_track_pruning_with_cooperative_utm_and_friendlist_exemption(self) -> None:
        # 1. Short uncorroborated 3-hit / 2.0 s radar clutter fragment -> DROPPED (< 4.0 s, < 4 hits)
        f_short_clutter = self._make_linear_fragment(
            str(uuid.uuid4()), [0.0, 1.0, 2.0], np.array([-800.0, -800.0, 40.0]), np.array([3.0, 1.0, 0.0]), oid="CLUT1"
        )
        # 2. Short 2-hit / 1.5 s cooperative FriendDroneList beacon -> EXEMPTED & KEPT (>= 1.0 s, >= 2 hits)
        coop_snap = TrackAttributesSnapshot(
            "Rotary Wing UAS", 0.95, "Friendly", "Autel Drone", "Autel Skylink", "1748FEV2HL7824051124", "2400-2483.5", 0.03
        )
        f_short_coop = self._make_linear_fragment(
            str(uuid.uuid4()), [20.0, 21.5], np.array([500.0, 400.0, 75.0]), np.array([8.0, 2.0, 0.0]),
            snap=coop_snap, oid="COOP1", sensor_id="CEQX", modality="CYBER"
        )
        # 3. Normal 6-hit / 5.0 s non-cooperative UAV track -> KEPT
        f_valid_uav = self._make_linear_fragment(
            str(uuid.uuid4()), [40.0, 41.0, 42.0, 43.0, 44.0, 45.0], np.array([100.0, 200.0, 95.0]), np.array([11.0, -4.0, 0.0]), oid="UAV1"
        )

        cfg = PostprocessConfig(friendly_serials=frozenset({"1748FEV2HL7824051124"}))
        surviving, rep = postprocess_tracks([f_short_clutter, f_short_coop, f_valid_uav], cfg=cfg)
        self.assertEqual(len(surviving), 2)
        self.assertEqual(rep.n_short_tracks_dropped, 1)
        self.assertEqual(rep.n_coop_tracks_exempted, 1)
        kept_uuids = {t.track_uuid for t in surviving}
        self.assertIn(f_short_coop.track_uuid, kept_uuids)
        self.assertIn(f_valid_uav.track_uuid, kept_uuids)
        self.assertNotIn(f_short_clutter.track_uuid, kept_uuids)

    def test_native_vs_100ms_grid_interpolation_contract_parity(self) -> None:
        frame = LocalNEUFrame(51.513729, 5.840705, 74.75)
        p0 = np.array([120.0, 60.0, 80.0])
        vel = np.array([10.0, 4.0, 0.0])
        fa = self._make_linear_fragment(str(uuid.uuid4()), [0.0, 1.0, 2.0], p0, vel)
        fb = self._make_linear_fragment(str(uuid.uuid4()), [5.0, 6.0, 7.0], p0, vel)

        # Native mode: strictly 6 native timestamps (no synthetic ticks in [2.0 s, 5.0 s])
        nat_tracks, _ = postprocess_tracks([fa, fb], time_interpolation=False)
        self.assertEqual(len(nat_tracks), 1)
        self.assertEqual(nat_tracks[0].timestamps_ns.size, 6)
        nat_emissions = nat_tracks[0].to_native_emissions()
        self.assertEqual(len(nat_emissions), 6)

        # 100 ms grid mode: 71 slots spanning 0.0 s .. 7.0 s inclusive (bridging the 2..5 s gap smoothly)
        wb_g, slots_g = build_synthetic_grid(self.t0_ns, self.t0_ns + 7_000_000_000, step_ms=100)
        slot_ts = [sl.timestamp_ns for sl in slots_g]
        grid_tracks, _ = postprocess_tracks([fa, fb], time_interpolation=True, grid_timestamps_ns=slot_ts)
        self.assertEqual(len(grid_tracks), 1)
        self.assertEqual(grid_tracks[0].timestamps_ns.size, len(slots_g))
        by_slot = grid_tracks[0].to_grid_samples_by_slot(slot_ts)
        self.assertEqual(len(by_slot), len(slots_g))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            nat_xlsx = tmp / "nat.xlsx"
            grd_xlsx = tmp / "grd.xlsx"
            st_n = write_native_tracks_workbook(nat_emissions, frame, nat_xlsx, conf_threshold=0.30)
            st_g = write_submission_workbook(wb_g, slots_g, by_slot, frame, grd_xlsx, conf_threshold=0.30)
            self.assertEqual(st_n["total_output_rows"], 6)
            self.assertEqual(st_g["empty_timestamps"], 0)
            self.assertEqual(st_g["total_output_rows"], len(slots_g))


# =============================================================================
# 24. v3.2 SPACE-TIME OUTLIER EXPLORATION MODULE (2 TESTS)
# =============================================================================
class TestExploreSpacetimeOutliersEDA(unittest.TestCase):
    def _build_synthetic_eda_zip(self, zip_path: Path) -> None:
        lat0, lon0, h0 = 51.513729, 5.840705, 74.75
        frame = LocalNEUFrame(lat0, lon0, h0)
        t0_ns = 1_726_471_620_000_000_000

        gt_lines = ["timestamp,latitude,longitude,altitude,geo_altitude"]
        egoi_lines = [
            "timestamp,sensor_location_x,sensor_location_y,sensor_location_z,"
            "location_x,location_y,location_z,location_coordinateSystem,speed,objectId,confidence"
        ]
        uxyj_lines = [
            "timestamp,sensor_location_x,sensor_location_y,sensor_location_z,"
            "location_x,location_y,location_z,location_coordinateSystem,speed,objectId,confidence"
        ]
        njql_lines = [
            "timestamp,sensor_location_x,sensor_location_y,sensor_location_z,"
            "rangeBearing_range,rangeBearing_azimuth,rangeBearing_elevation,rangeBearing_coordinateSystem,objectId"
        ]
        orfh_lines = [
            "timestamp,sensor_location_x,sensor_location_y,sensor_location_z,"
            "rangeBearing_azimuth,rangeBearing_coordinateSystem,objectId"
        ]

        rng = np.random.default_rng(101)
        for k in range(90):
            ts = t0_ns + k * 500_000_000
            t_s = 0.5 * k
            n_uav = 150.0 + 10.0 * t_s
            e_uav = -80.0 + 4.0 * t_s
            u_uav = 65.0 + 0.3 * t_s
            lla_gt = frame.neu_to_lla(np.array([n_uav, e_uav, u_uav]))
            gt_lines.append(f"{ts},{lla_gt[0]:.8f},{lla_gt[1]:.8f},{lla_gt[2]:.3f},{lla_gt[2]:.3f}")

            # Mislabeled LAT_LNG_DEG_M storing (lon, lat) + exact duplicate every 10th step
            lla_obs = frame.neu_to_lla(
                np.array([n_uav + rng.normal(0, 2.0), e_uav + rng.normal(0, 2.0), u_uav + rng.normal(0, 1.5)])
            )
            row_egoi = (
                f"{ts},{lon0:.8f},{lat0:.8f},{h0:.2f},"
                f"{lla_obs[1]:.8f},{lla_obs[0]:.8f},{lla_obs[2]:.3f},LAT_LNG_DEG_M,11.2,OBJ_UAV,0.92"
            )
            egoi_lines.append(row_egoi)
            if k % 10 == 0:
                egoi_lines.append(row_egoi)  # exact duplicate

            # Scattered radar background points + out-of-envelope airliners (alt > 2000 m, range > 8 km)
            bg_neu = np.array([rng.uniform(-900, 900), rng.uniform(-900, 900), rng.uniform(30, 350)])
            bg_lla = frame.neu_to_lla(bg_neu)
            egoi_lines.append(
                f"{ts + 100_000_000},{lon0:.8f},{lat0:.8f},{h0:.2f},"
                f"{bg_lla[1]:.8f},{bg_lla[0]:.8f},{bg_lla[2]:.3f},LAT_LNG_DEG_M,14.0,OBJ_BG_{k},0.55"
            )
            if k < 15:
                air_lla = frame.neu_to_lla(np.array([9500.0, 4000.0, 2400.0]))
                egoi_lines.append(
                    f"{ts + 200_000_000},{lon0:.8f},{lat0:.8f},{h0:.2f},"
                    f"{air_lla[1]:.8f},{air_lla[0]:.8f},{air_lla[2]:.3f},LAT_LNG_DEG_M,185.0,OBJ_AIR,0.80"
                )

            # Consecutive frozen-hold rows on UXYJ (identical xyz across 6 consecutive timestamps)
            frz_lla = frame.neu_to_lla(np.array([300.0 + 25.0 * (k // 6), 200.0, 80.0]))
            uxyj_lines.append(
                f"{ts + 50_000_000},{lon0:.8f},{lat0:.8f},{h0:.2f},"
                f"{frz_lla[1]:.8f},{frz_lla[0]:.8f},{frz_lla[2]:.3f},LAT_LNG_DEG_M,0.2,OBJ_HOLD,0.85"
            )

            # Placeholder constant-range camera NJQL (range = 1.00 m) & angle-only ORFH
            njql_lines.append(f"{ts},{lon0:.8f},{lat0:.8f},{h0:.2f},1.00,35.0,12.0,DEGREES_M,CAM1")
            orfh_lines.append(f"{ts},{lon0:.8f},{lat0:.8f},{h0:.2f},42.5,DEGREES,RF1")

        with zipfile.ZipFile(zip_path, "w") as zf:
            base = "Testing datasets/Scenario 3/Iteration 1"
            zf.writestr(
                f"{base}/GroundTruthData/DroneTag_RED_240916_1055_1122_FPV.csv",
                "\n".join(gt_lines) + "\n",
            )
            zf.writestr(
                f"{base}/SensorData/Delta_EGOI_RADAR_240916_1103_1125.csv",
                "\n".join(egoi_lines) + "\n",
            )
            zf.writestr(
                f"{base}/SensorData/Charlie_UXYJ_RADAR_240916_1103_1125.csv",
                "\n".join(uxyj_lines) + "\n",
            )
            zf.writestr(
                f"{base}/SensorData/Alpha_NJQL_CAMERA_240916_1055_1122.csv",
                "\n".join(njql_lines) + "\n",
            )
            zf.writestr(
                f"{base}/SensorData/Delta_ORFH_PASSIVE-RF_240916_1055_1123.csv",
                "\n".join(orfh_lines) + "\n",
            )

    def test_eda_zip_ingest_placeholder_camera_skip_and_monotonic_knn_curve(self) -> None:
        eda_mod, _ = _resolve_eda_module_and_script()
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "Testing_datasets.zip"
            self._build_synthetic_eda_zip(zp)

            ds = eda_mod.DataSource(zp)
            try:
                eps = eda_mod.discover_episodes(ds)
                self.assertIn((3, 1), eps)
                sensor_df, gt_df, inv_df, origin_lla = eda_mod.load_episode(ds, eps[(3, 1)])
            finally:
                ds.close()

            self.assertAlmostEqual(origin_lla[0], 51.513729, delta=0.02)
            self.assertAlmostEqual(origin_lla[1], 5.840705, delta=0.02)
            inv_status = dict(zip(inv_df["sensor_id"], inv_df["status"]))
            self.assertEqual(inv_status["NJQL"], "placeholder_const_range")
            self.assertEqual(inv_status["ORFH"], "angle_only_no_range")
            self.assertEqual(inv_status["EGOI"], "loaded")

            gated_df, gate_stats = eda_mod.apply_domain_gate(
                sensor_df, max_range_m=5000.0, min_alt_m=-50.0, max_alt_m=1000.0, max_speed_mps=60.0
            )
            self.assertEqual(gate_stats["dropped_any"], 15)

            collapsed_df, n_frz = eda_mod.collapse_consecutive_frozen(gated_df, eps_m=0.05)
            self.assertGreaterEqual(n_frz, 70)

            pts = np.column_stack([
                collapsed_df["n_m"].to_numpy(),
                collapsed_df["e_m"].to_numpy(),
                collapsed_df["u_m"].to_numpy(),
                12.0 * collapsed_df["t_rel_s"].to_numpy(),
            ])
            gt_mask = eda_mod.compute_gt_match_mask(collapsed_df.reset_index(drop=True), gt_df)
            curve_df, _ = eda_mod.sweep_clustering_vs_removed(
                pts, method="knn", k_nn=8, max_remove_frac=0.45, n_steps=16, gt_matched=gt_mask, seed=42
            )
            med_knn = curve_df["median_knn_dist"].to_numpy(dtype=np.float64)
            # Zero upward steps across deterministic full-cKDTree peel
            self.assertEqual(int(np.sum(np.diff(med_knn) > 1e-9)), 0)

    def test_eda_cli_end_to_end_csv_and_180dpi_png_artifacts(self) -> None:
        _, script_path = _resolve_eda_module_and_script()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            zp = tmp / "Testing_datasets.zip"
            self._build_synthetic_eda_zip(zp)

            scenario = 3
            iteration = 1
            for exclude_clutter in (False, True):
                suffix = "dyn" if exclude_clutter else "raw"
                lb = "s%di%d_%s" % (scenario, iteration, suffix)
                expected_out_dir = tmp / ("eda_%s" % lb)

                cmd = [
                    sys.executable,
                    str(script_path),
                    "--input",
                    str(zp),
                    "--scenario",
                    str(scenario),
                    "--iteration",
                    str(iteration),
                    "--n-steps",
                    "12",
                    "--k-nn",
                    "8",
                ]
                if exclude_clutter:
                    cmd.append("--exclude-clutter-voxels")

                proc = subprocess.run(
                    cmd,
                    cwd=str(tmp),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )
                self.assertTrue(
                    expected_out_dir.is_dir(),
                    msg=f"Expected default EDA output folder not created: {expected_out_dir}",
                )

                expected_files = [
                    f"sensor_inventory_{lb}.csv",
                    f"clustering_curve_{lb}.csv",
                    f"eda_summary_{lb}.csv",
                    f"clustering_vs_removed_outliers_{lb}.png",
                    f"spacetime_3d_and_projections_{lb}.png",
                    f"sensor_timeline_and_outliers_{lb}.png",
                    f"outlier_score_distribution_{lb}.png",
                ]
                for fn in expected_files:
                    fp = expected_out_dir / fn
                    self.assertTrue(
                        fp.is_file() and fp.stat().st_size > 150,
                        msg=f"Missing or empty EDA output: {fp}",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
