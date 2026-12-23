"""
Comprehensive unittest suite for the Project Meridian C-UAS Multi-Sensor Fusion Pipeline.

Covers:
  - Stage 1: WGS 84 geodesy & LocalNEUFrame (stage1.geo), canonical models (stage1.models),
             archive discovery & SAPIENT/Dronetag ingestion (stage1.ingest),
             archive profiling (stage1.profiler), and joint clock/bias calibration (stage1.calibrate).
  - Stage 2: Dual-datum MSL-to-WGS84 harmonization, PSD & physical sanity filtering,
             3D static radar clutter voxel masking with polar/spherical whitelisting,
             and SAPIENT taxonomy clutter scoring (stage2.preprocess).
  - Stage 3: Bayesian classification/identity/metadata fusion (stage3.attributes),
             7D 3-mode IMM-UKF & exact URTS smoother (stage3.imm_ukf), and gate-volume-normalized
             heterogeneous-R JPDA multi-target tracker (stage3.tracker).
  - Stage 4: Template-preserving 19-column .xlsx exporter & validator (stage4.exporter),
             authoritative-grid GOSPA / CLEAR MOT / NEES / Macro-F1 evaluator (stage4.evaluate),
             and gap-aware trajectory & diagnostic plotter (stage4.plot_tracks).
  - Pipeline Orchestrator: Grid-causal & sensor-homogeneous scan partitioning, blind calibration
             datum consistency checks, and full end-to-end CLI runs (run_pipeline).

Run via:
    python -m unittest test_meridian_pipeline.py -v
"""
from __future__ import annotations

from typing import cast
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import uuid

import numpy as np
import openpyxl
from openpyxl.worksheet.datavalidation import DataValidation
import pandas as pd

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage1.calibrate import (
    apply_calibration_to_measurements,
    calibrate_sensors_against_gt,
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
    ingest_sensor_dataframe,
    iter_csv_sources,
    load_ground_truth,
    parse_sensor_filename,
    parse_timestamps_ns,
)
from stage1.models import (
    CanonicalMeasurement,
    GroundTruthTrack,
    MeasurementType,
)
from stage1.profiler import profile_archive
from stage2.preprocess import (
    PreprocessConfig,
    _extract_primary_classification,
    _is_msl_datum,
    sanitize_and_harmonize,
    score_and_mask_clutter,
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
    evaluate_submission,
)
from stage4.exporter import (
    SUBMISSION_COLUMNS,
    build_synthetic_grid,
    format_submission_row,
    load_template_grid,
    validate_submission_rows,
    write_submission_workbook,
)
from stage4.plot_tracks import _insert_gap_breaks, plot_all


def _load_pipeline_module():
    """Load patched run_pipeline module (supporting patched_run_pipeline-v2.py if present)."""
    cand_v2 = _ROOT / "patched_run_pipeline-v2.py"
    cand_std = _ROOT / "run_pipeline.py"
    if cand_std.is_file():
        mod = importlib.import_module("run_pipeline")
        if hasattr(mod, "_partition_scans_for_jpda_and_grid"):
            return mod
    if cand_v2.is_file():
        spec = importlib.util.spec_from_file_location("patched_run_pipeline_v2", cand_v2)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    raise ImportError("Could not locate patched run_pipeline.py or patched_run_pipeline-v2.py")


def _pipeline_script_path() -> Path:
    cand_std = _ROOT / "run_pipeline.py"
    if cand_std.is_file() and "_partition_scans_for_jpda_and_grid" in cand_std.read_text(encoding="utf-8"):
        return cand_std
    cand_v2 = _ROOT / "patched_run_pipeline-v2.py"
    if cand_v2.is_file():
        return cand_v2
    return cand_std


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

            # Sensor 1: WVFX Camera with UTF-8 BOM, degree azimuths, associatedDetection, and range=0 sentinel
            (root / "SensorData" / "Delta_WVFX_CAMERA_240916_0727_0736.csv").write_text(
                "\ufefftimestamp,sensor_location_x,sensor_location_y,sensor_location_z,"
                "rangeBearing_range,rangeBearing_azimuth,rangeBearing_azimuthError,associatedDetection\n"
                "2024-09-16T07:27:01Z,26.10,44.43,90.0,220.0,45.0,1.5,[\"det_9\"]\n"
                "2024-09-16T07:27:02Z,26.10,44.43,90.0,0.0,135.0,1.5,{}\n",
                encoding="utf-8",
            )
            # Sensor 2: CEQX Cyber with degree horizontal errors
            (root / "SensorData" / "Charlie_CEQX_CYBER_240916_0727_0736.csv").write_text(
                "timestamp,sensor_location_x,sensor_location_y,sensor_location_z,"
                "location_x,location_y,location_z,location_xError,location_yError,location_zError\n"
                "2024-09-16T07:27:01Z,26.10,44.43,90.0,26.101,44.431,140.0,0.0001,0.0001,8.0\n"
                "2024-09-16T07:27:02Z,26.10,44.43,90.0,0.0,0.0,140.0,0.0001,0.0001,8.0\n",
                encoding="utf-8",
            )
            # Sensor 3: Fusion node LJJX (should be quarantined)
            (root / "SensorData" / "Delta_LJJX_FUSION-NODE_240916_0727_0736.csv").write_text(
                "timestamp,sensor_location_x,sensor_location_y,sensor_location_z,location_x,location_y,location_z\n"
                "2024-09-16T07:27:01Z,26.10,44.43,90.0,26.101,44.431,140.0\n",
                encoding="utf-8",
            )
            # Ground truth with lowercase prefix, Null-Island row at t=0, and duplicate timestamp at t=1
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
                    self.assertLess(gt.raw_start_ts_ns, int(gt.df["timestamp_ns"].iloc[0]))
                    # Deduplicated keep='last': velocity_x=5.0 (East) -> ve_mps=5.0, velocity_y=10.0 (North) -> vn_mps=10.0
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
                    # Row 0 valid POS_3D with degree errors converted to ~8-11 m; Row 1 (0, 0) Null-Island -> METADATA_ONLY
                    self.assertEqual(evs[0].meas_type, MeasurementType.POS_3D)
                    self.assertIsNotNone(evs[0].R)
                    self.assertGreater(float(evs[0].R[0, 0]), 50.0)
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
        true_az_bias = np.deg2rad(128.0)  # > 90 deg mounting offset!
        meas_list = []
        for t_raw in np.linspace(2.5, 57.5, 75):
            t_eff = t_raw + true_dt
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

        # Blind lookup using documented 'WCFX' ID and lowercase team 'delta'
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
        self.assertIsNotNone(m_blind.R)
        self.assertAlmostEqual(float(m_blind.R[0, 0]), p.recommended_R_diag[0], places=5)
        self.assertAlmostEqual(float(m_blind.R[1, 1]), float(np.deg2rad(1.6) ** 2), places=6)

        # Second call is an exact no-op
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

        # Idempotent re-run
        san2, rep2 = sanitize_and_harmonize(san1, self.frame, cfg=cfg)
        self.assertEqual(rep2.msl_adjusted_events, 0)
        self.assertAlmostEqual(float(san2[0].z[2]), -133.5, places=4)

    def test_3d_static_clutter_voxels_overhead_uav_and_polar_whitelisting(self) -> None:
        cfg = PreprocessConfig(geoid_undulation_m=0.0)
        events = []
        # Ground radar reflector straddling x=15.0m cell edge at u=2.0m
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
        # Airborne UAV directly overhead at u=130.0m, speed=16 m/s
        uav_over = CanonicalMeasurement(
            timestamp_ns=20_000_000_000,
            sensor_id="NYTF", canonical_sensor_id="NYTF", team="Delta",
            modality="RADAR", meas_type=MeasurementType.POS_3D_VEL_3D,
            sensor_lla=np.zeros(3), sensor_neu=np.zeros(3),
            z=np.array([14.95, 5.0, 130.0, 16.0, 0.0, 0.0]), R=None, raw_classification="UAV",
        )
        events.append(uav_over)

        # Hovering UAV at (250, 0, 60) corroborated by 3 POLAR_2D camera hits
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

        # High clutter posterior (0.69) prevents artificially inflated UAS confidence
        af_c = AttributeFusionState()
        af_c.class_log_probs = np.log(np.array([0.24, 0.04, 0.03, 0.69]))
        af_c.has_classifying_obs = True
        snap_c = af_c.snapshot(class_conf_threshold=0.40)
        self.assertEqual(snap_c.classification, "Unknown")
        self.assertAlmostEqual(snap_c.classification_confidence, 0.24, places=4)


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
            r_list=[R_loose, R_tight],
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

        # Same-objectId burst splitting
        burst = [
            CanonicalMeasurement(1_000_000_000, "EGOI", "EGOI", "Delta", "RADAR", MeasurementType.POS_3D, np.zeros(3), np.zeros(3), np.zeros(3), None, raw_object_id="OBJ7"),
            CanonicalMeasurement(1_012_000_000, "EGOI", "EGOI", "Delta", "RADAR", MeasurementType.POS_3D, np.zeros(3), np.zeros(3), np.ones(3), None, raw_object_id="OBJ7"),
        ]
        self.assertEqual(len(group_measurements_into_scans(burst, scan_window_ns=25_000_000)), 2)

        # Fixed-lag URTS + retroactive confirmation after lag_s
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
            wb_syn, slots_syn = build_synthetic_grid(1_726_471_620_050_000_000, 1_726_471_620_950_000_000)
            self.assertGreaterEqual(slots_syn[0].timestamp_ns, 1_726_471_620_050_000_000)
            self.assertTrue(slots_syn[0].timestamp_str.endswith("Z"))

            # Multi-tab template with Instructions tab active, integer unix_timestamp, and Z2:Z5 dropdown list
            tpl = tmp / "official_tpl.xlsx"
            wb = openpyxl.Workbook()
            ws_cov = wb.active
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

            # Duplicate UUID rejection
            r1 = format_submission_row(slots_l[1], samples[1][0], self.frame)
            self.assertTrue(any("duplicate track_id" in e for e in validate_submission_rows([r1, list(r1)])))

            # Evaluate against GT (including underscore drone name 'Mavic_3' & anti-row-deletion check)
            gt_ts = np.array([base_ns + k * 100_000_000 for k in range(1, 8)], dtype=np.int64)
            gt_neu = np.column_stack([100.0 + np.arange(1, 8), np.full(7, 40.0), np.full(7, 60.0)])
            gt_lla = self.frame.neu_to_lla(gt_neu)
            gt_df = pd.DataFrame({
                "timestamp_ns": gt_ts, "latitude": gt_lla[:, 0], "longitude": gt_lla[:, 1],
                "geo_altitude_m": gt_lla[:, 2], "n_m": gt_neu[:, 0], "e_m": gt_neu[:, 1], "u_m": gt_neu[:, 2],
                "vn_mps": np.full(7, 10.0), "ve_mps": np.zeros(7), "vu_mps": np.zeros(7),
            })
            gt_tr = GroundTruthTrack("DroneTag_RED_240916_0727_0736_Mavic_3.csv", "RED", "Mavic_3", "240916", "0727", "0736", gt_df)

            rep = evaluate_submission(out_xlsx, [gt_tr], self.frame)
            self.assertEqual(rep["covariance_nees"]["non_spd_covariance_rows"], 0)
            self.assertEqual(rep["clear_mot"]["MOTA"], 1.0)
            self.assertEqual(rep["attributes"]["metadata"]["uav_model_manufacturer"]["f1_evaluation"]["macro_f1"], 1.0)

            # Row-deletion gaming test
            partial_xlsx = tmp / "partial.xlsx"
            wb_p = openpyxl.Workbook()
            ws_p = wb_p.active
            ws_p.append(SUBMISSION_COLUMNS)
            ws_p.append(r1)
            wb_p.save(partial_xlsx)
            rep_p = evaluate_submission(partial_xlsx, [gt_tr], self.frame)
            self.assertEqual(rep_p["meta"]["missing_grid_timestamps"], 6)
            self.assertEqual(rep_p["clear_mot"]["FN_missed"], 6)

            # Gap break insertion test
            t_b, y_b = _insert_gap_breaks(np.array([0.0, 0.1, 4.0, 4.1]), np.array([1.0, 2.0, 3.0, 4.0]), max_gap_s=0.5)
            self.assertEqual(t_b.size, 5)
            self.assertTrue(np.isnan(y_b[2]))


# =============================================================================
# 7. PIPELINE ORCHESTRATION & END-TO-END CLI INTEGRATION
# =============================================================================
class TestRunPipelineIntegration(unittest.TestCase):
    def test_scan_partition_causality_and_end_to_end_cli(self) -> None:
        pipe_mod = _load_pipeline_module()
        partition_fn = pipe_mod._partition_scans_for_jpda_and_grid

        m1 = CanonicalMeasurement(95_000_000, "EGOI", "EGOI", "Delta", "RADAR", MeasurementType.POS_3D_VEL_3D, np.zeros(3), np.zeros(3), np.zeros(6), None)
        m2 = CanonicalMeasurement(98_000_000, "WVFX", "WCFX", "Delta", "CAMERA", MeasurementType.POLAR_2D, np.zeros(3), np.zeros(3), np.zeros(2), None)
        m3 = CanonicalMeasurement(105_000_000, "EGOI", "EGOI", "Delta", "RADAR", MeasurementType.POS_3D_VEL_3D, np.zeros(3), np.zeros(3), np.zeros(6), None)

        split = partition_fn([(95_000_000, [m1, m2, m3])], [100_000_000, 200_000_000])
        self.assertEqual(len(split), 3)
        self.assertEqual(split[0][1], [m1])
        self.assertEqual(split[1][1], [m2])
        self.assertEqual(split[2][1], [m3])

        # End-to-end synthetic scenario CLI test (GT calibration + batch URTS + blind eval + plots)
        import subprocess
        frame = LocalNEUFrame(44.43, 26.10, 80.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            scen = tmp / "Scenario"
            (scen / "GroundTruthData").mkdir(parents=True)
            (scen / "SensorData").mkdir(parents=True)

            t_vec = pd.date_range("2024-09-16T07:27:00Z", periods=21, freq="500ms")
            sec = np.arange(21) * 0.5
            gt_lla = frame.neu_to_lla(np.column_stack([180.0 + 15.0 * sec, 60.0 + 3.0 * sec, np.full(21, 105.0)]))
            pd.DataFrame({
                "timestamp": t_vec.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "latitude": gt_lla[:, 0], "longitude": gt_lla[:, 1], "geo_altitude": gt_lla[:, 2],
                "velocity_x": 3.0, "velocity_y": 15.0, "velocity_z": 0.0,
            }).to_csv(scen / "GroundTruthData" / "DroneTag_BLUE_240916_0727_0728_Heidrun.csv", index=False)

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
            pd.DataFrame(rad_rows).to_csv(scen / "SensorData" / "Delta_EGOI_RADAR_240916_0727_0728.csv", index=False)

            script = _pipeline_script_path()
            out_sm = tmp / "smoothed.xlsx"
            subprocess.run(
                [
                    sys.executable, str(script),
                    "--input", str(scen),
                    "--calibrate-from-gt",
                    "--smoothing", "batch",
                    "--retroactive-confirm",
                    "--geoid-undulation-m", "36.0",
                    "--out-xlsx", str(out_sm),
                    "--evaluate",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            eval_rep = json.loads(out_sm.with_suffix(".eval.json").read_text(encoding="utf-8"))
            self.assertGreater(eval_rep["clear_mot"]["MOTA"], 0.95)
            self.assertEqual(eval_rep["covariance_nees"]["non_spd_covariance_rows"], 0)

            # Blind evaluation run using saved .calibration_params.json (inheriting geoid_undulation_m=36.0)
            out_blind = tmp / "blind_causal.xlsx"
            subprocess.run(
                [
                    sys.executable, str(script),
                    "--input", str(scen),
                    "--cal-params", str(out_sm.with_suffix(".calibration_params.json")),
                    "--smoothing", "none",
                    "--out-xlsx", str(out_blind),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            st2_blind = json.loads(out_blind.with_suffix(".stage2.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(st2_blind["geoid_undulation_used_m"], 36.0, places=3)

            plot_dir = tmp / "plots"
            plot_all(out_sm, scen, plot_dir, compare_xlsx=out_blind, show=False)
            self.assertTrue((plot_dir / "trajectories_neu_alt.png").is_file())
            self.assertTrue((plot_dir / "diagnostics_error_nees.png").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
