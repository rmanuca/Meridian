from __future__ import annotations

import ast
from collections import Counter, defaultdict
import copy
from dataclasses import asdict, dataclass, field
import json
import math
import re
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple
import warnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import chi2

from stage1.geo import LocalNEUFrame
from stage1.models import CanonicalMeasurement, MeasurementType

EpisodeKey = Tuple[Optional[int], Optional[int]]
RadarVoxelKey = Tuple[Optional[int], Optional[int], int, int, Optional[int]]
RadarClusterItem = Tuple[int, float, float, float, Optional[float], str, Optional[float]]

# Normalized datum tokens indicating orthometric / geoid (MSL) rather than WGS 84 ellipsoidal height
MSL_DATUM_PATTERNS = (
    r"\bmsl\b",
    r"\bamsl\b",
    r"mean\s+sea\s+level",
    r"\begm\s*96\b",
    r"\begm\s*2008\b",
    r"\bgeoid\b",
    r"\borthometric\b",
    r"\bepsg\s*:?\s*5773\b",
    r"\bepsg\s*:?\s*3855\b",
    r"wgs\s*84\s*g(?:\b|_)",
)

ELLIPSOID_DATUM_PATTERNS = (
    r"wgs\s*84\s*e(?:\b|_)",
    r"\bellipsoid(?:al)?\b",
    r"\bepsg\s*:?\s*4979\b",
)

_RAD_COORD_SYS_RE = re.compile(r"(?:^|[^A-Z])RAD(?:IAN)?S?(?:[^A-Z]|$)")

_COMPILED_MSL_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat) for pat in MSL_DATUM_PATTERNS
)
_COMPILED_ELLIPSOID_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat) for pat in ELLIPSOID_DATUM_PATTERNS
)
_MSL_DATUM_CACHE: Dict[str, bool] = {}
_PRIMARY_CLASS_CACHE: Dict[Tuple[str, str, str], Tuple[str, Optional[float]]] = {}
_GEOID_UNDULATION_CACHE: Dict[Tuple[float, float], Tuple[float, str]] = {}
_GEOID_WARNED_ORIGINS: Set[Tuple[float, float]] = set()

# Base prior P(clutter | primary SAPIENT classification label)
_NEUTRAL_CLUTTER_PRIOR: float = 0.45

BASE_CLUTTER_PRIOR_BY_LABEL: Dict[str, float] = {
    "uav fixed wing": 0.04,
    "fixed_wing": 0.06,
    "uav rotary wing": 0.04,
    "uav transmitter": 0.06,
    "em transmitter": 0.12,
    "uav": 0.05,
    "air vehicle": 0.18,
    "home": 0.55,
    "bird": 0.72,
    "animal": 0.92,
    "manned fixed wing": 0.85,
    "manned rotary wing": 0.85,
    "fixed object": 0.88,
    "land vehicle": 0.92,
    "sea vessel": 0.95,
    "other": 0.50,
    "unknown": 0.30,
}

UAS_POSITIVE_LABELS = frozenset({
    "uav fixed wing",
    "fixed_wing",
    "uav rotary wing",
    "uav transmitter",
    "em transmitter",
    "uav",
})

CYBER_UTM_TRUSTED_LABELS = UAS_POSITIVE_LABELS | frozenset({"air vehicle", "unknown"})

NO_INIT_LABELS = {
    "land vehicle",
    "sea vessel",
    "animal",
    "fixed object",
    "manned fixed wing",
    "manned rotary wing",
}

# v3.2 Empirical Sensor-Quirks & Identification Priority Registries
UNTRUSTED_VELOCITY_SENSORS: FrozenSet[str] = frozenset({"VKYY"})
ALLOW_NULL_POSE_SENSORS: FrozenSet[str] = frozenset({"VKYY", "QTVS"})
ALT0_DOWNCAST_SENSORS: FrozenSet[str] = frozenset({"MMJJ", "IKJX", "STUG"})
PRIORITY_ID_SENSORS: FrozenSet[str] = frozenset({
    "CEQX", "STUG", "ILYS", "IKJX", "MMJJ", "VKYY", "QTVS", "LJJX",
})

_LABEL_MATCH_RULES: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bmanned\s+fixed\s+wing\b"), "manned fixed wing"),
    (re.compile(r"\bmanned\s+rotary\s+wing\b"), "manned rotary wing"),
    (re.compile(r"\b(?:uav|uas)\s+fixed\s+wing\b|\bfixed\s+wing\s+(?:uav|uas)\b"), "uav fixed wing"),
    (re.compile(r"\b(?:uav|uas)\s+rotary\s+wing\b|\brotary\s+wing\s+(?:uav|uas)\b"), "uav rotary wing"),
    (re.compile(r"\b(?:uav|uas)\s+transmitter\b|\btransmitter\s+(?:uav|uas)\b"), "uav transmitter"),
    (re.compile(r"\bem\s+transmitter\b"), "em transmitter"),
    (re.compile(r"\bfixed\s+object\b"), "fixed object"),
    (re.compile(r"\bland\s+vehicle\b"), "land vehicle"),
    (re.compile(r"\bsea\s+vessel\b"), "sea vessel"),
    (re.compile(r"\bair\s+vehicle\b"), "air vehicle"),
    (re.compile(r"\bfixed\s+wing\b"), "fixed_wing"),
    (re.compile(r"\brotary\s+wing\b|\bmulti\s*rotor\b|\bquadcopter\b"), "uav rotary wing"),
    (re.compile(r"\b(?:uav|uas)\b"), "uav"),
    (re.compile(r"\bbird\b"), "bird"),
    (re.compile(r"\banimal\b"), "animal"),
    (re.compile(r"\bhome\b"), "home"),
    (re.compile(r"\bother\b"), "other"),
    (re.compile(r"\bunknown\b"), "unknown"),
]

_PASS_B_MANAGED_FLAGS = frozenset({
    "static_clutter_cell",
    "home_ground_station",
    "quarantined_no_init",
})

_RADAR_SPATIAL_MEAS_TYPES = (
    MeasurementType.POS_3D,
    MeasurementType.POS_3D_VEL_3D,
    MeasurementType.POS_3D_VEL_2D,
    MeasurementType.POS_2D,
)

_CARTESIAN_POS_MEAS_TYPES = (
    MeasurementType.POS_3D,
    MeasurementType.POS_3D_VEL_3D,
    MeasurementType.POS_3D_VEL_2D,
    MeasurementType.POS_2D,
)


@dataclass
class PreprocessConfig:
    # Physical sanity & scenario geofence bounds (in scenario-origin NEU)
    max_geofence_radius_m: float = 15_000.0
    min_alt_rel_origin_m: float = -150.0
    max_alt_rel_origin_m: float = 3_000.0
    uncalibrated_alt_margin_m: float = 200.0
    min_range_m: float = 2.0
    max_range_m: float = 15_000.0
    max_speed_mps: float = 120.0
    drop_lost_state: bool = True
    drop_metadata_only: bool = False
    drop_quarantined: bool = False

    # Geoid / MSL -> WGS 84 ellipsoidal altitude harmonization & vertical-datum consistency
    apply_msl_to_wgs84: bool = True
    geoid_undulation_m: Optional[float] = None
    enable_agl_site_harmonization: bool = True
    agl_max_sensor_alt_m: float = 15.0
    agl_min_ground_step_m: float = 35.0
    agl_min_target_below_ground_m: float = 20.0
    enable_cross_sensor_msl_guard: bool = True
    msl_guard_horiz_tol_m: float = 120.0
    msl_guard_time_tol_s: float = 1.5
    msl_guard_min_matches: int = 10

    # v3.2 Per-file mirror-swap consensus & sensor-quirks normalization
    enable_per_file_mirror_swap: bool = True
    force_swap_lat_lon: bool = False
    downgrade_placeholder_const_range: bool = True
    const_range_max_placeholder_m: float = 1.01
    const_range_min_group_size: int = 5
    const_range_std_tol_m: float = 1e-3
    downcast_alt0_cyber_rf: bool = True
    alt0_abs_tol_m: float = 0.05

    # v3.2 Origin-invariant C-UAS physical domain gate (alt_m, horiz_dist_m, trusted speed)
    enable_domain_gate: bool = False
    domain_max_range_m: float = 5_000.0
    domain_min_alt_m: float = -50.0
    domain_max_alt_m: float = 1_000.0
    domain_max_speed_mps: float = 60.0

    # v3.2 Rich-attribute exact deduplication & consecutive frozen-hold R-inflation
    enable_exact_dedup: bool = True
    exact_dedup_pos_decimals: int = 2
    exact_dedup_time_decimals: int = 3
    enable_frozen_hold_tagging: bool = True
    frozen_hold_eps_m: float = 0.05
    frozen_hold_r_inflation: float = 9.0

    # Static clutter map (Pass B: episode-isolated 3D stationary radar voxels)
    enable_static_clutter_map: bool = True
    clutter_cell_size_m: float = 15.0
    clutter_alt_cell_size_m: float = 25.0
    clutter_min_hits: int = 25
    clutter_whitelist_min_hits: int = 2
    clutter_min_timespan_s: float = 30.0
    clutter_max_speed_mps: float = 1.2
    clutter_max_pos_std_m: float = 6.0
    clutter_uas_exemption_min_frac: float = 0.60
    clutter_uas_exemption_min_conf: float = 0.50

    # Initiation & clutter prior thresholds
    block_init_clutter_prior: float = 0.65
    block_home_initiation: bool = True
    block_bird_initiation: bool = True

    # v3.2 Pass C: Dual-criterion utility-aware outlier pruning
    enable_utility_pruning: bool = False
    utility_k_nn: int = 10
    utility_v_ref_mps: float = 12.0
    utility_iso_min_dist_m: float = 250.0
    utility_iso_quantile: float = 0.98
    utility_corridor_dt_s: float = 5.0
    utility_corridor_vmax_mps: float = 45.0
    utility_corridor_vu_max_mps: float = 15.0
    utility_corridor_d0_m: float = 65.0
    utility_corridor_u0_m: float = 60.0
    utility_min_corridor_neighbors: int = 2


@dataclass
class PreprocessReport:
    input_events: int = 0
    output_events: int = 0
    dropped_counts: Dict[str, int] = field(default_factory=dict)
    msl_adjusted_events: int = 0
    sensor_msl_adjusted_events: int = 0
    agl_adjusted_events: int = 0
    agl_sensor_adjusted_events: int = 0
    msl_target_skipped_inconsistent_events: int = 0
    geoid_undulation_used_m: float = 0.0
    geoid_resolution_source: str = "disabled"
    static_clutter_cells: int = 0
    static_clutter_flagged_events: int = 0
    home_flagged_events: int = 0
    blocked_init_events: int = 0
    per_file_swap_repaired_events: int = 0
    const_range_downgraded_events: int = 0
    alt0_downcast_pos2d_events: int = 0
    exact_duplicates_removed: int = 0
    frozen_holds_tagged: int = 0
    domain_gate_stats: Dict[str, int] = field(default_factory=dict)
    utility_pruning_stats: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _clone_measurement(m: CanonicalMeasurement) -> CanonicalMeasurement:
    """Copy CanonicalMeasurement while cloning mutable numeric arrays, flags, and top-level metadata dict."""
    c = copy.copy(m)
    c.z = m.z.copy()
    c.sensor_lla = m.sensor_lla.copy()
    c.sensor_neu = m.sensor_neu.copy()
    c.R = m.R.copy() if m.R is not None else None
    c.reported_stds = m.reported_stds.copy() if m.reported_stds is not None else None
    c.preprocess_flags = list(m.preprocess_flags)
    c.metadata = dict(m.metadata) if m.metadata else {}
    return c


def _sort_measurements_episode_chronological(events: List[CanonicalMeasurement]) -> None:
    """Sort chronologically while preserving episode isolation when episode provenance is present."""
    has_ep = any((ev.scenario_id is not None or ev.iteration_id is not None) for ev in events)
    if has_ep:
        events.sort(
            key=lambda ev: (
                ev.scenario_id is None,
                ev.scenario_id or 0,
                ev.iteration_id is None,
                ev.iteration_id or 0,
                ev.timestamp_ns,
            )
        )
    else:
        events.sort(key=lambda ev: ev.timestamp_ns)


def normalize_friendly_serial(val: Any) -> str:
    """Trim leading/trailing whitespace, quotes, and float .0 artifacts from FriendDroneList serials."""
    if val is None or isinstance(val, bool):
        return ""
    s = str(val).strip().strip("'\"").strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return ""
    # Strip trailing Excel float '.0' on numeric or alphanumeric serials (e.g. '1748FEV2HL7824051124.0')
    if re.search(r"[A-Za-z0-9]{4,}\.0+$", s):
        s = re.sub(r"\.0+$", "", s).strip()
    return s


def _stage2_normalize_friendly_serial(val: Any) -> Optional[str]:
    """
    Stage 2 -> Stage 3 bridge helper returning uppercase normalized serial (or None for
    empty, <4-char, or placeholder tokens such as 'Unknown' / 'Not Applicable').
    """
    s = normalize_friendly_serial(val)
    if not s or len(s) < 4 or s.lower() in {
        "unknown",
        "not applicable",
        "n/a",
        "na",
        "none",
        "null",
        "nan",
        "-",
    }:
        return None
    return s.upper()


def normalize_friend_drone_rows(rows_or_df: Any) -> List[Dict[str, str]]:
    """
    Normalize FriendDroneList Excel/dict records by stripping header and cell whitespace
    (handling e.g. 'Serial Number ' and '1748FEV2HL7824051124 ' in Scenario 2 Friendly(Blue)UAS.xlsx).
    """
    if rows_or_df is None:
        return []
    records: Iterable[Dict[Any, Any]]
    if hasattr(rows_or_df, "to_dict"):
        records = rows_or_df.to_dict(orient="records")
    else:
        records = rows_or_df

    normalized: List[Dict[str, str]] = []
    for rec in records:
        clean_rec: Dict[str, str] = {}
        serial_val = ""
        model_val = ""
        proto_val = ""
        band_val = ""
        for k_raw, v_raw in rec.items():
            if k_raw is None or v_raw is None:
                continue
            v_str = str(v_raw).strip()
            if not v_str or v_str.lower() == "nan":
                continue
            k_norm = re.sub(r"\s+", " ", str(k_raw).strip().lower())
            clean_rec[str(k_raw).strip()] = v_str
            if "serial" in k_norm:
                serial_val = normalize_friendly_serial(v_str)
            elif any(tok in k_norm for tok in ("model", "manufacturer", "drone", "uav", "type")):
                model_val = v_str
            elif "protocol" in k_norm or "link" in k_norm:
                proto_val = v_str
            elif "freq" in k_norm or "band" in k_norm:
                band_val = v_str
        if serial_val:
            clean_rec["serial_number"] = serial_val
        if model_val:
            clean_rec["uav_model"] = model_val
        if proto_val:
            clean_rec["protocol"] = proto_val
        if band_val:
            clean_rec["signal_frequency_band"] = band_val
        if clean_rec:
            normalized.append(clean_rec)
    return normalized


def trust_reported_velocity(meas: CanonicalMeasurement) -> bool:
    """
    Return False for sensors with verified bogus velocity fields (such as Charlie_VKYY
    reporting speed = 0.0 m/s across moving targets from 52 m to 1,822 m).
    """
    if meas.metadata and meas.metadata.get("trust_reported_velocity") is False:
        return False
    sid = meas.sensor_id.strip().upper() if meas.sensor_id else ""
    cid = meas.canonical_sensor_id.strip().upper() if meas.canonical_sensor_id else ""
    return (sid not in UNTRUSTED_VELOCITY_SENSORS) and (cid not in UNTRUSTED_VELOCITY_SENSORS)


def _is_null_island_lla(lla: np.ndarray) -> bool:
    if lla.size < 2 or not np.all(np.isfinite(lla[:2])):
        return False
    return abs(float(lla[0])) < 1e-4 and abs(float(lla[1])) < 1e-4


def _handle_null_sensor_pose_on_absolute_target(meas: CanonicalMeasurement) -> None:
    """
    Preserve valid target LLA/NEU rows on sensors that report (0, 0, 0) sensor_location
    (Charlie_VKYY in S2/I1 & S3/I2, Echo_QTVS in S3/I3) by clearing Null-Island sensor_neu
    to NaN on non-sensor-relative modalities.
    """
    if meas.meas_type not in _CARTESIAN_POS_MEAS_TYPES:
        return
    cid = meas.canonical_sensor_id.strip().upper() if meas.canonical_sensor_id else ""
    sid = meas.sensor_id.strip().upper() if meas.sensor_id else ""
    is_null_lla = _is_null_island_lla(meas.sensor_lla)
    is_far_corrupted_neu = (
        meas.sensor_neu.size == 3
        and np.all(np.isfinite(meas.sensor_neu))
        and (
            float(np.hypot(meas.sensor_neu[0], meas.sensor_neu[1])) > 500_000.0
            or abs(float(meas.sensor_neu[2])) > 50_000.0
        )
    )
    if is_null_lla or ((cid in ALLOW_NULL_POSE_SENSORS or sid in ALLOW_NULL_POSE_SENSORS) and is_far_corrupted_neu):
        meas.sensor_lla = np.full(3, np.nan, dtype=np.float64)
        meas.sensor_neu = np.full(3, np.nan, dtype=np.float64)
        if "null_sensor_pose_ignored" not in meas.preprocess_flags:
            meas.preprocess_flags.append("null_sensor_pose_ignored")


def resolve_measurement_alt_m(
    meas: CanonicalMeasurement,
    frame: Optional[LocalNEUFrame] = None,
) -> Optional[float]:
    """
    Compute origin-invariant WGS 84 ellipsoidal target altitude alt_m (meters).
    Caches result in meas.metadata['alt_m'].
    """
    if meas.metadata and "alt_m" in meas.metadata and meas.metadata["alt_m"] is not None:
        try:
            val = float(meas.metadata["alt_m"])
            if np.isfinite(val):
                return val
        except (TypeError, ValueError):
            pass

    mt = meas.meas_type
    alt_m: Optional[float] = None
    if mt in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D):
        if meas.z.size >= 3 and np.all(np.isfinite(meas.z[:3])):
            if frame is not None:
                lla = np.asarray(
                    frame.neu_to_lla(np.array([float(meas.z[0]), float(meas.z[1]), float(meas.z[2])], dtype=np.float64)),
                    dtype=np.float64,
                ).ravel()
                alt_m = float(lla[2])
            else:
                alt_m = float(meas.z[2])
    elif mt == MeasurementType.SPHERICAL_3D:
        if (
            meas.z.size >= 3
            and np.all(np.isfinite(meas.z[:3]))
            and meas.sensor_neu.size == 3
            and np.all(np.isfinite(meas.sensor_neu))
        ):
            rng, az, el = float(meas.z[0]), float(meas.z[1]), float(meas.z[2])
            r_h = rng * math.cos(el)
            pn = float(meas.sensor_neu[0]) + r_h * math.cos(az)
            pe = float(meas.sensor_neu[1]) + r_h * math.sin(az)
            pu = float(meas.sensor_neu[2]) + rng * math.sin(el)
            if frame is not None:
                lla = np.asarray(frame.neu_to_lla(np.array([pn, pe, pu], dtype=np.float64)), dtype=np.float64).ravel()
                alt_m = float(lla[2])
            elif meas.sensor_lla.size == 3 and np.isfinite(meas.sensor_lla[2]):
                alt_m = float(meas.sensor_lla[2]) + rng * math.sin(el)
            else:
                alt_m = pu

    if alt_m is not None and np.isfinite(alt_m):
        if meas.metadata is None:
            meas.metadata = {}
        meas.metadata["alt_m"] = float(alt_m)
        return float(alt_m)
    return None


def _is_cyber_or_rf_for_alt0(meas: CanonicalMeasurement) -> bool:
    cid = meas.canonical_sensor_id.strip().upper() if meas.canonical_sensor_id else ""
    sid = meas.sensor_id.strip().upper() if meas.sensor_id else ""
    if cid in ALT0_DOWNCAST_SENSORS or sid in ALT0_DOWNCAST_SENSORS:
        return True
    mod = meas.modality.upper() if meas.modality else ""
    return ("RADAR" not in mod) and any(tok in mod for tok in ("CYBER", "PASSIVE-RF", "JAMMER", "UTM"))


def _maybe_downcast_alt0_cyber_rf_in_place(
    meas: CanonicalMeasurement,
    frame: Optional[LocalNEUFrame],
    alt0_abs_tol_m: float = 0.05,
) -> bool:
    """
    Downcast 2D-effective Cyber/RF detections with location_z == 0.0 (MMJJ, IKJX, partial STUG)
    to MeasurementType.POS_2D so scarce horizontal fixes and metadata survive lower-altitude
    filtering without pulling 3D track heights toward 0 m ellipsoidal height.
    """
    if meas.meas_type not in (
        MeasurementType.POS_3D,
        MeasurementType.POS_3D_VEL_3D,
        MeasurementType.POS_3D_VEL_2D,
    ):
        return False
    if not _is_cyber_or_rf_for_alt0(meas):
        return False
    if _has_flag_prefix(meas.preprocess_flags, "msl_to_wgs84"):
        return False

    raw_alt = None
    if meas.metadata and "raw_alt_m" in meas.metadata:
        try:
            raw_alt = float(meas.metadata["raw_alt_m"])
        except (TypeError, ValueError):
            raw_alt = None
    alt_m = raw_alt if (raw_alt is not None and np.isfinite(raw_alt)) else resolve_measurement_alt_m(meas, frame)
    if alt_m is None or abs(alt_m) > alt0_abs_tol_m:
        return False

    if meas.metadata is None:
        meas.metadata = {}
    meas.metadata["alt0_sentinel_downcast"] = True
    meas.metadata["orig_meas_type"] = meas.meas_type.value
    if meas.meas_type in (MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D) and meas.z.size >= 5:
        meas.metadata["preserved_vel_ne_mps"] = [float(meas.z[3]), float(meas.z[4])]

    meas.meas_type = MeasurementType.POS_2D
    meas.z = meas.z[:2].copy()
    if meas.R is not None:
        meas.R = meas.R[:2, :2].copy() if (meas.R.ndim == 2 and meas.R.shape[0] >= 2 and meas.R.shape[1] >= 2) else None
    if meas.reported_stds is not None:
        meas.reported_stds = meas.reported_stds[:2].copy() if meas.reported_stds.size >= 2 else None
    if "alt0_cyber_rf_downcast_pos2d" not in meas.preprocess_flags:
        meas.preprocess_flags.append("alt0_cyber_rf_downcast_pos2d")
    return True


def _rescue_radians_lla_in_place(
    measurements: Sequence[CanonicalMeasurement],
    frame: Optional[LocalNEUFrame],
) -> int:
    """
    Detect and repair LLA measurements whose coord_system specifies radians
    (e.g. LOCATION_COORDINATE_SYSTEM_LAT_LNG_RAD_M on Delta_EGOI) but were
    projected into LocalNEUFrame using raw radian values as degrees.
    """
    if frame is None or not measurements:
        return 0

    lat0 = float(frame.origin_lat_deg)
    lon0 = float(frame.origin_lon_deg)
    rad_lat_lim = 0.5 * math.pi + 1e-4
    rad_lon_lim = math.pi + 1e-4

    groups: Dict[Tuple[Optional[int], Optional[int], str], List[CanonicalMeasurement]] = defaultdict(list)
    for m in measurements:
        if "radians_lla_repaired" in m.preprocess_flags:
            continue
        cs_u = str(m.coord_system or "").upper()
        if not cs_u or not _RAD_COORD_SYS_RE.search(cs_u):
            continue
        if any(tok in cs_u for tok in ("RANGE", "AZIMUTH", "BEARING", "POLAR", "SPHERICAL")):
            continue
        src_file = str(m.metadata.get("source_file", "")).strip() if m.metadata else ""
        key_str = src_file or (
            f"{(m.team or '').strip().upper()}_"
            f"{(m.canonical_sensor_id or m.sensor_id or '').strip().upper()}_"
            f"{m.meas_type.value}"
        )
        groups[(m.scenario_id, m.iteration_id, key_str)].append(m)

    repaired_events = 0
    for _, grp in groups.items():
        # 1. Sensor poses (check against origin in both direct and swapped radian->deg order)
        pose_records: List[Tuple[CanonicalMeasurement, float, float, float]] = []
        for m in grp:
            if (
                "radians_sensor_lla_repaired" not in m.preprocess_flags
                and m.sensor_lla.size == 3
                and np.all(np.isfinite(m.sensor_lla))
                and not _is_null_island_lla(m.sensor_lla)
            ):
                s_la, s_lo, s_al = float(m.sensor_lla[0]), float(m.sensor_lla[1]), float(m.sensor_lla[2])
                if abs(s_la) <= rad_lat_lim and abs(s_lo) <= rad_lon_lim:
                    pose_records.append((m, s_la, s_lo, s_al))

        if pose_records:
            s_la_arr = np.asarray([r[1] for r in pose_records], dtype=np.float64)
            s_lo_arr = np.asarray([r[2] for r in pose_records], dtype=np.float64)
            med_la, med_lo = float(np.median(s_la_arr)), float(np.median(s_lo_arr))
            med_d_orig = math.hypot(med_la - lat0, med_lo - lon0)
            med_deg_la, med_deg_lo = math.degrees(med_la), math.degrees(med_lo)
            med_d_deg = min(
                math.hypot(med_deg_la - lat0, med_deg_lo - lon0),
                math.hypot(med_deg_lo - lat0, med_deg_la - lon0),
            )
            if med_d_orig > 1.0 and med_d_deg < 5.0 and med_d_deg < 0.25 * med_d_orig:
                for m, s_la, s_lo, s_al in pose_records:
                    new_s_la = math.degrees(s_la)
                    new_s_lo = math.degrees(s_lo)
                    m.sensor_lla = np.array([new_s_la, new_s_lo, s_al], dtype=np.float64)
                    m.sensor_neu = np.asarray(
                        frame.lla_to_neu(new_s_la, new_s_lo, s_al), dtype=np.float64
                    ).ravel()
                    if "radians_sensor_lla_repaired" not in m.preprocess_flags:
                        m.preprocess_flags.append("radians_sensor_lla_repaired")

        # 2. Target LLA coordinates
        tgt_records: List[Tuple[CanonicalMeasurement, float, float, float]] = []
        for m in grp:
            if m.meas_type not in _CARTESIAN_POS_MEAS_TYPES or m.z.size < 2 or not np.all(np.isfinite(m.z[:2])):
                continue
            if m.metadata and "raw_lat_deg" in m.metadata and "raw_lon_deg" in m.metadata:
                la_t = float(m.metadata["raw_lat_deg"])
                lo_t = float(m.metadata["raw_lon_deg"])
                al_t = float(m.metadata.get("raw_alt_m", frame.origin_alt_m))
                if _has_flag_prefix(m.preprocess_flags, "msl_to_wgs84"):
                    al_t += float(m.metadata.get("msl_undulation_applied_m", 0.0))
                if _has_flag_prefix(m.preprocess_flags, "agl_to_wgs84"):
                    al_t += float(m.metadata.get("agl_to_wgs84_applied_m", 0.0))
            else:
                u_tmp = (
                    float(m.z[2])
                    if (m.meas_type != MeasurementType.POS_2D and m.z.size >= 3 and np.isfinite(m.z[2]))
                    else 0.0
                )
                lla_ing = np.asarray(
                    frame.neu_to_lla(np.array([float(m.z[0]), float(m.z[1]), u_tmp], dtype=np.float64)),
                    dtype=np.float64,
                ).ravel()
                la_t, lo_t, al_t = float(lla_ing[0]), float(lla_ing[1]), float(lla_ing[2])
            if np.isfinite(la_t) and np.isfinite(lo_t) and abs(la_t) <= rad_lat_lim and abs(lo_t) <= rad_lon_lim:
                tgt_records.append((m, la_t, lo_t, al_t))

        if not tgt_records:
            continue

        la_arr = np.asarray([r[1] for r in tgt_records], dtype=np.float64)
        lo_arr = np.asarray([r[2] for r in tgt_records], dtype=np.float64)
        med_t_la, med_t_lo = float(np.median(la_arr)), float(np.median(lo_arr))
        med_d_orig = math.hypot(med_t_la - lat0, med_t_lo - lon0)
        med_deg_la, med_deg_lo = math.degrees(med_t_la), math.degrees(med_t_lo)
        med_d_deg = min(
            math.hypot(med_deg_la - lat0, med_deg_lo - lon0),
            math.hypot(med_deg_lo - lat0, med_deg_la - lon0),
        )
        whole_file_rad = (med_d_orig > 1.0 and med_d_deg < 5.0 and med_d_deg < 0.25 * med_d_orig)

        for m, la_t, lo_t, al_t in tgt_records:
            d_orig = math.hypot(la_t - lat0, lo_t - lon0)
            deg_la, deg_lo = math.degrees(la_t), math.degrees(lo_t)
            d_deg = min(
                math.hypot(deg_la - lat0, deg_lo - lon0),
                math.hypot(deg_lo - lat0, deg_la - lon0),
            )
            if whole_file_rad or (d_orig > 1.0 and d_deg < 5.0 and d_deg < 0.25 * d_orig):
                fixed_neu = np.asarray(frame.lla_to_neu(deg_la, deg_lo, al_t), dtype=np.float64).ravel()
                m.z[0] = fixed_neu[0]
                m.z[1] = fixed_neu[1]
                if m.meas_type != MeasurementType.POS_2D and m.z.size >= 3:
                    m.z[2] = fixed_neu[2]
                if m.metadata is None:
                    m.metadata = {}
                m.metadata["raw_lat_deg"] = deg_la
                m.metadata["raw_lon_deg"] = deg_lo
                m.metadata["alt_m"] = float(al_t)
                if m.R is not None or m.reported_stds is not None:
                    # Drop potentially radian-scaled covariance so calibration/defaults apply safely
                    m.R = None
                    m.reported_stds = None
                    if "radians_lla_R_cleared" not in m.preprocess_flags:
                        m.preprocess_flags.append("radians_lla_R_cleared")
                if "radians_lla_repaired" not in m.preprocess_flags:
                    m.preprocess_flags.append("radians_lla_repaired")
                repaired_events += 1

    return repaired_events
    

def rescue_mirror_swap_by_file(
    measurements: Sequence[CanonicalMeasurement],
    frame: Optional[LocalNEUFrame],
    *,
    force_swap: bool = False,
) -> int:
    """
    Per-file mirror-swap consensus repair (v3.2):
    Evaluates (lat, lon) <-> (lon, lat) discrepancy per (episode, file/sensor_channel).
    Whenever file-median distance satisfies med_d_orig > 1.0 deg and med_d_swap < 1.0 deg
    (or force_swap=True), swaps the ENTIRE file atomically so far-field tracks (1.0-2.7 deg
    from origin) stay unified with local detections in the same file.
    Mutates cloned measurements in place and returns count of swapped target/pose events.
    """
    if frame is None or not measurements:
        return 0

    lat0 = float(frame.origin_lat_deg)
    lon0 = float(frame.origin_lon_deg)
    groups: Dict[Tuple[Optional[int], Optional[int], str], List[CanonicalMeasurement]] = defaultdict(list)
    for m in measurements:
        src_file = str(m.metadata.get("source_file", "")).strip() if m.metadata else ""
        key_str = src_file or f"{(m.team or '').strip().upper()}_{(m.canonical_sensor_id or m.sensor_id or '').strip().upper()}_{m.meas_type.value}"
        groups[(m.scenario_id, m.iteration_id, key_str)].append(m)

    swapped_events = 0
    for _, grp in groups.items():
        # 1. Sensor poses per file
        pose_indices: List[int] = []
        s_lats: List[float] = []
        s_lons: List[float] = []
        for idx, m in enumerate(grp):
            if m.sensor_lla.size == 3 and np.all(np.isfinite(m.sensor_lla)) and not _is_null_island_lla(m.sensor_lla):
                pose_indices.append(idx)
                s_lats.append(float(m.sensor_lla[0]))
                s_lons.append(float(m.sensor_lla[1]))
        if pose_indices:
            s_la_arr = np.asarray(s_lats, dtype=np.float64)
            s_lo_arr = np.asarray(s_lons, dtype=np.float64)
            med_la, med_lo = float(np.median(s_la_arr)), float(np.median(s_lo_arr))
            med_d_orig = math.hypot(med_la - lat0, med_lo - lon0)
            med_d_swap = math.hypot(med_lo - lat0, med_la - lon0)
            whole_pose_swap = force_swap or (med_d_orig > 1.0 and med_d_swap < 1.0)
            for k_p, idx in enumerate(pose_indices):
                m = grp[idx]
                la_p, lo_p, al_p = float(m.sensor_lla[0]), float(m.sensor_lla[1]), float(m.sensor_lla[2])
                if not (abs(lo_p) <= 90.0 and abs(la_p) <= 180.0):
                    continue
                d_orig = math.hypot(la_p - lat0, lo_p - lon0)
                d_swap = math.hypot(lo_p - lat0, la_p - lon0)
                if whole_pose_swap or (d_orig > 1.0 and d_swap < 5.0 and d_swap < 0.25 * d_orig):
                    m.sensor_lla = np.array([lo_p, la_p, al_p], dtype=np.float64)
                    m.sensor_neu = np.asarray(frame.lla_to_neu(lo_p, la_p, al_p), dtype=np.float64).ravel()
                    if "per_file_sensor_mirror_swap_repaired" not in m.preprocess_flags:
                        m.preprocess_flags.append("per_file_sensor_mirror_swap_repaired")

        # 2. Target LLA/Cartesian coordinates per file
        tgt_records: List[Tuple[int, float, float, float]] = []
        for idx, m in enumerate(grp):
            if m.meas_type not in _CARTESIAN_POS_MEAS_TYPES or m.z.size < 2 or not np.all(np.isfinite(m.z[:2])):
                continue
            if m.metadata and "raw_lat_deg" in m.metadata and "raw_lon_deg" in m.metadata:
                la_t = float(m.metadata["raw_lat_deg"])
                lo_t = float(m.metadata["raw_lon_deg"])
                al_t = float(m.metadata.get("raw_alt_m", frame.origin_alt_m))
                if _has_flag_prefix(m.preprocess_flags, "msl_to_wgs84"):
                    al_t += float(m.metadata.get("msl_undulation_applied_m", 0.0))
                if _has_flag_prefix(m.preprocess_flags, "agl_to_wgs84"):
                    al_t += float(m.metadata.get("agl_to_wgs84_applied_m", 0.0))
            else:
                u_tmp = float(m.z[2]) if (m.meas_type != MeasurementType.POS_2D and m.z.size >= 3 and np.isfinite(m.z[2])) else 0.0
                lla_ing = np.asarray(
                    frame.neu_to_lla(np.array([float(m.z[0]), float(m.z[1]), u_tmp], dtype=np.float64)),
                    dtype=np.float64,
                ).ravel()
                la_t, lo_t, al_t = float(lla_ing[0]), float(lla_ing[1]), float(lla_ing[2])
            if np.isfinite(la_t) and np.isfinite(lo_t):
                tgt_records.append((idx, la_t, lo_t, al_t))

        if not tgt_records:
            continue
        la_arr = np.asarray([r[1] for r in tgt_records], dtype=np.float64)
        lo_arr = np.asarray([r[2] for r in tgt_records], dtype=np.float64)
        med_t_la = float(np.median(la_arr))
        med_t_lo = float(np.median(lo_arr))
        med_d_orig = math.hypot(med_t_la - lat0, med_t_lo - lon0)
        med_d_swap = math.hypot(med_t_lo - lat0, med_t_la - lon0)
        whole_file_swap = force_swap or (med_d_orig > 1.0 and med_d_swap < 1.0)

        for idx, la_t, lo_t, al_t in tgt_records:
            if not (abs(lo_t) <= 90.0 and abs(la_t) <= 180.0):
                continue
            d_orig = math.hypot(la_t - lat0, lo_t - lon0)
            d_swap = math.hypot(lo_t - lat0, la_t - lon0)
            if whole_file_swap or (d_orig > 1.0 and d_swap < 5.0 and d_swap < 0.25 * d_orig):
                m = grp[idx]
                fixed_neu = np.asarray(frame.lla_to_neu(lo_t, la_t, al_t), dtype=np.float64).ravel()
                m.z[0] = fixed_neu[0]
                m.z[1] = fixed_neu[1]
                if m.meas_type != MeasurementType.POS_2D and m.z.size >= 3:
                    m.z[2] = fixed_neu[2]
                if m.metadata is None:
                    m.metadata = {}
                m.metadata["alt_m"] = float(al_t)
                if "raw_lat_deg" in m.metadata and "raw_lon_deg" in m.metadata:
                    m.metadata["raw_lat_deg"], m.metadata["raw_lon_deg"] = lo_t, la_t
                flag = "per_file_mirror_swap_repaired" if whole_file_swap else "swapped_target_lat_lon_repaired"
                if flag not in m.preprocess_flags:
                    m.preprocess_flags.append(flag)
                swapped_events += 1

    return swapped_events


def _downgrade_placeholder_const_range_cameras_in_place(
    measurements: Sequence[CanonicalMeasurement],
    cfg: PreprocessConfig,
) -> int:
    """
    Detect placeholder constant-range camera/polar streams (e.g. Alpha_NJQL @ 1.00 m,
    Delta_FGIX / Charlie_FGIX @ 200.00 m) via max(r) <= 1.01 m or (N >= 5 and std(r) < 1e-3 m).
    Strips bogus range and downgrades to angle-only MeasurementType.BEARING_1D while preserving
    azimuth, elevation (in metadata['elevation_rad']), and SAPIENT taxonomy.
    """
    groups: Dict[Tuple[Optional[int], Optional[int], str], List[CanonicalMeasurement]] = defaultdict(list)
    for m in measurements:
        if m.meas_type in (MeasurementType.SPHERICAL_3D, MeasurementType.POLAR_2D) and m.z.size >= 2:
            if np.isfinite(m.z[0]) and np.isfinite(m.z[1]):
                src = str(m.metadata.get("source_file", "")).strip() if m.metadata else ""
                k_str = src or f"{(m.team or '').strip().upper()}_{(m.canonical_sensor_id or m.sensor_id or '').strip().upper()}"
                groups[(m.scenario_id, m.iteration_id, k_str)].append(m)

    downgraded = 0
    for _, grp in groups.items():
        rngs = np.asarray([float(m.z[0]) for m in grp], dtype=np.float64)
        is_placeholder = (
            float(np.max(rngs)) <= cfg.const_range_max_placeholder_m
            or (rngs.size >= cfg.const_range_min_group_size and float(np.std(rngs)) < cfg.const_range_std_tol_m)
        )
        if not is_placeholder:
            continue

        for m in grp:
            orig_mt = m.meas_type
            az_rad = float(m.z[1])
            if m.metadata is None:
                m.metadata = {}
            m.metadata["placeholder_range_m"] = float(m.z[0])
            m.metadata["downgraded_from"] = orig_mt.value
            if orig_mt == MeasurementType.SPHERICAL_3D and m.z.size >= 3 and np.isfinite(m.z[2]):
                m.metadata["elevation_rad"] = float(m.z[2])
            if m.R is not None and m.R.ndim == 2 and m.R.shape[0] >= 2 and m.R.shape[1] >= 2:
                az_var = float(m.R[1, 1])
                m.R = np.array([[az_var]], dtype=np.float64) if (np.isfinite(az_var) and az_var > 0.0) else None
            else:
                m.R = None
            if m.reported_stds is not None and m.reported_stds.size >= 2:
                az_std = float(m.reported_stds[1])
                m.reported_stds = np.array([az_std], dtype=np.float64) if (np.isfinite(az_std) and az_std > 0.0) else None
            else:
                m.reported_stds = None

            m.meas_type = MeasurementType.BEARING_1D
            m.z = np.array([az_rad], dtype=np.float64)
            m.can_initiate = False
            if "placeholder_const_range_downgraded" not in m.preprocess_flags:
                m.preprocess_flags.append("placeholder_const_range_downgraded")
            downgraded += 1

    return downgraded


def _measurement_attribute_richness(meas: CanonicalMeasurement) -> Tuple[int, float]:
    """Score attribute completeness so exact deduplication retains the richest row."""
    score = 0
    lbl, cls_conf = _extract_primary_classification(meas.raw_classification, meas.metadata)
    if lbl not in ("unknown", "other", ""):
        score += 4
    if meas.raw_classification and str(meas.raw_classification).strip():
        score += 2
    if meas.metadata:
        for k in ("serialNumber", "serial_number", "uavModel", "uav_model", "protocol", "frequencyBand", "centerFrequency", "objectInfo", "trackInfo"):
            v = meas.metadata.get(k)
            if v is not None and str(v).strip() and str(v).strip().lower() not in ("unknown", "nan", "none"):
                score += 2
    det_c = _normalize_confidence(meas.detection_confidence)
    conf_tiebreak = float(det_c if det_c is not None else (cls_conf if cls_conf is not None else 0.0))
    return score, conf_tiebreak


def deduplicate_exact_measurements(
    measurements: Sequence[CanonicalMeasurement],
    *,
    pos_decimals: int = 2,
    angle_decimals: int = 4,
    time_decimals: int = 3,
) -> Tuple[List[CanonicalMeasurement], int]:
    """
    Remove exact/near-exact repeat detections (default 0.01 m, 0.0001 rad = 0.0057 deg, 1 ms)
    per sensor channel, retaining the single row with the richest SAPIENT attributes / highest
    confidence. Uses finer angular rounding on BEARING_1D / POLAR_2D / SPHERICAL_3D so distinct
    camera/RF bearings within 0.57 deg (0.01 rad) are not collapsed.
    """
    if not measurements:
        return [], 0

    t0_by_ep: Dict[EpisodeKey, int] = {}
    for m in measurements:
        ep = (m.scenario_id, m.iteration_id)
        if ep not in t0_by_ep or m.timestamp_ns < t0_by_ep[ep]:
            t0_by_ep[ep] = m.timestamp_ns

    best_by_key: Dict[Tuple[Any, ...], Tuple[int, Tuple[int, float], CanonicalMeasurement]] = {}
    passthrough: List[Tuple[int, CanonicalMeasurement]] = []
    n_dups = 0

    for idx, m in enumerate(measurements):
        if m.meas_type == MeasurementType.METADATA_ONLY or m.z.size == 0 or not np.all(np.isfinite(m.z)):
            passthrough.append((idx, m))
            continue
        ep = (m.scenario_id, m.iteration_id)
        t_rel_r = round((m.timestamp_ns - t0_by_ep[ep]) * 1e-9, time_decimals)
        s_key = f"{(m.team or '').strip().upper()}_{(m.canonical_sensor_id or m.sensor_id or '').strip().upper()}"
        mt = m.meas_type
        if mt == MeasurementType.BEARING_1D:
            z0 = round(float(m.z[0]), angle_decimals)
            z1 = 0.0
            z2 = 0.0
        elif mt == MeasurementType.POLAR_2D:
            z0 = round(float(m.z[0]), pos_decimals)
            z1 = round(float(m.z[1]), angle_decimals) if m.z.size >= 2 else 0.0
            z2 = 0.0
        elif mt == MeasurementType.SPHERICAL_3D:
            z0 = round(float(m.z[0]), pos_decimals)
            z1 = round(float(m.z[1]), angle_decimals) if m.z.size >= 2 else 0.0
            z2 = round(float(m.z[2]), angle_decimals) if m.z.size >= 3 else 0.0
        else:
            z0 = round(float(m.z[0]), pos_decimals)
            z1 = round(float(m.z[1]), pos_decimals) if m.z.size >= 2 else 0.0
            z2 = round(float(m.z[2]), pos_decimals) if (mt != MeasurementType.POS_2D and m.z.size >= 3) else 0.0
        key = (ep[0], ep[1], s_key, mt.value, z0, z1, z2, t_rel_r)

        rich = _measurement_attribute_richness(m)
        prev = best_by_key.get(key)
        if prev is None:
            best_by_key[key] = (idx, rich, m)
        else:
            n_dups += 1
            if rich > prev[1]:
                best_by_key[key] = (prev[0], rich, m)

    merged: List[Tuple[int, CanonicalMeasurement]] = passthrough + [
        (entry[0], entry[2]) for entry in best_by_key.values()
    ]
    merged.sort(key=lambda item: item[0])
    return [item[1] for item in merged], n_dups


def apply_domain_gate(
    measurements: Sequence[CanonicalMeasurement],
    *,
    frame: Optional[LocalNEUFrame] = None,
    max_range_m: Optional[float] = 5_000.0,
    min_alt_m: Optional[float] = -50.0,
    max_alt_m: Optional[float] = 1_000.0,
    max_speed_mps: Optional[float] = 60.0,
    downcast_alt0_cyber_rf: bool = True,
    alt0_abs_tol_m: float = 0.05,
) -> Tuple[List[CanonicalMeasurement], Dict[str, int]]:
    """
    Origin-invariant C-UAS physical domain gate (v3.2):
    Drops commercial airliners, >5 km background radar scatter, and subterranean multipath
    using horizontal range, absolute WGS 84 altitude alt_m (invariant to episode h0), and
    trusted velocity (skipping Charlie_VKYY 0.0 m/s), while rescuing alt_m == 0.0 Cyber/RF
    anchors by downcasting them vertically to MeasurementType.POS_2D.
    """
    stats: Dict[str, int] = {
        "dropped_range": 0,
        "dropped_alt_low": 0,
        "dropped_alt_high": 0,
        "dropped_speed": 0,
        "downcast_alt0_pos2d": 0,
        "dropped_any": 0,
    }
    if not measurements:
        return [], stats

    kept: List[CanonicalMeasurement] = []
    for orig in measurements:
        m = _clone_measurement(orig)
        _handle_null_sensor_pose_on_absolute_target(m)
        if downcast_alt0_cyber_rf and _maybe_downcast_alt0_cyber_rf_in_place(m, frame, alt0_abs_tol_m=alt0_abs_tol_m):
            stats["downcast_alt0_pos2d"] += 1

        mt = m.meas_type
        if mt in (MeasurementType.METADATA_ONLY, MeasurementType.BEARING_1D) or m.z.size == 0:
            kept.append(m)
            continue

        drop = False
        horiz_dist: Optional[float] = None
        if mt in _CARTESIAN_POS_MEAS_TYPES and m.z.size >= 2 and np.all(np.isfinite(m.z[:2])):
            horiz_dist = float(np.hypot(m.z[0], m.z[1]))
        elif mt in (MeasurementType.SPHERICAL_3D, MeasurementType.POLAR_2D) and m.z.size >= 2:
            if m.sensor_neu.size == 3 and np.all(np.isfinite(m.sensor_neu)):
                rng, az = float(m.z[0]), float(m.z[1])
                el = float(m.z[2]) if (mt == MeasurementType.SPHERICAL_3D and m.z.size >= 3) else 0.0
                r_h = rng * math.cos(el)
                pn = float(m.sensor_neu[0] + r_h * math.cos(az))
                pe = float(m.sensor_neu[1] + r_h * math.sin(az))
                horiz_dist = math.hypot(pn, pe)

        if max_range_m is not None and max_range_m > 0.0 and horiz_dist is not None and horiz_dist > max_range_m:
            stats["dropped_range"] += 1
            drop = True

        if mt != MeasurementType.POS_2D and mt != MeasurementType.POLAR_2D:
            alt_m = resolve_measurement_alt_m(m, frame)
            if alt_m is not None:
                if min_alt_m is not None and alt_m < min_alt_m:
                    stats["dropped_alt_low"] += 1
                    drop = True
                if max_alt_m is not None and max_alt_m > 0.0 and alt_m > max_alt_m:
                    stats["dropped_alt_high"] += 1
                    drop = True

        if max_speed_mps is not None and max_speed_mps > 0.0 and trust_reported_velocity(m):
            spd = _measured_speed(m)
            if spd is not None and np.isfinite(spd) and spd > max_speed_mps:
                stats["dropped_speed"] += 1
                drop = True

        if drop:
            stats["dropped_any"] += 1
        else:
            kept.append(m)

    return kept, stats


def tag_frozen_holds(
    measurements: Sequence[CanonicalMeasurement],
    *,
    eps_m: float = 0.05,
    r_inflation: float = 9.0,
    require_object_id: bool = True,
) -> Tuple[List[CanonicalMeasurement], int]:
    """
    Tag consecutive held/frozen positions (within eps_m = 0.05 m in 3D/2D NEU) per
    (episode, sensor_key, raw_object_id) as is_frozen_hold = True and inflate R by
    r_inflation (default 9.0) instead of deleting them, preserving hovering UXYJ/STUG/ILYS
    GT recall and track liveness without over-tightening track covariance P.
    """
    if not measurements or eps_m <= 0.0:
        return [_clone_measurement(m) for m in measurements], 0

    cloned = [_clone_measurement(m) for m in measurements]
    indexed_groups: Dict[Tuple[Optional[int], Optional[int], str, str], List[int]] = defaultdict(list)

    for idx, m in enumerate(cloned):
        if m.meas_type not in _CARTESIAN_POS_MEAS_TYPES or m.z.size < 2 or not np.all(np.isfinite(m.z[:2])):
            continue
        oid = str(getattr(m, "raw_object_id", "") or "").strip()
        if not oid or oid.upper() in ("NA", "NONE", "NAN"):
            if require_object_id:
                continue
            oid = "__NO_OID__"
        s_key = f"{(m.team or '').strip().upper()}_{(m.canonical_sensor_id or m.sensor_id or '').strip().upper()}"
        indexed_groups[(m.scenario_id, m.iteration_id, s_key, oid)].append(idx)

    eps2 = eps_m * eps_m
    std_scale = math.sqrt(max(r_inflation, 1.0))
    n_tagged = 0

    for _, idxs in indexed_groups.items():
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda i: cloned[i].timestamp_ns)
        first = cloned[idxs[0]]
        last_n = float(first.z[0])
        last_e = float(first.z[1])
        last_u = float(first.z[2]) if (first.meas_type != MeasurementType.POS_2D and first.z.size >= 3) else 0.0

        for i in idxs[1:]:
            m = cloned[i]
            cur_n = float(m.z[0])
            cur_e = float(m.z[1])
            cur_u = float(m.z[2]) if (m.meas_type != MeasurementType.POS_2D and m.z.size >= 3) else 0.0
            dist2 = (cur_n - last_n) ** 2 + (cur_e - last_e) ** 2 + (cur_u - last_u) ** 2
            if dist2 <= eps2:
                already_flagged = "is_frozen_hold" in m.preprocess_flags
                if not already_flagged:
                    m.preprocess_flags.append("is_frozen_hold")
                    if m.R is not None and r_inflation > 1.0:
                        m.R = m.R * float(r_inflation)
                    if m.reported_stds is not None and r_inflation > 1.0:
                        m.reported_stds = m.reported_stds * std_scale
                if m.metadata is None:
                    m.metadata = {}
                m.metadata["is_frozen_hold"] = True
                m.metadata["r_inflation_factor"] = float(r_inflation)
                m.metadata["skip_attribute_repeat_update"] = True
                m.can_initiate = False
                n_tagged += 1
            else:
                last_n, last_e, last_u = cur_n, cur_e, cur_u

    return cloned, n_tagged


def _resolve_geoid_undulation(frame: LocalNEUFrame, cfg: PreprocessConfig) -> Tuple[float, str]:
    """
    Determine geoid undulation N = h_WGS84 - H_MSL at scenario origin.
    """
    if cfg.geoid_undulation_m is not None:
        return float(cfg.geoid_undulation_m), "manual_config"

    origin_key = (round(float(frame.origin_lat_deg), 4), round(float(frame.origin_lon_deg), 4))
    cached = _GEOID_UNDULATION_CACHE.get(origin_key)
    if cached is not None:
        return cached

    import os

    try:
        from pyproj import Transformer
        import pyproj.network as proj_net

        for vertical_crs, tag in (("EPSG:4326+5773", "pyproj_egm96"), ("EPSG:4326+3855", "pyproj_egm2008")):
            try:
                tr = Transformer.from_crs(
                    vertical_crs,
                    "EPSG:4979",
                    always_xy=True,
                    allow_ballpark=False,
                )
                _, _, h_ellip = tr.transform(frame.origin_lon_deg, frame.origin_lat_deg, 0.0)
                if np.isfinite(h_ellip):
                    res = (float(h_ellip), tag)
                    _GEOID_UNDULATION_CACHE[origin_key] = res
                    return res
            except Exception:
                continue

        env_net = os.environ.get("PROJ_NETWORK", "").strip().upper()
        if env_net != "OFF":
            prev_net_state = bool(proj_net.is_network_enabled())
            try:
                if not prev_net_state:
                    proj_net.set_network_enabled(True)
                for vertical_crs, tag in (
                    ("EPSG:4326+5773", "pyproj_egm96_network"),
                    ("EPSG:4326+3855", "pyproj_egm2008_network"),
                ):
                    try:
                        tr = Transformer.from_crs(
                            vertical_crs,
                            "EPSG:4979",
                            always_xy=True,
                            allow_ballpark=False,
                        )
                        _, _, h_ellip = tr.transform(frame.origin_lon_deg, frame.origin_lat_deg, 0.0)
                        if np.isfinite(h_ellip):
                            res = (float(h_ellip), tag)
                            _GEOID_UNDULATION_CACHE[origin_key] = res
                            return res
                    except Exception:
                        continue
            finally:
                if not prev_net_state:
                    try:
                        proj_net.set_network_enabled(False)
                    except Exception:
                        pass
    except Exception:
        pass

    if origin_key not in _GEOID_WARNED_ORIGINS:
        _GEOID_WARNED_ORIGINS.add(origin_key)
        warnings.warn(
            "Geoid undulation grid (EGM96/EGM2008) is unavailable locally/online in pyproj and "
            "geoid_undulation_m was not specified; falling back to 0.0 m. Run "
            "`projsync --file us_nga_egm96_15.tif` once or supply --geoid-undulation-m if sensors report MSL altitudes.",
            RuntimeWarning,
        )
    res_fb = (0.0, "fallback_zero_missing_proj_grid")
    _GEOID_UNDULATION_CACHE[origin_key] = res_fb
    return res_fb


def _resolve_geoid_undulation_m(frame: LocalNEUFrame, cfg: PreprocessConfig) -> float:
    val, _ = _resolve_geoid_undulation(frame, cfg)
    return val


def _is_msl_datum(datum: Optional[str]) -> bool:
    if not datum:
        return False
    cached = _MSL_DATUM_CACHE.get(datum)
    if cached is not None:
        return cached

    d_raw = datum.strip().lower()
    if any(pat.search(d_raw) for pat in _COMPILED_ELLIPSOID_PATTERNS):
        res = False
    else:
        d_norm = re.sub(r"[\s_-]+", " ", d_raw)
        res = any(pat.search(d_raw) or pat.search(d_norm) for pat in _COMPILED_MSL_PATTERNS)

    if len(_MSL_DATUM_CACHE) < 1024:
        _MSL_DATUM_CACHE[datum] = res
    return res


def _normalize_label_text(text: str) -> str:
    return re.sub(r"[\s_-]+", " ", text.strip().lower())


def _match_canonical_label(text: str) -> str:
    norm = _normalize_label_text(text)
    if not norm:
        return "unknown"
    for pat, canonical in _LABEL_MATCH_RULES:
        if pat.search(norm):
            return canonical
    return "unknown"


def _normalize_confidence(raw_conf: Any) -> Optional[float]:
    if raw_conf is None:
        return None
    try:
        val = float(raw_conf)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val) or val <= 1e-6:
        return None
    if 1.0 < val <= 100.0:
        val *= 0.01
    elif val > 100.0:
        return None
    return float(np.clip(val, 0.0, 1.0))


def _collect_classification_candidates(
    node: Any,
    parent_conf: float = 1.0,
    depth: int = 0,
) -> List[Tuple[int, float, str]]:
    out: List[Tuple[int, float, str]] = []
    if isinstance(node, list):
        for elem in node:
            out.extend(_collect_classification_candidates(elem, parent_conf=parent_conf, depth=depth))
        return out

    if isinstance(node, str):
        lbl = _match_canonical_label(node)
        if lbl != "unknown" or depth == 0:
            out.append((depth, parent_conf * 0.5, lbl))
        return out

    if isinstance(node, dict):
        lbl_raw = (
            node.get("type")
            or node.get("class")
            or node.get("classification")
            or node.get("name")
            or node.get("label")
            or ""
        )
        c_norm = _normalize_confidence(node.get("confidence", node.get("score")))
        own_conf = c_norm if c_norm is not None else 0.5
        eff_conf = parent_conf * own_conf if depth > 0 else own_conf

        sub_candidates: List[Tuple[int, float, str]] = []
        for sub_key in ("subClass", "subclass", "subClassification", "children"):
            if sub_key in node and node[sub_key]:
                sub_candidates.extend(
                    _collect_classification_candidates(node[sub_key], parent_conf=eff_conf, depth=depth + 1)
                )

        valid_subs = [sc for sc in sub_candidates if sc[2] != "unknown" and sc[1] >= 0.15]
        if valid_subs:
            out.extend(valid_subs)
        elif lbl_raw:
            out.append((depth, eff_conf, _match_canonical_label(str(lbl_raw))))
        return out

    return out


def _parse_structured_text(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        pass
    try:
        return ast.literal_eval(text)
    except Exception:
        return None


def _extract_primary_classification(
    raw_cls: Optional[str],
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Optional[float]]:
    cls_str = str(raw_cls).strip() if (raw_cls is not None and str(raw_cls).strip()) else ""
    obj_str = ""
    trk_str = ""
    if metadata:
        v_obj = metadata.get("objectInfo")
        if v_obj is not None:
            obj_str = str(v_obj).strip()
        v_trk = metadata.get("trackInfo")
        if v_trk is not None:
            trk_str = str(v_trk).strip()

    if not cls_str and not obj_str and not trk_str:
        return "unknown", None

    cache_key = (cls_str, obj_str, trk_str)
    cached = _PRIMARY_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    result: Tuple[str, Optional[float]] = ("unknown", None)
    if cls_str:
        if cls_str.startswith("[") or cls_str.startswith("{"):
            parsed = _parse_structured_text(cls_str)
            if parsed is not None:
                cands = _collect_classification_candidates(parsed)
                if cands:
                    non_unk = [c for c in cands if c[2] != "unknown"]
                    pool = non_unk if non_unk else cands
                    pool.sort(key=lambda item: (round(item[1], 4), item[0]), reverse=True)
                    _, best_conf, best_lbl = pool[0]
                    result = (best_lbl, best_conf)
            if result[0] == "unknown" and result[1] is None:
                pair_matches = re.finditer(
                    r"(?:type|class|classification|name)\s*['\"]?\s*[:=]\s*['\"]([^'\"]+)['\"]"
                    r"(?:[^}\]]*?(?:confidence|score)\s*['\"]?\s*[:=]\s*([0-9]*\.?[0-9]+))?",
                    cls_str,
                    flags=re.IGNORECASE,
                )
                fb_cands: List[Tuple[float, str]] = []
                for pm in pair_matches:
                    lbl = _match_canonical_label(pm.group(1))
                    c_val = _normalize_confidence(pm.group(2))
                    fb_cands.append((c_val if c_val is not None else 0.5, lbl))
                if fb_cands:
                    fb_cands.sort(key=lambda item: item[0], reverse=True)
                    result = (fb_cands[0][1], fb_cands[0][0])
        else:
            lbl = _match_canonical_label(cls_str)
            if lbl != "unknown":
                result = (lbl, None)

    if result[0] == "unknown":
        for fb_val in (obj_str, trk_str):
            if fb_val:
                lbl_fb, conf_fb = _extract_primary_classification(fb_val, metadata=None)
                if lbl_fb != "unknown":
                    result = (lbl_fb, conf_fb)
                    break

    if len(_PRIMARY_CLASS_CACHE) > 16384:
        _PRIMARY_CLASS_CACHE.clear()
    _PRIMARY_CLASS_CACHE[cache_key] = result
    return result


def _has_flag_prefix(flags: Iterable[str], prefix: str) -> bool:
    return any(f.startswith(prefix) for f in flags)


def _apply_msl_harmonization_in_place(
    meas: CanonicalMeasurement,
    frame: LocalNEUFrame,
    undulation_m: float,
    *,
    apply_sensor: bool = True,
    apply_target: bool = True,
) -> Tuple[bool, bool]:
    target_adj = False
    sensor_adj = False
    if abs(undulation_m) <= 1e-3:
        return target_adj, sensor_adj

    if apply_sensor and _is_msl_datum(meas.sensor_datum) and not _has_flag_prefix(meas.preprocess_flags, "sensor_msl_to_wgs84"):
        if meas.sensor_lla.size == 3 and np.all(np.isfinite(meas.sensor_lla)) and not _is_null_island_lla(meas.sensor_lla):
            if meas.metadata is None:
                meas.metadata = {}
            meas.metadata.setdefault("pre_msl_sensor_alt_m", float(meas.sensor_lla[2]))
            meas.sensor_lla[2] += undulation_m
            meas.sensor_neu = frame.lla_to_neu(
                float(meas.sensor_lla[0]),
                float(meas.sensor_lla[1]),
                float(meas.sensor_lla[2]),
            )
            sensor_adj = True
        elif meas.sensor_neu.size == 3 and np.all(np.isfinite(meas.sensor_neu)):
            if meas.metadata is None:
                meas.metadata = {}
            meas.sensor_neu[2] += undulation_m
            sensor_adj = True
        if sensor_adj:
            if meas.metadata is None:
                meas.metadata = {}
            meas.metadata["sensor_msl_undulation_applied_m"] = float(undulation_m)
            if meas.meas_type == MeasurementType.SPHERICAL_3D:
                meas.metadata.pop("alt_m", None)
            meas.sensor_datum = "WGS84_E"
            meas.preprocess_flags.append(f"sensor_msl_to_wgs84({undulation_m:+.2f}m)")

    if (
        apply_target
        and _is_msl_datum(meas.datum)
        and not _has_flag_prefix(meas.preprocess_flags, "msl_to_wgs84")
        and "alt0_cyber_rf_downcast_pos2d" not in meas.preprocess_flags
    ):
        if meas.meas_type in (
            MeasurementType.POS_3D,
            MeasurementType.POS_3D_VEL_3D,
            MeasurementType.POS_3D_VEL_2D,
        ) and meas.z.size >= 3 and np.isfinite(meas.z[2]):
            if meas.metadata is None:
                meas.metadata = {}
            if "alt_m" in meas.metadata and meas.metadata["alt_m"] is not None:
                meas.metadata.setdefault("pre_msl_alt_m", float(meas.metadata["alt_m"]))
            meas.z[2] += undulation_m
            meas.metadata["msl_undulation_applied_m"] = float(undulation_m)
            meas.metadata.pop("alt_m", None)
            meas.datum = "WGS84_E"
            meas.preprocess_flags.append(f"msl_to_wgs84({undulation_m:+.2f}m)")
            target_adj = True

    return target_adj, sensor_adj


def _channel_key_for_datum(m: CanonicalMeasurement) -> Tuple[Optional[int], Optional[int], str, str]:
    team_u = (m.team or "").strip().upper()
    canon_u = (m.canonical_sensor_id or m.sensor_id or "").strip().upper()
    return (m.scenario_id, m.iteration_id, team_u, canon_u)


def _compute_episode_site_alt_refs(
    events: Sequence[CanonicalMeasurement],
    cfg: PreprocessConfig,
    frame: Optional[LocalNEUFrame] = None,
) -> Dict[EpisodeKey, Tuple[float, int]]:
    """
    Estimate episode-local WGS 84 ground elevation from distinct stationary sensor sites
    (post sensor-MSL shift) whose altitude sits safely above typical AGL tripod heights.
    Uses the largest tight modal cluster (within +-12 m) rather than global IQR so a mix of
    backfilled origin_alt_m sites, untagged 30 m MSL sites, or rooftop/hill sensors cannot
    collapse the ground consensus. Prefers explicit non-origin-backfilled altitudes when >= 2 exist.
    Returns {episode_key: (ground_ref_alt_m, n_ref_sites)}.
    """
    origin_alt = float(frame.origin_alt_m) if frame is not None else None
    site_alts_by_ep: Dict[EpisodeKey, Dict[Tuple[str, str], List[float]]] = defaultdict(lambda: defaultdict(list))
    site_explicit_by_ep: Dict[EpisodeKey, Set[Tuple[str, str]]] = defaultdict(set)

    for m in events:
        if m.is_quarantined:
            continue
        if m.sensor_lla.size < 3 or not np.all(np.isfinite(m.sensor_lla)) or _is_null_island_lla(m.sensor_lla):
            continue
        s_alt = float(m.sensor_lla[2])
        if s_alt <= cfg.agl_max_sensor_alt_m or s_alt > 2_500.0:
            continue
        ep_k = (m.scenario_id, m.iteration_id)
        team_u = (m.team or "").strip().upper()
        canon_u = (m.canonical_sensor_id or m.sensor_id or "").strip().upper()
        if not canon_u:
            continue
        site_key = (team_u, canon_u)
        site_alts_by_ep[ep_k][site_key].append(s_alt)
        is_backfilled_origin = (origin_alt is not None) and (abs(s_alt - origin_alt) <= 1e-2)
        if not is_backfilled_origin:
            site_explicit_by_ep[ep_k].add(site_key)

    refs: Dict[EpisodeKey, Tuple[float, int]] = {}
    band_half_m = 12.0
    for ep_k, by_site in site_alts_by_ep.items():
        explicit_sites = site_explicit_by_ep.get(ep_k, set())
        pool_keys = sorted(explicit_sites) if len(explicit_sites) >= 2 else sorted(by_site.keys())
        if len(pool_keys) < 2:
            continue

        meds = np.array([float(np.median(by_site[k])) for k in pool_keys], dtype=np.float64)
        best_members: Optional[np.ndarray] = None
        best_key: Tuple[int, float, float] = (-1, -1e9, -1e9)
        for c in np.unique(meds):
            in_band = meds[np.abs(meds - c) <= band_half_m]
            n_mem = int(in_band.size)
            if n_mem < 2:
                continue
            spread = float(np.max(in_band) - np.min(in_band))
            med_val = float(np.median(in_band))
            rank = (n_mem, -spread, -med_val)
            if rank > best_key:
                best_key = rank
                best_members = in_band

        if best_members is None:
            continue
        refs[ep_k] = (float(np.median(best_members)), int(best_members.size))
    return refs


def _harmonize_agl_sensor_altitudes_in_place(
    events: Sequence[CanonicalMeasurement],
    frame: Optional[LocalNEUFrame],
    cfg: PreprocessConfig,
) -> Tuple[int, int]:
    """
    Detect and lift non-MSL sensor channels that report local AGL / mast-height elevations
    (e.g. sensor_alt = 2.0 m and negative-altitude low flights despite declaring WGS84_E,
    as seen on BRAVO_NYTF and DELTA_NYTF in S3/I3) to the episode's modal WGS 84 sibling-sensor
    ground plane. Verifies against coincident 3D detections from non-AGL WGS84_E siblings when
    available so legitimate low-elevation sites are never shifted. Ground-truth free and idempotent.
    """
    if frame is None or not events:
        return 0, 0

    ep_refs = _compute_episode_site_alt_refs(events, cfg, frame=frame)
    if not ep_refs:
        return 0, 0

    by_ch: Dict[Tuple[Optional[int], Optional[int], str, str], List[CanonicalMeasurement]] = defaultdict(list)
    ref_pts_by_ep: Dict[EpisodeKey, List[Tuple[float, float, float, float]]] = defaultdict(list)
    t0_by_ep: Dict[EpisodeKey, int] = {}

    for m in events:
        if m.is_quarantined:
            continue
        ep_k = (m.scenario_id, m.iteration_id)
        if ep_k not in t0_by_ep or m.timestamp_ns < t0_by_ep[ep_k]:
            t0_by_ep[ep_k] = m.timestamp_ns

    for m in events:
        if m.is_quarantined:
            continue
        if _has_flag_prefix(m.preprocess_flags, "agl_to_wgs84") or _has_flag_prefix(m.preprocess_flags, "sensor_agl_to_wgs84"):
            continue
        if "alt0_cyber_rf_downcast_pos2d" in m.preprocess_flags:
            continue

        if (
            not _is_msl_datum(m.datum)
            and m.meas_type in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D)
            and m.z.size >= 3
            and np.all(np.isfinite(m.z[:3]))
            and m.sensor_lla.size >= 3
            and np.all(np.isfinite(m.sensor_lla))
            and not _is_null_island_lla(m.sensor_lla)
            and float(m.sensor_lla[2]) > cfg.agl_max_sensor_alt_m
            and float(np.hypot(m.z[0], m.z[1])) <= cfg.domain_max_range_m
        ):
            ep_k = (m.scenario_id, m.iteration_id)
            alt_abs = float(frame.origin_alt_m) + float(m.z[2])
            if -50.0 <= alt_abs <= 1_200.0:
                ref_pts_by_ep[ep_k].append((float(m.z[0]), float(m.z[1]), (m.timestamp_ns - t0_by_ep[ep_k]) * 1e-9, float(m.z[2])))

        if _is_msl_datum(m.datum) or _is_msl_datum(m.sensor_datum):
            continue
        by_ch[_channel_key_for_datum(m)].append(m)

    time_scale = cfg.msl_guard_horiz_tol_m / max(cfg.msl_guard_time_tol_s, 0.1)
    trees_by_ep: Dict[EpisodeKey, Tuple[cKDTree, np.ndarray]] = {}
    for ep_k, pts in ref_pts_by_ep.items():
        if len(pts) >= 15:
            arr = np.asarray(pts, dtype=np.float64)
            trees_by_ep[ep_k] = (cKDTree(np.column_stack([arr[:, 0], arr[:, 1], time_scale * arr[:, 2]])), arr)

    search_rad = math.sqrt(2.0) * cfg.msl_guard_horiz_tol_m + 1.0
    tgt_adj_total = 0
    sns_adj_total = 0

    for (s_id, i_id, _, _), grp in by_ch.items():
        ep_k = (s_id, i_id)
        ref = ep_refs.get(ep_k)
        if ref is None:
            continue
        u_ground_ref, n_ref_sites = ref
        if n_ref_sites < 2:
            continue

        s_alts = [
            float(m.sensor_lla[2])
            for m in grp
            if m.sensor_lla.size >= 3 and np.all(np.isfinite(m.sensor_lla)) and not _is_null_island_lla(m.sensor_lla)
        ]
        if not s_alts:
            continue
        med_s_alt = float(np.median(s_alts))
        if not (-5.0 <= med_s_alt <= cfg.agl_max_sensor_alt_m):
            continue
        delta_u = u_ground_ref - med_s_alt
        if delta_u < cfg.agl_min_ground_step_m:
            continue

        tgt_3d = [
            m for m in grp
            if m.meas_type in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D)
            and m.z.size >= 3
            and np.isfinite(m.z[2])
        ]
        if len(tgt_3d) < 10:
            continue

        tgt_alts = [
            float(frame.origin_alt_m) + float(m.z[2])
            for m in tgt_3d
            if -200.0 <= (float(frame.origin_alt_m) + float(m.z[2])) <= 1_500.0
        ]
        if len(tgt_alts) < 10:
            continue

        coincident_confirmed: Optional[bool] = None
        tree_entry = trees_by_ep.get(ep_k)
        if tree_entry is not None:
            tree, ref_arr = tree_entry
            t0_ep = t0_by_ep[ep_k]
            step = max(1, len(tgt_3d) // 400)
            q_list = tgt_3d[::step]
            q_pts = np.array(
                [[float(m.z[0]), float(m.z[1]), time_scale * ((m.timestamp_ns - t0_ep) * 1e-9)] for m in q_list],
                dtype=np.float64,
            )
            nbr_lists = tree.query_ball_point(q_pts, r=search_rad)
            diffs: List[float] = []
            for m_q, nbrs in zip(q_list, nbr_lists):
                if not nbrs:
                    continue
                t_q = (m_q.timestamp_ns - t0_ep) * 1e-9
                sub = ref_arr[nbrs]
                dh = np.hypot(sub[:, 0] - float(m_q.z[0]), sub[:, 1] - float(m_q.z[1]))
                dt = np.abs(sub[:, 2] - t_q)
                ok = (dh <= cfg.msl_guard_horiz_tol_m) & (dt <= cfg.msl_guard_time_tol_s)
                if np.any(ok):
                    diffs.append(float(m_q.z[2]) - float(np.median(sub[ok, 3])))
            if len(diffs) >= cfg.msl_guard_min_matches:
                med_diff = float(np.median(diffs))
                coincident_confirmed = med_diff <= -0.50 * delta_u

        if coincident_confirmed is False:
            continue

        med_tgt_alt = float(np.median(tgt_alts))
        q10_tgt_alt = float(np.quantile(tgt_alts, 0.10))
        if coincident_confirmed is None and not (
            med_tgt_alt < (u_ground_ref - cfg.agl_min_target_below_ground_m)
            or q10_tgt_alt < (u_ground_ref - 45.0)
        ):
            continue

        for m in grp:
            if m.metadata is None:
                m.metadata = {}
            if m.sensor_lla.size == 3 and np.all(np.isfinite(m.sensor_lla)) and not _is_null_island_lla(m.sensor_lla):
                m.metadata.setdefault("pre_agl_sensor_alt_m", float(m.sensor_lla[2]))
                m.sensor_lla[2] += delta_u
                m.sensor_neu = np.asarray(
                    frame.lla_to_neu(float(m.sensor_lla[0]), float(m.sensor_lla[1]), float(m.sensor_lla[2])),
                    dtype=np.float64,
                ).ravel()
                m.metadata["sensor_agl_to_wgs84_applied_m"] = float(delta_u)
                m.preprocess_flags.append(f"sensor_agl_to_wgs84({delta_u:+.2f}m)")
                sns_adj_total += 1
            elif m.sensor_neu.size == 3 and np.all(np.isfinite(m.sensor_neu)):
                m.sensor_neu[2] += delta_u
                m.metadata["sensor_agl_to_wgs84_applied_m"] = float(delta_u)
                m.preprocess_flags.append(f"sensor_agl_to_wgs84({delta_u:+.2f}m)")
                sns_adj_total += 1

            if (
                m.meas_type in (
                    MeasurementType.POS_3D,
                    MeasurementType.POS_3D_VEL_3D,
                    MeasurementType.POS_3D_VEL_2D,
                )
                and m.z.size >= 3
                and np.isfinite(m.z[2])
            ):
                m.metadata.setdefault("pre_agl_alt_m", float(frame.origin_alt_m) + float(m.z[2]))
                m.z[2] += delta_u
                m.metadata["agl_to_wgs84_applied_m"] = float(delta_u)
                m.metadata.pop("alt_m", None)
                m.preprocess_flags.append(f"agl_to_wgs84({delta_u:+.2f}m)")
                tgt_adj_total += 1
            elif m.meas_type == MeasurementType.SPHERICAL_3D:
                m.metadata.pop("alt_m", None)

    return tgt_adj_total, sns_adj_total


def _detect_already_wgs84_msl_tagged_channels(
    events: Sequence[CanonicalMeasurement],
    frame: Optional[LocalNEUFrame],
    undulation_m: float,
    cfg: PreprocessConfig,
) -> Set[Tuple[Optional[int], Optional[int], str, str]]:
    """
    Identify target channels tagged MSL/WGS84_G whose altitudes are ALREADY in WGS 84
    ellipsoidal height (e.g. BRAVO_EUIG, DELTA_EUIG, CHARLIE_VKYY, ECHO_QTVS in S3/I2-I3),
    comparing unshifted detections against contemporaneous non-MSL WGS84_E 3D references
    using the Bayes-optimal midpoint -0.50 * N (with a >= 15-event ground-floor fallback).
    """
    skip_keys: Set[Tuple[Optional[int], Optional[int], str, str]] = set()
    if frame is None or not events or abs(undulation_m) < 15.0:
        return skip_keys

    ep_refs = _compute_episode_site_alt_refs(events, cfg, frame=frame)

    ref_by_ep: Dict[EpisodeKey, List[Tuple[float, float, float, float]]] = defaultdict(list)
    msl_by_ch: Dict[Tuple[Optional[int], Optional[int], str, str], List[CanonicalMeasurement]] = defaultdict(list)
    t0_by_ep: Dict[EpisodeKey, int] = {}

    for m in events:
        if m.is_quarantined or m.meas_type not in (
            MeasurementType.POS_3D,
            MeasurementType.POS_3D_VEL_3D,
            MeasurementType.POS_3D_VEL_2D,
        ):
            continue
        if m.z.size < 3 or not np.all(np.isfinite(m.z[:3])):
            continue
        if "alt0_cyber_rf_downcast_pos2d" in m.preprocess_flags:
            continue
        ep_k = (m.scenario_id, m.iteration_id)
        if ep_k not in t0_by_ep or m.timestamp_ns < t0_by_ep[ep_k]:
            t0_by_ep[ep_k] = m.timestamp_ns

    for m in events:
        if m.is_quarantined or m.meas_type not in (
            MeasurementType.POS_3D,
            MeasurementType.POS_3D_VEL_3D,
            MeasurementType.POS_3D_VEL_2D,
        ):
            continue
        if m.z.size < 3 or not np.all(np.isfinite(m.z[:3])):
            continue
        if "alt0_cyber_rf_downcast_pos2d" in m.preprocess_flags:
            continue
        ep_k = (m.scenario_id, m.iteration_id)
        t_s = (m.timestamp_ns - t0_by_ep[ep_k]) * 1e-9
        alt_abs = float(frame.origin_alt_m) + float(m.z[2])
        if not (-50.0 <= alt_abs <= 1_200.0):
            continue
        if _is_msl_datum(m.datum) and not _has_flag_prefix(m.preprocess_flags, "msl_to_wgs84"):
            msl_by_ch[_channel_key_for_datum(m)].append(m)
        elif not _is_msl_datum(m.datum):
            if float(np.hypot(m.z[0], m.z[1])) <= cfg.domain_max_range_m:
                ref_by_ep[ep_k].append((float(m.z[0]), float(m.z[1]), t_s, float(m.z[2])))

    if not msl_by_ch:
        return skip_keys

    # Build 2D+time cKDTree per episode (scaled so msl_guard_time_tol_s ~ msl_guard_horiz_tol_m)
    time_scale = cfg.msl_guard_horiz_tol_m / max(cfg.msl_guard_time_tol_s, 0.1)
    trees_by_ep: Dict[EpisodeKey, Tuple[cKDTree, np.ndarray]] = {}
    for ep_k, pts in ref_by_ep.items():
        if len(pts) < 15:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        q_mat = np.column_stack([arr[:, 0], arr[:, 1], time_scale * arr[:, 2]])
        trees_by_ep[ep_k] = (cKDTree(q_mat), arr)

    search_rad = math.sqrt(2.0) * cfg.msl_guard_horiz_tol_m + 1.0
    for ch_key, grp in msl_by_ch.items():
        if len(grp) < 15:
            continue
        ep_k = (ch_key[0], ch_key[1])
        tree_entry = trees_by_ep.get(ep_k)
        diffs: List[float] = []
        if tree_entry is not None:
            tree, ref_arr = tree_entry
            t0_ep = t0_by_ep[ep_k]
            step = max(1, len(grp) // 400)
            q_list = grp[::step]
            q_pts = np.array(
                [[float(m.z[0]), float(m.z[1]), time_scale * ((m.timestamp_ns - t0_ep) * 1e-9)] for m in q_list],
                dtype=np.float64,
            )
            nbr_lists = tree.query_ball_point(q_pts, r=search_rad)
            for m_q, nbrs in zip(q_list, nbr_lists):
                if not nbrs:
                    continue
                t_q = (m_q.timestamp_ns - t0_ep) * 1e-9
                sub = ref_arr[nbrs]
                dh = np.hypot(sub[:, 0] - float(m_q.z[0]), sub[:, 1] - float(m_q.z[1]))
                dt = np.abs(sub[:, 2] - t_q)
                ok = (dh <= cfg.msl_guard_horiz_tol_m) & (dt <= cfg.msl_guard_time_tol_s)
                if np.any(ok):
                    diffs.append(float(m_q.z[2]) - float(np.median(sub[ok, 3])))

        if len(diffs) >= cfg.msl_guard_min_matches:
            med_diff = float(np.median(diffs))
            already_wgs84 = (
                med_diff > -0.50 * undulation_m
                if undulation_m > 0.0
                else med_diff < -0.50 * undulation_m
            )
            if already_wgs84:
                skip_keys.add(ch_key)
                continue

        # Fallback for sparse coincident-match channels (e.g. ECHO_QTVS high-alt pass):
        # if the channel's lower altitude floor hugs the episode WGS 84 ground plane directly.
        ref_site = ep_refs.get(ep_k)
        if ref_site is not None and ref_site[1] >= 2 and undulation_m > 0.0:
            u_ground_ref = ref_site[0]
            raw_alts = np.array([float(frame.origin_alt_m) + float(m.z[2]) for m in grp], dtype=np.float64)
            q02 = float(np.quantile(raw_alts, 0.02))
            if (u_ground_ref - 0.35 * undulation_m) <= q02 <= (u_ground_ref + 0.25 * undulation_m):
                skip_keys.add(ch_key)

    return skip_keys


def _compute_episode_ground_ref_u_m(
    events: List[CanonicalMeasurement],
    frame: LocalNEUFrame,
) -> Dict[EpisodeKey, float]:
    by_ep: Dict[EpisodeKey, List[CanonicalMeasurement]] = defaultdict(list)
    for m in events:
        by_ep[(m.scenario_id, m.iteration_id)].append(m)

    refs: Dict[EpisodeKey, float] = {}
    for ep_k, ep_events in by_ep.items():
        finite_u: List[float] = []
        has_explicit_sensor_alt = False
        for m in ep_events:
            if (
                m.sensor_lla.size == 3
                and np.isfinite(m.sensor_lla[2])
                and not _is_null_island_lla(m.sensor_lla)
                and m.sensor_neu.size == 3
                and np.all(np.isfinite(m.sensor_neu))
                and abs(float(m.sensor_neu[2])) <= 10_000.0
            ):
                finite_u.append(float(m.sensor_neu[2]))
                if (m.sensor_datum is not None and str(m.sensor_datum).strip()) or (
                    abs(float(m.sensor_lla[2]) - float(frame.origin_alt_m)) > 1e-3
                ):
                    has_explicit_sensor_alt = True

        if finite_u and (has_explicit_sensor_alt or frame.origin_alt_m <= 250.0):
            refs[ep_k] = min(0.0, float(np.median(finite_u)))
        else:
            refs[ep_k] = min(0.0, -float(frame.origin_alt_m))
    return refs


def _sanitize_noise_fields(meas: CanonicalMeasurement) -> None:
    dim = meas.z.size
    if meas.R is not None:
        R_mat = meas.R
        if R_mat.shape != (dim, dim) or not np.all(np.isfinite(R_mat)):
            meas.R = None
            meas.preprocess_flags.append("malformed_R_cleared")
        else:
            diag_vals = np.diag(R_mat)
            if float(np.min(diag_vals)) <= 0.0:
                meas.R = None
                meas.preprocess_flags.append("nonpositive_R_cleared")
            else:
                sym_r = 0.5 * (R_mat + R_mat.T)
                off_diag_norm = float(np.sum(np.abs(sym_r)) - np.sum(np.abs(diag_vals)))
                if off_diag_norm == 0.0:
                    meas.R = sym_r
                else:
                    is_psd = True
                    try:
                        np.linalg.cholesky(sym_r)
                    except np.linalg.LinAlgError:
                        try:
                            min_eig = float(np.linalg.eigvalsh(sym_r)[0])
                        except np.linalg.LinAlgError:
                            min_eig = -1.0
                        is_psd = min_eig > 0.0
                    if not is_psd:
                        meas.R = None
                        meas.preprocess_flags.append("non_psd_R_cleared")
                    else:
                        meas.R = sym_r

    if meas.reported_stds is not None:
        if meas.reported_stds.shape != (dim,):
            meas.reported_stds = None
            meas.preprocess_flags.append("malformed_stds_cleared")
        else:
            clean_stds = np.where(
                np.isfinite(meas.reported_stds) & (meas.reported_stds > 0.0),
                meas.reported_stds,
                np.nan,
            )
            meas.reported_stds = clean_stds if np.any(np.isfinite(clean_stds)) else None


def _try_repair_swapped_lat_lon_in_place(
    meas: CanonicalMeasurement,
    frame: Optional[LocalNEUFrame],
    max_radius_m: float,
) -> bool:
    if frame is None:
        return False

    repaired = False
    if meas.sensor_lla.size == 3 and np.all(np.isfinite(meas.sensor_lla)) and not _is_null_island_lla(meas.sensor_lla):
        if meas.sensor_neu.size == 3 and np.all(np.isfinite(meas.sensor_neu)):
            if float(np.hypot(meas.sensor_neu[0], meas.sensor_neu[1])) > max_radius_m * 2.0:
                s_lat, s_lon, s_alt = float(meas.sensor_lla[0]), float(meas.sensor_lla[1]), float(meas.sensor_lla[2])
                if abs(s_lon) <= 90.0 and abs(s_lat) <= 180.0:
                    cand_s_neu = np.asarray(frame.lla_to_neu(s_lon, s_lat, s_alt), dtype=np.float64)
                    if float(np.hypot(cand_s_neu[0], cand_s_neu[1])) <= max_radius_m * 1.5:
                        meas.sensor_lla = np.array([s_lon, s_lat, s_alt], dtype=np.float64)
                        meas.sensor_neu = cand_s_neu
                        meas.preprocess_flags.append("swapped_sensor_lat_lon_repaired")
                        repaired = True

    mt = meas.meas_type
    if mt in _CARTESIAN_POS_MEAS_TYPES and not _has_flag_prefix(meas.preprocess_flags, "per_file_mirror_swap"):
        r_horiz = float(np.hypot(meas.z[0], meas.z[1]))
        if r_horiz > max_radius_m:
            u_tmp = float(meas.z[2]) if (mt != MeasurementType.POS_2D and meas.z.size >= 3) else 0.0
            lla_ing = np.asarray(
                frame.neu_to_lla(np.array([float(meas.z[0]), float(meas.z[1]), u_tmp], dtype=np.float64)),
                dtype=np.float64,
            ).ravel()
            lat_ing, lon_ing, alt_ing = float(lla_ing[0]), float(lla_ing[1]), float(lla_ing[2])
            if abs(lon_ing) <= 90.0 and abs(lat_ing) <= 180.0:
                cand_neu = np.asarray(frame.lla_to_neu(lon_ing, lat_ing, alt_ing), dtype=np.float64).ravel()
                if float(np.hypot(cand_neu[0], cand_neu[1])) <= max_radius_m:
                    meas.z[0] = cand_neu[0]
                    meas.z[1] = cand_neu[1]
                    if mt != MeasurementType.POS_2D and meas.z.size >= 3:
                        meas.z[2] = cand_neu[2]
                    meas.preprocess_flags.append("swapped_target_lat_lon_repaired")
                    repaired = True

    return repaired


def _check_physical_sanity(
    meas: CanonicalMeasurement,
    cfg: PreprocessConfig,
    ground_ref_u_m: float = 0.0,
    frame: Optional[LocalNEUFrame] = None,
) -> Optional[str]:
    is_lost = bool(meas.state and meas.state.strip().lower() == "lost")
    if is_lost:
        if cfg.drop_lost_state:
            return "state_lost"
        meas.meas_type = MeasurementType.METADATA_ONLY
        meas.z = np.empty(0, dtype=np.float64)
        meas.R = None
        meas.reported_stds = None
        meas.can_initiate = False
        if "state_lost_cue" not in meas.preprocess_flags:
            meas.preprocess_flags.append("state_lost_cue")
        return None

    if cfg.drop_quarantined and meas.is_quarantined:
        return "quarantined_fusion_node"

    if meas.meas_type == MeasurementType.METADATA_ONLY or meas.z.size == 0:
        return "metadata_only" if cfg.drop_metadata_only else None

    if not np.all(np.isfinite(meas.z)):
        return "non_finite_values"

    _handle_null_sensor_pose_on_absolute_target(meas)
    _try_repair_swapped_lat_lon_in_place(meas, frame, cfg.max_geofence_radius_m)

    mt = meas.meas_type
    is_sensor_relative = mt in (
        MeasurementType.SPHERICAL_3D,
        MeasurementType.POLAR_2D,
        MeasurementType.BEARING_1D,
    )

    if is_sensor_relative:
        if meas.sensor_neu.size != 3 or not np.all(np.isfinite(meas.sensor_neu)):
            return "non_finite_values"
        if (
            float(np.hypot(meas.sensor_neu[0], meas.sensor_neu[1])) > cfg.max_geofence_radius_m * 2.0
            or abs(float(meas.sensor_neu[2])) > 10_000.0
        ):
            return "corrupted_sensor_pose"
    elif meas.sensor_neu.size == 3 and np.all(np.isfinite(meas.sensor_neu)):
        if abs(float(meas.sensor_neu[2])) > 50_000.0 or float(np.hypot(meas.sensor_neu[0], meas.sensor_neu[1])) > 500_000.0:
            meas.sensor_neu = np.full(3, np.nan, dtype=np.float64)
            meas.preprocess_flags.append("corrupted_sensor_pose_cleared")

    alt_margin = 0.0 if meas.calibration_applied else cfg.uncalibrated_alt_margin_m
    min_alt = min(0.0, float(ground_ref_u_m)) + cfg.min_alt_rel_origin_m - alt_margin
    max_alt = cfg.max_alt_rel_origin_m + alt_margin

    if mt in _CARTESIAN_POS_MEAS_TYPES:
        r_horiz = float(np.hypot(meas.z[0], meas.z[1]))
        if r_horiz > cfg.max_geofence_radius_m:
            return "outside_geofence"
        if mt != MeasurementType.POS_2D:
            alt_u = float(meas.z[2])
            if alt_u < min_alt or alt_u > max_alt:
                return "extreme_altitude"
        if trust_reported_velocity(meas):
            if mt == MeasurementType.POS_3D_VEL_3D:
                if float(np.linalg.norm(meas.z[3:6])) > cfg.max_speed_mps:
                    return "extreme_velocity"
            elif mt == MeasurementType.POS_3D_VEL_2D:
                if float(np.hypot(meas.z[3], meas.z[4])) > cfg.max_speed_mps:
                    return "extreme_velocity"

    elif mt in (MeasurementType.SPHERICAL_3D, MeasurementType.POLAR_2D):
        rng = float(meas.z[0])
        if rng < cfg.min_range_m or rng > cfg.max_range_m:
            return "invalid_range"
        az = float(meas.z[1])
        if mt == MeasurementType.SPHERICAL_3D:
            el = float(meas.z[2])
            if abs(el) > (0.5 * np.pi + 1e-3):
                return "invalid_elevation"
            r_h = rng * np.cos(el)
            proj_n = float(meas.sensor_neu[0]) + r_h * np.cos(az)
            proj_e = float(meas.sensor_neu[1]) + r_h * np.sin(az)
            proj_u = float(meas.sensor_neu[2]) + rng * np.sin(el)
            if float(np.hypot(proj_n, proj_e)) > cfg.max_geofence_radius_m:
                return "outside_geofence"
            if proj_u < min_alt or proj_u > max_alt:
                return "extreme_altitude"
        else:
            sens_r = float(np.hypot(meas.sensor_neu[0], meas.sensor_neu[1]))
            proj_ground_n = float(meas.sensor_neu[0]) + rng * np.cos(az)
            proj_ground_e = float(meas.sensor_neu[1]) + rng * np.sin(az)
            if max(0.0, sens_r - rng) > cfg.max_geofence_radius_m or (
                float(np.hypot(proj_ground_n, proj_ground_e)) > cfg.max_geofence_radius_m + max(0.0, max_alt)
            ):
                return "outside_geofence"

    resolve_measurement_alt_m(meas, frame)
    _sanitize_noise_fields(meas)
    return None


def _is_primary_cyber_or_utm(meas: CanonicalMeasurement) -> bool:
    if meas.canonical_sensor_id.upper() in {"CEQX", "STUG", "VKYY", "QTVS"}:
        return True
    parts = [p.strip() for p in meas.modality.upper().split("--") if p.strip()]
    if not parts:
        return False
    return parts[0] in {"CYBER", "UTM"}


def _project_for_whitelist(
    meas: CanonicalMeasurement,
) -> Optional[Tuple[float, float, Optional[float]]]:
    mt = meas.meas_type
    if mt in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D):
        return float(meas.z[0]), float(meas.z[1]), float(meas.z[2])
    if mt == MeasurementType.POS_2D:
        return float(meas.z[0]), float(meas.z[1]), None
    if mt in (MeasurementType.SPHERICAL_3D, MeasurementType.POLAR_2D):
        if meas.sensor_neu.size != 3 or not np.all(np.isfinite(meas.sensor_neu)):
            return None
        rng, az = float(meas.z[0]), float(meas.z[1])
        if mt == MeasurementType.SPHERICAL_3D:
            el = float(meas.z[2])
            r_h = rng * np.cos(el)
            return (
                float(meas.sensor_neu[0] + r_h * np.cos(az)),
                float(meas.sensor_neu[1] + r_h * np.sin(az)),
                float(meas.sensor_neu[2] + rng * np.sin(el)),
            )
        return (
            float(meas.sensor_neu[0] + rng * np.cos(az)),
            float(meas.sensor_neu[1] + rng * np.sin(az)),
            None,
        )
    return None


def _measured_speed(meas: CanonicalMeasurement) -> Optional[float]:
    if not trust_reported_velocity(meas):
        return None
    if meas.meas_type == MeasurementType.POS_3D_VEL_3D:
        return float(np.linalg.norm(meas.z[3:6]))
    if meas.meas_type == MeasurementType.POS_3D_VEL_2D:
        return float(np.hypot(meas.z[3], meas.z[4]))
    return None


def _estimate_finite_diff_speeds(events: Sequence[CanonicalMeasurement]) -> Dict[int, float]:
    """
    Estimate finite-difference 3D/2D speed along (episode, sensor_key, raw_object_id) streams
    for measurements lacking trusted explicit velocity (e.g. Charlie_VKYY or POS_3D radars).
    Returns mapping id(meas) -> speed_mps.
    """
    chains: Dict[Tuple[Optional[int], Optional[int], str, str], List[CanonicalMeasurement]] = defaultdict(list)
    for m in events:
        if _measured_speed(m) is not None or m.meas_type not in _CARTESIAN_POS_MEAS_TYPES or m.z.size < 2:
            continue
        oid = str(getattr(m, "raw_object_id", "") or "").strip()
        if not oid or oid.upper() in ("NA", "NONE", "NAN"):
            continue
        s_key = f"{(m.team or '').strip().upper()}_{(m.canonical_sensor_id or m.sensor_id or '').strip().upper()}"
        chains[(m.scenario_id, m.iteration_id, s_key, oid)].append(m)

    fd_speeds: Dict[int, float] = {}
    for _, seq in chains.items():
        if len(seq) < 2:
            continue
        seq.sort(key=lambda ev: ev.timestamp_ns)
        for i in range(len(seq)):
            prev_m = seq[i - 1] if i > 0 else seq[i]
            next_m = seq[i + 1] if i + 1 < len(seq) else seq[i]
            dt_s = (next_m.timestamp_ns - prev_m.timestamp_ns) * 1e-9
            if dt_s <= 1e-3:
                continue
            dn = float(next_m.z[0]) - float(prev_m.z[0])
            de = float(next_m.z[1]) - float(prev_m.z[1])
            du = 0.0
            if prev_m.meas_type != MeasurementType.POS_2D and next_m.meas_type != MeasurementType.POS_2D:
                if prev_m.z.size >= 3 and next_m.z.size >= 3:
                    du = float(next_m.z[2]) - float(prev_m.z[2])
            fd_speeds[id(seq[i])] = math.sqrt(dn * dn + de * de + du * du) / dt_s
    return fd_speeds


def _radar_voxel(
    meas: CanonicalMeasurement,
    cell_size: float,
    alt_cell_size: float,
) -> RadarVoxelKey:
    ix = int(np.floor(meas.z[0] / cell_size))
    iy = int(np.floor(meas.z[1] / cell_size))
    iz = None if meas.meas_type == MeasurementType.POS_2D else int(np.floor(meas.z[2] / alt_cell_size))
    return meas.scenario_id, meas.iteration_id, ix, iy, iz


def _is_high_conf_uas_cluster_item(item: Sequence[Any], min_conf: float) -> bool:
    lbl = item[5]
    if lbl not in UAS_POSITIVE_LABELS:
        return False
    cls_conf = item[6] if len(item) > 6 else None
    return cls_conf is None or float(cls_conf) >= min_conf


def _has_uas_taxonomy_exemption(items: Sequence[Sequence[Any]], cfg: PreprocessConfig) -> bool:
    if not items:
        return False
    fixed_frac = sum(1 for it in items if it[5] in ("fixed object", "land vehicle")) / len(items)
    uav_frac = sum(
        1 for it in items if _is_high_conf_uas_cluster_item(it, cfg.clutter_uas_exemption_min_conf)
    ) / len(items)
    return uav_frac >= cfg.clutter_uas_exemption_min_frac and fixed_frac < 0.20


def _evaluate_radar_cluster_is_static_clutter(
    items: Sequence[Sequence[Any]],
    cfg: PreprocessConfig,
) -> bool:
    if len(items) < cfg.clutter_min_hits:
        return False

    ts = [int(it[0]) for it in items]
    if (max(ts) - min(ts)) * 1e-9 < cfg.clutter_min_timespan_s:
        return False

    spds = [float(it[4]) for it in items if it[4] is not None]
    if spds and float(np.median(spds)) > cfg.clutter_max_speed_mps:
        return False

    if _has_uas_taxonomy_exemption(items, cfg):
        return False

    ns = np.array([float(it[1]) for it in items], dtype=np.float64)
    es = np.array([float(it[2]) for it in items], dtype=np.float64)
    pos_std = float(np.hypot(np.std(ns), np.std(es)))

    fixed_frac = sum(1 for it in items if it[5] in ("fixed object", "land vehicle")) / len(items)
    max_std = cfg.clutter_max_pos_std_m * (1.5 if fixed_frac >= 0.50 else 1.0)
    return pos_std <= max_std


def _build_static_clutter_voxels(
    events: List[CanonicalMeasurement],
    cfg: PreprocessConfig,
    fd_speeds: Optional[Dict[int, float]] = None,
) -> Set[RadarVoxelKey]:
    cell_size = cfg.clutter_cell_size_m
    alt_size = cfg.clutter_alt_cell_size_m
    fd_map = fd_speeds if fd_speeds is not None else _estimate_finite_diff_speeds(events)

    radar_bins: Dict[RadarVoxelKey, List[RadarClusterItem]] = defaultdict(list)
    whitelist_3d_counts: Counter[Tuple[Optional[int], Optional[int], int, int, int]] = Counter()
    whitelist_2d_counts: Counter[Tuple[Optional[int], Optional[int], int, int]] = Counter()

    for m in events:
        if m.is_quarantined:
            continue
        mod = m.modality.upper()
        primary_lbl, cls_conf = _extract_primary_classification(m.raw_classification, m.metadata)

        if any(k in mod for k in ("CYBER", "UTM", "CAMERA", "EO/IR", "PASSIVE-RF", "ACOUSTIC")) and "RADAR" not in mod:
            if primary_lbl in NO_INIT_LABELS or primary_lbl in ("home", "bird", "other"):
                continue
            is_trusted_cyber_utm = _is_primary_cyber_or_utm(m) and primary_lbl in CYBER_UTM_TRUSTED_LABELS
            is_positive_air = primary_lbl in UAS_POSITIVE_LABELS or primary_lbl == "air vehicle"
            if not (is_trusted_cyber_utm or is_positive_air):
                continue

            proj = _project_for_whitelist(m)
            if proj is None:
                continue
            pn, pe, pu = proj
            ix = int(np.floor(pn / cell_size))
            iy = int(np.floor(pe / cell_size))
            s_id, i_id = m.scenario_id, m.iteration_id
            if pu is not None:
                iz = int(np.floor(pu / alt_size))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            whitelist_3d_counts[(s_id, i_id, ix + dx, iy + dy, iz + dz)] += 1
            else:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        whitelist_2d_counts[(s_id, i_id, ix + dx, iy + dy)] += 1
            continue

        if "RADAR" in mod and m.meas_type in _RADAR_SPATIAL_MEAS_TYPES:
            if not trust_reported_velocity(m) and id(m) not in fd_map:
                # Untrusted zero-speed sensor (Charlie_VKYY) without FD chain support cannot seed static clutter
                continue
            spd = _measured_speed(m)
            if spd is None:
                spd = fd_map.get(id(m))
            if spd is not None and spd > cfg.clutter_max_speed_mps:
                continue
            vox = _radar_voxel(m, cell_size, alt_size)
            u_val = 0.0 if m.meas_type == MeasurementType.POS_2D else float(m.z[2])
            radar_bins[vox].append(
                (m.timestamp_ns, float(m.z[0]), float(m.z[1]), u_val, spd, primary_lbl, cls_conf)
            )

    min_wl = max(1, cfg.clutter_whitelist_min_hits)

    def is_whitelisted(vox: RadarVoxelKey) -> bool:
        s_id, i_id, ix, iy, iz = vox
        if whitelist_2d_counts[(s_id, i_id, ix, iy)] >= min_wl:
            return True
        if iz is not None and whitelist_3d_counts[(s_id, i_id, ix, iy, iz)] >= min_wl:
            return True
        return False

    clutter_voxels: Set[RadarVoxelKey] = set()
    for vox, items in radar_bins.items():
        if is_whitelisted(vox) or _has_uas_taxonomy_exemption(items, cfg):
            continue
        if _evaluate_radar_cluster_is_static_clutter(items, cfg):
            clutter_voxels.add(vox)
            continue

        if len(items) >= max(4, cfg.clutter_min_hits // 4):
            s_id, i_id, ix, iy, iz = vox
            merged: List[RadarClusterItem] = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if iz is None:
                        nb: RadarVoxelKey = (s_id, i_id, ix + dx, iy + dy, None)
                        if nb in radar_bins and not is_whitelisted(nb):
                            merged.extend(radar_bins[nb])
                    else:
                        for dz in (-1, 0, 1):
                            nb = (s_id, i_id, ix + dx, iy + dy, iz + dz)
                            if nb in radar_bins and not is_whitelisted(nb):
                                merged.extend(radar_bins[nb])
            if _evaluate_radar_cluster_is_static_clutter(merged, cfg):
                clutter_voxels.add(vox)

    return clutter_voxels


def _score_clutter_and_initiation(
    meas: CanonicalMeasurement,
    in_static_clutter_cell: bool,
    cfg: PreprocessConfig,
) -> Tuple[float, bool]:
    if meas.preprocess_flags and any(f in _PASS_B_MANAGED_FLAGS for f in meas.preprocess_flags):
        meas.preprocess_flags = [f for f in meas.preprocess_flags if f not in _PASS_B_MANAGED_FLAGS]

    primary_lbl, cls_conf = _extract_primary_classification(meas.raw_classification, meas.metadata)
    mod = meas.modality.upper()

    base_p = BASE_CLUTTER_PRIOR_BY_LABEL.get(primary_lbl, BASE_CLUTTER_PRIOR_BY_LABEL["unknown"])

    if _is_primary_cyber_or_utm(meas) and primary_lbl in CYBER_UTM_TRUSTED_LABELS:
        base_p = min(base_p, 0.08)
    elif any(k in mod for k in ("CAMERA", "EO/IR")) and "RADAR" not in mod and primary_lbl in CYBER_UTM_TRUSTED_LABELS:
        base_p *= 0.75

    if cls_conf is not None:
        c_cls = float(np.clip(cls_conf, 0.0, 1.0))
        base_p = c_cls * base_p + (1.0 - c_cls) * _NEUTRAL_CLUTTER_PRIOR

    det_conf = _normalize_confidence(meas.detection_confidence)
    if det_conf is not None:
        c_det = float(np.clip(det_conf, 0.0, 1.0))
        if base_p < 0.80:
            base_p = base_p + (1.0 - c_det) * (0.80 - base_p)

    if in_static_clutter_cell:
        base_p = 0.85 + 0.15 * base_p
        meas.preprocess_flags.append("static_clutter_cell")
        if meas.metadata is None:
            meas.metadata = {}
        # Birth-only block so hovering FPV tracks near clutter voxels remain unblinded
        meas.metadata["static_clutter_birth_block_only"] = True

    is_home = primary_lbl == "home"
    if is_home:
        meas.preprocess_flags.append("home_ground_station")

    clutter_p = float(np.clip(base_p, 0.01, 0.99))

    can_init = True
    if (
        meas.meas_type == MeasurementType.METADATA_ONLY
        or meas.z.size == 0
        or "state_lost_cue" in meas.preprocess_flags
        or "placeholder_const_range_downgraded" in meas.preprocess_flags
        or "is_frozen_hold" in meas.preprocess_flags
    ):
        can_init = False
    if meas.is_quarantined:
        can_init = False
        meas.preprocess_flags.append("quarantined_no_init")
    if primary_lbl in NO_INIT_LABELS:
        can_init = False
    if cfg.block_bird_initiation and primary_lbl == "bird":
        can_init = False
    if cfg.block_home_initiation and is_home:
        can_init = False
    if in_static_clutter_cell or clutter_p >= cfg.block_init_clutter_prior:
        can_init = False

    return clutter_p, can_init


def _has_identification_utility(
    meas: CanonicalMeasurement,
    friendly_serial_set: FrozenSet[str],
) -> bool:
    """
    Identification Utility U_id(z_l) in {0, 1}:
    True if z_l originates from a priority cooperative/Cyber/RF identification channel,
    carries non-radar SAPIENT UAS taxonomy, or carries explicit serial/model/protocol/RF
    band metadata (including FriendDroneList serials). Generic radar 'UAV'/'Air Vehicle'
    labels do NOT grant U_id so isolated radar spikes and static radar clutter can be pruned.
    """
    cid = (meas.canonical_sensor_id or "").strip().upper()
    sid = (meas.sensor_id or "").strip().upper()
    if cid in PRIORITY_ID_SENSORS or sid in PRIORITY_ID_SENSORS or _is_primary_cyber_or_utm(meas):
        return True
    mod = (meas.modality or "").upper()
    is_radar = "RADAR" in mod
    if not is_radar and any(k in mod for k in ("CYBER", "UTM", "PASSIVE-RF")):
        return True

    if not is_radar:
        primary_lbl, _ = _extract_primary_classification(meas.raw_classification, meas.metadata)
        if primary_lbl in UAS_POSITIVE_LABELS or primary_lbl == "air vehicle":
            return True

    if meas.metadata:
        for key in ("serialNumber", "serial_number", "Serial Number", "uavSerial", "serial", "drone_id", "uas_id"):
            sv = normalize_friendly_serial(meas.metadata.get(key))
            if sv and sv.lower() not in ("unknown", "not applicable", "none", "nan"):
                return True
            if sv and sv.upper() in friendly_serial_set:
                return True
        for key in (
            "uavModel",
            "uav_model",
            "protocol",
            "frequencyBand",
            "signal_frequency_band",
            "centerFrequency",
        ):
            val = meas.metadata.get(key)
            if val is not None and str(val).strip().lower() not in (
                "",
                "unknown",
                "not applicable",
                "none",
                "nan",
            ):
                return True
    return False


def _gates_active_track_states(
    pos_neu: Tuple[float, float, Optional[float]],
    meas: CanonicalMeasurement,
    active_track_states: Optional[Sequence[Any]],
) -> bool:
    """Check whether measurement gates onto any provided active/tentative track state (chi2_{m,0.99})."""
    if not active_track_states:
        return False
    pn, pe, pu = pos_neu
    use_3d = pu is not None
    gate_thr = float(chi2.ppf(0.99, df=3 if use_3d else 2))

    meas_var_ne = 25.0 ** 2
    meas_var_u = 35.0 ** 2
    if meas.R is not None and meas.R.ndim == 2 and meas.R.shape[0] >= 2:
        meas_var_ne = max(float(0.5 * (meas.R[0, 0] + meas.R[1, 1])), 4.0)
        if use_3d and meas.R.shape[0] >= 3:
            meas_var_u = max(float(meas.R[2, 2]), 4.0)

    for trk in active_track_states:
        t_pos: Optional[np.ndarray] = None
        t_cov: Optional[np.ndarray] = None
        if isinstance(trk, dict):
            raw_p = trk.get("pos_neu", trk.get("x"))
            if raw_p is not None:
                t_pos = np.asarray(raw_p, dtype=np.float64).ravel()[:3]
            if "cov_pos" in trk or "P" in trk:
                raw_c = trk.get("cov_pos", trk.get("P"))
                if raw_c is not None:
                    t_cov = np.asarray(raw_c, dtype=np.float64)[:3, :3]
        elif hasattr(trk, "x_post"):
            t_pos = np.asarray(getattr(trk, "x_post"), dtype=np.float64).ravel()[:3]
            if hasattr(trk, "cov_pos_neu"):
                t_cov = np.asarray(getattr(trk, "cov_pos_neu"), dtype=np.float64)[:3, :3]
        elif hasattr(trk, "pos_neu"):
            t_pos = np.asarray(getattr(trk, "pos_neu"), dtype=np.float64).ravel()[:3]
        elif isinstance(trk, np.ndarray) and trk.size >= 3:
            t_pos = np.asarray(trk, dtype=np.float64).ravel()[:3]

        if t_pos is None or t_pos.size < 2 or not np.all(np.isfinite(t_pos[:2])):
            continue
        dn = pn - float(t_pos[0])
        de = pe - float(t_pos[1])
        if use_3d and t_pos.size >= 3 and np.isfinite(t_pos[2]):
            du = float(pu) - float(t_pos[2])
            if t_cov is not None and t_cov.shape == (3, 3) and np.all(np.isfinite(t_cov)):
                S = t_cov + np.diag([meas_var_ne, meas_var_ne, meas_var_u])
                diff = np.array([dn, de, du], dtype=np.float64)
                try:
                    d2 = float(diff @ np.linalg.solve(S, diff))
                except np.linalg.LinAlgError:
                    d2 = (dn * dn + de * de) / meas_var_ne + (du * du) / meas_var_u
            else:
                d2 = (dn * dn + de * de) / (meas_var_ne + 400.0) + (du * du) / (meas_var_u + 400.0)
        else:
            d2 = (dn * dn + de * de) / (meas_var_ne + 400.0)
        if d2 <= gate_thr:
            return True
    return False


def prune_low_utility_outliers(
    measurements: Sequence[CanonicalMeasurement],
    active_track_states: Optional[Sequence[Any]] = None,
    *,
    cfg: Optional[PreprocessConfig] = None,
    config: Optional[PreprocessConfig] = None,
    report: Optional[PreprocessReport] = None,
    frame: Optional[LocalNEUFrame] = None,
    k_nn: Optional[int] = None,
    v_ref_mps: Optional[float] = None,
    iso_min_dist_m: Optional[float] = None,
    iso_quantile: Optional[float] = None,
    corridor_dt_s: Optional[float] = None,
    corridor_vmax_mps: Optional[float] = None,
    corridor_vu_max_mps: Optional[float] = None,
    corridor_d0_m: Optional[float] = None,
    corridor_u0_m: Optional[float] = None,
    min_corridor_neighbors: Optional[int] = None,
    friendly_serials: Optional[Iterable[str]] = None,
) -> Tuple[List[CanonicalMeasurement], Dict[str, int]]:
    """
    Stage 2 Pass C — Dual-Criterion Utility-Aware Outlier Pruning (v3.2):
    Drops detection z_l iff:
        K_drop(z_l) = H(z_l) OR (O(z_l) AND NOT U_id(z_l) AND NOT U_trk(z_l))
    """
    eff_cfg = cfg or config
    eff_k_nn = int(k_nn if k_nn is not None else (eff_cfg.utility_k_nn if eff_cfg is not None else 10))
    eff_v_ref_mps = float(
        v_ref_mps if v_ref_mps is not None else (eff_cfg.utility_v_ref_mps if eff_cfg is not None else 12.0)
    )
    eff_iso_min_dist_m = float(
        iso_min_dist_m
        if iso_min_dist_m is not None
        else (eff_cfg.utility_iso_min_dist_m if eff_cfg is not None else 250.0)
    )
    eff_iso_quantile = float(
        iso_quantile
        if iso_quantile is not None
        else (eff_cfg.utility_iso_quantile if eff_cfg is not None else 0.98)
    )
    eff_corridor_dt_s = float(
        corridor_dt_s
        if corridor_dt_s is not None
        else (eff_cfg.utility_corridor_dt_s if eff_cfg is not None else 5.0)
    )
    eff_corridor_vmax_mps = float(
        corridor_vmax_mps
        if corridor_vmax_mps is not None
        else (eff_cfg.utility_corridor_vmax_mps if eff_cfg is not None else 45.0)
    )
    eff_corridor_vu_max_mps = float(
        corridor_vu_max_mps
        if corridor_vu_max_mps is not None
        else (eff_cfg.utility_corridor_vu_max_mps if eff_cfg is not None else 15.0)
    )
    eff_corridor_d0_m = float(
        corridor_d0_m
        if corridor_d0_m is not None
        else (eff_cfg.utility_corridor_d0_m if eff_cfg is not None else 65.0)
    )
    eff_corridor_u0_m = float(
        corridor_u0_m
        if corridor_u0_m is not None
        else (eff_cfg.utility_corridor_u0_m if eff_cfg is not None else 60.0)
    )
    eff_min_corridor_neighbors = int(
        min_corridor_neighbors
        if min_corridor_neighbors is not None
        else (eff_cfg.utility_min_corridor_neighbors if eff_cfg is not None else 2)
    )

    stats: Dict[str, int] = {
        "input_events": len(measurements),
        "output_events": 0,
        "dropped_hard_invalid": 0,
        "flagged_statistical_outliers": 0,
        "protected_by_id_utility": 0,
        "protected_by_trk_utility": 0,
        "dropped_low_utility_outliers": 0,
    }
    if not measurements:
        if report is not None:
            report.utility_pruning_stats = dict(stats)
            report.output_events = 0
        return [], stats

    friendly_set: FrozenSet[str] = frozenset(
        s_norm.upper()
        for s in (friendly_serials or ())
        if (s_norm := normalize_friendly_serial(s))
    )

    # 1. Hard validity & attribute-preserving exact deduplication H(z_l)
    valid_pool: List[CanonicalMeasurement] = []
    for orig in measurements:
        m = _clone_measurement(orig)
        if m.timestamp_ns < 0:
            stats["dropped_hard_invalid"] += 1
            continue
        if m.meas_type != MeasurementType.METADATA_ONLY:
            if m.z.size == 0 or not np.all(np.isfinite(m.z)):
                stats["dropped_hard_invalid"] += 1
                continue
            if m.meas_type in (MeasurementType.SPHERICAL_3D, MeasurementType.POLAR_2D) and float(m.z[0]) <= 0.0:
                stats["dropped_hard_invalid"] += 1
                continue
        valid_pool.append(m)

    deduped, n_exact_dups = deduplicate_exact_measurements(valid_pool)
    stats["dropped_hard_invalid"] += n_exact_dups

    by_ep: Dict[EpisodeKey, List[int]] = defaultdict(list)
    for idx, m in enumerate(deduped):
        by_ep[(m.scenario_id, m.iteration_id)].append(idx)

    drop_flags = np.zeros(len(deduped), dtype=bool)

    for _, ep_indices in by_ep.items():
        spatial_sub: List[int] = []
        proj_n: List[float] = []
        proj_e: List[float] = []
        proj_u: List[float] = []
        has_u: List[bool] = []
        proj_t: List[float] = []

        t0_ns = min(deduped[i].timestamp_ns for i in ep_indices)
        for i in ep_indices:
            p = _project_for_whitelist(deduped[i])
            if p is None:
                continue
            spatial_sub.append(i)
            proj_n.append(p[0])
            proj_e.append(p[1])
            proj_u.append(float(p[2]) if p[2] is not None else 0.0)
            has_u.append(p[2] is not None)
            proj_t.append((deduped[i].timestamp_ns - t0_ns) * 1e-9)

        n_sp = len(spatial_sub)
        if n_sp == 0:
            continue

        arr_n = np.asarray(proj_n, dtype=np.float64)
        arr_e = np.asarray(proj_e, dtype=np.float64)
        arr_u = np.asarray(proj_u, dtype=np.float64)
        arr_has_u = np.asarray(has_u, dtype=bool)
        arr_t = np.asarray(proj_t, dtype=np.float64)

        # 2. Statistical Outlier Indicator O(z_l) via physical 4D space-time k-NN radius + static_clutter_cell
        is_stat_outlier = np.zeros(n_sp, dtype=bool)
        if n_sp >= 4:
            k_eff = max(1, min(eff_k_nn, n_sp - 1))
            pts_4d = np.column_stack([arr_n, arr_e, arr_u, eff_v_ref_mps * arr_t])
            tree_4d = cKDTree(pts_4d)
            dists, _ = tree_4d.query(pts_4d, k=k_eff + 1)
            knn_mean = np.mean(dists[:, 1:], axis=1) if k_eff > 1 else dists[:, 1]
            if eff_iso_min_dist_m > 0.0:
                tau_iso = eff_iso_min_dist_m
            else:
                tau_iso = float(np.quantile(knn_mean, np.clip(eff_iso_quantile, 0.50, 0.999)))
            is_stat_outlier |= knn_mean > tau_iso

        for loc_j, glob_i in enumerate(spatial_sub):
            if "static_clutter_cell" in deduped[glob_i].preprocess_flags:
                is_stat_outlier[loc_j] = True

        t_order = np.argsort(arr_t, kind="mergesort")
        t_sorted = arr_t[t_order]
        n_sorted = arr_n[t_order]
        e_sorted = arr_e[t_order]
        u_sorted = arr_u[t_order]
        hu_sorted = arr_has_u[t_order]

        for loc_j in range(n_sp):
            if not is_stat_outlier[loc_j]:
                continue
            stats["flagged_statistical_outliers"] += 1
            glob_i = spatial_sub[loc_j]
            m = deduped[glob_i]

            u_id = _has_identification_utility(m, friendly_set)
            if u_id:
                stats["protected_by_id_utility"] += 1
                continue

            is_frozen = ("is_frozen_hold" in m.preprocess_flags) or bool(
                m.metadata and m.metadata.get("is_frozen_hold")
            )
            pos_tuple = (arr_n[loc_j], arr_e[loc_j], arr_u[loc_j] if arr_has_u[loc_j] else None)
            gates_active = _gates_active_track_states(pos_tuple, m, active_track_states)

            u_trk = is_frozen or gates_active
            if not u_trk and "static_clutter_cell" not in m.preprocess_flags:
                t_c = arr_t[loc_j]
                lo_idx = int(np.searchsorted(t_sorted, t_c - eff_corridor_dt_s, side="left"))
                hi_idx = int(np.searchsorted(t_sorted, t_c + eff_corridor_dt_s, side="right"))
                if hi_idx - lo_idx > eff_min_corridor_neighbors:
                    dt_win = np.abs(t_sorted[lo_idx:hi_idx] - t_c)
                    dn_win = n_sorted[lo_idx:hi_idx] - arr_n[loc_j]
                    de_win = e_sorted[lo_idx:hi_idx] - arr_e[loc_j]
                    dh_win = np.hypot(dn_win, de_win)
                    ok_h = dh_win <= (eff_corridor_vmax_mps * dt_win + eff_corridor_d0_m)
                    if arr_has_u[loc_j]:
                        du_win = np.abs(u_sorted[lo_idx:hi_idx] - arr_u[loc_j])
                        ok_u = (~hu_sorted[lo_idx:hi_idx]) | (
                            du_win <= (eff_corridor_vu_max_mps * dt_win + eff_corridor_u0_m)
                        )
                    else:
                        ok_u = np.ones_like(ok_h, dtype=bool)
                    not_self = t_order[lo_idx:hi_idx] != loc_j
                    n_nbrs = int(np.sum(ok_h & ok_u & not_self))
                    if n_nbrs >= eff_min_corridor_neighbors:
                        u_trk = True

            if u_trk:
                stats["protected_by_trk_utility"] += 1
            else:
                drop_flags[glob_i] = True
                stats["dropped_low_utility_outliers"] += 1

    kept = [m for idx, m in enumerate(deduped) if not drop_flags[idx]]
    _sort_measurements_episode_chronological(kept)
    stats["output_events"] = len(kept)

    if report is not None:
        report.utility_pruning_stats = dict(stats)
        report.output_events = len(kept)
        if stats["dropped_low_utility_outliers"] > 0:
            report.dropped_counts["low_utility_outlier"] = (
                report.dropped_counts.get("low_utility_outlier", 0)
                + stats["dropped_low_utility_outliers"]
            )
    return kept, stats


def sanitize_and_harmonize(
    measurements: List[CanonicalMeasurement],
    frame: LocalNEUFrame,
    cfg: Optional[PreprocessConfig] = None,
) -> Tuple[List[CanonicalMeasurement], PreprocessReport]:
    """
    Stage 2 Pass A (non-mutating): radian-LLA rescue (LAT_LNG_RAD_M), MSL-to-WGS 84
    ellipsoidal datum harmonization, per-file mirror-swap consensus repair,
    constant-range camera downgrade, alt=0 Cyber/RF POS_2D downcast, optional
    C-UAS domain gate, rich-attribute exact dedup, frozen-hold R-inflation tagging,
    and physical sanity filtering.
    """
    cfg = cfg or PreprocessConfig()
    report = PreprocessReport(input_events=len(measurements))
    dropped: Counter[str] = Counter()

    if not cfg.apply_msl_to_wgs84:
        undulation_m, und_src = 0.0, "disabled"
    elif cfg.geoid_undulation_m is not None:
        undulation_m, und_src = _resolve_geoid_undulation(frame, cfg)
    else:
        has_any_msl = any(
            _is_msl_datum(orig.datum) or _is_msl_datum(orig.sensor_datum)
            for orig in measurements
        )
        if has_any_msl:
            undulation_m, und_src = _resolve_geoid_undulation(frame, cfg)
        else:
            undulation_m, und_src = 0.0, "not_needed_all_ellipsoidal"

    report.geoid_undulation_used_m = round(undulation_m, 4)
    report.geoid_resolution_source = und_src

    cloned_with_adj: List[Tuple[CanonicalMeasurement, bool, bool]] = []
    for orig in measurements:
        m = _clone_measurement(orig)
        _handle_null_sensor_pose_on_absolute_target(m)
        cloned_with_adj.append((m, False, False))

    cloned_events = [item[0] for item in cloned_with_adj]

    # Rescue unconverted radian LLA coordinates (e.g. LOCATION_COORDINATE_SYSTEM_LAT_LNG_RAD_M
    # on Delta_EGOI), mirror-swap (lon, lat) files, constant-range cameras, and alt=0 Cyber/RF
    # sentinels BEFORE MSL harmonization so raw_alt_m never erases geoid shifts and sentinel
    # 0.0 m altitudes are never promoted to fake +N m WGS 84 3D heights.
    _rescue_radians_lla_in_place(cloned_events, frame)

    if cfg.enable_per_file_mirror_swap or cfg.force_swap_lat_lon:
        report.per_file_swap_repaired_events = rescue_mirror_swap_by_file(
            cloned_events,
            frame,
            force_swap=cfg.force_swap_lat_lon,
        )

    if cfg.downgrade_placeholder_const_range:
        report.const_range_downgraded_events = _downgrade_placeholder_const_range_cameras_in_place(
            cloned_events,
            cfg,
        )

    if cfg.downcast_alt0_cyber_rf:
        for m in cloned_events:
            if _maybe_downcast_alt0_cyber_rf_in_place(m, frame, alt0_abs_tol_m=cfg.alt0_abs_tol_m):
                report.alt0_downcast_pos2d_events += 1

    s_adj_flags = [False] * len(cloned_events)
    t_adj_flags = [False] * len(cloned_events)

    # Step 1: Harmonize MSL-tagged sensor poses first so EUIG-style sites join the WGS 84 ground consensus.
    if cfg.apply_msl_to_wgs84 and abs(undulation_m) > 1e-3:
        for i_ev, m in enumerate(cloned_events):
            _, s_adj = _apply_msl_harmonization_in_place(
                m, frame, undulation_m, apply_sensor=True, apply_target=False
            )
            s_adj_flags[i_ev] = s_adj

    # Step 2: Repair non-MSL AGL/mast-height sensor channels (e.g. NYTF @ 2.0 m in S3/I3) onto WGS 84 ground.
    if cfg.enable_agl_site_harmonization:
        agl_t_cnt, agl_s_cnt = _harmonize_agl_sensor_altitudes_in_place(cloned_events, frame, cfg)
        report.agl_adjusted_events = agl_t_cnt
        report.agl_sensor_adjusted_events = agl_s_cnt

    # Step 3: Verify MSL-tagged target streams against contemporaneous WGS 84 references before shifting z[2].
    if cfg.apply_msl_to_wgs84 and abs(undulation_m) > 1e-3:
        skip_target_msl = (
            _detect_already_wgs84_msl_tagged_channels(cloned_events, frame, undulation_m, cfg)
            if cfg.enable_cross_sensor_msl_guard
            else set()
        )
        for i_ev, m in enumerate(cloned_events):
            if _channel_key_for_datum(m) in skip_target_msl:
                if _is_msl_datum(m.datum) and not _has_flag_prefix(m.preprocess_flags, "msl_to_wgs84"):
                    m.datum = "WGS84_E"
                    if "msl_target_skipped_already_wgs84" not in m.preprocess_flags:
                        m.preprocess_flags.append("msl_target_skipped_already_wgs84")
                    report.msl_target_skipped_inconsistent_events += 1
                continue
            t_adj, _ = _apply_msl_harmonization_in_place(
                m, frame, undulation_m, apply_sensor=False, apply_target=True
            )
            t_adj_flags[i_ev] = t_adj

    cloned_with_adj = [(m, t_adj_flags[i], s_adj_flags[i]) for i, m in enumerate(cloned_events)]

    ground_refs = _compute_episode_ground_ref_u_m(cloned_events, frame)

    sanitized: List[CanonicalMeasurement] = []
    for m, t_adj, s_adj in cloned_with_adj:
        g_ref = ground_refs.get((m.scenario_id, m.iteration_id), 0.0)
        reason = _check_physical_sanity(m, cfg, ground_ref_u_m=g_ref, frame=frame)
        if reason is not None:
            dropped[reason] += 1
            continue

        if t_adj:
            report.msl_adjusted_events += 1
        if s_adj:
            report.sensor_msl_adjusted_events += 1

        sanitized.append(m)

    if cfg.enable_domain_gate:
        sanitized, dg_stats = apply_domain_gate(
            sanitized,
            frame=frame,
            max_range_m=cfg.domain_max_range_m,
            min_alt_m=cfg.domain_min_alt_m,
            max_alt_m=cfg.domain_max_alt_m,
            max_speed_mps=cfg.domain_max_speed_mps,
            downcast_alt0_cyber_rf=cfg.downcast_alt0_cyber_rf,
            alt0_abs_tol_m=cfg.alt0_abs_tol_m,
        )
        report.domain_gate_stats = dg_stats
        if dg_stats["dropped_any"] > 0:
            dropped["domain_gate"] += dg_stats["dropped_any"]

    if cfg.enable_exact_dedup:
        sanitized, n_dups = deduplicate_exact_measurements(
            sanitized,
            pos_decimals=cfg.exact_dedup_pos_decimals,
            time_decimals=cfg.exact_dedup_time_decimals,
        )
        report.exact_duplicates_removed = n_dups
        if n_dups > 0:
            dropped["exact_duplicate"] += n_dups

    if cfg.enable_frozen_hold_tagging:
        sanitized, n_frz = tag_frozen_holds(
            sanitized,
            eps_m=cfg.frozen_hold_eps_m,
            r_inflation=cfg.frozen_hold_r_inflation,
        )
        report.frozen_holds_tagged = n_frz

    _sort_measurements_episode_chronological(sanitized)
    report.output_events = len(sanitized)
    report.dropped_counts = dict(dropped)
    return sanitized, report


def score_and_mask_clutter(
    measurements: List[CanonicalMeasurement],
    cfg: Optional[PreprocessConfig] = None,
    report: Optional[PreprocessReport] = None,
) -> Tuple[List[CanonicalMeasurement], PreprocessReport]:
    """
    Stage 2 Pass B: 3D static radar clutter map + per-detection clutter prior & initiation scoring.
    Run AFTER sensor bias/clock calibration so cross-modality cell whitelisting aligns spatially.
    """
    cfg = cfg or PreprocessConfig()
    rep = report or PreprocessReport(input_events=len(measurements), output_events=len(measurements))

    fd_speeds = _estimate_finite_diff_speeds(measurements)
    clutter_voxels: Set[RadarVoxelKey] = set()
    if cfg.enable_static_clutter_map:
        clutter_voxels = _build_static_clutter_voxels(measurements, cfg, fd_speeds=fd_speeds)
        rep.static_clutter_cells = len(clutter_voxels)

    cell_size = cfg.clutter_cell_size_m
    alt_size = cfg.clutter_alt_cell_size_m

    rep.static_clutter_flagged_events = 0
    rep.home_flagged_events = 0
    rep.blocked_init_events = 0

    for m in measurements:
        in_clutter = False
        if clutter_voxels and "RADAR" in m.modality.upper() and m.meas_type in _RADAR_SPATIAL_MEAS_TYPES:
            if trust_reported_velocity(m) or id(m) in fd_speeds:
                vox = _radar_voxel(m, cell_size, alt_size)
                if vox in clutter_voxels:
                    spd = _measured_speed(m)
                    if spd is None:
                        spd = fd_speeds.get(id(m))
                    if spd is None or spd <= cfg.clutter_max_speed_mps:
                        in_clutter = True

        clutter_p, can_init = _score_clutter_and_initiation(m, in_clutter, cfg)
        m.clutter_prior = clutter_p
        m.can_initiate = can_init

        if in_clutter:
            rep.static_clutter_flagged_events += 1
        if "home_ground_station" in m.preprocess_flags:
            rep.home_flagged_events += 1
        if not can_init:
            rep.blocked_init_events += 1

    _sort_measurements_episode_chronological(measurements)
    rep.output_events = len(measurements)
    return measurements, rep


def preprocess_measurements(
    measurements: List[CanonicalMeasurement],
    frame: LocalNEUFrame,
    cfg: Optional[PreprocessConfig] = None,
    *,
    active_track_states: Optional[Sequence[Any]] = None,
    friendly_serials: Optional[Iterable[str]] = None,
) -> Tuple[List[CanonicalMeasurement], PreprocessReport]:
    """Combined Stage 2 convenience wrapper (Pass A + Pass B + optional Pass C utility pruning)."""
    cfg = cfg or PreprocessConfig()
    sanitized, report = sanitize_and_harmonize(measurements, frame, cfg=cfg)
    scored, report = score_and_mask_clutter(sanitized, cfg=cfg, report=report)
    if cfg.enable_utility_pruning:
        scored, util_stats = prune_low_utility_outliers(
            scored,
            active_track_states=active_track_states,
            frame=frame,
            k_nn=cfg.utility_k_nn,
            v_ref_mps=cfg.utility_v_ref_mps,
            iso_min_dist_m=cfg.utility_iso_min_dist_m,
            iso_quantile=cfg.utility_iso_quantile,
            corridor_dt_s=cfg.utility_corridor_dt_s,
            corridor_vmax_mps=cfg.utility_corridor_vmax_mps,
            corridor_vu_max_mps=cfg.utility_corridor_vu_max_mps,
            corridor_d0_m=cfg.utility_corridor_d0_m,
            corridor_u0_m=cfg.utility_corridor_u0_m,
            min_corridor_neighbors=cfg.utility_min_corridor_neighbors,
            friendly_serials=friendly_serials,
        )
        report.utility_pruning_stats = util_stats
        report.output_events = len(scored)
        if util_stats["dropped_low_utility_outliers"] > 0:
            report.dropped_counts["low_utility_outlier"] = (
                report.dropped_counts.get("low_utility_outlier", 0) + util_stats["dropped_low_utility_outliers"]
            )
    return scored, report
