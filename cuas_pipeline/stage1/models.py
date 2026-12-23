from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


class MeasurementType(str, Enum):
    POS_3D = "pos_3d"
    POS_3D_VEL_3D = "pos_3d_vel_3d"
    POS_3D_VEL_2D = "pos_3d_vel_2d"
    POS_2D = "pos_2d"
    SPHERICAL_3D = "spherical_3d"  # range, azimuth, elevation
    POLAR_2D = "polar_2d"          # range, azimuth
    BEARING_1D = "bearing_1d"      # azimuth only
    METADATA_ONLY = "metadata_only"


@dataclass(frozen=True)
class SensorFileMeta:
    filename: str
    team: str
    sensor_id: str
    canonical_sensor_id: str  # Alias-resolved ID (e.g., WVFX -> WCFX, EMXG -> EMXGA)
    sensor_type: str
    date_yymmdd: str
    start_hhmm: str
    end_hhmm: str
    is_fusion_node: bool
    is_documented: bool


@dataclass
class CanonicalMeasurement:
    timestamp_ns: int
    sensor_id: str
    canonical_sensor_id: str
    team: str
    modality: str
    meas_type: MeasurementType
    sensor_lla: np.ndarray           # [lat_deg, lon_deg, alt_m]
    sensor_neu: np.ndarray           # [n_m, e_m, u_m] in scenario-origin NEU
    z: np.ndarray                    # Measurement vector in NEU / sensor-polar space
    R: Optional[np.ndarray]          # Full reported diagonal covariance (None if partial/unreported)
    raw_object_id: Optional[str] = None
    report_id: Optional[str] = None
    state: Optional[str] = None
    detection_confidence: Optional[float] = None
    raw_classification: Optional[str] = None
    is_quarantined: bool = False     # True for FUSION-NODE / pre-fused feeds
    has_associated_detections: bool = False
    coord_system: Optional[str] = None
    datum: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    clutter_prior: float = 0.20              # Stage 2 P(clutter | detection) in [0.01, 0.99]
    can_initiate: bool = True                # Stage 2 gate for spawning tentative tracks
    preprocess_flags: List[str] = field(default_factory=list)
    reported_stds: Optional[np.ndarray] = None  # Partial or full per-row stds (NaN where unreported)
    sensor_datum: Optional[str] = None          # Datum of sensor_location_z
    calibration_applied: bool = False           # Guard against applying clock/bias offsets twice


@dataclass
class GroundTruthTrack:
    filename: str
    team: str                        # BLUE (friendly) or RED (hostile)
    drone_name: str
    date_yymmdd: str
    takeoff_hhmm: str
    landing_hhmm: str
    df: pd.DataFrame                 # Sorted & deduplicated by timestamp_ns > 0, includes NEU pos/vel
    raw_start_ts_ns: Optional[int] = None  # Earliest valid raw timestamp_ns prior to coordinate filtering
    raw_end_ts_ns: Optional[int] = None    # Latest valid raw timestamp_ns prior to coordinate filtering
