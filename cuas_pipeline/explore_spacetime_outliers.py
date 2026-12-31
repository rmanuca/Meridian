#!/usr/bin/env python3
"""
Project Meridian — Space-Time Clustering & Outlier Exploration Tool.

Reads directly from `Testing datasets.zip` or an extracted campaign directory
(skipping nested .zip archives, __MACOSX/, and ._* entries), projects multi-frame
SAPIENT detections into episode-local NEU + scaled-time coordinates, tags
Stage 2-style 3D static radar clutter voxels, ranks outliers, and plots how
clustered the remaining data becomes as a function of removed outliers k.

Dependencies:
    pip install numpy pandas scipy scikit-learn matplotlib
    (optional for UTM_M sensors: pip install pyproj)

Example:
    python explore_spacetime_outliers.py \
        --input "Testing datasets.zip" \
        --scenario 1 --iteration 1 \
        --out-dir eda_s1_i1 \
        --method knn --k-nn 10 --v-ref 12.0 \
        --exclude-clutter-voxels
"""
from __future__ import annotations

import argparse
from os.path import join
import io
import math
import re
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import gamma
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.neighbors import LocalOutlierFactor

try:
    from pyproj import Transformer  # type: ignore
except ImportError:
    Transformer = None

# ---------------------------------------------------------------------------
# WGS 84 constants & filename parsers matching Testing datasets.zip layout
# ---------------------------------------------------------------------------
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_EP2 = (WGS84_A ** 2 - WGS84_B ** 2) / (WGS84_B ** 2)

EPISODE_PATH_RE = re.compile(
    r"Scenario\s+(?P<scen>\d+)[/\\]Iteration\s+(?P<iter>\d+)[/\\]"
    r"(?P<folder>SensorData|GroundTruthData)[/\\](?P<fname>[^/\\]+\.csv)$",
    re.IGNORECASE,
)
SENSOR_FILE_RE = re.compile(
    r"^(?P<team>[^_]+)_(?P<sensor_id>[^_]+)_(?P<modality>.+?)_"
    r"(?P<date>\d{6})_(?P<start>\d{4})_(?P<end>\d{4})\.csv$",
    re.IGNORECASE,
)
GT_FILE_RE = re.compile(
    r"^DroneTag_(?P<side>BLUE|RED)_(?P<date>\d{6})_(?P<start>\d{4})_"
    r"(?P<end>\d{4})_(?P<platform>.+)\.csv$",
    re.IGNORECASE,
)

# Spec-documented aliases & quarantined fusion nodes
SENSOR_CANONICAL_ALIAS = {"WVFX": "WCFX"}
QUARANTINED_SENSORS = {"LJJX"}
BEARING_ONLY_SENSORS = {"OEPS", "GTYT"}
POLAR_2D_SENSORS = {"WCFX", "WVFX", "ORFH", "EMXG", "EMXGA"}
SPHERICAL_3D_SENSORS = {"NJQL", "FGIX"}

# Alias lists for columns not quoted verbatim in the v3.1 markdown specs.
# Confirmed spec headers appear first where applicable.
_DEG_RE = re.compile(r"(?:^|[^A-Z])DEG(?:REE)?S?(?:[^A-Z]|$)")
_RAD_RE = re.compile(r"(?:^|[^A-Z])RAD(?:IAN)?S?(?:[^A-Z]|$)")
_KM_RE = re.compile(r"(?:^|[^A-Z])(?:KM|KILOMET(?:ER|RE)S?)(?:[^A-Z]|$)")

COL_ALIASES: Dict[str, List[str]] = {
    "timestamp": [
        "timestamp", "reportTimestamp", "detectionTimestamp", "time",
        "datetime", "utc_time", "unix_timestamp", "ts",
    ],
    "message_type": ["messageType", "message_type"],
    "coord_sys": ["location_coordinateSystem", "coordinateSystem"],
    "rb_coord_sys": ["rangeBearing_coordinateSystem", "range_bearing_coordinateSystem"],
    "sx": ["sensor_location_x", "sensor_lon", "sensor_lng"],
    "sy": ["sensor_location_y", "sensor_lat"],
    "sz": ["sensor_location_z", "sensor_alt"],
    "s_coord_sys": ["sensor_location_coordinateSystem"],
    "utm_zone": ["utmZone"],
    "object_id": ["objectId", "trackId", "track_id"],
    "report_id": ["reportId"],
    "confidence": [
        "confidence", "detectionConfidence",
        "classification_confidence", "classificationConfidence",
    ],
    "speed": ["speed", "velocity_mag", "ground_speed"],
    "vx": ["enuVelocity_eastRate", "velocity_x", "vx", "location_vx", "vel_x"],
    "vy": ["enuVelocity_northRate", "velocity_y", "vy", "location_vy", "vel_y"],
    "vz": ["enuVelocity_upRate", "velocity_z", "vz", "location_vz", "vel_z"],
    "gt_lat": ["latitude", "lat", "location_y"],
    "gt_lon": ["longitude", "lon", "lng", "location_x"],
    "gt_geo_alt": ["geo_altitude", "altitude_m"],
    "gt_alt": ["altitude", "baro_altitude"],
}


def resolve_target_xy_cols(
    columns: Sequence[str],
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """
    Return (x_col, y_col, z_col, hint) where hint is one of:
      'GENERIC'          -> location_x / location_y [ / location_z ]
      'EXPLICIT_LLA'     -> lon / lat [ / z ]
      'POLAR_OR_BEARING' -> range / azimuth [ / elevation ]
      'ANGLE_ONLY'       -> azimuth [ / elevation ] with no range
      None               -> no usable target columns found
    """
    norm_map = {c.lower().strip(): c for c in columns}

    def pick(cands: Sequence[str]) -> Optional[str]:
        for c in cands:
            if c.lower() in norm_map:
                return norm_map[c.lower()]
        return None

    xc = pick([
        "location_x", "location.x", "locationx", "location_x_m", "x_m",
        "pos_x", "position_x", "target_x", "target_location_x",
        "detection_location_x", "easting", "x",
    ])
    yc = pick([
        "location_y", "location.y", "locationy", "location_y_m", "y_m",
        "pos_y", "position_y", "target_y", "target_location_y",
        "detection_location_y", "northing", "y",
    ])
    zc = pick([
        "location_z", "location.z", "locationz", "location_z_m", "z_m",
        "pos_z", "position_z", "target_z", "target_location_z",
        "detection_location_z", "altitude_m", "geo_altitude", "altitude", "z",
    ])
    if xc and yc:
        return xc, yc, zc, "GENERIC"

    lon_c = pick([
        "location_longitude", "location_lon", "location_lng",
        "location.longitude", "location.lon", "location.lng",
        "target_lon", "target_lng", "target_longitude",
        "longitude_deg", "lon_deg", "longitude", "lon", "lng",
    ])
    lat_c = pick([
        "location_latitude", "location_lat",
        "location.latitude", "location.lat",
        "target_lat", "target_latitude",
        "latitude_deg", "lat_deg", "latitude", "lat",
    ])
    if lon_c and lat_c:
        return lon_c, lat_c, zc, "EXPLICIT_LLA"

    rng_c = pick([
        "rangebearing_range", "range_bearing_range",
        "rangebearing.range", "range_bearing.range", "rangebearing_r",
        "location_range", "range_m", "slant_range", "slantrange",
        "detection_range", "distance", "range",
    ])
    az_c = pick([
        "rangebearing_azimuth", "range_bearing_azimuth",
        "rangebearing.azimuth", "range_bearing.azimuth",
        "location_azimuth", "azimuth_deg", "azimuth_rad", "azimuthangle",
        "location_bearing", "bearing_deg", "bearing", "azimuth", "az",
    ])
    el_c = pick([
        "rangebearing_elevation", "range_bearing_elevation",
        "rangebearing.elevation", "range_bearing.elevation",
        "location_elevation", "elevation_deg", "elevation_rad",
        "elevationangle", "elevation", "el",
    ])
    if rng_c and az_c:
        return rng_c, az_c, el_c, "POLAR_OR_BEARING"
    if az_c:
        return None, az_c, el_c, "ANGLE_ONLY"

    return None, None, None, None


def find_col(columns: Sequence[str], key: str, *, required: bool = False) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in COL_ALIASES.get(key, [key]):
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(
            f"Could not find column for '{key}' (tried {COL_ALIASES.get(key)}). "
            f"Available columns: {list(columns)}"
        )
    return None


def strip_float_zero_suffix(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def parse_timestamps_to_ns(series: pd.Series) -> np.ndarray:
    """Convert ISO-8601 strings or Unix s/ms/us/ns numbers into int64 epoch ns."""
    na_val = np.iinfo(np.int64).min
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            return np.full(len(vals), na_val, dtype=np.int64)
        med = float(np.median(np.abs(finite)))
        if med >= 1e17:
            scale = 1.0
        elif med >= 1e14:
            scale = 1e3
        elif med >= 1e11:
            scale = 1e6
        else:
            scale = 1e9
        out = np.full(len(vals), na_val, dtype=np.int64)
        mask = np.isfinite(vals)
        out[mask] = (vals[mask] * scale).astype(np.int64)
        return out
    dt = pd.to_datetime(series, utc=True, errors="coerce")
    if hasattr(dt.dt, "as_unit"):
        dt = dt.dt.as_unit("ns")
    out = dt.astype("int64").to_numpy(copy=True)
    out[dt.isna().to_numpy()] = na_val
    return out


# ---------------------------------------------------------------------------
# Geodesy (WGS 84 <-> ECEF <-> local NEU) matching Meridian's NEU convention
# ---------------------------------------------------------------------------
def lla_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, h_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    n_val = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat ** 2)
    x = (n_val + h_m) * cos_lat * np.cos(lon)
    y = (n_val + h_m) * cos_lat * np.sin(lon)
    z = (n_val * (1.0 - WGS84_E2) + h_m) * sin_lat
    return x, y, z


def ecef_to_lla(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pole-safe Bowring inversion from ECEF (m) to WGS 84 degrees & ellipsoidal m."""
    p = np.hypot(x, y)
    lon = np.arctan2(y, x)
    theta = np.arctan2(z * WGS84_A, np.maximum(p, 1e-12) * WGS84_B)
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    lat = np.arctan2(
        z + WGS84_EP2 * WGS84_B * sin_t ** 3,
        p - WGS84_E2 * WGS84_A * cos_t ** 3,
    )
    sin_l, cos_l = np.sin(lat), np.cos(lat)
    n_val = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_l ** 2)
    h = np.where(
        np.abs(cos_l) > 1e-6,
        p / np.where(np.abs(cos_l) > 1e-6, cos_l, 1.0) - n_val,
        np.abs(z) / np.where(np.abs(sin_l) > 1e-6, np.abs(sin_l), 1.0) - n_val * (1.0 - WGS84_E2),
    )
    return np.degrees(lat), np.degrees(lon), h


def lla_to_neu(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    h_m: np.ndarray,
    lat0_deg: float,
    lon0_deg: float,
    h0_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project WGS 84 LLA into local tangent North-East-Up (m)."""
    x, y, z = lla_to_ecef(lat_deg, lon_deg, h_m)
    x0, y0, z0 = lla_to_ecef(np.array([lat0_deg]), np.array([lon0_deg]), np.array([h0_m]))
    dx, dy, dz = x - x0[0], y - y0[0], z - z0[0]
    lat0, lon0 = math.radians(lat0_deg), math.radians(lon0_deg)
    sl, cl = math.sin(lat0), math.cos(lat0)
    so, co = math.sin(lon0), math.cos(lon0)
    north = -sl * co * dx - sl * so * dy + cl * dz
    east = -so * dx + co * dy
    up = cl * co * dx + cl * so * dy + sl * dz
    return north, east, up


def detect_azimuth_to_rad(az: np.ndarray) -> np.ndarray:
    """Detect degree vs radian bearing scale (handles negative degree bearings < -pi)."""
    finite = az[np.isfinite(az)]
    if finite.size == 0:
        return az
    if np.nanmax(np.abs(finite)) > (2.0 * math.pi + 0.05) or np.nanmin(finite) < -math.pi:
        return np.radians(az)
    return az


def valid_lla_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(lat) & np.isfinite(lon)
        & (np.abs(lat) <= 90.0) & (np.abs(lon) <= 180.0)
        & ~((np.abs(lat) < 1e-4) & (np.abs(lon) < 1e-4))  # Exclude Null Island
    )


def convert_polar_angles_to_rad(
    az: np.ndarray,
    el: np.ndarray,
    coord_sys: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert full-column azimuth and elevation arrays to radians."""
    cs = (coord_sys or "").upper()
    if _DEG_RE.search(cs):
        return np.radians(az), np.radians(el)
    if _RAD_RE.search(cs):
        return az.copy(), el.copy()
    az_fin = az[np.isfinite(az)]
    el_fin = el[np.isfinite(el)]
    az_is_deg = az_fin.size > 0 and (
        np.max(np.abs(az_fin)) > (2.0 * math.pi + 0.05) or np.min(az_fin) < -math.pi
    )
    el_is_deg = el_fin.size > 0 and (np.max(np.abs(el_fin)) > (math.pi / 2.0 + 0.05))
    if az_is_deg or el_is_deg:
        return np.radians(az), np.radians(el)
    return az.copy(), el.copy()


def resolve_xy_to_lat_lon(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    coord_sys: Optional[str],
    utm_zone: Optional[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Map raw x, y, z into WGS 84 (lat_deg, lon_deg, h_m) and return mode tag."""
    cs = (coord_sys or "").upper().strip()
    if any(tok in cs for tok in ("RANGE", "AZIMUTH", "BEARING", "POLAR", "SPHERICAL")):
        return x, y, z, "POLAR_OR_BEARING"
    if "ECEF" in cs:
        lat, lon, h = ecef_to_lla(x, y, z)
        return lat, lon, h, "LLA"
    if "UTM" in cs:
        if Transformer is None or not utm_zone:
            warnings.warn(f"Skipping UTM_M conversion (pyproj={Transformer is not None}, zone={utm_zone!r}).")
            return np.full_like(x, np.nan), np.full_like(y, np.nan), z, "UNRESOLVED"
        m = re.match(r"^\s*(\d{1,2})\s*([NSns])\s*$", str(utm_zone))
        if not m:
            warnings.warn(f"Unrecognized utmZone={utm_zone!r}.")
            return np.full_like(x, np.nan), np.full_like(y, np.nan), z, "UNRESOLVED"
        epsg = (32600 if m.group(2).upper() == "N" else 32700) + int(m.group(1))
        tr = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        lon, lat = tr.transform(x, y)
        return np.asarray(lat), np.asarray(lon), z, "LLA"
    if any(tok in cs for tok in ("ENU", "NED", "NEU")) and "LAT" not in cs and "LNG" not in cs and "LON" not in cs:
        return x, y, z, f"LOCAL_{cs}"
    if "LAT_LNG" in cs or "LAT_LON" in cs:
        lat, lon = x.copy(), y.copy()
    elif "LNG_LAT" in cs or "LON_LAT" in cs:
        lon, lat = x.copy(), y.copy()
    else:
        lon, lat = x.copy(), y.copy()
    if _RAD_RE.search(cs):
        lat, lon = np.degrees(lat), np.degrees(lon)
    return lat, lon, z, "LLA"


# ---------------------------------------------------------------------------
# Archive / directory reader
# ---------------------------------------------------------------------------
@dataclass
class EpisodeEntry:
    scenario_id: int
    iteration_id: int
    sensor_files: List[Tuple[str, dict]]
    gt_files: List[Tuple[str, dict]]


class DataSource:
    """Unified reader for Testing datasets.zip or an extracted folder."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.is_zip = path.is_file() and path.suffix.lower() == ".zip"
        self._zf: Optional[zipfile.ZipFile] = zipfile.ZipFile(path, "r") if self.is_zip else None

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()

    def list_csv_entries(self) -> List[Tuple[str, int]]:
        out: List[Tuple[str, int]] = []
        if self.is_zip and self._zf is not None:
            for info in self._zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename
                base = Path(name).name
                if "__MACOSX" in name or base.startswith("._") or name.lower().endswith(".zip"):
                    continue
                if name.lower().endswith(".csv"):
                    out.append((name, info.file_size))
        else:
            for fp in sorted(self.path.rglob("*.csv")):
                rel = str(fp.relative_to(self.path))
                if "__MACOSX" in rel or fp.name.startswith("._"):
                    continue
                out.append((rel, fp.stat().st_size))
        return out

    def read_csv(self, entry_name: str) -> pd.DataFrame:
        def _parse(buf) -> pd.DataFrame:
            try:
                df = pd.read_csv(buf, encoding="utf-8-sig", low_memory=False)
            except pd.errors.EmptyDataError:
                return pd.DataFrame()
            if len(df.columns) == 1:
                hdr = str(df.columns[0])
                for sep in (";", "\t"):
                    if sep in hdr:
                        if isinstance(buf, io.BytesIO):
                            buf.seek(0)
                        df = pd.read_csv(buf, encoding="utf-8-sig", sep=sep, low_memory=False)
                        break
            return df

        if self.is_zip and self._zf is not None:
            raw = self._zf.read(entry_name)
            if len(raw) < 10:
                return pd.DataFrame()
            return _parse(io.BytesIO(raw))
        fp = self.path / entry_name
        if fp.stat().st_size < 10:
            return pd.DataFrame()
        return _parse(fp)


def discover_episodes(ds: DataSource) -> Dict[Tuple[int, int], EpisodeEntry]:
    episodes: Dict[Tuple[int, int], EpisodeEntry] = {}
    for name, size_b in ds.list_csv_entries():
        m = EPISODE_PATH_RE.search(name)
        if not m:
            continue
        key = (int(m.group("scen")), int(m.group("iter")))
        ep = episodes.setdefault(key, EpisodeEntry(key[0], key[1], [], []))
        fname = m.group("fname")
        if m.group("folder").lower() == "sensordata":
            sm = SENSOR_FILE_RE.match(fname)
            meta = sm.groupdict() if sm else {"team": "UNK", "sensor_id": fname[:4], "modality": "UNKNOWN"}
            meta["fname"] = fname
            meta["size_bytes"] = size_b
            ep.sensor_files.append((name, meta))
        else:
            gm = GT_FILE_RE.match(fname)
            meta = gm.groupdict() if gm else {"side": "UNK", "platform": fname}
            meta["fname"] = fname
            meta["size_bytes"] = size_b
            ep.gt_files.append((name, meta))
    return episodes


# ---------------------------------------------------------------------------
# Episode ingestion into unified NEU + time DataFrame
# ---------------------------------------------------------------------------
def _backfill_sensor_pose(
    df: pd.DataFrame,
    sx_c: Optional[str],
    sy_c: Optional[str],
    sz_c: Optional[str],
    scs_c: Optional[str],
    utm_zone: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    if not (sx_c and sy_c):
        return np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    sx = pd.to_numeric(df[sx_c], errors="coerce").to_numpy(dtype=np.float64)
    sy = pd.to_numeric(df[sy_c], errors="coerce").to_numpy(dtype=np.float64)
    sz = pd.to_numeric(df[sz_c], errors="coerce").to_numpy(dtype=np.float64) if sz_c else np.zeros(n)
    scs = str(df[scs_c].dropna().iloc[0]) if (scs_c and df[scs_c].notna().any()) else ""
    s_lat, s_lon, s_h, _ = resolve_xy_to_lat_lon(sx, sy, np.nan_to_num(sz, nan=0.0), scs, utm_zone)
    vm = valid_lla_mask(s_lat, s_lon)
    if vm.any():
        s_lat = np.where(vm, s_lat, np.nanmedian(s_lat[vm]))
        s_lon = np.where(vm, s_lon, np.nanmedian(s_lon[vm]))
        h_med = float(np.nanmedian(s_h[vm])) if np.isfinite(s_h[vm]).any() else 0.0
        s_h = np.where(np.isfinite(s_h), s_h, h_med)
    return s_lat, s_lon, s_h


def load_episode(
    ds: DataSource,
    ep: EpisodeEntry,
    *,
    include_quarantined: bool = False,
    geofence_m: float = 15000.0,
    swap_lat_lon: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Tuple[float, float, float]]:
    """
    Returns (sensor_df, gt_df, inventory_df, origin_lla).
    sensor_df contains NEU meters, absolute alt_m, t_ns, t_rel_s, metadata flags,
    and speed_mps. Set swap_lat_lon=True for unlabeled episodes whose sensors
    all mislabel (lon, lat) as LAT_LNG.
    """
    def _rescue_mirror_swap_by_file(
        la: np.ndarray,
        lo: np.ndarray,
        file_keys: np.ndarray,
        lat0: float,
        lon0: float,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        la_out = la.copy()
        lo_out = lo.copy()
        swap_mask = np.zeros(len(la), dtype=bool)
        for fk in pd.unique(file_keys):
            fm = (file_keys == fk) & np.isfinite(la_out) & np.isfinite(lo_out)
            if not fm.any():
                continue
            la_f, lo_f = la_out[fm], lo_out[fm]
            med_la, med_lo = float(np.nanmedian(la_f)), float(np.nanmedian(lo_f))
            med_d_orig = math.hypot(med_la - lat0, med_lo - lon0)
            med_d_swap = math.hypot(med_lo - lat0, med_la - lon0)
            can_swap = (np.abs(lo_f) <= 90.0) & (np.abs(la_f) <= 180.0)
            if med_d_orig > 1.0 and med_d_swap < 1.0:
                # Per-file consensus: swap the whole file so far-field tracks
                # (1.0–2.7 deg out) are never split from the local detections.
                s_f = can_swap
            else:
                d_orig = np.hypot(la_f - lat0, lo_f - lon0)
                d_swap = np.hypot(lo_f - lat0, la_f - lon0)
                s_f = can_swap & (d_orig > 1.0) & (d_swap < 5.0) & (d_swap < 0.25 * d_orig)
            if s_f.any():
                idx_f = np.flatnonzero(fm)[s_f]
                la_new = lo_out[idx_f].copy()
                lo_new = la_out[idx_f].copy()
                la_out[idx_f] = la_new
                lo_out[idx_f] = lo_new
                swap_mask[idx_f] = True
        return la_out, lo_out, int(swap_mask.sum())

    raw_sensor_frames: List[pd.DataFrame] = []
    inv_rows: List[dict] = []
    tier1_poses: List[Tuple[float, float, float]] = []
    tier3_targets: List[Tuple[float, float, float]] = []

    for entry_name, meta in ep.sensor_files:
        sid_raw = str(meta.get("sensor_id", "UNK")).upper()
        sid = SENSOR_CANONICAL_ALIAS.get(sid_raw, sid_raw)
        team = str(meta.get("team", "UNK"))
        modality = str(meta.get("modality", "UNKNOWN")).upper()
        is_quar = sid in QUARANTINED_SENSORS
        try:
            df = ds.read_csv(entry_name)
        except Exception as exc:
            inv_rows.append({"file": meta["fname"], "team": team, "sensor_id": sid, "modality": modality, "size_bytes": meta["size_bytes"], "rows_raw": 0, "rows_used": 0, "status": f"read_error:{exc}"})
            continue
        rows_raw = len(df)
        if rows_raw == 0:
            inv_rows.append({"file": meta["fname"], "team": team, "sensor_id": sid, "modality": modality, "size_bytes": meta["size_bytes"], "rows_raw": 0, "rows_used": 0, "status": "empty"})
            continue

        # Capture static sensor pose before any messageType/column skips
        uz_c = find_col(df.columns, "utm_zone")
        uz_val = str(df[uz_c].dropna().iloc[0]) if (uz_c and df[uz_c].notna().any()) else None
        sx_c = find_col(df.columns, "sx")
        sy_c = find_col(df.columns, "sy")
        sz_c = find_col(df.columns, "sz")
        scs_c = find_col(df.columns, "s_coord_sys")
        s_lat, s_lon, s_h = _backfill_sensor_pose(df, sx_c, sy_c, sz_c, scs_c, utm_zone=uz_val)
        if swap_lat_lon:
            s_lat, s_lon = s_lon.copy(), s_lat.copy()
        svm = valid_lla_mask(s_lat, s_lon)
        if svm.any():
            tier1_poses.append((float(np.nanmedian(s_lat[svm])), float(np.nanmedian(s_lon[svm])), float(np.nanmedian(s_h[svm]))))

        # Keep only detection rows if messageType mixes statuses/registrations
        mt_c = find_col(df.columns, "message_type")
        if mt_c:
            det_mask = df[mt_c].astype(str).str.contains("detect", case=False, na=False)
            if det_mask.any() and not det_mask.all():
                pos_idx = np.flatnonzero(det_mask.to_numpy())
                df = df.iloc[pos_idx].reset_index(drop=True)
                s_lat, s_lon, s_h = s_lat[pos_idx], s_lon[pos_idx], s_h[pos_idx]
        n_rows = len(df)
        if n_rows == 0:
            inv_rows.append({"file": meta["fname"], "team": team, "sensor_id": sid, "modality": modality, "size_bytes": meta["size_bytes"], "rows_raw": rows_raw, "rows_used": 0, "status": "no_detections"})
            continue

        if sid in BEARING_ONLY_SENSORS:
            inv_rows.append({"file": meta["fname"], "team": team, "sensor_id": sid, "modality": modality, "size_bytes": meta["size_bytes"], "rows_raw": rows_raw, "rows_used": 0, "status": "bearing_1d_skipped"})
            continue
        if is_quar and not include_quarantined:
            inv_rows.append({"file": meta["fname"], "team": team, "sensor_id": sid, "modality": modality, "size_bytes": meta["size_bytes"], "rows_raw": rows_raw, "rows_used": 0, "status": "quarantined_ljjx"})
            continue

        ts_c = find_col(df.columns, "timestamp")
        if not ts_c:
            print(f"[SKIP] {meta['fname']} — missing timestamp column. Available: {list(df.columns)}")
            inv_rows.append({"file": meta["fname"], "team": team, "sensor_id": sid, "modality": modality, "size_bytes": meta["size_bytes"], "rows_raw": rows_raw, "rows_used": 0, "status": "missing_timestamp"})
            continue
        t_ns = parse_timestamps_to_ns(df[ts_c])

        x_c, y_c, z_c, xy_hint = resolve_target_xy_cols(df.columns)
        if xy_hint == "ANGLE_ONLY":
            print(f"[SKIP] {meta['fname']} — angle-only ({y_c}{', ' + z_c if z_c else ''}, no range column); sensor pose recorded.")
            inv_rows.append({"file": meta["fname"], "team": team, "sensor_id": sid, "modality": modality, "size_bytes": meta["size_bytes"], "rows_raw": rows_raw, "rows_used": 0, "status": "angle_only_no_range"})
            continue
        if not x_c or not y_c:
            print(f"[SKIP] {meta['fname']} — missing x/y columns. Available: {list(df.columns)}")
            inv_rows.append({"file": meta["fname"], "team": team, "sensor_id": sid, "modality": modality, "size_bytes": meta["size_bytes"], "rows_raw": rows_raw, "rows_used": 0, "status": "missing_xy_cols"})
            continue

        cs_c = find_col(df.columns, "rb_coord_sys" if xy_hint == "POLAR_OR_BEARING" else "coord_sys") or find_col(df.columns, "coord_sys")
        cs_val = str(df[cs_c].dropna().iloc[0]) if (cs_c and df[cs_c].notna().any()) else ""
        is_km = bool(_KM_RE.search(cs_val.upper()))

        x_raw = pd.to_numeric(df[x_c], errors="coerce").to_numpy(dtype=np.float64)
        y_raw = pd.to_numeric(df[y_c], errors="coerce").to_numpy(dtype=np.float64)
        z_raw = pd.to_numeric(df[z_c], errors="coerce").to_numpy(dtype=np.float64) if z_c else np.full(n_rows, np.nan)

        if xy_hint == "EXPLICIT_LLA":
            cs_for_resolve = "LNG_LAT_RAD_M" if _RAD_RE.search(cs_val.upper()) else "LNG_LAT_DEG_M"
        elif xy_hint == "POLAR_OR_BEARING":
            cs_for_resolve = cs_val if any(t in cs_val.upper() for t in ("RANGE", "AZIMUTH", "BEARING", "POLAR", "SPHERICAL")) else f"RANGE_BEARING_{cs_val}"
        else:
            cs_for_resolve = cs_val

        lat, lon, h, mode = resolve_xy_to_lat_lon(x_raw, y_raw, z_raw, cs_for_resolve, uz_val)
        if mode == "LLA" and swap_lat_lon:
            lat, lon = lon.copy(), lat.copy()
        if mode == "LLA":
            tvm = valid_lla_mask(lat, lon)
            if tvm.any():
                h_ok = h[tvm]
                tier3_targets.append((float(np.nanmedian(lat[tvm])), float(np.nanmedian(lon[tvm])), float(np.nanmedian(h_ok)) if np.isfinite(h_ok).any() else 0.0))

        has_finite_z = (z_c is not None) and bool(np.isfinite(z_raw).any())
        has_nonzero_el = has_finite_z and bool(np.nanmax(np.abs(z_raw)) > 1e-6)
        if mode == "POLAR_OR_BEARING":
            r_scaled = x_raw * (1000.0 if is_km else 1.0)
            r_fin = r_scaled[np.isfinite(r_scaled)]
            if r_fin.size > 0 and (np.nanmax(r_fin) <= 1.01 or (r_fin.size >= 5 and np.nanstd(r_fin) < 1e-3)):
                print(f"[SKIP] {meta['fname']} — placeholder constant range ({float(np.nanmedian(r_fin)):.2f} m).")
                inv_rows.append({"file": meta["fname"], "team": team, "sensor_id": sid, "modality": modality, "size_bytes": meta["size_bytes"], "rows_raw": rows_raw, "rows_used": 0, "status": "placeholder_const_range"})
                continue
            is_2d = (not has_finite_z) or ((sid in POLAR_2D_SENSORS) and (not has_nonzero_el))
            az_rad, el_rad = convert_polar_angles_to_rad(y_raw, z_raw, cs_val)
            x_store = r_scaled
            y_store = az_rad
            z_store = np.zeros(n_rows) if is_2d else np.nan_to_num(el_rad, nan=0.0)
        else:
            is_2d = (sid in POLAR_2D_SENSORS) or ("POLAR_2D" in cs_val.upper()) or (not has_finite_z)
            scale = 1000.0 if (is_km and mode.startswith("LOCAL_")) else 1.0
            x_store, y_store, z_store = x_raw * scale, y_raw * scale, z_raw * scale

        oid_c = find_col(df.columns, "object_id")
        conf_c = find_col(df.columns, "confidence")
        spd_c = find_col(df.columns, "speed")
        vx_c, vy_c, vz_c = find_col(df.columns, "vx"), find_col(df.columns, "vy"), find_col(df.columns, "vz")
        if spd_c:
            speed = pd.to_numeric(df[spd_c], errors="coerce").to_numpy(dtype=np.float64)
        elif vx_c and vy_c:
            vx = pd.to_numeric(df[vx_c], errors="coerce").to_numpy(dtype=np.float64)
            vy = pd.to_numeric(df[vy_c], errors="coerce").to_numpy(dtype=np.float64)
            vz = pd.to_numeric(df[vz_c], errors="coerce").to_numpy(dtype=np.float64) if vz_c else 0.0
            speed = np.sqrt(vx ** 2 + vy ** 2 + np.nan_to_num(vz, nan=0.0) ** 2)
        else:
            speed = np.full(n_rows, np.nan)

        conf = pd.to_numeric(df[conf_c], errors="coerce").to_numpy(dtype=np.float64) if conf_c else np.full(n_rows, np.nan)
        conf = np.where(np.isfinite(conf) & (conf <= 1e-6), np.nan, conf)
        obj_id = strip_float_zero_suffix(df[oid_c]) if oid_c else pd.Series(["NA"] * n_rows)

        out = pd.DataFrame({
            "t_ns": t_ns,
            "lat_or_x": lat,
            "lon_or_y": lon,
            "h_or_z": h,
            "x_raw": x_store,
            "y_raw": y_store,
            "z_raw": z_store,
            "coord_mode": mode,
            "coord_sys": cs_val,
            "s_lat": s_lat,
            "s_lon": s_lon,
            "s_h": s_h,
            "team": team,
            "sensor_id": sid,
            "sensor_key": f"{team}_{sid}",
            "modality": modality.split("--")[0],
            "object_id": obj_id.to_numpy(),
            "confidence": conf,
            "speed_mps": speed,
            "is_2d": bool(is_2d),
            "is_radar": "RADAR" in modality,
            "is_quarantined": is_quar,
            "file": meta["fname"],
        })
        raw_sensor_frames.append(out)
        inv_rows.append({"file": meta["fname"], "team": team, "sensor_id": sid, "modality": modality, "size_bytes": meta["size_bytes"], "rows_raw": rows_raw, "rows_used": n_rows, "status": "loaded"})

    # Load Ground Truth (if labeled episode)
    gt_frames: List[pd.DataFrame] = []
    tier2_gt: List[Tuple[float, float, float]] = []
    for entry_name, meta in ep.gt_files:
        try:
            gdf = ds.read_csv(entry_name)
        except Exception:
            continue
        if len(gdf) == 0:
            continue
        ts_c = find_col(gdf.columns, "timestamp")
        lat_c = find_col(gdf.columns, "gt_lat")
        lon_c = find_col(gdf.columns, "gt_lon")
        if not (ts_c and lat_c and lon_c):
            print(f"[SKIP GT] {meta['fname']} — missing ts/lat/lon. Available: {list(gdf.columns)}")
            continue
        ga_c = find_col(gdf.columns, "gt_geo_alt")
        ba_c = find_col(gdf.columns, "gt_alt")
        lat = pd.to_numeric(gdf[lat_c], errors="coerce").to_numpy(dtype=np.float64)
        lon = pd.to_numeric(gdf[lon_c], errors="coerce").to_numpy(dtype=np.float64)
        geo_alt = pd.to_numeric(gdf[ga_c], errors="coerce").to_numpy(dtype=np.float64) if ga_c else np.full(len(gdf), np.nan)
        baro_alt = pd.to_numeric(gdf[ba_c], errors="coerce").to_numpy(dtype=np.float64) if ba_c else np.full(len(gdf), np.nan)
        both = np.isfinite(geo_alt) & np.isfinite(baro_alt)
        offset = float(np.nanmedian(geo_alt[both] - baro_alt[both])) if both.any() else 0.0
        alt = np.where(np.isfinite(geo_alt), geo_alt, baro_alt + offset)
        vm = valid_lla_mask(lat, lon)
        if vm.any():
            tier2_gt.append((float(np.nanmedian(lat[vm])), float(np.nanmedian(lon[vm])), float(np.nanmedian(alt[vm])) if np.isfinite(alt[vm]).any() else 0.0))
        gt_frames.append(pd.DataFrame({
            "t_ns": parse_timestamps_to_ns(gdf[ts_c]),
            "lat": lat, "lon": lon, "alt_m": np.nan_to_num(alt, nan=0.0),
            "side": meta.get("side", "UNK"),
            "platform": meta.get("platform", "UNK"),
            "uav_file": meta["fname"],
        }))

    # Prefer GT when available so mislabelled LAT_LNG tags across all sensors
    # cannot flip the episode origin; fall back to sensor poses then targets.
    origin_pool = tier2_gt or tier1_poses or tier3_targets
    if not origin_pool:
        raise RuntimeError(f"Could not establish local NEU origin for S{ep.scenario_id}/I{ep.iteration_id}.")
    arr = np.asarray(origin_pool, dtype=np.float64)
    origin_lla = (float(np.nanmedian(arr[:, 0])), float(np.nanmedian(arr[:, 1])), float(np.nanmedian(arr[:, 2])))
    lat0, lon0, h0 = origin_lla
    if swap_lat_lon:
        print(f"[INFO] Explicit --swap-lat-lon applied to sensor poses and LLA target rows (origin={lat0:.6f}, {lon0:.6f}).")

    sensor_df = pd.concat(raw_sensor_frames, ignore_index=True) if raw_sensor_frames else pd.DataFrame()
    if len(sensor_df) > 0:
        file_keys = sensor_df["file"].to_numpy()
        # Rescue mirror-swapped (lat, lon) sensor poses before NEU projection
        s_la_all = sensor_df["s_lat"].to_numpy(dtype=np.float64)
        s_lo_all = sensor_df["s_lon"].to_numpy(dtype=np.float64)
        s_la_all, s_lo_all, n_pose_swapped = _rescue_mirror_swap_by_file(s_la_all, s_lo_all, file_keys, lat0, lon0)
        sensor_df["s_lat"] = s_la_all
        sensor_df["s_lon"] = s_lo_all

        n_arr = np.full(len(sensor_df), np.nan)
        e_arr = np.full(len(sensor_df), np.nan)
        u_arr = np.full(len(sensor_df), np.nan)
        alt_arr = np.full(len(sensor_df), np.nan)
        n_tgt_swapped = 0

        lla_mask = sensor_df["coord_mode"].to_numpy() == "LLA"
        if lla_mask.any():
            la = sensor_df.loc[lla_mask, "lat_or_x"].to_numpy(dtype=np.float64)
            lo = sensor_df.loc[lla_mask, "lon_or_y"].to_numpy(dtype=np.float64)
            hh = np.nan_to_num(sensor_df.loc[lla_mask, "h_or_z"].to_numpy(dtype=np.float64), nan=h0)
            la, lo, n_tgt_swapped = _rescue_mirror_swap_by_file(la, lo, file_keys[lla_mask], lat0, lon0)
            if n_tgt_swapped:
                sensor_df.loc[lla_mask, "lat_or_x"] = la
                sensor_df.loc[lla_mask, "lon_or_y"] = lo
            nv, ev, uv = lla_to_neu(la, lo, hh, lat0, lon0, h0)
            n_arr[lla_mask], e_arr[lla_mask], u_arr[lla_mask] = nv, ev, uv
            alt_arr[lla_mask] = hh

        if n_pose_swapped or n_tgt_swapped:
            print(f"[INFO] Mirror-swap repair applied: {n_tgt_swapped:,} target rows, {n_pose_swapped:,} sensor-pose rows.")

        local_mask = sensor_df["coord_mode"].str.startswith("LOCAL_").to_numpy() | (sensor_df["coord_mode"].to_numpy() == "POLAR_OR_BEARING")
        if local_mask.any():
            idx = np.flatnonzero(local_mask)
            s_la = sensor_df.loc[idx, "s_lat"].to_numpy(dtype=np.float64)
            s_lo = sensor_df.loc[idx, "s_lon"].to_numpy(dtype=np.float64)
            s_hh = np.nan_to_num(sensor_df.loc[idx, "s_h"].to_numpy(dtype=np.float64), nan=h0)
            ok_pose = valid_lla_mask(s_la, s_lo)
            sn, se, su = np.zeros(len(idx)), np.zeros(len(idx)), np.zeros(len(idx))
            if ok_pose.any():
                sn[ok_pose], se[ok_pose], su[ok_pose] = lla_to_neu(s_la[ok_pose], s_lo[ok_pose], s_hh[ok_pose], lat0, lon0, h0)
            cm = sensor_df.loc[idx, "coord_mode"].to_numpy()
            xr = sensor_df.loc[idx, "x_raw"].to_numpy(dtype=np.float64)
            yr = sensor_df.loc[idx, "y_raw"].to_numpy(dtype=np.float64)
            zr = np.nan_to_num(sensor_df.loc[idx, "z_raw"].to_numpy(dtype=np.float64), nan=0.0)
            for k_row in range(len(idx)):
                if not ok_pose[k_row]:
                    continue
                if cm[k_row] == "LOCAL_ENU":
                    dn, de, du = yr[k_row], xr[k_row], zr[k_row]
                elif cm[k_row] == "LOCAL_NED":
                    dn, de, du = xr[k_row], yr[k_row], -zr[k_row]
                elif cm[k_row] == "LOCAL_NEU":
                    dn, de, du = xr[k_row], yr[k_row], zr[k_row]
                else:
                    rng_m = xr[k_row]
                    if not (np.isfinite(rng_m) and rng_m > 0):
                        continue
                    az_r, el_r = yr[k_row], zr[k_row]
                    rh = rng_m * math.cos(el_r)
                    dn, de, du = rh * math.cos(az_r), rh * math.sin(az_r), rng_m * math.sin(el_r)
                n_arr[idx[k_row]] = sn[k_row] + dn
                e_arr[idx[k_row]] = se[k_row] + de
                u_arr[idx[k_row]] = su[k_row] + du
                alt_arr[idx[k_row]] = s_hh[k_row] + du

        sensor_df["n_m"] = n_arr
        sensor_df["e_m"] = e_arr
        sensor_df["u_m"] = u_arr
        sensor_df["alt_m"] = alt_arr
        sensor_df["horiz_dist_m"] = np.hypot(n_arr, e_arr)
        sensor_df["is_valid_pos"] = (
            np.isfinite(n_arr) & np.isfinite(e_arr) & np.isfinite(u_arr)
            & (sensor_df["t_ns"] > np.iinfo(np.int64).min + 1)
        )
        sensor_df["is_geofence_outlier"] = sensor_df["is_valid_pos"] & (sensor_df["horiz_dist_m"] > geofence_m)
        sensor_df = sensor_df[sensor_df["is_valid_pos"]].copy().reset_index(drop=True)

    gt_df = pd.concat(gt_frames, ignore_index=True) if gt_frames else pd.DataFrame()
    if len(gt_df) > 0:
        gt_df = gt_df[valid_lla_mask(gt_df["lat"].to_numpy(), gt_df["lon"].to_numpy())].copy()
        gn, ge, gu = lla_to_neu(
            gt_df["lat"].to_numpy(), gt_df["lon"].to_numpy(), gt_df["alt_m"].to_numpy(),
            lat0, lon0, h0,
        )
        gt_df["n_m"], gt_df["e_m"], gt_df["u_m"] = gn, ge, gu

    t0_candidates = []
    if len(sensor_df) > 0:
        t0_candidates.append(int(sensor_df["t_ns"].min()))
    if len(gt_df) > 0:
        t0_candidates.append(int(gt_df["t_ns"].min()))
    t0_ns = min(t0_candidates) if t0_candidates else 0
    if len(sensor_df) > 0:
        sensor_df["t_rel_s"] = (sensor_df["t_ns"] - t0_ns) * 1e-9
    if len(gt_df) > 0:
        gt_df["t_rel_s"] = (gt_df["t_ns"] - t0_ns) * 1e-9

    inv_df = pd.DataFrame(inv_rows)
    return sensor_df, gt_df, inv_df, origin_lla


def apply_domain_gate(
    df: pd.DataFrame,
    *,
    max_range_m: Optional[float] = 5000.0,
    min_alt_m: Optional[float] = -50.0,
    max_alt_m: Optional[float] = 1000.0,
    max_speed_mps: Optional[float] = 60.0,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Filter non-UAS far-field / airliner / underground glitch detections using
    horizontal range, absolute altitude (alt_m, invariant to episode h0), and speed.
    Pass None for any bound to disable that check.
    """
    n = len(df)
    stats = {
        "dropped_range": 0,
        "dropped_alt_low": 0,
        "dropped_alt_high": 0,
        "dropped_speed": 0,
        "dropped_any": 0,
    }
    if n == 0:
        return df.copy(), stats

    drop_mask = np.zeros(n, dtype=bool)
    if max_range_m is not None and max_range_m > 0:
        m = df["horiz_dist_m"].to_numpy(dtype=np.float64) > max_range_m
        stats["dropped_range"] = int(m.sum())
        drop_mask |= m

    alt_vals = df["alt_m"].to_numpy(dtype=np.float64) if "alt_m" in df.columns else df["u_m"].to_numpy(dtype=np.float64)
    if min_alt_m is not None:
        m = alt_vals < min_alt_m
        stats["dropped_alt_low"] = int(m.sum())
        drop_mask |= m
    if max_alt_m is not None and max_alt_m > 0:
        m = alt_vals > max_alt_m
        stats["dropped_alt_high"] = int(m.sum())
        drop_mask |= m

    if max_speed_mps is not None and max_speed_mps > 0:
        spd = df["speed_mps"].to_numpy(dtype=np.float64)
        m = np.isfinite(spd) & (spd > max_speed_mps)
        stats["dropped_speed"] = int(m.sum())
        drop_mask |= m

    stats["dropped_any"] = int(drop_mask.sum())
    return df.loc[~drop_mask].copy(), stats


def collapse_consecutive_frozen(
    df: pd.DataFrame,
    *,
    eps_m: float = 0.05,
) -> Tuple[pd.DataFrame, int]:
    """
    Collapse consecutive held/frozen positions per (sensor_key, object_id) sorted
    by t_ns, keeping the first row of each stationary run and dropping subsequent
    rows within eps_m (3D NEU) of the last kept row. Call AFTER
    tag_static_radar_clutter() so static voxel hit counts stay intact.
    """
    n = len(df)
    if n == 0 or eps_m <= 0:
        return df.copy(), 0

    order_df = df[["sensor_key", "object_id", "t_ns", "n_m", "e_m", "u_m"]].copy()
    order_df["_orig_pos"] = np.arange(n, dtype=np.int64)
    order_df = order_df.sort_values(["sensor_key", "object_id", "t_ns"], kind="mergesort")

    s_keys = order_df["sensor_key"].to_numpy()
    o_ids = order_df["object_id"].to_numpy()
    nm = order_df["n_m"].to_numpy(dtype=np.float64)
    em = order_df["e_m"].to_numpy(dtype=np.float64)
    um = order_df["u_m"].to_numpy(dtype=np.float64)
    orig_pos = order_df["_orig_pos"].to_numpy()

    eps2 = eps_m * eps_m
    keep_pos = np.ones(n, dtype=bool)
    last_s = None
    last_o = None
    last_n = last_e = last_u = 0.0
    for i in range(n):
        sk = s_keys[i]
        oi = o_ids[i]
        if sk != last_s or oi != last_o:
            last_s, last_o = sk, oi
            last_n, last_e, last_u = nm[i], em[i], um[i]
            continue
        dn = nm[i] - last_n
        de = em[i] - last_e
        du = um[i] - last_u
        if (dn * dn + de * de + du * du) <= eps2:
            keep_pos[orig_pos[i]] = False
        else:
            last_n, last_e, last_u = nm[i], em[i], um[i]

    n_removed = int((~keep_pos).sum())
    return df.iloc[np.flatnonzero(keep_pos)].copy(), n_removed


# ---------------------------------------------------------------------------
# Stage 2-aligned 3D static radar clutter voxel tagging
# ---------------------------------------------------------------------------
def tag_static_radar_clutter(
    df: pd.DataFrame,
    *,
    cell_xy_m: float = 15.0,
    cell_z_m: float = 25.0,
    max_speed_mps: float = 1.2,
    min_hits: int = 25,
    min_span_s: float = 30.0,
) -> pd.Series:
    """Flag recurring low-speed radar voxels matching Stage 2 Pass B thresholds."""
    if len(df) == 0:
        return pd.Series(dtype=bool)
    work = df[["sensor_key", "object_id", "n_m", "e_m", "u_m", "t_rel_s", "speed_mps", "is_radar"]].copy()
    # Finite-difference speed fallback where sensor omits velocity
    missing_spd = ~np.isfinite(work["speed_mps"])
    if missing_spd.any() and work["object_id"].nunique() > 1:
        work = work.sort_values(["sensor_key", "object_id", "t_rel_s"])
        dt = work.groupby(["sensor_key", "object_id"])["t_rel_s"].diff()
        dn = work.groupby(["sensor_key", "object_id"])["n_m"].diff()
        de = work.groupby(["sensor_key", "object_id"])["e_m"].diff()
        du = work.groupby(["sensor_key", "object_id"])["u_m"].diff()
        est = np.sqrt(dn ** 2 + de ** 2 + du ** 2) / dt.where(dt > 1e-3, np.nan)
        work.loc[missing_spd, "speed_mps"] = est.reindex(df.index)[missing_spd]
        work = work.reindex(df.index)

    low_radar = work["is_radar"] & (work["speed_mps"].fillna(0.0) <= max_speed_mps)
    ix = np.floor(work["n_m"] / cell_xy_m).astype(np.int64)
    iy = np.floor(work["e_m"] / cell_xy_m).astype(np.int64)
    iz = np.floor(work["u_m"] / cell_z_m).astype(np.int64)
    voxels = pd.DataFrame({"ix": ix, "iy": iy, "iz": iz, "t": work["t_rel_s"]})[low_radar]
    if len(voxels) == 0:
        return pd.Series(False, index=df.index)
    agg = voxels.groupby(["ix", "iy", "iz"])["t"].agg(count="count", tmin="min", tmax="max")
    bad = agg[(agg["count"] >= min_hits) & ((agg["tmax"] - agg["tmin"]) >= min_span_s)]
    bad_idx = set(bad.index)
    keys = zip(ix.to_numpy(), iy.to_numpy(), iz.to_numpy())
    flags = np.fromiter((k in bad_idx for k in keys), dtype=bool, count=len(df)) & work["is_radar"].to_numpy()
    return pd.Series(flags, index=df.index)


# ---------------------------------------------------------------------------
# Outlier scoring & clustering metrics
# ---------------------------------------------------------------------------
def compute_outlier_scores(
    pts: np.ndarray,
    method: str = "knn",
    k_nn: int = 10,
    seed: int = 42,
) -> np.ndarray:
    n = len(pts)
    k_eff = max(2, min(k_nn, n - 1))
    if method == "knn":
        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=k_eff + 1, workers=-1)
        return np.mean(dists[:, 1:], axis=1)
    if method == "lof":
        lof = LocalOutlierFactor(n_neighbors=k_eff, n_jobs=-1)
        lof.fit_predict(pts)
        scores = -lof.negative_outlier_factor_
        finite = scores[np.isfinite(scores)]
        cap = float(np.max(finite) * 1.5) if finite.size else 10.0
        return np.nan_to_num(scores, nan=0.0, posinf=cap)
    if method == "iforest":
        iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
        iso.fit(pts)
        return -iso.score_samples(pts)
    raise ValueError(f"Unsupported outlier method: {method}")


def hopkins_statistic(
    pts: np.ndarray,
    rng: np.random.Generator,
    *,
    max_m: int = 250,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    n_trials: int = 5,
    tree: Optional[cKDTree] = None,
) -> float:
    """Scale-safe Hopkins statistic (H~0.5 random, H->1.0 strongly clustered)."""
    n = len(pts)
    if n < 20:
        return np.nan
    m = int(min(max_m, max(20, int(0.10 * n)), n // 2))
    lo, hi = (pts.min(axis=0), pts.max(axis=0)) if bounds is None else bounds
    span = hi - lo
    active = span > 1e-12
    if not np.any(active):
        return np.nan
    pts_a = pts[:, active]
    lo_a, hi_a = lo[active], hi[active]
    d_eff = pts_a.shape[1]
    kd = tree if (tree is not None and bool(np.all(active))) else cKDTree(pts_a)
    vals = []
    for _ in range(n_trials):
        idx = rng.choice(n, size=m, replace=False)
        w_dist, _ = kd.query(pts_a[idx], k=2, workers=-1)
        w = w_dist[:, 1]
        u_pts = rng.uniform(lo_a, hi_a, size=(m, d_eff))
        u_dist, _ = kd.query(u_pts, k=1, workers=-1)
        u = u_dist
        # Cancel common scale before raising to d_eff to avoid float overflow
        scale = max(float(np.median(u)), float(np.median(w)), 1e-12)
        us = np.sum((u / scale) ** d_eff)
        ws = np.sum((w / scale) ** d_eff)
        if (us + ws) > 0:
            vals.append(float(us / (us + ws)))
    return float(np.mean(vals)) if vals else np.nan


def clark_evans_knn(
    pts: np.ndarray,
    *,
    m_nn: int = 5,
    max_queries: Optional[int] = None,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    rng: Optional[np.random.Generator] = None,
    tree: Optional[cKDTree] = None,
) -> float:
    """Generalized d-D m-NN Clark-Evans index (R<1 clustered, R=1 CSR, R>1 dispersed)."""
    n = len(pts)
    if n <= m_nn + 1:
        return np.nan
    lo, hi = (pts.min(axis=0), pts.max(axis=0)) if bounds is None else bounds
    span = hi - lo
    active = span > 1e-12
    d_eff = int(np.sum(active))
    if d_eff == 0:
        return np.nan
    vol = float(np.prod(span[active]))
    lam = n / vol
    v_d = (math.pi ** (d_eff / 2.0)) / gamma(d_eff / 2.0 + 1.0)
    expected = gamma(m_nn + 1.0 / d_eff) / (gamma(m_nn) * (lam * v_d) ** (1.0 / d_eff))
    pts_a = pts[:, active]
    kd = tree if (tree is not None and bool(np.all(active))) else cKDTree(pts_a)
    if max_queries is not None and n > max_queries and rng is not None:
        q_idx = rng.choice(n, size=max_queries, replace=False)
        q_pts = pts_a[q_idx]
    else:
        q_pts = pts_a
    dists, _ = kd.query(q_pts, k=m_nn + 1, workers=-1)
    obs = float(np.mean(dists[:, m_nn]))
    return obs / expected if expected > 0 else np.nan


def compute_gt_match_mask(sensor_df: pd.DataFrame, gt_df: pd.DataFrame, gate_m: float = 50.0, gate_s: float = 0.55) -> np.ndarray:
    """Exact temporal-window (+/-gate_s) + 3D spatial-radius (gate_m) match against GT."""
    n = len(sensor_df)
    if len(gt_df) == 0 or n == 0:
        return np.zeros(n, dtype=bool)
    gt_s = gt_df.sort_values("t_rel_s")
    gt_t = gt_s["t_rel_s"].to_numpy()
    gt_xyz = gt_s[["n_m", "e_m", "u_m"]].to_numpy()
    s_t = sensor_df["t_rel_s"].to_numpy()
    s_xyz = sensor_df[["n_m", "e_m", "u_m"]].to_numpy()
    left = np.searchsorted(gt_t, s_t - gate_s, side="left")
    right = np.searchsorted(gt_t, s_t + gate_s, side="right")
    matched = np.zeros(n, dtype=bool)
    g2 = gate_m ** 2
    for i in range(n):
        l_i, r_i = int(left[i]), int(right[i])
        if l_i < r_i:
            diff = gt_xyz[l_i:r_i] - s_xyz[i]
            if np.min(np.sum(diff * diff, axis=1)) <= g2:
                matched[i] = True
    return matched


def find_elbow_index(xs: np.ndarray, ys: np.ndarray) -> Optional[int]:
    """Kneedle chord-distance elbow finder (for decreasing curves like median k-NN dist)."""
    valid = np.isfinite(xs) & np.isfinite(ys)
    if valid.sum() < 4:
        return None
    xv, yv = xs[valid], ys[valid]
    xr = xv[-1] - xv[0]
    yr = float(np.max(yv) - np.min(yv))
    if xr <= 0 or yr <= 1e-12:
        return None
    xn = (xv - xv[0]) / xr
    yn = (yv - np.min(yv)) / yr
    # Chord from first point to last point
    p0 = np.array([xn[0], yn[0]])
    p1 = np.array([xn[-1], yn[-1]])
    line = p1 - p0
    norm = float(np.linalg.norm(line))
    if norm <= 1e-12:
        return None
    pts = np.column_stack([xn, yn]) - p0
    # Vertical/perpendicular deviation below chord for decreasing convex curve
    cross = line[0] * pts[:, 1] - line[1] * pts[:, 0]
    dist_below = -cross / norm
    idx_in_valid = int(np.argmax(dist_below))
    return int(np.flatnonzero(valid)[idx_in_valid])


def sweep_clustering_vs_removed(
    pts: np.ndarray,
    *,
    method: str = "knn",
    k_nn: int = 10,
    max_remove_frac: float = 0.60,
    n_steps: int = 40,
    iterative: bool = False,
    dbscan_eps: float = 120.0,
    dbscan_min_samples: int = 8,
    max_dbscan_pts: int = 3500,
    gt_matched: Optional[np.ndarray] = None,
    seed: int = 42,
    label: str = "real",
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Evaluate clustering metrics on the remaining points after removing k outliers.
    Uses full deterministic cKDTree queries and a fixed permutation for DBSCAN
    subsampling to avoid Monte Carlo jitter across k.
    """
    n = len(pts)
    k_max = int(min(n - max(50, k_nn + 10), math.floor(max_remove_frac * n)))
    if k_max <= 0:
        raise ValueError(f"Too few points ({n}) for outlier sweep.")

    low_k = np.linspace(0, max(10, int(0.15 * k_max)), num=n_steps // 2, dtype=int)
    high_k = np.linspace(0, k_max, num=n_steps, dtype=int)
    k_grid = np.unique(np.concatenate([low_k, high_k]))

    fixed_bounds = (pts.min(axis=0), pts.max(axis=0))
    init_scores = compute_outlier_scores(pts, method=method, k_nn=k_nn, seed=seed)
    db_perm = np.random.default_rng(seed).permutation(n)

    if not iterative:
        order = np.argsort(-init_scores, kind="mergesort")
        removal_prefix = lambda k: order[:k]
    else:
        alive = np.ones(n, dtype=bool)
        peeled: List[int] = []
        target = int(k_grid[-1])
        batch = max(1, target // 25)
        while len(peeled) < target and alive.sum() > (k_nn + 10):
            alive_idx = np.flatnonzero(alive)
            sc = compute_outlier_scores(pts[alive_idx], method=method, k_nn=k_nn, seed=seed)
            take = min(batch, target - len(peeled), len(alive_idx) - k_nn - 5)
            if take <= 0:
                break
            drop_local = np.argsort(-sc, kind="mergesort")[:take]
            drop_global = alive_idx[drop_local]
            alive[drop_global] = False
            peeled.extend(drop_global.tolist())
        order = np.asarray(peeled + np.flatnonzero(alive).tolist(), dtype=int)
        removal_prefix = lambda k: order[:k]

    rows: List[dict] = []
    base_med_knn: Optional[float] = None

    for k in k_grid:
        keep_mask = np.ones(n, dtype=bool)
        if k > 0:
            keep_mask[removal_prefix(int(k))] = False
        rem = pts[keep_mask]
        n_rem = len(rem)

        # Build cKDTree once and query ALL remaining points (zero resampling jitter)
        tree = cKDTree(rem)
        d_knn, _ = tree.query(rem, k=min(k_nn + 1, n_rem), workers=-1)
        mean_per_pt = np.mean(d_knn[:, 1:], axis=1)
        med_knn = float(np.median(mean_per_pt))
        mean_knn = float(np.mean(mean_per_pt))
        if base_med_knn is None:
            base_med_knn = max(med_knn, 1e-9)

        # Reuse tree and reset RNG seed per k for stable curves
        h_rem = hopkins_statistic(rem, np.random.default_rng(seed), bounds=None, n_trials=5, tree=tree)
        h_fix = hopkins_statistic(rem, np.random.default_rng(seed), bounds=fixed_bounds, n_trials=5, tree=tree)
        ce_5 = clark_evans_knn(rem, m_nn=5, max_queries=None, tree=tree)

        # Stable fixed-permutation subsample for DBSCAN & Silhouette
        if n_rem <= max_dbscan_pts:
            sub = rem
        else:
            db_idx = db_perm[keep_mask[db_perm]][:max_dbscan_pts]
            sub = pts[db_idx]
        lbls = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples, n_jobs=-1).fit_predict(sub)
        non_noise = lbls >= 0
        clustered_frac = float(np.mean(non_noise))
        uniq_c = np.unique(lbls[non_noise])
        sil = np.nan
        if 2 <= len(uniq_c) < int(non_noise.sum()):
            try:
                sil = float(silhouette_score(sub[non_noise], lbls[non_noise]))
            except Exception:
                sil = np.nan

        gt_recall = np.nan
        gt_precision = np.nan
        if gt_matched is not None:
            gt_precision = float(gt_matched[keep_mask].mean()) if n_rem > 0 else np.nan
            if gt_matched.sum() > 0:
                gt_recall = float(gt_matched[keep_mask].sum() / gt_matched.sum())

        rows.append({
            "series": label,
            "k_removed": int(k),
            "frac_removed": float(k / n),
            "pct_removed": float(100.0 * k / n),
            "n_remaining": int(n_rem),
            "median_knn_dist": med_knn,
            "median_knn_norm": med_knn / base_med_knn,
            "mean_knn_dist": mean_knn,
            "hopkins_rem_box": h_rem,
            "hopkins_fixed_box": h_fix,
            "clark_evans_5nn": ce_5,
            "dbscan_clustered_frac": clustered_frac,
            "dbscan_n_clusters": int(len(uniq_c)),
            "dbscan_silhouette": sil,
            "gt_inlier_recall": gt_recall,
            "gt_inlier_precision": gt_precision,
            "score_threshold": float(init_scores[order[k - 1]]) if (k > 0 and not iterative) else np.nan,
        })

    return pd.DataFrame(rows), init_scores


# ---------------------------------------------------------------------------
# Visualization suite (180 DPI matching Project Meridian conventions)
# ---------------------------------------------------------------------------
def plot_clustering_curve(
    curve_real: pd.DataFrame,
    curve_csr: pd.DataFrame,
    elbow_idx: Optional[int],
    out_path: Path,
    title_prefix: str,
    *,
    dbscan_eps: Optional[float] = None,
) -> None:
    n_total = int(curve_real["n_remaining"].iloc[0])
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), constrained_layout=True)

    def add_top_pct_axis(ax: plt.Axes) -> None:
        sec = ax.secondary_xaxis(
            "top",
            functions=(lambda k: 100.0 * k / max(n_total, 1), lambda p: p * n_total / 100.0),
        )
        sec.set_xlabel("% of points removed", fontsize=8.5)
        sec.tick_params(labelsize=8)

    k_r = curve_real["k_removed"].to_numpy()
    k_c = curve_csr["k_removed"].to_numpy()
    elbow_k = int(curve_real["k_removed"].iloc[elbow_idx]) if elbow_idx is not None else None

    # Panel A: Normalized Median k-NN Distance (real vs CSR null)
    ax = axes[0, 0]
    ax.plot(k_r, curve_real["median_knn_norm"], "-o", ms=3, lw=2, color="#1f77b4", label="Sensor data (norm. to k=0)")
    ax.plot(k_c, curve_csr["median_knn_norm"], "--", lw=1.6, color="#7f7f7f", label="Uniform CSR null (norm.)")
    if elbow_k is not None:
        ax.axvline(elbow_k, color="#d62728", ls=":", lw=1.8, label=f"Elbow k* = {elbow_k:,} ({100*elbow_k/n_total:.1f}%)")
    ax.set_title("A. Remaining Dispersion (Median k-NN Distance, lower = tighter)")
    ax.set_xlabel("Removed outliers (k)")
    ax.set_ylabel("Median k-NN distance / baseline(k=0)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    add_top_pct_axis(ax)

    # Panel B: Hopkins Statistic (remaining box vs fixed k=0 box)
    ax = axes[0, 1]
    ax.plot(k_r, curve_real["hopkins_rem_box"], "-o", ms=3, lw=2, color="#2ca02c", label="Hopkins H(k) — remaining bbox")
    ax.plot(k_r, curve_real["hopkins_fixed_box"], "-", lw=1.8, color="#17becf", label="Hopkins H(k) — fixed k=0 bbox")
    ax.plot(k_c, curve_csr["hopkins_rem_box"], "--", lw=1.5, color="#7f7f7f", label="CSR hypercube peel artifact (H climbs)")
    ax.axhline(0.5, color="#555555", ls="-.", lw=1.0, alpha=0.6)
    if elbow_k is not None:
        ax.axvline(elbow_k, color="#d62728", ls=":", lw=1.8)
    ax.set_ylim(0.35, 1.03)
    ax.set_title("B. Cluster Tendency (Hopkins H, peeling inflates CSR bbox)")
    ax.set_xlabel("Removed outliers (k)")
    ax.set_ylabel("Hopkins statistic H(k)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    add_top_pct_axis(ax)

    # Panel C: Clark-Evans 5-NN Index
    ax = axes[1, 0]
    ax.plot(k_r, curve_real["clark_evans_5nn"], "-o", ms=3, lw=2, color="#9467bd", label=r"Clark–Evans $R_5(k)$ — Sensor data")
    ax.plot(k_c, curve_csr["clark_evans_5nn"], "--", lw=1.5, color="#7f7f7f", label="Uniform CSR null (~1.0 -> corner drift)")
    ax.axhline(1.0, color="#555555", ls="-.", lw=1.0, alpha=0.6)
    if elbow_k is not None:
        ax.axvline(elbow_k, color="#d62728", ls=":", lw=1.8)
    ax.set_title(r"C. CSR-Normalized Spacing (Clark–Evans $R_5$, < 1 = clustered)")
    ax.set_xlabel("Removed outliers (k)")
    ax.set_ylabel(r"$R_5$ = observed / $E_{CSR}[r_5]$")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    add_top_pct_axis(ax)

    # Panel D: DBSCAN Clustered Fraction + Silhouette + GT Recall & Purity
    ax = axes[1, 1]
    eps_tag = f" (eps={dbscan_eps:g} m)" if dbscan_eps is not None else ""
    l1, = ax.plot(k_r, curve_real["dbscan_clustered_frac"], "-o", ms=3, lw=2, color="#ff7f0e", label=f"DBSCAN{eps_tag} clustered frac")
    lines = [l1]
    if curve_real["gt_inlier_recall"].notna().any():
        l2, = ax.plot(k_r, curve_real["gt_inlier_recall"], "-s", ms=2.5, lw=1.8, color="#1f77b4", label="GT UAV recall")
        lines.append(l2)
    if "gt_inlier_precision" in curve_real.columns and curve_real["gt_inlier_precision"].notna().any():
        lp, = ax.plot(k_r, curve_real["gt_inlier_precision"], "-^", ms=2.5, lw=1.8, color="#2ca02c", label="GT UAV purity (precision)")
        lines.append(lp)
    if elbow_k is not None:
        ax.axvline(elbow_k, color="#d62728", ls=":", lw=1.8)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("D. DBSCAN Inlier Fraction, Silhouette & GT Recall / Purity")
    ax.set_xlabel("Removed outliers (k)")
    ax.set_ylabel("Fraction / Recall / Purity")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    l3, = ax2.plot(k_r, curve_real["dbscan_silhouette"], "--", lw=1.6, color="#8c564b", label="Silhouette (non-noise)")
    ax2.set_ylabel("Silhouette score", color="#8c564b")
    ax2.tick_params(axis="y", labelcolor="#8c564b")
    ax2.set_ylim(-0.2, 1.02)
    lines.append(l3)
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="lower right")
    add_top_pct_axis(ax)

    fig.suptitle(f"{title_prefix} — Clustering of Remaining Data vs. Number of Removed Outliers (N={n_total:,})", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_spacetime_views(
    df: pd.DataFrame,
    is_outlier: np.ndarray,
    gt_df: pd.DataFrame,
    out_path: Path,
    title_prefix: str,
) -> None:
    fig = plt.figure(figsize=(14.5, 5.2), constrained_layout=True)
    ax3 = fig.add_subplot(1, 3, 1, projection="3d")
    ax_ne = fig.add_subplot(1, 3, 2)
    ax_tu = fig.add_subplot(1, 3, 3)

    inl = ~is_outlier
    clutter = df["is_static_clutter"].to_numpy() if "is_static_clutter" in df.columns else np.zeros(len(df), dtype=bool)
    dyn_inl = inl & ~clutter

    sc = ax3.scatter(df.loc[dyn_inl, "e_m"], df.loc[dyn_inl, "n_m"], df.loc[dyn_inl, "u_m"],
                     c=df.loc[dyn_inl, "t_rel_s"], cmap="viridis", s=3, alpha=0.55, label="Dynamic inliers")
    if clutter.any():
        ax3.scatter(df.loc[clutter, "e_m"], df.loc[clutter, "n_m"], df.loc[clutter, "u_m"],
                    c="#ff7f0e", s=4, alpha=0.35, label="Static clutter voxels")
    if is_outlier.any():
        ax3.scatter(df.loc[is_outlier, "e_m"], df.loc[is_outlier, "n_m"], df.loc[is_outlier, "u_m"],
                    c="#d62728", s=8, marker="x", alpha=0.65, label="Removed outliers")
    ax3.set_xlabel("East (m)")
    ax3.set_ylabel("North (m)")
    ax3.set_zlabel("Up (m)")
    ax3.set_title("3D NEU (color = time s)")
    fig.colorbar(sc, ax=ax3, shrink=0.65, pad=0.08, label="t_rel (s)")

    # Top-down (East, North)
    ax_ne.scatter(df.loc[dyn_inl, "e_m"], df.loc[dyn_inl, "n_m"], c=df.loc[dyn_inl, "t_rel_s"], cmap="viridis", s=4, alpha=0.55)
    if clutter.any():
        ax_ne.scatter(df.loc[clutter, "e_m"], df.loc[clutter, "n_m"], c="#ff7f0e", s=5, alpha=0.35, label="Static clutter")
    if is_outlier.any():
        ax_ne.scatter(df.loc[is_outlier, "e_m"], df.loc[is_outlier, "n_m"], c="#d62728", s=10, marker="x", alpha=0.7, label="Outliers")
    if len(gt_df) > 0:
        for _, grp in gt_df.groupby("uav_file"):
            ax_ne.plot(grp["e_m"], grp["n_m"], lw=1.1, alpha=0.85, color="black")
    ax_ne.set_xlabel("East (m)")
    ax_ne.set_ylabel("North (m)")
    ax_ne.set_aspect("equal", adjustable="datalim")
    ax_ne.set_title("Top-Down (E, N) + GT (black)")
    ax_ne.grid(alpha=0.3)
    ax_ne.legend(fontsize=8)

    # Time-Altitude projection
    ax_tu.scatter(df.loc[dyn_inl, "t_rel_s"], df.loc[dyn_inl, "u_m"], s=3, alpha=0.45, color="#1f77b4", label="Dynamic inliers")
    if clutter.any():
        ax_tu.scatter(df.loc[clutter, "t_rel_s"], df.loc[clutter, "u_m"], s=4, alpha=0.35, color="#ff7f0e", label="Static clutter")
    if is_outlier.any():
        ax_tu.scatter(df.loc[is_outlier, "t_rel_s"], df.loc[is_outlier, "u_m"], s=10, marker="x", alpha=0.65, color="#d62728", label="Outliers")
    if len(gt_df) > 0:
        for _, grp in gt_df.groupby("uav_file"):
            ax_tu.plot(grp["t_rel_s"], grp["u_m"], lw=1.1, alpha=0.85, color="black")
    ax_tu.set_xlabel("Time since episode start (s)")
    ax_tu.set_ylabel("Up (m)")
    ax_tu.set_title("Altitude vs. Time")
    ax_tu.grid(alpha=0.3)
    ax_tu.legend(fontsize=8)

    fig.suptitle(f"{title_prefix} — Space-Time Projections at Elbow k*", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_sensor_timeline_and_outliers(
    df: pd.DataFrame,
    is_outlier: np.ndarray,
    out_path: Path,
    title_prefix: str,
) -> None:
    tmp = df[["sensor_key", "t_rel_s"]].copy()
    tmp["is_outlier"] = is_outlier
    stats = tmp.groupby("sensor_key").agg(
        count=("t_rel_s", "count"),
        outlier_pct=("is_outlier", lambda s: 100.0 * s.mean()),
        t_min=("t_rel_s", "min"),
        t_max=("t_rel_s", "max"),
    ).sort_values("count", ascending=True)

    fig, (ax_tl, ax_bar) = plt.subplots(1, 2, figsize=(13.5, max(4.5, 0.38 * len(stats) + 1.8)), sharey=True, constrained_layout=True)
    keys = list(stats.index)
    for y, sk in enumerate(keys):
        sub_t = np.sort(tmp.loc[tmp["sensor_key"] == sk, "t_rel_s"].to_numpy())
        # Plot active temporal segments (break gaps > 5 s to expose dropouts)
        if len(sub_t) > 0:
            breaks = np.flatnonzero(np.diff(sub_t) > 5.0) + 1
            for seg in np.split(sub_t, breaks):
                if len(seg) == 0:
                    continue
                ax_tl.plot([seg[0], max(seg[-1], seg[0] + 0.5)], [y, y], lw=6, solid_capstyle="butt", color="#1f77b4")
    ax_tl.set_yticks(range(len(keys)))
    ax_tl.set_yticklabels([f"{k} (n={int(stats.loc[k, 'count'])})" for k in keys], fontsize=8.5)
    ax_tl.set_xlabel("Time since episode start (s)")
    ax_tl.set_title("Active Sensor Timeline (gaps > 5 s broken)")
    ax_tl.grid(alpha=0.3, axis="x")

    colors = ["#d62728" if p > 25 else "#ff7f0e" if p > 10 else "#2ca02c" for p in stats["outlier_pct"]]
    ax_bar.barh(range(len(keys)), stats["outlier_pct"], color=colors, alpha=0.85)
    ax_bar.set_xlabel("Flagged outliers at k* (%)")
    ax_bar.set_title("Per-Sensor Outlier Share")
    ax_bar.grid(alpha=0.3, axis="x")

    fig.suptitle(f"{title_prefix} — Sensor Coverage & Outlier Attribution", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_outlier_scores(
    scores: np.ndarray,
    df: pd.DataFrame,
    threshold: float,
    method: str,
    out_path: Path,
    title_prefix: str,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)
    pos = np.clip(scores[np.isfinite(scores)], 1e-6, None)
    use_log = (method == "knn") or (np.max(pos) / max(np.min(pos), 1e-6) > 20)
    for mod, grp in df.groupby("modality"):
        vals = np.clip(scores[grp.index.to_numpy()], 1e-6, None)
        if use_log:
            ax1.hist(np.log10(vals), bins=50, alpha=0.45, density=True, label=f"{mod} (n={len(vals)})")
        else:
            ax1.hist(vals, bins=50, alpha=0.45, density=True, label=f"{mod} (n={len(vals)})")
    if np.isfinite(threshold):
        tv = math.log10(max(threshold, 1e-6)) if use_log else threshold
        ax1.axvline(tv, color="#d62728", ls="--", lw=1.8, label="Threshold @ k*")
    ax1.set_xlabel(f"{'log10(' if use_log else ''}{method.upper()} outlier score{')' if use_log else ''}")
    ax1.set_ylabel("Density")
    ax1.set_title("Outlier Score Distribution by Modality")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    # Sorted rank curve (tail diagnostic)
    s_sorted = np.sort(scores)[::-1]
    ax2.plot(np.arange(1, len(s_sorted) + 1), s_sorted, lw=1.8, color="#1f77b4")
    if use_log:
        ax2.set_yscale("log")
    if np.isfinite(threshold):
        ax2.axhline(threshold, color="#d62728", ls="--", lw=1.6, label="Threshold @ k*")
        ax2.legend(fontsize=8.5)
    ax2.set_xlabel("Outlier rank (1 = most extreme)")
    ax2.set_ylabel(f"{method.upper()} outlier score")
    ax2.set_title("Sorted Outlier Score Tail")
    ax2.grid(alpha=0.3)

    fig.suptitle(f"{title_prefix} — Outlier Score Diagnostics", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    scenario: int = 1
    iteration: int = 1
    exclude: bool = False
    parser = argparse.ArgumentParser(description="Project Meridian Space-Time Clustering & Outlier EDA")
    # parser.add_argument("--input", default=join("Evaluation datasets", "Dataset II"), help="Path to Testing datasets.zip or extracted folder")
    parser.add_argument("--input", default="Testing datasets", help="Path to Testing datasets.zip or extracted folder")
    parser.add_argument("--scenario", type=int, default=scenario)
    parser.add_argument("--iteration", type=int, default=iteration)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--method", choices=["knn", "lof", "iforest"], default="knn")
    parser.add_argument("--k-nn", type=int, default=10)
    parser.add_argument("--v-ref", type=float, default=12.0, help="Space-time scaling factor (m/s)")
    parser.add_argument("--dims", choices=["spacetime_4d", "spatial_3d", "horiz_time_3d"], default="spacetime_4d")
    parser.add_argument("--max-points", type=int, default=20000, help="Uniform cap (0 = use all rows)")
    parser.add_argument("--max-remove-frac", type=float, default=0.55)
    parser.add_argument("--n-steps", type=int, default=40)
    parser.add_argument("--iterative", action="store_true", help="Iteratively re-score & peel outliers")
    parser.add_argument("--exclude-clutter-voxels", default=exclude, action=argparse.BooleanOptionalAction, help="Mask Stage 2 static radar clutter before clustering sweep")
    parser.add_argument("--include-2d", action="store_true", help="Include 2D sensors (POLAR_2D/POS_2D) in 3D/4D embedding")
    parser.add_argument("--include-quarantined", action="store_true", help="Include quarantined LJJX FUSION-NODE rows")
    parser.add_argument("--swap-lat-lon", default=False, action="store_true", help="Explicitly swap (lat, lon) on sensors & LLA targets (for unlabeled mislabeled episodes)")
    parser.add_argument("--no-domain-gate", action="store_true", help="Disable range/altitude/speed domain gate")
    parser.add_argument("--max-range-m", type=float, default=5000.0, help="Max horizontal range from origin (m; 0 disables)")
    parser.add_argument("--min-alt-m", type=float, default=-50.0, help="Min absolute altitude alt_m (m)")
    parser.add_argument("--max-alt-m", type=float, default=1000.0, help="Max absolute altitude alt_m (m; 0 disables)")
    parser.add_argument("--max-speed-mps", type=float, default=60.0, help="Max target speed (m/s; 0 disables)")
    parser.add_argument("--dedup-frozen-eps-m", type=float, default=0.05, help="Collapse consecutive held positions within eps (m; 0 disables)")
    parser.add_argument("--dbscan-eps", type=float, default=120.0)
    parser.add_argument("--dbscan-min-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    lb: str = "s%di%d_%s" % (args.scenario, args.iteration, "dyn" if args.exclude_clutter_voxels else "raw")
    out_dir = Path(args.out_dir or ("eda_%s" % lb))

    out_dir.mkdir(parents=True, exist_ok=True)
    title_prefix = f"Scenario {args.scenario} / Iteration {args.iteration}"

    ds = DataSource(Path(args.input))
    try:
        episodes = discover_episodes(ds)
        key = (args.scenario, args.iteration)
        if key not in episodes:
            raise SystemExit(f"Episode {key} not found. Available: {sorted(episodes.keys())}")
        ep = episodes[key]
        if len(ep.gt_files) == 0:
            warnings.warn(
                f"{title_prefix} is UNLABELED test data. Avoid tuning model hyperparameters on it."
            )
        sensor_df, gt_df, inv_df, origin_lla = load_episode(
            ds, ep,
            include_quarantined=args.include_quarantined,
            swap_lat_lon=args.swap_lat_lon,
        )
    finally:
        ds.close()

    inv_df.to_csv(out_dir / ("sensor_inventory_%s.csv" % lb), index=False)
    print(f"[{title_prefix}] Origin LLA: {origin_lla} | Loaded rows: {len(sensor_df):,} | GT rows: {len(gt_df):,}")
    if len(sensor_df) == 0:
        raise SystemExit(f"No valid projected sensor rows loaded; check sensor_inventory_{lb}.csv and column aliases.")

    # Tag static clutter BEFORE domain gating or collapsing frozen runs so voxel hit counts stay intact
    sensor_df["is_static_clutter"] = tag_static_radar_clutter(sensor_df)
    n_clutter = int(sensor_df["is_static_clutter"].sum())
    print(f"Geofence >15 km rows: {int(sensor_df['is_geofence_outlier'].sum()):,} | Static radar clutter voxel rows: {n_clutter:,} ({100*n_clutter/len(sensor_df):.2f}%)")

    # Select subset for space-time clustering analysis
    work = sensor_df.copy()
    if not args.include_2d and args.dims != "horiz_time_3d":
        n_before = len(work)
        work = work[~work["is_2d"]].copy()
        print(f"Filtered to 3D detections: {len(work):,} / {n_before:,} (use --include-2d or --dims horiz_time_3d to retain 2D).")
    if args.exclude_clutter_voxels:
        work = work[~work["is_static_clutter"]].copy()
        print(f"After excluding static radar clutter voxels: {len(work):,} rows remaining.")

    # Domain gate using absolute alt_m (invariant to episode h0)
    gate_stats = {"dropped_range": 0, "dropped_alt_low": 0, "dropped_alt_high": 0, "dropped_speed": 0, "dropped_any": 0}
    max_rng = args.max_range_m if (not args.no_domain_gate and args.max_range_m > 0) else None
    min_alt = args.min_alt_m if (not args.no_domain_gate) else None
    max_alt = args.max_alt_m if (not args.no_domain_gate and args.max_alt_m > 0) else None
    max_spd = args.max_speed_mps if (not args.no_domain_gate and args.max_speed_mps > 0) else None
    if not args.no_domain_gate:
        n_pre_gate = len(work)
        work, gate_stats = apply_domain_gate(
            work,
            max_range_m=max_rng,
            min_alt_m=min_alt,
            max_alt_m=max_alt,
            max_speed_mps=max_spd,
        )
        range_lbl = f"range>{max_rng:g}m" if max_rng is not None else "range:off"
        alt_hi_lbl = f"alt>{max_alt:g}m" if max_alt is not None else "alt_hi:off"
        spd_lbl = f"spd>{max_spd:g}m/s" if max_spd is not None else "spd:off"
        print(
            f"Domain gate dropped {gate_stats['dropped_any']:,} / {n_pre_gate:,} "
            f"({range_lbl}: {gate_stats['dropped_range']:,}, "
            f"alt<{min_alt:g}m: {gate_stats['dropped_alt_low']:,}, "
            f"{alt_hi_lbl}: {gate_stats['dropped_alt_high']:,}, "
            f"{spd_lbl}: {gate_stats['dropped_speed']:,}); "
            f"{len(work):,} rows remaining."
        )

    # Deduplicate exact/near-exact repeats (0.01 m, 1 ms) before subsampling
    n_pre_dedup = len(work)
    dedup_df = pd.DataFrame({
        "sensor_key": work["sensor_key"].to_numpy(),
        "n_r": np.round(work["n_m"].to_numpy(), 2),
        "e_r": np.round(work["e_m"].to_numpy(), 2),
        "u_r": np.round(work["u_m"].to_numpy(), 2),
        "t_r": np.round(work["t_rel_s"].to_numpy(), 3),
    }, index=work.index)
    work = work.loc[~dedup_df.duplicated(keep="first")].copy()
    n_dups_removed = n_pre_dedup - len(work)
    print(f"Deduplicated exact repeats (0.01 m, 1 ms): removed {n_dups_removed:,} ({100*n_dups_removed/max(n_pre_dedup, 1):.1f}%), {len(work):,} unique rows remaining.")

    # Collapse consecutive frozen/held positions per (sensor_key, object_id)
    n_frozen_removed = 0
    if args.dedup_frozen_eps_m > 0:
        n_pre_frz = len(work)
        work, n_frozen_removed = collapse_consecutive_frozen(work, eps_m=args.dedup_frozen_eps_m)
        print(f"Collapsed consecutive frozen positions (eps={args.dedup_frozen_eps_m:g} m): removed {n_frozen_removed:,} ({100*n_frozen_removed/max(n_pre_frz, 1):.1f}%), {len(work):,} rows remaining.")

    if len(work) == 0:
        raise SystemExit("No rows left after filtering; relax domain-gate or frozen-dedup flags.")

    if args.max_points > 0 and len(work) > args.max_points:
        rng = np.random.default_rng(args.seed)
        keep_idx = np.sort(rng.choice(len(work), size=args.max_points, replace=False))
        work = work.iloc[keep_idx].copy()
        print(f"Uniformly subsampled to {len(work):,} rows (--max-points {args.max_points}).")
    work = work.reset_index(drop=True)

    # Build embedding matrix
    if args.dims == "spacetime_4d":
        pts = np.column_stack([
            work["n_m"].to_numpy(), work["e_m"].to_numpy(),
            work["u_m"].to_numpy(), args.v_ref * work["t_rel_s"].to_numpy(),
        ])
    elif args.dims == "spatial_3d":
        pts = work[["n_m", "e_m", "u_m"]].to_numpy()
    else:
        pts = np.column_stack([
            work["n_m"].to_numpy(), work["e_m"].to_numpy(),
            args.v_ref * work["t_rel_s"].to_numpy(),
        ])

    uniq_cnt = len(np.unique(np.round(pts, 2), axis=0))
    print(f"Unique embedding points (0.01 m/scaled-s grid): {uniq_cnt:,} / {len(pts):,} ({100*(1 - uniq_cnt/len(pts)):.1f}% cross-sensor/scaled repeats)")

    gt_matched = compute_gt_match_mask(work, gt_df) if len(gt_df) > 0 else None
    if gt_matched is not None:
        print(f"GT-matched detections (+/-0.55 s, 50 m): {int(gt_matched.sum()):,} / {len(work):,} (purity={100*gt_matched.mean():.2f}%)")

    # Sweep real data & matched CSR null
    curve_real, scores = sweep_clustering_vs_removed(
        pts, method=args.method, k_nn=args.k_nn,
        max_remove_frac=args.max_remove_frac, n_steps=args.n_steps,
        iterative=args.iterative, dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        gt_matched=gt_matched, seed=args.seed, label="sensor_data",
    )

    rng_csr = np.random.default_rng(args.seed + 1)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pts_csr = rng_csr.uniform(lo, hi, size=pts.shape)
    curve_csr, _ = sweep_clustering_vs_removed(
        pts_csr, method=args.method, k_nn=args.k_nn,
        max_remove_frac=args.max_remove_frac, n_steps=args.n_steps,
        iterative=False, dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        gt_matched=None, seed=args.seed + 1, label="csr_null",
    )

    elbow_idx = find_elbow_index(
        curve_real["k_removed"].to_numpy(dtype=float),
        curve_real["median_knn_norm"].to_numpy(dtype=float),
    )
    elbow_k = int(curve_real["k_removed"].iloc[elbow_idx]) if elbow_idx is not None else 0
    order = np.argsort(-scores, kind="mergesort")
    is_outlier = np.zeros(len(work), dtype=bool)
    is_outlier[order[:elbow_k]] = True
    score_thr = float(scores[order[elbow_k - 1]]) if elbow_k > 0 else np.nan

    # Save tables & plots
    combined = pd.concat([curve_real, curve_csr], ignore_index=True)
    combined.to_csv(out_dir / ("clustering_curve_%s.csv" % lb), index=False)

    summary = {
        "episode": title_prefix,
        "origin_lat": origin_lla[0], "origin_lon": origin_lla[1], "origin_alt_m": origin_lla[2],
        "swap_lat_lon": bool(args.swap_lat_lon),
        "domain_gate_enabled": not args.no_domain_gate,
        "max_range_m": max_rng, "min_alt_m": min_alt, "max_alt_m": max_alt, "max_speed_mps": max_spd,
        "n_gate_dropped": gate_stats["dropped_any"],
        "n_dups_removed": n_dups_removed,
        "frozen_eps_m": float(args.dedup_frozen_eps_m),
        "n_frozen_removed": n_frozen_removed,
        "n_analyzed": len(work), "dims": args.dims, "v_ref_mps": args.v_ref,
        "method": args.method, "k_nn": args.k_nn, "dbscan_eps": args.dbscan_eps,
        "static_clutter_pct": float(100.0 * n_clutter / len(sensor_df)),
        "elbow_k": elbow_k, "elbow_pct_removed": float(100.0 * elbow_k / len(work)),
        "elbow_hopkins_rem": float(curve_real["hopkins_rem_box"].iloc[elbow_idx]) if elbow_idx is not None else np.nan,
        "elbow_clark_evans_5": float(curve_real["clark_evans_5nn"].iloc[elbow_idx]) if elbow_idx is not None else np.nan,
        "elbow_gt_recall": float(curve_real["gt_inlier_recall"].iloc[elbow_idx]) if elbow_idx is not None else np.nan,
        "elbow_gt_precision": float(curve_real["gt_inlier_precision"].iloc[elbow_idx]) if elbow_idx is not None else np.nan,
    }
    pd.DataFrame([summary]).to_csv(out_dir / ("eda_summary_%s.csv" % lb), index=False)

    plot_clustering_curve(
        curve_real, curve_csr, elbow_idx,
        out_dir / ("clustering_vs_removed_outliers_%s.png" % lb),
        title_prefix,
        dbscan_eps=args.dbscan_eps,
    )
    plot_spacetime_views(work, is_outlier, gt_df, out_dir / ("spacetime_3d_and_projections_%s.png" % lb), title_prefix)
    plot_sensor_timeline_and_outliers(work, is_outlier, out_dir / ("sensor_timeline_and_outliers_%s.png" % lb), title_prefix)
    plot_outlier_scores(scores, work, score_thr, args.method, out_dir / ("outlier_score_distribution_%s.png" % lb), title_prefix)

    print(f"Elbow k* = {elbow_k:,} ({100*elbow_k/len(work):.1f}% removed). Outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
