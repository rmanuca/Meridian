from __future__ import annotations

from decimal import Decimal, InvalidOperation
import io
import re
import zipfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, cast
import numpy as np
import pandas as pd

from .geo import LocalNEUFrame, enu_vel_to_neu_vel, meters_per_degree, wrap_angle_rad
from .models import CanonicalMeasurement, GroundTruthTrack, MeasurementType, SensorFileMeta

DOCUMENTED_SENSORS = {
    "IUKL", "UXYJ", "EGOI", "NYTF", "EUIG",                  # Radar
    "ILYS", "MMJJ", "ORFH", "SMFS", "IKJX", "OEPS", "GTYT",  # Passive RF
    "WCFX", "NJQL", "FGIX",                                   # EO/IR
    "EMXGA",                                                  # Acoustic
    "CEQX", "STUG",                                           # Cyber
    "VKYY", "QTVS",                                           # UTM / Other
}

SENSOR_ID_ALIASES = {
    "WVFX": "WCFX",
    "EMXG": "EMXGA",
}

SENSOR_FILENAME_RE = re.compile(
    r"^(?P<team>[^_]+)_(?P<id>[A-Za-z0-9]+)_(?P<type>.+)_(?P<date>\d{6})_(?P<start>\d{4})_(?P<end>\d{4})\.csv$",
    re.IGNORECASE,
)

DRONETAG_FILENAME_RE = re.compile(
    r"^DroneTag_(?P<team>BLUE|RED)_(?P<date>\d{6})_(?P<takeoff>\d{4})_(?P<landing>\d{4})_(?P<drone>.+)\.csv$",
    re.IGNORECASE,
)

_EMPTY_ASSOC_TOKENS = frozenset({"", "[]", "{}", "none", "null", "nan", "false", "0", "0.0"})


def _is_ground_truth_member(rel_parent_str: str, basename: str) -> bool:
    return "groundtruth" in rel_parent_str.lower() or basename.lower().startswith("dronetag_")


def iter_csv_sources(input_path: str | Path) -> Iterator[Tuple[str, str, pd.DataFrame]]:
    """
    Yield (category, basename, DataFrame) for every CSV inside a .zip archive or folder.
    category is 'ground_truth' or 'sensor'.
    """
    path = Path(input_path)
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            for member in sorted(zf.namelist()):
                if not member.lower().endswith(".csv") or member.startswith("__MACOSX"):
                    continue
                member_path = Path(member)
                basename = member_path.name
                if basename.startswith("._"):
                    continue
                category = "ground_truth" if _is_ground_truth_member(str(member_path.parent), basename) else "sensor"
                with zf.open(member) as f:
                    df = pd.read_csv(io.BytesIO(f.read()), low_memory=False)
                yield category, basename, cast(pd.DataFrame, df)
    elif path.is_dir():
        for csv_path in sorted(path.rglob("*.csv")):
            if "__MACOSX" in csv_path.parts or csv_path.name.startswith("._"):
                continue
            basename = csv_path.name
            rel_parent = str(csv_path.relative_to(path).parent)
            category = "ground_truth" if _is_ground_truth_member(rel_parent, basename) else "sensor"
            df = pd.read_csv(csv_path, low_memory=False)
            yield category, basename, cast(pd.DataFrame, df)
    else:
        raise FileNotFoundError(f"Input path must be a .zip file or directory: {path}")


def parse_sensor_filename(basename: str) -> SensorFileMeta:
    m = SENSOR_FILENAME_RE.match(basename)
    if not m:
        raise ValueError(f"Sensor filename does not match convention: {basename}")
    raw_id = m.group("id").strip().upper()
    canonical_id = SENSOR_ID_ALIASES.get(raw_id, raw_id)
    sensor_type = m.group("type").strip().upper()
    return SensorFileMeta(
        filename=basename,
        team=m.group("team").strip(),
        sensor_id=raw_id,
        canonical_sensor_id=canonical_id,
        sensor_type=sensor_type,
        date_yymmdd=m.group("date"),
        start_hhmm=m.group("start"),
        end_hhmm=m.group("end"),
        is_fusion_node=("FUSION" in sensor_type),
        is_documented=(canonical_id in DOCUMENTED_SENSORS),
    )


def _dt_series_to_ns(dt: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a UTC-aware pandas datetime series to (int64_ns_array, valid_mask) across pandas 1.x/2.x."""
    valid = dt.notna().to_numpy()
    naive_utc = dt.dt.tz_convert("UTC").dt.tz_localize(None)
    if hasattr(naive_utc.dt, "as_unit"):
        ns_arr = naive_utc.dt.as_unit("ns").to_numpy(dtype="datetime64[ns]").astype(np.int64)
    else:
        ns_arr = naive_utc.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return ns_arr, valid


def _parse_exact_numeric_epoch_ns(series: pd.Series, exp10: int, num_vals: np.ndarray) -> np.ndarray:
    """Convert numeric Unix epochs to int64 nanoseconds without float64 precision loss."""
    n = len(series)
    out = np.full(n, -1, dtype=np.int64)
    mult = 10 ** exp10

    if pd.api.types.is_integer_dtype(series.dtype):
        arr = series.to_numpy(dtype=np.int64)
        valid = arr > 0
        out[valid] = arr[valid] * mult
        return out

    if pd.api.types.is_float_dtype(series.dtype):
        valid = np.isfinite(num_vals) & (num_vals > 0.0)
        out[valid] = np.round(num_vals[valid] * float(mult)).astype(np.int64)
        return out

    # Object / string series: preserve full 64-bit integer precision via Decimal when needed
    dec_mult = Decimal(mult)
    for idx, raw in enumerate(series.tolist()):
        if pd.isna(raw):
            continue
        if isinstance(raw, (int, np.integer)):
            val_i = int(raw)
            if val_i > 0:
                out[idx] = val_i * mult
            continue
        s = str(raw).strip()
        if not s:
            continue
        try:
            d = Decimal(s)
            if d.is_finite() and d > 0:
                out[idx] = int(round(d * dec_mult))
        except (InvalidOperation, ValueError, OverflowError):
            continue
    return out


def parse_timestamps_ns(series: pd.Series) -> np.ndarray:
    """
    Parse UTC ISO-8601 strings or numeric Unix epochs (s, ms, us, ns) to int64 nanoseconds.
    Invalid / unparseable entries return -1 (never int64.min).
    """
    n = len(series)
    if n == 0:
        return np.empty(0, dtype=np.int64)

    num_vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    finite_num = num_vals[np.isfinite(num_vals) & (num_vals > 0)]
    if finite_num.size >= max(1, int(0.8 * series.notna().sum())):
        med = float(np.median(finite_num))
        if med > 1e17:
            exp10: Optional[int] = 0   # already ns
        elif med > 1e14:
            exp10 = 3                  # us -> ns
        elif med > 1e11:
            exp10 = 6                  # ms -> ns
        elif med > 1e8:
            exp10 = 9                  # s -> ns
        else:
            exp10 = None
        if exp10 is not None:
            return _parse_exact_numeric_epoch_ns(series, exp10, num_vals)

    dt = pd.to_datetime(series, utc=True, format="ISO8601", errors="coerce")
    ns_arr, valid = _dt_series_to_ns(dt)

    if not np.all(valid):
        mask_na = ~valid
        dt_fb = pd.to_datetime(series.iloc[np.flatnonzero(mask_na)], utc=True, errors="coerce")
        ns_fb, valid_fb = _dt_series_to_ns(cast(pd.Series, dt_fb))
        na_indices = np.flatnonzero(mask_na)
        ns_arr[na_indices[valid_fb]] = ns_fb[valid_fb]
        valid[na_indices[valid_fb]] = True

    return np.where(valid, ns_arr, -1)


def normalize_columns(df: pd.DataFrame) -> Dict[str, str]:
    """Build lookup mapping normalized_key -> original column name (handles BOM, spacing, and casing drift)."""
    return {re.sub(r"[\s﻿]+", "", str(c)).lower(): c for c in df.columns}


def _get_col(df: pd.DataFrame, col_map: Dict[str, str], *candidates: str) -> Optional[pd.Series]:
    for cand in candidates:
        key = re.sub(r"[\s﻿]+", "", cand).lower()
        if key in col_map:
            return df[col_map[key]]
    return None


def _numeric(series: Optional[pd.Series], n: int) -> np.ndarray:
    if series is None:
        return np.full(n, np.nan, dtype=np.float64)
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)


def _valid_geodetic_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Reject NaNs, out-of-range angles, and uninitialized (0, 0) Null-Island sentinels."""
    return (
        np.isfinite(lat)
        & np.isfinite(lon)
        & (np.abs(lat) <= 90.0)
        & (np.abs(lon) <= 180.0)
        & ~((np.abs(lat) < 1e-6) & (np.abs(lon) < 1e-6))
    )


def _velocity_unit_scales(series: Optional[pd.Series], n: int) -> np.ndarray:
    """Return multiplicative scale factors converting velocity units to m/s."""
    if series is None:
        return np.ones(n, dtype=np.float64)
    s_norm = series.astype(str).str.strip().str.lower()
    scales = np.ones(n, dtype=np.float64)
    scales[s_norm.isin(["km/h", "kmh", "kph", "kilometers_per_hour", "kilometres_per_hour"])] = 1.0 / 3.6
    scales[s_norm.isin(["mph", "miles_per_hour"])] = 0.44704
    scales[s_norm.isin(["kn", "kt", "kts", "knot", "knots"])] = 0.514444
    scales[s_norm.isin(["cm/s", "cms"])] = 0.01
    return scales


def detect_azimuth_scale_to_rad(
    values: np.ndarray,
    coord_sys: Optional[pd.Series] = None,
    err_values: Optional[np.ndarray] = None,
) -> float:
    """
    Detect whether azimuth angles are expressed in degrees (returns pi/180) or radians (returns 1.0).
    Consults explicit coordinateSystem metadata first, then outlier-safe magnitude quantiles and error magnitudes.
    """
    if coord_sys is not None:
        tokens = " ".join(str(v).lower() for v in coord_sys.dropna().unique()[:10])
        has_deg = ("deg" in tokens) or ("°" in tokens)
        has_rad = "rad" in tokens
        if has_deg and not has_rad:
            return float(np.pi / 180.0)
        if has_rad and not has_deg:
            return 1.0

    finite = np.abs(values[np.isfinite(values)])
    if finite.size == 0:
        return 1.0

    ref_val = float(np.nanpercentile(finite, 99)) if finite.size >= 20 else float(np.nanmax(finite))
    if ref_val > 2.0 * np.pi + 0.05:
        return float(np.pi / 180.0)

    if err_values is not None:
        pos_err = err_values[np.isfinite(err_values) & (err_values > 0.0)]
        if pos_err.size > 0 and float(np.median(pos_err)) > 0.35 and float(np.nanmax(finite)) <= 360.0:
            return float(np.pi / 180.0)

    return 1.0


def detect_elevation_scale_to_rad(
    values: np.ndarray,
    az_scale: float,
    coord_sys: Optional[pd.Series] = None,
) -> float:
    """
    Detect degree-vs-radian scale for elevation angles.
    Inherits degree scale if azimuth in the same file is in degrees, or if |elevation| > pi/2.
    """
    if az_scale < 1.0:
        return az_scale
    if coord_sys is not None:
        tokens = " ".join(str(v).lower() for v in coord_sys.dropna().unique()[:10])
        if ("deg" in tokens or "°" in tokens) and "rad" not in tokens:
            return float(np.pi / 180.0)
    finite = np.abs(values[np.isfinite(values)])
    if finite.size == 0:
        return 1.0
    ref_val = float(np.nanpercentile(finite, 99)) if finite.size >= 20 else float(np.nanmax(finite))
    if ref_val > 0.5 * np.pi + 0.05:
        return float(np.pi / 180.0)
    return 1.0


def detect_error_is_degrees(
    err_x: np.ndarray,
    err_y: np.ndarray,
    canonical_sensor_id: str,
    coord_sys: Optional[pd.Series] = None,
) -> bool:
    """
    Detect if location_xError / location_yError are expressed in degrees (e.g., CEQX).
    Consistent across ingestion and profiling: requires positive medians below 0.02 for CEQX
    or below 0.01 (1e-2) generally across present horizontal error columns.
    """
    if coord_sys is not None:
        tokens = " ".join(str(v).lower() for v in coord_sys.dropna().unique()[:10])
        if "meter" in tokens or "metre" in tokens or "[m]" in tokens:
            return False

    threshold = 0.02 if canonical_sensor_id.upper() == "CEQX" else 0.01
    medians: List[float] = []
    for arr in (err_x, err_y):
        pos = arr[np.isfinite(arr) & (arr > 0.0)]
        if pos.size > 0:
            medians.append(float(np.median(pos)))

    if not medians:
        return False
    return all(m < threshold for m in medians)


# Backward-compatible private aliases
_detect_azimuth_scale_to_rad = detect_azimuth_scale_to_rad
_detect_elevation_scale_to_rad = detect_elevation_scale_to_rad


def _detect_error_is_degrees(err_vals: np.ndarray, sensor_id: str) -> bool:
    return detect_error_is_degrees(err_vals, np.empty(0, dtype=np.float64), sensor_id)


def compute_scenario_origin(raw_datasets: List[Tuple[str, str, pd.DataFrame]]) -> LocalNEUFrame:
    """Compute a stable scenario origin from median sensor locations (falling back to GT locations)."""
    lats, lons, alts = [], [], []
    for cat, _, df in raw_datasets:
        if cat != "sensor" or df.empty:
            continue
        cmap = normalize_columns(df)
        sx = _numeric(_get_col(df, cmap, "sensor_location_x"), len(df))  # lon
        sy = _numeric(_get_col(df, cmap, "sensor_location_y"), len(df))  # lat
        sz = _numeric(_get_col(df, cmap, "sensor_location_z"), len(df))  # alt
        valid = _valid_geodetic_mask(sy, sx)
        if np.any(valid):
            lats.append(float(np.nanmedian(sy[valid])))
            lons.append(float(np.nanmedian(sx[valid])))
            alts.append(float(np.nanmedian(sz[valid])) if np.any(np.isfinite(sz[valid])) else 0.0)

    if not lats:
        for cat, _, df in raw_datasets:
            if cat != "ground_truth" or df.empty:
                continue
            cmap = normalize_columns(df)
            lat_col = _get_col(df, cmap, "latitude")
            lon_col = _get_col(df, cmap, "longitude")
            if lat_col is None or lon_col is None:
                continue
            lat_v = _numeric(lat_col, len(df))
            lon_v = _numeric(lon_col, len(df))
            alt_col = _get_col(df, cmap, "geo_altitude", "altitude")
            alt_v = _numeric(alt_col, len(df))
            valid = _valid_geodetic_mask(lat_v, lon_v)
            if np.any(valid):
                lats.append(float(np.nanmedian(lat_v[valid])))
                lons.append(float(np.nanmedian(lon_v[valid])))
                alts.append(float(np.nanmedian(alt_v[valid])) if np.any(np.isfinite(alt_v[valid])) else 0.0)

    if not lats:
        raise ValueError("Unable to determine scenario origin: no valid coordinates found.")

    return LocalNEUFrame(
        origin_lat_deg=float(np.median(lats)),
        origin_lon_deg=float(np.median(lons)),
        origin_alt_m=float(np.median(alts)),
    )


def load_ground_truth(
    basename: str,
    df: pd.DataFrame,
    frame: LocalNEUFrame,
) -> GroundTruthTrack:
    m = DRONETAG_FILENAME_RE.match(basename)
    if not m:
        raise ValueError(f"Ground truth filename does not match Dronetag convention: {basename}")

    out = df.copy()
    cmap = normalize_columns(out)
    ts_col = _get_col(out, cmap, "timestamp")
    out["timestamp_ns"] = parse_timestamps_ns(ts_col) if ts_col is not None else -1
    out = out[out["timestamp_ns"] > 0].copy()

    raw_start_ns = int(out["timestamp_ns"].min()) if not out.empty else None
    raw_end_ns = int(out["timestamp_ns"].max()) if not out.empty else None

    lat_arr = _numeric(_get_col(out, cmap, "latitude"), len(out))
    lon_arr = _numeric(_get_col(out, cmap, "longitude"), len(out))
    alt_ser = _get_col(out, cmap, "geo_altitude", "altitude")
    alt_arr = _numeric(alt_ser, len(out))

    valid_coords = _valid_geodetic_mask(lat_arr, lon_arr) & np.isfinite(alt_arr)
    out = (
        out.loc[valid_coords]
        .sort_values("timestamp_ns", kind="mergesort")
        .drop_duplicates(subset=["timestamp_ns"], keep="last")
        .reset_index(drop=True)
    )

    if out.empty:
        for col in ("n_m", "e_m", "u_m", "vn_mps", "ve_mps", "vu_mps", "geo_altitude_m"):
            out[col] = np.empty(0, dtype=np.float64)
        return GroundTruthTrack(
            filename=basename,
            team=m.group("team").upper(),
            drone_name=m.group("drone").strip(),
            date_yymmdd=m.group("date"),
            takeoff_hhmm=m.group("takeoff"),
            landing_hhmm=m.group("landing"),
            df=out,
            raw_start_ts_ns=raw_start_ns,
            raw_end_ts_ns=raw_end_ns,
        )

    cmap_clean = normalize_columns(out)
    lat = _numeric(_get_col(out, cmap_clean, "latitude"), len(out))
    lon = _numeric(_get_col(out, cmap_clean, "longitude"), len(out))
    geo_alt = _numeric(_get_col(out, cmap_clean, "geo_altitude", "altitude"), len(out))

    neu = frame.lla_to_neu(lat, lon, geo_alt)
    out["n_m"], out["e_m"], out["u_m"] = neu[:, 0], neu[:, 1], neu[:, 2]

    vx = _numeric(_get_col(out, cmap_clean, "velocity_x"), len(out))
    vy = _numeric(_get_col(out, cmap_clean, "velocity_y"), len(out))
    vz = _numeric(_get_col(out, cmap_clean, "velocity_z"), len(out))
    v_neu = enu_vel_to_neu_vel(vx, vy, vz)
    out["vn_mps"], out["ve_mps"], out["vu_mps"] = v_neu[:, 0], v_neu[:, 1], v_neu[:, 2]
    out["geo_altitude_m"] = geo_alt

    return GroundTruthTrack(
        filename=basename,
        team=m.group("team").upper(),
        drone_name=m.group("drone").strip(),
        date_yymmdd=m.group("date"),
        takeoff_hhmm=m.group("takeoff"),
        landing_hhmm=m.group("landing"),
        df=out,
        raw_start_ts_ns=raw_start_ns,
        raw_end_ts_ns=raw_end_ns,
    )


def _finalize_noise(stds: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Build (R, reported_stds) from a candidate std vector:
      - Full finite > 0 stds -> (diag(stds^2), clean_stds)
      - Partial finite > 0 stds -> (None, clean_stds) so downstream merges with calibrated R
      - No finite > 0 stds -> (None, None)
    """
    clean = np.where(np.isfinite(stds) & (stds > 0.0), stds, np.nan)
    if np.all(np.isfinite(clean)):
        return np.diag(clean ** 2), clean
    if np.any(np.isfinite(clean)):
        return None, clean
    return None, None


def _pick_str(primary: Optional[pd.Series], secondary: Optional[pd.Series], idx: int) -> Optional[str]:
    if primary is not None and pd.notna(primary.iat[idx]):
        s = str(primary.iat[idx]).strip()
        if s:
            return s
    if secondary is not None and pd.notna(secondary.iat[idx]):
        s = str(secondary.iat[idx]).strip()
        if s:
            return s
    return None


def ingest_sensor_dataframe(
    meta: SensorFileMeta,
    df: pd.DataFrame,
    frame: LocalNEUFrame,
) -> List[CanonicalMeasurement]:
    """Normalize a single SAPIENT sensor CSV into CanonicalMeasurement events."""
    if df.empty:
        return []

    n = len(df)
    cmap = normalize_columns(df)

    ts_col = _get_col(df, cmap, "timestamp")
    if ts_col is None:
        return []
    ts_ns = parse_timestamps_ns(ts_col)

    # Sensor pose (SAPIENT: x=lon, y=lat, z=alt)
    s_lon = _numeric(_get_col(df, cmap, "sensor_location_x"), n)
    s_lat = _numeric(_get_col(df, cmap, "sensor_location_y"), n)
    s_alt_raw = _numeric(_get_col(df, cmap, "sensor_location_z"), n)
    s_alt = np.where(np.isfinite(s_alt_raw), s_alt_raw, frame.origin_alt_m)

    s_valid = _valid_geodetic_mask(s_lat, s_lon)
    s_neu = np.full((n, 3), np.nan, dtype=np.float64)
    if np.any(s_valid):
        s_neu[s_valid] = frame.lla_to_neu(s_lat[s_valid], s_lon[s_valid], s_alt[s_valid])

    # Coordinate-system & datum columns
    loc_cs_col = _get_col(df, cmap, "location_coordinateSystem")
    loc_datum_col = _get_col(df, cmap, "location_datum")
    rb_cs_col = _get_col(df, cmap, "rangeBearing_coordinateSystem")
    rb_datum_col = _get_col(df, cmap, "rangeBearing_datum")
    sens_datum = _get_col(df, cmap, "sensor_location_datum")

    # Cartesian target observations (SAPIENT: x=lon, y=lat, z=alt)
    t_lon = _numeric(_get_col(df, cmap, "location_x"), n)
    t_lat = _numeric(_get_col(df, cmap, "location_y"), n)
    t_alt = _numeric(_get_col(df, cmap, "location_z"), n)

    err_x = _numeric(_get_col(df, cmap, "location_xError"), n)  # East (lon)
    err_y = _numeric(_get_col(df, cmap, "location_yError"), n)  # North (lat)
    err_z = _numeric(_get_col(df, cmap, "location_zError"), n)  # Up (alt)

    if detect_error_is_degrees(err_x, err_y, meta.canonical_sensor_id, coord_sys=loc_cs_col):
        m_per_lat, m_per_lon = meters_per_degree(frame.origin_lat_deg)
        err_x = err_x * m_per_lon
        err_y = err_y * m_per_lat

    # ENU velocity observations + unit scaling -> NEU (N, E, U)
    en_scale = _velocity_unit_scales(_get_col(df, cmap, "enuVelocity_eastNorthRateUnits"), n)
    up_scale = _velocity_unit_scales(_get_col(df, cmap, "enuVelocity_upRateUnits"), n)

    v_e = _numeric(_get_col(df, cmap, "enuVelocity_eastRate"), n) * en_scale
    v_n = _numeric(_get_col(df, cmap, "enuVelocity_northRate"), n) * en_scale
    v_u = _numeric(_get_col(df, cmap, "enuVelocity_upRate"), n) * up_scale
    ve_err = _numeric(_get_col(df, cmap, "enuVelocity_eastRateError"), n) * en_scale
    vn_err = _numeric(_get_col(df, cmap, "enuVelocity_northRateError"), n) * en_scale
    vu_err = _numeric(_get_col(df, cmap, "enuVelocity_upRateError"), n) * up_scale

    # Spherical / Polar / Bearing observations
    rb_range = _numeric(_get_col(df, cmap, "rangeBearing_range"), n)
    rb_range_err = _numeric(_get_col(df, cmap, "rangeBearing_rangeError"), n)
    rb_az_raw = _numeric(_get_col(df, cmap, "rangeBearing_azimuth"), n)
    rb_el_raw = _numeric(_get_col(df, cmap, "rangeBearing_elevation"), n)
    rb_az_err_raw = _numeric(_get_col(df, cmap, "rangeBearing_azimuthError"), n)
    rb_el_err_raw = _numeric(_get_col(df, cmap, "rangeBearing_elevationError"), n)

    az_scale = detect_azimuth_scale_to_rad(rb_az_raw, coord_sys=rb_cs_col, err_values=rb_az_err_raw)
    el_scale = detect_elevation_scale_to_rad(rb_el_raw, az_scale, coord_sys=rb_cs_col)
    rb_az = wrap_angle_rad(rb_az_raw * az_scale)
    rb_el = rb_el_raw * el_scale
    rb_az_err = rb_az_err_raw * az_scale
    rb_el_err = rb_el_err_raw * el_scale

    has_valid_range = np.isfinite(rb_range) & (rb_range > 0.0)
    has_valid_az = np.isfinite(rb_az)
    has_valid_el = np.isfinite(rb_el) & (np.abs(rb_el) <= 0.5 * np.pi + 1e-3)

    # Pre-convert valid geodetic points to scenario NEU
    has_latlon = _valid_geodetic_mask(t_lat, t_lon)
    has_alt = np.isfinite(t_alt)
    t_neu = np.full((n, 3), np.nan, dtype=np.float64)
    if np.any(has_latlon):
        alt_fill = np.where(has_alt, t_alt, frame.origin_alt_m)
        t_neu[has_latlon] = frame.lla_to_neu(t_lat[has_latlon], t_lon[has_latlon], alt_fill[has_latlon])

    obj_ids = _get_col(df, cmap, "objectId", "objectid")
    rep_ids = _get_col(df, cmap, "reportId")
    states = _get_col(df, cmap, "state")
    confs = _numeric(_get_col(df, cmap, "detectionConfidence"), n)
    classes = _get_col(df, cmap, "classification")
    assoc_det = _get_col(df, cmap, "associatedDetection", "associated Detection")

    extra_fields = {
        k: _get_col(df, cmap, k)
        for k in ("trackInfo", "objectInfo", "signal", "behaviour", "additionalInformation", "derivedDetection")
    }

    events: List[CanonicalMeasurement] = []
    for i in range(n):
        if ts_ns[i] <= 0:
            continue

        R: Optional[np.ndarray] = None
        rep_stds: Optional[np.ndarray] = None
        is_polar_family = False

        if has_latlon[i] and has_alt[i]:
            has_v2 = np.isfinite(v_n[i]) and np.isfinite(v_e[i])
            has_v3 = has_v2 and np.isfinite(v_u[i])
            if has_v3:
                mtype = MeasurementType.POS_3D_VEL_3D
                z = np.array([t_neu[i, 0], t_neu[i, 1], t_neu[i, 2], v_n[i], v_e[i], v_u[i]], dtype=np.float64)
                stds = np.array([err_y[i], err_x[i], err_z[i], vn_err[i], ve_err[i], vu_err[i]], dtype=np.float64)
            elif has_v2:
                mtype = MeasurementType.POS_3D_VEL_2D
                z = np.array([t_neu[i, 0], t_neu[i, 1], t_neu[i, 2], v_n[i], v_e[i]], dtype=np.float64)
                stds = np.array([err_y[i], err_x[i], err_z[i], vn_err[i], ve_err[i]], dtype=np.float64)
            else:
                mtype = MeasurementType.POS_3D
                z = t_neu[i].copy()
                stds = np.array([err_y[i], err_x[i], err_z[i]], dtype=np.float64)
            R, rep_stds = _finalize_noise(stds)
        elif has_latlon[i]:
            mtype = MeasurementType.POS_2D
            z = t_neu[i, :2].copy()
            stds = np.array([err_y[i], err_x[i]], dtype=np.float64)
            R, rep_stds = _finalize_noise(stds)
        elif has_valid_range[i] and has_valid_az[i] and has_valid_el[i]:
            is_polar_family = True
            mtype = MeasurementType.SPHERICAL_3D
            z = np.array([rb_range[i], rb_az[i], rb_el[i]], dtype=np.float64)
            stds = np.array([rb_range_err[i], rb_az_err[i], rb_el_err[i]], dtype=np.float64)
            R, rep_stds = _finalize_noise(stds)
        elif has_valid_range[i] and has_valid_az[i]:
            is_polar_family = True
            mtype = MeasurementType.POLAR_2D
            z = np.array([rb_range[i], rb_az[i]], dtype=np.float64)
            stds = np.array([rb_range_err[i], rb_az_err[i]], dtype=np.float64)
            R, rep_stds = _finalize_noise(stds)
        elif has_valid_az[i]:
            is_polar_family = True
            mtype = MeasurementType.BEARING_1D
            z = np.array([rb_az[i]], dtype=np.float64)
            stds = np.array([rb_az_err[i]], dtype=np.float64)
            R, rep_stds = _finalize_noise(stds)
        else:
            mtype = MeasurementType.METADATA_ONLY
            z = np.empty(0, dtype=np.float64)

        has_assoc = False
        if assoc_det is not None:
            val = assoc_det.iat[i]
            if pd.notna(val) and not isinstance(val, (bool, np.bool_)):
                has_assoc = str(val).strip().lower() not in _EMPTY_ASSOC_TOKENS
            elif isinstance(val, (bool, np.bool_)):
                has_assoc = bool(val)

        if is_polar_family:
            row_cs = _pick_str(rb_cs_col, loc_cs_col, i)
            row_datum = _pick_str(rb_datum_col, loc_datum_col, i)
        else:
            row_cs = _pick_str(loc_cs_col, rb_cs_col, i)
            row_datum = _pick_str(loc_datum_col, rb_datum_col, i)

        meta_dict = {}
        for k, ser in extra_fields.items():
            if ser is not None and pd.notna(ser.iat[i]):
                meta_dict[k] = ser.iat[i]

        s_lla_row = (
            np.array([s_lat[i], s_lon[i], s_alt[i]], dtype=np.float64)
            if s_valid[i]
            else np.full(3, np.nan, dtype=np.float64)
        )

        events.append(
            CanonicalMeasurement(
                timestamp_ns=int(ts_ns[i]),
                sensor_id=meta.sensor_id,
                canonical_sensor_id=meta.canonical_sensor_id,
                team=meta.team,
                modality=meta.sensor_type,
                meas_type=mtype,
                sensor_lla=s_lla_row,
                sensor_neu=s_neu[i].copy(),
                z=z,
                R=R,
                raw_object_id=None if obj_ids is None or pd.isna(obj_ids.iat[i]) else str(obj_ids.iat[i]),
                report_id=None if rep_ids is None or pd.isna(rep_ids.iat[i]) else str(rep_ids.iat[i]),
                state=None if states is None or pd.isna(states.iat[i]) else str(states.iat[i]),
                detection_confidence=None if not np.isfinite(confs[i]) else float(confs[i]),
                raw_classification=None if classes is None or pd.isna(classes.iat[i]) else str(classes.iat[i]),
                # Quarantine pre-fused FUSION-NODE streams only; retain primary EO/IR & Cyber rows
                # while exposing has_associated_detections for cueing / CI correlation handling.
                is_quarantined=meta.is_fusion_node,
                has_associated_detections=has_assoc,
                coord_system=row_cs,
                datum=row_datum,
                metadata=meta_dict,
                reported_stds=rep_stds,
                sensor_datum=None if sens_datum is None or pd.isna(sens_datum.iat[i]) else str(sens_datum.iat[i]),
            )
        )

    return events
