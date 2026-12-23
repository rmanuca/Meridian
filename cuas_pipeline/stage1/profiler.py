from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from .ingest import (
    detect_azimuth_scale_to_rad,
    detect_error_is_degrees,
    normalize_columns,
    parse_sensor_filename,
    parse_timestamps_ns,
)


def profile_archive(raw_datasets: List[Tuple[str, str, pd.DataFrame]]) -> Dict[str, Any]:
    """Produce a structured diagnostic report for all ground-truth and sensor CSV files."""
    report: Dict[str, Any] = {"ground_truth": [], "sensors": [], "warnings": []}

    for cat, basename, df in raw_datasets:
        cmap = normalize_columns(df)
        if cat == "ground_truth":
            ts_col = cmap.get("timestamp")
            ts = parse_timestamps_ns(df[ts_col]) if ts_col else np.array([], dtype=np.int64)
            valid_ts = np.unique(ts[ts > 0])
            dt_med_ms = float(np.median(np.diff(valid_ts)) / 1e6) if valid_ts.size > 1 else None
            alt_diff = None
            if "altitude" in cmap and "geo_altitude" in cmap:
                diff = pd.to_numeric(df[cmap["geo_altitude"]], errors="coerce") - pd.to_numeric(
                    df[cmap["altitude"]], errors="coerce"
                )
                alt_diff = float(diff.median()) if diff.notna().any() else None

            report["ground_truth"].append(
                {
                    "file": basename,
                    "rows": int(len(df)),
                    "start_utc": str(pd.to_datetime(valid_ts.min(), utc=True)) if valid_ts.size else None,
                    "end_utc": str(pd.to_datetime(valid_ts.max(), utc=True)) if valid_ts.size else None,
                    "median_dt_ms": dt_med_ms,
                    "median_geo_minus_baro_alt_m": alt_diff,
                    "columns": list(df.columns),
                }
            )
        else:
            meta = parse_sensor_filename(basename)
            ts_col = cmap.get("timestamp")
            ts = parse_timestamps_ns(df[ts_col]) if ts_col else np.array([], dtype=np.int64)
            valid_ts = ts[ts > 0]

            def uniq(col_key: str) -> List[str]:
                c = cmap.get(col_key)
                if not c:
                    return []
                return [str(v) for v in df[c].dropna().unique()[:15]]

            def pos_med_num(col_key: str) -> float | None:
                c = cmap.get(col_key)
                if not c:
                    return None
                vals = pd.to_numeric(df[c], errors="coerce")
                vals = vals[vals.notna() & (vals > 0)]
                return float(vals.median()) if not vals.empty else None

            def num_arr(col_key: str) -> np.ndarray:
                c = cmap.get(col_key)
                if not c:
                    return np.empty(0, dtype=np.float64)
                return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)

            az_raw = num_arr("rangebearing_azimuth")
            az_err_raw = num_arr("rangebearing_azimutheror")
            if az_err_raw.size == 0:
                az_err_raw = num_arr("rangebearing_azimutheror".replace("eror", "error"))
            rb_cs_ser = df[cmap["rangebearing_coordinatesystem"]] if "rangebearing_coordinatesystem" in cmap else None
            loc_cs_ser = df[cmap["location_coordinatesystem"]] if "location_coordinatesystem" in cmap else None

            finite_az = np.abs(az_raw[np.isfinite(az_raw)])
            az_max = float(finite_az.max()) if finite_az.size > 0 else None
            az_is_deg = (
                detect_azimuth_scale_to_rad(
                    az_raw,
                    coord_sys=rb_cs_ser,
                    err_values=az_err_raw if az_err_raw.size > 0 else None,
                )
                < 1.0
            )

            err_x = num_arr("location_xerror")
            err_y = num_arr("location_yerror")
            err_is_deg = detect_error_is_degrees(err_x, err_y, meta.canonical_sensor_id, coord_sys=loc_cs_ser)

            entry = {
                "file": basename,
                "team": meta.team,
                "sensor_id": meta.sensor_id,
                "canonical_sensor_id": meta.canonical_sensor_id,
                "type": meta.sensor_type,
                "is_documented": meta.is_documented,
                "is_fusion_node": meta.is_fusion_node,
                "rows": int(len(df)),
                "start_utc": str(pd.to_datetime(valid_ts.min(), utc=True)) if valid_ts.size else None,
                "end_utc": str(pd.to_datetime(valid_ts.max(), utc=True)) if valid_ts.size else None,
                "columns": list(df.columns),
                "location_coordinateSystem": uniq("location_coordinatesystem"),
                "location_datum": uniq("location_datum"),
                "rangeBearing_coordinateSystem": uniq("rangebearing_coordinatesystem"),
                "rangeBearing_datum": uniq("rangebearing_datum"),
                "states": uniq("state"),
                "classification_samples": uniq("classification"),
                "median_location_xError": pos_med_num("location_xerror"),
                "median_location_yError": pos_med_num("location_yerror"),
                "median_location_zError": pos_med_num("location_zerror"),
                "max_abs_azimuth": az_max,
                "azimuth_detected_degrees": az_is_deg,
                "location_error_detected_degrees": err_is_deg,
                "has_associatedDetection_col": ("associateddetection" in cmap),
            }
            report["sensors"].append(entry)

            if not meta.is_documented:
                report["warnings"].append(f"Undocumented sensor schema: {basename} (id={meta.sensor_id})")
            if meta.is_fusion_node:
                report["warnings"].append(f"Fusion node quarantined by default to avoid double counting: {basename}")
            if az_is_deg:
                report["warnings"].append(
                    f"Azimuth detected in degrees (max={az_max:.2f}) and converted to radians in {basename}"
                    if az_max is not None
                    else f"Azimuth detected in degrees via coordinateSystem metadata in {basename}"
                )
            if err_is_deg:
                report["warnings"].append(
                    f"Horizontal location errors (median x={entry['median_location_xError']}, "
                    f"y={entry['median_location_yError']}) detected as degrees in {basename}"
                )

    return report
