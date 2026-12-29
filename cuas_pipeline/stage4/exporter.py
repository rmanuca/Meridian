from __future__ import annotations

from copy import copy as shallow_copy
from dataclasses import dataclass
import datetime
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union, cast
import uuid

import numpy as np
import openpyxl
from openpyxl.utils import column_index_from_string
from openpyxl.workbook import Workbook
from openpyxl.worksheet.worksheet import Worksheet
import pandas as pd

from stage1.geo import LocalNEUFrame
from stage3.attributes import (
    CLASSIFICATION_ENUM,
    FREQ_BAND_ENUM,
    IDENTITY_ENUM,
    PROTOCOL_ENUM,
    SERIAL_NUMBER_ENUM,
    UAV_MODEL_ENUM,
)

try:
    from stage3.tracker import NativeTrackSample, SampledTrackState
except ImportError:  # pragma: no cover - fallback if NativeTrackSample is aliased
    from stage3.tracker import SampledTrackState

    NativeTrackSample = SampledTrackState  # type: ignore[misc,assignment]

TrackSampleLike = Union[SampledTrackState, NativeTrackSample, Any]

SUBMISSION_COLUMNS = [
    "timestamp",
    "unix_timestamp",
    "latitude",
    "longitude",
    "altitude_m",
    "C_nn",
    "C_ne",
    "C_nu",
    "C_ee",
    "C_eu",
    "C_uu",
    "track_id",
    "classification",
    "classification_confidence",
    "identity",
    "uav_model/manufacturer",
    "protocol",
    "serial_number",
    "signal_frequency_band",
]

DEFAULT_CATEGORICAL_ENUMS: Dict[int, Tuple[str, ...]] = {
    12: CLASSIFICATION_ENUM,
    14: IDENTITY_ENUM,
    15: UAV_MODEL_ENUM,
    16: PROTOCOL_ENUM,
    17: SERIAL_NUMBER_ENUM,
    18: FREQ_BAND_ENUM,
}

MIN_EXPORT_COV_EIG_M2 = 1e-4


@dataclass(frozen=True)
class GridSlot:
    timestamp_str: str
    unix_timestamp_ms: float
    timestamp_ns: int
    raw_timestamp_cell: Any = None
    raw_unix_cell: Any = None


def _norm_header(val: Any) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", "", str(val)).strip().lower()


def _find_submission_worksheet(wb: Workbook) -> Worksheet:
    """Locate the 19-column submission worksheet (preferring wb.active if it matches)."""
    candidates = [wb.active] + [ws for ws in wb.worksheets if ws is not wb.active]
    for ws in candidates:
        if ws is None or ws.max_row < 1 or ws.max_column < 2:
            continue
        c1 = _norm_header(ws.cell(row=1, column=1).value)
        c2 = _norm_header(ws.cell(row=1, column=2).value)
        if c1 == "timestamp" and c2 == "unix_timestamp":
            return ws
    raise ValueError(
        f"No worksheet with ('timestamp', 'unix_timestamp') headers found in workbook sheets: {wb.sheetnames}"
    )


def _validate_template_headers(ws: Worksheet) -> None:
    headers = [ws.cell(row=1, column=c).value for c in range(1, min(ws.max_column, 19) + 1)]
    if len(headers) < 19:
        raise ValueError(f"Template worksheet '{ws.title}' has {len(headers)} columns; expected 19: {headers}")
    expected_norm = [_norm_header(h) for h in SUBMISSION_COLUMNS]
    actual_norm = [_norm_header(h) for h in headers[:19]]
    if actual_norm != expected_norm:
        mismatches = [
            (idx + 1, SUBMISSION_COLUMNS[idx], headers[idx])
            for idx in range(19)
            if actual_norm[idx] != expected_norm[idx]
        ]
        raise ValueError(f"Template header mismatch in '{ws.title}' (col, expected, actual): {mismatches}")


def _parse_cell_timestamp_ns(ts_raw: Any, unix_val_ms: Optional[float]) -> Tuple[str, int]:
    """Parse an Excel timestamp cell (ISO string or native datetime) to (iso_str, int64_ns)."""
    if isinstance(ts_raw, datetime.datetime):
        dt_utc = pd.Timestamp(ts_raw)
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.tz_localize("UTC")
        else:
            dt_utc = dt_utc.tz_convert("UTC")
        ns_from_dt = int(dt_utc.as_unit("ns").value) if hasattr(dt_utc, "as_unit") else int(dt_utc.value)
        if unix_val_ms is not None and np.isfinite(unix_val_ms):
            ns_from_unix = int(round(unix_val_ms * 1e6))
            if abs(ns_from_dt - ns_from_unix) <= 2_000_000:
                ns_from_dt = ns_from_unix
                dt_utc = pd.Timestamp(ns_from_dt, tz="UTC")
        return dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), ns_from_dt

    ts_str = str(ts_raw).strip()
    dt = pd.to_datetime(ts_str, utc=True, errors="coerce")
    if pd.isna(dt):
        if unix_val_ms is not None and np.isfinite(unix_val_ms):
            ns_val = int(round(unix_val_ms * 1e6))
            return ts_str, ns_val
        raise ValueError(f"Unparseable template timestamp cell: {ts_raw!r}")
    ns_val = int(dt.as_unit("ns").value) if hasattr(dt, "as_unit") else int(dt.value)
    return ts_str, ns_val


def load_template_grid(template_xlsx: str | Path) -> Tuple[Workbook, List[GridSlot]]:
    """
    Read pre-filled (timestamp, unix_timestamp) rows from an official .xlsx template
    without altering their types or formatting. Supports cached formula values if present.
    """
    wb = openpyxl.load_workbook(template_xlsx)
    ws: Worksheet = _find_submission_worksheet(wb)
    _validate_template_headers(ws)
    wb.active = wb.worksheets.index(ws)

    wb_val: Optional[Workbook] = None
    ws_val: Optional[Worksheet] = None

    def _cached_val(r_idx: int, c_idx: int) -> Any:
        nonlocal wb_val, ws_val
        if wb_val is None:
            wb_val = openpyxl.load_workbook(template_xlsx, data_only=True, read_only=True)
            ws_val = cast(Workbook, wb_val)[ws.title]
        assert ws_val is not None
        return ws_val.cell(row=r_idx, column=c_idx).value

    slots: List[GridSlot] = []
    try:
        for r in range(2, ws.max_row + 1):
            ts_raw = ws.cell(row=r, column=1).value
            unix_raw = ws.cell(row=r, column=2).value
            if ts_raw is None and unix_raw is None:
                continue

            if isinstance(ts_raw, str) and ts_raw.strip().startswith("="):
                ts_eval = _cached_val(r, 1)
                if ts_eval is not None:
                    ts_raw = ts_eval

            unix_cell_to_keep: Any = unix_raw
            unix_ms: Optional[float] = None
            if isinstance(unix_raw, str) and unix_raw.strip().startswith("="):
                u_eval = _cached_val(r, 2)
                if u_eval is not None:
                    unix_cell_to_keep = u_eval
                    unix_ms = float(u_eval)
            elif unix_raw is not None:
                unix_ms = float(cast(float, unix_raw))

            if ts_raw is None and unix_ms is not None:
                ts_ns = int(round(unix_ms * 1e6))
                ts_str = pd.Timestamp(ts_ns, tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                ts_raw = ts_str
            else:
                ts_str, ts_ns = _parse_cell_timestamp_ns(ts_raw, unix_ms)

            if unix_ms is None:
                unix_ms = ts_ns / 1e6
                unix_cell_to_keep = unix_ms

            slots.append(
                GridSlot(
                    timestamp_str=ts_str,
                    unix_timestamp_ms=float(cast(float, unix_ms)),
                    timestamp_ns=ts_ns,
                    raw_timestamp_cell=ts_raw,
                    raw_unix_cell=unix_cell_to_keep,
                )
            )
    finally:
        if wb_val is not None:
            wb_val.close()

    return wb, slots


def build_synthetic_grid(start_ns: int, end_ns: int, step_ms: int = 100) -> Tuple[Workbook, List[GridSlot]]:
    """
    Create a fresh 19-column workbook & 100 ms UTC grid when no official template .xlsx is provided.
    Grid ticks lie on exact `step_ms` boundaries inside `[start_ns, end_ns]`; if a narrow extrapolation
    span straddles no `step_ms` multiple, emits a single ceiling `step_ms` UTC boundary tick.
    """
    if end_ns < start_ns:
        raise ValueError(f"end_ns ({end_ns}) must be >= start_ns ({start_ns})")

    wb = Workbook()
    ws: Worksheet = cast(Worksheet, wb.active)
    ws.title = "Submission"
    ws.append(SUBMISSION_COLUMNS)

    step_ns = step_ms * 1_000_000
    t_first = ((start_ns + step_ns - 1) // step_ns) * step_ns
    if t_first > end_ns:
        tick_ns_list = [t_first]
    else:
        tick_ns_list = list(range(t_first, end_ns + 1, step_ns))

    slots: List[GridSlot] = []
    for t in tick_ns_list:
        ts_str = pd.Timestamp(t, tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        unix_ms = t / 1e6
        slots.append(
            GridSlot(
                timestamp_str=ts_str,
                unix_timestamp_ms=unix_ms,
                timestamp_ns=t,
                raw_timestamp_cell=ts_str,
                raw_unix_cell=unix_ms,
            )
        )

    return wb, slots


def _resolve_formula_list_options(wb: Workbook, ws: Worksheet, formula1: Optional[str]) -> Optional[Tuple[str, ...]]:
    if not formula1:
        return None
    f = str(formula1).strip()
    if not f:
        return None

    if (f.startswith('"') and f.endswith('"')) or (not f.startswith("=") and "," in f and ":" not in f):
        inner = f[1:-1] if (f.startswith('"') and f.endswith('"')) else f
        opts = tuple(part.strip() for part in inner.split(",") if part.strip())
        return opts if opts else None

    ref = f[1:].strip() if f.startswith("=") else f
    target_ws = ws
    if "!" in ref:
        sheet_part, cell_part = ref.split("!", 1)
        sheet_name = sheet_part.strip().strip("'\"")
        if sheet_name in wb.sheetnames:
            target_ws = wb[sheet_name]
        else:
            return None
    else:
        cell_part = ref

    m = re.match(r"^\$?([A-Za-z]+)\$?(\d+):\$?([A-Za-z]+)\$?(\d+)$", cell_part.strip())
    if not m:
        return None
    c1, r1 = column_index_from_string(m.group(1)), int(m.group(2))
    c2, r2 = column_index_from_string(m.group(3)), int(m.group(4))
    if c1 > c2 or r1 > r2 or (r2 - r1) > 500:
        return None

    vals: List[str] = []
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            v = target_ws.cell(row=r, column=c).value
            if v is not None and str(v).strip():
                vals.append(str(v).strip())
    return tuple(vals) if vals else None


def extract_workbook_dropdown_enums(wb: Workbook, ws: Optional[Worksheet] = None) -> Dict[int, Tuple[str, ...]]:
    ws = ws or _find_submission_worksheet(wb)
    effective: Dict[int, Tuple[str, ...]] = dict(DEFAULT_CATEGORICAL_ENUMS)

    for dv in cast(Worksheet, ws).data_validations.dataValidation:
        if dv.type != "list":
            continue
        opts = _resolve_formula_list_options(wb, cast(Worksheet, ws), dv.formula1)
        if not opts:
            continue
        for rng in str(dv.sqref).split():
            start_cell = rng.split(":", 1)[0]
            col_letters = "".join(ch for ch in start_cell if ch.isalpha())
            if not col_letters:
                continue
            col_idx_0 = column_index_from_string(col_letters) - 1
            if col_idx_0 in DEFAULT_CATEGORICAL_ENUMS:
                effective[col_idx_0] = opts

    return effective


def _harmonize_enum_value(val: str, allowed: Sequence[str]) -> str:
    if val in allowed:
        return val
    val_low = val.strip().lower()
    for cand in allowed:
        if cand.strip().lower() == val_low:
            return cand
    if val_low in ("dji ocusyinc", "dji ocusync"):
        for cand in allowed:
            if cand.strip().lower() in ("dji ocusyinc", "dji ocusync"):
                return cand
    if val_low in ("clutter", "none", ""):
        for cand in allowed:
            if cand.strip().lower() == "unknown":
                return cand
    return val


def _round_spd_upper_triangle(C_neu: np.ndarray, decimals: int = 6) -> Tuple[float, float, float, float, float, float]:
    C_sym = 0.5 * (C_neu + C_neu.T)
    eigvals, eigvecs = np.linalg.eigh(C_sym)
    C_psd = (eigvecs * np.maximum(eigvals, MIN_EXPORT_COV_EIG_M2)) @ eigvecs.T
    C_psd = 0.5 * (C_psd + C_psd.T)

    c_nn = round(float(C_psd[0, 0]), decimals)
    c_ne = round(float(C_psd[0, 1]), decimals)
    c_nu = round(float(C_psd[0, 2]), decimals)
    c_ee = round(float(C_psd[1, 1]), decimals)
    c_eu = round(float(C_psd[1, 2]), decimals)
    c_uu = round(float(C_psd[2, 2]), decimals)

    C_chk = np.array([[c_nn, c_ne, c_nu], [c_ne, c_ee, c_eu], [c_nu, c_eu, c_uu]], dtype=np.float64)
    min_eig = float(np.min(np.linalg.eigvalsh(C_chk)))
    if min_eig < 1e-5:
        bump = max(MIN_EXPORT_COV_EIG_M2 - min_eig, MIN_EXPORT_COV_EIG_M2)
        c_nn = round(c_nn + bump, decimals)
        c_ee = round(c_ee + bump, decimals)
        c_uu = round(c_uu + bump, decimals)

    return c_nn, c_ne, c_nu, c_ee, c_eu, c_uu


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _extract_sample_uuid(sample: TrackSampleLike) -> str:
    uid = getattr(sample, "track_uuid", None)
    if uid is None:
        uid = getattr(sample, "track_id", "Unknown")
    return str(uid).strip()


def _extract_sample_pos_neu(sample: TrackSampleLike) -> np.ndarray:
    pos = getattr(sample, "pos_neu", None)
    if pos is not None:
        return np.asarray(pos, dtype=np.float64)[:3]
    for vec_attr in ("x_post", "x", "state"):
        vec = getattr(sample, vec_attr, None)
        if vec is not None:
            return np.asarray(vec, dtype=np.float64)[:3]
    raise AttributeError(f"Track sample {type(sample).__name__} has neither pos_neu nor x_post.")


def _extract_sample_cov_pos_neu(sample: TrackSampleLike) -> np.ndarray:
    for cov_attr in ("cov_pos_neu", "cov_target_neu", "P_post", "P", "covariance", "cov_neu"):
        cov = getattr(sample, cov_attr, None)
        if cov is not None:
            return np.asarray(cov, dtype=np.float64)[:3, :3]
    # Fallback for frozen dataclasses or objects with __slots__ where getattr may fail
    # but fields are discoverable via dataclass introspection
    if hasattr(type(sample), "__dataclass_fields__"):
        for fname in ("cov_pos_neu", "cov_target_neu", "P_post", "P", "covariance", "cov_neu"):
            if fname in type(sample).__dataclass_fields__:
                try:
                    cov = object.__getattribute__(sample, fname)
                    if cov is not None:
                        return np.asarray(cov, dtype=np.float64)[:3, :3]
                except AttributeError:
                    pass
    raise AttributeError(f"Track sample {type(sample).__name__} has no 3x3 position covariance attribute.")


def _extract_sample_attrs(sample: TrackSampleLike) -> Any:
    for attr_name in ("attrs", "attributes", "attr_snapshot"):
        sub = getattr(sample, attr_name, None)
        if sub is not None:
            return sub
    return sample


def _extract_sample_uas_confidence(sample: TrackSampleLike) -> float:
    """
    Resolve target identification confidence score s_UAS = 1 - P(Clutter | Z_{1:k})
    for operating-point filtering and precision-recall threshold sweeps (Math Spec §2.3).
    """
    attrs = _extract_sample_attrs(sample)
    for obj in (sample, attrs):
        for field_name in ("uas_confidence", "uas_probability", "uas_prob"):
            val = _safe_float(getattr(obj, field_name, None))
            if val is not None:
                return float(np.clip(val, 0.0, 1.0))

    for obj in (attrs, sample):
        for cl_name in ("clutter_prob", "clutter_probability"):
            c_val = _safe_float(getattr(obj, cl_name, None))
            if c_val is not None:
                return float(np.clip(1.0 - c_val, 0.0, 1.0))

    cls_conf = _safe_float(getattr(attrs, "classification_confidence", None))
    if cls_conf is not None:
        return float(np.clip(cls_conf, 0.0, 1.0))

    cls_str = str(getattr(attrs, "classification", "Unknown")).strip().lower()
    return 0.0 if cls_str == "clutter" else 1.0


def _passes_conf_threshold(sample: TrackSampleLike, conf_threshold: Optional[float]) -> bool:
    if conf_threshold is None or float(conf_threshold) <= 0.0:
        return True
    return _extract_sample_uas_confidence(sample) >= float(conf_threshold) - 1e-12


def _format_track_row_cells(
    ts_cell: Any,
    unix_cell: Any,
    sample: TrackSampleLike,
    frame: LocalNEUFrame,
    allowed_enums: Optional[Dict[int, Sequence[str]]] = None,
    *,
    use_uas_conf_column: bool = False,
) -> List[Any]:
    pos_neu = _extract_sample_pos_neu(sample)
    cov_pos_neu = _extract_sample_cov_pos_neu(sample)
    lla = frame.neu_to_lla(pos_neu)
    lat_deg, lon_deg, alt_m = float(lla[0]), float(lla[1]), float(lla[2])

    C_neu = frame.rotate_cov_to_target_neu(cov_pos_neu, lat_deg, lon_deg)
    c_nn, c_ne, c_nu, c_ee, c_eu, c_uu = _round_spd_upper_triangle(C_neu, decimals=6)

    enums = allowed_enums or DEFAULT_CATEGORICAL_ENUMS
    a = _extract_sample_attrs(sample)

    if use_uas_conf_column:
        conf_val = _extract_sample_uas_confidence(sample)
    else:
        raw_cls_conf = _safe_float(getattr(a, "classification_confidence", None))
        conf_val = raw_cls_conf if raw_cls_conf is not None else _extract_sample_uas_confidence(sample)

    return [
        ts_cell,
        unix_cell,
        round(lat_deg, 8),
        round(lon_deg, 8),
        round(alt_m, 3),
        c_nn,
        c_ne,
        c_nu,
        c_ee,
        c_eu,
        c_uu,
        _extract_sample_uuid(sample),
        _harmonize_enum_value(
            str(getattr(a, "classification", "Unknown")),
            cast(Sequence[str], enums.get(12, CLASSIFICATION_ENUM)),
        ),
        round(float(np.clip(conf_val, 0.0, 1.0)), 4),
        _harmonize_enum_value(
            str(getattr(a, "identity", "Unknown")),
            cast(Sequence[str], enums.get(14, IDENTITY_ENUM)),
        ),
        _harmonize_enum_value(
            str(getattr(a, "uav_model", "Unknown")),
            cast(Sequence[str], enums.get(15, UAV_MODEL_ENUM)),
        ),
        _harmonize_enum_value(
            str(getattr(a, "protocol", "Unknown")),
            cast(Sequence[str], enums.get(16, PROTOCOL_ENUM)),
        ),
        _harmonize_enum_value(
            str(getattr(a, "serial_number", "Unknown")),
            cast(Sequence[str], enums.get(17, SERIAL_NUMBER_ENUM)),
        ),
        _harmonize_enum_value(
            str(getattr(a, "signal_frequency_band", "Unknown")),
            cast(Sequence[str], enums.get(18, FREQ_BAND_ENUM)),
        ),
    ]


def format_submission_row(
    slot: GridSlot,
    track: TrackSampleLike,
    frame: LocalNEUFrame,
    allowed_enums: Optional[Dict[int, Sequence[str]]] = None,
) -> List[Any]:
    ts_cell = slot.raw_timestamp_cell if slot.raw_timestamp_cell is not None else slot.timestamp_str
    unix_cell = slot.raw_unix_cell if slot.raw_unix_cell is not None else slot.unix_timestamp_ms
    return _format_track_row_cells(ts_cell, unix_cell, track, frame, allowed_enums=allowed_enums)


def format_native_track_row(
    sample: TrackSampleLike,
    frame: LocalNEUFrame,
    allowed_enums: Optional[Dict[int, Sequence[str]]] = None,
    *,
    use_uas_conf_column: bool = False,
) -> List[Any]:
    ts_ns = int(getattr(sample, "timestamp_ns"))
    ts_str = pd.Timestamp(ts_ns, tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    unix_ms = ts_ns / 1e6
    return _format_track_row_cells(
        ts_str,
        unix_ms,
        sample,
        frame,
        allowed_enums=allowed_enums,
        use_uas_conf_column=use_uas_conf_column,
    )


def write_tracks_csv(rows: Sequence[Sequence[Any]], out_csv: str | Path) -> Path:
    """Serialize 19-column native or 100 ms grid track rows to a UTF-8 CSV file."""
    csv_target = Path(out_csv)
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    normalized_rows: List[List[Any]] = []
    for row in rows:
        r_list = list(row)
        if r_list and isinstance(r_list[0], datetime.datetime):
            dt_utc = pd.Timestamp(r_list[0])
            dt_utc = dt_utc.tz_localize("UTC") if dt_utc.tzinfo is None else dt_utc.tz_convert("UTC")
            r_list[0] = dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        normalized_rows.append(r_list)
    df = pd.DataFrame(normalized_rows, columns=SUBMISSION_COLUMNS)
    df.to_csv(csv_target, index=False)
    return csv_target


def validate_submission_rows(
    rows: List[List[Any]],
    allowed_enums: Optional[Dict[int, Sequence[str]]] = None,
    expected_slots: Optional[Sequence[GridSlot]] = None,
) -> List[str]:
    errors: List[str] = []
    enums = allowed_enums or DEFAULT_CATEGORICAL_ENUMS

    seen_uuids_by_ts: Dict[str, Set[str]] = {}
    has_empty_row_by_ts: Set[str] = set()
    has_track_row_by_ts: Set[str] = set()
    observed_slot_keys: List[Tuple[Any, Any]] = []
    last_slot_key: Optional[Tuple[Any, Any]] = None

    def _add_err(msg: str) -> bool:
        errors.append(msg)
        if len(errors) >= 25:
            errors.append("Validation error limit (25) reached; stopping early.")
            return True
        return False

    for idx, row in enumerate(rows, start=2):
        if len(row) != 19:
            if _add_err(f"Row {idx}: expected 19 columns, got {len(row)}"):
                return errors
            continue

        if row[0] is None or row[1] is None:
            if _add_err(f"Row {idx}: missing pre-filled timestamp or unix_timestamp"):
                return errors
            continue

        ts_key = str(row[0]).strip()
        slot_pair = (row[0], row[1])
        if slot_pair != last_slot_key:
            observed_slot_keys.append(slot_pair)
            last_slot_key = slot_pair

        if all(v is None for v in row[2:]):
            if ts_key in has_track_row_by_ts or ts_key in has_empty_row_by_ts:
                if _add_err(f"Row {idx}: duplicate or mixed empty/populated rows at timestamp '{ts_key}'"):
                    return errors
            has_empty_row_by_ts.add(ts_key)
            continue

        if any(v is None for v in row[2:]):
            if _add_err(f"Row {idx}: partially populated row (None cells in columns 3..19)"):
                return errors
            continue

        if ts_key in has_empty_row_by_ts:
            if _add_err(f"Row {idx}: mixed empty and populated track rows at timestamp '{ts_key}'"):
                return errors
        has_track_row_by_ts.add(ts_key)

        lat = _safe_float(row[2])
        lon = _safe_float(row[3])
        alt = _safe_float(row[4])
        if lat is None or lon is None or alt is None:
            if _add_err(f"Row {idx}: non-numeric position ({row[2]!r}, {row[3]!r}, {row[4]!r})"):
                return errors
        elif not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            if _add_err(f"Row {idx}: invalid WGS84 coordinates ({lat}, {lon})"):
                return errors

        cov_floats = [_safe_float(v) for v in row[5:11]]
        if any(v is None for v in cov_floats):
            if _add_err(f"Row {idx}: non-numeric NEU covariance entry in {row[5:11]!r}"):
                return errors
        else:
            c_nn, c_ne, c_nu, c_ee, c_eu, c_uu = [float(v) for v in cov_floats]  # type: ignore[arg-type]
            C = np.array([[c_nn, c_ne, c_nu], [c_ne, c_ee, c_eu], [c_nu, c_eu, c_uu]], dtype=np.float64)
            min_eig = float(np.min(np.linalg.eigvalsh(C)))
            if c_nn < 0.0 or c_ee < 0.0 or c_uu < 0.0 or min_eig < -1e-9:
                if _add_err(f"Row {idx}: non-PSD NEU covariance (min_eig={min_eig:.3e})"):
                    return errors

        uid_str = str(row[11]).strip()
        try:
            uuid.UUID(uid_str)
        except ValueError:
            if _add_err(f"Row {idx}: invalid UUID track_id '{row[11]}'"):
                return errors
        else:
            ts_uuids = seen_uuids_by_ts.setdefault(ts_key, set())
            if uid_str in ts_uuids:
                if _add_err(f"Row {idx}: duplicate track_id '{uid_str}' at timestamp '{ts_key}'"):
                    return errors
            ts_uuids.add(uid_str)

        conf = _safe_float(row[13])
        if conf is None or not (0.0 <= conf <= 1.0):
            if _add_err(f"Row {idx}: classification_confidence out of [0, 1]: {row[13]!r}"):
                return errors

        checks = [
            (12, enums.get(12, CLASSIFICATION_ENUM), "classification"),
            (14, enums.get(14, IDENTITY_ENUM), "identity"),
            (15, enums.get(15, UAV_MODEL_ENUM), "uav_model/manufacturer"),
            (16, enums.get(16, PROTOCOL_ENUM), "protocol"),
            (17, enums.get(17, SERIAL_NUMBER_ENUM), "serial_number"),
            (18, enums.get(18, FREQ_BAND_ENUM), "signal_frequency_band"),
        ]
        for col_i, allowed, name in checks:
            if row[col_i] not in allowed:
                if _add_err(f"Row {idx}: invalid {name}='{row[col_i]}'"):
                    return errors

    if expected_slots is not None:
        exp_keys = [
            (
                s.raw_timestamp_cell if s.raw_timestamp_cell is not None else s.timestamp_str,
                s.raw_unix_cell if s.raw_unix_cell is not None else s.unix_timestamp_ms,
            )
            for s in expected_slots
        ]
        if len(observed_slot_keys) != len(exp_keys):
            _add_err(
                f"Grid slot count mismatch: expected {len(exp_keys)} distinct template timestamps, "
                f"got {len(observed_slot_keys)}"
            )
        else:
            for s_i, (obs_p, exp_p) in enumerate(zip(observed_slot_keys, exp_keys)):
                if obs_p[0] != exp_p[0] or float(obs_p[1]) != float(exp_p[1]):
                    if _add_err(f"Slot {s_i} modified: expected {exp_p!r}, got {obs_p!r}"):
                        return errors

    return errors


def _stretch_submission_data_validations(ws: Worksheet, final_row: int) -> None:
    if final_row < 2:
        return
    for dv in ws.data_validations.dataValidation:
        updated_ranges: List[str] = []
        for rng in str(dv.sqref).split():
            if ":" in rng:
                start_cell, end_cell = rng.split(":", 1)
            else:
                start_cell = end_cell = rng

            start_col = "".join(ch for ch in start_cell if ch.isalpha())
            start_row_str = "".join(ch for ch in start_cell if ch.isdigit())
            end_col = "".join(ch for ch in end_cell if ch.isalpha())

            if (
                start_col
                and end_col
                and start_row_str
                and int(start_row_str) >= 2
                and column_index_from_string(end_col) <= 19
            ):
                clean_start = f"{start_col}{int(start_row_str)}"
                updated_ranges.append(f"{clean_start}:{end_col}{final_row}")
            else:
                updated_ranges.append(rng)
        dv.sqref = " ".join(updated_ranges)


def _dedup_samples_by_uuid_keep_latest(samples: Sequence[TrackSampleLike]) -> List[TrackSampleLike]:
    """Ensure at most one row per track_uuid at an identical timestamp, retaining the latest update."""
    by_uid: Dict[str, TrackSampleLike] = {}
    order: List[str] = []
    for smp in samples:
        uid = _extract_sample_uuid(smp)
        if uid not in by_uid:
            order.append(uid)
        by_uid[uid] = smp
    return [by_uid[uid] for uid in order]


def write_native_tracks_workbook(
    native_samples: Sequence[TrackSampleLike],
    frame: LocalNEUFrame,
    out_xlsx: str | Path,
    *,
    conf_threshold: float = 0.30,
    allowed_enums: Optional[Dict[int, Sequence[str]]] = None,
    write_csv: bool = False,
    csv_path: Optional[str | Path] = None,
    write_candidates_sidecar: bool = True,
) -> Dict[str, Any]:
    """
    v3.0 Default Track Exporter (Functional Spec §3 Algorithm 5 & §5.2):
    Serializes non-interpolated `NativeTrackSample` emissions chronologically by `timestamp_ns`
    into the 19-column `scenario_<N>_iteration_<M>.xlsx` schema without synthetic 100 ms grid
    resampling or empty grid rows. Cleanly saves a header-only 19-column workbook when zero
    confirmed tracks meet `conf_threshold`.
    """
    eff_enums = dict(allowed_enums) if allowed_enums is not None else dict(DEFAULT_CATEGORICAL_ENUMS)

    indexed_all = sorted(
        enumerate(native_samples),
        key=lambda pair: (int(getattr(pair[1], "timestamp_ns", 0)), pair[0]),
    )
    ordered_all = [smp for _, smp in indexed_all]

    kept_samples: List[TrackSampleLike] = []
    filtered_out_count = 0
    has_distinct_uas_conf = False

    for smp in ordered_all:
        uas_c = _extract_sample_uas_confidence(smp)
        attrs = _extract_sample_attrs(smp)
        cls_c = _safe_float(getattr(attrs, "classification_confidence", None))
        if cls_c is not None and abs(uas_c - cls_c) > 1e-4:
            has_distinct_uas_conf = True

        if _passes_conf_threshold(smp, conf_threshold):
            kept_samples.append(smp)
        else:
            filtered_out_count += 1

    # Group by formatted ISO-8601 UTC timestamp string so simultaneous multi-channel scans
    # updating the same track_uuid emit a single consolidated posterior row at t_k.
    grouped_kept: Dict[str, List[TrackSampleLike]] = {}
    ts_key_order: List[str] = []
    for smp in kept_samples:
        ts_ns = int(getattr(smp, "timestamp_ns"))
        ts_key = pd.Timestamp(ts_ns, tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        if ts_key not in grouped_kept:
            grouped_kept[ts_key] = []
            ts_key_order.append(ts_key)
        grouped_kept[ts_key].append(smp)

    rows: List[List[Any]] = []
    unique_uuids: Set[str] = set()
    multi_target_timestamps = 0

    for ts_key in ts_key_order:
        dedup_at_ts = _dedup_samples_by_uuid_keep_latest(grouped_kept[ts_key])
        if len(dedup_at_ts) > 1:
            multi_target_timestamps += 1
        for smp in dedup_at_ts:
            unique_uuids.add(_extract_sample_uuid(smp))
            rows.append(format_native_track_row(smp, frame, allowed_enums=eff_enums))

    errors = validate_submission_rows(rows, allowed_enums=eff_enums, expected_slots=None)
    if errors:
        raise ValueError("Native track workbook validation failed:\n" + "\n".join(errors))

    out_path = Path(out_xlsx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written_csv_path: Optional[Path] = None
    ws_title = "Submission"

    if out_path.suffix.lower() == ".csv":
        written_csv_path = write_tracks_csv(rows, out_path)
    else:
        wb = Workbook()
        ws: Worksheet = cast(Worksheet, wb.active)
        ws.title = ws_title
        ws.append(SUBMISSION_COLUMNS)
        for row_vals in rows:
            ws.append(row_vals)
        wb.save(out_path)

        if write_csv or csv_path is not None:
            target_csv = Path(csv_path) if csv_path is not None else out_path.with_suffix(".csv")
            written_csv_path = write_tracks_csv(rows, target_csv)

    # Emit unthresholded sweep candidates sidecar when operating-point filtering truncated
    # lower-confidence tracks (0 < s_UAS < conf_threshold) so Stage 4 PR sweeps span [0.05, 0.95].
    candidates_sidecar_path: Optional[Path] = None
    if (
        write_candidates_sidecar
        and out_path.suffix.lower() != ".csv"
        and (filtered_out_count > 0 or has_distinct_uas_conf)
    ):
        grouped_cand: Dict[str, List[TrackSampleLike]] = {}
        cand_ts_order: List[str] = []
        for smp in ordered_all:
            if _extract_sample_uas_confidence(smp) <= 0.0:
                continue
            ts_ns = int(getattr(smp, "timestamp_ns"))
            ts_key = pd.Timestamp(ts_ns, tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            if ts_key not in grouped_cand:
                grouped_cand[ts_key] = []
                cand_ts_order.append(ts_key)
            grouped_cand[ts_key].append(smp)

        cand_rows: List[List[Any]] = []
        for ts_key in cand_ts_order:
            for smp in _dedup_samples_by_uuid_keep_latest(grouped_cand[ts_key]):
                cand_rows.append(
                    format_native_track_row(
                        smp,
                        frame,
                        allowed_enums=eff_enums,
                        use_uas_conf_column=True,
                    )
                )
        candidates_sidecar_path = write_tracks_csv(
            cand_rows,
            out_path.with_name(f"{out_path.stem}.candidates.csv"),
        )

    return {
        "output_file": str(out_path),
        "csv_file": str(written_csv_path) if written_csv_path is not None else None,
        "candidates_file": str(candidates_sidecar_path) if candidates_sidecar_path is not None else None,
        "worksheet": ws_title,
        "interpolation_mode": "native_no_interpolation",
        "conf_threshold": float(conf_threshold),
        "native_timestamps": len(ts_key_order),
        "grid_timestamps": len(ts_key_order),
        "total_input_samples": len(ordered_all),
        "filtered_below_conf_samples": int(filtered_out_count),
        "total_output_rows": len(rows),
        "empty_timestamps": 0,
        "multi_target_timestamps": multi_target_timestamps,
        "unique_confirmed_tracks": len(unique_uuids),
    }


def write_submission_workbook(
    wb: Workbook,
    slots: List[GridSlot],
    samples_by_slot: Dict[int, List[SampledTrackState]],
    frame: LocalNEUFrame,
    out_xlsx: str | Path,
    *,
    conf_threshold: float = 0.30,
    allowed_enums: Optional[Dict[int, Sequence[str]]] = None,
    write_csv: bool = False,
    csv_path: Optional[str | Path] = None,
    write_candidates_sidecar: bool = True,
) -> Dict[str, Any]:
    """
    Write 100 ms UTC time-interpolated track states (`--time-interpolation` mode)
    preserving template grid slots, cell formatting, and dropdown validations.
    """
    ws = _find_submission_worksheet(wb)
    eff_enums: Dict[int, Sequence[str]] = (
        dict(allowed_enums)
        if allowed_enums is not None
        else cast(Dict[int, Sequence[str]], extract_workbook_dropdown_enums(wb, ws))
    )

    rows: List[List[Any]] = []
    empty_timestamps = 0
    multi_target_timestamps = 0
    unique_uuids: Set[str] = set()
    filtered_out_count = 0
    has_distinct_uas_conf = False

    for slot_idx, slot in enumerate(slots):
        raw_slot_samples = samples_by_slot.get(slot_idx, [])
        kept_slot: List[TrackSampleLike] = []
        for tr in raw_slot_samples:
            uas_c = _extract_sample_uas_confidence(tr)
            attrs = _extract_sample_attrs(tr)
            cls_c = _safe_float(getattr(attrs, "classification_confidence", None))
            if cls_c is not None and abs(uas_c - cls_c) > 1e-4:
                has_distinct_uas_conf = True

            if _passes_conf_threshold(tr, conf_threshold):
                kept_slot.append(tr)
            else:
                filtered_out_count += 1

        active = _dedup_samples_by_uuid_keep_latest(kept_slot)
        if not active:
            ts_cell = slot.raw_timestamp_cell if slot.raw_timestamp_cell is not None else slot.timestamp_str
            unix_cell = slot.raw_unix_cell if slot.raw_unix_cell is not None else slot.unix_timestamp_ms
            rows.append([ts_cell, unix_cell] + [None] * 17)
            empty_timestamps += 1
        else:
            if len(active) > 1:
                multi_target_timestamps += 1
            for tr in active:
                unique_uuids.add(_extract_sample_uuid(tr))
                rows.append(format_submission_row(slot, tr, frame, allowed_enums=eff_enums))

    errors = validate_submission_rows(rows, allowed_enums=eff_enums, expected_slots=slots)
    if errors:
        raise ValueError("Submission validation failed:\n" + "\n".join(errors))

    out_path = Path(out_xlsx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written_csv_path: Optional[Path] = None

    if out_path.suffix.lower() == ".csv":
        written_csv_path = write_tracks_csv(rows, out_path)
    else:
        proto_styles: List[Dict[str, Any]] = []
        has_proto = ws.max_row >= 2
        if has_proto:
            for c in range(1, 20):
                cell = ws.cell(row=2, column=c)
                proto_styles.append(
                    {
                        "number_format": cell.number_format,
                        "has_style": cell.has_style,
                        "font": shallow_copy(cell.font) if cell.has_style else None,
                        "fill": shallow_copy(cell.fill) if cell.has_style else None,
                        "border": shallow_copy(cell.border) if cell.has_style else None,
                        "alignment": shallow_copy(cell.alignment) if cell.has_style else None,
                    }
                )

        prev_max_row = ws.max_row
        for r_offset, row_vals in enumerate(rows):
            r_excel = 2 + r_offset
            need_style = has_proto and (r_excel > prev_max_row)
            for c_offset, val in enumerate(row_vals):
                cell = ws.cell(row=r_excel, column=1 + c_offset, value=val)
                if has_proto:
                    st = proto_styles[c_offset]
                    cell.number_format = st["number_format"]
                    if need_style and st["has_style"]:
                        cell.font = shallow_copy(st["font"])
                        cell.fill = shallow_copy(st["fill"])
                        cell.border = shallow_copy(st["border"])
                        cell.alignment = shallow_copy(st["alignment"])

        final_row = 1 + len(rows)
        if prev_max_row > final_row:
            for r_clear in range(final_row + 1, prev_max_row + 1):
                for c_clear in range(1, 20):
                    ws.cell(row=r_clear, column=c_clear, value=None)

        _stretch_submission_data_validations(ws, final_row=final_row)
        wb.save(out_path)

        if write_csv or csv_path is not None:
            target_csv = Path(csv_path) if csv_path is not None else out_path.with_suffix(".csv")
            written_csv_path = write_tracks_csv(rows, target_csv)

    candidates_sidecar_path: Optional[Path] = None
    if (
        write_candidates_sidecar
        and out_path.suffix.lower() != ".csv"
        and (filtered_out_count > 0 or has_distinct_uas_conf)
    ):
        cand_rows: List[List[Any]] = []
        for slot_idx, slot in enumerate(slots):
            pos_cands = _dedup_samples_by_uuid_keep_latest(
                [tr for tr in samples_by_slot.get(slot_idx, []) if _extract_sample_uas_confidence(tr) > 0.0]
            )
            ts_cell = slot.raw_timestamp_cell if slot.raw_timestamp_cell is not None else slot.timestamp_str
            unix_cell = slot.raw_unix_cell if slot.raw_unix_cell is not None else slot.unix_timestamp_ms
            if not pos_cands:
                cand_rows.append([ts_cell, unix_cell] + [None] * 17)
            else:
                for tr in pos_cands:
                    cand_rows.append(
                        _format_track_row_cells(
                            ts_cell,
                            unix_cell,
                            tr,
                            frame,
                            allowed_enums=eff_enums,
                            use_uas_conf_column=True,
                        )
                    )
        candidates_sidecar_path = write_tracks_csv(
            cand_rows,
            out_path.with_name(f"{out_path.stem}.candidates.csv"),
        )

    return {
        "output_file": str(out_path),
        "csv_file": str(written_csv_path) if written_csv_path is not None else None,
        "candidates_file": str(candidates_sidecar_path) if candidates_sidecar_path is not None else None,
        "worksheet": ws.title,
        "interpolation_mode": "time_interpolated_100ms",
        "conf_threshold": float(conf_threshold),
        "grid_timestamps": len(slots),
        "filtered_below_conf_samples": int(filtered_out_count),
        "total_output_rows": len(rows),
        "empty_timestamps": empty_timestamps,
        "multi_target_timestamps": multi_target_timestamps,
        "unique_confirmed_tracks": len(unique_uuids),
    }