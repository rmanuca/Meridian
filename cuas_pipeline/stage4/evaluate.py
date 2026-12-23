from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import datetime
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
import openpyxl
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from stage1.geo import LocalNEUFrame, ecef_to_neu_matrix, lla_to_ecef
from stage1.ingest import compute_scenario_origin, iter_csv_sources, load_ground_truth
from stage1.models import GroundTruthTrack
from stage3.attributes import (
    FREQ_BAND_ENUM,
    PROTOCOL_ENUM,
    SERIAL_NUMBER_ENUM,
    UAV_MODEL_ENUM,
)

DEFAULT_PLATFORM_CLASS_MAP: Dict[str, str] = {
    "heidrun": "Fixed Wing UAS",
    "vector": "Fixed Wing UAS",
    "skyranger": "Rotary Wing UAS",
    "dji3": "Rotary Wing UAS",
    "mavic 3": "Rotary Wing UAS",
    "dji mavic 3": "Rotary Wing UAS",
    "mavic 3 enterprise": "Rotary Wing UAS",
    "dji mavic 3 enterprise": "Rotary Wing UAS",
    "mtrc 300r": "Rotary Wing UAS",
    "matrice 300": "Rotary Wing UAS",
    "autel": "Rotary Wing UAS",
    "autel drone": "Rotary Wing UAS",
    "parrot anafi": "Rotary Wing UAS",
    "anafi": "Rotary Wing UAS",
    "fpv": "Rotary Wing UAS",
    "fpv chimera": "Rotary Wing UAS",
}

DEFAULT_PLATFORM_MODEL_MAP: Dict[str, str] = {
    "heidrun": "Unknown",
    "vector": "Unknown",
    "skyranger": "Unknown",
    "dji3": "DJI Mavic 3",
    "mavic 3": "DJI Mavic 3",
    "dji mavic 3": "DJI Mavic 3",
    "mavic 3 enterprise": "DJI Mavic 3 Enterprise",
    "dji mavic 3 enterprise": "DJI Mavic 3 Enterprise",
    "mtrc 300r": "MTRC 300R",
    "matrice 300": "MTRC 300R",
    "autel": "Autel Drone",
    "autel drone": "Autel Drone",
    "parrot anafi": "Parrot Anafi",
    "anafi": "Parrot Anafi",
    "fpv": "FPV",
    "fpv chimera": "FPV Chimera",
}


def _norm_platform_key(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", name.strip().lower())


def _resolve_platform_value(drone_name: str, mapping: Dict[str, str]) -> Optional[str]:
    norm = _norm_platform_key(drone_name)
    if norm in mapping:
        return mapping[norm]
    for k, v in sorted(mapping.items(), key=lambda kv: len(kv[0]), reverse=True):
        if k in norm:
            return v
    return None


def _try_float(val: Any) -> float:
    """Parse numeric cell to float, returning np.nan for None/'Unknown'/'Not Applicable'."""
    if val is None or isinstance(val, bool):
        return float("nan")
    try:
        out = float(val)
        return out if np.isfinite(out) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _is_abstain(val: str) -> bool:
    return val.strip().lower() in ("unknown", "not applicable")


@dataclass(frozen=True)
class EvalTrackSample:
    track_id: str
    lat_deg: float
    lon_deg: float
    alt_m: float
    pos_neu: np.ndarray          # [n, e, u] in scenario-origin NEU
    pos_ecef: np.ndarray         # [X, Y, Z] ECEF
    cov_target_neu: np.ndarray   # 3x3 reported NEU covariance matrix (m^2; may contain NaN if Unknown)
    classification: str
    classification_confidence: float  # np.nan if Unknown / Not Applicable
    identity: str
    uav_model: str
    protocol: str
    serial_number: str
    signal_frequency_band: str


@dataclass
class SubmissionLoadDiagnostics:
    malformed_timestamp_rows: int = 0
    unpositioned_track_rows: int = 0
    unpositioned_by_ts: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    duplicate_track_id_rows: int = 0
    mixed_empty_and_track_timestamps: int = 0


class _GTInterpolator:
    """Fast interpolator for a single Dronetag ground-truth track with telemetry-gap awareness."""

    def __init__(self, track: GroundTruthTrack, max_gap_ns: int = 2_000_000_000) -> None:
        self.drone_name = track.drone_name
        self.team = track.team.upper()
        self.expected_identity = "Friendly" if self.team == "BLUE" else "Hostile"
        self.gt_key = f"{self.team}_{self.drone_name}"
        self.max_gap_ns = max_gap_ns

        df = track.df
        ts_raw = df["timestamp_ns"].to_numpy(dtype=np.int64)
        neu_raw = df[["n_m", "e_m", "u_m"]].to_numpy(dtype=np.float64)
        lat_raw = pd.to_numeric(df["latitude"], errors="coerce").to_numpy(dtype=np.float64)
        lon_raw = pd.to_numeric(df["longitude"], errors="coerce").to_numpy(dtype=np.float64)
        alt_raw = pd.to_numeric(df["geo_altitude_m"], errors="coerce").to_numpy(dtype=np.float64)
        ecef_raw = lla_to_ecef(lat_raw, lon_raw, alt_raw)

        if ts_raw.size > 1:
            order = np.argsort(ts_raw, kind="mergesort")
            ts_s = ts_raw[order]
            neu_s = neu_raw[order]
            ecef_s = ecef_raw[order]
            keep = np.concatenate([np.diff(ts_s) > 0, np.array([True], dtype=bool)])
            self.ts_ns = ts_s[keep]
            self.pos_neu = neu_s[keep]
            self.pos_ecef = ecef_s[keep]
        else:
            self.ts_ns = ts_raw
            self.pos_neu = neu_raw
            self.pos_ecef = ecef_raw

    def _bracket(self, ts_ns: int) -> Optional[Tuple[int, int, int]]:
        if self.ts_ns.size < 2 or ts_ns < self.ts_ns[0] or ts_ns > self.ts_ns[-1]:
            return None
        idx = int(np.searchsorted(self.ts_ns, ts_ns, side="right"))
        i1 = min(max(idx, 1), self.ts_ns.size - 1)
        i0 = i1 - 1
        dt = int(self.ts_ns[i1] - self.ts_ns[i0])
        if dt <= 0:
            return None
        return i0, i1, dt

    def at(self, ts_ns: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Return (pos_neu [3], pos_ecef [3]) at ts_ns, or None if inactive or inside a GNSS gap."""
        brk = self._bracket(ts_ns)
        if brk is None:
            return None
        i0, i1, dt = brk
        if dt > self.max_gap_ns:
            return None
        alpha = (ts_ns - self.ts_ns[i0]) / float(dt)
        neu = (1.0 - alpha) * self.pos_neu[i0] + alpha * self.pos_neu[i1]
        ecef = (1.0 - alpha) * self.pos_ecef[i0] + alpha * self.pos_ecef[i1]
        if not (np.all(np.isfinite(neu)) and np.all(np.isfinite(ecef))):
            return None
        return neu, ecef

    def gap_corridor_neu(self, ts_ns: int) -> Optional[Tuple[np.ndarray, float]]:
        """
        If `ts_ns` falls inside an internal Dronetag GNSS dropout (`dt > max_gap_ns`),
        return `(linear_interp_neu, max_deviation_bound_m)` so continuous fused tracks
        coasting across the logger dropout are not penalized as false positives.
        """
        brk = self._bracket(ts_ns)
        if brk is None:
            return None
        i0, i1, dt = brk
        if dt <= self.max_gap_ns:
            return None
        alpha = (ts_ns - self.ts_ns[i0]) / float(dt)
        neu = (1.0 - alpha) * self.pos_neu[i0] + alpha * self.pos_neu[i1]
        if not np.all(np.isfinite(neu)):
            return None
        dist_from_edge_s = min(ts_ns - self.ts_ns[i0], self.ts_ns[i1] - ts_ns) * 1e-9
        corridor_m = 50.0 + 25.0 * dist_from_edge_s
        return neu, corridor_m


def _parse_submission_timestamp_ns(ts_cell: Any, unix_cell: Any) -> Optional[int]:
    if isinstance(ts_cell, datetime.datetime):
        dt = pd.Timestamp(ts_cell)
        dt = dt.tz_localize("UTC") if dt.tzinfo is None else dt.tz_convert("UTC")
        ns = int(dt.as_unit("ns").value) if hasattr(dt, "as_unit") else int(dt.value)
        u_ms = _try_float(unix_cell)
        if np.isfinite(u_ms):
            u_ns = int(round(u_ms * 1e6))
            if abs(ns - u_ns) <= 2_000_000:
                return u_ns
        return ns

    if ts_cell is not None and str(ts_cell).strip():
        ts_val = pd.to_datetime(str(ts_cell).strip(), utc=True, errors="coerce")
        if pd.notna(ts_val):
            return int(ts_val.as_unit("ns").value) if hasattr(ts_val, "as_unit") else int(ts_val.value)

    u_ms = _try_float(unix_cell)
    if np.isfinite(u_ms) and u_ms > 0.0:
        return int(round(u_ms * 1e6))
    return None


def _select_eval_worksheet(wb: openpyxl.Workbook) -> Any:
    candidates = [wb.active] + [ws for ws in wb.worksheets if ws is not wb.active]
    for ws in candidates:
        if ws is None:
            continue
        header = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), None)
        if header and len(header) >= 2 and header[0] is not None:
            h0 = re.sub(r"\s+", "", str(header[0])).lower()
            if h0 == "timestamp":
                return ws
    return wb.active


def _load_submission_xlsx_with_diagnostics(
    xlsx_path: str | Path,
    frame: LocalNEUFrame,
) -> Tuple[List[int], Dict[int, List[EvalTrackSample]], SubmissionLoadDiagnostics]:
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = _select_eval_worksheet(wb)
    diag = SubmissionLoadDiagnostics()

    rows_iter = ws.iter_rows(values_only=True)
    header = next(rows_iter, None)
    if not header or header[0] is None or re.sub(r"\s+", "", str(header[0])).lower() != "timestamp":
        wb.close()
        raise ValueError(f"Unexpected submission header in {xlsx_path}: {header}")

    by_ts: Dict[int, List[EvalTrackSample]] = {}
    empty_seen_ts: Set[int] = set()
    track_seen_ts: Set[int] = set()
    uuids_by_ts: Dict[int, Set[str]] = defaultdict(set)
    mixed_flagged_ts: Set[int] = set()

    for row in rows_iter:
        if not row or (row[0] is None and (len(row) < 2 or row[1] is None)):
            continue
        unix_cell = row[1] if len(row) > 1 else None
        ts_ns = _parse_submission_timestamp_ns(row[0], unix_cell)
        if ts_ns is None:
            diag.malformed_timestamp_rows += 1
            continue

        if ts_ns not in by_ts:
            by_ts[ts_ns] = []

        tail = row[2:19] if len(row) > 2 else ()
        if not tail or all(v is None or (isinstance(v, str) and not v.strip()) for v in tail):
            empty_seen_ts.add(ts_ns)
            if ts_ns in track_seen_ts and ts_ns not in mixed_flagged_ts:
                diag.mixed_empty_and_track_timestamps += 1
                mixed_flagged_ts.add(ts_ns)
            continue

        track_seen_ts.add(ts_ns)
        if ts_ns in empty_seen_ts and ts_ns not in mixed_flagged_ts:
            diag.mixed_empty_and_track_timestamps += 1
            mixed_flagged_ts.add(ts_ns)

        lat = _try_float(row[2]) if len(row) > 2 else float("nan")
        lon = _try_float(row[3]) if len(row) > 3 else float("nan")
        alt = _try_float(row[4]) if len(row) > 4 else float("nan")
        if not (
            np.isfinite(lat)
            and np.isfinite(lon)
            and np.isfinite(alt)
            and (-90.0 <= lat <= 90.0)
            and (-180.0 <= lon <= 180.0)
        ):
            diag.unpositioned_track_rows += 1
            diag.unpositioned_by_ts[ts_ns] += 1
            continue

        cov_cells = [row[idx] if len(row) > idx else None for idx in range(5, 11)]
        c_nn, c_ne, c_nu, c_ee, c_eu, c_uu = [_try_float(v) for v in cov_cells]
        c = np.array(
            [
                [c_nn, c_ne, c_nu],
                [c_ne, c_ee, c_eu],
                [c_nu, c_eu, c_uu],
            ],
            dtype=np.float64,
        )

        raw_tid = str(row[11]).strip() if (len(row) > 11 and row[11] is not None) else "Unknown"
        if raw_tid in uuids_by_ts[ts_ns]:
            diag.duplicate_track_id_rows += 1
        uuids_by_ts[ts_ns].add(raw_tid)

        pos_neu = frame.lla_to_neu(lat, lon, alt)
        pos_ecef = lla_to_ecef(lat, lon, alt)

        by_ts[ts_ns].append(
            EvalTrackSample(
                track_id=raw_tid,
                lat_deg=lat,
                lon_deg=lon,
                alt_m=alt,
                pos_neu=pos_neu,
                pos_ecef=pos_ecef,
                cov_target_neu=c,
                classification=str(row[12]).strip() if len(row) > 12 and row[12] is not None else "Unknown",
                classification_confidence=_try_float(row[13]) if len(row) > 13 else float("nan"),
                identity=str(row[14]).strip() if len(row) > 14 and row[14] is not None else "Unknown",
                uav_model=str(row[15]).strip() if len(row) > 15 and row[15] is not None else "Unknown",
                protocol=str(row[16]).strip() if len(row) > 16 and row[16] is not None else "Unknown",
                serial_number=str(row[17]).strip() if len(row) > 17 and row[17] is not None else "Unknown",
                signal_frequency_band=str(row[18]).strip() if len(row) > 18 and row[18] is not None else "Unknown",
            )
        )

    wb.close()
    grid_ts = sorted(by_ts.keys())
    return grid_ts, by_ts, diag


def load_submission_xlsx(
    xlsx_path: str | Path,
    frame: LocalNEUFrame,
) -> Tuple[List[int], Dict[int, List[EvalTrackSample]]]:
    """
    Parse a 19-column submission .xlsx file into:
      - sorted unique grid timestamps (timestamp_ns)
      - dict mapping timestamp_ns -> list of EvalTrackSample (empty list for Rule II empty rows)
    """
    grid_ts, by_ts, _ = _load_submission_xlsx_with_diagnostics(xlsx_path, frame)
    return grid_ts, by_ts


def _build_authoritative_eval_grid(
    sub_grid_ts: List[int],
    gt_tracks: Sequence[GroundTruthTrack],
    step_ns: int = 100_000_000,
) -> Tuple[List[int], int]:
    """
    Construct the authoritative 100 ms evaluation grid spanning [gt_start, gt_end]
    so missing rows in a submission cannot bypass missed-detection / GOSPA scoring.
    Aligns phase offset to the submission's 100 ms grid if consistent.
    """
    non_empty = [tr for tr in gt_tracks if not tr.df.empty]
    if not non_empty:
        return sub_grid_ts, 0

    starts: List[int] = []
    ends: List[int] = []
    for tr in non_empty:
        raw_s = getattr(tr, "raw_start_ts_ns", None)
        raw_e = getattr(tr, "raw_end_ts_ns", None)
        starts.append(int(raw_s) if raw_s is not None else int(tr.df["timestamp_ns"].iloc[0]))
        ends.append(int(raw_e) if raw_e is not None else int(tr.df["timestamp_ns"].iloc[-1]))

    gt_start = min(starts)
    gt_end = max(ends)

    # Determine grid phase modulo 100 ms (0 for standard UTC 100 ms ticks, or template phase if offset)
    phase = 0
    if sub_grid_ts:
        phases = [t % step_ns for t in sub_grid_ts[:25]]
        med_phase = int(round(float(np.median(phases))))
        if all(abs((t % step_ns) - med_phase) <= 1_000_000 for t in sub_grid_ts[:25]):
            phase = med_phase

    # First tick with (t % step_ns == phase) and t >= gt_start
    rem = (gt_start - phase) % step_ns
    t0 = gt_start if rem == 0 else (gt_start + (step_ns - rem))
    expected_set: Set[int] = set()
    t = t0
    while t <= gt_end:
        expected_set.add(t)
        t += step_ns

    sub_set = set(sub_grid_ts)
    # Snap expected ticks within +-1 ms of an existing submission tick to tolerate sub-ms template rounding
    aligned_expected: Set[int] = set()
    sub_arr = np.asarray(sub_grid_ts, dtype=np.int64)
    for exp_t in expected_set:
        if sub_arr.size > 0:
            idx = int(np.searchsorted(sub_arr, exp_t))
            best_t = exp_t
            best_diff = 1_000_001
            for cand_i in (idx - 1, idx):
                if 0 <= cand_i < sub_arr.size:
                    diff = abs(int(sub_arr[cand_i]) - exp_t)
                    if diff <= 1_000_000 and diff < best_diff:
                        best_diff = diff
                        best_t = int(sub_arr[cand_i])
            aligned_expected.add(best_t)
        else:
            aligned_expected.add(exp_t)

    missing_count = len(aligned_expected - sub_set)
    merged = sorted(aligned_expected | sub_set)
    return merged, missing_count


def compute_gospa_frame(
    gt_positions: np.ndarray,
    est_positions: np.ndarray,
    cutoff_c: float = 50.0,
    order_p: float = 2.0,
) -> Tuple[float, float, float, float, List[Tuple[int, int, float]]]:
    """Exact GOSPA (alpha = 2) for one timestamp."""
    n_gt = gt_positions.shape[0]
    n_est = est_positions.shape[0]
    cp = cutoff_c ** order_p

    if n_gt == 0 and n_est == 0:
        return 0.0, 0.0, 0.0, 0.0, []
    if n_gt == 0:
        false_cost = 0.5 * cp * n_est
        return float(false_cost ** (1.0 / order_p)), 0.0, 0.0, float(false_cost ** (1.0 / order_p)), []
    if n_est == 0:
        miss_cost = 0.5 * cp * n_gt
        return float(miss_cost ** (1.0 / order_p)), 0.0, float(miss_cost ** (1.0 / order_p)), 0.0, []

    diff = gt_positions[:, None, :] - est_positions[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1)
    cost_mat = np.minimum(dist_mat ** order_p, cp)

    row_ind, col_ind = linear_sum_assignment(cost_mat)

    loc_cost = 0.0
    matched: List[Tuple[int, int, float]] = []
    for r, c in zip(row_ind, col_ind):
        d = float(dist_mat[r, c])
        if d < cutoff_c:
            loc_cost += d ** order_p
            matched.append((int(r), int(c), d))

    n_matched = len(matched)
    n_missed = n_gt - n_matched
    n_false = n_est - n_matched

    miss_cost = 0.5 * cp * n_missed
    false_cost = 0.5 * cp * n_false
    total_cost = loc_cost + miss_cost + false_cost

    inv_p = 1.0 / order_p
    return (
        float(total_cost ** inv_p),
        float(loc_cost ** inv_p),
        float(miss_cost ** inv_p),
        float(false_cost ** inv_p),
        matched,
    )


def _match_clear_mot_frame(
    gt_keys: List[str],
    gt_positions: np.ndarray,
    est_samples: List[EvalTrackSample],
    carryover_gt_to_uuid: Dict[str, str],
    gate_m: float,
) -> List[Tuple[int, int, float]]:
    """
    Standard CLEAR MOT frame association with persistent ID carryover + Hungarian matching.
    Enforces 1-to-1 track_id uniqueness so duplicate track_id rows at the same timestamp
    cannot match multiple ground-truth targets simultaneously.
    """
    n_gt = len(gt_keys)
    n_est = len(est_samples)
    if n_gt == 0 or n_est == 0:
        return []

    est_pos = np.vstack([s.pos_neu for s in est_samples])
    uuid_to_indices: Dict[str, List[int]] = defaultdict(list)
    for j, s in enumerate(est_samples):
        uuid_to_indices[s.track_id].append(j)

    matched: List[Tuple[int, int, float]] = []
    used_gt: Set[int] = set()
    used_est: Set[int] = set()
    used_uuids: Set[str] = set()

    # Step 1: Carry over previous correspondence M_{t-1} when still within gate_m
    for i, gkey in enumerate(gt_keys):
        prev_uid = carryover_gt_to_uuid.get(gkey)
        if prev_uid is None or prev_uid in used_uuids or prev_uid not in uuid_to_indices:
            continue
        cand_js = [j for j in uuid_to_indices[prev_uid] if j not in used_est]
        if not cand_js:
            continue
        best_j = min(cand_js, key=lambda j: float(np.linalg.norm(gt_positions[i] - est_pos[j])))
        d = float(np.linalg.norm(gt_positions[i] - est_pos[best_j]))
        if d <= gate_m:
            matched.append((i, best_j, d))
            used_gt.add(i)
            used_est.add(best_j)
            used_uuids.add(prev_uid)

    # Step 2: Hungarian matching on remaining GT targets and remaining non-duplicate track_ids
    rem_gt = [i for i in range(n_gt) if i not in used_gt]
    rem_est = [j for j in range(n_est) if j not in used_est and est_samples[j].track_id not in used_uuids]
    if rem_gt and rem_est:
        diff = gt_positions[rem_gt, None, :] - est_pos[None, rem_est, :]
        dist_sub = np.linalg.norm(diff, axis=-1)
        cost_sub = np.where(dist_sub <= gate_m, dist_sub, 1e6)
        r_ind, c_ind = linear_sum_assignment(cost_sub)
        for r, c in zip(r_ind, c_ind):
            d = float(dist_sub[r, c])
            est_idx = rem_est[c]
            uid = est_samples[est_idx].track_id
            if d <= gate_m and uid not in used_uuids:
                matched.append((rem_gt[r], est_idx, d))
                used_uuids.add(uid)

    return matched


def compute_target_neu_nees(
    est: EvalTrackSample,
    gt_ecef: np.ndarray,
) -> Tuple[np.ndarray, Optional[float], Optional[float], Optional[float]]:
    """
    Compute estimation error in the target-centered NEU frame (Section 1.2.2)
    and evaluate 3D NEES, 2D horizontal NEES, and 1D vertical NEES.
    """
    r_ecef_to_neu = ecef_to_neu_matrix(np.deg2rad(est.lat_deg), np.deg2rad(est.lon_deg))
    err_neu = r_ecef_to_neu @ (est.pos_ecef - gt_ecef)

    c = 0.5 * (est.cov_target_neu + est.cov_target_neu.T)
    nees_3d: Optional[float] = None
    nees_2d: Optional[float] = None
    nees_up: Optional[float] = None

    if np.all(np.isfinite(c)):
        try:
            if float(np.min(np.linalg.eigvalsh(c))) > 1e-12:
                nees_3d = float(err_neu @ np.linalg.solve(c, err_neu))
        except np.linalg.LinAlgError:
            nees_3d = None

    c_2d = c[:2, :2]
    if np.all(np.isfinite(c_2d)):
        try:
            if float(np.min(np.linalg.eigvalsh(c_2d))) > 1e-12:
                nees_2d = float(err_neu[:2] @ np.linalg.solve(c_2d, err_neu[:2]))
        except np.linalg.LinAlgError:
            nees_2d = None

    if np.isfinite(c[2, 2]) and c[2, 2] > 1e-12:
        nees_up = float((err_neu[2] ** 2) / c[2, 2])

    return err_neu, nees_3d, nees_2d, nees_up


def _macro_f1(y_true: List[str], y_pred: List[str], labels: Sequence[str]) -> Dict[str, Any]:
    per_class: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    abstain_count = sum(1 for p in y_pred if _is_abstain(p))
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)

    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        support = tp + fn
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1s.append(f1)

    n = len(y_true)
    answered = n - abstain_count
    acc_answered = (
        sum(1 for t, p in zip(y_true, y_pred) if t == p and not _is_abstain(p)) / answered
        if answered > 0
        else 0.0
    )
    return {
        "samples": n,
        "overall_accuracy": round(correct / n, 4) if n > 0 else 0.0,
        "answered_accuracy": round(acc_answered, 4),
        "abstain_rate": round(abstain_count / n, 4) if n > 0 else 0.0,
        "macro_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
        "per_class": per_class,
    }


def _metadata_field_summary(
    values: List[str],
    allowed_enum: Sequence[str],
    ground_truth_pairs: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    n = len(values)
    allowed_low = {s.strip().lower() for s in allowed_enum}
    abstain = sum(1 for v in values if _is_abstain(v))
    populated = n - abstain
    valid_enum = sum(1 for v in values if v.strip().lower() in allowed_low)
    counts: Dict[str, int] = defaultdict(int)
    for v in values:
        if not _is_abstain(v):
            counts[v] += 1
    top_vals = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:10])

    summary: Dict[str, Any] = {
        "matched_samples": n,
        "populated_rate": round(populated / n, 4) if n > 0 else 0.0,
        "abstain_rate": round(abstain / n, 4) if n > 0 else 0.0,
        "valid_enum_rate": round(valid_enum / n, 4) if n > 0 else 0.0,
        "top_predicted_values": top_vals,
    }
    if ground_truth_pairs:
        yt = [t for t, _ in ground_truth_pairs]
        yp = [p for _, p in ground_truth_pairs]
        pos_labels = [lbl for lbl in allowed_enum if not _is_abstain(lbl)]
        summary["f1_evaluation"] = _macro_f1(yt, yp, labels=pos_labels)
    return summary


def evaluate_submission(
    submission_xlsx: str | Path,
    gt_tracks: List[GroundTruthTrack],
    frame: LocalNEUFrame,
    gospa_c: float = 50.0,
    gospa_p: float = 2.0,
    mot_gate_m: float = 50.0,
    platform_class_map: Optional[Dict[str, str]] = None,
    platform_metadata_map: Optional[Dict[str, Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Evaluate a submission .xlsx file against Dronetag ground-truth tracks."""
    sub_grid_ts, est_by_ts, load_diag = _load_submission_xlsx_with_diagnostics(submission_xlsx, frame)
    grid_ts, missing_grid_slots = _build_authoritative_eval_grid(sub_grid_ts, gt_tracks)

    gt_interps = [_GTInterpolator(tr) for tr in gt_tracks if not tr.df.empty]
    cls_map = {_norm_platform_key(k): v for k, v in (platform_class_map or DEFAULT_PLATFORM_CLASS_MAP).items()}
    model_map = dict(DEFAULT_PLATFORM_MODEL_MAP)
    meta_overrides: Dict[str, Dict[str, str]] = {}
    if platform_metadata_map:
        for dname, fields_dict in platform_metadata_map.items():
            nk = _norm_platform_key(dname)
            meta_overrides[nk] = dict(fields_dict)
            if "uav_model" in fields_dict:
                model_map[nk] = fields_dict["uav_model"]

    gospa_vals, gospa_loc_vals, gospa_miss_vals, gospa_false_vals = [], [], [], []
    gospa_p_vals: List[float] = []

    total_gt = 0
    total_est = 0
    total_tp = 0
    total_fn = 0
    total_fp = 0
    total_idsw = 0
    total_frag = 0
    gap_exempted_count = 0
    motp_dists: List[float] = []

    # Persistent CLEAR MOT hypothesis map M_{t-1} (retains GT->UUID correspondence across brief missed frames
    # unless that UUID is reassigned to a different GT target, preventing spurious post-miss ID switches)
    carryover_gt_to_uuid: Dict[str, str] = {}
    last_seen_gt_to_uuid: Dict[str, str] = {}
    prev_active_gt_matched: Dict[str, bool] = {}

    per_gt_frames: Dict[str, int] = defaultdict(int)
    per_gt_matched: Dict[str, int] = defaultdict(int)
    per_gt_idsw: Dict[str, int] = defaultdict(int)
    per_gt_uuids: Dict[str, Set[str]] = defaultdict(set)
    per_gt_errs: Dict[str, List[np.ndarray]] = defaultdict(list)

    nees_3d_all: List[float] = []
    nees_2d_all: List[float] = []
    nees_up_all: List[float] = []
    nees_3d_1hz: List[float] = []
    non_spd_cov_count = 0
    unknown_cov_count = 0

    id_true: List[str] = []
    id_pred: List[str] = []
    cls_true: List[str] = []
    cls_pred: List[str] = []
    cls_conf_correct: List[float] = []
    cls_conf_wrong: List[float] = []

    model_vals: List[str] = []
    protocol_vals: List[str] = []
    serial_vals: List[str] = []
    freq_vals: List[str] = []
    model_gt_pairs: List[Tuple[str, str]] = []
    protocol_gt_pairs: List[Tuple[str, str]] = []
    serial_gt_pairs: List[Tuple[str, str]] = []
    freq_gt_pairs: List[Tuple[str, str]] = []

    for slot_idx, ts_ns in enumerate(grid_ts):
        active_gt_keys: List[str] = []
        active_gt_meta: List[_GTInterpolator] = []
        active_gt_neu: List[np.ndarray] = []
        active_gt_ecef: List[np.ndarray] = []
        gap_gts: List[Tuple[_GTInterpolator, np.ndarray, float]] = []

        for g in gt_interps:
            res = g.at(ts_ns)
            if res is not None:
                neu, ecef = res
                active_gt_keys.append(g.gt_key)
                active_gt_meta.append(g)
                active_gt_neu.append(neu)
                active_gt_ecef.append(ecef)
                per_gt_frames[g.gt_key] += 1
            else:
                gap_info = g.gap_corridor_neu(ts_ns)
                if gap_info is not None:
                    gap_gts.append((g, gap_info[0], gap_info[1]))

        raw_est_samples = est_by_ts.get(ts_ns, [])
        n_gt = len(active_gt_keys)
        gt_mat = np.vstack(active_gt_neu) if n_gt > 0 else np.empty((0, 3), dtype=np.float64)

        matches = _match_clear_mot_frame(
            active_gt_keys,
            gt_mat,
            raw_est_samples,
            carryover_gt_to_uuid,
            gate_m=mot_gate_m,
        )
        matched_est_indices = {ej for _, ej, _ in matches}

        # Filter out unmatched estimates that legitimately track a UAV inside a Dronetag telemetry gap
        exempt_est_indices: Set[int] = set()
        if gap_gts and len(matched_est_indices) < len(raw_est_samples):
            used_gap_keys: Set[str] = set()
            for ej, s in enumerate(raw_est_samples):
                if ej in matched_est_indices:
                    continue
                for g_gap, g_neu, g_rad in gap_gts:
                    if g_gap.gt_key in used_gap_keys:
                        continue
                    same_uuid = last_seen_gt_to_uuid.get(g_gap.gt_key) == s.track_id
                    dist_gap = float(np.linalg.norm(s.pos_neu - g_neu))
                    if same_uuid or dist_gap <= g_rad:
                        exempt_est_indices.add(ej)
                        used_gap_keys.add(g_gap.gt_key)
                        gap_exempted_count += 1
                        break

        eval_est_samples = [s for ej, s in enumerate(raw_est_samples) if ej not in exempt_est_indices]
        unpos_fp = int(load_diag.unpositioned_by_ts.get(ts_ns, 0))
        n_est_eff = len(eval_est_samples) + unpos_fp

        est_mat_gospa = (
            np.vstack([s.pos_neu for s in eval_est_samples])
            if eval_est_samples
            else np.empty((0, 3), dtype=np.float64)
        )
        if unpos_fp > 0:
            # Unpositioned populated rows incur false-track cardinality penalty in GOSPA
            far_pts = np.full((unpos_fp, 3), 1e9, dtype=np.float64)
            est_mat_gospa = np.vstack([est_mat_gospa, far_pts]) if est_mat_gospa.size else far_pts

        g_tot, g_loc, g_miss, g_false, _ = compute_gospa_frame(
            gt_mat, est_mat_gospa, cutoff_c=gospa_c, order_p=gospa_p
        )
        gospa_vals.append(g_tot)
        gospa_p_vals.append(g_tot ** gospa_p)
        gospa_loc_vals.append(g_loc)
        gospa_miss_vals.append(g_miss)
        gospa_false_vals.append(g_false)

        n_tp = len(matches)
        total_gt += n_gt
        total_est += n_est_eff
        total_tp += n_tp
        total_fn += (n_gt - n_tp)
        total_fp += (n_est_eff - n_tp)

        matched_gt_set: Set[str] = set()
        newly_claimed_uuids: Dict[str, str] = {}

        for gi, ej, dist_m in matches:
            gkey = active_gt_keys[gi]
            gmeta = active_gt_meta[gi]
            est = raw_est_samples[ej]
            matched_gt_set.add(gkey)
            newly_claimed_uuids[est.track_id] = gkey

            motp_dists.append(dist_m)
            per_gt_matched[gkey] += 1
            per_gt_uuids[gkey].add(est.track_id)

            if gkey in last_seen_gt_to_uuid:
                if last_seen_gt_to_uuid[gkey] != est.track_id:
                    total_idsw += 1
                    per_gt_idsw[gkey] += 1
                if not prev_active_gt_matched.get(gkey, True):
                    total_frag += 1
            last_seen_gt_to_uuid[gkey] = est.track_id
            carryover_gt_to_uuid[gkey] = est.track_id

            err_neu, n3, n2, n1 = compute_target_neu_nees(est, active_gt_ecef[gi])
            per_gt_errs[gkey].append(err_neu)
            if not np.all(np.isfinite(est.cov_target_neu)):
                unknown_cov_count += 1
            elif n3 is None:
                non_spd_cov_count += 1

            if n3 is not None:
                nees_3d_all.append(n3)
                if slot_idx % 10 == 0:
                    nees_3d_1hz.append(n3)
            if n2 is not None:
                nees_2d_all.append(n2)
            if n1 is not None:
                nees_up_all.append(n1)

            id_true.append(gmeta.expected_identity)
            id_pred.append(est.identity)

            exp_cls = _resolve_platform_value(gmeta.drone_name, cls_map)
            if exp_cls is not None:
                cls_true.append(exp_cls)
                cls_pred.append(est.classification)
                if np.isfinite(est.classification_confidence):
                    if est.classification == exp_cls:
                        cls_conf_correct.append(est.classification_confidence)
                    elif not _is_abstain(est.classification):
                        cls_conf_wrong.append(est.classification_confidence)

            model_vals.append(est.uav_model)
            protocol_vals.append(est.protocol)
            serial_vals.append(est.serial_number)
            freq_vals.append(est.signal_frequency_band)

            exp_model = _resolve_platform_value(gmeta.drone_name, model_map)
            if exp_model is not None and not _is_abstain(exp_model):
                model_gt_pairs.append((exp_model, est.uav_model))

            ov = meta_overrides.get(_norm_platform_key(gmeta.drone_name), {})
            if "protocol" in ov:
                protocol_gt_pairs.append((ov["protocol"], est.protocol))
            if "serial_number" in ov:
                serial_gt_pairs.append((ov["serial_number"], est.serial_number))
            if "signal_frequency_band" in ov:
                freq_gt_pairs.append((ov["signal_frequency_band"], est.signal_frequency_band))

        # Evict carryover mapping if another GT target claimed that track_id on this frame
        for g_other, uid_other in list(carryover_gt_to_uuid.items()):
            owner = newly_claimed_uuids.get(uid_other)
            if owner is not None and owner != g_other:
                del carryover_gt_to_uuid[g_other]

        for gkey in active_gt_keys:
            prev_active_gt_matched[gkey] = gkey in matched_gt_set

    mota = 1.0 - (total_fn + total_fp + total_idsw) / total_gt if total_gt > 0 else 0.0
    motp = float(np.mean(motp_dists)) if motp_dists else float("nan")
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / total_gt if total_gt > 0 else 0.0

    def _nees_block(vals: List[float], dof: int) -> Dict[str, Any]:
        if not vals:
            return {"count": 0}
        arr = np.asarray(vals, dtype=np.float64)
        n = arr.size
        c95 = float(chi2.ppf(0.95, df=dof))
        c99 = float(chi2.ppf(0.99, df=dof))
        ci_lo = float(chi2.ppf(0.025, df=n * dof) / n)
        ci_hi = float(chi2.ppf(0.975, df=n * dof) / n)
        mean_val = float(np.mean(arr))
        if mean_val > ci_hi:
            diag = "overconfident (covariances too small)"
        elif mean_val < ci_lo:
            diag = "underconfident (covariances too large)"
        else:
            diag = "well-calibrated"
        return {
            "count": int(n),
            "ideal_mean": float(dof),
            "mean_nees": round(mean_val, 4),
            "median_nees": round(float(np.median(arr)), 4),
            "p95_nees": round(float(np.percentile(arr, 95)), 4),
            "within_95pct_ellipsoid": round(float(np.mean(arr <= c95)), 4),
            "within_99pct_ellipsoid": round(float(np.mean(arr <= c99)), 4),
            "anees_95pct_bounds": [round(ci_lo, 4), round(ci_hi, 4)],
            "diagnosis": diag,
        }

    per_track_report: Dict[str, Any] = {}
    mt_count = pt_count = ml_count = 0
    all_errs: List[np.ndarray] = []

    for g in gt_interps:
        gkey = g.gt_key
        n_fr = per_gt_frames[gkey]
        n_m = per_gt_matched[gkey]
        cov_ratio = n_m / n_fr if n_fr > 0 else 0.0
        if cov_ratio >= 0.80:
            mt_count += 1
        elif cov_ratio >= 0.20:
            pt_count += 1
        else:
            ml_count += 1

        errs = np.vstack(per_gt_errs[gkey]) if per_gt_errs[gkey] else np.empty((0, 3))
        if errs.size:
            all_errs.append(errs)
            rmse_3d = float(np.sqrt(np.mean(np.sum(errs ** 2, axis=1))))
            rmse_h = float(np.sqrt(np.mean(errs[:, 0] ** 2 + errs[:, 1] ** 2)))
            rmse_u = float(np.sqrt(np.mean(errs[:, 2] ** 2)))
            bias_u = float(np.mean(errs[:, 2]))
        else:
            rmse_3d = rmse_h = rmse_u = bias_u = float("nan")

        per_track_report[gkey] = {
            "gt_frames": n_fr,
            "matched_frames": n_m,
            "coverage_ratio": round(cov_ratio, 4),
            "distinct_track_uuids": len(per_gt_uuids[gkey]),
            "id_switches": per_gt_idsw[gkey],
            "rmse_3d_m": round(rmse_3d, 3) if np.isfinite(rmse_3d) else None,
            "rmse_horiz_m": round(rmse_h, 3) if np.isfinite(rmse_h) else None,
            "rmse_alt_m": round(rmse_u, 3) if np.isfinite(rmse_u) else None,
            "mean_alt_bias_m": round(bias_u, 3) if np.isfinite(bias_u) else None,
        }

    overall_errs = np.vstack(all_errs) if all_errs else np.empty((0, 3))
    loc_summary = {}
    if overall_errs.size:
        loc_summary = {
            "rmse_3d_m": round(float(np.sqrt(np.mean(np.sum(overall_errs ** 2, axis=1)))), 3),
            "rmse_horiz_m": round(float(np.sqrt(np.mean(overall_errs[:, 0] ** 2 + overall_errs[:, 1] ** 2))), 3),
            "rmse_alt_m": round(float(np.sqrt(np.mean(overall_errs[:, 2] ** 2))), 3),
            "median_3d_err_m": round(float(np.median(np.linalg.norm(overall_errs, axis=1))), 3),
            "p95_3d_err_m": round(float(np.percentile(np.linalg.norm(overall_errs, axis=1), 95)), 3),
        }

    rms_gospa = float(np.mean(gospa_p_vals) ** (1.0 / gospa_p)) if gospa_p_vals else None

    return {
        "meta": {
            "submission_xlsx": str(submission_xlsx),
            "submission_grid_timestamps": len(sub_grid_ts),
            "evaluated_grid_timestamps": len(grid_ts),
            "missing_grid_timestamps": missing_grid_slots,
            "malformed_timestamp_rows": load_diag.malformed_timestamp_rows,
            "unpositioned_track_rows": load_diag.unpositioned_track_rows,
            "duplicate_track_id_rows": load_diag.duplicate_track_id_rows,
            "mixed_empty_and_track_timestamps": load_diag.mixed_empty_and_track_timestamps,
            "telemetry_gap_exempted_detections": gap_exempted_count,
            "gospa_c_m": gospa_c,
            "gospa_p": gospa_p,
            "mot_gate_m": mot_gate_m,
        },
        "gospa": {
            "mean_gospa_m": round(float(np.mean(gospa_vals)), 3) if gospa_vals else None,
            "rms_gospa_m": round(rms_gospa, 3) if rms_gospa is not None else None,
            "median_gospa_m": round(float(np.median(gospa_vals)), 3) if gospa_vals else None,
            "mean_localization_comp_m": round(float(np.mean(gospa_loc_vals)), 3) if gospa_loc_vals else None,
            "mean_missed_comp_m": round(float(np.mean(gospa_miss_vals)), 3) if gospa_miss_vals else None,
            "mean_false_comp_m": round(float(np.mean(gospa_false_vals)), 3) if gospa_false_vals else None,
        },
        "clear_mot": {
            "MOTA": round(mota, 4),
            "MOTP_m": round(motp, 3) if np.isfinite(motp) else None,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "total_gt_detections": total_gt,
            "total_est_detections": total_est,
            "TP": total_tp,
            "FN_missed": total_fn,
            "FP_false": total_fp,
            "ID_switches": total_idsw,
            "track_fragmentations": total_frag,
            "mostly_tracked_ge80pct": mt_count,
            "partially_tracked_20_80pct": pt_count,
            "mostly_lost_lt20pct": ml_count,
        },
        "localization_matched": loc_summary,
        "covariance_nees": {
            "non_spd_covariance_rows": non_spd_cov_count,
            "unknown_covariance_rows": unknown_cov_count,
            "nees_3d_all_10hz": _nees_block(nees_3d_all, dof=3),
            "nees_3d_subsampled_1hz": _nees_block(nees_3d_1hz, dof=3),
            "nees_2d_horiz_all": _nees_block(nees_2d_all, dof=2),
            "nees_1d_up_all": _nees_block(nees_up_all, dof=1),
        },
        "attributes": {
            "identity_nato1241": _macro_f1(id_true, id_pred, labels=["Hostile", "Friendly"]),
            "classification": {
                **_macro_f1(cls_true, cls_pred, labels=["Fixed Wing UAS", "Rotary Wing UAS", "UAS Transmitter"]),
                "mean_conf_when_correct": round(float(np.mean(cls_conf_correct)), 4) if cls_conf_correct else None,
                "mean_conf_when_wrong": round(float(np.mean(cls_conf_wrong)), 4) if cls_conf_wrong else None,
            },
            "metadata": {
                "uav_model_manufacturer": _metadata_field_summary(
                    model_vals, UAV_MODEL_ENUM, ground_truth_pairs=model_gt_pairs or None
                ),
                "protocol": _metadata_field_summary(
                    protocol_vals, PROTOCOL_ENUM, ground_truth_pairs=protocol_gt_pairs or None
                ),
                "serial_number": _metadata_field_summary(
                    serial_vals, SERIAL_NUMBER_ENUM, ground_truth_pairs=serial_gt_pairs or None
                ),
                "signal_frequency_band": _metadata_field_summary(
                    freq_vals, FREQ_BAND_ENUM, ground_truth_pairs=freq_gt_pairs or None
                ),
            },
        },
        "per_gt_track": per_track_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Offline C-UAS Submission Evaluator (GOSPA, MOTA, NEES)")
    parser.add_argument("--submission", required=True, help="Path to generated scenario_<N>_iteration_<M>.xlsx")
    parser.add_argument("--input", required=True, help="Path to Iteration .zip archive or folder with GroundTruthData/")
    parser.add_argument("--out", default=None, help="Optional JSON path to save the full evaluation report")
    parser.add_argument("--gospa-c", type=float, default=50.0, help="GOSPA cutoff distance in meters")
    parser.add_argument("--gospa-p", type=float, default=2.0, help="GOSPA order p")
    parser.add_argument("--mot-gate", type=float, default=50.0, help="CLEAR MOT association threshold in meters")
    parser.add_argument("--platform-map", default=None, help="Optional JSON mapping drone_name -> classification")
    parser.add_argument("--metadata-map", default=None, help="Optional JSON mapping drone_name -> Table C.4 metadata dict")
    args = parser.parse_args()

    raw_datasets = list(iter_csv_sources(args.input))
    frame = compute_scenario_origin(raw_datasets)
    gt_tracks = [
        load_ground_truth(basename, df, frame)
        for cat, basename, df in raw_datasets
        if cat == "ground_truth"
    ]
    if not gt_tracks:
        raise ValueError(f"No GroundTruthData CSVs found in {args.input}")

    platform_map = None
    if args.platform_map:
        platform_map = json.loads(Path(args.platform_map).read_text(encoding="utf-8"))

    metadata_map = None
    if args.metadata_map:
        metadata_map = json.loads(Path(args.metadata_map).read_text(encoding="utf-8"))

    report = evaluate_submission(
        submission_xlsx=args.submission,
        gt_tracks=gt_tracks,
        frame=frame,
        gospa_c=args.gospa_c,
        gospa_p=args.gospa_p,
        mot_gate_m=args.mot_gate,
        platform_class_map=platform_map,
        platform_metadata_map=metadata_map,
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
