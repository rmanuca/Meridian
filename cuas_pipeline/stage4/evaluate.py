from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
import datetime
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, cast
import zipfile

import numpy as np
import openpyxl
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from stage1.geo import LocalNEUFrame, ecef_to_neu_matrix, lla_to_ecef
from stage1.ingest import (
    LEGACY_EPISODE_STEM_RE,
    discover_episodes,
    ingest_episode,
    split_labeled_episodes,
)
from stage1.models import EpisodeDescriptor, GroundTruthTrack
from stage3.attributes import (
    FREQ_BAND_ENUM,
    PROTOCOL_ENUM,
    SERIAL_NUMBER_ENUM,
    UAV_MODEL_ENUM,
)

# ---------------------------------------------------------------------------
# Constants & Taxonomic Platform Mappings (Scenarios 1 & 3 Complete)
# ---------------------------------------------------------------------------

DEFAULT_CONF_THRESHOLDS: Tuple[float, ...] = tuple(
    round(0.05 * i, 2) for i in range(1, 20)
)
DEFAULT_GATE_THRESHOLDS_M: Tuple[float, ...] = (
    2.0,
    5.0,
    10.0,
    15.0,
    20.0,
    25.0,
    35.0,
    50.0,
    75.0,
    100.0,
    150.0,
)

SWEEP_COLUMNS: Tuple[str, ...] = (
    "threshold",
    "TP",
    "FP",
    "FN",
    "precision",
    "recall",
    "f1",
    "mota",
    "mean_3d_m",
    "rmse_3d_m",
    "p95_3d_m",
    "mean_2d_m",
    "rmse_2d_m",
    "p95_2d_m",
    "signed_vert_bias_m",
    "mae_vert_m",
    "rmse_vert_m",
    "p95_vert_m",
    "mae_slant_range_m",
    "rmse_slant_range_m",
    "mean_nees_3d",
    "cov95_empirical",
    "mae_azimuth_deg",
    "rmse_azimuth_deg",
    "p95_azimuth_deg",
    "signed_azimuth_bias_deg",
    "mae_elevation_deg",
    "rmse_elevation_deg",
    "p95_elevation_deg",
    "mean_los_3d_deg",
    "rmse_los_3d_deg",
    "p95_los_3d_deg",
    "mae_heading_deg",
)

CLASSIFICATION_LABELS: Tuple[str, ...] = (
    "Fixed Wing UAS",
    "Rotary Wing UAS",
    "UAS Transmitter",
)
IDENTITY_LABELS: Tuple[str, ...] = ("Hostile", "Friendly")

DEFAULT_PLATFORM_CLASS_MAP: Dict[str, str] = {
    "heidrun": "Fixed Wing UAS",
    "vector": "Fixed Wing UAS",
    "quantum vector": "Fixed Wing UAS",
    "rq": "Fixed Wing UAS",
    "skyranger": "Rotary Wing UAS",
    "skydio x10d": "Rotary Wing UAS",
    "skydio": "Rotary Wing UAS",
    "x10d": "Rotary Wing UAS",
    "dji3": "Rotary Wing UAS",
    "mavic 3": "Rotary Wing UAS",
    "dji mavic 3": "Rotary Wing UAS",
    "mavic 3 enterprise": "Rotary Wing UAS",
    "dji mavic 3 enterprise": "Rotary Wing UAS",
    "mtrc 300r": "Rotary Wing UAS",
    "matrice 300": "Rotary Wing UAS",
    "dji matrice 300": "Rotary Wing UAS",
    "autel": "Rotary Wing UAS",
    "autel drone": "Rotary Wing UAS",
    "parrot anafi": "Rotary Wing UAS",
    "anafi": "Rotary Wing UAS",
    "dji fpv": "Rotary Wing UAS",
    "fpv": "Rotary Wing UAS",
    "fpv chimera": "Rotary Wing UAS",
}

DEFAULT_PLATFORM_MODEL_MAP: Dict[str, str] = {
    "heidrun": "Unknown",
    "vector": "Unknown",
    "quantum vector": "Unknown",
    "rq": "Unknown",
    "skyranger": "Unknown",
    "skydio x10d": "Unknown",
    "skydio": "Unknown",
    "x10d": "Unknown",
    "dji3": "DJI Mavic 3",
    "mavic 3": "DJI Mavic 3",
    "dji mavic 3": "DJI Mavic 3",
    "mavic 3 enterprise": "DJI Mavic 3 Enterprise",
    "dji mavic 3 enterprise": "DJI Mavic 3 Enterprise",
    "mtrc 300r": "MTRC 300R",
    "matrice 300": "MTRC 300R",
    "dji matrice 300": "MTRC 300R",
    "autel": "Autel Drone",
    "autel drone": "Autel Drone",
    "parrot anafi": "Parrot Anafi",
    "anafi": "Parrot Anafi",
    "dji fpv": "FPV",
    "fpv": "FPV",
    "fpv chimera": "FPV Chimera",
}

_CHI2_3_95: float = float(chi2.ppf(0.95, df=3))
_NATIVE_MATCH_WINDOW_NS: int = 550_000_000  # +/- 0.55 s around raw Dronetag epochs


# ---------------------------------------------------------------------------
# Scalar & Angle Helpers
# ---------------------------------------------------------------------------


def _norm_platform_key(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", name.strip().lower())


def _resolve_platform_value(drone_name: str, mapping: Dict[str, str]) -> Optional[str]:
    norm = _norm_platform_key(drone_name)
    if norm in mapping:
        return mapping[norm]
    tokens = set(norm.split())
    for k, v in sorted(mapping.items(), key=lambda kv: len(kv[0]), reverse=True):
        if " " in k:
            if k in norm:
                return v
        elif k in tokens or (len(k) >= 4 and k in norm):
            return v
    return None


def _try_float(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return float("nan")
    try:
        out = float(val)
        return out if np.isfinite(out) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _is_abstain(val: str) -> bool:
    return val.strip().lower() in ("unknown", "not applicable", "")


def _wrap_rad(angle_rad: float | np.ndarray) -> float | np.ndarray:
    return (angle_rad + np.pi) % (2.0 * np.pi) - np.pi


def _circular_mean_deg(angles_deg: np.ndarray) -> float:
    if angles_deg.size == 0:
        return float("nan")
    rads = np.deg2rad(angles_deg)
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(rads)), np.mean(np.cos(rads)))))


def _opt_round(val: Optional[float], digits: int = 4) -> Optional[float]:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), digits)


def _effective_confidence(sample: "EvalTrackSample") -> float:
    c = sample.uas_confidence
    if np.isfinite(c):
        return float(np.clip(c, 0.0, 1.0))
    cc = sample.classification_confidence
    if np.isfinite(cc):
        return float(np.clip(cc, 0.0, 1.0))
    return 1.0 if sample.classification.strip().lower() != "clutter" else 0.0


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalTrackSample:
    track_id: str
    lat_deg: float
    lon_deg: float
    alt_m: float
    pos_neu: np.ndarray
    pos_ecef: np.ndarray
    cov_target_neu: np.ndarray
    classification: str
    classification_confidence: float
    identity: str
    uav_model: str
    protocol: str
    serial_number: str
    signal_frequency_band: str
    timestamp_ns: int = 0
    vel_neu: Optional[np.ndarray] = None
    uas_confidence: float = float("nan")


@dataclass
class SubmissionLoadDiagnostics:
    malformed_timestamp_rows: int = 0
    unpositioned_track_rows: int = 0
    unpositioned_by_ts: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    duplicate_track_id_rows: int = 0
    mixed_empty_and_track_timestamps: int = 0


@dataclass
class _MatchedPairMetrics:
    dist_3d_m: float
    err_3d_m: float
    err_2d_m: float
    err_u_signed_m: float
    err_slant_range_m: float
    nees_3d: Optional[float]
    nees_2d: Optional[float]
    nees_up: Optional[float]
    az_err_deg: Optional[float]
    el_err_deg: Optional[float]
    los_3d_deg: Optional[float]
    heading_err_deg: Optional[float]
    gt_key: str
    track_id: str
    err_neu_vec: np.ndarray
    id_true: str
    id_pred: str
    cls_true: Optional[str]
    cls_pred: str
    cls_conf: float
    uav_model_true: Optional[str]
    uav_model_pred: str
    protocol_true: Optional[str]
    protocol_pred: str
    serial_true: Optional[str]
    serial_pred: str
    freq_true: Optional[str]
    freq_pred: str


@dataclass
class _SweepPointAccumulator:
    threshold: float
    tp: int = 0
    fp: int = 0
    fn: int = 0
    total_gt: int = 0
    idsw: int = 0
    frag: int = 0
    err_3d: List[float] = field(default_factory=list)
    err_2d: List[float] = field(default_factory=list)
    err_u_signed: List[float] = field(default_factory=list)
    err_slant: List[float] = field(default_factory=list)
    nees_3d: List[float] = field(default_factory=list)
    az_err_deg: List[float] = field(default_factory=list)
    el_err_deg: List[float] = field(default_factory=list)
    los_3d_deg: List[float] = field(default_factory=list)
    heading_abs_deg: List[float] = field(default_factory=list)

    def add_match(self, m: _MatchedPairMetrics) -> None:
        self.err_3d.append(m.err_3d_m)
        self.err_2d.append(m.err_2d_m)
        self.err_u_signed.append(m.err_u_signed_m)
        self.err_slant.append(m.err_slant_range_m)
        if m.nees_3d is not None and np.isfinite(m.nees_3d):
            self.nees_3d.append(m.nees_3d)
        if m.az_err_deg is not None and np.isfinite(m.az_err_deg):
            self.az_err_deg.append(m.az_err_deg)
        if m.el_err_deg is not None and np.isfinite(m.el_err_deg):
            self.el_err_deg.append(m.el_err_deg)
        if m.los_3d_deg is not None and np.isfinite(m.los_3d_deg):
            self.los_3d_deg.append(m.los_3d_deg)
        if m.heading_err_deg is not None and np.isfinite(m.heading_err_deg):
            self.heading_abs_deg.append(abs(m.heading_err_deg))

    def merge_from(self, other: "_SweepPointAccumulator") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.total_gt += other.total_gt
        self.idsw += other.idsw
        self.frag += other.frag
        self.err_3d.extend(other.err_3d)
        self.err_2d.extend(other.err_2d)
        self.err_u_signed.extend(other.err_u_signed)
        self.err_slant.extend(other.err_slant)
        self.nees_3d.extend(other.nees_3d)
        self.az_err_deg.extend(other.az_err_deg)
        self.el_err_deg.extend(other.el_err_deg)
        self.los_3d_deg.extend(other.los_3d_deg)
        self.heading_abs_deg.extend(other.heading_abs_deg)

    def to_sweep_row(self) -> Dict[str, Any]:
        prec = self.tp / max(self.tp + self.fp, 1) if (self.tp + self.fp) > 0 else 0.0
        rec = self.tp / max(self.tp + self.fn, 1) if (self.tp + self.fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0
        denom_gt = self.total_gt if self.total_gt > 0 else (self.tp + self.fn)
        mota = 1.0 - (self.fn + self.fp + self.idsw) / max(denom_gt, 1) if denom_gt > 0 else 0.0

        e3 = np.asarray(self.err_3d, dtype=np.float64)
        e2 = np.asarray(self.err_2d, dtype=np.float64)
        eu = np.asarray(self.err_u_signed, dtype=np.float64)
        er = np.asarray(self.err_slant, dtype=np.float64)
        n3 = np.asarray(self.nees_3d, dtype=np.float64)
        az = np.asarray(self.az_err_deg, dtype=np.float64)
        el = np.asarray(self.el_err_deg, dtype=np.float64)
        los = np.asarray(self.los_3d_deg, dtype=np.float64)
        hdg = np.asarray(self.heading_abs_deg, dtype=np.float64)

        nan = float("nan")
        return {
            "threshold": float(self.threshold),
            "TP": int(self.tp),
            "FP": int(self.fp),
            "FN": int(self.fn),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "mota": float(mota),
            "mean_3d_m": float(np.mean(e3)) if e3.size else nan,
            "rmse_3d_m": float(np.sqrt(np.mean(e3 ** 2))) if e3.size else nan,
            "p95_3d_m": float(np.percentile(e3, 95)) if e3.size else nan,
            "mean_2d_m": float(np.mean(e2)) if e2.size else nan,
            "rmse_2d_m": float(np.sqrt(np.mean(e2 ** 2))) if e2.size else nan,
            "p95_2d_m": float(np.percentile(e2, 95)) if e2.size else nan,
            "signed_vert_bias_m": float(np.mean(eu)) if eu.size else nan,
            "mae_vert_m": float(np.mean(np.abs(eu))) if eu.size else nan,
            "rmse_vert_m": float(np.sqrt(np.mean(eu ** 2))) if eu.size else nan,
            "p95_vert_m": float(np.percentile(np.abs(eu), 95)) if eu.size else nan,
            "mae_slant_range_m": float(np.mean(er)) if er.size else nan,
            "rmse_slant_range_m": float(np.sqrt(np.mean(er ** 2))) if er.size else nan,
            "mean_nees_3d": float(np.mean(n3)) if n3.size else nan,
            "cov95_empirical": float(np.mean(n3 <= _CHI2_3_95)) if n3.size else nan,
            "mae_azimuth_deg": float(np.mean(np.abs(az))) if az.size else nan,
            "rmse_azimuth_deg": float(np.sqrt(np.mean(az ** 2))) if az.size else nan,
            "p95_azimuth_deg": float(np.percentile(np.abs(az), 95)) if az.size else nan,
            "signed_azimuth_bias_deg": _circular_mean_deg(az) if az.size else nan,
            "mae_elevation_deg": float(np.mean(np.abs(el))) if el.size else nan,
            "rmse_elevation_deg": float(np.sqrt(np.mean(el ** 2))) if el.size else nan,
            "p95_elevation_deg": float(np.percentile(np.abs(el), 95)) if el.size else nan,
            "mean_los_3d_deg": float(np.mean(los)) if los.size else nan,
            "rmse_los_3d_deg": float(np.sqrt(np.mean(los ** 2))) if los.size else nan,
            "p95_los_3d_deg": float(np.percentile(los, 95)) if los.size else nan,
            "mae_heading_deg": float(np.mean(hdg)) if hdg.size else nan,
        }


@dataclass
class EpisodeEvaluationResult:
    episode_id: str
    scenario_id: Optional[int]
    iteration_id: Optional[int]
    interpolation_mode: str
    operating_conf_threshold: float
    mot_gate_m: float
    summary: Dict[str, Any]
    report: Dict[str, Any]
    conf_sweep_df: pd.DataFrame
    gate_sweep_df: pd.DataFrame
    # Internal raw micro-pooling state for split-level aggregation
    _operating_matches: List[_MatchedPairMetrics] = field(default_factory=list, repr=False)
    _operating_accum: Optional[_SweepPointAccumulator] = field(default=None, repr=False)
    _conf_accums: Dict[float, _SweepPointAccumulator] = field(default_factory=dict, repr=False)
    _gate_accums: Dict[float, _SweepPointAccumulator] = field(default_factory=dict, repr=False)
    _gospa_frames: List[Tuple[float, float, float, float, float]] = field(default_factory=list, repr=False)
    _gt_total_frames: int = 0
    _gt_matched_frames: int = 0
    _num_gt_tracks: int = 0
    _num_identified_tracks: int = 0
    _eval_frames: int = 0

    @property
    def confidence_sweep_df(self) -> pd.DataFrame:
        return self.conf_sweep_df

    @property
    def spatial_gate_sweep_df(self) -> pd.DataFrame:
        return self.gate_sweep_df

    @property
    def metrics(self) -> Dict[str, Any]:
        return self.summary

    def to_dict(self) -> Dict[str, Any]:
        out = dict(self.summary)
        out["detailed_report"] = self.report
        return out


@dataclass
class SplitEvaluationSummary:
    split_name: str
    per_episode: List[Dict[str, Any]]
    global_summary: Dict[str, Any]
    macro_summary: Dict[str, Any]
    conf_sweep_df: pd.DataFrame
    gate_sweep_df: pd.DataFrame

    @property
    def confidence_sweep_df(self) -> pd.DataFrame:
        return self.conf_sweep_df

    @property
    def spatial_gate_sweep_df(self) -> pd.DataFrame:
        return self.gate_sweep_df

    def to_dict(self) -> Dict[str, Any]:
        return {
            "split": self.split_name,
            "num_episodes": len(self.per_episode),
            "per_episode": self.per_episode,
            "global": self.global_summary,
            "global_summary": self.global_summary,
            "macro_episode_means": self.macro_summary,
        }


# ---------------------------------------------------------------------------
# Ground-Truth Interpolator & Finite-Difference Velocity Estimator
# ---------------------------------------------------------------------------


class _GTInterpolator:
    """Fast interpolator for a single Dronetag ground-truth track with telemetry-gap & velocity awareness."""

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

        self.epoch_vel_neu = self._compute_epoch_velocities()

    def _compute_epoch_velocities(self) -> np.ndarray:
        n = self.ts_ns.size
        vels = np.full((n, 3), np.nan, dtype=np.float64)
        if n < 2:
            return vels
        for i in range(n):
            has_prev = i > 0 and (self.ts_ns[i] - self.ts_ns[i - 1]) <= self.max_gap_ns
            has_next = i + 1 < n and (self.ts_ns[i + 1] - self.ts_ns[i]) <= self.max_gap_ns
            if has_prev and has_next:
                dt_s = (self.ts_ns[i + 1] - self.ts_ns[i - 1]) * 1e-9
                if dt_s > 1e-6:
                    vels[i] = (self.pos_neu[i + 1] - self.pos_neu[i - 1]) / dt_s
            elif has_next:
                dt_s = (self.ts_ns[i + 1] - self.ts_ns[i]) * 1e-9
                if dt_s > 1e-6:
                    vels[i] = (self.pos_neu[i + 1] - self.pos_neu[i]) / dt_s
            elif has_prev:
                dt_s = (self.ts_ns[i] - self.ts_ns[i - 1]) * 1e-9
                if dt_s > 1e-6:
                    vels[i] = (self.pos_neu[i] - self.pos_neu[i - 1]) / dt_s
        return vels

    def _bracket(self, ts_ns: int) -> Optional[Tuple[int, int, int]]:
        if self.ts_ns.size == 0:
            return None
        if self.ts_ns.size == 1:
            return (0, 0, 0) if ts_ns == int(self.ts_ns[0]) else None
        if ts_ns < self.ts_ns[0] or ts_ns > self.ts_ns[-1]:
            return None
        idx = int(np.searchsorted(self.ts_ns, ts_ns, side="right"))
        i1 = min(max(idx, 1), self.ts_ns.size - 1)
        i0 = i1 - 1
        dt = int(self.ts_ns[i1] - self.ts_ns[i0])
        if dt <= 0:
            return None
        return i0, i1, dt

    def at(self, ts_ns: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        res = self.at_with_vel(ts_ns)
        if res is None:
            return None
        return res[0], res[1]

    def at_with_vel(self, ts_ns: int) -> Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]:
        if self.ts_ns.size == 1 and ts_ns == int(self.ts_ns[0]):
            neu = self.pos_neu[0].copy()
            ecef = self.pos_ecef[0].copy()
            if np.all(np.isfinite(neu)) and np.all(np.isfinite(ecef)):
                return neu, ecef, None
            return None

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

        v0 = self.epoch_vel_neu[i0]
        v1 = self.epoch_vel_neu[i1]
        if np.all(np.isfinite(v0)) and np.all(np.isfinite(v1)):
            vel: Optional[np.ndarray] = (1.0 - alpha) * v0 + alpha * v1
        else:
            dt_s = dt * 1e-9
            vel = (self.pos_neu[i1] - self.pos_neu[i0]) / dt_s if dt_s > 1e-6 else None
        return neu, ecef, vel

    def gap_corridor_neu(self, ts_ns: int) -> Optional[Tuple[np.ndarray, float]]:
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


# ---------------------------------------------------------------------------
# Workbook / CSV / In-Memory Track Loading & Velocity Backfill
# ---------------------------------------------------------------------------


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

    if ts_cell is not None and not (isinstance(ts_cell, float) and np.isnan(ts_cell)) and str(ts_cell).strip():
        ts_val = pd.to_datetime(str(ts_cell).strip(), utc=True, errors="coerce")
        if pd.notna(ts_val):
            ns = int(ts_val.as_unit("ns").value) if hasattr(ts_val, "as_unit") else int(ts_val.value)
            u_ms = _try_float(unix_cell)
            if np.isfinite(u_ms):
                u_ns = int(round(u_ms * 1e6))
                if abs(ns - u_ns) <= 2_000_000:
                    return u_ns
            return ns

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


def _populate_finite_difference_velocities(
    by_ts: Dict[int, List[EvalTrackSample]],
    max_vel_gap_ns: int = 3_000_000_000,
) -> Dict[int, List[EvalTrackSample]]:
    """Estimate NEU finite-difference velocities per track UUID when workbook rows lack velocity columns."""
    per_uid: Dict[str, List[Tuple[int, int, EvalTrackSample]]] = defaultdict(list)
    for ts_ns in sorted(by_ts.keys()):
        for idx, s in enumerate(by_ts[ts_ns]):
            per_uid[s.track_id].append((ts_ns, idx, s))

    computed_vels: Dict[Tuple[int, int], np.ndarray] = {}
    for uid, items in per_uid.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda t: t[0])
        n = len(items)
        for k in range(n):
            t_cur, idx_cur, s_cur = items[k]
            if s_cur.vel_neu is not None and np.all(np.isfinite(s_cur.vel_neu)):
                continue

            # Seek nearest distinct previous and next timestamps for this UUID
            p_prev = k - 1
            while p_prev >= 0 and items[p_prev][0] == t_cur:
                p_prev -= 1
            p_next = k + 1
            while p_next < n and items[p_next][0] == t_cur:
                p_next += 1

            has_prev = p_prev >= 0 and (t_cur - items[p_prev][0]) <= max_vel_gap_ns
            has_next = p_next < n and (items[p_next][0] - t_cur) <= max_vel_gap_ns

            vel: Optional[np.ndarray] = None
            if has_prev and has_next:
                dt_s = (items[p_next][0] - items[p_prev][0]) * 1e-9
                if dt_s >= 0.04:
                    vel = (items[p_next][2].pos_neu - items[p_prev][2].pos_neu) / dt_s
            elif has_next:
                dt_s = (items[p_next][0] - t_cur) * 1e-9
                if dt_s >= 0.04:
                    vel = (items[p_next][2].pos_neu - s_cur.pos_neu) / dt_s
            elif has_prev:
                dt_s = (t_cur - items[p_prev][0]) * 1e-9
                if dt_s >= 0.04:
                    vel = (s_cur.pos_neu - items[p_prev][2].pos_neu) / dt_s

            if vel is not None and np.all(np.isfinite(vel)):
                computed_vels[(t_cur, idx_cur)] = vel

    if not computed_vels:
        return by_ts

    updated: Dict[int, List[EvalTrackSample]] = {}
    for ts_ns, samples in by_ts.items():
        new_list: List[EvalTrackSample] = []
        for idx, s in enumerate(samples):
            v = computed_vels.get((ts_ns, idx))
            if v is not None:
                new_list.append(
                    EvalTrackSample(
                        track_id=s.track_id,
                        lat_deg=s.lat_deg,
                        lon_deg=s.lon_deg,
                        alt_m=s.alt_m,
                        pos_neu=s.pos_neu,
                        pos_ecef=s.pos_ecef,
                        cov_target_neu=s.cov_target_neu,
                        classification=s.classification,
                        classification_confidence=s.classification_confidence,
                        identity=s.identity,
                        uav_model=s.uav_model,
                        protocol=s.protocol,
                        serial_number=s.serial_number,
                        signal_frequency_band=s.signal_frequency_band,
                        timestamp_ns=s.timestamp_ns,
                        vel_neu=v,
                        uas_confidence=s.uas_confidence,
                    )
                )
            else:
                new_list.append(s)
        updated[ts_ns] = new_list
    return updated


def _ingest_tabular_rows(
    rows_iter: Iterable[Sequence[Any]],
    frame: LocalNEUFrame,
) -> Tuple[List[int], Dict[int, List[EvalTrackSample]], SubmissionLoadDiagnostics]:
    diag = SubmissionLoadDiagnostics()
    by_ts: Dict[int, List[EvalTrackSample]] = {}
    empty_seen_ts: Set[int] = set()
    track_seen_ts: Set[int] = set()
    uuids_by_ts: Dict[int, Set[str]] = defaultdict(set)
    mixed_flagged_ts: Set[int] = set()

    for row in rows_iter:
        if not row or (
            (row[0] is None or (isinstance(row[0], float) and np.isnan(row[0])))
            and (len(row) < 2 or row[1] is None or (isinstance(row[1], float) and np.isnan(row[1])))
        ):
            continue
        unix_cell = row[1] if len(row) > 1 else None
        ts_ns = _parse_submission_timestamp_ns(row[0], unix_cell)
        if ts_ns is None:
            diag.malformed_timestamp_rows += 1
            continue

        if ts_ns not in by_ts:
            by_ts[ts_ns] = []

        tail = row[2:19] if len(row) > 2 else ()
        if not tail or all(
            v is None
            or (isinstance(v, float) and np.isnan(v))
            or (isinstance(v, str) and not v.strip())
            for v in tail
        ):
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
        C = np.array(
            [
                [c_nn, c_ne, c_nu],
                [c_ne, c_ee, c_eu],
                [c_nu, c_eu, c_uu],
            ],
            dtype=np.float64,
        )

        def _str_col(idx: int, default: str = "Unknown") -> str:
            if len(row) <= idx or row[idx] is None:
                return default
            v = row[idx]
            if isinstance(v, float) and np.isnan(v):
                return default
            s = str(v).strip()
            return s if s else default

        raw_tid = _str_col(11, "Unknown")
        if raw_tid in uuids_by_ts[ts_ns]:
            diag.duplicate_track_id_rows += 1
        uuids_by_ts[ts_ns].add(raw_tid)

        pos_neu = np.asarray(frame.lla_to_neu(lat, lon, alt), dtype=np.float64)
        pos_ecef = np.asarray(lla_to_ecef(lat, lon, alt), dtype=np.float64)
        cls_conf = _try_float(row[13]) if len(row) > 13 else float("nan")

        by_ts[ts_ns].append(
            EvalTrackSample(
                track_id=raw_tid,
                lat_deg=lat,
                lon_deg=lon,
                alt_m=alt,
                pos_neu=pos_neu,
                pos_ecef=pos_ecef,
                cov_target_neu=C,
                classification=_str_col(12, "Unknown"),
                classification_confidence=cls_conf,
                identity=_str_col(14, "Unknown"),
                uav_model=_str_col(15, "Unknown"),
                protocol=_str_col(16, "Unknown"),
                serial_number=_str_col(17, "Unknown"),
                signal_frequency_band=_str_col(18, "Unknown"),
                timestamp_ns=ts_ns,
                vel_neu=None,
                uas_confidence=cls_conf,
            )
        )

    by_ts = _populate_finite_difference_velocities(by_ts)
    grid_ts = sorted(by_ts.keys())
    return grid_ts, by_ts, diag


def _load_submission_xlsx_with_diagnostics(
    xlsx_path: str | Path,
    frame: LocalNEUFrame,
) -> Tuple[List[int], Dict[int, List[EvalTrackSample]], SubmissionLoadDiagnostics]:
    path = Path(xlsx_path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=object)
        if df.empty and len(df.columns) == 0:
            raise ValueError(f"Empty CSV track file in {xlsx_path}")
        h0 = re.sub(r"\s+", "", str(df.columns[0])).lower()
        if h0 != "timestamp":
            raise ValueError(f"Unexpected submission header in {xlsx_path}: {list(df.columns)}")
        return _ingest_tabular_rows(df.itertuples(index=False, name=None), frame)

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = _select_eval_worksheet(wb)
        rows_iter = ws.iter_rows(values_only=True)
        header = next(rows_iter, None)
        if not header or header[0] is None or re.sub(r"\s+", "", str(header[0])).lower() != "timestamp":
            raise ValueError(f"Unexpected submission header in {xlsx_path}: {header}")
        return _ingest_tabular_rows(rows_iter, frame)
    finally:
        wb.close()


def _coerce_in_memory_samples(
    raw_samples: Sequence[Any],
    frame: LocalNEUFrame,
) -> Tuple[List[int], Dict[int, List[EvalTrackSample]], SubmissionLoadDiagnostics]:
    """Convert NativeTrackSample / SampledTrackState / EvalTrackSample sequences into EvalTrackSample map."""
    diag = SubmissionLoadDiagnostics()
    by_ts: Dict[int, List[EvalTrackSample]] = defaultdict(list)

    for item in raw_samples:
        if isinstance(item, EvalTrackSample):
            by_ts[int(item.timestamp_ns)].append(item)
            continue

        ts_ns = int(getattr(item, "timestamp_ns", 0))
        uid = str(getattr(item, "track_uuid", getattr(item, "track_id", "Unknown")))

        x_vec = getattr(item, "x_post", getattr(item, "x", getattr(item, "state", None)))
        pos_neu_raw = getattr(item, "pos_neu", None)
        if pos_neu_raw is not None:
            pos_neu = np.asarray(pos_neu_raw, dtype=np.float64)[:3].copy()
        elif x_vec is not None:
            pos_neu = np.asarray(x_vec, dtype=np.float64)[:3].copy()
        else:
            continue

        vel_neu: Optional[np.ndarray] = None
        vel_raw = getattr(item, "vel_neu", None)
        if vel_raw is not None:
            vel_neu = np.asarray(vel_raw, dtype=np.float64)[:3].copy()
        elif x_vec is not None and len(x_vec) >= 6:
            vel_neu = np.asarray(x_vec, dtype=np.float64)[3:6].copy()

        lat_lon_alt = frame.neu_to_lla(pos_neu[0], pos_neu[1], pos_neu[2])
        lat_deg, lon_deg, alt_m = float(lat_lon_alt[0]), float(lat_lon_alt[1]), float(lat_lon_alt[2])
        pos_ecef = np.asarray(lla_to_ecef(lat_deg, lon_deg, alt_m), dtype=np.float64)

        cov_neu_ep = getattr(item, "cov_pos_neu", getattr(item, "P", None))
        if cov_neu_ep is not None:
            C_ep = np.asarray(cov_neu_ep, dtype=np.float64)[:3, :3]
            R_ep_to_ecef = ecef_to_neu_matrix(
                np.deg2rad(frame.lat0_deg), np.deg2rad(frame.lon0_deg)
            ).T
            R_ecef_to_tgt = ecef_to_neu_matrix(np.deg2rad(lat_deg), np.deg2rad(lon_deg))
            R_rot = R_ecef_to_tgt @ R_ep_to_ecef
            cov_tgt = R_rot @ C_ep @ R_rot.T
        else:
            cov_tgt = np.eye(3, dtype=np.float64) * 25.0

        attrs = getattr(item, "attributes", getattr(item, "attr_snapshot", item))
        cls_name = str(getattr(attrs, "classification", "Unknown"))
        cls_conf = _try_float(getattr(attrs, "classification_confidence", float("nan")))
        uas_conf = _try_float(
            getattr(
                attrs,
                "uas_confidence",
                getattr(attrs, "uas_probability", getattr(item, "uas_confidence", cls_conf)),
            )
        )
        identity = str(getattr(attrs, "identity", "Unknown"))
        uav_model = str(getattr(attrs, "uav_model", "Unknown"))
        protocol = str(getattr(attrs, "protocol", "Unknown"))
        serial_number = str(getattr(attrs, "serial_number", "Unknown"))
        freq_band = str(getattr(attrs, "signal_frequency_band", "Unknown"))

        by_ts[ts_ns].append(
            EvalTrackSample(
                track_id=uid,
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                alt_m=alt_m,
                pos_neu=pos_neu,
                pos_ecef=pos_ecef,
                cov_target_neu=cov_tgt,
                classification=cls_name,
                classification_confidence=cls_conf,
                identity=identity,
                uav_model=uav_model,
                protocol=protocol,
                serial_number=serial_number,
                signal_frequency_band=freq_band,
                timestamp_ns=ts_ns,
                vel_neu=vel_neu,
                uas_confidence=uas_conf,
            )
        )

    out_map = _populate_finite_difference_velocities(dict(by_ts))
    return sorted(out_map.keys()), out_map, diag


def load_submission_xlsx(
    xlsx_path: str | Path,
    frame: LocalNEUFrame,
) -> Tuple[List[int], Dict[int, List[EvalTrackSample]]]:
    grid_ts, by_ts, _ = _load_submission_xlsx_with_diagnostics(xlsx_path, frame)
    return grid_ts, by_ts


def _detect_is_100ms_grid(sub_grid_ts: Sequence[int]) -> bool:
    """Heuristically detect whether timestamps align to a uniform 100 ms UTC grid."""
    if len(sub_grid_ts) < 10:
        return False
    arr = np.asarray(sub_grid_ts[:200], dtype=np.int64)
    diffs = np.diff(arr)
    step_ns = 100_000_000
    near_100ms = np.mean(np.abs(diffs - step_ns) <= 2_000_000)
    if near_100ms >= 0.80:
        return True

    # Median inter-timestamp spacing must be ≤ 150 ms to be a 100 ms grid.
    # Native sensor tracks (≥ 500 ms apart) must not be misclassified.
    med_diff = float(np.median(diffs))
    if med_diff > 150_000_000:
        return False

    rems = arr % step_ns
    med_rem = float(np.median(rems))
    phase_aligned = np.mean(np.minimum(np.abs(rems - med_rem), step_ns - np.abs(rems - med_rem)) <= 1_500_000)
    multiples = np.mean((diffs % step_ns <= 2_000_000) | (diffs % step_ns >= step_ns - 2_000_000))
    return bool(phase_aligned >= 0.90 and multiples >= 0.90)


def _build_authoritative_eval_grid(
    sub_grid_ts: List[int],
    gt_tracks: Sequence[GroundTruthTrack],
    step_ns: int = 100_000_000,
) -> Tuple[List[int], int]:
    non_empty = [tr for tr in gt_tracks if not tr.df.empty]
    if not non_empty:
        return sub_grid_ts, 0

    starts: List[int] = []
    ends: List[int] = []
    for tr in non_empty:
        raw_s: Optional[int] = cast(Optional[int], getattr(tr, "raw_start_ts_ns", None))
        raw_e: Optional[int] = cast(Optional[int], getattr(tr, "raw_end_ts_ns", None))
        starts.append(int(raw_s) if raw_s is not None else int(tr.df["timestamp_ns"].iloc[0]))
        ends.append(int(raw_e) if raw_e is not None else int(tr.df["timestamp_ns"].iloc[-1]))

    gt_start = min(starts)
    gt_end = max(ends)

    phase = 0
    if sub_grid_ts:
        phases = [t % step_ns for t in sub_grid_ts[:25]]
        med_phase = int(round(float(np.median(phases))))
        if all(abs((t % step_ns) - med_phase) <= 1_000_000 for t in sub_grid_ts[:25]):
            phase = med_phase

    rem = (gt_start - phase) % step_ns
    t0 = gt_start if rem == 0 else (gt_start + (step_ns - rem))
    expected_set: Set[int] = set()
    t = t0
    while t <= gt_end:
        expected_set.add(t)
        t += step_ns

    sub_set = set(sub_grid_ts)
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


# ---------------------------------------------------------------------------
# GOSPA, NEES, Spatial/Angular Extensions & Assignment Primitives
# ---------------------------------------------------------------------------


def compute_gospa_frame(
    gt_positions: np.ndarray,
    est_positions: np.ndarray,
    cutoff_c: float = 50.0,
    order_p: float = 2.0,
) -> Tuple[float, float, float, float, List[Tuple[int, int, float]]]:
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


def _match_hungarian_frame(
    gt_positions: np.ndarray,
    est_samples: Sequence[EvalTrackSample],
    gate_m: float,
) -> List[Tuple[int, int, float]]:
    """Minimum-cost Hungarian assignment M_f(tau) within spatial gate (Math Spec §5.1)."""
    n_gt = gt_positions.shape[0]
    n_est = len(est_samples)
    if n_gt == 0 or n_est == 0:
        return []

    # Deduplicate same UUID within a frame by picking closest sample per GT-candidate
    est_pos = np.vstack([s.pos_neu for s in est_samples])
    diff = gt_positions[:, None, :] - est_pos[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1)
    large_cost = 1e9
    cost_mat = np.where(dist_mat <= gate_m, dist_mat, large_cost)
    r_ind, c_ind = linear_sum_assignment(cost_mat)

    matched: List[Tuple[int, int, float]] = []
    used_uuids: Set[str] = set()
    pairs = sorted(
        [(int(r), int(c), float(dist_mat[r, c])) for r, c in zip(r_ind, c_ind) if dist_mat[r, c] <= gate_m],
        key=lambda item: item[2],
    )
    for r, c, d in pairs:
        uid = est_samples[c].track_id
        if uid not in used_uuids:
            matched.append((r, c, d))
            used_uuids.add(uid)
    return matched


def _match_clear_mot_frame(
    gt_keys: List[str],
    gt_positions: np.ndarray,
    est_samples: List[EvalTrackSample],
    carryover_gt_to_uuid: Dict[str, str],
    gate_m: float,
) -> List[Tuple[int, int, float]]:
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

    rem_gt = [i for i in range(n_gt) if i not in used_gt]
    rem_est = [j for j in range(n_est) if j not in used_est and est_samples[j].track_id not in used_uuids]
    if rem_gt and rem_est:
        diff = gt_positions[rem_gt, None, :] - est_pos[None, rem_est, :]
        dist_sub = np.linalg.norm(diff, axis=-1)
        cost_sub = np.where(dist_sub <= gate_m, dist_sub, 1e6)
        r_ind, c_ind = linear_sum_assignment(cost_sub)
        for r, c in zip(r_ind, c_ind):
            d = float(dist_sub[r, c])
            est_idx: int = cast(int, rem_est[c])
            uid = est_samples[est_idx].track_id
            if d <= gate_m and uid not in used_uuids:
                matched.append((cast(int, rem_gt[r]), est_idx, d))
                used_uuids.add(uid)

    return matched


def compute_target_neu_nees(
    est: EvalTrackSample,
    gt_ecef: np.ndarray,
) -> Tuple[np.ndarray, Optional[float], Optional[float], Optional[float]]:
    R_ecef_to_neu = ecef_to_neu_matrix(np.deg2rad(est.lat_deg), np.deg2rad(est.lon_deg))
    err_neu = R_ecef_to_neu @ (est.pos_ecef - gt_ecef)

    C = 0.5 * (est.cov_target_neu + est.cov_target_neu.T)
    nees_3d: Optional[float] = None
    nees_2d: Optional[float] = None
    nees_up: Optional[float] = None

    if np.all(np.isfinite(C)):
        try:
            if float(np.min(np.linalg.eigvalsh(C))) > 1e-12:
                nees_3d = float(err_neu @ np.linalg.solve(C, err_neu))
        except np.linalg.LinAlgError:
            nees_3d = None

    C_2d = C[:2, :2]
    if np.all(np.isfinite(C_2d)):
        try:
            if float(np.min(np.linalg.eigvalsh(C_2d))) > 1e-12:
                nees_2d = float(err_neu[:2] @ np.linalg.solve(C_2d, err_neu[:2]))
        except np.linalg.LinAlgError:
            nees_2d = None

    if np.isfinite(C[2, 2]) and C[2, 2] > 1e-12:
        nees_up = float((err_neu[2] ** 2) / C[2, 2])

    return err_neu, nees_3d, nees_2d, nees_up


def _compute_pair_metrics(
    gmeta: _GTInterpolator,
    gt_neu: np.ndarray,
    gt_ecef: np.ndarray,
    gt_vel: Optional[np.ndarray],
    est: EvalTrackSample,
    dist_3d_m: float,
    cls_map: Dict[str, str],
    model_map: Dict[str, str],
    meta_overrides: Dict[str, Dict[str, str]],
) -> _MatchedPairMetrics:
    err_neu, n3, n2, n1 = compute_target_neu_nees(est, gt_ecef)
    e3 = float(np.linalg.norm(err_neu))
    e2 = float(np.hypot(err_neu[0], err_neu[1]))
    eu = float(err_neu[2])

    r_gt = float(np.linalg.norm(gt_neu))
    r_est = float(np.linalg.norm(est.pos_neu))
    e_slant = abs(r_est - r_gt)

    rh_gt = float(np.hypot(gt_neu[0], gt_neu[1]))
    rh_est = float(np.hypot(est.pos_neu[0], est.pos_neu[1]))
    az_err_deg: Optional[float] = None
    el_err_deg: Optional[float] = None
    los_3d_deg: Optional[float] = None

    # Math Spec §5.2.2: Angular extensions over matches with min(r_h, r_hat_h) >= 1.0 m
    if min(rh_gt, rh_est) >= 1.0:
        az_gt = float(np.arctan2(gt_neu[1], gt_neu[0]))
        az_est = float(np.arctan2(est.pos_neu[1], est.pos_neu[0]))
        az_err_deg = float(np.rad2deg(_wrap_rad(az_est - az_gt)))

        el_gt = float(np.arctan2(gt_neu[2], rh_gt))
        el_est = float(np.arctan2(est.pos_neu[2], rh_est))
        el_err_deg = float(np.rad2deg(el_est - el_gt))

        if r_gt > 1e-9 and r_est > 1e-9:
            cos_sep = float(np.clip(np.dot(gt_neu, est.pos_neu) / (r_gt * r_est), -1.0, 1.0))
            los_3d_deg = float(np.rad2deg(np.arccos(cos_sep)))

    # Heading error over moving matches with min(||v_ne||, ||v_hat_ne||) >= 2.0 m/s
    heading_err_deg: Optional[float] = None
    if gt_vel is not None and est.vel_neu is not None:
        if np.all(np.isfinite(gt_vel[:2])) and np.all(np.isfinite(est.vel_neu[:2])):
            sp_gt = float(np.hypot(gt_vel[0], gt_vel[1]))
            sp_est = float(np.hypot(est.vel_neu[0], est.vel_neu[1]))
            if min(sp_gt, sp_est) >= 2.0:
                psi_gt = float(np.arctan2(gt_vel[1], gt_vel[0]))
                psi_est = float(np.arctan2(est.vel_neu[1], est.vel_neu[0]))
                heading_err_deg = float(np.rad2deg(_wrap_rad(psi_est - psi_gt)))

    exp_cls = _resolve_platform_value(gmeta.drone_name, cls_map)
    exp_model = _resolve_platform_value(gmeta.drone_name, model_map)
    if exp_model is not None and _is_abstain(exp_model):
        exp_model = None
    ov = meta_overrides.get(_norm_platform_key(gmeta.drone_name), {})

    return _MatchedPairMetrics(
        dist_3d_m=float(dist_3d_m),
        err_3d_m=e3,
        err_2d_m=e2,
        err_u_signed_m=eu,
        err_slant_range_m=e_slant,
        nees_3d=n3,
        nees_2d=n2,
        nees_up=n1,
        az_err_deg=az_err_deg,
        el_err_deg=el_err_deg,
        los_3d_deg=los_3d_deg,
        heading_err_deg=heading_err_deg,
        gt_key=gmeta.gt_key,
        track_id=est.track_id,
        err_neu_vec=err_neu,
        id_true=gmeta.expected_identity,
        id_pred=est.identity,
        cls_true=exp_cls,
        cls_pred=est.classification,
        cls_conf=est.classification_confidence,
        uav_model_true=exp_model,
        uav_model_pred=est.uav_model,
        protocol_true=ov.get("protocol"),
        protocol_pred=est.protocol,
        serial_true=ov.get("serial_number"),
        serial_pred=est.serial_number,
        freq_true=ov.get("signal_frequency_band"),
        freq_pred=est.signal_frequency_band,
    )


def compute_average_precision(recalls: Sequence[float], precisions: Sequence[float]) -> float:
    """Compute all-point interpolated Average Precision (Math Spec §5.1)."""
    if not recalls or not precisions:
        return 0.0
    r = np.asarray(recalls, dtype=np.float64)
    p = np.asarray(precisions, dtype=np.float64)
    valid = np.isfinite(r) & np.isfinite(p)
    if not np.any(valid):
        return 0.0
    r = np.clip(r[valid], 0.0, 1.0)
    p = np.clip(p[valid], 0.0, 1.0)

    order = np.argsort(r, kind="mergesort")
    r_sorted = r[order]
    p_sorted = p[order]
    # For duplicate recall points, keep maximum precision
    mrec = np.concatenate(([0.0], r_sorted))
    mpre = np.concatenate(([0.0], p_sorted))
    # Monotonic precision envelope from right to left
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    ap = 0.0
    for i in range(1, mrec.size):
        dr = mrec[i] - mrec[i - 1]
        if dr > 0.0:
            ap += dr * mpre[i]
    return float(np.clip(ap, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Categorical Attribute & Summary Helpers
# ---------------------------------------------------------------------------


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


def _build_localization_and_angular_blocks(
    matches: Sequence[_MatchedPairMetrics],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not matches:
        return {}, {}

    e3 = np.asarray([m.err_3d_m for m in matches], dtype=np.float64)
    e2 = np.asarray([m.err_2d_m for m in matches], dtype=np.float64)
    eu = np.asarray([m.err_u_signed_m for m in matches], dtype=np.float64)
    er = np.asarray([m.err_slant_range_m for m in matches], dtype=np.float64)

    loc_summary: Dict[str, Any] = {
        "mean_3d_m": round(float(np.mean(e3)), 3),
        "rmse_3d_m": round(float(np.sqrt(np.mean(e3 ** 2))), 3),
        "median_3d_err_m": round(float(np.median(e3)), 3),
        "p95_3d_err_m": round(float(np.percentile(e3, 95)), 3),
        "p95_3d_m": round(float(np.percentile(e3, 95)), 3),
        "mean_2d_m": round(float(np.mean(e2)), 3),
        "rmse_horiz_m": round(float(np.sqrt(np.mean(e2 ** 2))), 3),
        "rmse_2d_m": round(float(np.sqrt(np.mean(e2 ** 2))), 3),
        "p95_2d_m": round(float(np.percentile(e2, 95)), 3),
        "signed_vert_bias_m": round(float(np.mean(eu)), 3),
        "mae_vert_m": round(float(np.mean(np.abs(eu))), 3),
        "rmse_alt_m": round(float(np.sqrt(np.mean(eu ** 2))), 3),
        "rmse_vert_m": round(float(np.sqrt(np.mean(eu ** 2))), 3),
        "p95_vert_m": round(float(np.percentile(np.abs(eu), 95)), 3),
        "mae_slant_range_m": round(float(np.mean(er)), 3),
        "rmse_slant_range_m": round(float(np.sqrt(np.mean(er ** 2))), 3),
    }

    az = np.asarray([m.az_err_deg for m in matches if m.az_err_deg is not None], dtype=np.float64)
    el = np.asarray([m.el_err_deg for m in matches if m.el_err_deg is not None], dtype=np.float64)
    los = np.asarray([m.los_3d_deg for m in matches if m.los_3d_deg is not None], dtype=np.float64)
    hdg = np.asarray([abs(m.heading_err_deg) for m in matches if m.heading_err_deg is not None], dtype=np.float64)

    ang_summary: Dict[str, Any] = {
        "angular_samples": int(az.size),
        "heading_mover_samples": int(hdg.size),
        "mae_azimuth_deg": round(float(np.mean(np.abs(az))), 4) if az.size else None,
        "rmse_azimuth_deg": round(float(np.sqrt(np.mean(az ** 2))), 4) if az.size else None,
        "p95_azimuth_deg": round(float(np.percentile(np.abs(az), 95)), 4) if az.size else None,
        "signed_azimuth_bias_deg": round(_circular_mean_deg(az), 4) if az.size else None,
        "mae_elevation_deg": round(float(np.mean(np.abs(el))), 4) if el.size else None,
        "rmse_elevation_deg": round(float(np.sqrt(np.mean(el ** 2))), 4) if el.size else None,
        "p95_elevation_deg": round(float(np.percentile(np.abs(el), 95)), 4) if el.size else None,
        "mean_los_3d_deg": round(float(np.mean(los)), 4) if los.size else None,
        "rmse_los_3d_deg": round(float(np.sqrt(np.mean(los ** 2))), 4) if los.size else None,
        "p95_los_3d_deg": round(float(np.percentile(los, 95)), 4) if los.size else None,
        "mae_heading_deg": round(float(np.mean(hdg)), 4) if hdg.size else None,
    }
    return loc_summary, ang_summary


# ---------------------------------------------------------------------------
# Single-Point Evaluators: 100 ms Grid Mode vs. Native Non-Interpolated Mode
# ---------------------------------------------------------------------------


@dataclass
class _SingleEvalOutcome:
    accum: _SweepPointAccumulator
    matches: List[_MatchedPairMetrics]
    motp_dists: List[float]
    gospa_frames: List[Tuple[float, float, float, float, float]]  # (tot, tot^p, loc, miss, false)
    per_gt_frames: Dict[str, int]
    per_gt_matched: Dict[str, int]
    per_gt_idsw: Dict[str, int]
    per_gt_uuids: Dict[str, Set[str]]
    per_gt_errs: Dict[str, List[np.ndarray]]
    nees_3d_all: List[float]
    nees_3d_1hz: List[float]
    nees_2d_all: List[float]
    nees_up_all: List[float]
    non_spd_cov_count: int
    unknown_cov_count: int
    gap_exempted_count: int
    total_est: int
    eval_frames: int
    distinct_track_ids: Set[str]


def _run_grid_point_evaluation(
    grid_ts: Sequence[int],
    est_by_ts: Dict[int, List[EvalTrackSample]],
    unpositioned_by_ts: Dict[int, int],
    gt_interps: Sequence[_GTInterpolator],
    *,
    conf_threshold: float,
    gate_m: float,
    threshold_value: float,
    use_carryover: bool,
    compute_gospa: bool,
    gospa_c: float,
    gospa_p: float,
    cls_map: Dict[str, str],
    model_map: Dict[str, str],
    meta_overrides: Dict[str, Dict[str, str]],
) -> _SingleEvalOutcome:
    accum = _SweepPointAccumulator(threshold=threshold_value)
    all_matches: List[_MatchedPairMetrics] = []
    motp_dists: List[float] = []
    gospa_frames: List[Tuple[float, float, float, float, float]] = []

    carryover_gt_to_uuid: Dict[str, str] = {}
    last_seen_gt_to_uuid: Dict[str, str] = {}
    prev_active_gt_matched: Dict[str, bool] = {}

    per_gt_frames: Dict[str, int] = defaultdict(int)
    per_gt_matched: Dict[str, int] = defaultdict(int)
    per_gt_idsw: Dict[str, int] = defaultdict(int)
    per_gt_uuids: Dict[str, Set[str]] = defaultdict(set)
    per_gt_errs: Dict[str, List[np.ndarray]] = defaultdict(list)

    nees_3d_all: List[float] = []
    nees_3d_1hz: List[float] = []
    nees_2d_all: List[float] = []
    nees_up_all: List[float] = []
    non_spd_cov_count = 0
    unknown_cov_count = 0
    gap_exempted_count = 0
    total_est = 0
    distinct_track_ids: Set[str] = set()

    for slot_idx, ts_ns in enumerate(grid_ts):
        active_gt_keys: List[str] = []
        active_gt_meta: List[_GTInterpolator] = []
        active_gt_neu: List[np.ndarray] = []
        active_gt_ecef: List[np.ndarray] = []
        active_gt_vel: List[Optional[np.ndarray]] = []
        gap_gts: List[Tuple[_GTInterpolator, np.ndarray, float]] = []

        for g in gt_interps:
            res = g.at_with_vel(ts_ns)
            if res is not None:
                neu, ecef, vel = res
                active_gt_keys.append(g.gt_key)
                active_gt_meta.append(g)
                active_gt_neu.append(neu)
                active_gt_ecef.append(ecef)
                active_gt_vel.append(vel)
                per_gt_frames[g.gt_key] += 1
            else:
                gap_info = g.gap_corridor_neu(ts_ns)
                if gap_info is not None:
                    gap_gts.append((g, gap_info[0], gap_info[1]))

        raw_est_samples = [
            s for s in est_by_ts.get(ts_ns, []) if _effective_confidence(s) >= conf_threshold - 1e-12
        ]
        for s in raw_est_samples:
            distinct_track_ids.add(s.track_id)

        n_gt = len(active_gt_keys)
        gt_mat = np.vstack(active_gt_neu) if n_gt > 0 else np.empty((0, 3), dtype=np.float64)

        if use_carryover:
            matches = _match_clear_mot_frame(
                active_gt_keys, gt_mat, raw_est_samples, carryover_gt_to_uuid, gate_m=gate_m
            )
        else:
            matches = _match_hungarian_frame(gt_mat, raw_est_samples, gate_m=gate_m)

        matched_est_indices = {ej for _, ej, _ in matches}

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
        unpos_fp = int(unpositioned_by_ts.get(ts_ns, 0))
        n_est_eff = len(eval_est_samples) + unpos_fp

        if compute_gospa:
            est_mat_gospa = (
                np.vstack([s.pos_neu for s in eval_est_samples])
                if eval_est_samples
                else np.empty((0, 3), dtype=np.float64)
            )
            if unpos_fp > 0:
                far_pts = np.full((unpos_fp, 3), 1e9, dtype=np.float64)
                est_mat_gospa = np.vstack([est_mat_gospa, far_pts]) if est_mat_gospa.size else far_pts
            g_tot, g_loc, g_miss, g_false, _ = compute_gospa_frame(
                gt_mat, est_mat_gospa, cutoff_c=gospa_c, order_p=gospa_p
            )
            gospa_frames.append((g_tot, g_tot ** gospa_p, g_loc, g_miss, g_false))

        n_tp = len(matches)
        accum.total_gt += n_gt
        total_est += n_est_eff
        accum.tp += n_tp
        accum.fn += (n_gt - n_tp)
        accum.fp += (n_est_eff - n_tp)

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
                    accum.idsw += 1
                    per_gt_idsw[gkey] += 1
                if not prev_active_gt_matched.get(gkey, True):
                    accum.frag += 1
            last_seen_gt_to_uuid[gkey] = est.track_id
            carryover_gt_to_uuid[gkey] = est.track_id

            pm = _compute_pair_metrics(
                gmeta,
                active_gt_neu[gi],
                active_gt_ecef[gi],
                active_gt_vel[gi],
                est,
                dist_m,
                cls_map,
                model_map,
                meta_overrides,
            )
            accum.add_match(pm)
            all_matches.append(pm)
            per_gt_errs[gkey].append(pm.err_neu_vec)

            if not np.all(np.isfinite(est.cov_target_neu)):
                unknown_cov_count += 1
            elif pm.nees_3d is None:
                non_spd_cov_count += 1

            if pm.nees_3d is not None:
                nees_3d_all.append(pm.nees_3d)
                if slot_idx % 10 == 0:
                    nees_3d_1hz.append(pm.nees_3d)
            if pm.nees_2d is not None:
                nees_2d_all.append(pm.nees_2d)
            if pm.nees_up is not None:
                nees_up_all.append(pm.nees_up)

        if use_carryover:
            for g_other, uid_other in list(carryover_gt_to_uuid.items()):
                owner = newly_claimed_uuids.get(uid_other)
                if owner is not None and owner != g_other:
                    del carryover_gt_to_uuid[g_other]

        for gkey in active_gt_keys:
            prev_active_gt_matched[gkey] = gkey in matched_gt_set

    return _SingleEvalOutcome(
        accum=accum,
        matches=all_matches,
        motp_dists=motp_dists,
        gospa_frames=gospa_frames,
        per_gt_frames=dict(per_gt_frames),
        per_gt_matched=dict(per_gt_matched),
        per_gt_idsw=dict(per_gt_idsw),
        per_gt_uuids=dict(per_gt_uuids),
        per_gt_errs=dict(per_gt_errs),
        nees_3d_all=nees_3d_all,
        nees_3d_1hz=nees_3d_1hz,
        nees_2d_all=nees_2d_all,
        nees_up_all=nees_up_all,
        non_spd_cov_count=non_spd_cov_count,
        unknown_cov_count=unknown_cov_count,
        gap_exempted_count=gap_exempted_count,
        total_est=total_est,
        eval_frames=len(grid_ts),
        distinct_track_ids=distinct_track_ids,
    )


def _group_gt_reference_epochs(
    gt_interps: Sequence[_GTInterpolator],
    bucket_window_ns: int = 250_000_000,
) -> List[int]:
    """Cluster raw Dronetag telemetry epochs into ~1 Hz reference evaluation frames."""
    all_ts_list = [g.ts_ns for g in gt_interps if g.ts_ns.size > 0]
    if not all_ts_list:
        return []
    merged = np.sort(np.unique(np.concatenate(all_ts_list)))
    if merged.size == 0:
        return []

    frames: List[int] = []
    start_idx = 0
    n = int(merged.size)
    while start_idx < n:
        t0 = int(merged[start_idx])
        end_idx = start_idx + 1
        while end_idx < n and int(merged[end_idx]) - t0 <= bucket_window_ns:
            end_idx += 1
        mid_ts = int(np.median(merged[start_idx:end_idx]))
        frames.append(mid_ts)
        start_idx = end_idx
    return frames


def _run_native_point_evaluation(
    scan_ts: Sequence[int],
    est_by_ts: Dict[int, List[EvalTrackSample]],
    unpositioned_by_ts: Dict[int, int],
    gt_interps: Sequence[_GTInterpolator],
    *,
    conf_threshold: float,
    gate_m: float,
    threshold_value: float,
    use_carryover: bool,
    compute_gospa: bool,
    gospa_c: float,
    gospa_p: float,
    cls_map: Dict[str, str],
    model_map: Dict[str, str],
    meta_overrides: Dict[str, Dict[str, str]],
    match_window_ns: int = _NATIVE_MATCH_WINDOW_NS,
) -> _SingleEvalOutcome:
    """
    Evaluate non-interpolated native event-timestamp track emissions (Math Spec §4.1):
      1. Scan-level emission pass at exact t_k: evaluates FP (with GNSS dropout corridor exemption)
         and exact-timestamp spatial/angular/NEES/attribute accuracy against active Dronetag intervals.
         Tracks matched at t_k record an association event (t_k, track_uuid, dist_m) for that UAV.
      2. Raw Dronetag epoch pass across {t_{d,r}}: accounts uniform Recall/FN, TP epoch counts,
         ID switches, fragmentations, and track completeness by checking whether an associated track
         updated within +/- match_window_ns (0.55 s) of t_{d,r} within gate_m.
      3. Reference 1 Hz epoch GOSPA pass: snapshots each active track's most recent update within
         +/- match_window_ns against active GT UAVs at synchronized Dronetag epochs.
    """
    accum = _SweepPointAccumulator(threshold=threshold_value)
    all_matches: List[_MatchedPairMetrics] = []
    motp_dists: List[float] = []
    gospa_frames: List[Tuple[float, float, float, float, float]] = []

    per_gt_errs: Dict[str, List[np.ndarray]] = defaultdict(list)
    nees_3d_all: List[float] = []
    nees_3d_1hz: List[float] = []
    nees_2d_all: List[float] = []
    nees_up_all: List[float] = []
    non_spd_cov_count = 0
    unknown_cov_count = 0
    gap_exempted_count = 0
    total_est = 0
    distinct_track_ids: Set[str] = set()

    # Track matched emissions per GT for fast O(log N) epoch-recall lookup
    gt_hit_events: Dict[str, List[Tuple[int, str, float, Optional[float]]]] = defaultdict(list)
    scan_carryover: Dict[str, str] = {}
    last_seen_scan_uuid: Dict[str, str] = {}

    # Filtered flattened emissions for 1 Hz GOSPA snapshotting
    filtered_by_ts: Dict[int, List[EvalTrackSample]] = {}
    exempt_at_ts: Dict[int, Set[int]] = defaultdict(set)

    # --- Pass 1: Exact native timestamp t_k precision / FP / spatial-angular localization ---
    for ts_ns in scan_ts:
        raw_est_samples = [
            s for s in est_by_ts.get(ts_ns, []) if _effective_confidence(s) >= conf_threshold - 1e-12
        ]
        filtered_by_ts[ts_ns] = raw_est_samples
        for s in raw_est_samples:
            distinct_track_ids.add(s.track_id)

        unpos_fp = int(unpositioned_by_ts.get(ts_ns, 0))
        if not raw_est_samples and unpos_fp == 0:
            continue

        active_gt_keys: List[str] = []
        active_gt_meta: List[_GTInterpolator] = []
        active_gt_neu: List[np.ndarray] = []
        active_gt_ecef: List[np.ndarray] = []
        active_gt_vel: List[Optional[np.ndarray]] = []
        gap_gts: List[Tuple[_GTInterpolator, np.ndarray, float]] = []

        for g in gt_interps:
            res = g.at_with_vel(ts_ns)
            if res is not None:
                neu, ecef, vel = res
                active_gt_keys.append(g.gt_key)
                active_gt_meta.append(g)
                active_gt_neu.append(neu)
                active_gt_ecef.append(ecef)
                active_gt_vel.append(vel)
            else:
                gap_info = g.gap_corridor_neu(ts_ns)
                if gap_info is not None:
                    gap_gts.append((g, gap_info[0], gap_info[1]))

        n_gt = len(active_gt_keys)
        gt_mat = np.vstack(active_gt_neu) if n_gt > 0 else np.empty((0, 3), dtype=np.float64)

        if use_carryover:
            matches = _match_clear_mot_frame(
                active_gt_keys, gt_mat, raw_est_samples, scan_carryover, gate_m=gate_m
            )
        else:
            matches = _match_hungarian_frame(gt_mat, raw_est_samples, gate_m=gate_m)

        matched_est_indices = {ej for _, ej, _ in matches}

        exempt_est_indices: Set[int] = set()
        if gap_gts and len(matched_est_indices) < len(raw_est_samples):
            used_gap_keys: Set[str] = set()
            for ej, s in enumerate(raw_est_samples):
                if ej in matched_est_indices:
                    continue
                for g_gap, g_neu, g_rad in gap_gts:
                    if g_gap.gt_key in used_gap_keys:
                        continue
                    same_uuid = last_seen_scan_uuid.get(g_gap.gt_key) == s.track_id
                    dist_gap = float(np.linalg.norm(s.pos_neu - g_neu))
                    if same_uuid or dist_gap <= g_rad:
                        exempt_est_indices.add(ej)
                        used_gap_keys.add(g_gap.gt_key)
                        gap_exempted_count += 1
                        break
        if exempt_est_indices:
            exempt_at_ts[ts_ns] = exempt_est_indices

        n_valid_est = len(raw_est_samples) - len(exempt_est_indices) + unpos_fp
        total_est += n_valid_est
        scan_fp = max(0, n_valid_est - len(matches))
        accum.fp += scan_fp

        newly_claimed_uuids: Dict[str, str] = {}
        for gi, ej, dist_m in matches:
            gkey = active_gt_keys[gi]
            gmeta = active_gt_meta[gi]
            est = raw_est_samples[ej]
            newly_claimed_uuids[est.track_id] = gkey
            last_seen_scan_uuid[gkey] = est.track_id
            scan_carryover[gkey] = est.track_id

            pm = _compute_pair_metrics(
                gmeta,
                active_gt_neu[gi],
                active_gt_ecef[gi],
                active_gt_vel[gi],
                est,
                dist_m,
                cls_map,
                model_map,
                meta_overrides,
            )
            accum.add_match(pm)
            all_matches.append(pm)
            motp_dists.append(dist_m)
            per_gt_errs[gkey].append(pm.err_neu_vec)
            gt_hit_events[gkey].append((ts_ns, est.track_id, dist_m, pm.nees_3d))

            if not np.all(np.isfinite(est.cov_target_neu)):
                unknown_cov_count += 1
            elif pm.nees_3d is None:
                non_spd_cov_count += 1

            if pm.nees_3d is not None:
                nees_3d_all.append(pm.nees_3d)
            if pm.nees_2d is not None:
                nees_2d_all.append(pm.nees_2d)
            if pm.nees_up is not None:
                nees_up_all.append(pm.nees_up)

        if use_carryover:
            for g_other, uid_other in list(scan_carryover.items()):
                owner = newly_claimed_uuids.get(uid_other)
                if owner is not None and owner != g_other:
                    del scan_carryover[g_other]

    # --- Pass 2: Uniform Recall / FN / IDSW / Completeness across raw Dronetag epochs {t_{d,r}} ---
    per_gt_frames: Dict[str, int] = {}
    per_gt_matched: Dict[str, int] = {}
    per_gt_idsw: Dict[str, int] = defaultdict(int)
    per_gt_uuids: Dict[str, Set[str]] = defaultdict(set)

    for g in gt_interps:
        gkey = g.gt_key
        n_epochs = int(g.ts_ns.size)
        per_gt_frames[gkey] = n_epochs
        accum.total_gt += n_epochs

        events = gt_hit_events.get(gkey, [])
        ev_ts = np.asarray([ev[0] for ev in events], dtype=np.int64) if events else np.empty(0, dtype=np.int64)

        matched_epochs = 0
        last_epoch_uid: Optional[str] = None
        prev_epoch_matched = True

        for r_idx in range(n_epochs):
            t_dr = int(g.ts_ns[r_idx])
            lo = int(np.searchsorted(ev_ts, t_dr - match_window_ns, side="left")) if ev_ts.size else 0
            hi = int(np.searchsorted(ev_ts, t_dr + match_window_ns, side="right")) if ev_ts.size else 0

            if lo < hi:
                # Prefer carried-over UUID when within window, otherwise nearest in time (tie-break by distance)
                best_ev: Optional[Tuple[int, str, float, Optional[float]]] = None
                if use_carryover and last_epoch_uid is not None:
                    same_uid_evs = [events[k] for k in range(lo, hi) if events[k][1] == last_epoch_uid]
                    if same_uid_evs:
                        best_ev = min(same_uid_evs, key=lambda ev: (abs(ev[0] - t_dr), ev[2]))
                if best_ev is None:
                    best_ev = min(
                        (events[k] for k in range(lo, hi)),
                        key=lambda ev: (abs(ev[0] - t_dr), ev[2]),
                    )

                matched_epochs += 1
                accum.tp += 1
                uid = best_ev[1]
                per_gt_uuids[gkey].add(uid)
                if best_ev[3] is not None:
                    nees_3d_1hz.append(best_ev[3])

                if last_epoch_uid is not None:
                    if last_epoch_uid != uid:
                        accum.idsw += 1
                        per_gt_idsw[gkey] += 1
                    if not prev_epoch_matched:
                        accum.frag += 1
                last_epoch_uid = uid
                prev_epoch_matched = True
            else:
                accum.fn += 1
                prev_epoch_matched = False

        per_gt_matched[gkey] = matched_epochs

    # --- Pass 3: Synchronized Dronetag-epoch GOSPA ---
    ref_epochs = _group_gt_reference_epochs(gt_interps)
    if compute_gospa and ref_epochs:
        scan_ts_arr = np.asarray(scan_ts, dtype=np.int64)
        for ref_t in ref_epochs:
            gt_pts: List[np.ndarray] = []
            gap_corridors: List[Tuple[np.ndarray, float]] = []
            for g in gt_interps:
                res = g.at(ref_t)
                if res is not None:
                    gt_pts.append(res[0])
                else:
                    gc = g.gap_corridor_neu(ref_t)
                    if gc is not None:
                        gap_corridors.append(gc)

            lo_i = int(np.searchsorted(scan_ts_arr, ref_t - match_window_ns, side="left")) if scan_ts_arr.size else 0
            hi_i = int(np.searchsorted(scan_ts_arr, ref_t + match_window_ns, side="right")) if scan_ts_arr.size else 0

            latest_by_uid: Dict[str, Tuple[int, EvalTrackSample]] = {}
            for s_i in range(lo_i, hi_i):
                t_s = int(scan_ts_arr[s_i])
                ex_set = exempt_at_ts.get(t_s, set())
                dt_abs = abs(t_s - ref_t)
                for ej, smp in enumerate(filtered_by_ts.get(t_s, [])):
                    if ej in ex_set:
                        continue
                    prev = latest_by_uid.get(smp.track_id)
                    if prev is None or dt_abs < prev[0]:
                        latest_by_uid[smp.track_id] = (dt_abs, smp)

            est_pts: List[np.ndarray] = []
            for _, smp in latest_by_uid.values():
                if gap_corridors and any(
                    float(np.linalg.norm(smp.pos_neu - g_neu)) <= g_rad for g_neu, g_rad in gap_corridors
                ):
                    continue
                est_pts.append(smp.pos_neu)

            gt_mat_ref = np.vstack(gt_pts) if gt_pts else np.empty((0, 3), dtype=np.float64)
            est_mat_ref = np.vstack(est_pts) if est_pts else np.empty((0, 3), dtype=np.float64)
            g_tot, g_loc, g_miss, g_false, _ = compute_gospa_frame(
                gt_mat_ref, est_mat_ref, cutoff_c=gospa_c, order_p=gospa_p
            )
            gospa_frames.append((g_tot, g_tot ** gospa_p, g_loc, g_miss, g_false))

    return _SingleEvalOutcome(
        accum=accum,
        matches=all_matches,
        motp_dists=motp_dists,
        gospa_frames=gospa_frames,
        per_gt_frames=per_gt_frames,
        per_gt_matched=per_gt_matched,
        per_gt_idsw=dict(per_gt_idsw),
        per_gt_uuids=dict(per_gt_uuids),
        per_gt_errs=dict(per_gt_errs),
        nees_3d_all=nees_3d_all,
        nees_3d_1hz=nees_3d_1hz if nees_3d_1hz else list(nees_3d_all),
        nees_2d_all=nees_2d_all,
        nees_up_all=nees_up_all,
        non_spd_cov_count=non_spd_cov_count,
        unknown_cov_count=unknown_cov_count,
        gap_exempted_count=gap_exempted_count,
        total_est=total_est,
        eval_frames=len(ref_epochs) if ref_epochs else len(scan_ts),
        distinct_track_ids=distinct_track_ids,
    )


# ---------------------------------------------------------------------------
# Report Assembly & v3.0 Episode + Sweep Evaluation API
# ---------------------------------------------------------------------------


def _assemble_legacy_and_v3_report(
    outcome: _SingleEvalOutcome,
    gt_interps: Sequence[_GTInterpolator],
    *,
    submission_xlsx: str | Path,
    episode_id: Optional[str],
    scenario_id: Optional[int],
    iteration_id: Optional[int],
    interpolation_mode: str,
    operating_conf_threshold: float,
    ap_score: Optional[float],
    sub_ts_count: int,
    eval_ts_count: int,
    missing_grid_slots: int,
    load_diag: SubmissionLoadDiagnostics,
    gospa_c: float,
    gospa_p: float,
    mot_gate_m: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    acc = outcome.accum
    op_row = acc.to_sweep_row()

    motp = float(np.mean(outcome.motp_dists)) if outcome.motp_dists else float("nan")
    precision = float(op_row["precision"])
    recall = float(op_row["recall"])
    f1 = float(op_row["f1"])
    mota = float(op_row["mota"])

    per_track_report: Dict[str, Any] = {}
    mt_count = pt_count = ml_count = 0
    tot_gt_frames = 0
    tot_matched_frames = 0

    for g in gt_interps:
        gkey = g.gt_key
        n_fr = int(outcome.per_gt_frames.get(gkey, 0))
        n_m = int(outcome.per_gt_matched.get(gkey, 0))
        tot_gt_frames += n_fr
        tot_matched_frames += n_m
        cov_ratio = n_m / n_fr if n_fr > 0 else 0.0
        if cov_ratio >= 0.80:
            mt_count += 1
        elif cov_ratio >= 0.20:
            pt_count += 1
        else:
            ml_count += 1

        err_list = outcome.per_gt_errs.get(gkey, [])
        errs = np.vstack(err_list) if err_list else np.empty((0, 3), dtype=np.float64)
        if errs.size:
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
            "distinct_track_uuids": len(outcome.per_gt_uuids.get(gkey, set())),
            "id_switches": int(outcome.per_gt_idsw.get(gkey, 0)),
            "rmse_3d_m": round(rmse_3d, 3) if np.isfinite(rmse_3d) else None,
            "rmse_horiz_m": round(rmse_h, 3) if np.isfinite(rmse_h) else None,
            "rmse_alt_m": round(rmse_u, 3) if np.isfinite(rmse_u) else None,
            "mean_alt_bias_m": round(bias_u, 3) if np.isfinite(bias_u) else None,
        }

    completeness_ratio = (tot_matched_frames / tot_gt_frames) if tot_gt_frames > 0 else 0.0
    loc_summary, ang_summary = _build_localization_and_angular_blocks(outcome.matches)

    g_frames = outcome.gospa_frames
    g_tots = [x[0] for x in g_frames]
    g_ps = [x[1] for x in g_frames]
    g_locs = [x[2] for x in g_frames]
    g_miss = [x[3] for x in g_frames]
    g_false = [x[4] for x in g_frames]
    rms_gospa = float(np.mean(g_ps) ** (1.0 / gospa_p)) if g_ps else None

    id_true = [m.id_true for m in outcome.matches]
    id_pred = [m.id_pred for m in outcome.matches]
    cls_true = [m.cls_true for m in outcome.matches if m.cls_true is not None]
    cls_pred = [m.cls_pred for m in outcome.matches if m.cls_true is not None]
    cls_conf_correct = [
        m.cls_conf
        for m in outcome.matches
        if m.cls_true is not None and np.isfinite(m.cls_conf) and m.cls_pred == m.cls_true
    ]
    cls_conf_wrong = [
        m.cls_conf
        for m in outcome.matches
        if m.cls_true is not None
        and np.isfinite(m.cls_conf)
        and m.cls_pred != m.cls_true
        and not _is_abstain(m.cls_pred)
    ]

    model_vals = [m.uav_model_pred for m in outcome.matches]
    protocol_vals = [m.protocol_pred for m in outcome.matches]
    serial_vals = [m.serial_pred for m in outcome.matches]
    freq_vals = [m.freq_pred for m in outcome.matches]

    model_gt_pairs = [
        (m.uav_model_true, m.uav_model_pred) for m in outcome.matches if m.uav_model_true is not None
    ]
    protocol_gt_pairs = [
        (m.protocol_true, m.protocol_pred) for m in outcome.matches if m.protocol_true is not None
    ]
    serial_gt_pairs = [
        (m.serial_true, m.serial_pred) for m in outcome.matches if m.serial_true is not None
    ]
    freq_gt_pairs = [
        (m.freq_true, m.freq_pred) for m in outcome.matches if m.freq_true is not None
    ]

    id_eval = _macro_f1(id_true, id_pred, labels=IDENTITY_LABELS)
    cls_eval = _macro_f1(cls_true, cls_pred, labels=CLASSIFICATION_LABELS)
    model_meta = _metadata_field_summary(model_vals, UAV_MODEL_ENUM, ground_truth_pairs=model_gt_pairs or None)
    proto_meta = _metadata_field_summary(protocol_vals, PROTOCOL_ENUM, ground_truth_pairs=protocol_gt_pairs or None)
    serial_meta = _metadata_field_summary(serial_vals, SERIAL_NUMBER_ENUM, ground_truth_pairs=serial_gt_pairs or None)
    freq_meta = _metadata_field_summary(freq_vals, FREQ_BAND_ENUM, ground_truth_pairs=freq_gt_pairs or None)

    nees_10hz_blk = _nees_block(outcome.nees_3d_all, dof=3)
    nees_1hz_blk = _nees_block(outcome.nees_3d_1hz, dof=3)

    report: Dict[str, Any] = {
        "meta": {
            "submission_xlsx": str(submission_xlsx),
            "episode_id": episode_id,
            "scenario_id": scenario_id,
            "iteration_id": iteration_id,
            "interpolation_mode": interpolation_mode,
            "operating_conf_threshold": round(operating_conf_threshold, 4),
            "submission_grid_timestamps": sub_ts_count,
            "evaluated_grid_timestamps": eval_ts_count,
            "missing_grid_timestamps": missing_grid_slots,
            "malformed_timestamp_rows": load_diag.malformed_timestamp_rows,
            "unpositioned_track_rows": load_diag.unpositioned_track_rows,
            "duplicate_track_id_rows": load_diag.duplicate_track_id_rows,
            "mixed_empty_and_track_timestamps": load_diag.mixed_empty_and_track_timestamps,
            "telemetry_gap_exempted_detections": outcome.gap_exempted_count,
            "gospa_c_m": gospa_c,
            "gospa_p": gospa_p,
            "mot_gate_m": mot_gate_m,
        },
        "gospa": {
            "mean_gospa_m": round(float(np.mean(g_tots)), 3) if g_tots else None,
            "rms_gospa_m": round(rms_gospa, 3) if rms_gospa is not None else None,
            "median_gospa_m": round(float(np.median(g_tots)), 3) if g_tots else None,
            "mean_localization_comp_m": round(float(np.mean(g_locs)), 3) if g_locs else None,
            "mean_missed_comp_m": round(float(np.mean(g_miss)), 3) if g_miss else None,
            "mean_false_comp_m": round(float(np.mean(g_false)), 3) if g_false else None,
        },
        "clear_mot": {
            "MOTA": round(mota, 4),
            "MOTP_m": round(motp, 3) if np.isfinite(motp) else None,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "AP": round(ap_score, 4) if ap_score is not None and np.isfinite(ap_score) else None,
            "total_gt_detections": int(acc.total_gt),
            "total_est_detections": int(outcome.total_est),
            "TP": int(acc.tp),
            "FN_missed": int(acc.fn),
            "FP_false": int(acc.fp),
            "ID_switches": int(acc.idsw),
            "track_fragmentations": int(acc.frag),
            "track_completeness_ratio": round(completeness_ratio, 4),
            "mostly_tracked_ge80pct": mt_count,
            "partially_tracked_20_80pct": pt_count,
            "mostly_lost_lt20pct": ml_count,
        },
        "localization_matched": loc_summary,
        "angular_matched": ang_summary,
        "covariance_nees": {
            "non_spd_covariance_rows": outcome.non_spd_cov_count,
            "unknown_covariance_rows": outcome.unknown_cov_count,
            "nees_3d_all_10hz": nees_10hz_blk,
            "nees_3d_subsampled_1hz": nees_1hz_blk,
            "nees_2d_horiz_all": _nees_block(outcome.nees_2d_all, dof=2),
            "nees_1d_up_all": _nees_block(outcome.nees_up_all, dof=1),
        },
        "attributes": {
            "identity_nato1241": id_eval,
            "classification": {
                **cls_eval,
                "mean_conf_when_correct": round(float(np.mean(cls_conf_correct)), 4) if cls_conf_correct else None,
                "mean_conf_when_wrong": round(float(np.mean(cls_conf_wrong)), 4) if cls_conf_wrong else None,
            },
            "metadata": {
                "uav_model_manufacturer": model_meta,
                "protocol": proto_meta,
                "serial_number": serial_meta,
                "signal_frequency_band": freq_meta,
            },
        },
        "per_gt_track": per_track_report,
    }

    # Functional Spec §4.1 flat summary record for per-(Scenario, Iteration) & Global tables
    flat_summary: Dict[str, Any] = {
        "episode_id": episode_id,
        "scenario_id": scenario_id,
        "iteration_id": iteration_id,
        "interpolation_mode": interpolation_mode,
        "num_gt_tracks": len(gt_interps),
        "num_identified_tracks": len(outcome.distinct_track_ids),
        "eval_frames": outcome.eval_frames,
        "operating_conf_threshold": round(operating_conf_threshold, 4),
        "TP": int(acc.tp),
        "FP": int(acc.fp),
        "FN": int(acc.fn),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "AP": round(ap_score, 4) if ap_score is not None and np.isfinite(ap_score) else None,
        "MOTA": round(mota, 4),
        "MOTP_3d_m": _opt_round(motp, 3),
        "mean_GOSPA_m": report["gospa"]["mean_gospa_m"],
        "GOSPA_loc_m": report["gospa"]["mean_localization_comp_m"],
        "GOSPA_miss_m": report["gospa"]["mean_missed_comp_m"],
        "GOSPA_false_m": report["gospa"]["mean_false_comp_m"],
        "ID_switches": int(acc.idsw),
        "track_completeness_ratio": round(completeness_ratio, 4),
        "mean_3d_err_m": _opt_round(op_row["mean_3d_m"], 3),
        "rmse_3d_m": _opt_round(op_row["rmse_3d_m"], 3),
        "p95_3d_m": _opt_round(op_row["p95_3d_m"], 3),
        "rmse_2d_horiz_m": _opt_round(op_row["rmse_2d_m"], 3),
        "signed_alt_bias_m": _opt_round(op_row["signed_vert_bias_m"], 3),
        "rmse_alt_m": _opt_round(op_row["rmse_vert_m"], 3),
        "rmse_slant_range_m": _opt_round(op_row["rmse_slant_range_m"], 3),
        "mean_nees_3d": _opt_round(op_row["mean_nees_3d"], 4),
        "cov95_coverage": _opt_round(op_row["cov95_empirical"], 4),
        "mae_azimuth_deg": _opt_round(op_row["mae_azimuth_deg"], 4),
        "rmse_azimuth_deg": _opt_round(op_row["rmse_azimuth_deg"], 4),
        "mae_elevation_deg": _opt_round(op_row["mae_elevation_deg"], 4),
        "rmse_elevation_deg": _opt_round(op_row["rmse_elevation_deg"], 4),
        "rmse_3d_los_angle_deg": _opt_round(op_row["rmse_los_3d_deg"], 4),
        "mae_heading_deg": _opt_round(op_row["mae_heading_deg"], 4),
        "classification_accuracy": cls_eval["overall_accuracy"],
        "classification_macro_f1": cls_eval["macro_f1"],
        "identity_accuracy": id_eval["overall_accuracy"],
        "identity_macro_f1": id_eval["macro_f1"],
        "uav_model_macro_f1": model_meta.get("f1_evaluation", {}).get("macro_f1"),
        "protocol_macro_f1": proto_meta.get("f1_evaluation", {}).get("macro_f1"),
        "serial_macro_f1": serial_meta.get("f1_evaluation", {}).get("macro_f1"),
        "freq_band_macro_f1": freq_meta.get("f1_evaluation", {}).get("macro_f1"),
    }
    return flat_summary, report


def _discover_companion_candidates_file(tracks_path: Path) -> Optional[Path]:
    """Locate optional unthresholded sweep candidates file written alongside an operating-point workbook."""
    for cand in (
        tracks_path.with_name(f"{tracks_path.stem}.candidates.xlsx"),
        tracks_path.with_name(f"{tracks_path.stem}.candidates.csv"),
        tracks_path.with_name(f"{tracks_path.stem}_candidates.xlsx"),
        tracks_path.with_name(f"{tracks_path.stem}_candidates.csv"),
    ):
        if cand.is_file():
            return cand
    return None


def evaluate_episode_and_sweeps(
    tracks_xlsx: str | Path,
    gt_tracks: Sequence[GroundTruthTrack],
    frame: LocalNEUFrame,
    *,
    time_interpolated: bool = False,
    conf_thresholds: Sequence[float] = DEFAULT_CONF_THRESHOLDS,
    gate_thresholds: Sequence[float] = DEFAULT_GATE_THRESHOLDS_M,
    operating_conf_threshold: float = 0.30,
    mot_gate_m: float = 50.0,
    gospa_c: float = 50.0,
    gospa_p: float = 2.0,
    platform_class_map: Optional[Dict[str, str]] = None,
    platform_metadata_map: Optional[Dict[str, Dict[str, str]]] = None,
    episode_id: Optional[str] = None,
    scenario_id: Optional[int] = None,
    iteration_id: Optional[int] = None,
    raw_samples: Optional[Sequence[Any]] = None,
    sweep_tracks_xlsx: Optional[str | Path] = None,
) -> EpisodeEvaluationResult:
    """
    v3.0 Primary Episode Evaluator (Functional Spec §4.1, §4.2, §5.2 & Math Spec §4.1, §5):
      - Evaluates operating-point metrics in either native non-interpolated mode (time_interpolated=False)
        or 100 ms UTC grid mode (time_interpolated=True).
      - Runs 33-column confidence threshold sweeps (tau_conf in [0.05, 0.95] at G_0 = 50 m) and
        spatial gate sweeps (tau_dist in [2, 150] m at tau_conf*), computing interpolated AP.
    """
    ep_pairs = {
        (tr.scenario_id, tr.iteration_id)
        for tr in gt_tracks
        if tr.scenario_id is not None or tr.iteration_id is not None
    }
    if len(ep_pairs) > 1:
        raise ValueError(
            f"evaluate_episode_and_sweeps received ground-truth tracks from multiple episodes: {sorted(ep_pairs)}"
        )

    eff_scen = scenario_id
    eff_iter = iteration_id
    if eff_scen is None and eff_iter is None and len(ep_pairs) == 1:
        eff_scen, eff_iter = next(iter(ep_pairs))
    if (eff_scen is None or eff_iter is None) and tracks_xlsx:
        m = LEGACY_EPISODE_STEM_RE.search(Path(tracks_xlsx).stem)
        if m:
            eff_scen = int(m.group("scenario"))
            eff_iter = int(m.group("iteration"))

    eff_ep_id = (
        episode_id
        or (
            f"scenario_{eff_scen}_iteration_{eff_iter}"
            if (eff_scen is not None and eff_iter is not None)
            else Path(tracks_xlsx).stem
        )
    )

    sub_ts, op_by_ts, load_diag = _load_submission_xlsx_with_diagnostics(tracks_xlsx, frame)

    # Load unthresholded candidates for confidence sweep if provided or saved as companion file
    if raw_samples is not None:
        sweep_ts, sweep_by_ts, _ = _coerce_in_memory_samples(raw_samples, frame)
    elif sweep_tracks_xlsx is not None and Path(sweep_tracks_xlsx).is_file():
        sweep_ts, sweep_by_ts, _ = _load_submission_xlsx_with_diagnostics(sweep_tracks_xlsx, frame)
    else:
        comp = _discover_companion_candidates_file(Path(tracks_xlsx))
        if comp is not None:
            sweep_ts, sweep_by_ts, _ = _load_submission_xlsx_with_diagnostics(comp, frame)
        else:
            sweep_ts, sweep_by_ts = sub_ts, op_by_ts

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

    interp_mode_str = "time_interpolated_100ms" if time_interpolated else "native_no_interpolation"

    if time_interpolated:
        op_eval_ts, missing_grid_slots = _build_authoritative_eval_grid(sub_ts, gt_tracks)
        sweep_eval_ts, _ = (
            (op_eval_ts, missing_grid_slots)
            if sweep_by_ts is op_by_ts
            else _build_authoritative_eval_grid(sweep_ts, gt_tracks)
        )
        eval_fn = _run_grid_point_evaluation
    else:
        op_eval_ts = sub_ts
        sweep_eval_ts = sweep_ts
        missing_grid_slots = 0
        eval_fn = _run_native_point_evaluation

    # 1. Confidence Threshold Sweep (tau_conf in [0.05, 0.95] at fixed gate G_0 = mot_gate_m)
    #    Uses pure minimum-cost Hungarian matching M_f(tau) per Math Spec §5.1
    conf_accums: Dict[float, _SweepPointAccumulator] = {}
    conf_rows: List[Dict[str, Any]] = []
    for tau_c in conf_thresholds:
        tau_f = round(float(tau_c), 4)
        out_c = eval_fn(
            sweep_eval_ts,
            sweep_by_ts,
            load_diag.unpositioned_by_ts,
            gt_interps,
            conf_threshold=tau_f,
            gate_m=mot_gate_m,
            threshold_value=tau_f,
            use_carryover=False,
            compute_gospa=False,
            gospa_c=gospa_c,
            gospa_p=gospa_p,
            cls_map=cls_map,
            model_map=model_map,
            meta_overrides=meta_overrides,
        )
        conf_accums[tau_f] = out_c.accum
        conf_rows.append(out_c.accum.to_sweep_row())

    conf_sweep_df = pd.DataFrame(conf_rows, columns=list(SWEEP_COLUMNS))
    ap_score = compute_average_precision(
        conf_sweep_df["recall"].tolist() if not conf_sweep_df.empty else [],
        conf_sweep_df["precision"].tolist() if not conf_sweep_df.empty else [],
    )

    # 2. Spatial Gate Sweep (tau_dist in [2, 150] m at operating confidence tau_conf*)
    #    Uses pure minimum-cost Hungarian matching M_f(tau) so wide gates up to 150 m are unbiased
    gate_accums: Dict[float, _SweepPointAccumulator] = {}
    gate_rows: List[Dict[str, Any]] = []
    gate_src_ts = op_eval_ts if sweep_by_ts is op_by_ts else sweep_eval_ts
    gate_src_map = op_by_ts if sweep_by_ts is op_by_ts else sweep_by_ts
    for tau_g in gate_thresholds:
        tau_gf = float(tau_g)
        out_g = eval_fn(
            gate_src_ts,
            gate_src_map,
            load_diag.unpositioned_by_ts,
            gt_interps,
            conf_threshold=float(operating_conf_threshold),
            gate_m=tau_gf,
            threshold_value=tau_gf,
            use_carryover=False,
            compute_gospa=False,
            gospa_c=gospa_c,
            gospa_p=gospa_p,
            cls_map=cls_map,
            model_map=model_map,
            meta_overrides=meta_overrides,
        )
        gate_accums[tau_gf] = out_g.accum
        gate_rows.append(out_g.accum.to_sweep_row())

    gate_sweep_df = pd.DataFrame(gate_rows, columns=list(SWEEP_COLUMNS))

    # 3. Operating-Point Evaluation (CLEAR MOT carryover enabled for accurate IDSW/Frag + GOSPA)
    op_outcome = eval_fn(
        op_eval_ts,
        op_by_ts,
        load_diag.unpositioned_by_ts,
        gt_interps,
        conf_threshold=float(operating_conf_threshold),
        gate_m=mot_gate_m,
        threshold_value=float(operating_conf_threshold),
        use_carryover=True,
        compute_gospa=True,
        gospa_c=gospa_c,
        gospa_p=gospa_p,
        cls_map=cls_map,
        model_map=model_map,
        meta_overrides=meta_overrides,
    )

    flat_summary, report = _assemble_legacy_and_v3_report(
        op_outcome,
        gt_interps,
        submission_xlsx=tracks_xlsx,
        episode_id=eff_ep_id,
        scenario_id=eff_scen,
        iteration_id=eff_iter,
        interpolation_mode=interp_mode_str,
        operating_conf_threshold=float(operating_conf_threshold),
        ap_score=ap_score,
        sub_ts_count=len(sub_ts),
        eval_ts_count=len(op_eval_ts),
        missing_grid_slots=missing_grid_slots,
        load_diag=load_diag,
        gospa_c=gospa_c,
        gospa_p=gospa_p,
        mot_gate_m=mot_gate_m,
    )

    tot_gt_fr = sum(op_outcome.per_gt_frames.values())
    tot_m_fr = sum(op_outcome.per_gt_matched.values())

    return EpisodeEvaluationResult(
        episode_id=eff_ep_id,
        scenario_id=eff_scen,
        iteration_id=eff_iter,
        interpolation_mode=interp_mode_str,
        operating_conf_threshold=float(operating_conf_threshold),
        mot_gate_m=float(mot_gate_m),
        summary=flat_summary,
        report=report,
        conf_sweep_df=conf_sweep_df,
        gate_sweep_df=gate_sweep_df,
        _operating_matches=op_outcome.matches,
        _operating_accum=op_outcome.accum,
        _conf_accums=conf_accums,
        _gate_accums=gate_accums,
        _gospa_frames=op_outcome.gospa_frames,
        _gt_total_frames=tot_gt_fr,
        _gt_matched_frames=tot_m_fr,
        _num_gt_tracks=len(gt_interps),
        _num_identified_tracks=len(op_outcome.distinct_track_ids),
        _eval_frames=op_outcome.eval_frames,
    )


# ---------------------------------------------------------------------------
# Split-Level Micro & Macro Pooling (Math Spec §5.3 & Functional Spec §4.1)
# ---------------------------------------------------------------------------


def aggregate_split_evaluations(
    episode_results: Sequence[EpisodeEvaluationResult],
    split_name: str,
) -> SplitEvaluationSummary:
    """
    Pool micro-counts (TP, FP, FN, IDSW) and sample/squared errors across all disjoint episodes
    in a split (train or validation), compute global threshold sweep tables and global AP,
    and report macro episode averages alongside global micro metrics.
    """
    per_episode_summaries = [dict(ep.summary) for ep in episode_results]
    if not episode_results:
        empty_df = pd.DataFrame(columns=list(SWEEP_COLUMNS))
        return SplitEvaluationSummary(
            split_name=split_name,
            per_episode=[],
            global_summary={"split": split_name, "episode_id": "GLOBAL"},
            macro_summary={},
            conf_sweep_df=empty_df,
            gate_sweep_df=empty_df,
        )

    # 1. Micro-pool confidence sweep accumulators across all episodes in split
    conf_keys = sorted({t for ep in episode_results for t in ep._conf_accums.keys()})
    global_conf_rows: List[Dict[str, Any]] = []
    for tau_c in conf_keys:
        pooled_c = _SweepPointAccumulator(threshold=tau_c)
        for ep in episode_results:
            sub_acc = ep._conf_accums.get(tau_c)
            if sub_acc is not None:
                pooled_c.merge_from(sub_acc)
        global_conf_rows.append(pooled_c.to_sweep_row())
    global_conf_df = pd.DataFrame(global_conf_rows, columns=list(SWEEP_COLUMNS))

    global_ap = compute_average_precision(
        global_conf_df["recall"].tolist() if not global_conf_df.empty else [],
        global_conf_df["precision"].tolist() if not global_conf_df.empty else [],
    )

    # 2. Micro-pool gate sweep accumulators across all episodes in split
    gate_keys = sorted({t for ep in episode_results for t in ep._gate_accums.keys()})
    global_gate_rows: List[Dict[str, Any]] = []
    for tau_g in gate_keys:
        pooled_g = _SweepPointAccumulator(threshold=tau_g)
        for ep in episode_results:
            sub_acc = ep._gate_accums.get(tau_g)
            if sub_acc is not None:
                pooled_g.merge_from(sub_acc)
        global_gate_rows.append(pooled_g.to_sweep_row())
    global_gate_df = pd.DataFrame(global_gate_rows, columns=list(SWEEP_COLUMNS))

    # 3. Micro-pool operating-point detections, kinematic errors, GOSPA, and categorical pairs
    first_ep = episode_results[0]
    pooled_op = _SweepPointAccumulator(threshold=first_ep.operating_conf_threshold)
    pooled_matches: List[_MatchedPairMetrics] = []
    pooled_gospa: List[Tuple[float, float, float, float, float]] = []
    tot_gt_frames = 0
    tot_matched_frames = 0
    tot_gt_tracks = 0
    tot_id_tracks = 0
    tot_eval_frames = 0

    for ep in episode_results:
        if ep._operating_accum is not None:
            pooled_op.merge_from(ep._operating_accum)
        pooled_matches.extend(ep._operating_matches)
        pooled_gospa.extend(ep._gospa_frames)
        tot_gt_frames += ep._gt_total_frames
        tot_matched_frames += ep._gt_matched_frames
        tot_gt_tracks += ep._num_gt_tracks
        tot_id_tracks += ep._num_identified_tracks
        tot_eval_frames += ep._eval_frames

    op_row = pooled_op.to_sweep_row()
    motp_3d = float(np.mean([m.dist_3d_m for m in pooled_matches])) if pooled_matches else float("nan")
    completeness = (tot_matched_frames / tot_gt_frames) if tot_gt_frames > 0 else 0.0

    id_eval = _macro_f1(
        [m.id_true for m in pooled_matches],
        [m.id_pred for m in pooled_matches],
        labels=IDENTITY_LABELS,
    )
    cls_eval = _macro_f1(
        [m.cls_true for m in pooled_matches if m.cls_true is not None],
        [m.cls_pred for m in pooled_matches if m.cls_true is not None],
        labels=CLASSIFICATION_LABELS,
    )
    pos_models = [lbl for lbl in UAV_MODEL_ENUM if not _is_abstain(lbl)]
    pos_protos = [lbl for lbl in PROTOCOL_ENUM if not _is_abstain(lbl)]
    pos_serials = [lbl for lbl in SERIAL_NUMBER_ENUM if not _is_abstain(lbl)]
    pos_freqs = [lbl for lbl in FREQ_BAND_ENUM if not _is_abstain(lbl)]

    model_pairs = [(m.uav_model_true, m.uav_model_pred) for m in pooled_matches if m.uav_model_true is not None]
    proto_pairs = [(m.protocol_true, m.protocol_pred) for m in pooled_matches if m.protocol_true is not None]
    serial_pairs = [(m.serial_true, m.serial_pred) for m in pooled_matches if m.serial_true is not None]
    freq_pairs = [(m.freq_true, m.freq_pred) for m in pooled_matches if m.freq_true is not None]

    modes = {ep.interpolation_mode for ep in episode_results}
    interp_mode = next(iter(modes)) if len(modes) == 1 else "mixed"

    global_summary: Dict[str, Any] = {
        "episode_id": "GLOBAL",
        "scenario_id": None,
        "iteration_id": None,
        "interpolation_mode": interp_mode,
        "num_gt_tracks": tot_gt_tracks,
        "num_identified_tracks": tot_id_tracks,
        "eval_frames": tot_eval_frames,
        "operating_conf_threshold": round(first_ep.operating_conf_threshold, 4),
        "TP": int(pooled_op.tp),
        "FP": int(pooled_op.fp),
        "FN": int(pooled_op.fn),
        "Precision": round(float(op_row["precision"]), 4),
        "Recall": round(float(op_row["recall"]), 4),
        "F1": round(float(op_row["f1"]), 4),
        "AP": round(global_ap, 4),
        "MOTA": round(float(op_row["mota"]), 4),
        "MOTP_3d_m": _opt_round(motp_3d, 3),
        "mean_GOSPA_m": round(float(np.mean([g[0] for g in pooled_gospa])), 3) if pooled_gospa else None,
        "GOSPA_loc_m": round(float(np.mean([g[2] for g in pooled_gospa])), 3) if pooled_gospa else None,
        "GOSPA_miss_m": round(float(np.mean([g[3] for g in pooled_gospa])), 3) if pooled_gospa else None,
        "GOSPA_false_m": round(float(np.mean([g[4] for g in pooled_gospa])), 3) if pooled_gospa else None,
        "ID_switches": int(pooled_op.idsw),
        "track_completeness_ratio": round(completeness, 4),
        "mean_3d_err_m": _opt_round(op_row["mean_3d_m"], 3),
        "rmse_3d_m": _opt_round(op_row["rmse_3d_m"], 3),
        "p95_3d_m": _opt_round(op_row["p95_3d_m"], 3),
        "rmse_2d_horiz_m": _opt_round(op_row["rmse_2d_m"], 3),
        "signed_alt_bias_m": _opt_round(op_row["signed_vert_bias_m"], 3),
        "rmse_alt_m": _opt_round(op_row["rmse_vert_m"], 3),
        "rmse_slant_range_m": _opt_round(op_row["rmse_slant_range_m"], 3),
        "mean_nees_3d": _opt_round(op_row["mean_nees_3d"], 4),
        "cov95_coverage": _opt_round(op_row["cov95_empirical"], 4),
        "mae_azimuth_deg": _opt_round(op_row["mae_azimuth_deg"], 4),
        "rmse_azimuth_deg": _opt_round(op_row["rmse_azimuth_deg"], 4),
        "mae_elevation_deg": _opt_round(op_row["mae_elevation_deg"], 4),
        "rmse_elevation_deg": _opt_round(op_row["rmse_elevation_deg"], 4),
        "rmse_3d_los_angle_deg": _opt_round(op_row["rmse_los_3d_deg"], 4),
        "mae_heading_deg": _opt_round(op_row["mae_heading_deg"], 4),
        "classification_accuracy": cls_eval["overall_accuracy"],
        "classification_macro_f1": cls_eval["macro_f1"],
        "identity_accuracy": id_eval["overall_accuracy"],
        "identity_macro_f1": id_eval["macro_f1"],
        "uav_model_macro_f1": (
            _macro_f1([t for t, _ in model_pairs], [p for _, p in model_pairs], pos_models)["macro_f1"]
            if model_pairs
            else None
        ),
        "protocol_macro_f1": (
            _macro_f1([t for t, _ in proto_pairs], [p for _, p in proto_pairs], pos_protos)["macro_f1"]
            if proto_pairs
            else None
        ),
        "serial_macro_f1": (
            _macro_f1([t for t, _ in serial_pairs], [p for _, p in serial_pairs], pos_serials)["macro_f1"]
            if serial_pairs
            else None
        ),
        "freq_band_macro_f1": (
            _macro_f1([t for t, _ in freq_pairs], [p for _, p in freq_pairs], pos_freqs)["macro_f1"]
            if freq_pairs
            else None
        ),
    }

    # 4. Macro unweighted episode means across scalar metrics
    macro_keys = (
        "Precision",
        "Recall",
        "F1",
        "AP",
        "MOTA",
        "MOTP_3d_m",
        "mean_GOSPA_m",
        "track_completeness_ratio",
        "rmse_3d_m",
        "rmse_2d_horiz_m",
        "rmse_alt_m",
        "rmse_slant_range_m",
        "mean_nees_3d",
        "cov95_coverage",
        "mae_azimuth_deg",
        "mae_elevation_deg",
        "rmse_3d_los_angle_deg",
        "mae_heading_deg",
        "classification_macro_f1",
        "identity_macro_f1",
    )
    macro_summary: Dict[str, Any] = {}
    for k in macro_keys:
        vals = [
            float(ep.summary[k])
            for ep in episode_results
            if ep.summary.get(k) is not None and np.isfinite(float(ep.summary[k]))
        ]
        macro_summary[f"macro_{k}"] = round(float(np.mean(vals)), 4) if vals else None

    return SplitEvaluationSummary(
        split_name=split_name,
        per_episode=per_episode_summaries,
        global_summary=global_summary,
        macro_summary=macro_summary,
        conf_sweep_df=global_conf_df,
        gate_sweep_df=global_gate_df,
    )


# ---------------------------------------------------------------------------
# Episode Resolution, Table Writers & Legacy-Compatible Public Wrappers
# ---------------------------------------------------------------------------


def write_sweep_or_summary_table(df: pd.DataFrame, stem_path: str | Path) -> Tuple[Path, Path]:
    """Write a DataFrame to `<stem>.csv` and `<stem>.md` Markdown table."""
    stem = Path(stem_path)
    csv_path = stem.with_suffix(".csv")
    md_path = stem.with_suffix(".md")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells: List[str] = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(f"{float(v):.4f}" if pd.notna(v) and np.isfinite(float(v)) else "NaN")
            elif v is None:
                cells.append("None")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def resolve_episode_descriptor(
    descriptors: Sequence[EpisodeDescriptor],
    submission_xlsx: str | Path,
    scenario_id: Optional[int] = None,
    iteration_id: Optional[int] = None,
) -> EpisodeDescriptor:
    """Resolve a single target EpisodeDescriptor via explicit IDs, filename stem, or sole-episode fallback."""
    if not descriptors:
        raise ValueError("No episodes discovered in input archive.")

    if scenario_id is not None or iteration_id is not None:
        if scenario_id is None or iteration_id is None:
            raise ValueError("Both scenario_id and iteration_id must be specified together.")
        s_target, i_target = int(scenario_id), int(iteration_id)
        for d in descriptors:
            if d.scenario_id == s_target and d.iteration_id == i_target:
                return d
        raise ValueError(f"No discovered episode matched Scenario {s_target}/Iteration {i_target}.")

    sub_path = Path(submission_xlsx)
    m = LEGACY_EPISODE_STEM_RE.search(sub_path.stem)
    if m:
        s_id, i_id = int(m.group("scenario")), int(m.group("iteration"))
        for d in descriptors:
            if d.scenario_id == s_id and d.iteration_id == i_id:
                return d
        if len(descriptors) > 1:
            raise ValueError(
                f"Workbook stem '{sub_path.stem}' implies Scenario {s_id}/Iteration {i_id}, "
                f"which was not found among discovered episodes."
            )

    if len(descriptors) == 1:
        return descriptors[0]

    raise ValueError(
        f"Cannot uniquely match '{sub_path.name}' across {len(descriptors)} discovered episodes. "
        f"Name the file scenario_<N>_iteration_<M>.xlsx or pass --scenario and --iteration."
    )


def resolve_shared_scenario_frames(
    descriptors: Sequence[EpisodeDescriptor],
    share_scenario_origin: bool,
    open_zf: Optional[zipfile.ZipFile] = None,
) -> Dict[int, LocalNEUFrame]:
    """Compute one shared LocalNEUFrame per Scenario <N> from its lowest-numbered Iteration <M>."""
    if not share_scenario_origin:
        return {}
    frames: Dict[int, LocalNEUFrame] = {}
    for d in sorted(descriptors, key=lambda x: (x.scenario_id, x.iteration_id)):
        if d.scenario_id not in frames:
            zf = open_zf if (d.is_zip and open_zf is not None) else None
            seed_ep = ingest_episode(d, mode="auto", _open_zf=zf)
            frames[d.scenario_id] = seed_ep.frame
    return frames


def evaluate_submission(
    submission_xlsx: str | Path,
    gt_tracks: List[GroundTruthTrack],
    frame: LocalNEUFrame,
    gospa_c: float = 50.0,
    gospa_p: float = 2.0,
    mot_gate_m: float = 50.0,
    platform_class_map: Optional[Dict[str, str]] = None,
    platform_metadata_map: Optional[Dict[str, Dict[str, str]]] = None,
    *,
    scenario_id: Optional[int] = None,
    iteration_id: Optional[int] = None,
    time_interpolated: Optional[bool] = None,
    operating_conf_threshold: float = 0.0,
) -> Dict[str, Any]:
    """
    Evaluate a single-episode track workbook against Dronetag ground-truth tracks.
    Auto-detects native event-timestamp vs. 100 ms grid workbooks when `time_interpolated` is None.
    """
    if time_interpolated is None:
        sub_ts, _, _ = _load_submission_xlsx_with_diagnostics(submission_xlsx, frame)
        eff_interp = _detect_is_100ms_grid(sub_ts) if sub_ts else True
    else:
        eff_interp = bool(time_interpolated)

    res = evaluate_episode_and_sweeps(
        tracks_xlsx=submission_xlsx,
        gt_tracks=gt_tracks,
        frame=frame,
        time_interpolated=eff_interp,
        operating_conf_threshold=operating_conf_threshold,
        mot_gate_m=mot_gate_m,
        gospa_c=gospa_c,
        gospa_p=gospa_p,
        platform_class_map=platform_class_map,
        platform_metadata_map=platform_metadata_map,
        scenario_id=scenario_id,
        iteration_id=iteration_id,
    )
    return res.report


def evaluate_campaign_directory(
    submission_dir: str | Path,
    input_archive: str | Path,
    out_dir: Optional[str | Path] = None,
    *,
    scenario_id: Optional[int] = None,
    iteration_id: Optional[int] = None,
    share_scenario_origin: bool = False,
    skip_missing_submissions: bool = False,
    time_interpolated: Optional[bool] = None,
    operating_conf_threshold: float = 0.30,
    val_ratio: float = 0.25,
    val_episodes: Optional[Sequence[str]] = None,
    split_seed: int = 42,
    gospa_c: float = 50.0,
    gospa_p: float = 2.0,
    mot_gate_m: float = 50.0,
    platform_class_map: Optional[Dict[str, str]] = None,
    platform_metadata_map: Optional[Dict[str, Dict[str, str]]] = None,
    print_console_summary: bool = True,
) -> Dict[str, Any]:
    """
    Batch-evaluate a directory of scenario_<N>_iteration_<M>.xlsx workbooks across a campaign,
    emitting per-episode & split-level (train vs. validation) sweep tables (.csv/.md),
    performance_summary.{json,csv,md}, and legacy-compatible campaign_evaluation_summary.json.
    """
    sub_root = Path(submission_dir)
    target_out = Path(out_dir) if out_dir is not None else sub_root
    target_out.mkdir(parents=True, exist_ok=True)

    descriptors = discover_episodes(input_archive, allow_single_episode_fallback=True)
    labeled_all = [d for d in descriptors if d.has_ground_truth]

    # Resolve disjoint train / validation split membership
    train_ids: Set[str] = set()
    val_ids: Set[str] = set()
    if len(labeled_all) >= 2 and (val_ratio > 0.0 or val_episodes):
        ds_split = split_labeled_episodes(
            descriptors,
            val_ratio=val_ratio,
            val_episodes=list(val_episodes) if val_episodes else None,
            seed=split_seed,
        )
        train_ids = {d.episode_id for d in ds_split.train_descriptors}
        val_ids = {d.episode_id for d in ds_split.val_descriptors}
    else:
        train_ids = {d.episode_id for d in labeled_all}

    selected = [
        d
        for d in descriptors
        if (scenario_id is None or d.scenario_id == int(scenario_id))
        and (iteration_id is None or d.iteration_id == int(iteration_id))
    ]
    selected.sort(key=lambda d: (d.scenario_id, d.iteration_id))

    skipped_extrap: List[str] = []
    missing_subs: List[str] = []
    per_ep_entries: List[Dict[str, Any]] = []
    split_results: Dict[str, List[EpisodeEvaluationResult]] = {"train": [], "val": []}

    with ExitStack() as stack:
        shared_zf = (
            stack.enter_context(zipfile.ZipFile(descriptors[0].root_path, "r"))
            if (descriptors and descriptors[0].is_zip)
            else None
        )
        shared_frames = resolve_shared_scenario_frames(descriptors, share_scenario_origin, open_zf=shared_zf)

        for desc in selected:
            if not desc.has_ground_truth:
                skipped_extrap.append(desc.episode_id)
                continue

            sub_xlsx = sub_root / desc.submission_filename
            if not sub_xlsx.is_file():
                csv_alt = sub_xlsx.with_suffix(".csv")
                if csv_alt.is_file():
                    sub_xlsx = csv_alt
                elif skip_missing_submissions:
                    missing_subs.append(desc.episode_id)
                    continue
                else:
                    raise FileNotFoundError(
                        f"Missing submission workbook for labeled episode {desc.display_name}: {sub_xlsx}"
                    )

            zf = shared_zf if (desc.is_zip and shared_zf is not None) else None
            ep = ingest_episode(
                desc,
                mode="train",
                frame=shared_frames.get(desc.scenario_id),
                _open_zf=zf,
            )

            if time_interpolated is None:
                sub_ts_probe, _, _ = _load_submission_xlsx_with_diagnostics(sub_xlsx, ep.frame)
                eff_interp = _detect_is_100ms_grid(sub_ts_probe) if sub_ts_probe else False
            else:
                eff_interp = bool(time_interpolated)

            ev_res = evaluate_episode_and_sweeps(
                tracks_xlsx=sub_xlsx,
                gt_tracks=ep.non_empty_gt_tracks,
                frame=ep.frame,
                time_interpolated=eff_interp,
                operating_conf_threshold=operating_conf_threshold,
                mot_gate_m=mot_gate_m,
                gospa_c=gospa_c,
                gospa_p=gospa_p,
                platform_class_map=platform_class_map,
                platform_metadata_map=platform_metadata_map,
                episode_id=desc.episode_id,
                scenario_id=desc.scenario_id,
                iteration_id=desc.iteration_id,
            )

            split_key = "val" if desc.episode_id in val_ids else "train"
            split_results[split_key].append(ev_res)

            sweeps_dir = target_out / "sweeps" / split_key
            write_sweep_or_summary_table(
                ev_res.conf_sweep_df,
                sweeps_dir / f"{desc.episode_id}_threshold_sweep_confidence",
            )
            write_sweep_or_summary_table(
                ev_res.gate_sweep_df,
                sweeps_dir / f"{desc.episode_id}_threshold_sweep_gate",
            )

            ep_eval_path = target_out / f"{desc.episode_id}.eval.json"
            ep_eval_path.write_text(json.dumps(ev_res.to_dict(), indent=2), encoding="utf-8")

            rep = ev_res.report
            cm = rep["clear_mot"]
            n1_blk = rep["covariance_nees"]["nees_3d_subsampled_1hz"]
            per_ep_entries.append(
                {
                    "split": "validation" if split_key == "val" else "train",
                    "episode_id": desc.episode_id,
                    "scenario_id": desc.scenario_id,
                    "iteration_id": desc.iteration_id,
                    "interpolation_mode": ev_res.interpolation_mode,
                    "mean_gospa_m": rep["gospa"]["mean_gospa_m"],
                    "MOTA": cm["MOTA"],
                    "MOTP_m": cm["MOTP_m"],
                    "precision": cm["precision"],
                    "recall": cm["recall"],
                    "f1": cm["f1"],
                    "AP": cm["AP"],
                    "ID_switches": cm["ID_switches"],
                    "mean_nees_3d_1hz": n1_blk.get("mean_nees"),
                    "classification_macro_f1": rep["attributes"]["classification"]["macro_f1"],
                }
            )

    # Emit split-structured performance_summary.{json,csv,md} & global split sweep tables
    splits_payload: Dict[str, Any] = {}
    flat_rows: List[Dict[str, Any]] = []
    for split_key in ("train", "val"):
        res_list = split_results[split_key]
        if not res_list:
            continue
        display_split = "validation" if split_key == "val" else "train"
        split_sum = aggregate_split_evaluations(res_list, display_split)
        split_dict = split_sum.to_dict()
        splits_payload[display_split] = split_dict

        for ep_row in split_sum.per_episode:
            flat_rows.append({"split": display_split, "scope": ep_row.get("episode_id", "episode"), **ep_row})
        flat_rows.append({"split": display_split, "scope": "GLOBAL", **split_sum.global_summary})

        sweeps_dir = target_out / "sweeps" / split_key
        write_sweep_or_summary_table(
            split_sum.conf_sweep_df,
            sweeps_dir / f"{display_split}_global_threshold_sweep_confidence",
        )
        write_sweep_or_summary_table(
            split_sum.gate_sweep_df,
            sweeps_dir / f"{display_split}_global_threshold_sweep_gate",
        )

    perf_summary_payload = {
        "splits": splits_payload,
        "evaluated_episodes": len(per_ep_entries),
        "skipped_unlabeled_test_episodes": skipped_extrap,
        "missing_submissions": missing_subs,
        "episodes": per_ep_entries,
    }
    (target_out / "performance_summary.json").write_text(
        json.dumps(perf_summary_payload, indent=2),
        encoding="utf-8",
    )
    if flat_rows:
        df_sum = pd.DataFrame(flat_rows)
        _, md_path = write_sweep_or_summary_table(df_sum, target_out / "performance_summary")
        if print_console_summary:
            print(f"\n=== Performance Summary ({md_path.name}) ===")
            print(md_path.read_text(encoding="utf-8"))

    # Pool all evaluated episodes together for legacy campaign_evaluation_summary.json compatibility
    all_eval_results = split_results["train"] + split_results["val"]
    all_pooled = aggregate_split_evaluations(all_eval_results, "all_labeled")
    glob = all_pooled.global_summary

    campaign_summary = {
        "evaluated_episodes": len(per_ep_entries),
        "skipped_extrapolation_episodes": skipped_extrap,
        "missing_submissions": missing_subs,
        "splits": splits_payload,
        "campaign_metrics": {
            "mean_gospa_m": glob.get("mean_GOSPA_m"),
            "pooled_MOTA": glob.get("MOTA"),
            "pooled_MOTP_m": glob.get("MOTP_3d_m"),
            "pooled_precision": glob.get("Precision"),
            "pooled_recall": glob.get("Recall"),
            "pooled_F1": glob.get("F1"),
            "pooled_AP": glob.get("AP"),
            "total_ID_switches": glob.get("ID_switches", 0),
            "pooled_nees_3d_1hz": glob.get("mean_nees_3d"),
            "mean_classification_macro_f1": glob.get("classification_macro_f1"),
            "mean_identity_macro_f1": glob.get("identity_macro_f1"),
        },
        "episodes": per_ep_entries,
    }
    (target_out / "campaign_evaluation_summary.json").write_text(
        json.dumps(campaign_summary, indent=2),
        encoding="utf-8",
    )
    return campaign_summary


# ---------------------------------------------------------------------------
# Standalone CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4 (v3.0): C-UAS Native & 100 ms Grid Evaluator, Threshold Sweeps & Split Analytics"
    )
    parser.add_argument(
        "--submission",
        required=True,
        help="Path to scenario_<N>_iteration_<M>.xlsx/.csv or directory of track workbooks",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to multi-episode campaign root/.zip or single-episode archive with GroundTruthData/",
    )
    parser.add_argument("--out", default=None, help="Optional JSON file path (single episode) or output directory")
    parser.add_argument("--scenario", type=int, default=None, help="Optional Scenario <N> selector")
    parser.add_argument("--iteration", type=int, default=None, help="Optional Iteration <M> selector")
    parser.add_argument(
        "--time-interpolation",
        action="store_true",
        default=False,
        help="Evaluate on authoritative 100 ms UTC grid (default: native event-timestamp evaluation)",
    )
    parser.add_argument(
        "--auto-detect-grid",
        action="store_true",
        default=False,
        help="Automatically infer native vs. 100 ms grid mode from workbook timestamps",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.30,
        help="Operating identification confidence threshold tau_conf* (default: 0.30)",
    )
    parser.add_argument("--val-ratio", type=float, default=0.25, help="Validation holdout ratio in directory mode")
    parser.add_argument(
        "--val-episodes",
        default=None,
        help="Optional comma-separated validation episode IDs in directory mode",
    )
    parser.add_argument("--split-seed", type=int, default=42, help="Deterministic train/val split seed")
    parser.add_argument(
        "--share-scenario-origin",
        action="store_true",
        help="Use shared Scenario <N> LocalNEUFrame origin from earliest Iteration",
    )
    parser.add_argument(
        "--skip-missing-submissions",
        action="store_true",
        help="In directory mode, skip labeled episodes without a matching workbook",
    )
    parser.add_argument("--gospa-c", type=float, default=50.0, help="GOSPA cutoff distance in meters")
    parser.add_argument("--gospa-p", type=float, default=2.0, help="GOSPA order p")
    parser.add_argument("--mot-gate", type=float, default=50.0, help="Association gate threshold in meters")
    parser.add_argument("--platform-map", default=None, help="Optional JSON mapping drone_name -> classification")
    parser.add_argument(
        "--metadata-map", default=None, help="Optional JSON mapping drone_name -> Table C.4 metadata dict"
    )
    args = parser.parse_args()

    platform_map = json.loads(Path(args.platform_map).read_text(encoding="utf-8")) if args.platform_map else None
    metadata_map = json.loads(Path(args.metadata_map).read_text(encoding="utf-8")) if args.metadata_map else None
    interp_arg: Optional[bool] = None if args.auto_detect_grid else bool(args.time_interpolation)
    explicit_val_eps = (
        [tok.strip() for tok in args.val_episodes.split(",") if tok.strip()] if args.val_episodes else None
    )

    sub_path = Path(args.submission)
    if sub_path.is_dir():
        summary = evaluate_campaign_directory(
            submission_dir=sub_path,
            input_archive=args.input,
            out_dir=args.out,
            scenario_id=args.scenario,
            iteration_id=args.iteration,
            share_scenario_origin=args.share_scenario_origin,
            skip_missing_submissions=args.skip_missing_submissions,
            time_interpolated=interp_arg,
            operating_conf_threshold=args.conf_threshold,
            val_ratio=args.val_ratio,
            val_episodes=explicit_val_eps,
            split_seed=args.split_seed,
            gospa_c=args.gospa_c,
            gospa_p=args.gospa_p,
            mot_gate_m=args.mot_gate,
            platform_class_map=platform_map,
            platform_metadata_map=metadata_map,
            print_console_summary=True,
        )
        print(json.dumps(summary["campaign_metrics"], indent=2))
        return

    descriptors = discover_episodes(args.input, allow_single_episode_fallback=True)
    desc = resolve_episode_descriptor(
        descriptors,
        sub_path,
        scenario_id=args.scenario,
        iteration_id=args.iteration,
    )
    if not desc.has_ground_truth:
        raise ValueError(
            f"Cannot evaluate {desc.display_name}: episode has no GroundTruthData/ (unlabeled test episode)."
        )

    with ExitStack() as stack:
        shared_zf = stack.enter_context(zipfile.ZipFile(desc.root_path, "r")) if desc.is_zip else None
        shared_frames = resolve_shared_scenario_frames(descriptors, args.share_scenario_origin, open_zf=shared_zf)
        ep = ingest_episode(
            desc,
            mode="train",
            frame=shared_frames.get(desc.scenario_id),
            _open_zf=shared_zf,
        )

    if not ep.non_empty_gt_tracks:
        raise ValueError(f"No valid GroundTruthData rows found in {desc.display_name}.")

    if interp_arg is None:
        sub_ts_probe, _, _ = _load_submission_xlsx_with_diagnostics(sub_path, ep.frame)
        eff_interp = _detect_is_100ms_grid(sub_ts_probe) if sub_ts_probe else False
    else:
        eff_interp = interp_arg

    ev_res = evaluate_episode_and_sweeps(
        tracks_xlsx=sub_path,
        gt_tracks=ep.non_empty_gt_tracks,
        frame=ep.frame,
        time_interpolated=eff_interp,
        operating_conf_threshold=args.conf_threshold,
        mot_gate_m=args.mot_gate,
        gospa_c=args.gospa_c,
        gospa_p=args.gospa_p,
        platform_class_map=platform_map,
        platform_metadata_map=metadata_map,
        episode_id=desc.episode_id,
        scenario_id=desc.scenario_id,
        iteration_id=desc.iteration_id,
    )

    out_dir: Path
    if args.out:
        out_target = Path(args.out)
        if out_target.suffix.lower() == ".json":
            out_json = out_target
            out_dir = out_target.parent
        else:
            out_dir = out_target
            out_json = out_dir / f"{desc.episode_id}.eval.json"
    else:
        out_dir = sub_path.parent
        out_json = sub_path.with_suffix(".eval.json")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(ev_res.to_dict(), indent=2), encoding="utf-8")
    write_sweep_or_summary_table(
        ev_res.conf_sweep_df,
        out_dir / f"{desc.episode_id}_threshold_sweep_confidence",
    )
    write_sweep_or_summary_table(
        ev_res.gate_sweep_df,
        out_dir / f"{desc.episode_id}_threshold_sweep_gate",
    )

    df_single = pd.DataFrame([ev_res.summary])
    _, md_single = write_sweep_or_summary_table(df_single, out_dir / f"{desc.episode_id}_performance_summary")
    print(f"\n=== Episode Performance Summary ({desc.episode_id}) ===")
    print(md_single.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()