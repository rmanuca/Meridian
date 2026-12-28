from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union, cast
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from stage1.geo import LocalNEUFrame, ecef_to_neu_matrix
from stage1.ingest import (
    SENSOR_ID_ALIASES,
    discover_episodes,
    ingest_episode,
    iter_episode_csv_sources,
    normalize_columns,
    parse_sensor_filename,
)
from stage1.models import (
    CanonicalMeasurement,
    EpisodeDescriptor,
    GroundTruthTrack,
    IngestedEpisode,
    IngestionMode,
)
from stage2.preprocess import PreprocessConfig, _is_msl_datum, _resolve_geoid_undulation
import stage4.evaluate as s4_eval
from stage4.evaluate import (
    EvalTrackSample,
    _GTInterpolator,
    compute_target_neu_nees,
    load_submission_xlsx,
    resolve_episode_descriptor,
    resolve_shared_scenario_frames,
)

UNLABELED_GT_ANNOTATION = "Unlabeled Test Episode (GroundTruthData absent)"


def _normalize_plot_mode(mode: str) -> IngestionMode:
    m = mode.strip().lower()
    if m in ("train_val", "val", "train"):
        return cast(IngestionMode, "train")
    if m == "test":
        return cast(IngestionMode, "extrapolate")
    return cast(IngestionMode, m)


def _ingest_for_plot(
    desc: EpisodeDescriptor,
    mode: str,
    frame: Optional[LocalNEUFrame],
    open_zf: Optional[zipfile.ZipFile],
) -> IngestedEpisode:
    m_low = mode.strip().lower()
    if m_low == "test":
        try:
            return ingest_episode(desc, mode=cast(IngestionMode, "test"), frame=frame, _open_zf=open_zf)
        except (TypeError, ValueError):
            return ingest_episode(desc, mode=cast(IngestionMode, "extrapolate"), frame=frame, _open_zf=open_zf)
    norm_mode = _normalize_plot_mode(mode)
    return ingest_episode(desc, mode=norm_mode, frame=frame, _open_zf=open_zf)


def _detect_100ms_grid_timestamps(grid_ts: Sequence[int]) -> bool:
    fn = getattr(s4_eval, "_detect_is_100ms_grid", None)
    if callable(fn):
        return bool(fn(grid_ts))
    if len(grid_ts) < 10:
        return False
    diffs = np.diff(np.asarray(grid_ts[:200], dtype=np.int64))
    return bool(np.mean(np.abs(diffs - 100_000_000) <= 2_000_000) >= 0.80)


def _compute_ap_from_pr(recalls: Sequence[float], precisions: Sequence[float]) -> float:
    fn = getattr(s4_eval, "compute_average_precision", None)
    if callable(fn):
        return float(fn(recalls, precisions))
    r = np.asarray(recalls, dtype=np.float64)
    p = np.asarray(precisions, dtype=np.float64)
    valid = np.isfinite(r) & np.isfinite(p)
    if not np.any(valid):
        return 0.0
    r = np.clip(r[valid], 0.0, 1.0)
    p = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(r, kind="mergesort")
    mrec = np.concatenate(([0.0], r[order]))
    mpre = np.concatenate(([0.0], p[order]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(1, mrec.size):
        dr = mrec[i] - mrec[i - 1]
        if dr > 0.0:
            ap += dr * mpre[i]
    return float(np.clip(ap, 0.0, 1.0))


def _resolve_plot_geoid_undulation_m(
    submission_xlsx: Path,
    explicit_geoid_m: Optional[float],
) -> Optional[float]:
    """Inherit geoid_undulation_used_m from adjacent .stage2.json sidecar when not explicitly provided."""
    if explicit_geoid_m is not None:
        return float(explicit_geoid_m)
    sidecar = submission_xlsx.with_suffix(".stage2.json")
    if sidecar.is_file():
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            if data.get("geoid_resolution_source") == "disabled":
                return 0.0
            val = data.get("geoid_undulation_used_m")
            if val is not None and np.isfinite(float(val)):
                return float(val)
        except Exception:
            pass
    return None


def _load_static_sensor_sites(
    raw_datasets: Iterable[Tuple[str, str, pd.DataFrame]],
    frame: LocalNEUFrame,
    max_radius_m: float = 30_000.0,
    geoid_undulation_m: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Extract median scenario-origin NEU position per canonical sensor channel,
    applying MSL-to-WGS 84 geoid harmonization when sensor_location_datum is orthometric.
    """
    undulation_resolved: Optional[float] = geoid_undulation_m
    pooled_lla: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)

    for cat, basename, df in raw_datasets:
        if cat != "sensor" or df.empty:
            continue
        meta = parse_sensor_filename(basename)
        cmap = normalize_columns(df)
        if not {"sensor_location_x", "sensor_location_y"}.issubset(cmap):
            continue
        lon = pd.to_numeric(df[cmap["sensor_location_x"]], errors="coerce")
        lat = pd.to_numeric(df[cmap["sensor_location_y"]], errors="coerce")
        alt = (
            pd.to_numeric(df[cmap["sensor_location_z"]], errors="coerce")
            if "sensor_location_z" in cmap
            else pd.Series(frame.origin_alt_m, index=df.index)
        )
        valid = (
            lat.notna()
            & lon.notna()
            & (lat.abs() <= 90.0)
            & (lon.abs() <= 180.0)
            & ~((lat.abs() < 1e-6) & (lon.abs() < 1e-6))
        )
        if not valid.any():
            continue

        med_lat = float(lat[valid].median())
        med_lon = float(lon[valid].median())
        med_alt = float(alt[valid].median()) if alt[valid].notna().any() else frame.origin_alt_m

        if "sensor_location_datum" in cmap:
            d_vals = df.loc[valid, cmap["sensor_location_datum"]].dropna()
            if not d_vals.empty and _is_msl_datum(str(d_vals.iloc[0])):
                if undulation_resolved is None:
                    undulation_resolved, _ = _resolve_geoid_undulation(
                        frame, PreprocessConfig(geoid_undulation_m=None)
                    )
                med_alt += float(cast(float, undulation_resolved))

        key = f"{meta.team.strip().title()}_{meta.canonical_sensor_id}"
        pooled_lla[key].append((med_lat, med_lon, med_alt))

    sites: Dict[str, np.ndarray] = {}
    for key, triples in pooled_lla.items():
        arr = np.asarray(triples, dtype=np.float64)
        neu = frame.lla_to_neu(
            float(np.median(arr[:, 0])),
            float(np.median(arr[:, 1])),
            float(np.median(arr[:, 2])),
        )
        if np.all(np.isfinite(neu)) and float(np.hypot(neu[0], neu[1])) <= max_radius_m:
            sites[key] = neu
    return sites


def _extract_sites_from_measurements(
    measurements: Sequence[CanonicalMeasurement],
    frame: LocalNEUFrame,
    max_radius_m: float = 30_000.0,
    geoid_undulation_m: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    undulation_resolved: Optional[float] = geoid_undulation_m
    pooled_lla: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)

    for m in measurements:
        if m.sensor_lla.size != 3 or not np.all(np.isfinite(m.sensor_lla)):
            continue
        lat, lon, alt = float(m.sensor_lla[0]), float(m.sensor_lla[1]), float(m.sensor_lla[2])
        if abs(lat) > 90.0 or abs(lon) > 180.0 or (abs(lat) < 1e-6 and abs(lon) < 1e-6):
            continue
        if _is_msl_datum(m.sensor_datum) and not any(f.startswith("sensor_msl_to_wgs84") for f in m.preprocess_flags):
            if undulation_resolved is None:
                undulation_resolved, _ = _resolve_geoid_undulation(
                    frame, PreprocessConfig(geoid_undulation_m=None)
                )
            alt += float(cast(float, undulation_resolved))
        raw_id = (m.canonical_sensor_id or m.sensor_id).strip().upper()
        canon_id = SENSOR_ID_ALIASES.get(raw_id, raw_id)
        key = f"{m.team.strip().title()}_{canon_id}"
        pooled_lla[key].append((lat, lon, alt))

    sites: Dict[str, np.ndarray] = {}
    for key, triples in pooled_lla.items():
        arr = np.asarray(triples, dtype=np.float64)
        neu = frame.lla_to_neu(
            float(np.median(arr[:, 0])),
            float(np.median(arr[:, 1])),
            float(np.median(arr[:, 2])),
        )
        if np.all(np.isfinite(neu)) and float(np.hypot(neu[0], neu[1])) <= max_radius_m:
            sites[key] = neu
    return sites


def _insert_gap_breaks(
    t_s: np.ndarray,
    *series: np.ndarray,
    max_gap_s: float = 0.55,
) -> Tuple[np.ndarray, ...]:
    if t_s.size <= 1:
        return t_s, *series

    gap_indices = np.flatnonzero(np.diff(t_s) > max_gap_s)
    if gap_indices.size == 0:
        return t_s, *series

    t_parts: List[np.ndarray] = []
    s_parts: List[List[np.ndarray]] = [[] for _ in series]
    prev = 0
    for g_idx in gap_indices:
        end = int(g_idx) + 1
        t_mid = 0.5 * (t_s[g_idx] + t_s[end])
        t_parts.append(t_s[prev:end])
        t_parts.append(np.array([t_mid], dtype=np.float64))
        for k, arr in enumerate(series):
            s_parts[k].append(arr[prev:end])
            nan_row = np.full((1,) + arr.shape[1:], np.nan, dtype=np.float64)
            s_parts[k].append(nan_row)
        prev = end

    t_parts.append(t_s[prev:])
    for k, arr in enumerate(series):
        s_parts[k].append(arr[prev:])

    out_t = np.concatenate(t_parts, axis=0)
    out_s = [np.concatenate(parts, axis=0) for parts in s_parts]
    return out_t, *out_s


def _isolated_finite_mask(vals: np.ndarray) -> np.ndarray:
    """Identify finite points bordered on both sides by NaN or array boundaries so they render with markers."""
    fin = np.isfinite(vals)
    if vals.size == 0:
        return fin
    if vals.size == 1:
        return fin.copy()
    prev_fin = np.concatenate(([False], fin[:-1]))
    next_fin = np.concatenate((fin[1:], [False]))
    return fin & (~prev_fin) & (~next_fin)


def _ts_ns_to_mpl_dates(ts_ns: np.ndarray, mdates_mod: Any) -> np.ndarray:
    if ts_ns.size == 0:
        return np.empty(0, dtype=np.float64)
    dt_index = pd.to_datetime(ts_ns, unit="ns", utc=True)
    return np.asarray(mdates_mod.date2num(dt_index.to_pydatetime()), dtype=np.float64)


def _group_submission_by_uuid(
    grid_ts: List[int],
    by_ts: Dict[int, List[EvalTrackSample]],
    t0_ns: int,
) -> Dict[str, Dict[str, Any]]:
    raw: Dict[str, List[Tuple[int, float, EvalTrackSample]]] = defaultdict(list)
    for ts_ns in grid_ts:
        t_s = (ts_ns - t0_ns) * 1e-9
        for sample in by_ts.get(ts_ns, []):
            raw[sample.track_id].append((ts_ns, t_s, sample))

    tracks: Dict[str, Dict[str, Any]] = {}
    for uid, items in raw.items():
        items.sort(key=lambda tup: tup[0])
        dedup: List[Tuple[int, float, EvalTrackSample]] = []
        last_ts_ns: Optional[int] = None
        for ts_ns, t_s, sample in items:
            if ts_ns == last_ts_ns:
                dedup[-1] = (ts_ns, t_s, sample)
            else:
                dedup.append((ts_ns, t_s, sample))
                last_ts_ns = ts_ns

        cls_counts: Dict[str, int] = defaultdict(int)
        id_counts: Dict[str, int] = defaultdict(int)
        for _, _, smp in dedup:
            if smp.classification not in ("Unknown", "Not Applicable", ""):
                cls_counts[smp.classification] += 1
            if smp.identity not in ("Unknown", "Not Applicable", ""):
                id_counts[smp.identity] += 1

        disp_cls = (
            max(cls_counts.items(), key=lambda kv: kv[1])[0]
            if cls_counts
            else dedup[-1][2].classification
        )
        disp_id = (
            max(id_counts.items(), key=lambda kv: kv[1])[0]
            if id_counts
            else dedup[-1][2].identity
        )

        tracks[uid] = {
            "ts_ns": np.array([p[0] for p in dedup], dtype=np.int64),
            "t_s": np.array([p[1] for p in dedup], dtype=np.float64),
            "neu": np.vstack([p[2].pos_neu for p in dedup]),
            "alt_m": np.array([p[2].alt_m for p in dedup], dtype=np.float64),
            "lat_deg": np.array([p[2].lat_deg for p in dedup], dtype=np.float64),
            "lon_deg": np.array([p[2].lon_deg for p in dedup], dtype=np.float64),
            "cov_neu": np.stack([p[2].cov_target_neu for p in dedup], axis=0),
            "classification": disp_cls,
            "identity": disp_id,
            "label": f"{uid[:8]} ({disp_cls} | {disp_id})",
        }
    return tracks


def _resolve_effective_gap_break_s(
    is_100ms_grid: bool,
    fused_tracks: Dict[str, Dict[str, Any]],
    gap_break_s: Optional[float],
) -> float:
    """
    Prevent NaN line blanking on native ~1 Hz tracks when default 10 Hz gap_break_s=0.55 is passed,
    while honoring explicit caller overrides on 100 ms grids.
    """
    if is_100ms_grid:
        return float(gap_break_s) if gap_break_s is not None else 0.55

    per_track_dts: List[float] = []
    for td in fused_tracks.values():
        t_s = td["t_s"]
        if t_s.size >= 2:
            diffs = np.diff(t_s)
            pos_diffs = diffs[(diffs > 1e-3) & (diffs <= 12.0)]
            if pos_diffs.size > 0:
                per_track_dts.append(float(np.median(pos_diffs)))

    med_dt = float(np.median(per_track_dts)) if per_track_dts else 1.0
    adaptive_native_gap = max(5.5, 3.5 * med_dt)
    if gap_break_s is None or abs(float(gap_break_s) - 0.55) < 1e-6:
        return adaptive_native_gap
    return max(float(gap_break_s), 2.2 * med_dt)


def _cov_ellipse_params_east_north(
    cov_target_neu: np.ndarray,
    lat_deg: float,
    lon_deg: float,
    frame: LocalNEUFrame,
    conf_prob: float = 0.95,
) -> Optional[Tuple[float, float, float]]:
    if not np.all(np.isfinite(cov_target_neu)):
        return None

    R_target = ecef_to_neu_matrix(np.deg2rad(lat_deg), np.deg2rad(lon_deg))
    R_rel = R_target @ frame.rot_ecef_to_neu.T
    C_orig = R_rel.T @ cov_target_neu @ R_rel

    C_en = np.array(
        [[C_orig[1, 1], C_orig[1, 0]], [C_orig[0, 1], C_orig[0, 0]]],
        dtype=np.float64,
    )
    C_en = 0.5 * (C_en + C_en.T)
    eigvals, eigvecs = np.linalg.eigh(C_en)
    if float(np.min(eigvals)) < -1e-6:
        return None
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 1e-9)
    v_major = eigvecs[:, order[0]]

    chi2_scale = float(chi2.ppf(conf_prob, df=2))
    width = 2.0 * float(np.sqrt(chi2_scale * eigvals[0]))
    height = 2.0 * float(np.sqrt(chi2_scale * eigvals[1]))
    angle_deg = float(np.rad2deg(np.arctan2(v_major[1], v_major[0])))
    return width, height, angle_deg


def _build_active_track_intervals_ns(
    grid_ts: Sequence[int],
    by_ts: Dict[int, List[EvalTrackSample]],
    coast_horizon_ns: int = 5_000_000_000,
    tail_hold_ns: int = 500_000_000,
) -> List[Tuple[int, int]]:
    """
    Construct continuous non-coasted [t_start_ns, t_end_ns] intervals per track UUID
    (splitting whenever an inter-update gap exceeds coast_horizon_ns = 5.0 s).
    """
    ts_by_uid: Dict[str, List[int]] = defaultdict(list)
    for ts_ns in grid_ts:
        seen_at_ts: set[str] = set()
        for smp in by_ts.get(ts_ns, []):
            if smp.track_id not in seen_at_ts:
                ts_by_uid[smp.track_id].append(int(ts_ns))
                seen_at_ts.add(smp.track_id)

    intervals: List[Tuple[int, int]] = []
    for ts_list in ts_by_uid.values():
        if not ts_list:
            continue
        ts_sorted = sorted(ts_list)
        seg_start = ts_sorted[0]
        seg_prev = ts_sorted[0]
        for t_cur in ts_sorted[1:]:
            if t_cur - seg_prev <= coast_horizon_ns:
                seg_prev = t_cur
            else:
                intervals.append((seg_start, seg_prev + tail_hold_ns))
                seg_start = t_cur
                seg_prev = t_cur
        intervals.append((seg_start, seg_prev + tail_hold_ns))
    return intervals


def _compute_timeseries_diagnostics(
    grid_ts: List[int],
    by_ts: Dict[int, List[EvalTrackSample]],
    gt_tracks: List[GroundTruthTrack],
    t0_ns: int,
    gate_m: float = 50.0,
    *,
    fallback_end_ns: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    gt_interps = [_GTInterpolator(tr) for tr in gt_tracks if not tr.df.empty]
    is_100ms = _detect_100ms_grid_timestamps(grid_ts)

    if is_100ms:
        t_list: List[float] = []
        ts_ns_list: List[int] = []
        n_gt_list: List[int] = []
        n_est_list: List[int] = []
        err_list: List[float] = []
        nees_list: List[float] = []

        for ts_ns in grid_ts:
            active_neu, active_ecef = [], []
            for g in gt_interps:
                res = g.at(ts_ns)
                if res is not None:
                    neu, ecef = res
                    active_neu.append(neu)
                    active_ecef.append(ecef)

            ests = by_ts.get(ts_ns, [])
            ts_ns_list.append(int(ts_ns))
            t_list.append((ts_ns - t0_ns) * 1e-9)
            n_gt_list.append(len(active_neu))
            n_est_list.append(len(ests))

            if active_neu and ests:
                gt_m = np.vstack(active_neu)
                est_m = np.vstack([e.pos_neu for e in ests])
                dmat = np.linalg.norm(gt_m[:, None, :] - est_m[None, :, :], axis=-1)
                r_ind, c_ind = linear_sum_assignment(np.where(dmat <= gate_m, dmat, 1e6))
                errs, nees_vals = [], []
                for r, c in zip(r_ind, c_ind):
                    if dmat[r, c] <= gate_m:
                        errs.append(float(dmat[r, c]))
                        _, n3, _, _ = compute_target_neu_nees(ests[c], active_ecef[r])
                        if n3 is not None and np.isfinite(n3):
                            nees_vals.append(max(float(n3), 1e-4))
                err_list.append(float(np.mean(errs)) if errs else np.nan)
                nees_list.append(float(np.mean(nees_vals)) if nees_vals else np.nan)
            else:
                err_list.append(np.nan)
                nees_list.append(np.nan)

        return {
            "ts_ns": np.asarray(ts_ns_list, dtype=np.int64),
            "t_s": np.asarray(t_list, dtype=np.float64),
            "n_gt": np.asarray(n_gt_list, dtype=np.int64),
            "n_est": np.asarray(n_est_list, dtype=np.int64),
            "mean_err_m": np.asarray(err_list, dtype=np.float64),
            "mean_nees_3d": np.asarray(nees_list, dtype=np.float64),
        }

    # Native asynchronous scan mode:
    # 1. Build uniform 0.5 s diagnostic timeline so active non-coasted track cardinality
    #    (coast <= 5.0 s) does not jitter with single-sensor batch sizes.
    bounds_ns: List[int] = []
    if grid_ts:
        bounds_ns.extend([int(grid_ts[0]), int(grid_ts[-1])])
    for g in gt_interps:
        if g.ts_ns.size > 0:
            bounds_ns.extend([int(g.ts_ns[0]), int(g.ts_ns[-1])])
    if not bounds_ns:
        end_ns = int(fallback_end_ns) if fallback_end_ns is not None and fallback_end_ns > t0_ns else (t0_ns + int(6e10))
        bounds_ns = [int(t0_ns), end_ns]

    t_min_ns = min(bounds_ns)
    t_max_ns = max(max(bounds_ns), t_min_ns + 500_000_000)
    bin_step_ns = 500_000_000  # 0.5 s bins
    eval_ticks = np.arange(t_min_ns, t_max_ns + bin_step_ns // 2, bin_step_ns, dtype=np.int64)
    if eval_ticks.size == 0:
        eval_ticks = np.array([t_min_ns], dtype=np.int64)

    intervals = _build_active_track_intervals_ns(grid_ts, by_ts, coast_horizon_ns=5_000_000_000)
    iv_starts = np.asarray([iv[0] for iv in intervals], dtype=np.int64) if intervals else np.empty(0, dtype=np.int64)
    iv_ends = np.asarray([iv[1] for iv in intervals], dtype=np.int64) if intervals else np.empty(0, dtype=np.int64)

    n_bins = int(eval_ticks.size)
    n_gt_arr = np.zeros(n_bins, dtype=np.int64)
    n_est_arr = np.zeros(n_bins, dtype=np.int64)

    for b_idx, tk in enumerate(eval_ticks):
        tk_int = int(tk)
        n_gt_arr[b_idx] = sum(1 for g in gt_interps if g.at(tk_int) is not None)
        if iv_starts.size > 0:
            n_est_arr[b_idx] = int(np.sum((iv_starts <= tk_int) & (tk_int <= iv_ends)))

    # 2. Match each native scan emission at its exact timestamp ts_ns against interpolated GT
    #    (avoiding artificial stale-state coasting error) and pool into the nearest 0.5 s bin.
    bin_errs: Dict[int, List[float]] = defaultdict(list)
    bin_nees: Dict[int, List[float]] = defaultdict(list)

    if gt_interps and grid_ts:
        for ts_ns in grid_ts:
            ests = by_ts.get(ts_ns, [])
            if not ests:
                continue
            active_neu, active_ecef = [], []
            for g in gt_interps:
                res = g.at(ts_ns)
                if res is not None:
                    active_neu.append(res[0])
                    active_ecef.append(res[1])
            if not active_neu:
                continue

            gt_m = np.vstack(active_neu)
            est_m = np.vstack([e.pos_neu for e in ests])
            dmat = np.linalg.norm(gt_m[:, None, :] - est_m[None, :, :], axis=-1)
            r_ind, c_ind = linear_sum_assignment(np.where(dmat <= gate_m, dmat, 1e6))

            b_idx = int(np.clip(round((ts_ns - t_min_ns) / float(bin_step_ns)), 0, n_bins - 1))
            for r, c in zip(r_ind, c_ind):
                if dmat[r, c] <= gate_m:
                    bin_errs[b_idx].append(float(dmat[r, c]))
                    _, n3, _, _ = compute_target_neu_nees(ests[c], active_ecef[r])
                    if n3 is not None and np.isfinite(n3):
                        bin_nees[b_idx].append(max(float(n3), 1e-4))

    err_arr = np.full(n_bins, np.nan, dtype=np.float64)
    nees_arr = np.full(n_bins, np.nan, dtype=np.float64)
    for b_idx, vals in bin_errs.items():
        if vals:
            err_arr[b_idx] = float(np.mean(vals))
    for b_idx, vals in bin_nees.items():
        if vals:
            nees_arr[b_idx] = float(np.mean(vals))

    return {
        "ts_ns": eval_ticks,
        "t_s": (eval_ticks - t0_ns) * 1e-9,
        "n_gt": n_gt_arr,
        "n_est": n_est_arr,
        "mean_err_m": err_arr,
        "mean_nees_3d": nees_arr,
    }


def _safe_legend(ax: Any, **kwargs: Any) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles and labels:
        ax.legend(**kwargs)


# ---------------------------------------------------------------------------
# v3.0 Precision-Recall & Spatial/Angular Threshold Extension Plots
# ---------------------------------------------------------------------------


def plot_precision_recall_and_extensions(
    sweep_df: Union[pd.DataFrame, Sequence[Dict[str, Any]], str, Path],
    out_dir: str | Path,
    title_prefix: str = "",
    *,
    operating_conf_threshold: Optional[float] = None,
    show: bool = False,
) -> Tuple[Path, Path]:
    """
    v3.0 PR & Extension Curve Renderer (Functional Spec §4.2, §5.2, §6.4):
      - Saves `precision_recall_curve.png` (2-panel: PR curve with iso-F1 contours, AP, and
        tau* operating point + Precision/Recall/F1 vs. threshold tau) at 180 DPI.
      - Saves `threshold_extensions_spatial_angular.png` (4-panel: spatial position, vertical +
        twin-axis 3D NEES / 95% coverage, azimuth/3D LOS, and elevation/heading vs. tau) at 180 DPI.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if isinstance(sweep_df, (str, Path)):
        df = pd.read_csv(sweep_df)
    elif isinstance(sweep_df, pd.DataFrame):
        df = sweep_df.copy()
    else:
        df = pd.DataFrame(list(sweep_df))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pr_png = out_path / "precision_recall_curve.png"
    ext_png = out_path / "threshold_extensions_spatial_angular.png"

    if not df.empty and "threshold" in df.columns:
        df = df.sort_values("threshold", kind="mergesort").reset_index(drop=True)

    thr = pd.to_numeric(df["threshold"], errors="coerce").to_numpy(dtype=np.float64) if "threshold" in df else np.empty(0)
    prec = pd.to_numeric(df["precision"], errors="coerce").to_numpy(dtype=np.float64) if "precision" in df else np.empty(0)
    rec = pd.to_numeric(df["recall"], errors="coerce").to_numpy(dtype=np.float64) if "recall" in df else np.empty(0)
    f1 = pd.to_numeric(df["f1"], errors="coerce").to_numpy(dtype=np.float64) if "f1" in df else np.empty(0)

    is_conf_sweep = bool(thr.size == 0 or np.nanmax(thr) <= 1.0 + 1e-6)
    thr_xlabel = (
        "Identification Confidence Threshold τ_conf"
        if is_conf_sweep
        else "Spatial Association Gate Threshold τ_dist [m]"
    )

    ap_val = _compute_ap_from_pr(rec.tolist(), prec.tolist()) if thr.size > 0 else 0.0

    # Determine operating point index tau*
    op_idx: Optional[int] = None
    if thr.size > 0 and np.any(np.isfinite(thr)):
        if operating_conf_threshold is not None and np.isfinite(operating_conf_threshold):
            op_idx = int(np.nanargmin(np.abs(thr - float(operating_conf_threshold))))
        elif is_conf_sweep and np.any(np.isfinite(f1)):
            max_f1 = float(np.nanmax(f1))
            cand_idxs = np.flatnonzero(np.isfinite(f1) & (np.abs(f1 - max_f1) <= 1e-9))
            op_idx = int(cand_idxs[np.argmin(np.abs(thr[cand_idxs] - 0.30))])
        elif not is_conf_sweep:
            op_idx = int(np.nanargmin(np.abs(thr - 50.0)))

    # =========================================================================
    # Figure A: 2-Panel Precision-Recall Curve & P/R/F1 vs. Threshold
    # =========================================================================
    fig1, (ax_pr, ax_prf) = plt.subplots(1, 2, figsize=(14.5, 6.2))

    for f1_iso in (0.2, 0.4, 0.6, 0.8, 0.9):
        r_iso = np.linspace(f1_iso / 2.0 + 1e-3, 1.0, 250)
        denom = 2.0 * r_iso - f1_iso
        valid_iso = denom > 1e-4
        r_iso = r_iso[valid_iso]
        p_iso = (f1_iso * r_iso) / denom[valid_iso]
        mask_box = (p_iso >= 0.0) & (p_iso <= 1.02)
        if np.any(mask_box):
            ax_pr.plot(r_iso[mask_box], p_iso[mask_box], linestyle=":", linewidth=0.9, color="#b0b0b0", zorder=1)
            idx_lbl = int(np.argmin(np.abs(r_iso[mask_box] - 0.96)))
            ax_pr.annotate(
                f"F1={f1_iso:.1f}",
                (r_iso[mask_box][idx_lbl], p_iso[mask_box][idx_lbl]),
                fontsize=7.5,
                color="#888888",
            )

    valid_pr = np.isfinite(rec) & np.isfinite(prec)
    if np.any(valid_pr):
        order_r = np.argsort(rec[valid_pr], kind="mergesort")
        r_ord = rec[valid_pr][order_r]
        p_ord = prec[valid_pr][order_r]

        mrec = np.concatenate(([0.0], r_ord))
        mpre = np.concatenate(([0.0], p_ord))
        for i in range(mpre.size - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        ax_pr.fill_between(mrec, 0.0, mpre, step="pre", color="#1f77b4", alpha=0.12, label=f"Interp Envelope (AP={ap_val:.4f})")
        ax_pr.plot(r_ord, p_ord, "-o", color="#1f77b4", linewidth=1.8, markersize=4.5, zorder=4, label="Precision-Recall")

        if op_idx is not None and np.isfinite(rec[op_idx]) and np.isfinite(prec[op_idx]):
            tau_s = thr[op_idx]
            ax_pr.scatter(
                [rec[op_idx]],
                [prec[op_idx]],
                marker="*",
                s=190,
                color="#d62728",
                edgecolors="black",
                linewidths=0.8,
                zorder=6,
                label=f"τ*={tau_s:g} (P={prec[op_idx]:.3f}, R={rec[op_idx]:.3f}, F1={f1[op_idx]:.3f})",
            )
    else:
        ax_pr.text(0.5, 0.5, "No matched detections in sweep", transform=ax_pr.transAxes, ha="center", va="center")

    ax_pr.set_xlim(0.0, 1.03)
    ax_pr.set_ylim(0.0, 1.03)
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"Precision vs. Recall Curve (AP = {ap_val:.4f})")
    ax_pr.grid(True, linestyle=":", alpha=0.5)
    _safe_legend(ax_pr, loc="lower left", fontsize=8.0)

    if thr.size > 0 and np.any(np.isfinite(thr)):
        ax_prf.plot(thr, prec, "-o", markersize=3.8, linewidth=1.6, color="#1f77b4", label="Precision")
        ax_prf.plot(thr, rec, "-s", markersize=3.8, linewidth=1.6, color="#2ca02c", label="Recall")
        ax_prf.plot(thr, f1, "-^", markersize=4.2, linewidth=1.8, color="#ff7f0e", label="F1 Score")
        if op_idx is not None:
            ax_prf.axvline(
                thr[op_idx],
                linestyle="--",
                linewidth=1.3,
                color="#d62728",
                label=f"Operating τ* = {thr[op_idx]:g} (F1={f1[op_idx]:.3f})",
            )
    else:
        ax_prf.text(0.5, 0.5, "Empty threshold sweep", transform=ax_prf.transAxes, ha="center", va="center")

    ax_prf.set_ylim(0.0, 1.05)
    ax_prf.set_xlabel(thr_xlabel)
    ax_prf.set_ylabel("Metric Score")
    ax_prf.set_title("Precision, Recall & F1 vs. Threshold τ")
    ax_prf.grid(True, linestyle=":", alpha=0.5)
    _safe_legend(ax_prf, loc="best", fontsize=8.0)

    if title_prefix:
        fig1.suptitle(f"{title_prefix} — Precision-Recall & Threshold Sweep", fontsize=12.5, fontweight="bold")
        fig1.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    else:
        fig1.tight_layout()
    fig1.savefig(pr_png, dpi=180)
    if not show:
        plt.close(fig1)

    # =========================================================================
    # Figure B: 4-Panel Spatial & Angular Extensions vs. Threshold
    # =========================================================================
    fig2, axes = plt.subplots(2, 2, figsize=(16.0, 10.5), sharex=True)
    ax_pos, ax_vert = axes[0, 0], axes[0, 1]
    ax_az, ax_el = axes[1, 0], axes[1, 1]

    def _col_arr(col_name: str) -> np.ndarray:
        if col_name not in df.columns:
            return np.full(thr.shape, np.nan, dtype=np.float64)
        return pd.to_numeric(df[col_name], errors="coerce").to_numpy(dtype=np.float64)

    def _plot_series_list(
        ax: Any,
        specs: Sequence[Tuple[np.ndarray, str, str, str]],
    ) -> bool:
        plotted = False
        for vals, lbl, col, ls in specs:
            if vals.size == thr.size and np.any(np.isfinite(vals)):
                ax.plot(thr, vals, linestyle=ls, marker="o", markersize=3.2, linewidth=1.5, color=col, label=lbl)
                iso = _isolated_finite_mask(vals)
                if np.any(iso):
                    ax.scatter(thr[iso], vals[iso], s=18, color=col, zorder=5)
                plotted = True
        return plotted

    # Panel A: Spatial Position Extensions
    has_a = _plot_series_list(
        ax_pos,
        [
            (_col_arr("rmse_3d_m"), "RMSE_3D [m]", "#1f77b4", "-"),
            (_col_arr("p95_3d_m"), "P95_3D [m]", "#d62728", "--"),
            (_col_arr("rmse_2d_m"), "RMSE_2D_Horiz [m]", "#2ca02c", "-"),
            (_col_arr("rmse_slant_range_m"), "RMSE_SlantRange [m]", "#ff7f0e", "-."),
            (_col_arr("mean_3d_m"), "Mean_3D [m]", "#7f7f7f", ":"),
        ],
    )
    if op_idx is not None and thr.size > 0:
        ax_pos.axvline(thr[op_idx], linestyle="--", linewidth=1.0, color="#555555", alpha=0.6)
    if not has_a:
        ax_pos.text(0.5, 0.5, "No matched spatial samples", transform=ax_pos.transAxes, ha="center", va="center")
    ax_pos.set_ylabel("Position Error [m]")
    ax_pos.set_title("Panel A: Spatial Position Extensions vs. Threshold")
    ax_pos.grid(True, linestyle=":", alpha=0.5)
    _safe_legend(ax_pos, loc="best", fontsize=8.0)

    # Panel B: Vertical & Twin-Axis 3D NEES / 95% Coverage
    signed_v = _col_arr("signed_vert_bias_m")
    has_b_left = _plot_series_list(
        ax_vert,
        [
            (_col_arr("mae_vert_m"), "MAE_Vert [m]", "#1f77b4", "-"),
            (_col_arr("rmse_vert_m"), "RMSE_Vert [m]", "#2ca02c", "-"),
            (np.abs(signed_v), "|Signed_Vert_Bias| [m]", "#ff7f0e", "--"),
            (_col_arr("p95_vert_m"), "P95_Vert [m]", "#8c564b", ":"),
        ],
    )
    ax_vert_twin = ax_vert.twinx()
    nees_v = _col_arr("mean_nees_3d")
    cov95_v = _col_arr("cov95_empirical")
    has_b_right = False
    if nees_v.size == thr.size and np.any(np.isfinite(nees_v)):
        ax_vert_twin.plot(
            thr, nees_v, linestyle="-.", marker="s", markersize=3.2, linewidth=1.4, color="#9467bd", label="Mean_3D_NEES"
        )
        ax_vert_twin.axhline(3.0, linestyle=":", linewidth=0.9, color="#9467bd", alpha=0.65)
        has_b_right = True
    if cov95_v.size == thr.size and np.any(np.isfinite(cov95_v)):
        ax_vert_twin.plot(
            thr,
            cov95_v,
            linestyle=":",
            marker="^",
            markersize=3.4,
            linewidth=1.4,
            color="#d62728",
            label="95% Coverage [0–1]",
        )
        has_b_right = True
    if op_idx is not None and thr.size > 0:
        ax_vert.axvline(thr[op_idx], linestyle="--", linewidth=1.0, color="#555555", alpha=0.6)
    if not (has_b_left or has_b_right):
        ax_vert.text(0.5, 0.5, "No matched vertical/NEES samples", transform=ax_vert.transAxes, ha="center", va="center")
    ax_vert.set_ylabel("Vertical Error [m]")
    ax_vert_twin.set_ylabel("Mean 3D NEES / 95% Coverage")
    ax_vert.set_title("Panel B: Vertical & Uncertainty (NEES / 95% Cov) Extensions")
    ax_vert.grid(True, linestyle=":", alpha=0.5)
    h1, l1 = ax_vert.get_legend_handles_labels()
    h2, l2 = ax_vert_twin.get_legend_handles_labels()
    if h1 or h2:
        ax_vert.legend(h1 + h2, l1 + l2, loc="best", fontsize=7.8)

    # Panel C: Angular Azimuth Bearing & 3D LOS Extensions
    has_c = _plot_series_list(
        ax_az,
        [
            (_col_arr("mae_azimuth_deg"), "MAE_Azimuth [deg]", "#1f77b4", "-"),
            (_col_arr("rmse_azimuth_deg"), "RMSE_Azimuth [deg]", "#2ca02c", "-"),
            (_col_arr("p95_azimuth_deg"), "P95_Azimuth [deg]", "#d62728", "--"),
            (_col_arr("rmse_los_3d_deg"), "RMSE_3D_LOS [deg]", "#9467bd", "-."),
            (np.abs(_col_arr("signed_azimuth_bias_deg")), "|Azimuth_Bias| [deg]", "#7f7f7f", ":"),
        ],
    )
    if op_idx is not None and thr.size > 0:
        ax_az.axvline(thr[op_idx], linestyle="--", linewidth=1.0, color="#555555", alpha=0.6)
    if not has_c:
        ax_az.text(0.5, 0.5, "No matched angular bearing samples", transform=ax_az.transAxes, ha="center", va="center")
    ax_az.set_xlabel(thr_xlabel)
    ax_az.set_ylabel("Angular Error [deg]")
    ax_az.set_title("Panel C: Angular Bearing & 3D LOS Extensions vs. Threshold")
    ax_az.grid(True, linestyle=":", alpha=0.5)
    _safe_legend(ax_az, loc="best", fontsize=8.0)

    # Panel D: Angular Elevation & Velocity-Vector Heading Extensions
    has_d = _plot_series_list(
        ax_el,
        [
            (_col_arr("mae_elevation_deg"), "MAE_Elevation [deg]", "#1f77b4", "-"),
            (_col_arr("rmse_elevation_deg"), "RMSE_Elevation [deg]", "#2ca02c", "-"),
            (_col_arr("p95_elevation_deg"), "P95_Elevation [deg]", "#d62728", "--"),
            (_col_arr("mae_heading_deg"), "MAE_Heading (≥2 m/s) [deg]", "#ff7f0e", "-."),
        ],
    )
    if op_idx is not None and thr.size > 0:
        ax_el.axvline(thr[op_idx], linestyle="--", linewidth=1.0, color="#555555", alpha=0.6)
    if not has_d:
        ax_el.text(
            0.5,
            0.5,
            "No matched elevation/heading samples",
            transform=ax_el.transAxes,
            ha="center",
            va="center",
        )
    ax_el.set_xlabel(thr_xlabel)
    ax_el.set_ylabel("Angular Error [deg]")
    ax_el.set_title("Panel D: Angular Elevation & Heading Extensions vs. Threshold")
    ax_el.grid(True, linestyle=":", alpha=0.5)
    _safe_legend(ax_el, loc="best", fontsize=8.0)

    if title_prefix:
        fig2.suptitle(
            f"{title_prefix} — Spatial & Angular Extensions vs. Threshold τ",
            fontsize=12.5,
            fontweight="bold",
        )
        fig2.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    else:
        fig2.tight_layout()
    fig2.savefig(ext_png, dpi=180)
    if not show:
        plt.close(fig2)

    print(f"Saved: {pr_png}")
    print(f"Saved: {ext_png}")
    if show:
        plt.show()
    return pr_png, ext_png


# ---------------------------------------------------------------------------
# v3.0 Ground-Truth vs. Identified Trajectory & Diagnostics Plots
# ---------------------------------------------------------------------------


def _render_episode_trajectory_and_diagnostic_figures(
    tracks_xlsx: Path,
    episode: IngestedEpisode,
    sensor_sites: Dict[str, np.ndarray],
    out_dir: Path,
    *,
    compare_xlsx: Optional[str | Path] = None,
    ellipse_step_s: float = 3.0,
    ellipse_conf: float = 0.95,
    max_ellipse_radius_m: float = 250.0,
    max_legend_tracks: int = 10,
    gap_break_s: Optional[float] = None,
    show: bool = False,
) -> Tuple[Path, Path]:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    frame = episode.frame
    ep_mode = str(getattr(episode, "mode", "auto")).strip().lower()
    raw_gts = list(
        getattr(episode, "non_empty_gt_tracks", None)
        or [g for g in getattr(episode, "gt_tracks", ()) if not g.df.empty]
    )
    non_empty_gts = [] if ep_mode in ("test", "extrapolate") else raw_gts
    has_gt = len(non_empty_gts) > 0

    grid_ts, by_ts = load_submission_xlsx(tracks_xlsx, frame)
    is_100ms_grid = _detect_100ms_grid_timestamps(grid_ts)

    meas_ts = [int(m.timestamp_ns) for m in getattr(episode, "measurements", ()) if hasattr(m, "timestamp_ns")]
    if grid_ts:
        t0_ns = int(grid_ts[0])
        t_end_fallback_ns = int(grid_ts[-1])
    elif non_empty_gts:
        t0_ns = min(int(g.df["timestamp_ns"].iloc[0]) for g in non_empty_gts)
        t_end_fallback_ns = max(int(g.df["timestamp_ns"].iloc[-1]) for g in non_empty_gts)
    elif meas_ts:
        t0_ns = min(meas_ts)
        t_end_fallback_ns = max(meas_ts)
    else:
        t0_ns = 1_700_000_000_000_000_000  # Fallback reference UTC epoch when completely empty
        t_end_fallback_ns = t0_ns + 60_000_000_000

    fused_tracks = _group_submission_by_uuid(grid_ts, by_ts, t0_ns)
    eff_gap_break_s = _resolve_effective_gap_break_s(is_100ms_grid, fused_tracks, gap_break_s)

    mode_badge = "test" if not has_gt else ("100ms_grid" if is_100ms_grid else "native")
    ep_prefix = f"[{episode.display_name} | {mode_badge}] "
    utc_date_str = pd.Timestamp(t0_ns, tz="UTC").strftime("%Y-%m-%d UTC")

    out_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Figure 1 (2x2): Side-by-Side Unoccluded GT vs. Identified + Overlay + UTC Altitude
    # =========================================================================
    fig, axes_grid = plt.subplots(2, 2, figsize=(18.0, 12.5))
    ax_gt, ax_id = axes_grid[0, 0], axes_grid[0, 1]
    ax_ov, ax_alt = axes_grid[1, 0], axes_grid[1, 1]

    if sensor_sites:
        s_pts = np.vstack(list(sensor_sites.values()))
        for ax_plan in (ax_gt, ax_id, ax_ov):
            ax_plan.scatter(
                s_pts[:, 1], s_pts[:, 0], marker="^", s=45, c="#444444", zorder=2, label="Sensor Sites"
            )

    all_east: List[np.ndarray] = []
    all_north: List[np.ndarray] = []
    if sensor_sites:
        s_pts = np.vstack(list(sensor_sites.values()))
        all_east.append(s_pts[:, 1])
        all_north.append(s_pts[:, 0])

    # Render Ground-Truth trajectories on ax_gt (unoccluded) and ax_ov (overlay) + ax_alt (UTC)
    blue_shades = ["#0b5ed7", "#0dcaf0", "#3d8bfd", "#084298"]
    red_shades = ["#dc3545", "#fd7e14", "#b02a37", "#e35d6a", "#a52834"]
    b_i = r_i = 0

    if has_gt:
        for gt in non_empty_gts:
            ts_ns_gt = gt.df["timestamp_ns"].to_numpy(dtype=np.int64)
            t_s_gt = (ts_ns_gt - t0_ns) * 1e-9
            t_num_gt = _ts_ns_to_mpl_dates(ts_ns_gt, mdates)
            n_m = gt.df["n_m"].to_numpy(dtype=np.float64)
            e_m = gt.df["e_m"].to_numpy(dtype=np.float64)
            alt_m = gt.df["geo_altitude_m"].to_numpy(dtype=np.float64)

            fin_en = np.isfinite(e_m) & np.isfinite(n_m)
            if np.any(fin_en):
                all_east.append(e_m[fin_en])
                all_north.append(n_m[fin_en])

            _, t_num_p, e_gt_p, n_gt_p, alt_gt_p = _insert_gap_breaks(
                t_s_gt, t_num_gt, e_m, n_m, alt_m, max_gap_s=2.0
            )
            # Fill monotonic date midpoints where NaNs were inserted into t_num_p
            nan_t = ~np.isfinite(t_num_p)
            if np.any(nan_t) and t_num_p.size >= 3:
                idx_nan = np.flatnonzero(nan_t)
                for ni in idx_nan:
                    if 0 < ni < t_num_p.size - 1:
                        t_num_p[ni] = 0.5 * (t_num_p[ni - 1] + t_num_p[ni + 1])

            if gt.team.upper() == "BLUE":
                col = blue_shades[b_i % len(blue_shades)]
                b_i += 1
            else:
                col = red_shades[r_i % len(red_shades)]
                r_i += 1

            lbl = f"GT {gt.team.upper()}: {gt.drone_name}"
            for ax_target, lw in ((ax_gt, 2.0), (ax_ov, 1.75)):
                ax_target.plot(e_gt_p, n_gt_p, linestyle="--", linewidth=lw, color=col, alpha=0.88, label=lbl, zorder=3)
                iso_gt = _isolated_finite_mask(e_gt_p)
                if np.any(iso_gt):
                    ax_target.scatter(e_gt_p[iso_gt], n_gt_p[iso_gt], s=18, color=col, zorder=4)

            valid_start = np.flatnonzero(fin_en)
            if valid_start.size > 0:
                s0 = int(valid_start[0])
                for ax_target in (ax_gt, ax_ov):
                    ax_target.scatter([e_m[s0]], [n_m[s0]], marker="o", s=30, color=col, zorder=4)
                    ax_target.annotate(
                        gt.drone_name,
                        (e_m[s0], n_m[s0]),
                        fontsize=8,
                        color=col,
                        xytext=(4, 4),
                        textcoords="offset points",
                    )

            ax_alt.plot(t_num_p, alt_gt_p, linestyle="--", linewidth=1.6, color=col, alpha=0.88, label=lbl)
            iso_alt_gt = _isolated_finite_mask(alt_gt_p)
            if np.any(iso_alt_gt):
                ax_alt.scatter(t_num_p[iso_alt_gt], alt_gt_p[iso_alt_gt], s=16, color=col, zorder=4)
    else:
        ax_gt.text(
            0.5,
            0.5,
            UNLABELED_GT_ANNOTATION,
            transform=ax_gt.transAxes,
            ha="center",
            va="center",
            fontsize=11,
            color="#555555",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8f9fa", "edgecolor": "#cccccc"},
        )

    # Render Identified trajectories on ax_id (unoccluded), ax_ov (overlay), and ax_alt (UTC)
    cmap = plt.get_cmap("tab10")
    sorted_tracks = sorted(fused_tracks.items(), key=lambda kv: -kv[1]["t_s"].size)
    if sorted_tracks:
        for idx, (_, td) in enumerate(sorted_tracks):
            col = cmap(idx % 10)
            ts_ns_tr = td["ts_ns"]
            t_s = td["t_s"]
            t_num = _ts_ns_to_mpl_dates(ts_ns_tr, mdates)
            e_m = td["neu"][:, 1]
            n_m = td["neu"][:, 0]
            alt_m = td["alt_m"]
            c_uu = td["cov_neu"][:, 2, 2]
            sig_u = np.where(np.isfinite(c_uu) & (c_uu >= 0.0), np.sqrt(np.maximum(c_uu, 0.0)), np.nan)

            fin_en = np.isfinite(e_m) & np.isfinite(n_m)
            if np.any(fin_en):
                all_east.append(e_m[fin_en])
                all_north.append(n_m[fin_en])

            _, t_num_p, e_p, n_p, alt_p, sigu_p = _insert_gap_breaks(
                t_s, t_num, e_m, n_m, alt_m, sig_u, max_gap_s=eff_gap_break_s
            )
            nan_t = ~np.isfinite(t_num_p)
            if np.any(nan_t) and t_num_p.size >= 3:
                for ni in np.flatnonzero(nan_t):
                    if 0 < ni < t_num_p.size - 1:
                        t_num_p[ni] = 0.5 * (t_num_p[ni - 1] + t_num_p[ni + 1])

            track_lbl = f"Track {td['label']}" if idx < max_legend_tracks else None
            iso_xy = _isolated_finite_mask(e_p)

            for ax_target in (ax_id, ax_ov):
                ax_target.plot(e_p, n_p, linestyle="-", linewidth=1.65, color=col, alpha=0.95, label=track_lbl, zorder=5)
                if np.any(iso_xy):
                    ax_target.scatter(e_p[iso_xy], n_p[iso_xy], s=18, color=col, alpha=0.95, zorder=6)

            ax_alt.plot(t_num_p, alt_p, linestyle="-", linewidth=1.55, color=col, alpha=0.95, label=track_lbl)
            iso_alt = _isolated_finite_mask(alt_p)
            if np.any(iso_alt):
                ax_alt.scatter(t_num_p[iso_alt], alt_p[iso_alt], s=16, color=col, alpha=0.95, zorder=5)

            if np.any(np.isfinite(sigu_p)):
                ax_alt.fill_between(
                    t_num_p,
                    alt_p - 1.96 * sigu_p,
                    alt_p + 1.96 * sigu_p,
                    color=col,
                    alpha=0.14,
                )

            last_t = -1e9
            for k in range(t_s.size):
                if t_s[k] - last_t < ellipse_step_s:
                    continue
                params = _cov_ellipse_params_east_north(
                    td["cov_neu"][k], td["lat_deg"][k], td["lon_deg"][k], frame, conf_prob=ellipse_conf
                )
                if params is None:
                    continue
                w, h, ang = params
                if max(w, h) * 0.5 <= max_ellipse_radius_m:
                    for ax_target in (ax_id, ax_ov):
                        ell = Ellipse(
                            xy=(e_m[k], n_m[k]),
                            width=w,
                            height=h,
                            angle=ang,
                            edgecolor=col,
                            facecolor=col,
                            alpha=0.18,
                            linewidth=0.9,
                            zorder=4,
                        )
                        ax_target.add_patch(ell)
                    last_t = t_s[k]
    else:
        for ax_empty in (ax_id, ax_ov if not has_gt else None):
            if ax_empty is not None:
                ax_empty.text(
                    0.5,
                    0.5,
                    "No confirmed tracks emitted",
                    transform=ax_empty.transAxes,
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    color="#666666",
                )

    # Harmonize 2D NEU spatial axis limits across GT, Identified, and Overlay panels
    if all_east and all_north:
        e_cat = np.concatenate(all_east)
        n_cat = np.concatenate(all_north)
        if e_cat.size > 0 and n_cat.size > 0:
            e_min, e_max = float(np.min(e_cat)), float(np.max(e_cat))
            n_min, n_max = float(np.min(n_cat)), float(np.max(n_cat))
            span = max(e_max - e_min, n_max - n_min, 100.0)
            pad = 0.08 * span
            e_mid = 0.5 * (e_min + e_max)
            n_mid = 0.5 * (n_min + n_max)
            half = 0.5 * span + pad
            for ax_plan in (ax_gt, ax_id, ax_ov):
                ax_plan.set_xlim(e_mid - half, e_mid + half)
                ax_plan.set_ylim(n_mid - half, n_mid + half)
                ax_plan.set_aspect("equal", adjustable="box")

    ax_gt.set_title(f"{ep_prefix}Ground-Truth Dronetag Trajectories (2D NEU)")
    ax_id.set_title(f"{ep_prefix}Identified Trajectories & {int(ellipse_conf * 100)}% Ellipses (2D NEU)")
    ax_ov.set_title(
        f"{ep_prefix}Ground-Truth vs. Identified Overlay"
        if has_gt
        else f"{ep_prefix}Identified Trajectories & Sensor Sites"
    )
    for ax_plan in (ax_gt, ax_id, ax_ov):
        ax_plan.set_xlabel("East [m] (Scenario Origin NEU)")
        ax_plan.set_ylabel("North [m] (Scenario Origin NEU)")
        ax_plan.grid(True, linestyle=":", alpha=0.5)
        _safe_legend(ax_plan, loc="best", fontsize=7.5, ncol=2)

    if not has_gt and not sorted_tracks:
        t_bounds_num = _ts_ns_to_mpl_dates(np.array([t0_ns, t_end_fallback_ns], dtype=np.int64), mdates)
        ax_alt.set_xlim(float(t_bounds_num[0]), float(t_bounds_num[1]))
        ax_alt.text(
            0.5,
            0.5,
            "No ground-truth or confirmed track altitudes to display",
            transform=ax_alt.transAxes,
            ha="center",
            va="center",
            fontsize=10,
            color="#666666",
        )

    ax_alt.xaxis_date()
    span_s = max((t_end_fallback_ns - t0_ns) * 1e-9, 1.0)
    time_fmt = "%H:%M:%S" if span_s >= 10.0 else "%H:%M:%S.%f"
    ax_alt.xaxis.set_major_formatter(mdates.DateFormatter(time_fmt))
    for lbl_tick in ax_alt.get_xticklabels():
        lbl_tick.set_rotation(20)
        lbl_tick.set_horizontalalignment("right")

    ax_alt.set_title(f"{ep_prefix}WGS 84 Ellipsoidal Altitude vs. UTC Time (±1.96σ_u Shaded)")
    ax_alt.set_xlabel(f"UTC Time [{utc_date_str}]")
    ax_alt.set_ylabel("Altitude [m] (Height above WGS 84 Ellipsoid)")
    ax_alt.grid(True, linestyle=":", alpha=0.5)
    _safe_legend(ax_alt, loc="best", fontsize=7.5, ncol=2)

    fig.tight_layout()
    fig1_path = out_dir / "trajectories_gt_vs_identified.png"
    fig.savefig(fig1_path, dpi=180)
    if not show:
        plt.close(fig)
    print(f"Saved: {fig1_path}")

    # =========================================================================
    # Figure 2: Active Cardinality, Matched 3D Localization Error & 3D NEES
    # =========================================================================
    diag_primary = _compute_timeseries_diagnostics(
        grid_ts,
        by_ts,
        non_empty_gts,
        t0_ns,
        fallback_end_ns=t_end_fallback_ns,
    )
    diag_cmp = None
    if compare_xlsx:
        cmp_ts, cmp_by_ts = load_submission_xlsx(compare_xlsx, frame)
        diag_cmp = _compute_timeseries_diagnostics(
            cmp_ts,
            cmp_by_ts,
            non_empty_gts,
            t0_ns,
            fallback_end_ns=t_end_fallback_ns,
        )

    fig2, axes = plt.subplots(3, 1, figsize=(13.5, 9.2), sharex=True)
    t_diag_num = _ts_ns_to_mpl_dates(diag_primary["ts_ns"], mdates)

    if t_diag_num.size > 0:
        if has_gt:
            axes[0].step(
                t_diag_num,
                diag_primary["n_gt"],
                where="post",
                linestyle="--",
                color="black",
                linewidth=1.6,
                label="Ground Truth Active UAVs",
            )
        axes[0].step(
            t_diag_num,
            diag_primary["n_est"],
            where="post",
            color="#1f77b4",
            linewidth=1.4,
            label=tracks_xlsx.name,
        )
    if diag_cmp is not None and diag_cmp["ts_ns"].size > 0:
        t_cmp_num = _ts_ns_to_mpl_dates(diag_cmp["ts_ns"], mdates)
        axes[0].step(
            t_cmp_num,
            diag_cmp["n_est"],
            where="post",
            color="#2ca02c",
            linewidth=1.3,
            alpha=0.85,
            label=Path(compare_xlsx).name,
        )
    axes[0].set_ylabel("Active Tracks")
    axes[0].set_title(
        f"{ep_prefix}Active Cardinality, Matched 3D Error & 3D NEES Calibration"
        if has_gt
        else f"{ep_prefix}Active Track Cardinality — {UNLABELED_GT_ANNOTATION}"
    )
    axes[0].grid(True, linestyle=":", alpha=0.5)
    _safe_legend(axes[0], loc="upper right", fontsize=8.5)

    if has_gt:
        if np.any(np.isfinite(diag_primary["mean_err_m"])):
            fin_e = np.isfinite(diag_primary["mean_err_m"])
            axes[1].plot(
                t_diag_num[fin_e],
                diag_primary["mean_err_m"][fin_e],
                color="#1f77b4",
                linewidth=1.3,
                label=tracks_xlsx.name,
            )
        if diag_cmp is not None and np.any(np.isfinite(diag_cmp["mean_err_m"])):
            t_cmp_num = _ts_ns_to_mpl_dates(diag_cmp["ts_ns"], mdates)
            fin_ec = np.isfinite(diag_cmp["mean_err_m"])
            axes[1].plot(
                t_cmp_num[fin_ec],
                diag_cmp["mean_err_m"][fin_ec],
                color="#2ca02c",
                linewidth=1.3,
                alpha=0.85,
                label=Path(compare_xlsx).name,
            )
    else:
        axes[1].text(
            0.5,
            0.5,
            UNLABELED_GT_ANNOTATION,
            transform=axes[1].transAxes,
            ha="center",
            va="center",
            fontsize=10,
            color="#666666",
        )
    axes[1].set_ylabel("Mean 3D Error [m]")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    _safe_legend(axes[1], loc="upper right", fontsize=8.5)

    has_pos_nees = False
    if has_gt:
        if np.any(np.isfinite(diag_primary["mean_nees_3d"])):
            fin_n = np.isfinite(diag_primary["mean_nees_3d"])
            axes[2].plot(
                t_diag_num[fin_n],
                diag_primary["mean_nees_3d"][fin_n],
                color="#d62728",
                linewidth=1.15,
                label="Mean 3D NEES (Primary)",
            )
            has_pos_nees = True
        if diag_cmp is not None and np.any(np.isfinite(diag_cmp["mean_nees_3d"])):
            t_cmp_num = _ts_ns_to_mpl_dates(diag_cmp["ts_ns"], mdates)
            fin_nc = np.isfinite(diag_cmp["mean_nees_3d"])
            axes[2].plot(
                t_cmp_num[fin_nc],
                diag_cmp["mean_nees_3d"][fin_nc],
                color="#2ca02c",
                linewidth=1.15,
                alpha=0.85,
                label="Mean 3D NEES (Compare)",
            )
            has_pos_nees = True
        axes[2].axhline(3.0, color="black", linestyle="-", linewidth=1.0, label="Ideal E[NEES] = 3.0")
        axes[2].axhline(
            float(chi2.ppf(0.95, df=3)),
            color="gray",
            linestyle="--",
            linewidth=1.0,
            label="95% chi2(3) = 7.815",
        )
        if has_pos_nees:
            axes[2].set_yscale("log")
    else:
        axes[2].text(
            0.5,
            0.5,
            UNLABELED_GT_ANNOTATION,
            transform=axes[2].transAxes,
            ha="center",
            va="center",
            fontsize=10,
            color="#666666",
        )

    axes[2].xaxis_date()
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter(time_fmt))
    axes[2].set_xlabel(f"UTC Time [{utc_date_str}]")
    axes[2].set_ylabel("3D NEES (log)" if has_pos_nees else "3D NEES")
    axes[2].grid(True, which="both", linestyle=":", alpha=0.45)
    _safe_legend(axes[2], loc="upper right", fontsize=8.5)

    fig2.tight_layout()
    fig2_path = out_dir / "diagnostics_error_nees.png"
    fig2.savefig(fig2_path, dpi=180)
    if not show:
        plt.close(fig2)
    print(f"Saved: {fig2_path}")

    if show:
        plt.show()
    return fig1_path, fig2_path


def plot_trajectories_gt_and_identified(
    tracks_xlsx: str | Path,
    episode: Union[IngestedEpisode, EpisodeDescriptor, str, Path],
    out_dir: str | Path,
    *,
    compare_xlsx: Optional[str | Path] = None,
    ellipse_step_s: float = 3.0,
    ellipse_conf: float = 0.95,
    max_ellipse_radius_m: float = 250.0,
    max_legend_tracks: int = 10,
    gap_break_s: Optional[float] = None,
    geoid_undulation_m: Optional[float] = None,
    show: bool = False,
) -> Tuple[Path, Path]:
    """
    v3.0 Trajectory & Diagnostics Plotter (Functional Spec §4.3, §5.2, §6.5):
    Saves `trajectories_gt_vs_identified.png` (side-by-side GT & Identified sub-views,
    overlay with 95% horizontal NEU covariance ellipses, NATO 1241 identity labels, and
    UTC altitude profile) and `diagnostics_error_nees.png` at 180 DPI.
    """
    sub_path = Path(tracks_xlsx)
    eff_geoid_m = _resolve_plot_geoid_undulation_m(sub_path, geoid_undulation_m)

    if isinstance(episode, IngestedEpisode):
        ingested_ep = episode
        sensor_sites = _extract_sites_from_measurements(
            ingested_ep.measurements,
            ingested_ep.frame,
            geoid_undulation_m=eff_geoid_m,
        )
    elif isinstance(episode, EpisodeDescriptor):
        with ExitStack() as stack:
            zf = stack.enter_context(zipfile.ZipFile(episode.root_path, "r")) if episode.is_zip else None
            ingested_ep = _ingest_for_plot(episode, mode="auto", frame=None, open_zf=zf)
            sensor_sites = _load_static_sensor_sites(
                iter_episode_csv_sources(episode, include_ground_truth=False, _open_zf=zf),
                ingested_ep.frame,
                geoid_undulation_m=eff_geoid_m,
            )
    else:
        descriptors = discover_episodes(episode, allow_single_episode_fallback=True)
        desc = resolve_episode_descriptor(descriptors, sub_path)
        with ExitStack() as stack:
            zf = stack.enter_context(zipfile.ZipFile(desc.root_path, "r")) if desc.is_zip else None
            ingested_ep = _ingest_for_plot(desc, mode="auto", frame=None, open_zf=zf)
            sensor_sites = _load_static_sensor_sites(
                iter_episode_csv_sources(desc, include_ground_truth=False, _open_zf=zf),
                ingested_ep.frame,
                geoid_undulation_m=eff_geoid_m,
            )

    return _render_episode_trajectory_and_diagnostic_figures(
        tracks_xlsx=sub_path,
        episode=ingested_ep,
        sensor_sites=sensor_sites,
        out_dir=Path(out_dir),
        compare_xlsx=compare_xlsx,
        ellipse_step_s=ellipse_step_s,
        ellipse_conf=ellipse_conf,
        max_ellipse_radius_m=max_ellipse_radius_m,
        max_legend_tracks=max_legend_tracks,
        gap_break_s=gap_break_s,
        show=show,
    )


def plot_all(
    submission_xlsx: str | Path,
    input_archive: str | Path,
    out_dir: str | Path,
    compare_xlsx: Optional[str | Path] = None,
    ellipse_step_s: float = 3.0,
    ellipse_conf: float = 0.95,
    max_ellipse_radius_m: float = 250.0,
    max_legend_tracks: int = 10,
    gap_break_s: Optional[float] = None,
    geoid_undulation_m: Optional[float] = None,
    show: bool = False,
    *,
    scenario_id: Optional[int] = None,
    iteration_id: Optional[int] = None,
    mode: str = "auto",
    share_scenario_origin: bool = False,
    episode: Optional[IngestedEpisode] = None,
    _open_zf: Optional[zipfile.ZipFile] = None,
) -> Tuple[Path, Path]:
    sub_path = Path(submission_xlsx)
    eff_geoid_m = _resolve_plot_geoid_undulation_m(sub_path, geoid_undulation_m)

    if episode is None:
        descriptors = discover_episodes(input_archive, allow_single_episode_fallback=True)
        desc = resolve_episode_descriptor(
            descriptors,
            sub_path,
            scenario_id=scenario_id,
            iteration_id=iteration_id,
        )
        with ExitStack() as stack:
            zf = _open_zf
            if zf is None and desc.is_zip:
                zf = stack.enter_context(zipfile.ZipFile(desc.root_path, "r"))
            shared_frames = resolve_shared_scenario_frames(
                descriptors,
                share_scenario_origin,
                open_zf=zf,
            )
            episode = _ingest_for_plot(
                desc,
                mode=mode,
                frame=shared_frames.get(desc.scenario_id),
                open_zf=zf,
            )
            sensor_sites = _load_static_sensor_sites(
                iter_episode_csv_sources(desc, include_ground_truth=False, _open_zf=zf),
                episode.frame,
                geoid_undulation_m=eff_geoid_m,
            )
    else:
        sensor_sites = _extract_sites_from_measurements(
            episode.measurements,
            episode.frame,
            geoid_undulation_m=eff_geoid_m,
        )

    return _render_episode_trajectory_and_diagnostic_figures(
        tracks_xlsx=sub_path,
        episode=episode,
        sensor_sites=sensor_sites,
        out_dir=Path(out_dir),
        compare_xlsx=compare_xlsx,
        ellipse_step_s=ellipse_step_s,
        ellipse_conf=ellipse_conf,
        max_ellipse_radius_m=max_ellipse_radius_m,
        max_legend_tracks=max_legend_tracks,
        gap_break_s=gap_break_s,
        show=show,
    )


def plot_campaign_directory(
    submission_dir: str | Path,
    input_archive: str | Path,
    out_dir: str | Path,
    *,
    compare_dir: Optional[str | Path] = None,
    mode: str = "auto",
    scenario_id: Optional[int] = None,
    iteration_id: Optional[int] = None,
    share_scenario_origin: bool = False,
    skip_missing_gt: bool = False,
    only_unlabeled: bool = False,
    ellipse_step_s: float = 3.0,
    max_legend_tracks: int = 10,
    geoid_undulation_m: Optional[float] = None,
    show: bool = False,
) -> List[str]:
    """Batch-render trajectory and diagnostic PNGs for all matching scenario_<N>_iteration_<M> workbooks."""
    sub_root = Path(submission_dir)
    cmp_root = Path(compare_dir) if compare_dir is not None else None
    out_root = Path(out_dir)
    mode_low = mode.strip().lower()

    descriptors = discover_episodes(input_archive, allow_single_episode_fallback=True)
    selected: List[EpisodeDescriptor] = []
    for d in descriptors:
        if scenario_id is not None and d.scenario_id != int(scenario_id):
            continue
        if iteration_id is not None and d.iteration_id != int(iteration_id):
            continue
        if mode_low in ("train", "train_val", "val") and (skip_missing_gt or mode_low == "train_val") and not d.has_ground_truth:
            continue
        if mode_low in ("extrapolate", "test") and (only_unlabeled or mode_low == "test") and d.has_ground_truth:
            continue
        selected.append(d)
    selected.sort(key=lambda d: (d.scenario_id, d.iteration_id))

    plotted_episodes: List[str] = []
    with ExitStack() as stack:
        shared_zf = (
            stack.enter_context(zipfile.ZipFile(descriptors[0].root_path, "r"))
            if (descriptors and descriptors[0].is_zip)
            else None
        )
        shared_frames = resolve_shared_scenario_frames(descriptors, share_scenario_origin, open_zf=shared_zf)

        for desc in selected:
            sub_xlsx = sub_root / desc.submission_filename
            if not sub_xlsx.is_file():
                csv_alt = sub_xlsx.with_suffix(".csv")
                if csv_alt.is_file():
                    sub_xlsx = csv_alt
                else:
                    continue

            cmp_xlsx: Optional[Path] = None
            if cmp_root is not None:
                cand_cmp = cmp_root / desc.submission_filename
                if cand_cmp.is_file():
                    cmp_xlsx = cand_cmp

            zf = shared_zf if (desc.is_zip and shared_zf is not None) else None
            ep = _ingest_for_plot(
                desc,
                mode=mode,
                frame=shared_frames.get(desc.scenario_id),
                open_zf=zf,
            )
            ep_out_dir = out_root / desc.episode_id
            plot_all(
                submission_xlsx=sub_xlsx,
                input_archive=input_archive,
                out_dir=ep_out_dir,
                compare_xlsx=cmp_xlsx,
                ellipse_step_s=ellipse_step_s,
                max_legend_tracks=max_legend_tracks,
                geoid_undulation_m=geoid_undulation_m,
                show=show,
                mode=mode,
                episode=ep,
            )
            plotted_episodes.append(desc.episode_id)

    return plotted_episodes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4 (v3.0): Plot GT vs. Identified Tracks, Covariance Ellipses & PR/Extension Curves"
    )
    parser.add_argument("--submission", default=None, help="Primary track .xlsx/.csv file or directory")
    parser.add_argument("--input", default=None, help="Multi-episode campaign root/.zip or single-episode archive")
    parser.add_argument("--sweep-csv", default=None, help="Optional threshold sweep .csv to render PR & extension PNGs")
    parser.add_argument("--title-prefix", default="", help="Optional title prefix for PR/extension plots")
    parser.add_argument("--out-dir", default="artifacts/plots", help="Directory for output PNG plots")
    parser.add_argument("--compare", default=None, help="Optional second track .xlsx/.csv (or directory) to compare")
    parser.add_argument(
        "--mode",
        choices=["auto", "train", "train_val", "val", "test", "extrapolate"],
        default="auto",
    )
    parser.add_argument("--scenario", type=int, default=None, help="Optional Scenario <N> selector")
    parser.add_argument("--iteration", type=int, default=None, help="Optional Iteration <M> selector")
    parser.add_argument("--share-scenario-origin", action="store_true", help="Share Scenario <N> LocalNEUFrame origin")
    parser.add_argument("--skip-missing-gt", action="store_true", help="Skip episodes without GT in train mode")
    parser.add_argument("--only-unlabeled", action="store_true", help="Plot only unlabeled episodes in test/extrapolate mode")
    parser.add_argument("--ellipse-step-s", type=float, default=3.0, help="Spacing (s) between plotted covariance ellipses")
    parser.add_argument("--max-legend-tracks", type=int, default=10, help="Max fused tracks shown in map/altitude legend")
    parser.add_argument("--geoid-undulation-m", type=float, default=None, help="Optional N = h_WGS84 - H_MSL offset (m)")
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib windows")
    args = parser.parse_args()

    if args.sweep_csv:
        plot_precision_recall_and_extensions(
            args.sweep_csv,
            args.out_dir,
            args.title_prefix,
            show=args.show,
        )

    if not args.submission:
        if not args.sweep_csv:
            parser.error("Either --submission (with --input) or --sweep-csv is required.")
        return
    if not args.input:
        parser.error("--input is required when --submission is specified.")

    sub_path = Path(args.submission)
    if sub_path.is_dir():
        plot_campaign_directory(
            submission_dir=sub_path,
            input_archive=args.input,
            out_dir=args.out_dir,
            compare_dir=args.compare,
            mode=args.mode,
            scenario_id=args.scenario,
            iteration_id=args.iteration,
            share_scenario_origin=args.share_scenario_origin,
            skip_missing_gt=args.skip_missing_gt,
            only_unlabeled=args.only_unlabeled,
            ellipse_step_s=args.ellipse_step_s,
            max_legend_tracks=args.max_legend_tracks,
            geoid_undulation_m=args.geoid_undulation_m,
            show=args.show,
        )
    else:
        plot_all(
            submission_xlsx=sub_path,
            input_archive=args.input,
            out_dir=args.out_dir,
            compare_xlsx=args.compare,
            ellipse_step_s=args.ellipse_step_s,
            max_legend_tracks=args.max_legend_tracks,
            geoid_undulation_m=args.geoid_undulation_m,
            show=args.show,
            scenario_id=args.scenario,
            iteration_id=args.iteration,
            mode=args.mode,
            share_scenario_origin=args.share_scenario_origin,
        )


if __name__ == "__main__":
    main()