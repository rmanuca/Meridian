from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from stage1.geo import LocalNEUFrame, ecef_to_neu_matrix
from stage1.ingest import (
    compute_scenario_origin,
    iter_csv_sources,
    load_ground_truth,
    normalize_columns,
    parse_sensor_filename,
)
from stage1.models import GroundTruthTrack
from stage2.preprocess import PreprocessConfig, _is_msl_datum, _resolve_geoid_undulation
from stage4.evaluate import (
    EvalTrackSample,
    _GTInterpolator,
    compute_target_neu_nees,
    load_submission_xlsx,
)


def _load_static_sensor_sites(
    raw_datasets: List[Tuple[str, str, pd.DataFrame]],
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

        key = f"{meta.team.strip()}_{meta.canonical_sensor_id}"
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


def _insert_gap_breaks(
    t_s: np.ndarray,
    *series: np.ndarray,
    max_gap_s: float = 0.55,
) -> Tuple[np.ndarray, ...]:
    """
    Insert NaN separator rows wherever consecutive samples exceed `max_gap_s` so
    matplotlib plot() / fill_between() do not draw straight chords across dropouts.
    """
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


def _group_submission_by_uuid(
    grid_ts: List[int],
    by_ts: Dict[int, List[EvalTrackSample]],
    t0_ns: int,
) -> Dict[str, Dict[str, Any]]:
    """Reorganize grid-indexed submission rows into deduplicated per-UUID time series."""
    raw: Dict[str, List[Tuple[int, float, EvalTrackSample]]] = defaultdict(list)
    for ts_ns in grid_ts:
        t_s = (ts_ns - t0_ns) * 1e-9
        for sample in by_ts.get(ts_ns, []):
            raw[sample.track_id].append((ts_ns, t_s, sample))

    tracks: Dict[str, Dict[str, Any]] = {}
    for uid, items in raw.items():
        items.sort(key=lambda tup: tup[0])
        # Deduplicate accidental duplicate UUID rows at identical timestamp_ns
        dedup: List[Tuple[float, EvalTrackSample]] = []
        last_ts_ns: Optional[int] = None
        for ts_ns, t_s, sample in items:
            if ts_ns == last_ts_ns:
                dedup[-1] = (t_s, sample)
            else:
                dedup.append((t_s, sample))
                last_ts_ns = ts_ns

        cls_counts: Dict[str, int] = defaultdict(int)
        for _, smp in dedup:
            if smp.classification not in ("Unknown", "Not Applicable"):
                cls_counts[smp.classification] += 1
        disp_cls = (
            max(cls_counts.items(), key=lambda kv: kv[1])[0]
            if cls_counts
            else dedup[-1][1].classification
        )

        tracks[uid] = {
            "t_s": np.array([p[0] for p in dedup], dtype=np.float64),
            "neu": np.vstack([p[1].pos_neu for p in dedup]),
            "alt_m": np.array([p[1].alt_m for p in dedup], dtype=np.float64),
            "lat_deg": np.array([p[1].lat_deg for p in dedup], dtype=np.float64),
            "lon_deg": np.array([p[1].lon_deg for p in dedup], dtype=np.float64),
            "cov_neu": np.stack([p[1].cov_target_neu for p in dedup], axis=0),
            "label": f"{uid[:8]} ({disp_cls})",
        }
    return tracks


def _cov_ellipse_params_east_north(
    cov_target_neu: np.ndarray,
    lat_deg: float,
    lon_deg: float,
    frame: LocalNEUFrame,
    conf_prob: float = 0.95,
) -> Optional[Tuple[float, float, float]]:
    """
    Rotate target-centered NEU covariance back into scenario-origin NEU and compute
    matplotlib Ellipse (width, height, angle_deg) in (x=East, y=North) plot coordinates.
    """
    if not np.all(np.isfinite(cov_target_neu)):
        return None

    r_target = ecef_to_neu_matrix(np.deg2rad(lat_deg), np.deg2rad(lon_deg))
    r_rel = r_target @ frame.rot_ecef_to_neu.T
    c_orig = r_rel.T @ cov_target_neu @ r_rel

    c_en = np.array(
        [[c_orig[1, 1], c_orig[1, 0]], [c_orig[0, 1], c_orig[0, 0]]],
        dtype=np.float64,
    )
    c_en = 0.5 * (c_en + c_en.T)
    eigvals, eigvecs = np.linalg.eigh(c_en)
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


def _compute_timeseries_diagnostics(
    grid_ts: List[int],
    by_ts: Dict[int, List[EvalTrackSample]],
    gt_tracks: List[GroundTruthTrack],
    t0_ns: int,
    gate_m: float = 50.0,
) -> Dict[str, np.ndarray]:
    """Compute per-tick cardinality, mean matched 3D error, and mean 3D NEES."""
    gt_interps = [_GTInterpolator(tr) for tr in gt_tracks if not tr.df.empty]
    t_list, n_gt_list, n_est_list, err_list, nees_list = [], [], [], [], []

    for ts_ns in grid_ts:
        active_neu, active_ecef = [], []
        for g in gt_interps:
            res = g.at(ts_ns)
            if res is not None:
                neu, ecef = res
                active_neu.append(neu)
                active_ecef.append(ecef)

        ests = by_ts.get(ts_ns, [])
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
                        # Floor strictly positive values for log-axis plotting stability
                        nees_vals.append(max(float(n3), 1e-4))
            err_list.append(float(np.mean(errs)) if errs else np.nan)
            nees_list.append(float(np.mean(nees_vals)) if nees_vals else np.nan)
        else:
            err_list.append(np.nan)
            nees_list.append(np.nan)

    return {
        "t_s": np.asarray(t_list, dtype=np.float64),
        "n_gt": np.asarray(n_gt_list, dtype=np.int64),
        "n_est": np.asarray(n_est_list, dtype=np.int64),
        "mean_err_m": np.asarray(err_list, dtype=np.float64),
        "mean_nees_3d": np.asarray(nees_list, dtype=np.float64),
    }


def _safe_legend(ax: Any, **kwargs: Any) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles and labels:
        ax.legend(**kwargs)


def plot_all(
    submission_xlsx: str | Path,
    input_archive: str | Path,
    out_dir: str | Path,
    compare_xlsx: Optional[str | Path] = None,
    ellipse_step_s: float = 3.0,
    ellipse_conf: float = 0.95,
    max_ellipse_radius_m: float = 250.0,
    max_legend_tracks: int = 10,
    gap_break_s: float = 0.55,
    geoid_undulation_m: Optional[float] = None,
    show: bool = False,
) -> None:
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    raw_datasets = list(iter_csv_sources(input_archive))
    frame = compute_scenario_origin(raw_datasets)
    gt_tracks = [
        load_ground_truth(basename, df, frame)
        for cat, basename, df in raw_datasets
        if cat == "ground_truth"
    ]
    sensor_sites = _load_static_sensor_sites(raw_datasets, frame, geoid_undulation_m=geoid_undulation_m)
    grid_ts, by_ts = load_submission_xlsx(submission_xlsx, frame)

    non_empty_gts = [g for g in gt_tracks if not g.df.empty]
    if grid_ts:
        t0_ns = grid_ts[0]
    elif non_empty_gts:
        t0_ns = min(int(g.df["timestamp_ns"].iloc[0]) for g in non_empty_gts)
    else:
        raise ValueError("Nothing to plot: both submission grid and ground truth are empty.")

    fused_tracks = _group_submission_by_uuid(grid_ts, by_ts, t0_ns)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Figure 1: Top-Down NEU Plan View (with 95% Ellipses) + Altitude Profile
    # =========================================================================
    fig, (ax_xy, ax_alt) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.25, 1.0]})

    if sensor_sites:
        s_pts = np.vstack(list(sensor_sites.values()))
        ax_xy.scatter(s_pts[:, 1], s_pts[:, 0], marker="^", s=45, c="#444444", zorder=2, label="Sensor Sites")

    blue_shades = ["#0b5ed7", "#0dcaf0", "#3d8bfd", "#084298"]
    red_shades = ["#dc3545", "#fd7e14", "#b02a37", "#e35d6a", "#a52834"]
    b_i = r_i = 0
    for gt in non_empty_gts:
        t_s = (gt.df["timestamp_ns"].to_numpy(dtype=np.int64) - t0_ns) * 1e-9
        n_m = gt.df["n_m"].to_numpy(dtype=np.float64)
        e_m = gt.df["e_m"].to_numpy(dtype=np.float64)
        alt_m = gt.df["geo_altitude_m"].to_numpy(dtype=np.float64)

        t_gt_p, e_gt_p, n_gt_p, alt_gt_p = _insert_gap_breaks(t_s, e_m, n_m, alt_m, max_gap_s=2.0)

        if gt.team == "BLUE":
            col = blue_shades[b_i % len(blue_shades)]
            b_i += 1
        else:
            col = red_shades[r_i % len(red_shades)]
            r_i += 1

        lbl = f"GT {gt.team}: {gt.drone_name}"
        ax_xy.plot(e_gt_p, n_gt_p, linestyle="--", linewidth=1.8, color=col, alpha=0.85, label=lbl, zorder=3)
        valid_start = np.flatnonzero(np.isfinite(e_m) & np.isfinite(n_m))
        if valid_start.size > 0:
            s0 = int(valid_start[0])
            ax_xy.scatter([e_m[s0]], [n_m[s0]], marker="o", s=30, color=col, zorder=4)
            ax_xy.annotate(
                gt.drone_name,
                (e_m[s0], n_m[s0]),
                fontsize=8,
                color=col,
                xytext=(4, 4),
                textcoords="offset points",
            )
        ax_alt.plot(t_gt_p, alt_gt_p, linestyle="--", linewidth=1.6, color=col, alpha=0.85, label=lbl)

    cmap = plt.get_cmap("tab10")
    sorted_tracks = sorted(fused_tracks.items(), key=lambda kv: -kv[1]["t_s"].size)
    for idx, (_, td) in enumerate(sorted_tracks):
        col = cmap(idx % 10)
        t_s = td["t_s"]
        e_m = td["neu"][:, 1]
        n_m = td["neu"][:, 0]
        alt_m = td["alt_m"]
        c_uu = td["cov_neu"][:, 2, 2]
        sig_u = np.where(np.isfinite(c_uu) & (c_uu >= 0.0), np.sqrt(np.maximum(c_uu, 0.0)), np.nan)

        t_p, e_p, n_p, alt_p, sigu_p = _insert_gap_breaks(
            t_s, e_m, n_m, alt_m, sig_u, max_gap_s=gap_break_s
        )

        track_lbl = f"Track {td['label']}" if idx < max_legend_tracks else None
        ax_xy.plot(e_p, n_p, linestyle="-", linewidth=1.6, color=col, alpha=0.95, label=track_lbl, zorder=5)
        ax_alt.plot(t_p, alt_p, linestyle="-", linewidth=1.5, color=col, alpha=0.95, label=track_lbl)
        if np.any(np.isfinite(sigu_p)):
            ax_alt.fill_between(
                t_p,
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
                ax_xy.add_patch(ell)
                last_t = t_s[k]

    ax_xy.set_title(f"Top-Down NEU Trajectories & {int(ellipse_conf * 100)}% Covariance Ellipses")
    ax_xy.set_xlabel("East [m] (Scenario Origin NEU)")
    ax_xy.set_ylabel("North [m] (Scenario Origin NEU)")
    if sensor_sites or non_empty_gts or fused_tracks:
        ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.grid(True, linestyle=":", alpha=0.5)
    _safe_legend(ax_xy, loc="best", fontsize=7.5, ncol=2)

    ax_alt.set_title("WGS 84 Ellipsoidal Altitude vs. Time (±1.96σ_u Shaded)")
    ax_alt.set_xlabel("Elapsed Time [s]")
    ax_alt.set_ylabel("Altitude [m] (Height above WGS 84 Ellipsoid)")
    ax_alt.grid(True, linestyle=":", alpha=0.5)
    _safe_legend(ax_alt, loc="best", fontsize=7.5, ncol=2)

    fig.tight_layout()
    fig1_path = out_path / "trajectories_neu_alt.png"
    fig.savefig(fig1_path, dpi=180)
    if not show:
        plt.close(fig)
    print(f"Saved: {fig1_path}")

    # =========================================================================
    # Figure 2: Cardinality, 3D Localization Error & 3D NEES Over Time
    # =========================================================================
    diag_primary = _compute_timeseries_diagnostics(grid_ts, by_ts, non_empty_gts, t0_ns)
    diag_cmp = None
    if compare_xlsx:
        cmp_ts, cmp_by_ts = load_submission_xlsx(compare_xlsx, frame)
        diag_cmp = _compute_timeseries_diagnostics(cmp_ts, cmp_by_ts, non_empty_gts, t0_ns)

    fig2, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)

    if diag_primary["t_s"].size > 0:
        if non_empty_gts:
            axes[0].step(
                diag_primary["t_s"],
                diag_primary["n_gt"],
                where="post",
                linestyle="--",
                color="black",
                linewidth=1.6,
                label="Ground Truth Active UAVs",
            )
        axes[0].step(
            diag_primary["t_s"],
            diag_primary["n_est"],
            where="post",
            color="#1f77b4",
            linewidth=1.4,
            label=Path(submission_xlsx).name,
        )
    if diag_cmp is not None and diag_cmp["t_s"].size > 0:
        axes[0].step(
            diag_cmp["t_s"],
            diag_cmp["n_est"],
            where="post",
            color="#2ca02c",
            linewidth=1.3,
            alpha=0.85,
            label=Path(compare_xlsx).name,
        )
    axes[0].set_ylabel("Active Tracks")
    axes[0].set_title("Cardinality, Matched 3D Error & 3D NEES Calibration")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    _safe_legend(axes[0], loc="upper right", fontsize=8.5)

    if np.any(np.isfinite(diag_primary["mean_err_m"])):
        axes[1].plot(
            diag_primary["t_s"],
            diag_primary["mean_err_m"],
            color="#1f77b4",
            linewidth=1.3,
            label=Path(submission_xlsx).name,
        )
    if diag_cmp is not None and np.any(np.isfinite(diag_cmp["mean_err_m"])):
        axes[1].plot(
            diag_cmp["t_s"],
            diag_cmp["mean_err_m"],
            color="#2ca02c",
            linewidth=1.3,
            alpha=0.85,
            label=Path(compare_xlsx).name,
        )
    axes[1].set_ylabel("Mean 3D Error [m]")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    _safe_legend(axes[1], loc="upper right", fontsize=8.5)

    has_pos_nees = False
    if np.any(np.isfinite(diag_primary["mean_nees_3d"])):
        axes[2].plot(
            diag_primary["t_s"],
            diag_primary["mean_nees_3d"],
            color="#d62728",
            linewidth=1.1,
            label="Mean 3D NEES (Primary)",
        )
        has_pos_nees = True
    if diag_cmp is not None and np.any(np.isfinite(diag_cmp["mean_nees_3d"])):
        axes[2].plot(
            diag_cmp["t_s"],
            diag_cmp["mean_nees_3d"],
            color="#2ca02c",
            linewidth=1.1,
            alpha=0.85,
            label="Mean 3D NEES (Compare)",
        )
        has_pos_nees = True
    axes[2].axhline(3.0, color="black", linestyle="-", linewidth=1.0, label="Ideal E[NEES] = 3.0")
    axes[2].axhline(
        float(chi2.ppf(0.95, df=3)), color="gray", linestyle="--", linewidth=1.0, label="95% chi2(3) = 7.815"
    )
    if has_pos_nees:
        axes[2].set_yscale("log")
    axes[2].set_xlabel("Elapsed Time [s]")
    axes[2].set_ylabel("3D NEES (log)" if has_pos_nees else "3D NEES")
    axes[2].grid(True, which="both", linestyle=":", alpha=0.45)
    _safe_legend(axes[2], loc="upper right", fontsize=8.5)

    fig2.tight_layout()
    fig2_path = out_path / "diagnostics_error_nees.png"
    fig2.savefig(fig2_path, dpi=180)
    if not show:
        plt.close(fig2)
    print(f"Saved: {fig2_path}")

    if show:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Plot Fused Tracks, Covariance Ellipses & Dronetag GT")
    parser.add_argument("--submission", required=True, help="Primary submission .xlsx file")
    parser.add_argument("--input", required=True, help="Iteration .zip archive or folder containing GroundTruthData/")
    parser.add_argument("--out-dir", default="artifacts/plots", help="Directory for output PNG plots")
    parser.add_argument("--compare", default=None, help="Optional second submission .xlsx to compare error/NEES")
    parser.add_argument("--ellipse-step-s", type=float, default=3.0, help="Spacing (s) between plotted covariance ellipses")
    parser.add_argument("--max-legend-tracks", type=int, default=10, help="Max fused tracks shown in map/altitude legend")
    parser.add_argument("--geoid-undulation-m", type=float, default=None, help="Optional N = h_WGS84 - H_MSL offset (m)")
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib windows")
    args = parser.parse_args()

    plot_all(
        submission_xlsx=args.submission,
        input_archive=args.input,
        out_dir=args.out_dir,
        compare_xlsx=args.compare,
        ellipse_step_s=args.ellipse_step_s,
        max_legend_tracks=args.max_legend_tracks,
        geoid_undulation_m=args.geoid_undulation_m,
        show=args.show,
    )


if __name__ == "__main__":
    main()
