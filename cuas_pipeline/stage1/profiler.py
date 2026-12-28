from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import zipfile
import numpy as np
import pandas as pd

from .ingest import (
    detect_azimuth_scale_to_rad,
    detect_error_is_degrees,
    discover_episodes,
    iter_episode_csv_sources,
    normalize_columns,
    parse_sensor_filename,
    parse_timestamps_ns,
    select_test_episodes,
    split_labeled_episodes,
)
from .models import DatasetSplit, EpisodeDescriptor, IngestionMode


def profile_archive(raw_datasets: Iterable[Tuple[str, str, pd.DataFrame]]) -> Dict[str, Any]:
    """Produce a structured diagnostic report for ground-truth and sensor CSV streams."""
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
                az_err_raw = num_arr("rangebearing_azimutherror")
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


def profile_episode(
    descriptor: EpisodeDescriptor,
    *,
    mode: IngestionMode = "train_val",
    split_role: Optional[str] = None,
    _open_zf: Optional[zipfile.ZipFile] = None,
) -> Dict[str, Any]:
    """
    Profile a single discovered episode while enforcing v3.0 train_val/train/test data isolation
    and reporting ResultTemplate/ and FriendDroneList/ discovery metadata.
    """
    mode_str = str(mode)
    if mode_str in ("train_val", "train"):
        if not descriptor.has_ground_truth:
            raise FileNotFoundError(
                f"GroundTruthData is required in mode={mode_str!r} for {descriptor.display_name}."
            )
        resolved_mode = split_role or "train"
        include_gt = True
    elif mode_str in ("test", "extrapolate"):
        resolved_mode = "test"
        include_gt = False
    elif mode_str == "auto":
        resolved_mode = "train" if descriptor.has_ground_truth else "test"
        include_gt = descriptor.has_ground_truth
    else:
        raise ValueError(f"Unsupported ingestion mode: {mode!r}")

    csv_stream = iter_episode_csv_sources(
        descriptor,
        include_ground_truth=include_gt,
        _open_zf=_open_zf,
    )
    arch = profile_archive(csv_stream)
    warnings_out = list(arch["warnings"])

    if include_gt:
        has_valid_gt = any(item.get("start_utc") is not None for item in arch["ground_truth"])
        if not has_valid_gt:
            warnings_out.append(
                f"Labeled episode {descriptor.display_name} contains zero valid ground-truth timestamp rows."
            )

    template_member = getattr(descriptor, "template_member", None)
    friend_members = list(getattr(descriptor, "friend_drone_list_members", ()) or ())

    return {
        "episode_id": descriptor.episode_id,
        "display_name": descriptor.display_name,
        "scenario_id": descriptor.scenario_id,
        "iteration_id": descriptor.iteration_id,
        "mode": resolved_mode,
        "has_ground_truth": descriptor.has_ground_truth,
        "result_template": template_member,
        "friend_drone_list": friend_members,
        "ground_truth": arch["ground_truth"],
        "sensors": arch["sensors"],
        "warnings": warnings_out,
    }


def profile_dataset(
    input_path: str | Path,
    *,
    mode: IngestionMode = "train_val",
    val_ratio: float = 0.25,
    val_episodes: Optional[Sequence[str]] = None,
    split_seed: int = 42,
    scenarios: Optional[Sequence[int]] = None,
    iterations: Optional[Sequence[int]] = None,
    allow_single_episode_fallback: bool = False,
) -> Dict[str, Any]:
    """
    Profile active episodes in a multi-episode campaign folder or .zip archive
    following v3.0 labeled/unlabeled isolation rules.
    """
    descriptors = discover_episodes(
        input_path,
        allow_single_episode_fallback=allow_single_episode_fallback,
    )
    scen_filter = set(int(s) for s in scenarios) if scenarios is not None else None
    iter_filter = set(int(i) for i in iterations) if iterations is not None else None

    filtered = [
        d
        for d in descriptors
        if (scen_filter is None or d.scenario_id in scen_filter)
        and (iter_filter is None or d.iteration_id in iter_filter)
    ]

    mode_str = str(mode)
    split_obj: Optional[DatasetSplit] = None
    role_by_id: Dict[str, str] = {}
    selected: List[EpisodeDescriptor] = []

    if mode_str in ("train_val", "train"):
        eff_val_ratio = 0.0 if (mode_str == "train" and not val_episodes and val_ratio == 0.0) else val_ratio
        if mode_str == "train" and val_episodes is None:
            eff_val_ratio = 0.0
        split_obj = split_labeled_episodes(
            filtered,
            val_ratio=eff_val_ratio,
            val_episodes=list(val_episodes) if val_episodes else None,
            seed=split_seed,
        )
        for d in split_obj.train_descriptors:
            role_by_id[d.episode_id] = "train"
            selected.append(d)
        for d in split_obj.val_descriptors:
            role_by_id[d.episode_id] = "val"
            selected.append(d)
    elif mode_str == "test":
        split_obj = select_test_episodes(filtered)
        for d in split_obj.test_descriptors:
            role_by_id[d.episode_id] = "test"
            selected.append(d)
    else:
        for d in filtered:
            role_by_id[d.episode_id] = "train" if d.has_ground_truth else "test"
            selected.append(d)

    selected.sort(key=lambda d: (d.scenario_id, d.iteration_id))

    episodes_out: List[Dict[str, Any]] = []
    with ExitStack() as stack:
        shared_zf: Optional[zipfile.ZipFile] = None
        if selected and selected[0].is_zip:
            shared_zf = stack.enter_context(zipfile.ZipFile(selected[0].root_path, "r"))

        for d in selected:
            zf = shared_zf if (d.is_zip and shared_zf is not None and d.root_path == selected[0].root_path) else None
            episodes_out.append(
                profile_episode(
                    d,
                    mode=mode,
                    split_role=role_by_id.get(d.episode_id),
                    _open_zf=zf,
                )
            )

    inventory_by_scenario: Dict[str, Set[str]] = {}
    train_channels: Set[Tuple[str, str, str]] = set()
    eval_channels: Set[Tuple[str, str, str]] = set()

    for ep in episodes_out:
        scen_key = str(ep["scenario_id"])
        scen_set = inventory_by_scenario.setdefault(scen_key, set())
        is_train = ep["mode"] == "train"
        for s in ep["sensors"]:
            canon_id = str(s["canonical_sensor_id"]).upper()
            ch = (str(s["team"]).strip().upper(), canon_id, str(s["type"]).upper())
            scen_set.add(canon_id)
            if is_train:
                train_channels.add(ch)
            else:
                eval_channels.add(ch)

    campaign_warnings: List[str] = []
    if train_channels and eval_channels:
        for team_u, canon_id, stype in sorted(eval_channels - train_channels):
            campaign_warnings.append(
                f"Held-out sensor channel {team_u}_{canon_id} ({stype}) has no training-episode coverage."
            )

    ignored_ids = (
        [d.episode_id for d in getattr(split_obj, "ignored_descriptors", ())]
        if split_obj is not None
        else []
    )

    return {
        "episodes": episodes_out,
        "campaign_summary": {
            "mode": mode_str,
            "total_active_episodes": len(episodes_out),
            "train_episodes": [ep["episode_id"] for ep in episodes_out if ep["mode"] == "train"],
            "val_episodes": [ep["episode_id"] for ep in episodes_out if ep["mode"] == "val"],
            "test_episodes": [ep["episode_id"] for ep in episodes_out if ep["mode"] == "test"],
            "ignored_episodes": ignored_ids,
            "episodes_with_result_template": [
                ep["episode_id"] for ep in episodes_out if ep.get("result_template")
            ],
            "episodes_with_friend_drone_list": [
                ep["episode_id"] for ep in episodes_out if ep.get("friend_drone_list")
            ],
            "sensor_inventory_by_scenario": {k: sorted(v) for k, v in sorted(inventory_by_scenario.items())},
            "warnings": campaign_warnings,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile v3.0 multi-episode C-UAS campaign archives.")
    parser.add_argument("--input", required=True, help="Path to multi-episode root directory or .zip archive")
    parser.add_argument("--mode", choices=["train_val", "train", "test"], default="train_val")
    parser.add_argument("--val-ratio", type=float, default=0.25, help="Validation holdout ratio for train_val")
    parser.add_argument(
        "--val-episodes",
        default=None,
        help="Optional comma-separated explicit validation episode IDs (e.g. scenario_3_iteration_3)",
    )
    parser.add_argument("--split-seed", type=int, default=42, help="Seed for disjoint episode splitting")
    parser.add_argument("--scenarios", type=int, nargs="*", default=None, help="Optional Scenario ID filter")
    parser.add_argument("--iterations", type=int, nargs="*", default=None, help="Optional Iteration ID filter")
    parser.add_argument("--out", default=None, help="Optional output JSON file path")
    args = parser.parse_args()

    val_eps = [tok.strip() for tok in args.val_episodes.split(",") if tok.strip()] if args.val_episodes else None
    report = profile_dataset(
        args.input,
        mode=cast_mode(args.mode),
        val_ratio=args.val_ratio,
        val_episodes=val_eps,
        split_seed=args.split_seed,
        scenarios=args.scenarios,
        iterations=args.iterations,
        allow_single_episode_fallback=False,
    )
    rendered = json.dumps(report, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)


def cast_mode(val: str) -> IngestionMode:
    return val  # type: ignore[return-value]


if __name__ == "__main__":
    main()