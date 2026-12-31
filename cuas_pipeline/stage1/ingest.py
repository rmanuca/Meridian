from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, InvalidOperation
import io
import math
from pathlib import Path, PurePosixPath
import random
import re
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Set, Tuple, cast
import warnings
import zipfile
import numpy as np
import pandas as pd

from .geo import LocalNEUFrame, enu_vel_to_neu_vel, meters_per_degree, wrap_angle_rad
from .models import (
    DOCUMENTED_SENSORS,
    SENSOR_ID_ALIASES,
    CanonicalMeasurement,
    DatasetSplit,
    EpisodeDescriptor,
    FriendlyUASPriors,
    GroundTruthTrack,
    IngestedEpisode,
    IngestionMode,
    MeasurementType,
    SensorFileMeta,
)

SENSOR_FILENAME_RE = re.compile(
    r"^(?P<team>[^_]+)_(?P<id>[A-Za-z0-9]+)_(?P<type>.+)_(?P<date>\d{6})_(?P<start>\d{4})_(?P<end>\d{4})\.csv$",
    re.IGNORECASE,
)

DRONETAG_FILENAME_RE = re.compile(
    r"^DroneTag_(?P<team>BLUE|RED)_(?P<date>\d{6})_(?P<takeoff>\d{4})_(?P<landing>\d{4})_(?P<drone>.+)\.csv$",
    re.IGNORECASE,
)

SCENARIO_DIR_RE = re.compile(r"^Scenario[\s_-]*(?P<scenario>\d+)$", re.IGNORECASE)
ITERATION_DIR_RE = re.compile(r"^Iteration[\s_-]*(?P<iteration>\d+)$", re.IGNORECASE)
LEGACY_EPISODE_STEM_RE = re.compile(
    r"scenario[\s_-]*(?P<scenario>\d+)[\s_-]*iteration[\s_-]*(?P<iteration>\d+)",
    re.IGNORECASE,
)
EPISODE_TOKEN_RE = re.compile(
    r"^(?:s(?:cenario)?[\s_/-]*)?(?P<scenario>\d+)[\s_/-]+(?:i(?:ter(?:ation)?)?[\s_/-]*)?(?P<iteration>\d+)$",
    re.IGNORECASE,
)

SENSOR_SUBDIR_NAMES = frozenset({"sensordata", "sensor_data"})
GROUND_TRUTH_SUBDIR_NAMES = frozenset({"groundtruthdata", "ground_truth_data"})
RESULT_TEMPLATE_SUBDIR_NAMES = frozenset({"resulttemplate", "result_template"})
FRIEND_DRONE_SUBDIR_NAMES = frozenset({"frienddronelist", "friend_drone_list"})

_EMPTY_ASSOC_TOKENS = frozenset({"", "[]", "{}", "none", "null", "nan", "false", "0", "0.0"})

# Sensors whose reported Doppler/ENU velocity vector is known to be untrusted (e.g. constant 0.0 m/s).
UNTRUSTED_VELOCITY_SENSOR_IDS = frozenset({"VKYY"})

# Known constant-range camera placeholder channels (preserved at ingest so Stage 2 downgrades to BEARING_1D).
PLACEHOLDER_CONST_RANGE_BY_SENSOR: Dict[str, float] = {
    "NJQL": 1.0,
    "FGIX": 200.0,
}

# Word-boundary matcher for radian coordinateSystem tags (never matches 'RADAR').
_RAD_COORD_SYS_RE = re.compile(r"(?:^|[^A-Z])RAD(?:IAN)?S?(?:[^A-Z]|$)")
_POLAR_COORD_SYS_TOKENS = ("RANGE", "AZIMUTH", "BEARING", "POLAR", "SPHERICAL")


def _read_csv_bytes_robust(raw_bytes: bytes) -> pd.DataFrame:
    """
    UTF-8-SIG BOM-safe CSV reader with automatic ',' / ';' / '\\t' delimiter fallback.
    Skips empty or < 10-byte stub files cleanly by returning an empty DataFrame.
    """
    if not raw_bytes or len(raw_bytes.strip()) < 10:
        return pd.DataFrame()

    text = raw_bytes.decode("utf-8-sig", errors="replace")
    stripped = text.lstrip()
    if len(stripped) < 10:
        return pd.DataFrame()

    first_line = stripped.splitlines()[0] if stripped else ""
    comma_cnt = first_line.count(",")
    semi_cnt = first_line.count(";")
    tab_cnt = first_line.count("\t")

    candidates: List[str] = [","]
    if semi_cnt > comma_cnt and semi_cnt >= tab_cnt:
        candidates = [";", ",", "\t"]
    elif tab_cnt > comma_cnt and tab_cnt > semi_cnt:
        candidates = ["\t", ",", ";"]
    else:
        candidates = [",", ";", "\t"]

    last_df = pd.DataFrame()
    for sep in candidates:
        try:
            df = cast(pd.DataFrame, pd.read_csv(io.StringIO(text), sep=sep, low_memory=False))
        except Exception:
            continue
        df.columns = [str(c).strip() for c in df.columns]
        if len(df.columns) > 1:
            return df
        last_df = df

    return last_df


def _read_csv_path_robust(csv_path: Path) -> pd.DataFrame:
    try:
        if not csv_path.is_file() or csv_path.stat().st_size < 10:
            return pd.DataFrame()
        return _read_csv_bytes_robust(csv_path.read_bytes())
    except OSError:
        return pd.DataFrame()


def _is_ground_truth_member(rel_parent_str: str, basename: str) -> bool:
    return "groundtruth" in rel_parent_str.lower() or basename.lower().startswith("dronetag_")


def _is_ignored_path_parts(parts: Sequence[str], basename: str) -> bool:
    if "__MACOSX" in parts or basename.startswith("._") or basename.startswith("~$"):
        return True
    if any(p.startswith("._") or p.lower().endswith(".zip") for p in parts[:-1]):
        return True
    return basename.lower().endswith(".zip")


def _select_preferred_template(
    candidates: Sequence[str],
    scenario_id: int,
    iteration_id: int,
) -> Optional[str]:
    if not candidates:
        return None
    expected_name = f"scenario_{scenario_id}_iteration_{iteration_id}.xlsx"
    for member in sorted(candidates):
        if PurePosixPath(member.replace("\\", "/")).name.lower() == expected_name:
            return member
    return sorted(candidates)[0]


def _find_episode_subdirs(
    iter_dir: Path,
) -> Tuple[Optional[Path], Optional[Path], Optional[Path], Optional[Path]]:
    sensor_dir: Optional[Path] = None
    gt_dir: Optional[Path] = None
    tpl_dir: Optional[Path] = None
    friend_dir: Optional[Path] = None
    for child in sorted(iter_dir.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name == "__MACOSX":
            continue
        low = child.name.lower()
        if low in SENSOR_SUBDIR_NAMES:
            sensor_dir = child
        elif low in GROUND_TRUTH_SUBDIR_NAMES:
            gt_dir = child
        elif low in RESULT_TEMPLATE_SUBDIR_NAMES:
            tpl_dir = child
        elif low in FRIEND_DRONE_SUBDIR_NAMES:
            friend_dir = child
    return sensor_dir, gt_dir, tpl_dir, friend_dir


def _collect_dir_files_rel(
    target_dir: Path,
    root_dir: Path,
    suffixes: Tuple[str, ...],
) -> Tuple[str, ...]:
    members: List[str] = []
    allowed = tuple(s.lower() for s in suffixes)
    for file_path in sorted(target_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if not file_path.name.lower().endswith(allowed):
            continue
        rel_parts = file_path.relative_to(root_dir).parts
        if _is_ignored_path_parts(rel_parts, file_path.name):
            continue
        members.append(file_path.relative_to(root_dir).as_posix())
    return tuple(members)


def _find_scenario_dirs_recursive(curr_dir: Path) -> List[Tuple[int, Path]]:
    found: List[Tuple[int, Path]] = []
    for child in sorted(curr_dir.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name == "__MACOSX":
            continue
        sm = SCENARIO_DIR_RE.match(child.name)
        if sm:
            found.append((int(sm.group("scenario")), child))
        else:
            found.extend(_find_scenario_dirs_recursive(child))
    return found


def _discover_episodes_in_dir(root_dir: Path) -> List[EpisodeDescriptor]:
    candidate_iters: List[Tuple[int, int, Path]] = []

    iter_self = ITERATION_DIR_RE.match(root_dir.name)
    scen_parent = SCENARIO_DIR_RE.match(root_dir.parent.name) if root_dir.parent != root_dir else None
    if iter_self and scen_parent:
        return []
    else:
        scen_self = SCENARIO_DIR_RE.match(root_dir.name)
        if scen_self:
            scenario_dirs = [(int(scen_self.group("scenario")), root_dir)]
        else:
            scenario_dirs = _find_scenario_dirs_recursive(root_dir)

        for s_id, s_dir in scenario_dirs:
            for child in sorted(s_dir.iterdir()):
                if not child.is_dir() or child.name.startswith(".") or child.name == "__MACOSX":
                    continue
                im = ITERATION_DIR_RE.match(child.name)
                if im:
                    candidate_iters.append((s_id, int(im.group("iteration")), child))

    if not candidate_iters:
        return []

    seen_keys: Dict[Tuple[int, int], Path] = {}
    descriptors: List[EpisodeDescriptor] = []

    for s_id, i_id, iter_dir in candidate_iters:
        key = (s_id, i_id)
        if key in seen_keys:
            raise ValueError(
                f"Duplicate episode folders for Scenario {s_id}/Iteration {i_id}: "
                f"'{seen_keys[key]}' and '{iter_dir}'"
            )
        seen_keys[key] = iter_dir

        sensor_dir, gt_dir, tpl_dir, friend_dir = _find_episode_subdirs(iter_dir)
        if sensor_dir is None:
            raise FileNotFoundError(
                f"Episode Scenario {s_id}/Iteration {i_id} is missing required 'SensorData' folder: {iter_dir}"
            )

        sensor_members = _collect_dir_files_rel(sensor_dir, root_dir, (".csv",))
        if not sensor_members:
            raise ValueError(
                f"Episode Scenario {s_id}/Iteration {i_id} has no CSV files inside 'SensorData': {sensor_dir}"
            )

        gt_members = _collect_dir_files_rel(gt_dir, root_dir, (".csv",)) if gt_dir is not None else ()
        tpl_candidates = _collect_dir_files_rel(tpl_dir, root_dir, (".xlsx",)) if tpl_dir is not None else ()
        friend_members = (
            _collect_dir_files_rel(friend_dir, root_dir, (".xlsx", ".csv")) if friend_dir is not None else ()
        )
        ep_rel = "." if iter_dir == root_dir else iter_dir.relative_to(root_dir).as_posix()

        descriptors.append(
            EpisodeDescriptor(
                scenario_id=s_id,
                iteration_id=i_id,
                root_path=root_dir,
                is_zip=False,
                episode_rel_dir=ep_rel,
                sensor_members=sensor_members,
                ground_truth_members=gt_members,
                template_member=_select_preferred_template(tpl_candidates, s_id, i_id),
                friend_drone_list_members=friend_members,
            )
        )

    descriptors.sort(key=lambda d: (d.scenario_id, d.iteration_id))
    return descriptors


def _discover_episodes_in_zip(zip_path: Path) -> List[EpisodeDescriptor]:
    episode_prefixes: Dict[Tuple[int, int], str] = {}
    sensor_map: Dict[Tuple[int, int], List[str]] = {}
    gt_map: Dict[Tuple[int, int], List[str]] = {}
    tpl_map: Dict[Tuple[int, int], List[str]] = {}
    friend_map: Dict[Tuple[int, int], List[str]] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for raw_member in sorted(zf.namelist()):
            norm = raw_member.replace("\\", "/").strip("/")
            if not norm:
                continue
            parts = PurePosixPath(norm).parts
            is_dir_entry = raw_member.endswith("/")
            basename = "" if is_dir_entry else parts[-1]
            if _is_ignored_path_parts(parts, basename):
                continue

            for idx in range(len(parts) - 1):
                sm = SCENARIO_DIR_RE.match(parts[idx])
                im = ITERATION_DIR_RE.match(parts[idx + 1])
                if not (sm and im):
                    continue

                key = (int(sm.group("scenario")), int(im.group("iteration")))
                prefix = "/".join(parts[: idx + 2])
                prev_prefix = episode_prefixes.get(key)
                if prev_prefix is not None and prev_prefix.lower() != prefix.lower():
                    raise ValueError(
                        f"Duplicate episode paths in {zip_path} for Scenario {key[0]}/Iteration {key[1]}: "
                        f"'{prev_prefix}' and '{prefix}'"
                    )
                episode_prefixes[key] = prefix

                if not is_dir_entry and len(parts) >= idx + 4:
                    subdir_low = parts[idx + 2].lower()
                    file_low = parts[-1].lower()
                    if subdir_low in SENSOR_SUBDIR_NAMES and file_low.endswith(".csv"):
                        sensor_map.setdefault(key, []).append(raw_member)
                    elif subdir_low in GROUND_TRUTH_SUBDIR_NAMES and file_low.endswith(".csv"):
                        gt_map.setdefault(key, []).append(raw_member)
                    elif subdir_low in RESULT_TEMPLATE_SUBDIR_NAMES and file_low.endswith(".xlsx"):
                        tpl_map.setdefault(key, []).append(raw_member)
                    elif subdir_low in FRIEND_DRONE_SUBDIR_NAMES and file_low.endswith((".xlsx", ".csv")):
                        friend_map.setdefault(key, []).append(raw_member)
                break

    if not episode_prefixes:
        return []

    descriptors: List[EpisodeDescriptor] = []
    for key in sorted(episode_prefixes.keys()):
        s_id, i_id = key
        s_members = tuple(sorted(sensor_map.get(key, [])))
        if not s_members:
            raise FileNotFoundError(
                f"Episode Scenario {s_id}/Iteration {i_id} in '{zip_path}' is missing sensor CSV files "
                f"under '{episode_prefixes[key]}/SensorData/'."
            )
        gt_members = tuple(sorted(gt_map.get(key, [])))
        tpl_member = _select_preferred_template(tpl_map.get(key, []), s_id, i_id)
        friend_members = tuple(sorted(friend_map.get(key, [])))
        descriptors.append(
            EpisodeDescriptor(
                scenario_id=s_id,
                iteration_id=i_id,
                root_path=zip_path,
                is_zip=True,
                episode_rel_dir=episode_prefixes[key],
                sensor_members=s_members,
                ground_truth_members=gt_members,
                template_member=tpl_member,
                friend_drone_list_members=friend_members,
            )
        )

    return descriptors


def _build_single_episode_fallback(path: Path) -> EpisodeDescriptor:
    m = LEGACY_EPISODE_STEM_RE.search(path.stem)
    if m:
        s_id = int(m.group("scenario"))
        i_id = int(m.group("iteration"))
    else:
        im = ITERATION_DIR_RE.match(path.name)
        sm = SCENARIO_DIR_RE.match(path.parent.name) if path.parent != path else None
        s_id = int(sm.group("scenario")) if sm else 1
        i_id = int(im.group("iteration")) if im else 1

    sensor_members: List[str] = []
    gt_members: List[str] = []
    tpl_candidates: List[str] = []
    friend_members: List[str] = []

    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            for raw_member in sorted(zf.namelist()):
                if raw_member.endswith("/"):
                    continue
                parts = PurePosixPath(raw_member.replace("\\", "/")).parts
                basename = parts[-1]
                if _is_ignored_path_parts(parts, basename):
                    continue
                file_low = basename.lower()
                rel_parent = "/".join(parts[:-1])
                lower_parts = {p.lower() for p in parts[:-1]}
                if lower_parts & RESULT_TEMPLATE_SUBDIR_NAMES and file_low.endswith(".xlsx"):
                    tpl_candidates.append(raw_member)
                elif lower_parts & FRIEND_DRONE_SUBDIR_NAMES and file_low.endswith((".xlsx", ".csv")):
                    friend_members.append(raw_member)
                elif file_low.endswith(".csv"):
                    if lower_parts & SENSOR_SUBDIR_NAMES:
                        sensor_members.append(raw_member)
                    elif lower_parts & GROUND_TRUTH_SUBDIR_NAMES or _is_ground_truth_member(rel_parent, basename):
                        gt_members.append(raw_member)
                    else:
                        sensor_members.append(raw_member)
        is_zip = True
    else:
        sensor_dir, gt_dir, tpl_dir, friend_dir = _find_episode_subdirs(path)
        if sensor_dir is not None:
            sensor_members.extend(_collect_dir_files_rel(sensor_dir, path, (".csv",)))
            if gt_dir is not None:
                gt_members.extend(_collect_dir_files_rel(gt_dir, path, (".csv",)))
            if tpl_dir is not None:
                tpl_candidates.extend(_collect_dir_files_rel(tpl_dir, path, (".xlsx",)))
            if friend_dir is not None:
                friend_members.extend(_collect_dir_files_rel(friend_dir, path, (".xlsx", ".csv")))
        else:
            for csv_path in sorted(path.rglob("*.csv")):
                rel_parts = csv_path.relative_to(path).parts
                if _is_ignored_path_parts(rel_parts, csv_path.name):
                    continue
                rel_posix = csv_path.relative_to(path).as_posix()
                rel_parent = str(csv_path.relative_to(path).parent)
                if _is_ground_truth_member(rel_parent, csv_path.name):
                    gt_members.append(rel_posix)
                else:
                    sensor_members.append(rel_posix)
        is_zip = False

    if not sensor_members:
        raise ValueError(f"No sensor CSV files found in single-episode input: {path}")

    return EpisodeDescriptor(
        scenario_id=s_id,
        iteration_id=i_id,
        root_path=path,
        is_zip=is_zip,
        episode_rel_dir=".",
        sensor_members=tuple(sensor_members),
        ground_truth_members=tuple(gt_members),
        template_member=_select_preferred_template(tpl_candidates, s_id, i_id),
        friend_drone_list_members=tuple(friend_members),
    )


def discover_episodes(
    input_path: str | Path,
    *,
    allow_single_episode_fallback: bool = False,
) -> List[EpisodeDescriptor]:
    """
    Discover episodes organized under 'Scenario <N>/Iteration <M>' folders (or inside a .zip archive),
    skipping nested .zip archives and OS artifacts, and attaching ResultTemplate/ & FriendDroneList/.
    """
    path = Path(input_path)
    if path.is_file() and path.suffix.lower() == ".zip":
        episodes = _discover_episodes_in_zip(path)
    elif path.is_dir():
        is_direct_iter = bool(ITERATION_DIR_RE.match(path.name)) and (
            path.parent != path and SCENARIO_DIR_RE.match(path.parent.name) is not None
        )
        if is_direct_iter and not allow_single_episode_fallback:
            raise ValueError(
                f"Input path '{path}' points directly to a single iteration directory. "
                f"Set allow_single_episode_fallback=True to ingest it, or pass a parent "
                f"directory containing 'Scenario <N>/Iteration <M>' structure."
            )
        if is_direct_iter and allow_single_episode_fallback:
            return [_build_single_episode_fallback(path)]
        episodes = _discover_episodes_in_dir(path)
    else:
        raise FileNotFoundError(f"Input path must be a .zip file or directory: {path}")

    if episodes:
        return episodes

    if allow_single_episode_fallback:
        return [_build_single_episode_fallback(path)]

    raise ValueError(
        f"No 'Scenario <N>/Iteration <M>' episode folders found under '{path}'. "
        f"Expected '<root>/Scenario <N>/Iteration <M>/SensorData' (and optional 'GroundTruthData')."
    )


def _normalize_episode_id_token(token: str) -> str:
    clean = token.strip()
    m = LEGACY_EPISODE_STEM_RE.search(clean)
    if m:
        return f"scenario_{int(m.group('scenario'))}_iteration_{int(m.group('iteration'))}"
    m2 = EPISODE_TOKEN_RE.match(clean)
    if m2:
        return f"scenario_{int(m2.group('scenario'))}_iteration_{int(m2.group('iteration'))}"
    return clean.lower()


def split_labeled_episodes(
    descriptors: Sequence[EpisodeDescriptor],
    *,
    val_ratio: float = 0.25,
    val_episodes: Optional[Sequence[str] | str] = None,
    seed: int = 42,
) -> DatasetSplit:
    """
    Partition labeled episodes disjointly by atomic (scenario_id, iteration_id) pairs into
    train_descriptors and val_descriptors while placing unlabeled episodes in ignored_descriptors.
    """
    if val_ratio < 0.0 or val_ratio >= 1.0:
        raise ValueError(f"val_ratio must lie in [0.0, 1.0), got {val_ratio!r}.")

    ordered = sorted(descriptors, key=lambda d: (d.scenario_id, d.iteration_id))
    labeled = [d for d in ordered if d.has_ground_truth]
    unlabeled = [d for d in ordered if not d.has_ground_truth]

    if not labeled:
        raise ValueError("No labeled episodes (has_ground_truth == True) available for training/validation.")

    explicit_tokens: List[str] = []
    if isinstance(val_episodes, str):
        explicit_tokens = [tok.strip() for tok in val_episodes.split(",") if tok.strip()]
    elif val_episodes is not None:
        for item in val_episodes:
            for tok in str(item).split(","):
                if tok.strip():
                    explicit_tokens.append(tok.strip())

    if explicit_tokens:
        req_ids = {_normalize_episode_id_token(t) for t in explicit_tokens}
        labeled_by_id = {d.episode_id: d for d in labeled}
        unlabeled_ids = {d.episode_id for d in unlabeled}

        overlap_unlabeled = sorted(req_ids & unlabeled_ids)
        if overlap_unlabeled:
            raise ValueError(
                f"Unlabeled episode(s) {overlap_unlabeled} cannot be selected as validation episodes."
            )
        unknown = sorted(req_ids - set(labeled_by_id.keys()))
        if unknown:
            raise ValueError(
                f"Requested val_episodes {unknown} not found among labeled episodes {sorted(labeled_by_id.keys())}."
            )

        val_descs = [d for d in labeled if d.episode_id in req_ids]
        train_descs = [d for d in labeled if d.episode_id not in req_ids]
        if not train_descs:
            raise ValueError("At least one labeled episode must remain in train_descriptors.")
    elif len(labeled) < 2 or val_ratio <= 0.0:
        train_descs = list(labeled)
        val_descs = []
    else:
        n_val = min(len(labeled) - 1, max(1, int(round(val_ratio * len(labeled)))))
        rng = random.Random(seed)

        remaining_by_scen: Dict[int, List[EpisodeDescriptor]] = defaultdict(list)
        for d in labeled:
            remaining_by_scen[d.scenario_id].append(d)

        scen_tie_order = sorted(remaining_by_scen.keys())
        rng.shuffle(scen_tie_order)
        tie_rank = {s_id: rank for rank, s_id in enumerate(scen_tie_order)}

        val_selected: List[EpisodeDescriptor] = []
        while len(val_selected) < n_val:
            multi_scens = [s_id for s_id, eps in remaining_by_scen.items() if len(eps) >= 2]
            if multi_scens:
                multi_scens.sort(key=lambda s_id: (-len(remaining_by_scen[s_id]), tie_rank[s_id]))
                chosen_scen = multi_scens[0]
            else:
                single_scens = [s_id for s_id, eps in remaining_by_scen.items() if len(eps) == 1]
                single_scens.sort(key=lambda s_id: tie_rank[s_id])
                chosen_scen = single_scens[0]

            val_selected.append(remaining_by_scen[chosen_scen].pop())

        val_keys_set = {d.episode_key for d in val_selected}
        train_descs = [d for d in labeled if d.episode_key not in val_keys_set]
        val_descs = sorted(val_selected, key=lambda d: (d.scenario_id, d.iteration_id))

    train_keys = {d.episode_key for d in train_descs}
    val_keys = {d.episode_key for d in val_descs}
    assert train_keys.isdisjoint(val_keys), "Train and validation episode sets must be disjoint."
    assert train_keys | val_keys == {d.episode_key for d in labeled}

    return DatasetSplit(
        train_descriptors=tuple(train_descs),
        val_descriptors=tuple(val_descs),
        test_descriptors=(),
        ignored_descriptors=tuple(unlabeled),
    )


def select_test_episodes(descriptors: Sequence[EpisodeDescriptor]) -> DatasetSplit:
    """
    Select exclusively unlabeled episodes (has_ground_truth == False) for test-mode inference,
    placing all labeled episodes into ignored_descriptors without opening them.
    """
    ordered = sorted(descriptors, key=lambda d: (d.scenario_id, d.iteration_id))
    unlabeled = tuple(d for d in ordered if not d.has_ground_truth)
    labeled = tuple(d for d in ordered if d.has_ground_truth)
    return DatasetSplit(
        train_descriptors=(),
        val_descriptors=(),
        test_descriptors=unlabeled,
        ignored_descriptors=labeled,
    )


def _canonicalize_freq_band(freq_hz: float) -> Optional[str]:
    mhz = freq_hz * 1e-6
    if 400.0 <= mhz <= 460.0:
        return "433 MHZ"
    if 860.0 <= mhz <= 930.0:
        return "900 MHZ"
    if 1150.0 <= mhz <= 1350.0:
        return "1.2 GHZ"
    if 2350.0 <= mhz <= 2550.0:
        return "2.4 GHZ"
    if 5100.0 <= mhz <= 5950.0:
        return "5.8 GHZ"
    return None


def _parse_friend_dataframe(
    df: pd.DataFrame,
    serials: Set[str],
    models: Set[str],
    freqs_hz: List[float],
    freq_bands: Set[str],
    records: List[Dict[str, Any]],
) -> None:
    if df.empty:
        return

    clean_df = df.copy()
    clean_df.columns = [str(c).strip() for c in clean_df.columns]
    clean_df = clean_df.dropna(how="all")

    for _, row in clean_df.iterrows():
        rec: Dict[str, Any] = {}
        for raw_col, val in row.items():
            if pd.isna(val):
                continue
            s_val = str(val).strip()
            if not s_val or s_val.lower() in ("nan", "none", "null", "n/a", "-"):
                continue
            clean_col_name = str(raw_col).strip()
            col_key = re.sub(r"[^a-z0-9]+", "_", clean_col_name.lower()).strip("_")
            col_tokens = set(col_key.split("_"))
            rec[clean_col_name] = s_val

            is_freq_col = (
                any(tok in col_key for tok in ("freq", "band", "channel", "mhz", "ghz", "khz"))
                or ("rf" in col_tokens)
            )
            is_serial_col = (
                any(tok in col_key for tok in ("serial", "uas_id", "uav_id", "drone_id", "uid", "mac", "reg", "icao"))
                or ("sn" in col_tokens)
            )
            is_model_col = any(
                tok in col_key
                for tok in ("model", "platform", "aircraft", "airframe", "make", "drone", "uav", "uas", "type", "name")
            ) and not any(
                skip in col_key
                for skip in (
                    "team", "side", "affiliation", "force", "protocol", "class", "category",
                    "operator", "pilot", "status", "note", "comment", "remark", "desc", "count", "qty",
                )
            )

            if is_freq_col:
                freq_bands.add(s_val.strip().upper())
                for num_match in re.finditer(r"(\d+(?:\.\d+)?)\s*(ghz|mhz|khz|hz)?", s_val.lower()):
                    num = float(num_match.group(1))
                    unit = num_match.group(2) or ""
                    if unit == "ghz" or ("ghz" in col_key and not unit) or (not unit and 0.8 <= num <= 12.0):
                        hz = num * 1e9
                    elif unit == "mhz" or ("mhz" in col_key and not unit) or (not unit and 100.0 <= num <= 10000.0):
                        hz = num * 1e6
                    elif unit == "khz":
                        hz = num * 1e3
                    elif num > 1e7:
                        hz = num
                    else:
                        continue
                    freqs_hz.append(hz)
                    band = _canonicalize_freq_band(hz)
                    if band:
                        freq_bands.add(band)
            elif is_serial_col:
                norm_serial = s_val.strip().upper()
                if norm_serial:
                    serials.add(norm_serial)
            elif is_model_col:
                norm_model = s_val.strip().upper()
                if norm_model:
                    models.add(norm_model)

        if rec:
            records.append(rec)


def parse_friend_drone_list(source: pd.DataFrame | str | Path | bytes) -> FriendlyUASPriors:
    """
    Parse a standalone FriendDroneList DataFrame, CSV/XLSX path, or raw bytes buffer
    with whitespace-stripped headers and serial/model tokens (fixing 'Serial Number '
    and trailing-space serial values such as '1748FEV2HL7824051124 ').
    """
    serials: Set[str] = set()
    models: Set[str] = set()
    freqs_hz: List[float] = []
    freq_bands: Set[str] = set()
    records: List[Dict[str, Any]] = []

    dfs: List[pd.DataFrame] = []
    if isinstance(source, pd.DataFrame):
        dfs = [source]
    elif isinstance(source, (str, Path)):
        p = Path(source)
        raw_bytes = p.read_bytes()
        if p.suffix.lower() == ".csv":
            dfs = [_read_csv_bytes_robust(raw_bytes)]
        else:
            sheets = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=None)
            dfs = list(sheets.values()) if isinstance(sheets, dict) else [sheets]
    elif isinstance(source, (bytes, bytearray)):
        raw_b = bytes(source)
        try:
            sheets = pd.read_excel(io.BytesIO(raw_b), sheet_name=None)
            dfs = list(sheets.values()) if isinstance(sheets, dict) else [sheets]
        except Exception:
            dfs = [_read_csv_bytes_robust(raw_b)]

    for sheet_df in dfs:
        _parse_friend_dataframe(sheet_df, serials, models, freqs_hz, freq_bands, records)

    dedup_freqs = tuple(sorted(set(round(f, 1) for f in freqs_hz)))
    return FriendlyUASPriors(
        serial_numbers=frozenset(s.strip().upper() for s in serials if s.strip()),
        models=frozenset(m.strip().upper() for m in models if m.strip()),
        rf_frequencies_hz=dedup_freqs,
        rf_frequency_bands=frozenset(b.strip().upper() for b in freq_bands if b.strip()),
        raw_records=tuple(records),
    )


def load_friend_drone_priors(
    descriptor: EpisodeDescriptor,
    *,
    _open_zf: Optional[zipfile.ZipFile] = None,
) -> FriendlyUASPriors:
    """
    Parse optional FriendDroneList/*.xlsx or *.csv registries attached to an episode
    into FriendlyUASPriors for cooperative NATO 1241 Friendly identification.
    """
    if not descriptor.friend_drone_list_members:
        return FriendlyUASPriors()

    serials: Set[str] = set()
    models: Set[str] = set()
    freqs_hz: List[float] = []
    freq_bands: Set[str] = set()
    records: List[Dict[str, Any]] = []

    def _read_member_dfs(raw_bytes: bytes, member_name: str) -> List[pd.DataFrame]:
        if member_name.lower().endswith(".csv"):
            return [_read_csv_bytes_robust(raw_bytes)]
        sheets = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=None)
        return list(sheets.values()) if isinstance(sheets, dict) else [sheets]

    if descriptor.is_zip:
        if _open_zf is not None:
            for member in descriptor.friend_drone_list_members:
                with _open_zf.open(member) as f:
                    for sheet_df in _read_member_dfs(f.read(), member):
                        _parse_friend_dataframe(sheet_df, serials, models, freqs_hz, freq_bands, records)
        else:
            with zipfile.ZipFile(descriptor.root_path, "r") as zf:
                for member in descriptor.friend_drone_list_members:
                    with zf.open(member) as f:
                        for sheet_df in _read_member_dfs(f.read(), member):
                            _parse_friend_dataframe(sheet_df, serials, models, freqs_hz, freq_bands, records)
    else:
        for rel_member in descriptor.friend_drone_list_members:
            file_path = descriptor.root_path / Path(rel_member)
            for sheet_df in _read_member_dfs(file_path.read_bytes(), file_path.name):
                _parse_friend_dataframe(sheet_df, serials, models, freqs_hz, freq_bands, records)

    dedup_freqs = tuple(sorted(set(round(f, 1) for f in freqs_hz)))
    return FriendlyUASPriors(
        serial_numbers=frozenset(s.strip().upper() for s in serials if s.strip()),
        models=frozenset(m.strip().upper() for m in models if m.strip()),
        rf_frequencies_hz=dedup_freqs,
        rf_frequency_bands=frozenset(b.strip().upper() for b in freq_bands if b.strip()),
        raw_records=tuple(records),
    )


load_friendly_uas_priors = load_friend_drone_priors


def _iter_zip_episode_members(
    zf: zipfile.ZipFile,
    descriptor: EpisodeDescriptor,
    include_ground_truth: bool,
) -> Iterator[Tuple[str, str, pd.DataFrame]]:
    for member in descriptor.sensor_members:
        basename = PurePosixPath(member.replace("\\", "/")).name
        with zf.open(member) as f:
            raw_b = f.read()
        df = _read_csv_bytes_robust(raw_b)
        if not df.empty:
            yield "sensor", basename, df

    if include_ground_truth:
        for member in descriptor.ground_truth_members:
            basename = PurePosixPath(member.replace("\\", "/")).name
            with zf.open(member) as f:
                raw_b = f.read()
            df = _read_csv_bytes_robust(raw_b)
            if not df.empty:
                yield "ground_truth", basename, df


def iter_episode_csv_sources(
    descriptor: EpisodeDescriptor,
    *,
    include_ground_truth: bool = True,
    _open_zf: Optional[zipfile.ZipFile] = None,
) -> Iterator[Tuple[str, str, pd.DataFrame]]:
    """
    Yield (category, basename, DataFrame) for a single EpisodeDescriptor.
    When include_ground_truth=False (test/extrapolation), GroundTruthData files are never opened.
    """
    if descriptor.is_zip:
        if _open_zf is not None:
            yield from _iter_zip_episode_members(_open_zf, descriptor, include_ground_truth)
        else:
            with zipfile.ZipFile(descriptor.root_path, "r") as zf:
                yield from _iter_zip_episode_members(zf, descriptor, include_ground_truth)
    else:
        for rel_member in descriptor.sensor_members:
            csv_path = descriptor.root_path / Path(rel_member)
            df = _read_csv_path_robust(csv_path)
            if not df.empty:
                yield "sensor", csv_path.name, df

        if include_ground_truth:
            for rel_member in descriptor.ground_truth_members:
                csv_path = descriptor.root_path / Path(rel_member)
                df = _read_csv_path_robust(csv_path)
                if not df.empty:
                    yield "ground_truth", csv_path.name, df


def compute_episode_origin(
    descriptor: EpisodeDescriptor,
    *,
    include_ground_truth: bool = True,
    origin_lla_prior: Optional[Sequence[float]] = None,
    swap_lat_lon: bool = False,
    _open_zf: Optional[zipfile.ZipFile] = None,
) -> LocalNEUFrame:
    """Compute the GT-preferred LocalNEUFrame origin for an episode without building CanonicalMeasurements."""
    raw_datasets = list(
        iter_episode_csv_sources(descriptor, include_ground_truth=include_ground_truth, _open_zf=_open_zf)
    )
    return compute_scenario_origin(
        raw_datasets,
        origin_lla_prior=origin_lla_prior,
        swap_lat_lon=swap_lat_lon,
    )


def ingest_episode(
    descriptor: EpisodeDescriptor,
    *,
    mode: IngestionMode = "auto",
    frame: Optional[LocalNEUFrame] = None,
    origin_lla_prior: Optional[Sequence[float]] = None,
    swap_lat_lon: bool = False,
    _open_zf: Optional[zipfile.ZipFile] = None,
) -> IngestedEpisode:
    """
    Ingest a single 'Scenario <N>/Iteration <M>' episode into normalized Stage 1 structures.
    """
    effective_mode: Literal["train", "val", "test", "extrapolate"]
    if mode == "test":
        include_gt = False
        effective_mode = "test"
    elif mode == "extrapolate":
        include_gt = False
        effective_mode = "extrapolate"
    elif mode in ("train", "train_val"):
        if not descriptor.has_ground_truth:
            raise FileNotFoundError(
                f"Episode '{descriptor.display_name}' lacks GroundTruthData CSVs required for mode={mode!r}."
            )
        include_gt = True
        effective_mode = "train"
    elif mode == "val":
        if not descriptor.has_ground_truth:
            raise FileNotFoundError(
                f"Episode '{descriptor.display_name}' lacks GroundTruthData CSVs required for mode='val'."
            )
        include_gt = True
        effective_mode = "val"
    elif mode == "auto":
        include_gt = descriptor.has_ground_truth
        effective_mode = "train" if include_gt else "extrapolate"
    else:
        raise ValueError(
            f"Invalid ingestion mode {mode!r}; expected 'train_val', 'train', 'val', 'test', 'auto', or 'extrapolate'."
        )

    raw_datasets = list(
        iter_episode_csv_sources(descriptor, include_ground_truth=include_gt, _open_zf=_open_zf)
    )
    ep_frame = (
        frame
        if frame is not None
        else compute_scenario_origin(
            raw_datasets,
            origin_lla_prior=origin_lla_prior,
            swap_lat_lon=swap_lat_lon,
        )
    )
    friend_priors = load_friend_drone_priors(descriptor, _open_zf=_open_zf)

    gt_tracks: List[GroundTruthTrack] = []
    measurements: List[CanonicalMeasurement] = []
    for cat, basename, df in raw_datasets:
        if cat == "ground_truth":
            gt_tracks.append(
                load_ground_truth(
                    basename,
                    df,
                    ep_frame,
                    scenario_id=descriptor.scenario_id,
                    iteration_id=descriptor.iteration_id,
                )
            )
        else:
            meta = parse_sensor_filename(basename)
            measurements.extend(
                ingest_sensor_dataframe(
                    meta,
                    df,
                    ep_frame,
                    scenario_id=descriptor.scenario_id,
                    iteration_id=descriptor.iteration_id,
                    force_swap_lat_lon=swap_lat_lon,
                )
            )

    measurements.sort(key=lambda m: m.timestamp_ns)
    return IngestedEpisode(
        descriptor=descriptor,
        mode=effective_mode,
        frame=ep_frame,
        measurements=measurements,
        gt_tracks=gt_tracks,
        friend_priors=friend_priors,
    )


def iter_ingested_episodes(
    input_path: str | Path,
    *,
    mode: IngestionMode = "auto",
    scenarios: Optional[Sequence[int]] = None,
    iterations: Optional[Sequence[int]] = None,
    share_scenario_origin: bool = False,
    skip_missing_gt_in_train: bool = False,
    only_unlabeled_in_extrapolate: bool = False,
    allow_single_episode_fallback: bool = False,
    origin_lla_prior: Optional[Sequence[float]] = None,
    swap_lat_lon: bool = False,
) -> Iterator[IngestedEpisode]:
    """Lazily stream normalized IngestedEpisode objects in numeric (scenario_id, iteration_id) order."""
    if mode not in ("train_val", "train", "val", "test", "auto", "extrapolate"):
        raise ValueError(f"Invalid ingestion mode {mode!r}.")

    descriptors = discover_episodes(
        input_path,
        allow_single_episode_fallback=allow_single_episode_fallback,
    )

    scenario_filter = set(int(s) for s in scenarios) if scenarios is not None else None
    iteration_filter = set(int(i) for i in iterations) if iterations is not None else None

    selected: List[EpisodeDescriptor] = []
    for desc in descriptors:
        if scenario_filter is not None and desc.scenario_id not in scenario_filter:
            continue
        if iteration_filter is not None and desc.iteration_id not in iteration_filter:
            continue
        if mode == "train_val" and not desc.has_ground_truth:
            continue
        if mode == "train" and skip_missing_gt_in_train and not desc.has_ground_truth:
            continue
        if mode == "test" and desc.has_ground_truth:
            continue
        if mode == "extrapolate" and only_unlabeled_in_extrapolate and desc.has_ground_truth:
            continue
        selected.append(desc)

    scenario_frames: Dict[int, LocalNEUFrame] = {}
    ep_ingest_mode: IngestionMode = "train" if mode == "train_val" else mode

    if selected and selected[0].is_zip:
        with zipfile.ZipFile(selected[0].root_path, "r") as zf:
            for desc in selected:
                shared_frame = scenario_frames.get(desc.scenario_id) if share_scenario_origin else None
                episode = ingest_episode(
                    desc,
                    mode=ep_ingest_mode,
                    frame=shared_frame,
                    origin_lla_prior=origin_lla_prior,
                    swap_lat_lon=swap_lat_lon,
                    _open_zf=zf,
                )
                if share_scenario_origin and desc.scenario_id not in scenario_frames:
                    scenario_frames[desc.scenario_id] = episode.frame
                yield episode
    else:
        for desc in selected:
            shared_frame = scenario_frames.get(desc.scenario_id) if share_scenario_origin else None
            episode = ingest_episode(
                desc,
                mode=ep_ingest_mode,
                frame=shared_frame,
                origin_lla_prior=origin_lla_prior,
                swap_lat_lon=swap_lat_lon,
            )
            if share_scenario_origin and desc.scenario_id not in scenario_frames:
                scenario_frames[desc.scenario_id] = episode.frame
            yield episode


def ingest_all_episodes(
    input_path: str | Path,
    *,
    mode: IngestionMode = "auto",
    scenarios: Optional[Sequence[int]] = None,
    iterations: Optional[Sequence[int]] = None,
    share_scenario_origin: bool = False,
    skip_missing_gt_in_train: bool = False,
    only_unlabeled_in_extrapolate: bool = False,
    allow_single_episode_fallback: bool = False,
    origin_lla_prior: Optional[Sequence[float]] = None,
    swap_lat_lon: bool = False,
) -> List[IngestedEpisode]:
    """Eagerly load and return all matching 'Scenario <N>/Iteration <M>' episodes."""
    return list(
        iter_ingested_episodes(
            input_path,
            mode=mode,
            scenarios=scenarios,
            iterations=iterations,
            share_scenario_origin=share_scenario_origin,
            skip_missing_gt_in_train=skip_missing_gt_in_train,
            only_unlabeled_in_extrapolate=only_unlabeled_in_extrapolate,
            allow_single_episode_fallback=allow_single_episode_fallback,
            origin_lla_prior=origin_lla_prior,
            swap_lat_lon=swap_lat_lon,
        )
    )


def iter_csv_sources(
    input_path: str | Path,
    *,
    include_ground_truth: bool = True,
) -> Iterator[Tuple[str, str, pd.DataFrame]]:
    """
    Yield (category, basename, DataFrame) for every CSV inside a single-episode .zip archive or folder.
    Preserved for backward compatibility with single-episode tools and unit tests.
    """
    path = Path(input_path)
    if path.is_file() and path.suffix.lower() == ".zip":
        episodes = _discover_episodes_in_zip(path)
        if len(episodes) > 1:
            warnings.warn(
                f"Archive '{path}' contains {len(episodes)} 'Scenario <N>/Iteration <M>' episodes; "
                f"use iter_ingested_episodes() instead of iter_csv_sources() to avoid merging episodes.",
                RuntimeWarning,
            )
        with zipfile.ZipFile(path, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/") or not member.lower().endswith(".csv"):
                    continue
                parts = PurePosixPath(member.replace("\\", "/")).parts
                if _is_ignored_path_parts(parts, parts[-1]):
                    continue
                member_path = Path(member)
                basename = member_path.name
                category = (
                    "ground_truth"
                    if _is_ground_truth_member(str(member_path.parent), basename)
                    else "sensor"
                )
                if category == "ground_truth" and not include_ground_truth:
                    continue
                with zf.open(member) as f:
                    df = _read_csv_bytes_robust(f.read())
                if not df.empty:
                    yield category, basename, df
    elif path.is_dir():
        episodes = _discover_episodes_in_dir(path)
        if len(episodes) > 1:
            warnings.warn(
                f"Directory '{path}' contains {len(episodes)} 'Scenario <N>/Iteration <M>' episodes; "
                f"use iter_ingested_episodes() instead of iter_csv_sources() to avoid merging episodes.",
                RuntimeWarning,
            )
        for csv_path in sorted(path.rglob("*.csv")):
            rel_parts = csv_path.relative_to(path).parts
            if _is_ignored_path_parts(rel_parts, csv_path.name):
                continue
            basename = csv_path.name
            rel_parent = str(csv_path.relative_to(path).parent)
            category = "ground_truth" if _is_ground_truth_member(rel_parent, basename) else "sensor"
            if category == "ground_truth" and not include_ground_truth:
                continue
            df = _read_csv_path_robust(csv_path)
            if not df.empty:
                yield category, basename, df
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
    valid = dt.notna().to_numpy()
    naive_utc = dt.dt.tz_convert("UTC").dt.tz_localize(None)
    if hasattr(naive_utc.dt, "as_unit"):
        ns_arr = naive_utc.dt.as_unit("ns").to_numpy(dtype="datetime64[ns]").astype(np.int64)
    else:
        ns_arr = naive_utc.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return ns_arr, valid


def _parse_exact_numeric_epoch_ns(series: pd.Series, exp10: int, num_vals: np.ndarray) -> np.ndarray:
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
    n = len(series)
    if n == 0:
        return np.empty(0, dtype=np.int64)

    num_vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    finite_num = num_vals[np.isfinite(num_vals) & (num_vals > 0)]
    if finite_num.size >= max(1, int(0.8 * series.notna().sum())):
        med = float(np.median(finite_num))
        if med > 1e17:
            exp10: Optional[int] = 0
        elif med > 1e14:
            exp10 = 3
        elif med > 1e11:
            exp10 = 6
        elif med > 1e8:
            exp10 = 9
        else:
            exp10 = None
        if exp10 is not None:
            return _parse_exact_numeric_epoch_ns(series, exp10, num_vals)

    dt = pd.to_datetime(series, utc=True, format="ISO8601", errors="coerce")
    ns_arr, valid = _dt_series_to_ns(dt)

    if not np.all(valid):
        valid = valid.copy()
        mask_na = ~valid
        dt_fb = cast(pd.Series, pd.to_datetime(series.iloc[np.flatnonzero(mask_na)], utc=True, errors="coerce"))
        ns_fb, valid_fb = _dt_series_to_ns(dt_fb)
        na_indices = np.flatnonzero(mask_na)
        ns_arr[na_indices[valid_fb]] = ns_fb[valid_fb]
        valid[na_indices[valid_fb]] = True

    return np.where(valid, ns_arr, -1)


def normalize_columns(df: pd.DataFrame) -> Dict[str, str]:
    return {re.sub(r"[\s\ufeff]+", "", str(c)).lower(): c for c in df.columns}


def _get_col(df: pd.DataFrame, col_map: Dict[str, str], *candidates: str) -> Optional[pd.Series]:
    for cand in candidates:
        key = re.sub(r"[\s\ufeff]+", "", cand).lower()
        if key in col_map:
            return df[col_map[key]]
    return None


def _numeric(series: Optional[pd.Series], n: int) -> np.ndarray:
    if series is None:
        return np.full(n, np.nan, dtype=np.float64)
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)


def _valid_geodetic_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(lat)
        & np.isfinite(lon)
        & (np.abs(lat) <= 90.0)
        & (np.abs(lon) <= 180.0)
        & ~((np.abs(lat) < 1e-6) & (np.abs(lon) < 1e-6))
    )


def _is_null_island_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    return np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) < 1e-6) & (np.abs(lon) < 1e-6)


def _velocity_unit_scales(series: Optional[pd.Series], n: int) -> np.ndarray:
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
    Column-wide azimuth unit detector: converts whole column from degrees to radians
    when coordinateSystem specifies degrees, max(|az|) > 2*pi + 0.05, min(az) < -pi - 0.05,
    or error column magnitudes indicate degrees—preventing near-zero degree bearings
    from being misread as radians.
    """
    if coord_sys is not None:
        tokens = " ".join(str(v).lower() for v in coord_sys.dropna().unique()[:10])
        has_deg = ("deg" in tokens) or ("°" in tokens)
        has_rad = "rad" in tokens
        if has_deg and not has_rad:
            return float(np.pi / 180.0)
        if has_rad and not has_deg:
            return 1.0

    finite_signed = values[np.isfinite(values)]
    if finite_signed.size == 0:
        return 1.0

    max_abs = float(np.max(np.abs(finite_signed)))
    min_val = float(np.min(finite_signed))
    if max_abs > 2.0 * np.pi + 0.05 or min_val < -np.pi - 0.05:
        return float(np.pi / 180.0)

    if err_values is not None:
        pos_err = err_values[np.isfinite(err_values) & (err_values > 0.0)]
        if pos_err.size > 0 and float(np.median(pos_err)) > 0.35 and max_abs <= 360.0:
            return float(np.pi / 180.0)

    return 1.0


def detect_elevation_scale_to_rad(
    values: np.ndarray,
    az_scale: float,
    coord_sys: Optional[pd.Series] = None,
) -> float:
    """
    Column-wide elevation unit detector: converts whole column from degrees to radians
    when azimuth is in degrees, coordinateSystem indicates degrees, or max(|el|) > pi/2 + 0.05.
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
    if float(np.max(finite)) > 0.5 * np.pi + 0.05:
        return float(np.pi / 180.0)
    return 1.0


def detect_error_is_degrees(
    err_x: np.ndarray,
    err_y: np.ndarray,
    canonical_sensor_id: str,
    coord_sys: Optional[pd.Series] = None,
) -> bool:
    if coord_sys is not None:
        if _coord_sys_implies_radians(coord_sys):
            return False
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


_detect_azimuth_scale_to_rad = detect_azimuth_scale_to_rad
_detect_elevation_scale_to_rad = detect_elevation_scale_to_rad


def _detect_error_is_degrees(err_vals: np.ndarray, sensor_id: str) -> bool:
    return detect_error_is_degrees(err_vals, np.empty(0, dtype=np.float64), sensor_id)


def _coord_sys_implies_lat_lng_in_xy(cs_series: Optional[pd.Series]) -> bool:
    """
    Detect explicit LAT_LNG / LAT_LON coordinateSystem tags where sensor CSV writers
    placed latitude in *_x and longitude in *_y, or vice versa.
    """
    if cs_series is None:
        return False
    tokens = " ".join(str(v).strip().upper() for v in cs_series.dropna().unique()[:10])
    return ("LAT_LNG" in tokens) or ("LAT_LON" in tokens) or ("WGS84_LAT_LON" in tokens)


def _coord_sys_implies_radians(cs_series: Optional[pd.Series]) -> bool:
    """
    Return True when coordinateSystem explicitly specifies radians for Cartesian LLA
    coordinates (e.g. LOCATION_COORDINATE_SYSTEM_LAT_LNG_RAD_M) rather than degrees
    or polar/bearing angles. Never matches 'RADAR'.
    """
    if cs_series is None:
        return False
    non_null = cs_series.dropna()
    if non_null.empty:
        return False
    for raw_val in non_null.unique()[:10]:
        u = str(raw_val).strip().upper()
        if not u or any(tok in u for tok in _POLAR_COORD_SYS_TOKENS):
            continue
        has_rad = bool(_RAD_COORD_SYS_RE.search(u))
        has_deg = ("DEG" in u) or ("°" in u)
        if has_rad and not has_deg:
            return True
    return False


def _convert_lla_radians_to_degrees(
    raw_lat: np.ndarray,
    raw_lon: np.ndarray,
    coord_sys: Optional[pd.Series] = None,
    fallback_coord_sys: Optional[pd.Series] = None,
    *,
    origin_lat_deg: Optional[float] = None,
    origin_lon_deg: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert LLA (lat, lon) arrays from radians to degrees when coordinateSystem
    (or fallback_coord_sys) indicates radians (e.g. LAT_LNG_RAD_M on Delta_EGOI),
    or when an untagged coordinate array is unambiguously in radians relative to
    the scenario origin. Preserves Null-Island (0, 0) and prevents double conversion.

    Returns (lat_deg_out, lon_deg_out, converted_mask).
    """
    lat_out = raw_lat.copy()
    lon_out = raw_lon.copy()
    n = lat_out.size
    converted = np.zeros(n, dtype=bool)
    if n == 0:
        return lat_out, lon_out, converted

    rad_lat_lim = 0.5 * math.pi + 1e-4
    rad_lon_lim = math.pi + 1e-4
    null_isl = _is_null_island_mask(raw_lat, raw_lon)
    # Check radian bounds in both direct and potentially (lon, lat)-swapped orders
    in_rad_direct = (np.abs(raw_lat) <= rad_lat_lim) & (np.abs(raw_lon) <= rad_lon_lim)
    in_rad_swapped = (np.abs(raw_lon) <= rad_lat_lim) & (np.abs(raw_lat) <= rad_lon_lim)
    valid_rad = np.isfinite(raw_lat) & np.isfinite(raw_lon) & (~null_isl) & (in_rad_direct | in_rad_swapped)
    if not np.any(valid_rad):
        return lat_out, lon_out, converted

    eff_cs = coord_sys if (coord_sys is not None and not coord_sys.dropna().empty) else fallback_coord_sys
    explicit_rad_mask = np.zeros(n, dtype=bool)
    if eff_cs is not None and len(eff_cs) == n:
        cs_non_null = eff_cs.dropna()
        if not cs_non_null.empty:
            uniq_vals = cs_non_null.unique()
            if len(uniq_vals) == 1:
                if _coord_sys_implies_radians(eff_cs):
                    explicit_rad_mask = valid_rad.copy()
            else:
                rad_tokens: Set[str] = set()
                for uv in uniq_vals:
                    u = str(uv).strip().upper()
                    if (
                        u
                        and not any(tok in u for tok in _POLAR_COORD_SYS_TOKENS)
                        and _RAD_COORD_SYS_RE.search(u)
                        and ("DEG" not in u)
                        and ("°" not in u)
                    ):
                        rad_tokens.add(str(uv))
                if rad_tokens:
                    row_is_rad = eff_cs.isin(rad_tokens).to_numpy(dtype=bool)
                    explicit_rad_mask = valid_rad & row_is_rad
    elif eff_cs is not None and _coord_sys_implies_radians(eff_cs):
        explicit_rad_mask = valid_rad.copy()

    has_origin = (
        origin_lat_deg is not None
        and origin_lon_deg is not None
        and math.isfinite(float(origin_lat_deg))
        and math.isfinite(float(origin_lon_deg))
    )

    if np.any(explicit_rad_mask):
        apply_mask = explicit_rad_mask
        if has_origin:
            lat0 = float(origin_lat_deg)  # type: ignore[arg-type]
            lon0 = float(origin_lon_deg)  # type: ignore[arg-type]
            idx = np.flatnonzero(explicit_rad_mask)
            la_r, lo_r = raw_lat[idx], raw_lon[idx]
            med_la, med_lo = float(np.median(la_r)), float(np.median(lo_r))
            d_orig = min(math.hypot(med_la - lat0, med_lo - lon0), math.hypot(med_lo - lat0, med_la - lon0))
            med_dla, med_dlo = math.degrees(med_la), math.degrees(med_lo)
            d_deg = min(math.hypot(med_dla - lat0, med_dlo - lon0), math.hypot(med_dlo - lat0, med_dla - lon0))
            # Refuse conversion if explicit RAD header wraps data that is already in degrees near origin
            if d_orig <= 1.0 and d_deg > 1.0:
                apply_mask = np.zeros(n, dtype=bool)
        if np.any(apply_mask):
            lat_out[apply_mask] = np.degrees(raw_lat[apply_mask])
            lon_out[apply_mask] = np.degrees(raw_lon[apply_mask])
            converted[apply_mask] = True
            return lat_out, lon_out, converted

    # Fallback heuristic when header is missing/mislabeled: require unmistakable radian scale vs origin
    if has_origin:
        lat0 = float(origin_lat_deg)  # type: ignore[arg-type]
        lon0 = float(origin_lon_deg)  # type: ignore[arg-type]
        idx = np.flatnonzero(valid_rad)
        la_r, lo_r = raw_lat[idx], raw_lon[idx]
        med_la, med_lo = float(np.median(la_r)), float(np.median(lo_r))
        med_d_orig = min(math.hypot(med_la - lat0, med_lo - lon0), math.hypot(med_lo - lat0, med_la - lon0))
        med_dla, med_dlo = math.degrees(med_la), math.degrees(med_lo)
        med_d_deg = min(math.hypot(med_dla - lat0, med_dlo - lon0), math.hypot(med_dlo - lat0, med_dla - lon0))
        if med_d_orig > 1.0 and med_d_deg < 1.0 and med_d_deg < 0.05 * med_d_orig:
            lat_out[valid_rad] = np.degrees(raw_lat[valid_rad])
            lon_out[valid_rad] = np.degrees(raw_lon[valid_rad])
            converted[valid_rad] = True

    return lat_out, lon_out, converted


def _resolve_file_latlon_orientation(
    raw_lat: np.ndarray,
    raw_lon: np.ndarray,
    origin_lat_deg: float,
    origin_lon_deg: float,
    *,
    force_swap: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-file mirror-swap consensus + wide-radius row fallback:
      1. If force_swap is True and swapped values satisfy |lat| <= 90, |lon| <= 180, swap whole file.
      2. If whole-file median angular distance to episode origin satisfies
         med_d_orig > 1.0 deg AND med_d_swap < 1.0 deg (with valid swapped geodetics), swap whole file.
      3. Row-level fallback for isolated mirrored rows far from origin (d_orig > 1.0 deg and d_swap < 0.5 deg),
         plus rows where |raw_lat| > 90 and |raw_lon| <= 90.
    Returns (lat_out, lon_out, swapped_mask).
    """
    lat_out = raw_lat.copy()
    lon_out = raw_lon.copy()
    n = lat_out.size
    swapped_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return lat_out, lon_out, swapped_mask

    orig_valid = _valid_geodetic_mask(raw_lat, raw_lon)
    swap_valid = _valid_geodetic_mask(raw_lon, raw_lat)

    if force_swap:
        can_swap = swap_valid
        lat_out[can_swap] = raw_lon[can_swap]
        lon_out[can_swap] = raw_lat[can_swap]
        swapped_mask[can_swap] = True
        return lat_out, lon_out, swapped_mask

    both_or_either = orig_valid | swap_valid
    if not np.any(both_or_either):
        return lat_out, lon_out, swapped_mask

    d_orig = np.where(
        orig_valid,
        np.hypot(raw_lat - origin_lat_deg, raw_lon - origin_lon_deg),
        np.inf,
    )
    d_swap = np.where(
        swap_valid,
        np.hypot(raw_lon - origin_lat_deg, raw_lat - origin_lon_deg),
        np.inf,
    )

    eval_idx = np.flatnonzero(both_or_either)
    med_d_orig = float(np.median(d_orig[eval_idx]))
    med_d_swap = float(np.median(d_swap[eval_idx]))

    if med_d_orig > 1.0 and med_d_swap < 1.0 and np.any(swap_valid):
        lat_out[swap_valid] = raw_lon[swap_valid]
        lon_out[swap_valid] = raw_lat[swap_valid]
        swapped_mask[swap_valid] = True
        return lat_out, lon_out, swapped_mask

    row_swap = swap_valid & (
        (~orig_valid)
        | ((d_orig > 1.0) & (d_swap < 0.5))
    )
    if np.any(row_swap):
        lat_out[row_swap] = raw_lon[row_swap]
        lon_out[row_swap] = raw_lat[row_swap]
        swapped_mask[row_swap] = True

    return lat_out, lon_out, swapped_mask


def _validate_unlabeled_origin_against_prior(
    cand_lat: float,
    cand_lon: float,
    *,
    origin_lla_prior: Optional[Sequence[float]] = None,
    swap_lat_lon: bool = False,
) -> Tuple[float, float]:
    """
    Validate unlabeled episode origin (e.g. Scenario 2 / Iteration 1) against training-campaign
    geodetic bounds or explicit swap_lat_lon=True so universal (lon, lat) column swaps in
    LAT_LNG sensor files cannot invert (lat0, lon0) by thousands of kilometers.
    """
    can_swap = abs(cand_lon) <= 90.0 and abs(cand_lat) <= 180.0
    if abs(cand_lat) > 90.0 and can_swap:
        return cand_lon, cand_lat

    if swap_lat_lon and can_swap:
        return cand_lon, cand_lat

    if origin_lla_prior is not None and len(origin_lla_prior) >= 2:
        p_lat = float(origin_lla_prior[0])
        p_lon = float(origin_lla_prior[1])
        if np.isfinite(p_lat) and np.isfinite(p_lon):
            d_orig = math.hypot(cand_lat - p_lat, cand_lon - p_lon) if "math" in globals() else float(
                np.hypot(cand_lat - p_lat, cand_lon - p_lon)
            )
            d_swap = float(np.hypot(cand_lon - p_lat, cand_lat - p_lon)) if can_swap else float("inf")
            if d_orig > 1.0 and d_swap < min(1.0, 0.5 * d_orig):
                return cand_lon, cand_lat

    return cand_lat, cand_lon


def _geometric_medoid_2d(lats: Sequence[float], lons: Sequence[float]) -> Tuple[float, float]:
    arr = np.column_stack([np.asarray(lats, dtype=np.float64), np.asarray(lons, dtype=np.float64)])
    if arr.shape[0] == 1:
        return float(arr[0, 0]), float(arr[0, 1])
    if arr.shape[0] <= 2:
        return float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
    diff = arr[:, None, :] - arr[None, :, :]
    dists = np.sum(np.hypot(diff[:, :, 0], diff[:, :, 1]), axis=1)
    best_idx = int(np.argmin(dists))
    return float(arr[best_idx, 0]), float(arr[best_idx, 1])


def compute_scenario_origin(
    raw_datasets: List[Tuple[str, str, pd.DataFrame]],
    *,
    origin_lla_prior: Optional[Sequence[float]] = None,
    swap_lat_lon: bool = False,
) -> LocalNEUFrame:
    """
    GT-Preferred 3-Tier origin estimator for the episode LocalNEUFrame:
      1. Tier 2 (GT-preferred): Dronetag ground truth coordinates (GroundTruthData/) when present,
         preventing universal (lon, lat) mislabeling in LAT_LNG sensor CSVs from flipping (lat0, lon0).
      2. Tier 1: Static sensor site poses (SensorData/), validated against origin_lla_prior / swap_lat_lon.
      3. Tier 3: Sensor-reported target coordinates (SensorData/), validated against origin_lla_prior / swap_lat_lon.
    """
    gt_lats: List[float] = []
    gt_lons: List[float] = []
    gt_alts: List[float] = []

    # Priority 1 (Tier 2 GT): Unambiguous Dronetag latitude/longitude columns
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
        alt_v = _numeric(_get_col(df, cmap, "geo_altitude", "altitude"), len(df))
        valid = _valid_geodetic_mask(lat_v, lon_v)
        if np.any(valid):
            gt_lats.append(float(np.median(lat_v[valid])))
            gt_lons.append(float(np.median(lon_v[valid])))
            alt_fin = alt_v[valid & np.isfinite(alt_v)]
            if alt_fin.size > 0:
                gt_alts.append(float(np.median(alt_fin)))

    if gt_lats:
        return LocalNEUFrame(
            origin_lat_deg=float(np.median(gt_lats)),
            origin_lon_deg=float(np.median(gt_lons)),
            origin_alt_m=float(np.median(gt_alts)) if gt_alts else 0.0,
        )

    # Priority 2 (Tier 1 Static Sensor Poses) on unlabeled episodes
    pose_lats: List[float] = []
    pose_lons: List[float] = []
    pose_alts: List[float] = []
    for cat, _, df in raw_datasets:
        if cat != "sensor" or df.empty:
            continue
        cmap = normalize_columns(df)
        sx = _numeric(_get_col(df, cmap, "sensor_location_x"), len(df))
        sy = _numeric(_get_col(df, cmap, "sensor_location_y"), len(df))
        sz = _numeric(_get_col(df, cmap, "sensor_location_z"), len(df))
        sens_cs = _get_col(df, cmap, "sensor_location_coordinateSystem")
        loc_cs = _get_col(df, cmap, "location_coordinateSystem")
        sy, sx, _ = _convert_lla_radians_to_degrees(sy, sx, sens_cs, loc_cs)

        valid_std = _valid_geodetic_mask(sy, sx)
        valid_swp = _valid_geodetic_mask(sx, sy)
        if np.any(valid_std):
            cand_lat = float(np.median(sy[valid_std]))
            cand_lon = float(np.median(sx[valid_std]))
            cand_lat, cand_lon = _validate_unlabeled_origin_against_prior(
                cand_lat,
                cand_lon,
                origin_lla_prior=origin_lla_prior,
                swap_lat_lon=swap_lat_lon,
            )
            pose_lats.append(cand_lat)
            pose_lons.append(cand_lon)
            sz_fin = sz[valid_std & np.isfinite(sz)]
            if sz_fin.size > 0:
                pose_alts.append(float(np.median(sz_fin)))
        elif np.any(valid_swp):
            cand_lat = float(np.median(sx[valid_swp]))
            cand_lon = float(np.median(sy[valid_swp]))
            pose_lats.append(cand_lat)
            pose_lons.append(cand_lon)
            sz_fin = sz[valid_swp & np.isfinite(sz)]
            if sz_fin.size > 0:
                pose_alts.append(float(np.median(sz_fin)))

    if pose_lats:
        med_lat, med_lon = _geometric_medoid_2d(pose_lats, pose_lons)
        med_lat, med_lon = _validate_unlabeled_origin_against_prior(
            med_lat,
            med_lon,
            origin_lla_prior=origin_lla_prior,
            swap_lat_lon=swap_lat_lon,
        )
        return LocalNEUFrame(
            origin_lat_deg=med_lat,
            origin_lon_deg=med_lon,
            origin_alt_m=float(np.median(pose_alts)) if pose_alts else 0.0,
        )

    # Priority 3 (Tier 3 Target Coordinates) fallback
    tgt_lats: List[float] = []
    tgt_lons: List[float] = []
    tgt_alts: List[float] = []
    for cat, _, df in raw_datasets:
        if cat != "sensor" or df.empty:
            continue
        cmap = normalize_columns(df)
        tx = _numeric(_get_col(df, cmap, "location_x"), len(df))
        ty = _numeric(_get_col(df, cmap, "location_y"), len(df))
        tz = _numeric(_get_col(df, cmap, "location_z"), len(df))
        loc_cs = _get_col(df, cmap, "location_coordinateSystem")
        ty, tx, _ = _convert_lla_radians_to_degrees(ty, tx, loc_cs)
        valid_std = _valid_geodetic_mask(ty, tx)
        valid_swp = _valid_geodetic_mask(tx, ty)
        if np.any(valid_std):
            cand_lat = float(np.median(ty[valid_std]))
            cand_lon = float(np.median(tx[valid_std]))
            cand_lat, cand_lon = _validate_unlabeled_origin_against_prior(
                cand_lat,
                cand_lon,
                origin_lla_prior=origin_lla_prior,
                swap_lat_lon=swap_lat_lon,
            )
            tgt_lats.append(cand_lat)
            tgt_lons.append(cand_lon)
            tz_fin = tz[valid_std & np.isfinite(tz)]
            if tz_fin.size > 0:
                tgt_alts.append(float(np.median(tz_fin)))
        elif np.any(valid_swp):
            tgt_lats.append(float(np.median(tx[valid_swp])))
            tgt_lons.append(float(np.median(ty[valid_swp])))
            tz_fin = tz[valid_swp & np.isfinite(tz)]
            if tz_fin.size > 0:
                tgt_alts.append(float(np.median(tz_fin)))

    if not tgt_lats:
        raise ValueError("Unable to determine scenario origin: no valid coordinates found.")

    med_lat, med_lon = _geometric_medoid_2d(tgt_lats, tgt_lons)
    med_lat, med_lon = _validate_unlabeled_origin_against_prior(
        med_lat,
        med_lon,
        origin_lla_prior=origin_lla_prior,
        swap_lat_lon=swap_lat_lon,
    )
    return LocalNEUFrame(
        origin_lat_deg=med_lat,
        origin_lon_deg=med_lon,
        origin_alt_m=float(np.median(tgt_alts)) if tgt_alts else 0.0,
    )


def load_ground_truth(
    basename: str,
    df: pd.DataFrame,
    frame: LocalNEUFrame,
    *,
    scenario_id: Optional[int] = None,
    iteration_id: Optional[int] = None,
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
    alt_arr = _numeric(_get_col(out, cmap, "geo_altitude", "altitude"), len(out))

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
            scenario_id=scenario_id,
            iteration_id=iteration_id,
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
        scenario_id=scenario_id,
        iteration_id=iteration_id,
    )


def _finalize_noise(stds: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    clean = np.where(np.isfinite(stds) & (stds > 0.0), stds, np.nan)
    if np.all(np.isfinite(clean)):
        return np.diag(clean ** 2), clean
    if np.any(np.isfinite(clean)):
        return None, clean
    return None, None


def _pick_str(primary: Optional[pd.Series], secondary: Optional[pd.Series], idx: int) -> Optional[str]:
    if primary is not None and pd.notna(primary.iat[idx]):
        s = str(primary.iat[idx]).strip()
        if s and s.lower() not in ("nan", "none", "null"):
            return s
    if secondary is not None and pd.notna(secondary.iat[idx]):
        s = str(secondary.iat[idx]).strip()
        if s and s.lower() not in ("nan", "none", "null"):
            return s
    return None


def ingest_sensor_dataframe(
    meta: SensorFileMeta,
    df: pd.DataFrame,
    frame: LocalNEUFrame,
    *,
    scenario_id: Optional[int] = None,
    iteration_id: Optional[int] = None,
    force_swap_lat_lon: bool = False,
) -> List[CanonicalMeasurement]:
    if df.empty:
        return []

    n_full = len(df)
    cmap_full = normalize_columns(df)

    # Extract stationary sensor pose BEFORE any messageType filtering so registration/heartbeat
    # rows populate stationary sensor_location_x/y/z for subsequent detection rows (including
    # ANGLE_ONLY bearing CSVs without a range column).
    s_lon_all = _numeric(_get_col(df, cmap_full, "sensor_location_x"), n_full)
    s_lat_all = _numeric(_get_col(df, cmap_full, "sensor_location_y"), n_full)
    s_alt_all = _numeric(_get_col(df, cmap_full, "sensor_location_z"), n_full)
    sens_cs_col_full = _get_col(df, cmap_full, "sensor_location_coordinateSystem")
    loc_cs_col_full = _get_col(df, cmap_full, "location_coordinateSystem")

    s_lat_all_deg, s_lon_all_deg, _ = _convert_lla_radians_to_degrees(
        s_lat_all,
        s_lon_all,
        sens_cs_col_full,
        loc_cs_col_full,
        origin_lat_deg=frame.origin_lat_deg,
        origin_lon_deg=frame.origin_lon_deg,
    )

    s_lat_res_all, s_lon_res_all, _ = _resolve_file_latlon_orientation(
        s_lat_all_deg,
        s_lon_all_deg,
        frame.origin_lat_deg,
        frame.origin_lon_deg,
        force_swap=force_swap_lat_lon,
    )
    valid_pose_all = _valid_geodetic_mask(s_lat_res_all, s_lon_res_all)
    stationary_lat_med: Optional[float] = (
        float(np.median(s_lat_res_all[valid_pose_all])) if np.any(valid_pose_all) else None
    )
    stationary_lon_med: Optional[float] = (
        float(np.median(s_lon_res_all[valid_pose_all])) if np.any(valid_pose_all) else None
    )
    valid_pose_alt = s_alt_all[valid_pose_all & np.isfinite(s_alt_all)]
    stationary_alt_med: Optional[float] = (
        float(np.median(valid_pose_alt)) if valid_pose_alt.size > 0 else None
    )

    # If a messageType column exists and contains "detect" / "detection" rows, filter out
    # pure status/heartbeat/registration rows after extracting stationary sensor pose.
    msg_type_col = _get_col(df, cmap_full, "messageType", "message_type")
    if msg_type_col is not None:
        mt_norm = msg_type_col.fillna("").astype(str).str.strip().str.lower()
        non_empty_mt = mt_norm[mt_norm != ""]
        if not non_empty_mt.empty:
            detect_mask = mt_norm.str.contains("detect|track|report|target", regex=True) | (mt_norm == "")
            if bool(np.any(detect_mask)) and not bool(np.all(detect_mask)):
                df = df.loc[detect_mask].reset_index(drop=True)
                if df.empty:
                    return []

    n = len(df)
    cmap = normalize_columns(df)

    ts_col = _get_col(df, cmap, "timestamp")
    if ts_col is None:
        return []
    ts_ns = parse_timestamps_ns(ts_col)

    sens_cs_col = _get_col(df, cmap, "sensor_location_coordinateSystem")
    loc_cs_col = _get_col(df, cmap, "location_coordinateSystem")
    loc_datum_col = _get_col(df, cmap, "location_datum")
    rb_cs_col = _get_col(df, cmap, "rangeBearing_coordinateSystem")
    rb_datum_col = _get_col(df, cmap, "rangeBearing_datum")
    sens_datum = _get_col(df, cmap, "sensor_location_datum")

    s_lon_raw = _numeric(_get_col(df, cmap, "sensor_location_x"), n)
    s_lat_raw = _numeric(_get_col(df, cmap, "sensor_location_y"), n)
    s_alt_raw = _numeric(_get_col(df, cmap, "sensor_location_z"), n)

    # Convert radian sensor poses (e.g. LAT_LNG_RAD_M on Delta_EGOI) to degrees BEFORE swap consensus & NEU projection
    s_lat_deg_in, s_lon_deg_in, sensor_rad_converted = _convert_lla_radians_to_degrees(
        s_lat_raw,
        s_lon_raw,
        sens_cs_col,
        loc_cs_col,
        origin_lat_deg=frame.origin_lat_deg,
        origin_lon_deg=frame.origin_lon_deg,
    )

    s_lat, s_lon, sensor_pose_swapped = _resolve_file_latlon_orientation(
        s_lat_deg_in,
        s_lon_deg_in,
        frame.origin_lat_deg,
        frame.origin_lon_deg,
        force_swap=force_swap_lat_lon,
    )
    s_null_island = _is_null_island_mask(s_lat_raw, s_lon_raw)
    s_valid = _valid_geodetic_mask(s_lat, s_lon)

    # Median-backfill missing stationary sensor pose across rows in the same sensor CSV
    # (preserving explicit Null-Island sensor_pose_zero quirk flags when the entire file is (0,0,0)).
    if stationary_lat_med is not None and stationary_lon_med is not None and not np.all(s_valid):
        fill_pose = ~s_valid
        s_lat = np.where(fill_pose, stationary_lat_med, s_lat)
        s_lon = np.where(fill_pose, stationary_lon_med, s_lon)
        if stationary_alt_med is not None:
            s_alt_raw = np.where(fill_pose & ~np.isfinite(s_alt_raw), stationary_alt_med, s_alt_raw)
        s_valid = _valid_geodetic_mask(s_lat, s_lon)

    s_alt = np.where(np.isfinite(s_alt_raw), s_alt_raw, frame.origin_alt_m)
    s_neu = np.full((n, 3), np.nan, dtype=np.float64)
    if np.any(s_valid):
        s_neu[s_valid] = frame.lla_to_neu(s_lat[s_valid], s_lon[s_valid], s_alt[s_valid])

    t_lon_raw = _numeric(_get_col(df, cmap, "location_x"), n)
    t_lat_raw = _numeric(_get_col(df, cmap, "location_y"), n)
    t_alt_raw = _numeric(_get_col(df, cmap, "location_z"), n)

    # Convert radian target coordinates (e.g. LAT_LNG_RAD_M on Delta_EGOI) to degrees BEFORE swap consensus & NEU projection
    t_lat_deg_in, t_lon_deg_in, target_rad_converted = _convert_lla_radians_to_degrees(
        t_lat_raw,
        t_lon_raw,
        loc_cs_col,
        origin_lat_deg=frame.origin_lat_deg,
        origin_lon_deg=frame.origin_lon_deg,
    )

    t_lat, t_lon, target_swapped = _resolve_file_latlon_orientation(
        t_lat_deg_in,
        t_lon_deg_in,
        frame.origin_lat_deg,
        frame.origin_lon_deg,
        force_swap=force_swap_lat_lon,
    )
    t_alt = t_alt_raw.copy()
    t_null_island = _is_null_island_mask(t_lat_raw, t_lon_raw)

    err_x_raw = _numeric(_get_col(df, cmap, "location_xError"), n)
    err_y_raw = _numeric(_get_col(df, cmap, "location_yError"), n)
    err_z = _numeric(_get_col(df, cmap, "location_zError"), n)

    # Swap horizontal error components whenever (location_x, location_y) were mirror-swapped
    err_x = np.where(target_swapped, err_y_raw, err_x_raw)
    err_y = np.where(target_swapped, err_x_raw, err_y_raw)

    loc_err_rad_converted = False
    if bool(np.any(target_rad_converted)) or _coord_sys_implies_radians(loc_cs_col):
        err_thresh = 0.02 if meta.canonical_sensor_id.upper() == "CEQX" else 0.01
        err_medians: List[float] = []
        for arr in (err_x, err_y):
            pos = arr[np.isfinite(arr) & (arr > 0.0)]
            if pos.size > 0:
                err_medians.append(float(np.median(pos)))
        # Only convert horizontal errors from radians->meters when magnitudes are sub-threshold (not already meters)
        if err_medians and all(med_e < err_thresh for med_e in err_medians):
            m_per_lat, m_per_lon = meters_per_degree(frame.origin_lat_deg)
            rad_to_deg = 180.0 / math.pi
            err_x = err_x * rad_to_deg * m_per_lon
            err_y = err_y * rad_to_deg * m_per_lat
            loc_err_rad_converted = True
    elif detect_error_is_degrees(err_x, err_y, meta.canonical_sensor_id, coord_sys=loc_cs_col):
        m_per_lat, m_per_lon = meters_per_degree(frame.origin_lat_deg)
        err_x = err_x * m_per_lon
        err_y = err_y * m_per_lat

    en_scale = _velocity_unit_scales(_get_col(df, cmap, "enuVelocity_eastNorthRateUnits"), n)
    up_scale = _velocity_unit_scales(_get_col(df, cmap, "enuVelocity_upRateUnits"), n)

    v_e = _numeric(_get_col(df, cmap, "enuVelocity_eastRate"), n) * en_scale
    v_n = _numeric(_get_col(df, cmap, "enuVelocity_northRate"), n) * en_scale
    v_u = _numeric(_get_col(df, cmap, "enuVelocity_upRate"), n) * up_scale
    ve_err = _numeric(_get_col(df, cmap, "enuVelocity_eastRateError"), n) * en_scale
    vn_err = _numeric(_get_col(df, cmap, "enuVelocity_northRateError"), n) * en_scale
    vu_err = _numeric(_get_col(df, cmap, "enuVelocity_upRateError"), n) * up_scale

    has_range_col = _get_col(df, cmap, "rangeBearing_range") is not None
    rb_range = _numeric(_get_col(df, cmap, "rangeBearing_range"), n)
    rb_range_err = _numeric(_get_col(df, cmap, "rangeBearing_rangeError"), n)
    rb_az_raw = _numeric(_get_col(df, cmap, "rangeBearing_azimuth"), n)
    rb_el_raw = _numeric(_get_col(df, cmap, "rangeBearing_elevation"), n)
    rb_az_err_raw = _numeric(
        _get_col(df, cmap, "rangeBearing_azimuthError", "rangeBearing_azimuthEror"),
        n,
    )
    rb_el_err_raw = _numeric(_get_col(df, cmap, "rangeBearing_elevationError"), n)

    az_scale = detect_azimuth_scale_to_rad(rb_az_raw, coord_sys=rb_cs_col, err_values=rb_az_err_raw)
    el_scale = detect_elevation_scale_to_rad(rb_el_raw, az_scale, coord_sys=rb_cs_col)
    rb_az: np.ndarray = cast(np.ndarray, wrap_angle_rad(rb_az_raw * az_scale))
    rb_el = rb_el_raw * el_scale
    rb_az_err = rb_az_err_raw * az_scale
    rb_el_err = rb_el_err_raw * el_scale

    is_angle_only_file = (not has_range_col) or ("ANGLE" in meta.sensor_type and not np.any(np.isfinite(rb_range)))
    has_valid_range = (not is_angle_only_file) & np.isfinite(rb_range) & (rb_range > 0.0)
    has_valid_az = np.isfinite(rb_az)
    has_valid_el = np.isfinite(rb_el) & (np.abs(rb_el) <= 0.5 * np.pi + 1e-3)

    # Valid target WGS 84 coordinates remain valid even when sensor pose is (0,0,0) (e.g. VKYY, QTVS),
    # whereas Null-Island target coordinates (0, 0) are rejected by _valid_geodetic_mask -> METADATA_ONLY.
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

    canon_id_upper = meta.canonical_sensor_id.upper()
    velocity_trusted = canon_id_upper not in UNTRUSTED_VELOCITY_SENSOR_IDS
    placeholder_const_r = PLACEHOLDER_CONST_RANGE_BY_SENSOR.get(canon_id_upper)

    events: List[CanonicalMeasurement] = []
    for i in range(n):
        if ts_ns[i] <= 0:
            continue

        row_loc_cs = _pick_str(loc_cs_col, None, i)
        row_rb_cs = _pick_str(rb_cs_col, None, i)

        # Sensor quirk: drop malformed rows with empty coord_sys AND completely non-finite coordinates
        # (e.g., Charlie_CEQX 4 corrupt rows in Scenario 2 / Iteration 1) unless rich metadata is carried.
        no_spatial_coords = (not has_latlon[i]) and (not has_valid_az[i]) and (not t_null_island[i])
        if no_spatial_coords and row_loc_cs is None and row_rb_cs is None:
            has_any_coord_attempt = (
                (_get_col(df, cmap, "location_x") is not None)
                or (_get_col(df, cmap, "rangeBearing_azimuth") is not None)
            )
            has_extra_payload = any(
                (ser is not None and pd.notna(ser.iat[i]) and str(ser.iat[i]).strip() != "")
                for ser in extra_fields.values()
            )
            has_cls_or_obj = (
                (classes is not None and pd.notna(classes.iat[i]) and str(classes.iat[i]).strip() != "")
                or (obj_ids is not None and pd.notna(obj_ids.iat[i]) and str(obj_ids.iat[i]).strip() != "")
            )
            if has_any_coord_attempt and not has_extra_payload and not has_cls_or_obj:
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

        meta_dict: Dict[str, Any] = {
            "source_file": meta.filename,
        }
        for k, ser in extra_fields.items():
            if ser is not None and pd.notna(ser.iat[i]):
                meta_dict[k] = ser.iat[i]

        # Provenance coordinates & absolute altitude metadata for Stage 2 Pass A
        # (raw_lat_deg / raw_lon_deg are guaranteed in degrees even for LAT_LNG_RAD_M sources)
        if np.isfinite(t_lat_deg_in[i]):
            meta_dict["raw_lat_deg"] = float(t_lat_deg_in[i])
        if np.isfinite(t_lon_deg_in[i]):
            meta_dict["raw_lon_deg"] = float(t_lon_deg_in[i])
        if bool(target_rad_converted[i]):
            meta_dict["raw_lat_rad"] = float(t_lat_raw[i])
            meta_dict["raw_lon_rad"] = float(t_lon_raw[i])
            meta_dict["coord_rad_to_deg_converted"] = True
        if loc_err_rad_converted:
            meta_dict["location_error_rad_to_m_converted"] = True
        if np.isfinite(t_alt_raw[i]):
            meta_dict["raw_alt_m"] = float(t_alt_raw[i])
            meta_dict["alt_m"] = float(t_alt[i])
        if bool(target_swapped[i]):
            meta_dict["mirror_swapped_ingest"] = True
            meta_dict["resolved_lat_deg"] = float(t_lat[i])
            meta_dict["resolved_lon_deg"] = float(t_lon[i])
        elif has_latlon[i]:
            meta_dict["resolved_lat_deg"] = float(t_lat[i])
            meta_dict["resolved_lon_deg"] = float(t_lon[i])

        if bool(sensor_rad_converted[i]):
            meta_dict["sensor_pose_rad_to_deg_converted"] = True
        if bool(sensor_pose_swapped[i]):
            meta_dict["sensor_pose_mirror_swapped_ingest"] = True
        if bool(s_null_island[i]) and not bool(s_valid[i]):
            meta_dict["sensor_pose_null_island"] = True
        if bool(t_null_island[i]):
            meta_dict["target_lla_null_island"] = True
        if not velocity_trusted:
            meta_dict["trust_reported_velocity"] = False
        if (
            is_polar_family
            and placeholder_const_r is not None
            and has_valid_range[i]
            and abs(float(rb_range[i]) - placeholder_const_r) <= 1e-2
        ):
            meta_dict["ingest_placeholder_const_range_candidate"] = True

        s_lla_row = (
            np.array([s_lat[i], s_lon[i], s_alt[i]], dtype=np.float64)
            if s_valid[i]
            else np.full(3, np.nan, dtype=np.float64)
        )

        raw_obj_str = (
            None
            if obj_ids is None or pd.isna(obj_ids.iat[i])
            else str(obj_ids.iat[i]).strip() or None
        )
        rep_id_str = (
            None
            if rep_ids is None or pd.isna(rep_ids.iat[i])
            else str(rep_ids.iat[i]).strip() or None
        )
        state_str = (
            None
            if states is None or pd.isna(states.iat[i])
            else str(states.iat[i]).strip() or None
        )
        cls_str = (
            None
            if classes is None or pd.isna(classes.iat[i])
            else str(classes.iat[i]).strip() or None
        )
        s_datum_str = (
            None
            if sens_datum is None or pd.isna(sens_datum.iat[i])
            else str(sens_datum.iat[i]).strip() or None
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
                raw_object_id=raw_obj_str,
                report_id=rep_id_str,
                state=state_str,
                detection_confidence=None if not np.isfinite(confs[i]) else float(confs[i]),
                raw_classification=cls_str,
                is_quarantined=meta.is_fusion_node,
                has_associated_detections=has_assoc,
                coord_system=row_cs,
                datum=row_datum,
                metadata=meta_dict,
                reported_stds=rep_stds,
                sensor_datum=s_datum_str,
                scenario_id=scenario_id,
                iteration_id=iteration_id,
            )
        )

    return events