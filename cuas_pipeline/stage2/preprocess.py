from __future__ import annotations

import ast
from collections import Counter, defaultdict
import copy
from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import warnings
import numpy as np

from stage1.geo import LocalNEUFrame
from stage1.models import CanonicalMeasurement, MeasurementType

EpisodeKey = Tuple[Optional[int], Optional[int]]
RadarVoxelKey = Tuple[Optional[int], Optional[int], int, int, Optional[int]]
RadarClusterItem = Tuple[int, float, float, float, Optional[float], str, Optional[float]]

# Normalized datum tokens indicating orthometric / geoid (MSL) rather than WGS 84 ellipsoidal height
MSL_DATUM_PATTERNS = (
    r"\bmsl\b",
    r"\bamsl\b",
    r"mean\s+sea\s+level",
    r"\begm\s*96\b",
    r"\begm\s*2008\b",
    r"\bgeoid\b",
    r"\borthometric\b",
    r"\bepsg\s*:?\s*5773\b",
    r"\bepsg\s*:?\s*3855\b",
    r"wgs\s*84\s*g(?:\b|_)",
)

ELLIPSOID_DATUM_PATTERNS = (
    r"wgs\s*84\s*e(?:\b|_)",
    r"\bellipsoid(?:al)?\b",
    r"\bepsg\s*:?\s*4979\b",
)

_COMPILED_MSL_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat) for pat in MSL_DATUM_PATTERNS
)
_COMPILED_ELLIPSOID_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat) for pat in ELLIPSOID_DATUM_PATTERNS
)
_MSL_DATUM_CACHE: Dict[str, bool] = {}
_PRIMARY_CLASS_CACHE: Dict[Tuple[str, str, str], Tuple[str, Optional[float]]] = {}
_GEOID_UNDULATION_CACHE: Dict[Tuple[float, float], Tuple[float, str]] = {}
_GEOID_WARNED_ORIGINS: Set[Tuple[float, float]] = set()

# Base prior P(clutter | primary SAPIENT classification label)
# Note: All UAS/air/unknown priors are <= 0.30 and all non-UAS/clutter priors are >= 0.50,
# sitting strictly on opposite sides of _NEUTRAL_CLUTTER_PRIOR = 0.45.
_NEUTRAL_CLUTTER_PRIOR: float = 0.45

BASE_CLUTTER_PRIOR_BY_LABEL: Dict[str, float] = {
    "uav fixed wing": 0.04,
    "fixed_wing": 0.06,
    "uav rotary wing": 0.04,
    "uav transmitter": 0.06,
    "em transmitter": 0.12,
    "uav": 0.05,
    "air vehicle": 0.18,
    "home": 0.55,
    "bird": 0.72,
    "animal": 0.92,
    "manned fixed wing": 0.85,
    "manned rotary wing": 0.85,
    "fixed object": 0.88,
    "land vehicle": 0.92,
    "sea vessel": 0.95,
    "other": 0.50,
    "unknown": 0.30,
}

UAS_POSITIVE_LABELS = frozenset({
    "uav fixed wing",
    "fixed_wing",
    "uav rotary wing",
    "uav transmitter",
    "em transmitter",
    "uav",
})

CYBER_UTM_TRUSTED_LABELS = UAS_POSITIVE_LABELS | frozenset({"air vehicle", "unknown"})

# Primary labels forbidden from initiating new tentative tracks on their own
NO_INIT_LABELS = {
    "land vehicle",
    "sea vessel",
    "animal",
    "fixed object",
    "manned fixed wing",
    "manned rotary wing",
}

# Explicit precedence order for token-normalized regex label matching
# ("manned *" precedes generic wing rules and specific UAS subtypes precede generic "uav"/"uas")
_LABEL_MATCH_RULES: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bmanned\s+fixed\s+wing\b"), "manned fixed wing"),
    (re.compile(r"\bmanned\s+rotary\s+wing\b"), "manned rotary wing"),
    (re.compile(r"\b(?:uav|uas)\s+fixed\s+wing\b|\bfixed\s+wing\s+(?:uav|uas)\b"), "uav fixed wing"),
    (re.compile(r"\b(?:uav|uas)\s+rotary\s+wing\b|\brotary\s+wing\s+(?:uav|uas)\b"), "uav rotary wing"),
    (re.compile(r"\b(?:uav|uas)\s+transmitter\b|\btransmitter\s+(?:uav|uas)\b"), "uav transmitter"),
    (re.compile(r"\bem\s+transmitter\b"), "em transmitter"),
    (re.compile(r"\bfixed\s+object\b"), "fixed object"),
    (re.compile(r"\bland\s+vehicle\b"), "land vehicle"),
    (re.compile(r"\bsea\s+vessel\b"), "sea vessel"),
    (re.compile(r"\bair\s+vehicle\b"), "air vehicle"),
    (re.compile(r"\bfixed\s+wing\b"), "fixed_wing"),
    (re.compile(r"\brotary\s+wing\b|\bmulti\s*rotor\b|\bquadcopter\b"), "uav rotary wing"),
    (re.compile(r"\b(?:uav|uas)\b"), "uav"),
    (re.compile(r"\bbird\b"), "bird"),
    (re.compile(r"\banimal\b"), "animal"),
    (re.compile(r"\bhome\b"), "home"),
    (re.compile(r"\bother\b"), "other"),
    (re.compile(r"\bunknown\b"), "unknown"),
]

_PASS_B_MANAGED_FLAGS = frozenset({
    "static_clutter_cell",
    "home_ground_station",
    "quarantined_no_init",
})

_RADAR_SPATIAL_MEAS_TYPES = (
    MeasurementType.POS_3D,
    MeasurementType.POS_3D_VEL_3D,
    MeasurementType.POS_3D_VEL_2D,
    MeasurementType.POS_2D,
)


@dataclass
class PreprocessConfig:
    # Physical sanity & scenario geofence bounds (in scenario-origin NEU)
    max_geofence_radius_m: float = 15_000.0
    min_alt_rel_origin_m: float = -150.0
    max_alt_rel_origin_m: float = 3_000.0
    uncalibrated_alt_margin_m: float = 200.0  # Extra altitude margin prior to static bias calibration
    min_range_m: float = 2.0
    max_range_m: float = 15_000.0
    max_speed_mps: float = 120.0
    drop_lost_state: bool = True
    drop_metadata_only: bool = False
    drop_quarantined: bool = False

    # Geoid / MSL -> WGS 84 ellipsoidal altitude harmonization
    apply_msl_to_wgs84: bool = True
    geoid_undulation_m: Optional[float] = None  # If None, tries strict pyproj EGM96/EGM2008 grids

    # Static clutter map (identifies recurring stationary radar false alarms; batch lookahead)
    enable_static_clutter_map: bool = True
    clutter_cell_size_m: float = 15.0
    clutter_alt_cell_size_m: float = 25.0
    clutter_min_hits: int = 25
    clutter_whitelist_min_hits: int = 2
    clutter_min_timespan_s: float = 30.0
    clutter_max_speed_mps: float = 1.2
    clutter_max_pos_std_m: float = 6.0
    clutter_uas_exemption_min_frac: float = 0.60
    clutter_uas_exemption_min_conf: float = 0.50

    # Initiation & clutter prior thresholds
    block_init_clutter_prior: float = 0.65
    block_home_initiation: bool = True
    block_bird_initiation: bool = True


@dataclass
class PreprocessReport:
    input_events: int = 0
    output_events: int = 0
    dropped_counts: Dict[str, int] = field(default_factory=dict)
    msl_adjusted_events: int = 0
    sensor_msl_adjusted_events: int = 0
    geoid_undulation_used_m: float = 0.0
    geoid_resolution_source: str = "disabled"
    static_clutter_cells: int = 0
    static_clutter_flagged_events: int = 0
    home_flagged_events: int = 0
    blocked_init_events: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _clone_measurement(m: CanonicalMeasurement) -> CanonicalMeasurement:
    """Copy CanonicalMeasurement while cloning mutable numeric arrays, flags, and top-level metadata dict."""
    c = copy.copy(m)
    c.z = m.z.copy()
    c.sensor_lla = m.sensor_lla.copy()
    c.sensor_neu = m.sensor_neu.copy()
    c.R = m.R.copy() if m.R is not None else None
    c.reported_stds = m.reported_stds.copy() if m.reported_stds is not None else None
    c.preprocess_flags = list(m.preprocess_flags)
    c.metadata = dict(m.metadata) if m.metadata else {}
    return c


def _sort_measurements_episode_chronological(events: List[CanonicalMeasurement]) -> None:
    """Sort chronologically while preserving episode isolation when episode provenance is present."""
    has_ep = any((ev.scenario_id is not None or ev.iteration_id is not None) for ev in events)
    if has_ep:
        events.sort(
            key=lambda ev: (
                ev.scenario_id is None,
                ev.scenario_id or 0,
                ev.iteration_id is None,
                ev.iteration_id or 0,
                ev.timestamp_ns,
            )
        )
    else:
        events.sort(key=lambda ev: ev.timestamp_ns)


def _resolve_geoid_undulation(frame: LocalNEUFrame, cfg: PreprocessConfig) -> Tuple[float, str]:
    """
    Determine geoid undulation N = h_WGS84 - H_MSL at scenario origin.
    1. Uses explicit cfg.geoid_undulation_m when provided.
    2. Queries local pyproj EGM96/EGM2008 vertical grids with allow_ballpark=False.
    3. If local grids are missing and PROJ_NETWORK != 'OFF', temporarily enables pyproj
       CDN grid streaming (caching the tile locally in PROJ's user data directory).
    4. Caches results per origin and emits at most one offline warning per unique origin.
    """
    if cfg.geoid_undulation_m is not None:
        return float(cfg.geoid_undulation_m), "manual_config"

    origin_key = (round(float(frame.origin_lat_deg), 4), round(float(frame.origin_lon_deg), 4))
    cached = _GEOID_UNDULATION_CACHE.get(origin_key)
    if cached is not None:
        return cached

    import os

    try:
        from pyproj import Transformer
        import pyproj.network as proj_net

        # Pass 1: Local installed PROJ grids (offline fast path)
        for vertical_crs, tag in (("EPSG:4326+5773", "pyproj_egm96"), ("EPSG:4326+3855", "pyproj_egm2008")):
            try:
                tr = Transformer.from_crs(
                    vertical_crs,
                    "EPSG:4979",
                    always_xy=True,
                    allow_ballpark=False,
                )
                _, _, h_ellip = tr.transform(frame.origin_lon_deg, frame.origin_lat_deg, 0.0)
                if np.isfinite(h_ellip):
                    res = (float(h_ellip), tag)
                    _GEOID_UNDULATION_CACHE[origin_key] = res
                    return res
            except Exception:
                continue

        # Pass 2: Stream & cache local PROJ CDN GeoTIFF chunk if PROJ_NETWORK is not disabled
        env_net = os.environ.get("PROJ_NETWORK", "").strip().upper()
        if env_net != "OFF":
            prev_net_state = bool(proj_net.is_network_enabled())
            try:
                if not prev_net_state:
                    proj_net.set_network_enabled(True)
                for vertical_crs, tag in (
                    ("EPSG:4326+5773", "pyproj_egm96_network"),
                    ("EPSG:4326+3855", "pyproj_egm2008_network"),
                ):
                    try:
                        tr = Transformer.from_crs(
                            vertical_crs,
                            "EPSG:4979",
                            always_xy=True,
                            allow_ballpark=False,
                        )
                        _, _, h_ellip = tr.transform(frame.origin_lon_deg, frame.origin_lat_deg, 0.0)
                        if np.isfinite(h_ellip):
                            res = (float(h_ellip), tag)
                            _GEOID_UNDULATION_CACHE[origin_key] = res
                            return res
                    except Exception:
                        continue
            finally:
                if not prev_net_state:
                    try:
                        proj_net.set_network_enabled(False)
                    except Exception:
                        pass
    except Exception:
        pass

    if origin_key not in _GEOID_WARNED_ORIGINS:
        _GEOID_WARNED_ORIGINS.add(origin_key)
        warnings.warn(
            "Geoid undulation grid (EGM96/EGM2008) is unavailable locally/online in pyproj and "
            "geoid_undulation_m was not specified; falling back to 0.0 m. Run "
            "`projsync --file us_nga_egm96_15.tif` once or supply --geoid-undulation-m if sensors report MSL altitudes.",
            RuntimeWarning,
        )
    res_fb = (0.0, "fallback_zero_missing_proj_grid")
    _GEOID_UNDULATION_CACHE[origin_key] = res_fb
    return res_fb


def _resolve_geoid_undulation_m(frame: LocalNEUFrame, cfg: PreprocessConfig) -> float:
    """Backward-compatible float wrapper around _resolve_geoid_undulation."""
    val, _ = _resolve_geoid_undulation(frame, cfg)
    return val


def _is_msl_datum(datum: Optional[str]) -> bool:
    """
    Detect orthometric / geoid (MSL) altitude datums, including standard SAPIENT
    LOCATION_DATUM_WGS84_G (geoid), EGM_96 / EGM-2008, Mean Sea Level, and EPSG:5773.
    Memoized over distinct datum strings to eliminate per-event regex compilation.
    """
    if not datum:
        return False
    cached = _MSL_DATUM_CACHE.get(datum)
    if cached is not None:
        return cached

    d_raw = datum.strip().lower()
    if any(pat.search(d_raw) for pat in _COMPILED_ELLIPSOID_PATTERNS):
        res = False
    else:
        d_norm = re.sub(r"[\s_-]+", " ", d_raw)
        res = any(pat.search(d_raw) or pat.search(d_norm) for pat in _COMPILED_MSL_PATTERNS)

    if len(_MSL_DATUM_CACHE) < 1024:
        _MSL_DATUM_CACHE[datum] = res
    return res


def _normalize_label_text(text: str) -> str:
    return re.sub(r"[\s_-]+", " ", text.strip().lower())


def _match_canonical_label(text: str) -> str:
    norm = _normalize_label_text(text)
    if not norm:
        return "unknown"
    for pat, canonical in _LABEL_MATCH_RULES:
        if pat.search(norm):
            return canonical
    return "unknown"


def _normalize_confidence(raw_conf: Any) -> Optional[float]:
    """Normalize SAPIENT confidence in (0, 1] or (0, 100], treating 0.0 protobuf defaults as unset."""
    if raw_conf is None:
        return None
    try:
        val = float(raw_conf)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val) or val <= 1e-6:
        return None
    if 1.0 < val <= 100.0:
        val *= 0.01
    elif val > 100.0:
        return None
    return float(np.clip(val, 0.0, 1.0))


def _collect_classification_candidates(
    node: Any,
    parent_conf: float = 1.0,
    depth: int = 0,
) -> List[Tuple[int, float, str]]:
    """
    Recursively extract (specificity_depth, effective_confidence, canonical_label) tuples
    from parsed SAPIENT classification dicts/lists (including nested subClass trees).
    """
    out: List[Tuple[int, float, str]] = []
    if isinstance(node, list):
        for elem in node:
            out.extend(_collect_classification_candidates(elem, parent_conf=parent_conf, depth=depth))
        return out

    if isinstance(node, str):
        lbl = _match_canonical_label(node)
        if lbl != "unknown" or depth == 0:
            out.append((depth, parent_conf * 0.5, lbl))
        return out

    if isinstance(node, dict):
        lbl_raw = (
            node.get("type")
            or node.get("class")
            or node.get("classification")
            or node.get("name")
            or node.get("label")
            or ""
        )
        c_norm = _normalize_confidence(node.get("confidence", node.get("score")))
        own_conf = c_norm if c_norm is not None else 0.5
        eff_conf = parent_conf * own_conf if depth > 0 else own_conf

        sub_candidates: List[Tuple[int, float, str]] = []
        for sub_key in ("subClass", "subclass", "subClassification", "children"):
            if sub_key in node and node[sub_key]:
                sub_candidates.extend(
                    _collect_classification_candidates(node[sub_key], parent_conf=eff_conf, depth=depth + 1)
                )

        valid_subs = [sc for sc in sub_candidates if sc[2] != "unknown" and sc[1] >= 0.15]
        if valid_subs:
            out.extend(valid_subs)
        elif lbl_raw:
            out.append((depth, eff_conf, _match_canonical_label(str(lbl_raw))))
        return out

    return out


def _parse_structured_text(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        pass
    try:
        return ast.literal_eval(text)
    except Exception:
        return None


def _extract_primary_classification(
    raw_cls: Optional[str],
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Optional[float]]:
    """
    Extract the primary (highest-confidence, most-specific) canonical SAPIENT label and
    optional class confidence in [0, 1] from scalar strings, JSON/Python serialized structures,
    nested SAPIENT subClass trees, or fallback objectInfo/trackInfo metadata.
    """
    cls_str = str(raw_cls).strip() if (raw_cls is not None and str(raw_cls).strip()) else ""
    obj_str = ""
    trk_str = ""
    if metadata:
        v_obj = metadata.get("objectInfo")
        if v_obj is not None:
            obj_str = str(v_obj).strip()
        v_trk = metadata.get("trackInfo")
        if v_trk is not None:
            trk_str = str(v_trk).strip()

    if not cls_str and not obj_str and not trk_str:
        return "unknown", None

    cache_key = (cls_str, obj_str, trk_str)
    cached = _PRIMARY_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    result: Tuple[str, Optional[float]] = ("unknown", None)
    if cls_str:
        if cls_str.startswith("[") or cls_str.startswith("{"):
            parsed = _parse_structured_text(cls_str)
            if parsed is not None:
                cands = _collect_classification_candidates(parsed)
                if cands:
                    non_unk = [c for c in cands if c[2] != "unknown"]
                    pool = non_unk if non_unk else cands
                    pool.sort(key=lambda item: (round(item[1], 4), item[0]), reverse=True)
                    _, best_conf, best_lbl = pool[0]
                    result = (best_lbl, best_conf)
            if result[0] == "unknown" and result[1] is None:
                pair_matches = re.finditer(
                    r"(?:type|class|classification|name)\s*['\"]?\s*[:=]\s*['\"]([^'\"]+)['\"]"
                    r"(?:[^}\]]*?(?:confidence|score)\s*['\"]?\s*[:=]\s*([0-9]*\.?[0-9]+))?",
                    cls_str,
                    flags=re.IGNORECASE,
                )
                fb_cands: List[Tuple[float, str]] = []
                for pm in pair_matches:
                    lbl = _match_canonical_label(pm.group(1))
                    c_val = _normalize_confidence(pm.group(2))
                    fb_cands.append((c_val if c_val is not None else 0.5, lbl))
                if fb_cands:
                    fb_cands.sort(key=lambda item: item[0], reverse=True)
                    result = (fb_cands[0][1], fb_cands[0][0])
        else:
            lbl = _match_canonical_label(cls_str)
            if lbl != "unknown":
                result = (lbl, None)

    if result[0] == "unknown":
        for fb_val in (obj_str, trk_str):
            if fb_val:
                lbl_fb, conf_fb = _extract_primary_classification(fb_val, metadata=None)
                if lbl_fb != "unknown":
                    result = (lbl_fb, conf_fb)
                    break

    if len(_PRIMARY_CLASS_CACHE) > 16384:
        _PRIMARY_CLASS_CACHE.clear()
    _PRIMARY_CLASS_CACHE[cache_key] = result
    return result


def _has_flag_prefix(flags: Iterable[str], prefix: str) -> bool:
    return any(f.startswith(prefix) for f in flags)


def _apply_msl_harmonization_in_place(
    meas: CanonicalMeasurement,
    frame: LocalNEUFrame,
    undulation_m: float,
) -> Tuple[bool, bool]:
    """
    Shift target and/or sensor orthometric (MSL) altitudes to WGS 84 ellipsoidal height once.
    Returns (target_adjusted, sensor_adjusted).
    """
    target_adj = False
    sensor_adj = False
    if abs(undulation_m) <= 1e-3:
        return target_adj, sensor_adj

    if _is_msl_datum(meas.sensor_datum) and not _has_flag_prefix(meas.preprocess_flags, "sensor_msl_to_wgs84"):
        if meas.sensor_lla.size == 3 and np.all(np.isfinite(meas.sensor_lla)):
            meas.sensor_lla[2] += undulation_m
            meas.sensor_neu = frame.lla_to_neu(
                float(meas.sensor_lla[0]),
                float(meas.sensor_lla[1]),
                float(meas.sensor_lla[2]),
            )
            sensor_adj = True
        elif meas.sensor_neu.size == 3 and np.all(np.isfinite(meas.sensor_neu)):
            meas.sensor_neu[2] += undulation_m
            sensor_adj = True
        if sensor_adj:
            meas.sensor_datum = "WGS84_E"
            meas.preprocess_flags.append(f"sensor_msl_to_wgs84({undulation_m:+.2f}m)")

    if _is_msl_datum(meas.datum) and not _has_flag_prefix(meas.preprocess_flags, "msl_to_wgs84"):
        if meas.meas_type in (
            MeasurementType.POS_3D,
            MeasurementType.POS_3D_VEL_3D,
            MeasurementType.POS_3D_VEL_2D,
        ) and meas.z.size >= 3 and np.isfinite(meas.z[2]):
            meas.z[2] += undulation_m
            meas.datum = "WGS84_E"
            meas.preprocess_flags.append(f"msl_to_wgs84({undulation_m:+.2f}m)")
            target_adj = True

    return target_adj, sensor_adj


def _compute_episode_ground_ref_u_m(
    events: List[CanonicalMeasurement],
    frame: LocalNEUFrame,
) -> Dict[EpisodeKey, float]:
    """
    Estimate downward ground-reference vertical offset per episode in scenario-origin NEU.
    Protects near-ground targets when GT-free extrapolation episodes derive an elevated
    Tier-3 airborne origin altitude from target coordinates lacking explicit sensor_location_z.
    """
    by_ep: Dict[EpisodeKey, List[CanonicalMeasurement]] = defaultdict(list)
    for m in events:
        by_ep[(m.scenario_id, m.iteration_id)].append(m)

    refs: Dict[EpisodeKey, float] = {}
    for ep_k, ep_events in by_ep.items():
        finite_u: List[float] = []
        has_explicit_sensor_alt = False
        for m in ep_events:
            if (
                m.sensor_lla.size == 3
                and np.isfinite(m.sensor_lla[2])
                and m.sensor_neu.size == 3
                and np.isfinite(m.sensor_neu[2])
                and abs(float(m.sensor_neu[2])) <= 10_000.0
            ):
                finite_u.append(float(m.sensor_neu[2]))
                if (m.sensor_datum is not None and str(m.sensor_datum).strip()) or (
                    abs(float(m.sensor_lla[2]) - float(frame.origin_alt_m)) > 1e-3
                ):
                    has_explicit_sensor_alt = True

        if finite_u and (has_explicit_sensor_alt or frame.origin_alt_m <= 250.0):
            refs[ep_k] = min(0.0, float(np.median(finite_u)))
        else:
            refs[ep_k] = min(0.0, -float(frame.origin_alt_m))
    return refs


def _sanitize_noise_fields(meas: CanonicalMeasurement) -> None:
    """Validate and sanitize both full covariance R and partial reported_stds with diagonal/Cholesky fast-paths."""
    dim = meas.z.size
    if meas.R is not None:
        R_mat = meas.R
        if R_mat.shape != (dim, dim) or not np.all(np.isfinite(R_mat)):
            meas.R = None
            meas.preprocess_flags.append("malformed_R_cleared")
        else:
            diag_vals = np.diag(R_mat)
            if float(np.min(diag_vals)) <= 0.0:
                meas.R = None
                meas.preprocess_flags.append("nonpositive_R_cleared")
            else:
                sym_r = 0.5 * (R_mat + R_mat.T)
                off_diag_norm = float(np.sum(np.abs(sym_r)) - np.sum(np.abs(diag_vals)))
                if off_diag_norm == 0.0:
                    meas.R = sym_r
                else:
                    is_psd = True
                    try:
                        np.linalg.cholesky(sym_r)
                    except np.linalg.LinAlgError:
                        try:
                            min_eig = float(np.linalg.eigvalsh(sym_r)[0])
                        except np.linalg.LinAlgError:
                            min_eig = -1.0
                        is_psd = min_eig > 0.0
                    if not is_psd:
                        meas.R = None
                        meas.preprocess_flags.append("non_psd_R_cleared")
                    else:
                        meas.R = sym_r

    if meas.reported_stds is not None:
        if meas.reported_stds.shape != (dim,):
            meas.reported_stds = None
            meas.preprocess_flags.append("malformed_stds_cleared")
        else:
            clean_stds = np.where(
                np.isfinite(meas.reported_stds) & (meas.reported_stds > 0.0),
                meas.reported_stds,
                np.nan,
            )
            meas.reported_stds = clean_stds if np.any(np.isfinite(clean_stds)) else None


def _try_repair_swapped_lat_lon_in_place(
    meas: CanonicalMeasurement,
    frame: Optional[LocalNEUFrame],
    max_radius_m: float,
) -> bool:
    """
    Detect and repair SAPIENT detections or sensor poses where (latitude, longitude) were
    swapped in (location_x, location_y) or (sensor_location_x, sensor_location_y).
    Only repairs when unswapping lands strictly within max_radius_m of the episode origin.
    """
    if frame is None:
        return False

    repaired = False

    if meas.sensor_lla.size == 3 and np.all(np.isfinite(meas.sensor_lla)):
        if meas.sensor_neu.size == 3 and np.all(np.isfinite(meas.sensor_neu)):
            if float(np.hypot(meas.sensor_neu[0], meas.sensor_neu[1])) > max_radius_m * 2.0:
                s_lat, s_lon, s_alt = float(meas.sensor_lla[0]), float(meas.sensor_lla[1]), float(meas.sensor_lla[2])
                if abs(s_lon) <= 90.0 and abs(s_lat) <= 180.0:
                    cand_s_neu = np.asarray(frame.lla_to_neu(s_lon, s_lat, s_alt), dtype=np.float64)
                    if float(np.hypot(cand_s_neu[0], cand_s_neu[1])) <= max_radius_m * 1.5:
                        meas.sensor_lla = np.array([s_lon, s_lat, s_alt], dtype=np.float64)
                        meas.sensor_neu = cand_s_neu
                        meas.preprocess_flags.append("swapped_sensor_lat_lon_repaired")
                        repaired = True

    mt = meas.meas_type
    if mt in (
        MeasurementType.POS_3D,
        MeasurementType.POS_3D_VEL_3D,
        MeasurementType.POS_3D_VEL_2D,
        MeasurementType.POS_2D,
    ):
        r_horiz = float(np.hypot(meas.z[0], meas.z[1]))
        if r_horiz > max_radius_m:
            u_tmp = float(meas.z[2]) if (mt != MeasurementType.POS_2D and meas.z.size >= 3) else 0.0
            lla_ing = np.asarray(
                frame.neu_to_lla(np.array([float(meas.z[0]), float(meas.z[1]), u_tmp], dtype=np.float64)),
                dtype=np.float64,
            ).ravel()
            lat_ing, lon_ing, alt_ing = float(lla_ing[0]), float(lla_ing[1]), float(lla_ing[2])
            if abs(lon_ing) <= 90.0 and abs(lat_ing) <= 180.0:
                cand_neu = np.asarray(frame.lla_to_neu(lon_ing, lat_ing, alt_ing), dtype=np.float64).ravel()
                if float(np.hypot(cand_neu[0], cand_neu[1])) <= max_radius_m:
                    meas.z[0] = cand_neu[0]
                    meas.z[1] = cand_neu[1]
                    if mt != MeasurementType.POS_2D and meas.z.size >= 3:
                        meas.z[2] = cand_neu[2]
                    meas.preprocess_flags.append("swapped_target_lat_lon_repaired")
                    repaired = True

    return repaired


def _check_physical_sanity(
    meas: CanonicalMeasurement,
    cfg: PreprocessConfig,
    ground_ref_u_m: float = 0.0,
    frame: Optional[LocalNEUFrame] = None,
) -> Optional[str]:
    """Return drop reason string if measurement violates physical sanity bounds, else None."""
    is_lost = bool(meas.state and meas.state.strip().lower() == "lost")
    if is_lost:
        if cfg.drop_lost_state:
            return "state_lost"
        meas.meas_type = MeasurementType.METADATA_ONLY
        meas.z = np.empty(0, dtype=np.float64)
        meas.R = None
        meas.reported_stds = None
        meas.can_initiate = False
        if "state_lost_cue" not in meas.preprocess_flags:
            meas.preprocess_flags.append("state_lost_cue")
        return None

    if cfg.drop_quarantined and meas.is_quarantined:
        return "quarantined_fusion_node"

    if meas.meas_type == MeasurementType.METADATA_ONLY or meas.z.size == 0:
        return "metadata_only" if cfg.drop_metadata_only else None

    if not np.all(np.isfinite(meas.z)):
        return "non_finite_values"

    _try_repair_swapped_lat_lon_in_place(meas, frame, cfg.max_geofence_radius_m)

    mt = meas.meas_type
    is_sensor_relative = mt in (
        MeasurementType.SPHERICAL_3D,
        MeasurementType.POLAR_2D,
        MeasurementType.BEARING_1D,
    )

    if is_sensor_relative:
        if meas.sensor_neu.size != 3 or not np.all(np.isfinite(meas.sensor_neu)):
            return "non_finite_values"
        if (
            float(np.hypot(meas.sensor_neu[0], meas.sensor_neu[1])) > cfg.max_geofence_radius_m * 2.0
            or abs(float(meas.sensor_neu[2])) > 10_000.0
        ):
            return "corrupted_sensor_pose"
    elif meas.sensor_neu.size == 3 and np.all(np.isfinite(meas.sensor_neu)):
        if abs(float(meas.sensor_neu[2])) > 50_000.0:
            meas.sensor_neu = np.full(3, np.nan, dtype=np.float64)
            meas.preprocess_flags.append("corrupted_sensor_pose_cleared")

    alt_margin = 0.0 if meas.calibration_applied else cfg.uncalibrated_alt_margin_m
    min_alt = min(0.0, float(ground_ref_u_m)) + cfg.min_alt_rel_origin_m - alt_margin
    max_alt = cfg.max_alt_rel_origin_m + alt_margin

    if mt in (
        MeasurementType.POS_3D,
        MeasurementType.POS_3D_VEL_3D,
        MeasurementType.POS_3D_VEL_2D,
        MeasurementType.POS_2D,
    ):
        r_horiz = float(np.hypot(meas.z[0], meas.z[1]))
        if r_horiz > cfg.max_geofence_radius_m:
            return "outside_geofence"
        if mt != MeasurementType.POS_2D:
            alt_u = float(meas.z[2])
            if alt_u < min_alt or alt_u > max_alt:
                return "extreme_altitude"
        if mt == MeasurementType.POS_3D_VEL_3D:
            if float(np.linalg.norm(meas.z[3:6])) > cfg.max_speed_mps:
                return "extreme_velocity"
        elif mt == MeasurementType.POS_3D_VEL_2D:
            if float(np.hypot(meas.z[3], meas.z[4])) > cfg.max_speed_mps:
                return "extreme_velocity"

    elif mt in (MeasurementType.SPHERICAL_3D, MeasurementType.POLAR_2D):
        rng = float(meas.z[0])
        if rng < cfg.min_range_m or rng > cfg.max_range_m:
            return "invalid_range"
        az = float(meas.z[1])
        if mt == MeasurementType.SPHERICAL_3D:
            el = float(meas.z[2])
            if abs(el) > (0.5 * np.pi + 1e-3):
                return "invalid_elevation"
            r_h = rng * np.cos(el)
            proj_n = float(meas.sensor_neu[0]) + r_h * np.cos(az)
            proj_e = float(meas.sensor_neu[1]) + r_h * np.sin(az)
            proj_u = float(meas.sensor_neu[2]) + rng * np.sin(el)
            if float(np.hypot(proj_n, proj_e)) > cfg.max_geofence_radius_m:
                return "outside_geofence"
            if proj_u < min_alt or proj_u > max_alt:
                return "extreme_altitude"
        else:
            sens_r = float(np.hypot(meas.sensor_neu[0], meas.sensor_neu[1]))
            proj_ground_n = float(meas.sensor_neu[0]) + rng * np.cos(az)
            proj_ground_e = float(meas.sensor_neu[1]) + rng * np.sin(az)
            if max(0.0, sens_r - rng) > cfg.max_geofence_radius_m or (
                float(np.hypot(proj_ground_n, proj_ground_e)) > cfg.max_geofence_radius_m + max(0.0, max_alt)
            ):
                return "outside_geofence"

    _sanitize_noise_fields(meas)
    return None


def _is_primary_cyber_or_utm(meas: CanonicalMeasurement) -> bool:
    """
    Identify cooperative UTM or dedicated Cyber protocol sensors without misfiring on
    compound Passive-RF/Jammer tags such as 'PASSIVE-RF--JAMMER--CYBER' (Delta_MMJJ).
    """
    if meas.canonical_sensor_id.upper() in {"CEQX", "STUG", "VKYY", "QTVS"}:
        return True
    parts = [p.strip() for p in meas.modality.upper().split("--") if p.strip()]
    if not parts:
        return False
    primary = parts[0]
    return primary in {"CYBER", "UTM"}


def _project_for_whitelist(
    meas: CanonicalMeasurement,
) -> Optional[Tuple[float, float, Optional[float]]]:
    """Project Cartesian, Spherical, or Polar measurements to (n_m, e_m, optional_u_m) for cell whitelisting."""
    mt = meas.meas_type
    if mt in (MeasurementType.POS_3D, MeasurementType.POS_3D_VEL_3D, MeasurementType.POS_3D_VEL_2D):
        return float(meas.z[0]), float(meas.z[1]), float(meas.z[2])
    if mt == MeasurementType.POS_2D:
        return float(meas.z[0]), float(meas.z[1]), None
    if mt in (MeasurementType.SPHERICAL_3D, MeasurementType.POLAR_2D):
        if meas.sensor_neu.size != 3 or not np.all(np.isfinite(meas.sensor_neu)):
            return None
        rng, az = float(meas.z[0]), float(meas.z[1])
        if mt == MeasurementType.SPHERICAL_3D:
            el = float(meas.z[2])
            r_h = rng * np.cos(el)
            return (
                float(meas.sensor_neu[0] + r_h * np.cos(az)),
                float(meas.sensor_neu[1] + r_h * np.sin(az)),
                float(meas.sensor_neu[2] + rng * np.sin(el)),
            )
        return (
            float(meas.sensor_neu[0] + rng * np.cos(az)),
            float(meas.sensor_neu[1] + rng * np.sin(az)),
            None,
        )
    return None


def _measured_speed(meas: CanonicalMeasurement) -> Optional[float]:
    if meas.meas_type == MeasurementType.POS_3D_VEL_3D:
        return float(np.linalg.norm(meas.z[3:6]))
    if meas.meas_type == MeasurementType.POS_3D_VEL_2D:
        return float(np.hypot(meas.z[3], meas.z[4]))
    return None


def _radar_voxel(
    meas: CanonicalMeasurement,
    cell_size: float,
    alt_cell_size: float,
) -> RadarVoxelKey:
    ix = int(np.floor(meas.z[0] / cell_size))
    iy = int(np.floor(meas.z[1] / cell_size))
    iz = None if meas.meas_type == MeasurementType.POS_2D else int(np.floor(meas.z[2] / alt_cell_size))
    return meas.scenario_id, meas.iteration_id, ix, iy, iz


def _is_high_conf_uas_cluster_item(item: Sequence[Any], min_conf: float) -> bool:
    """
    Check whether a radar cluster item carries a high-confidence UAS taxonomic label.
    Supports both 7-tuples (with optional cls_conf) and legacy 6-tuples.
    """
    lbl = item[5]
    if lbl not in UAS_POSITIVE_LABELS:
        return False
    cls_conf = item[6] if len(item) > 6 else None
    return cls_conf is None or float(cls_conf) >= min_conf


def _has_uas_taxonomy_exemption(items: Sequence[Sequence[Any]], cfg: PreprocessConfig) -> bool:
    """
    Return True when high-confidence UAS taxonomy dominates a slow/hovering radar cluster
    (applies uniformly across non-Doppler and Doppler radars so hovering multi-rotors and
    ground UAS transmitters are not misclassified as static clutter).
    """
    if not items:
        return False
    fixed_frac = sum(1 for it in items if it[5] in ("fixed object", "land vehicle")) / len(items)
    uav_frac = sum(
        1 for it in items if _is_high_conf_uas_cluster_item(it, cfg.clutter_uas_exemption_min_conf)
    ) / len(items)
    return uav_frac >= cfg.clutter_uas_exemption_min_frac and fixed_frac < 0.20


def _evaluate_radar_cluster_is_static_clutter(
    items: Sequence[Sequence[Any]],
    cfg: PreprocessConfig,
) -> bool:
    if len(items) < cfg.clutter_min_hits:
        return False

    ts = [int(it[0]) for it in items]
    if (max(ts) - min(ts)) * 1e-9 < cfg.clutter_min_timespan_s:
        return False

    spds = [float(it[4]) for it in items if it[4] is not None]
    if spds and float(np.median(spds)) > cfg.clutter_max_speed_mps:
        return False

    if _has_uas_taxonomy_exemption(items, cfg):
        return False

    ns = np.array([float(it[1]) for it in items], dtype=np.float64)
    es = np.array([float(it[2]) for it in items], dtype=np.float64)
    pos_std = float(np.hypot(np.std(ns), np.std(es)))

    fixed_frac = sum(1 for it in items if it[5] in ("fixed object", "land vehicle")) / len(items)
    max_std = cfg.clutter_max_pos_std_m * (1.5 if fixed_frac >= 0.50 else 1.0)
    return pos_std <= max_std


def _build_static_clutter_voxels(
    events: List[CanonicalMeasurement],
    cfg: PreprocessConfig,
) -> Set[RadarVoxelKey]:
    """
    Identify recurring stationary 3D radar clutter voxels (scen_id, iter_id, ix, iy, iz)
    isolated per episode in scenario-origin NEU. Cross-modality whitelisting requires either
    a trusted primary Cyber/UTM feed or positive UAS/air-vehicle taxonomy so non-radar
    'bird'/'other'/'unknown' noise cannot unmask persistent static radar clutter cells.
    """
    cell_size = cfg.clutter_cell_size_m
    alt_size = cfg.clutter_alt_cell_size_m

    radar_bins: Dict[RadarVoxelKey, List[RadarClusterItem]] = defaultdict(list)
    whitelist_3d_counts: Counter[Tuple[Optional[int], Optional[int], int, int, int]] = Counter()
    whitelist_2d_counts: Counter[Tuple[Optional[int], Optional[int], int, int]] = Counter()

    for m in events:
        if m.is_quarantined:
            continue
        mod = m.modality.upper()
        primary_lbl, cls_conf = _extract_primary_classification(m.raw_classification, m.metadata)

        if any(k in mod for k in ("CYBER", "UTM", "CAMERA", "EO/IR", "PASSIVE-RF", "ACOUSTIC")) and "RADAR" not in mod:
            if primary_lbl in NO_INIT_LABELS or primary_lbl in ("home", "bird", "other"):
                continue
            is_trusted_cyber_utm = _is_primary_cyber_or_utm(m) and primary_lbl in CYBER_UTM_TRUSTED_LABELS
            is_positive_air = primary_lbl in UAS_POSITIVE_LABELS or primary_lbl == "air vehicle"
            if not (is_trusted_cyber_utm or is_positive_air):
                continue

            proj = _project_for_whitelist(m)
            if proj is None:
                continue
            pn, pe, pu = proj
            ix = int(np.floor(pn / cell_size))
            iy = int(np.floor(pe / cell_size))
            s_id, i_id = m.scenario_id, m.iteration_id
            if pu is not None:
                iz = int(np.floor(pu / alt_size))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            whitelist_3d_counts[(s_id, i_id, ix + dx, iy + dy, iz + dz)] += 1
            else:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        whitelist_2d_counts[(s_id, i_id, ix + dx, iy + dy)] += 1
            continue

        if "RADAR" in mod and m.meas_type in _RADAR_SPATIAL_MEAS_TYPES:
            spd = _measured_speed(m)
            if spd is not None and spd > cfg.clutter_max_speed_mps:
                continue
            vox = _radar_voxel(m, cell_size, alt_size)
            u_val = 0.0 if m.meas_type == MeasurementType.POS_2D else float(m.z[2])
            radar_bins[vox].append(
                (m.timestamp_ns, float(m.z[0]), float(m.z[1]), u_val, spd, primary_lbl, cls_conf)
            )

    min_wl = max(1, cfg.clutter_whitelist_min_hits)

    def is_whitelisted(vox: RadarVoxelKey) -> bool:
        s_id, i_id, ix, iy, iz = vox
        if whitelist_2d_counts[(s_id, i_id, ix, iy)] >= min_wl:
            return True
        if iz is not None and whitelist_3d_counts[(s_id, i_id, ix, iy, iz)] >= min_wl:
            return True
        return False

    clutter_voxels: Set[RadarVoxelKey] = set()
    for vox, items in radar_bins.items():
        if is_whitelisted(vox) or _has_uas_taxonomy_exemption(items, cfg):
            continue
        if _evaluate_radar_cluster_is_static_clutter(items, cfg):
            clutter_voxels.add(vox)
            continue

        if len(items) >= max(4, cfg.clutter_min_hits // 4):
            s_id, i_id, ix, iy, iz = vox
            merged: List[RadarClusterItem] = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if iz is None:
                        nb: RadarVoxelKey = (s_id, i_id, ix + dx, iy + dy, None)
                        if nb in radar_bins and not is_whitelisted(nb):
                            merged.extend(radar_bins[nb])
                    else:
                        for dz in (-1, 0, 1):
                            nb = (s_id, i_id, ix + dx, iy + dy, iz + dz)
                            if nb in radar_bins and not is_whitelisted(nb):
                                merged.extend(radar_bins[nb])
            if _evaluate_radar_cluster_is_static_clutter(merged, cfg):
                clutter_voxels.add(vox)

    return clutter_voxels


def _score_clutter_and_initiation(
    meas: CanonicalMeasurement,
    in_static_clutter_cell: bool,
    cfg: PreprocessConfig,
) -> Tuple[float, bool]:
    """
    Compute per-detection P(clutter) in [0.01, 0.99] and track-initiation eligibility.
    Uses memoized _extract_primary_classification and avoids list reallocation when no Pass B flags exist.
    """
    if meas.preprocess_flags and any(f in _PASS_B_MANAGED_FLAGS for f in meas.preprocess_flags):
        meas.preprocess_flags = [f for f in meas.preprocess_flags if f not in _PASS_B_MANAGED_FLAGS]

    primary_lbl, cls_conf = _extract_primary_classification(meas.raw_classification, meas.metadata)
    mod = meas.modality.upper()

    base_p = BASE_CLUTTER_PRIOR_BY_LABEL.get(primary_lbl, BASE_CLUTTER_PRIOR_BY_LABEL["unknown"])

    if _is_primary_cyber_or_utm(meas) and primary_lbl in CYBER_UTM_TRUSTED_LABELS:
        base_p = min(base_p, 0.08)
    elif any(k in mod for k in ("CAMERA", "EO/IR")) and "RADAR" not in mod and primary_lbl in CYBER_UTM_TRUSTED_LABELS:
        base_p *= 0.75

    if cls_conf is not None:
        c_cls = float(np.clip(cls_conf, 0.0, 1.0))
        base_p = c_cls * base_p + (1.0 - c_cls) * _NEUTRAL_CLUTTER_PRIOR

    det_conf = _normalize_confidence(meas.detection_confidence)
    if det_conf is not None:
        c_det = float(np.clip(det_conf, 0.0, 1.0))
        if base_p < 0.80:
            base_p = base_p + (1.0 - c_det) * (0.80 - base_p)

    if in_static_clutter_cell:
        base_p = 0.85 + 0.15 * base_p
        meas.preprocess_flags.append("static_clutter_cell")

    is_home = primary_lbl == "home"
    if is_home:
        meas.preprocess_flags.append("home_ground_station")

    clutter_p = float(np.clip(base_p, 0.01, 0.99))

    can_init = True
    if (
        meas.meas_type == MeasurementType.METADATA_ONLY
        or meas.z.size == 0
        or "state_lost_cue" in meas.preprocess_flags
    ):
        can_init = False
    if meas.is_quarantined:
        can_init = False
        meas.preprocess_flags.append("quarantined_no_init")
    if primary_lbl in NO_INIT_LABELS:
        can_init = False
    if cfg.block_bird_initiation and primary_lbl == "bird":
        can_init = False
    if cfg.block_home_initiation and is_home:
        can_init = False
    if in_static_clutter_cell or clutter_p >= cfg.block_init_clutter_prior:
        can_init = False

    return clutter_p, can_init


def sanitize_and_harmonize(
    measurements: List[CanonicalMeasurement],
    frame: LocalNEUFrame,
    cfg: Optional[PreprocessConfig] = None,
) -> Tuple[List[CanonicalMeasurement], PreprocessReport]:
    """
    Stage 2 Pass A (non-mutating): MSL-to-WGS 84 ellipsoidal datum harmonization
    (both target and sensor altitudes), swapped-(lat, lon) repair, and physical sanity filtering.
    """
    cfg = cfg or PreprocessConfig()
    report = PreprocessReport(input_events=len(measurements))
    dropped: Counter[str] = Counter()

    if not cfg.apply_msl_to_wgs84:
        undulation_m, und_src = 0.0, "disabled"
    elif cfg.geoid_undulation_m is not None:
        undulation_m, und_src = _resolve_geoid_undulation(frame, cfg)
    else:
        has_any_msl = any(
            _is_msl_datum(orig.datum) or _is_msl_datum(orig.sensor_datum)
            for orig in measurements
        )
        if has_any_msl:
            undulation_m, und_src = _resolve_geoid_undulation(frame, cfg)
        else:
            undulation_m, und_src = 0.0, "not_needed_all_ellipsoidal"

    report.geoid_undulation_used_m = round(undulation_m, 4)
    report.geoid_resolution_source = und_src

    cloned_with_adj: List[Tuple[CanonicalMeasurement, bool, bool]] = []
    for orig in measurements:
        m = _clone_measurement(orig)
        t_adj, s_adj = False, False
        if cfg.apply_msl_to_wgs84 and abs(undulation_m) > 1e-3:
            t_adj, s_adj = _apply_msl_harmonization_in_place(m, frame, undulation_m)
        cloned_with_adj.append((m, t_adj, s_adj))

    ground_refs = _compute_episode_ground_ref_u_m([item[0] for item in cloned_with_adj], frame)

    sanitized: List[CanonicalMeasurement] = []
    for m, t_adj, s_adj in cloned_with_adj:
        g_ref = ground_refs.get((m.scenario_id, m.iteration_id), 0.0)
        reason = _check_physical_sanity(m, cfg, ground_ref_u_m=g_ref, frame=frame)
        if reason is not None:
            dropped[reason] += 1
            continue

        if t_adj:
            report.msl_adjusted_events += 1
        if s_adj:
            report.sensor_msl_adjusted_events += 1

        sanitized.append(m)

    _sort_measurements_episode_chronological(sanitized)
    report.output_events = len(sanitized)
    report.dropped_counts = dict(dropped)
    return sanitized, report


def score_and_mask_clutter(
    measurements: List[CanonicalMeasurement],
    cfg: Optional[PreprocessConfig] = None,
    report: Optional[PreprocessReport] = None,
) -> Tuple[List[CanonicalMeasurement], PreprocessReport]:
    """
    Stage 2 Pass B: 3D static radar clutter map + per-detection clutter prior & initiation scoring.
    Run AFTER sensor bias/clock calibration so cross-modality cell whitelisting aligns spatially.
    """
    cfg = cfg or PreprocessConfig()
    rep = report or PreprocessReport(input_events=len(measurements), output_events=len(measurements))

    clutter_voxels: Set[RadarVoxelKey] = set()
    if cfg.enable_static_clutter_map:
        clutter_voxels = _build_static_clutter_voxels(measurements, cfg)
        rep.static_clutter_cells = len(clutter_voxels)

    cell_size = cfg.clutter_cell_size_m
    alt_size = cfg.clutter_alt_cell_size_m

    rep.static_clutter_flagged_events = 0
    rep.home_flagged_events = 0
    rep.blocked_init_events = 0

    for m in measurements:
        in_clutter = False
        if clutter_voxels and "RADAR" in m.modality.upper() and m.meas_type in _RADAR_SPATIAL_MEAS_TYPES:
            vox = _radar_voxel(m, cell_size, alt_size)
            if vox in clutter_voxels:
                spd = _measured_speed(m)
                if spd is None or spd <= cfg.clutter_max_speed_mps:
                    in_clutter = True

        clutter_p, can_init = _score_clutter_and_initiation(m, in_clutter, cfg)
        m.clutter_prior = clutter_p
        m.can_initiate = can_init

        if in_clutter:
            rep.static_clutter_flagged_events += 1
        if "home_ground_station" in m.preprocess_flags:
            rep.home_flagged_events += 1
        if not can_init:
            rep.blocked_init_events += 1

    _sort_measurements_episode_chronological(measurements)
    rep.output_events = len(measurements)
    return measurements, rep


def preprocess_measurements(
    measurements: List[CanonicalMeasurement],
    frame: LocalNEUFrame,
    cfg: Optional[PreprocessConfig] = None,
) -> Tuple[List[CanonicalMeasurement], PreprocessReport]:
    """Combined Stage 2 convenience wrapper (Pass A + Pass B)."""
    cfg = cfg or PreprocessConfig()
    sanitized, report = sanitize_and_harmonize(measurements, frame, cfg=cfg)
    return score_and_mask_clutter(sanitized, cfg=cfg, report=report)