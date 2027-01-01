from __future__ import annotations

import ast
from collections import defaultdict
import dataclasses
from dataclasses import dataclass
import json
import re
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np

from stage1.models import CanonicalMeasurement, FriendlyUASPriors

try:
    from stage2.preprocess import trust_reported_velocity as _stage2_trust_reported_velocity
except Exception:  # pragma: no cover - defensive fallback if stage2 is not yet imported
    _stage2_trust_reported_velocity = None

# Official submission dropdown enumerations (Tables C.2, C.3, C.4)
CLASSIFICATION_ENUM = (
    "Fixed Wing UAS",
    "Rotary Wing UAS",
    "UAS Transmitter",
    "Unknown",
    "Not Applicable",
)

IDENTITY_ENUM = (
    "Hostile",
    "Friendly",
    "Unknown",
    "Not Applicable",
)

UAV_MODEL_ENUM = (
    "DJI Mavic 3",
    "DJI Mavic 3 Enterprise",
    "MTRC 300R",
    "Autel Drone",
    "Parrot Anafi",
    "FPV",
    "FPV Chimera",
    "Unknown",
    "Not Applicable",
)

PROTOCOL_ENUM = (
    "DJI Ocusyinc",  # Exact spelling from Table C.4
    "Autel Skylink",
    "Wifi",
    "Video",
    "Digital video link type 2",
    "DIY Crossfire",
    "Unknown",
    "Not Applicable",
)

SERIAL_NUMBER_ENUM = (
    "F45TB21BR1AE03FP",
    "163DG1700154R3",
    "F5FHD233M00DEYG6",
    "1ZNBJAB00C00MQ",
    "1748FEV2HL7824051124",
    "Unknown",
    "Not Applicable",
)

FREQ_BAND_ENUM = (
    "2400-2483.5",
    "5725-5850",
    "902-928",
    "5150-5250",
    "2200-2500",
    "Unknown",
    "Not Applicable",
)

# Internal classification hypotheses: [Fixed Wing UAS, Rotary Wing UAS, UAS Transmitter, Clutter]
HYPOTHESES = ("Fixed Wing UAS", "Rotary Wing UAS", "UAS Transmitter", "Clutter")

# Likelihood vectors P(raw_label | hypothesis) for the 17 SAPIENT classification strings
RAW_CLASS_LIKELIHOOD: Dict[str, np.ndarray] = {
    "uav fixed wing": np.array([0.85, 0.08, 0.02, 0.05]),
    "fixed_wing": np.array([0.80, 0.08, 0.02, 0.10]),
    "uav rotary wing": np.array([0.08, 0.85, 0.02, 0.05]),
    "uav transmitter": np.array([0.05, 0.05, 0.85, 0.05]),
    "em transmitter": np.array([0.10, 0.10, 0.70, 0.10]),
    "uav": np.array([0.42, 0.45, 0.08, 0.05]),
    "air vehicle": np.array([0.38, 0.38, 0.04, 0.20]),
    "home": np.array([0.05, 0.05, 0.65, 0.25]),
    "bird": np.array([0.12, 0.15, 0.01, 0.72]),
    "animal": np.array([0.03, 0.05, 0.01, 0.91]),
    "manned fixed wing": np.array([0.15, 0.02, 0.01, 0.82]),
    "manned rotary wing": np.array([0.02, 0.15, 0.01, 0.82]),
    "fixed object": np.array([0.02, 0.05, 0.18, 0.75]),
    "land vehicle": np.array([0.02, 0.03, 0.10, 0.85]),
    "sea vessel": np.array([0.02, 0.02, 0.05, 0.91]),
    "other": np.array([0.20, 0.20, 0.15, 0.45]),
    "unknown": np.array([0.25, 0.25, 0.25, 0.25]),
}

# Explicit precedence order for separator-normalized, word-boundary SAPIENT label matching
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

# Modality reliability multipliers w_mod in [0.4, 1.2] (Math Spec v3.0 Section 2.3)
MODALITY_CLASS_WEIGHT: Dict[str, float] = {
    "PASSIVE-RF": 0.90,
    "CYBER": 1.20,
    "CAMERA": 1.10,
    "EO/IR": 1.10,
    "UTM": 1.20,
    "RADAR": 0.50,
    "ACOUSTIC": 0.60,
}

# Regex matchers mapping raw metadata text onto Table C.4 canonical dropdown values
MODEL_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"mavic\s*3\s*enterprise|\bm3e\b", re.I), "DJI Mavic 3 Enterprise"),
    (re.compile(r"mavic\s*3|\bdji\s*3\b", re.I), "DJI Mavic 3"),
    (re.compile(r"mtrc\s*300r|matrice\s*300", re.I), "MTRC 300R"),
    (re.compile(r"\bautel\b", re.I), "Autel Drone"),
    (re.compile(r"parrot\s*anafi|\banafi\b", re.I), "Parrot Anafi"),
    (re.compile(r"fpv\s*chimera|\bchimera\b", re.I), "FPV Chimera"),
    (re.compile(r"\bfpv\b", re.I), "FPV"),
]

# Known out-of-vocabulary UAV models in scenario archives (map to "Unknown" rather than "Not Applicable")
OOV_FIXED_WING_MODEL_RE = re.compile(
    r"\b(?:heidrun|quantum\s*vector|vector|rq(?:[-\s]?\d+[a-z0-9]*)?)\b",
    re.I,
)
OOV_ROTARY_MODEL_RE = re.compile(
    r"\b(?:skyranger|skydio(?:\s*x10d?)?|x10d)\b",
    re.I,
)
EXPLICIT_MODEL_KEY_RE = re.compile(
    r"\b(?:uav_?model|manufacturer|platform|model)\s*['\"]?\s*[:=]\s*['\"]?([A-Za-z0-9_\- ]{2,})",
    re.I,
)

PROTOCOL_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"ocusy?nc|\bo3\+|\bo3\b|\bo2\b", re.I), "DJI Ocusyinc"),
    (re.compile(r"skylink", re.I), "Autel Skylink"),
    (re.compile(r"wi-?fi|802\.11", re.I), "Wifi"),
    (re.compile(r"digital\s*video\s*link\s*type\s*2", re.I), "Digital video link type 2"),
    (re.compile(r"crossfire|\bcrsf\b|\btbs\b", re.I), "DIY Crossfire"),
    # Restrict generic 'Video' protocol to RF/video-link terminology so EO/IR 'video' streams do not misfire
    (
        re.compile(
            r"analog\s*fpv|\bvideo\s*(?:link|tx|transmitter|downlink)\b"
            r"|(?:protocol|link)\s*['\"]?\s*[:=]\s*['\"]?video\b",
            re.I,
        ),
        "Video",
    ),
]

FREQ_BAND_RANGES: List[Tuple[float, float, str]] = [
    (2400.0, 2483.5, "2400-2483.5"),
    (5725.0, 5850.0, "5725-5850"),
    (902.0, 928.0, "902-928"),
    (5150.0, 5250.0, "5150-5250"),
    (2200.0, 2500.0, "2200-2500"),
]

FRIENDLY_ID_RE = re.compile(
    r"\bfriendly\b|(?:team|force|side|iff|affiliation|identity)\s*['\"]?\s*[:=]\s*['\"]?(?:blue|friendly)\b",
    re.I,
)
HOSTILE_ID_RE = re.compile(
    r"\bhostile\b|\benemy\b|(?:team|force|side|iff|affiliation|identity)\s*['\"]?\s*[:=]\s*['\"]?(?:red|hostile|enemy)\b",
    re.I,
)

_IGNORED_PRIOR_TOKENS = frozenset({
    "",
    "unknown",
    "not applicable",
    "n/a",
    "na",
    "none",
    "null",
    "nan",
    "-",
})

_BROAD_ISM_BANDS = frozenset({"2400-2483.5", "5725-5850", "2200-2500"})

_EXPLICIT_SERIAL_KEY_RE = re.compile(
    r"\b(?:serial(?:[\s_]*number)?|serialnumber|drone_?id|uas_?id|sn)\s*['\"]?\s*[:=]\s*['\"]?\s*([A-Za-z0-9\-]{4,})",
    re.I,
)


def normalize_friendly_serial(raw_serial: Any) -> Optional[str]:
    """
    Strip surrounding whitespace/quotes and normalize a UAS serial token to uppercase.
    Returns None for empty, short (<4 chars), or placeholder ('Unknown', 'N/A', etc.) tokens.
    """
    if raw_serial is None or isinstance(raw_serial, bool):
        return None
    s = str(raw_serial).strip().strip("'\"").strip()
    if not s or s.lower() in _IGNORED_PRIOR_TOKENS or len(s) < 4:
        return None
    return s.upper()


def _is_frozen_hold_measurement(meas: CanonicalMeasurement) -> bool:
    """Return True if Stage 2 flagged this detection as a frozen/held repeat frame."""
    flags = getattr(meas, "preprocess_flags", ()) or ()
    if "is_frozen_hold" in flags:
        return True
    meta = getattr(meas, "metadata", None)
    if isinstance(meta, dict):
        if bool(meta.get("is_frozen_hold")) or bool(meta.get("skip_attribute_repeat_update")):
            return True
    return False


def _measurement_trusts_reported_velocity(meas: CanonicalMeasurement) -> bool:
    """
    Check whether a measurement's reported velocity is trustworthy (False for Charlie_VKYY
    0.0 m/s placeholder velocities or explicit metadata['trust_reported_velocity'] == False).
    """
    if _stage2_trust_reported_velocity is not None:
        try:
            return bool(_stage2_trust_reported_velocity(meas))
        except Exception:
            pass
    meta = getattr(meas, "metadata", None)
    if isinstance(meta, dict) and meta.get("trust_reported_velocity") is False:
        return False
    sid = (getattr(meas, "canonical_sensor_id", None) or getattr(meas, "sensor_id", "") or "").strip().upper()
    if sid == "VKYY" or sid.endswith("_VKYY"):
        return False
    return True


@dataclass
class TrackAttributesSnapshot:
    classification: str
    classification_confidence: float
    identity: str
    uav_model: str
    protocol: str
    serial_number: str
    signal_frequency_band: str
    clutter_prob: float
    uas_confidence: float = -1.0
    winning_class_prob: float = -1.0

    def __post_init__(self) -> None:
        if self.uas_confidence < 0.0:
            self.uas_confidence = round(float(np.clip(1.0 - self.clutter_prob, 0.0, 1.0)), 4)
        if self.winning_class_prob < 0.0:
            self.winning_class_prob = float(self.classification_confidence)


@dataclass(frozen=True)
class _NormalizedFriendlyPriors:
    serials: FrozenSet[str]
    canonical_models: FrozenSet[str]
    raw_model_patterns: Tuple[re.Pattern[str], ...]
    protocols: FrozenSet[str]
    freq_bands: FrozenSet[str]
    freq_points_mhz: Tuple[float, ...]
    freq_ranges_mhz: Tuple[Tuple[float, float], ...]

    @property
    def is_empty(self) -> bool:
        return not (
            self.serials
            or self.canonical_models
            or self.raw_model_patterns
            or self.protocols
            or self.freq_bands
            or self.freq_points_mhz
            or self.freq_ranges_mhz
        )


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


def _modality_weight(modality: str, canonical_sensor_id: str = "") -> float:
    sid = canonical_sensor_id.strip().upper()
    if sid in {"CEQX", "STUG"}:
        return MODALITY_CLASS_WEIGHT["CYBER"]
    if sid in {"VKYY", "QTVS"}:
        return MODALITY_CLASS_WEIGHT["UTM"]
    if sid in {"WCFX", "WVFX", "NJQL", "FGIX"}:
        return MODALITY_CLASS_WEIGHT["CAMERA"]
    if sid in {"MMJJ", "IKJX"}:
        return 0.95
    if sid in {"ILYS", "ORFH", "SMFS", "OEPS", "GTYT"}:
        return MODALITY_CLASS_WEIGHT["PASSIVE-RF"]

    m = modality.strip().upper()
    parts = [p.strip() for p in m.split("--") if p.strip()]
    primary = parts[0] if parts else m
    for k, w in MODALITY_CLASS_WEIGHT.items():
        if k in primary:
            return w
    for k, w in MODALITY_CLASS_WEIGHT.items():
        if k in m:
            return w
    return 0.60


def _match_canonical_label(text: str) -> str:
    norm = re.sub(r"[\s_-]+", " ", text.strip().lower())
    if not norm:
        return "unknown"
    for pat, canonical in _LABEL_MATCH_RULES:
        if pat.search(norm):
            return canonical
    return "unknown"


def _parse_structured(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        pass
    try:
        return ast.literal_eval(text)
    except Exception:
        return None


def _collect_weighted_labels(node: Any, parent_w: float = 1.0, depth: int = 0) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    if isinstance(node, list):
        for item in node:
            out.extend(_collect_weighted_labels(item, parent_w=parent_w, depth=depth))
        return out
    if isinstance(node, str):
        lbl = _match_canonical_label(node)
        if lbl != "unknown" or depth == 0:
            out.append((lbl, parent_w))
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
        c_val = _normalize_confidence(node.get("confidence", node.get("score")))
        own_w = c_val if c_val is not None else 0.5
        eff_w = parent_w * own_w if depth > 0 else own_w

        subs: List[Tuple[str, float]] = []
        for sk in ("subClass", "subclass", "subClassification", "children"):
            if sk in node and node[sk]:
                subs.extend(_collect_weighted_labels(node[sk], parent_w=eff_w, depth=depth + 1))
        valid_subs = [(l, w) for l, w in subs if l != "unknown" and w > 0.02]
        if valid_subs:
            out.extend(valid_subs)
        elif lbl_raw:
            out.append((_match_canonical_label(str(lbl_raw)), max(eff_w, 0.05)))
        return out
    return out


def _extract_weighted_classes(
    raw_cls: Optional[str],
    metadata: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, float]]:
    """
    Extract [(canonical_label, weight), ...] from SAPIENT classification strings,
    JSON/Python dicts & nested subClass trees, or fallback objectInfo/trackInfo metadata.
    """
    if raw_cls is not None and str(raw_cls).strip():
        text = str(raw_cls).strip()
        if text.startswith("[") or text.startswith("{"):
            parsed = _parse_structured(text)
            if parsed is not None:
                items = _collect_weighted_labels(parsed)
                if items:
                    non_unk = [(l, w) for l, w in items if l != "unknown"]
                    return non_unk if non_unk else [("unknown", 0.5)]

            fb: List[Tuple[str, float]] = []
            for pm in re.finditer(
                r"(?:type|class|classification|name)\s*['\"]?\s*[:=]\s*['\"]([^'\"]+)['\"]"
                r"(?:[^}\]]*?(?:confidence|score)\s*['\"]?\s*[:=]\s*([0-9]*\.?[0-9]+))?",
                text,
                flags=re.IGNORECASE,
            ):
                lbl = _match_canonical_label(pm.group(1))
                c_val = _normalize_confidence(pm.group(2))
                fb.append((lbl, c_val if c_val is not None else 0.5))
            if fb:
                non_unk = [(l, w) for l, w in fb if l != "unknown"]
                return non_unk if non_unk else [("unknown", 0.5)]

        lbl = _match_canonical_label(text)
        if lbl != "unknown":
            return [(lbl, 1.0)]

    if metadata:
        for key in ("objectInfo", "trackInfo"):
            val = metadata.get(key)
            if val is not None and str(val).strip():
                res = _extract_weighted_classes(str(val), metadata=None)
                if res and any(l != "unknown" for l, _ in res):
                    return res

    return [("unknown", 1.0)] if (raw_cls and str(raw_cls).strip()) else []


def _extract_raw_class_tokens(raw_cls: Optional[str]) -> List[str]:
    """Backward-compatible helper returning canonical label strings sorted by confidence weight."""
    weighted = _extract_weighted_classes(raw_cls, metadata=None)
    if not weighted:
        return []
    weighted_sorted = sorted(weighted, key=lambda pair: pair[1], reverse=True)
    seen: List[str] = []
    for lbl, _ in weighted_sorted:
        if lbl not in seen:
            seen.append(lbl)
    return seen or ["unknown"]


def _freq_mhz_to_band(f_mhz: float, bw_mhz: float = 0.0) -> Optional[str]:
    if not np.isfinite(f_mhz) or f_mhz <= 0.0:
        return None
    f_lo = f_mhz - 0.5 * max(bw_mhz, 0.0)
    f_hi = f_mhz + 0.5 * max(bw_mhz, 0.0)
    if bw_mhz > 0.0 and 2200.0 <= f_lo and f_hi <= 2500.0 and (f_lo < 2400.0 or f_hi > 2483.5):
        return "2200-2500"
    for lo, hi, label in FREQ_BAND_RANGES:
        if lo <= f_mhz <= hi:
            return label
    return None


def _numeric_to_mhz(val: float) -> Optional[float]:
    if not np.isfinite(val) or val <= 0.0:
        return None
    if val >= 1e8:                # Hz (e.g., 2440000000 or 2.44e9)
        return val * 1e-6
    if 1e5 <= val < 1e8:          # kHz
        return val * 1e-3
    if 100.0 <= val <= 10_000.0:  # MHz
        return val
    if 0.8 <= val <= 10.0:        # GHz
        return val * 1000.0
    return None


def _extract_freq_details(
    text: str,
    signal_meta: Any = None,
) -> Tuple[Optional[str], bool, List[float]]:
    """
    Extract (canonical_band, has_any_rf_freq_evidence, observed_frequencies_mhz) from
    structured SAPIENT `signal` metadata and text fields without matching meter distances.
    """
    has_freq_evidence = False
    matched_band: Optional[str] = None
    observed_mhz: List[float] = []

    if signal_meta is not None:
        sig_str = str(signal_meta).strip()
        parsed = _parse_structured(sig_str) if (sig_str.startswith("[") or sig_str.startswith("{")) else None
        if parsed is not None:
            nodes = parsed if isinstance(parsed, list) else [parsed]
            for node in nodes:
                if isinstance(node, dict):
                    bw_mhz = 0.0
                    for bwk in ("bandwidth", "bw", "span"):
                        if bwk in node and node[bwk] is not None:
                            try:
                                b_raw = float(node[bwk])
                                bw_mhz = b_raw * 1e-6 if b_raw >= 1e6 else (b_raw if b_raw >= 1.0 else b_raw * 1000.0)
                            except (TypeError, ValueError):
                                pass
                    for fk in ("centerFrequency", "frequency", "freq", "carrierFrequency"):
                        if fk in node and node[fk] is not None:
                            try:
                                f_mhz = _numeric_to_mhz(float(node[fk]))
                                if f_mhz is not None:
                                    has_freq_evidence = True
                                    observed_mhz.append(f_mhz)
                                    if matched_band is None:
                                        matched_band = _freq_mhz_to_band(f_mhz, bw_mhz=bw_mhz)
                            except (TypeError, ValueError):
                                pass

    if not text:
        return matched_band, has_freq_evidence, observed_mhz

    for _, _, label in FREQ_BAND_RANGES:
        if re.search(rf"(?<![0-9.]){re.escape(label)}(?![0-9.])", text):
            has_freq_evidence = True
            if matched_band is None:
                matched_band = label

    for m in re.finditer(r"(?<![A-Za-z0-9_])(\d{2,4}(?:\.\d+)?)\s*mhz\b", text, re.I):
        f_mhz = float(m.group(1))
        has_freq_evidence = True
        observed_mhz.append(f_mhz)
        if matched_band is None:
            matched_band = _freq_mhz_to_band(f_mhz)

    for m in re.finditer(r"(?<![A-Za-z0-9_])(\d{1,2}(?:\.\d{1,6})?)\s*ghz\b", text, re.I):
        f_mhz = float(m.group(1)) * 1000.0
        has_freq_evidence = True
        observed_mhz.append(f_mhz)
        if matched_band is None:
            matched_band = _freq_mhz_to_band(f_mhz)

    for m in re.finditer(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*hz\b", text, re.I):
        f_mhz = _numeric_to_mhz(float(m.group(1)))
        if f_mhz is not None:
            has_freq_evidence = True
            observed_mhz.append(f_mhz)
            if matched_band is None:
                matched_band = _freq_mhz_to_band(f_mhz)

    for m in re.finditer(
        r"(?:center_?frequency|carrier_?frequency|frequency|freq)\s*['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\b",
        text,
        re.I,
    ):
        f_mhz = _numeric_to_mhz(float(m.group(1)))
        if f_mhz is not None:
            has_freq_evidence = True
            observed_mhz.append(f_mhz)
            if matched_band is None:
                matched_band = _freq_mhz_to_band(f_mhz)

    return matched_band, has_freq_evidence, observed_mhz


def _extract_freq_band_with_evidence(text: str, signal_meta: Any = None) -> Tuple[Optional[str], bool]:
    """
    Extract canonical Table C.4 frequency band and whether ANY explicit RF frequency
    evidence (including out-of-vocabulary bands like 433 MHz) was observed.
    """
    band, has_ev, _ = _extract_freq_details(text, signal_meta=signal_meta)
    return band, has_ev


def _extract_freq_band(text: str) -> Optional[str]:
    """Backward-compatible wrapper returning matched canonical frequency band or None."""
    band, _ = _extract_freq_band_with_evidence(text, signal_meta=None)
    return band


def _iter_scalar_items(val: Any) -> Iterable[Any]:
    if val is None:
        return ()
    if isinstance(val, (str, bytes, dict)):
        return (val,)
    if isinstance(val, Iterable):
        return val
    return (val,)


def _normalize_friendly_priors(priors: Optional[Any]) -> Optional[_NormalizedFriendlyPriors]:
    """
    Normalize Stage 1 `FriendlyUASPriors` (or dict equivalent) into fast lookup sets/patterns
    for Blue-force serial numbers, models, protocols, and RF frequencies/bands.
    """
    if priors is None:
        return None
    if isinstance(priors, _NormalizedFriendlyPriors):
        return None if priors.is_empty else priors

    serials: Set[str] = set()
    canon_models: Set[str] = set()
    raw_model_strings: Set[str] = set()
    protocols: Set[str] = set()
    freq_bands: Set[str] = set()
    freq_points: Set[float] = set()
    freq_ranges: Set[Tuple[float, float]] = set()

    def add_serial(v: Any) -> None:
        sn_norm = normalize_friendly_serial(v)
        if sn_norm is not None:
            serials.add(sn_norm)

    def add_model(v: Any) -> None:
        if v is None:
            return
        s = str(v).strip()
        if s.lower() in _IGNORED_PRIOR_TOKENS or len(s) < 2:
            return
        matched_canon = False
        for pat, canon in MODEL_PATTERNS:
            if pat.search(s):
                canon_models.add(canon)
                matched_canon = True
                break
        if s in UAV_MODEL_ENUM and s not in ("Unknown", "Not Applicable"):
            canon_models.add(s)
            matched_canon = True
        if not matched_canon:
            raw_model_strings.add(s)

    def add_protocol(v: Any) -> None:
        if v is None:
            return
        s = str(v).strip()
        if s.lower() in _IGNORED_PRIOR_TOKENS:
            return
        for pat, canon in PROTOCOL_PATTERNS:
            if pat.search(s):
                protocols.add(canon)
                return
        if s in PROTOCOL_ENUM and s not in ("Unknown", "Not Applicable"):
            protocols.add(s)

    def add_freq(v: Any) -> None:
        if v is None:
            return
        if isinstance(v, (int, float, np.number)):
            f_mhz = _numeric_to_mhz(float(v))
            if f_mhz is not None:
                freq_points.add(round(f_mhz, 3))
                band = _freq_mhz_to_band(f_mhz)
                if band is not None:
                    freq_bands.add(band)
            return
        if isinstance(v, (tuple, list)) and len(v) == 2:
            try:
                lo_mhz = _numeric_to_mhz(float(v[0]))
                hi_mhz = _numeric_to_mhz(float(v[1]))
                if lo_mhz is not None and hi_mhz is not None and lo_mhz <= hi_mhz:
                    freq_ranges.add((round(lo_mhz, 3), round(hi_mhz, 3)))
                    mid_band = _freq_mhz_to_band(0.5 * (lo_mhz + hi_mhz), bw_mhz=(hi_mhz - lo_mhz))
                    if mid_band is not None:
                        freq_bands.add(mid_band)
                    return
            except (TypeError, ValueError):
                pass

        s = str(v).strip()
        if s.lower() in _IGNORED_PRIOR_TOKENS:
            return
        for _, _, label in FREQ_BAND_RANGES:
            if label in s:
                freq_bands.add(label)

        # Parse explicit numeric intervals such as "2400-2483.5 MHz" or "2.4 - 2.4835 GHz"
        rng_match = re.search(
            r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*(ghz|mhz|khz|hz)?",
            s,
            flags=re.I,
        )
        if rng_match:
            lo_raw = float(rng_match.group(1))
            hi_raw = float(rng_match.group(2))
            unit = (rng_match.group(3) or "").lower()
            scale = 1000.0 if unit == "ghz" else (1e-3 if unit == "khz" else (1e-6 if unit == "hz" else 1.0))
            lo_mhz = _numeric_to_mhz(lo_raw * scale) if unit == "" else lo_raw * scale
            hi_mhz = _numeric_to_mhz(hi_raw * scale) if unit == "" else hi_raw * scale
            if lo_mhz is not None and hi_mhz is not None and lo_mhz <= hi_mhz:
                freq_ranges.add((round(lo_mhz, 3), round(hi_mhz, 3)))
                band = _freq_mhz_to_band(0.5 * (lo_mhz + hi_mhz), bw_mhz=(hi_mhz - lo_mhz))
                if band is not None:
                    freq_bands.add(band)
                return

        try:
            f_num = _numeric_to_mhz(float(s))
            if f_num is not None:
                freq_points.add(round(f_num, 3))
                band = _freq_mhz_to_band(f_num)
                if band is not None:
                    freq_bands.add(band)
                return
        except ValueError:
            pass

        band_det, _, obs_mhz = _extract_freq_details(s)
        if band_det is not None:
            freq_bands.add(band_det)
        for fm in obs_mhz:
            freq_points.add(round(fm, 3))

    def harvest_mapping(mapping: Dict[str, Any]) -> None:
        for raw_k, val in mapping.items():
            if val is None or isinstance(val, bool):
                continue
            k = str(raw_k).strip().lower()
            if any(tok in k for tok in ("entr", "record", "row", "drone", "item", "platform_list")):
                for sub in _iter_scalar_items(val):
                    harvest_object(sub)
            elif "serial" in k or k in {"sn", "sns", "uas_id", "drone_id"}:
                for item in _iter_scalar_items(val):
                    add_serial(item)
            elif any(tok in k for tok in ("model", "platform", "aircraft", "airframe", "drone_type", "uav_type")):
                for item in _iter_scalar_items(val):
                    add_model(item)
            elif any(tok in k for tok in ("proto", "link")):
                for item in _iter_scalar_items(val):
                    add_protocol(item)
            elif any(tok in k for tok in ("freq", "band", "channel", "mhz", "ghz")):
                if isinstance(val, (tuple, list)) and len(val) == 2 and all(
                    isinstance(x, (int, float, np.number)) for x in val
                ):
                    add_freq(val)
                else:
                    for item in _iter_scalar_items(val):
                        add_freq(item)

    def harvest_object(obj: Any) -> None:
        if obj is None:
            return
        if isinstance(obj, (set, frozenset, list, tuple)):
            for item in obj:
                if isinstance(item, (dict, FriendlyUASPriors)) or dataclasses.is_dataclass(item):
                    harvest_object(item)
                else:
                    add_serial(item)
            return
        if isinstance(obj, dict):
            harvest_mapping(obj)
            return
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            field_map = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
            harvest_mapping(field_map)
            return
        if hasattr(obj, "__dict__") and not isinstance(obj, type):
            harvest_mapping(vars(obj))

    harvest_object(priors)

    compiled_models: List[re.Pattern[str]] = []
    for raw_m in sorted(raw_model_strings):
        tokens = [re.escape(tok) for tok in re.split(r"[\s_\-]+", raw_m.strip()) if tok]
        if tokens:
            pat_str = r"\b" + r"[\s_\-]*".join(tokens) + r"\b"
            compiled_models.append(re.compile(pat_str, re.I))

    norm = _NormalizedFriendlyPriors(
        serials=frozenset(serials),
        canonical_models=frozenset(canon_models),
        raw_model_patterns=tuple(compiled_models),
        protocols=frozenset(protocols),
        freq_bands=frozenset(freq_bands),
        freq_points_mhz=tuple(sorted(freq_points)),
        freq_ranges_mhz=tuple(sorted(freq_ranges)),
    )
    return None if norm.is_empty else norm


def _serial_matches_friendly(obs_serial_raw: str, friendly_serials: FrozenSet[str]) -> bool:
    obs_serial_upper = normalize_friendly_serial(obs_serial_raw)
    if obs_serial_upper is None:
        return False
    normalized_friendly = {
        sn_clean for sn in friendly_serials if (sn_clean := normalize_friendly_serial(sn)) is not None
    }
    if obs_serial_upper in normalized_friendly:
        return True
    # Handle CTA-2063-A 4-char manufacturer prefix + serial payload variations (>= 12 chars)
    for blue_sn in normalized_friendly:
        if len(obs_serial_upper) >= 12 and len(blue_sn) >= 12:
            if obs_serial_upper.endswith(blue_sn) or blue_sn.endswith(obs_serial_upper):
                return True
    return False


class AttributeFusionState:
    """Recursive Bayesian classifier, NATO 1241 identity tracker, and Table C.4 metadata store."""

    def __init__(self, friendly_priors: Optional[FriendlyUASPriors] = None) -> None:
        self.class_log_probs = np.log(np.array([0.30, 0.35, 0.15, 0.20], dtype=np.float64))
        self.has_classifying_obs = False
        self.has_explicit_unknown_class = False

        self.id_log_probs = np.log(np.array([0.50, 0.50], dtype=np.float64))
        self.has_identity_obs = False
        self._friendly_priors = _normalize_friendly_priors(friendly_priors)

        self.model_votes: Dict[str, float] = defaultdict(float)
        self.protocol_votes: Dict[str, float] = defaultdict(float)
        self.serial_votes: Dict[str, float] = defaultdict(float)
        self.freq_votes: Dict[str, float] = defaultdict(float)

        self.has_rf_or_cyber_obs = False
        self.has_utm_obs = False
        self.episode_has_utm = False
        self.has_model_evidence = False
        self.has_protocol_evidence = False
        self.has_serial_evidence = False
        self.has_freq_evidence = False

        self._sensor_hits: Dict[str, int] = defaultdict(int)
        self._loc_sensor_hits: Dict[str, int] = defaultdict(int)
        self._bearing_sensor_hits: Dict[str, int] = defaultdict(int)
        self._bearing_sensor_weight: Dict[str, float] = defaultdict(float)
        self._quarantined_hits: Dict[str, int] = defaultdict(int)
        self._quarantined_last_ts_ns: Dict[str, int] = {}
        self._sensor_last_ts_ns: Dict[str, int] = {}
        self.distinct_modalities: Set[str] = set()
        self.total_updates: int = 0
        self.first_ts_ns: Optional[int] = None
        self.last_ts_ns: Optional[int] = None
        self._clutter_prior_sum: float = 0.0
        self.has_specific_uas_evidence: bool = False

        # v3.2 sensor-quirk provenance flags for STAT hover-clutter demotion guard
        self.has_untrusted_velocity_obs: bool = False
        self.last_update_was_frozen_hold: bool = False
        self.last_update_untrusted_velocity: bool = False

    @property
    def sensor_keys(self) -> Set[str]:
        """Distinct normalized TEAM:SENSOR keys that contributed non-frozen updates to this track."""
        return set(self._sensor_hits.keys())

    @property
    def mean_clutter_prior(self) -> float:
        """Running mean Stage 2 clutter prior across detections associated to this track."""
        return (self._clutter_prior_sum / self.total_updates) if self.total_updates > 0 else 0.30

    def merge_from(self, other: "AttributeFusionState") -> None:
        """
        Fold categorical votes, sensor diversity, hit counts, time span, UTM flags,
        and identity evidence from a merged shadow track or stitched Stage 3.5 TrackFragment.
        """
        if other is self:
            return

        for k, v in other.model_votes.items():
            self.model_votes[k] += v
        for k, v in other.protocol_votes.items():
            self.protocol_votes[k] += v
        for k, v in other.serial_votes.items():
            self.serial_votes[k] += v
        for k, v in other.freq_votes.items():
            self.freq_votes[k] += v

        other_loc = getattr(other, "_loc_sensor_hits", {})
        other_brg = getattr(other, "_bearing_sensor_hits", {})
        other_brg_w = getattr(other, "_bearing_sensor_weight", {})
        other_quar = getattr(other, "_quarantined_hits", {})
        other_quar_ts = getattr(other, "_quarantined_last_ts_ns", {})

        for s_key, hits in other_loc.items():
            self._loc_sensor_hits[s_key] += int(hits)
        for s_key, hits in other_brg.items():
            self._bearing_sensor_hits[s_key] += int(hits)
        for s_key, w_val in other_brg_w.items():
            self._bearing_sensor_weight[s_key] += float(w_val)
        for s_key, hits in other_quar.items():
            self._quarantined_hits[s_key] += int(hits)
        for s_key, ts_ns in other_quar_ts.items():
            prev_q_ts = self._quarantined_last_ts_ns.get(s_key)
            if prev_q_ts is None or ts_ns > prev_q_ts:
                self._quarantined_last_ts_ns[s_key] = ts_ns

        # Fallback if `other` only populated `_sensor_hits` directly
        for s_key, hits in other._sensor_hits.items():
            if s_key not in other_loc and s_key not in other_brg:
                self._loc_sensor_hits[s_key] += int(hits)

        rebuilt_hits: Dict[str, int] = defaultdict(int)
        for s_k, cnt in self._loc_sensor_hits.items():
            if cnt > 0:
                rebuilt_hits[s_k] += int(cnt)
        has_loc = len(rebuilt_hits) > 0
        for s_k, cnt in self._bearing_sensor_hits.items():
            if cnt <= 0:
                continue
            if (not has_loc) or (cnt >= 4 and float(self._bearing_sensor_weight.get(s_k, 0.0)) >= 2.20):
                rebuilt_hits[s_k] += int(cnt)
        self._sensor_hits = rebuilt_hits

        for s_key, ts_ns in other._sensor_last_ts_ns.items():
            prev_ts = self._sensor_last_ts_ns.get(s_key)
            if prev_ts is None or ts_ns > prev_ts:
                self._sensor_last_ts_ns[s_key] = ts_ns

        self.total_updates += int(other.total_updates)
        self._clutter_prior_sum += float(other._clutter_prior_sum)

        if other.first_ts_ns is not None:
            if self.first_ts_ns is None or other.first_ts_ns < self.first_ts_ns:
                self.first_ts_ns = other.first_ts_ns
        if other.last_ts_ns is not None:
            if self.last_ts_ns is None or other.last_ts_ns > self.last_ts_ns:
                self.last_ts_ns = other.last_ts_ns

        self.distinct_modalities |= other.distinct_modalities
        self.has_rf_or_cyber_obs = self.has_rf_or_cyber_obs or other.has_rf_or_cyber_obs
        self.has_utm_obs = self.has_utm_obs or other.has_utm_obs
        self.episode_has_utm = self.episode_has_utm or other.episode_has_utm
        self.has_explicit_unknown_class = self.has_explicit_unknown_class or other.has_explicit_unknown_class
        self.has_model_evidence = self.has_model_evidence or other.has_model_evidence
        self.has_protocol_evidence = self.has_protocol_evidence or other.has_protocol_evidence
        self.has_serial_evidence = self.has_serial_evidence or other.has_serial_evidence
        self.has_freq_evidence = self.has_freq_evidence or other.has_freq_evidence
        self.has_specific_uas_evidence = self.has_specific_uas_evidence or bool(
            getattr(other, "has_specific_uas_evidence", False)
        )

        self.has_untrusted_velocity_obs = self.has_untrusted_velocity_obs or other.has_untrusted_velocity_obs
        self.last_update_was_frozen_hold = self.last_update_was_frozen_hold and other.last_update_was_frozen_hold
        self.last_update_untrusted_velocity = (
            self.last_update_untrusted_velocity or other.last_update_untrusted_velocity
        )

        if self._friendly_priors is None and other._friendly_priors is not None:
            self._friendly_priors = other._friendly_priors

        if other.has_classifying_obs:
            self.has_classifying_obs = True
            self.class_log_probs += 0.5 * (
                other.class_log_probs - np.log(np.array([0.30, 0.35, 0.15, 0.20], dtype=np.float64))
            )
            self.class_log_probs -= float(np.max(self.class_log_probs))
        if other.has_identity_obs:
            self.has_identity_obs = True
            self.id_log_probs += 0.5 * (
                other.id_log_probs - np.log(np.array([0.50, 0.50], dtype=np.float64))
            )
            self.id_log_probs -= float(np.max(self.id_log_probs))

    def set_friendly_priors(self, friendly_priors: Optional[FriendlyUASPriors]) -> None:
        self._friendly_priors = _normalize_friendly_priors(friendly_priors)

    def posterior_probs(self) -> np.ndarray:
        probs = np.exp(self.class_log_probs - float(np.max(self.class_log_probs)))
        return probs / np.sum(probs)

    def compatibility_log_likelihood(self, meas: CanonicalMeasurement) -> float:
        """
        Evaluate soft attribute compatibility ln P(attr_meas | track_posterior) in [-3.5, 0.0]
        so ground transmitters/clutter do not steal updates from established airborne UAS tracks.
        """
        if not self.has_classifying_obs:
            return 0.0
        weighted = _extract_weighted_classes(meas.raw_classification, meas.metadata)
        if not weighted or all(lbl == "unknown" for lbl, _ in weighted):
            return 0.0

        tot_w = sum(max(w, 1e-3) for _, w in weighted)
        lik_mix = sum(max(w, 1e-3) * RAW_CLASS_LIKELIHOOD[lbl] for lbl, w in weighted) / tot_w

        c_norm = _normalize_confidence(meas.detection_confidence)
        conf = float(np.clip(c_norm if c_norm is not None else 0.75, 0.15, 0.99))
        tempered = (1.0 - conf) * 0.25 + conf * lik_mix

        probs = self.posterior_probs()
        compat_ratio = float(np.dot(probs, tempered)) / 0.25
        return float(np.clip(np.log(max(compat_ratio, 1e-3)), -3.5, 0.0))

    def update(self, meas: CanonicalMeasurement, assoc_weight: float = 1.0) -> None:
        """Incorporate rate-discounted, Stage-2-aligned classification, identity, and RF/cyber metadata."""
        if assoc_weight <= 0.05:
            return

        is_frozen = _is_frozen_hold_measurement(meas)
        trusts_vel = _measurement_trusts_reported_velocity(meas)
        self.last_update_was_frozen_hold = is_frozen
        self.last_update_untrusted_velocity = not trusts_vel
        if not trusts_vel:
            self.has_untrusted_velocity_obs = True

        sid_upper = (meas.canonical_sensor_id or meas.sensor_id or "").strip().upper()
        mod_upper = meas.modality.strip().upper()
        s_key = f"{meas.team.strip().upper()}:{sid_upper or mod_upper}"
        is_quarantined = bool(getattr(meas, "is_quarantined", False))
        mt_val = str(getattr(meas.meas_type, "value", meas.meas_type)).strip().lower()
        is_bearing_1d = mt_val == "bearing_1d"
        is_metadata_only = mt_val == "metadata_only"

        # Detect EGOI's auto-stamped SAPIENT 'Air Vehicle -> subClass: UAV Fixed Wing' wrapper
        raw_cls_text = (meas.raw_classification or "").strip()
        raw_cls_low = raw_cls_text.lower()
        is_egoi_auto_fw_subclass = bool(
            sid_upper == "EGOI"
            and "air vehicle" in raw_cls_low
            and "subclass" in raw_cls_low
            and "uav fixed wing" in raw_cls_low
        )
        p_c_raw = float(np.clip(getattr(meas, "clutter_prior", 0.30), 0.01, 0.99))
        p_c = max(p_c_raw, 0.24) if is_egoi_auto_fw_subclass else p_c_raw

        if is_quarantined:
            if is_frozen and self._quarantined_hits.get(s_key, 0) > 0:
                self._quarantined_last_ts_ns[s_key] = max(
                    self._quarantined_last_ts_ns.get(s_key, meas.timestamp_ns),
                    meas.timestamp_ns,
                )
                return
            prev_hits = self._quarantined_hits[s_key]
            prev_ts = self._quarantined_last_ts_ns.get(s_key)
            dt_same_s = (
                (meas.timestamp_ns - prev_ts) * 1e-9
                if (prev_ts is not None and meas.timestamp_ns >= prev_ts)
                else 2.0
            )
            self._quarantined_hits[s_key] = prev_hits + 1
            self._quarantined_last_ts_ns[s_key] = meas.timestamp_ns
            source_weight_mult = 0.45
        elif is_bearing_1d:
            prev_hits = self._bearing_sensor_hits[s_key]
            if is_frozen and prev_hits > 0:
                self._sensor_last_ts_ns[s_key] = max(
                    self._sensor_last_ts_ns.get(s_key, meas.timestamp_ns),
                    meas.timestamp_ns,
                )
                return
            prev_ts = self._sensor_last_ts_ns.get(s_key)
            dt_same_s = (
                (meas.timestamp_ns - prev_ts) * 1e-9
                if (prev_ts is not None and meas.timestamp_ns >= prev_ts)
                else 2.0
            )
            self._bearing_sensor_hits[s_key] = prev_hits + 1
            self._bearing_sensor_weight[s_key] += float(assoc_weight)
            self._sensor_last_ts_ns[s_key] = meas.timestamp_ns
            self.distinct_modalities.add(mod_upper.split("--")[0].strip() or "RADAR")

            if len(self._loc_sensor_hits) == 0:
                if self.first_ts_ns is None or meas.timestamp_ns < self.first_ts_ns:
                    self.first_ts_ns = meas.timestamp_ns
                if self.last_ts_ns is None or meas.timestamp_ns > self.last_ts_ns:
                    self.last_ts_ns = meas.timestamp_ns
                self.total_updates += 1
                self._clutter_prior_sum += p_c
                self._sensor_hits[s_key] = self._bearing_sensor_hits[s_key]
                source_weight_mult = 1.0
            else:
                is_sustained_brg = (
                    self._bearing_sensor_hits[s_key] >= 4
                    and float(self._bearing_sensor_weight[s_key]) >= 2.20
                )
                if is_sustained_brg:
                    self.total_updates += 1
                    self._clutter_prior_sum += p_c
                    self._sensor_hits[s_key] = (
                        self._loc_sensor_hits.get(s_key, 0) + self._bearing_sensor_hits[s_key]
                    )
                    source_weight_mult = 0.85
                else:
                    source_weight_mult = 0.45
        else:
            if self.first_ts_ns is None or meas.timestamp_ns < self.first_ts_ns:
                self.first_ts_ns = meas.timestamp_ns
            if self.last_ts_ns is None or meas.timestamp_ns > self.last_ts_ns:
                self.last_ts_ns = meas.timestamp_ns
            self.distinct_modalities.add(mod_upper.split("--")[0].strip() or "RADAR")

            prev_loc_hits = self._loc_sensor_hits.get(s_key, 0)
            if is_frozen and (
                prev_loc_hits > 0
                or bool(
                    isinstance(meas.metadata, dict)
                    and meas.metadata.get("skip_attribute_repeat_update")
                    and self.total_updates > 0
                )
            ):
                self._sensor_last_ts_ns[s_key] = max(
                    self._sensor_last_ts_ns.get(s_key, meas.timestamp_ns),
                    meas.timestamp_ns,
                )
                return

            prev_hits = prev_loc_hits
            prev_ts = self._sensor_last_ts_ns.get(s_key)
            dt_same_s = (
                (meas.timestamp_ns - prev_ts) * 1e-9
                if (prev_ts is not None and meas.timestamp_ns >= prev_ts)
                else 2.0
            )
            if not is_metadata_only:
                self._loc_sensor_hits[s_key] = prev_hits + 1
            self._sensor_last_ts_ns[s_key] = meas.timestamp_ns
            self.total_updates += 1
            self._clutter_prior_sum += p_c
            source_weight_mult = 0.65 if is_egoi_auto_fw_subclass else 1.0

            rebuilt_hits: Dict[str, int] = defaultdict(int)
            for s_k, cnt in self._loc_sensor_hits.items():
                if cnt > 0:
                    rebuilt_hits[s_k] += int(cnt)
            has_loc = len(rebuilt_hits) > 0
            for s_k, cnt in self._bearing_sensor_hits.items():
                if cnt <= 0:
                    continue
                if (not has_loc) or (cnt >= 4 and float(self._bearing_sensor_weight.get(s_k, 0.0)) >= 2.20):
                    rebuilt_hits[s_k] += int(cnt)
            self._sensor_hits = rebuilt_hits

        time_scale = min(1.0, max(dt_same_s, 0.20) / 0.80) if prev_hits >= 1 else 1.0
        rate_discount = time_scale / float(np.sqrt(1.0 + 0.30 * prev_hits))

        w_mod = _modality_weight(meas.modality, sid_upper)
        eff_w = float(assoc_weight) * w_mod * source_weight_mult
        eff_cls_w = eff_w * rate_discount

        c_norm = _normalize_confidence(meas.detection_confidence)
        det_conf = float(np.clip(c_norm if c_norm is not None else 0.85, 0.15, 0.99))

        # 1. Stage-2-aligned Bayesian taxonomic update (neutralizing EGOI's auto Fixed-Wing subClass bias)
        weighted_classes = _extract_weighted_classes(meas.raw_classification, meas.metadata)
        if is_egoi_auto_fw_subclass and weighted_classes:
            weighted_classes = [
                ("air vehicle" if lbl in {"uav fixed wing", "fixed_wing"} else lbl, w)
                for lbl, w in weighted_classes
            ]

        non_unk: List[Tuple[str, float]] = []
        has_transmitter_label = False
        if weighted_classes:
            non_unk = [(lbl, w) for lbl, w in weighted_classes if lbl != "unknown"]
            if non_unk:
                self.has_classifying_obs = True
                has_transmitter_label = any(
                    lbl in {"uav transmitter", "em transmitter", "home"} for lbl, _ in non_unk
                )
            else:
                self.has_explicit_unknown_class = True
            tot_w = sum(max(w, 1e-3) for _, w in weighted_classes)
            p_raw = sum(max(w, 1e-3) * RAW_CLASS_LIKELIHOOD[lbl] for lbl, w in weighted_classes) / tot_w
            p_obs = (1.0 - det_conf) * 0.25 + det_conf * p_raw
        else:
            p_obs = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)

        in_static_voxel = "static_clutter_cell" in getattr(meas, "preprocess_flags", ())
        is_high_clutter = in_static_voxel or p_c >= 0.65
        if is_high_clutter:
            alpha_c = float(np.clip((max(p_c, 0.85 if in_static_voxel else p_c) - 0.55) / 0.44, 0.15, 0.85))
            p_obs = (1.0 - alpha_c) * p_obs + alpha_c * np.array([0.04, 0.04, 0.02, 0.90])
        elif p_c < 0.15 and non_unk:
            p_obs = p_obs.copy()
            p_obs[3] *= max(p_c / 0.20, 0.15)
            p_obs /= np.sum(p_obs)

        if non_unk or is_high_clutter:
            self.class_log_probs += eff_cls_w * np.log(np.maximum(p_obs, 1e-6))
            self.class_log_probs -= float(np.max(self.class_log_probs))

        # 2. Gather metadata blob for structured & regex extraction (strip whitespace on values)
        parts = [raw_cls_text]
        for key in (
            "objectInfo", "trackInfo", "signal", "additionalInformation", "behaviour",
            "serialNumber", "serial_number", "Serial Number", "drone_id", "uas_id",
            "uavModel", "uav_model", "protocol", "frequencyBand", "frequency_band",
        ):
            val = meas.metadata.get(key)
            if val is not None:
                s_val = str(val).strip()
                if s_val:
                    parts.append(s_val)
        blob = " | ".join(p for p in parts if p)

        is_utm = (not is_quarantined) and (
            (sid_upper in {"VKYY", "QTVS"}) or (mod_upper.split("--")[0].strip() == "UTM")
        )
        if is_utm:
            self.has_utm_obs = True
            self.has_specific_uas_evidence = True
        if (
            not is_quarantined
            and not is_egoi_auto_fw_subclass
            and (not is_bearing_1d or self._bearing_sensor_hits.get(s_key, 0) >= 3)
        ):
            if any(
                lbl in {"uav fixed wing", "fixed_wing", "uav rotary wing", "uav transmitter", "em transmitter", "uav"}
                for lbl, _ in non_unk
            ):
                self.has_specific_uas_evidence = True

        is_rf_or_cyber = (
            any(k in mod_upper for k in ("RF", "CYBER", "UTM"))
            or sid_upper in {"CEQX", "STUG", "VKYY", "QTVS", "ILYS", "MMJJ", "ORFH", "SMFS", "IKJX", "OEPS", "GTYT"}
            or ("signal" in meas.metadata and str(meas.metadata["signal"]).strip() != "")
        )
        if is_rf_or_cyber and (not is_quarantined) and (
            not is_bearing_1d or self._bearing_sensor_hits.get(s_key, 0) >= 2
        ):
            self.has_rf_or_cyber_obs = True

        # 3. Table C.4 metadata extraction (with OOV platform & ground-transmitter protection)
        matched_canon_model: Optional[str] = None
        for pat, canon in MODEL_PATTERNS:
            if pat.search(blob):
                self.model_votes[canon] += eff_w
                self.has_model_evidence = True
                matched_canon_model = canon
                break

        oov_fixed = False
        oov_rotary = False
        if matched_canon_model is None:
            if OOV_FIXED_WING_MODEL_RE.search(blob):
                oov_fixed = True
                self.has_model_evidence = True
            elif OOV_ROTARY_MODEL_RE.search(blob):
                oov_rotary = True
                self.has_model_evidence = True
            elif EXPLICIT_MODEL_KEY_RE.search(blob):
                self.has_model_evidence = True

        only_generic_air = all(lbl in {"uav", "air vehicle"} for lbl, _ in non_unk)
        cur_probs = self.posterior_probs()
        track_is_transmitter = bool(has_transmitter_label or cur_probs[2] >= 0.45)
        if not track_is_transmitter and (not non_unk or only_generic_air):
            if matched_canon_model is not None or oov_rotary:
                self.has_classifying_obs = True
                self.class_log_probs += 0.45 * rate_discount * float(assoc_weight) * source_weight_mult * np.log(
                    np.array([0.06, 0.86, 0.05, 0.03])
                )
            elif oov_fixed:
                self.has_classifying_obs = True
                self.class_log_probs += 0.45 * rate_discount * float(assoc_weight) * source_weight_mult * np.log(
                    np.array([0.86, 0.06, 0.05, 0.03])
                )
            self.class_log_probs -= float(np.max(self.class_log_probs))

        sig_text = str(meas.metadata.get("signal", "")).strip()
        matched_protocol: Optional[str] = None
        for pat, canon in PROTOCOL_PATTERNS:
            if pat.search(blob):
                self.protocol_votes[canon] += eff_w
                self.has_protocol_evidence = True
                matched_protocol = canon
                break
        else:
            if is_rf_or_cyber and re.search(r"\bvideo\b", sig_text, re.I):
                self.protocol_votes["Video"] += eff_w
                self.has_protocol_evidence = True
                matched_protocol = "Video"
            elif re.search(r"\bprotocol\s*['\"]?\s*[:=]\s*['\"]?[A-Za-z0-9_\-]+", blob, re.I):
                self.has_protocol_evidence = True

        observed_serials: Set[str] = set()

        def _record_observed_serial(raw_sn: Any) -> None:
            sn_norm = normalize_friendly_serial(raw_sn)
            if sn_norm is None:
                return
            self.has_serial_evidence = True
            observed_serials.add(sn_norm)
            for enum_sn in SERIAL_NUMBER_ENUM:
                if enum_sn not in ("Unknown", "Not Applicable"):
                    enum_upper = enum_sn.strip().upper()
                    if sn_norm == enum_upper or (
                        len(sn_norm) >= 12
                        and len(enum_upper) >= 12
                        and (sn_norm.endswith(enum_upper) or enum_upper.endswith(sn_norm))
                    ):
                        self.serial_votes[enum_sn] += eff_w

        for raw_mk, raw_mv in meas.metadata.items():
            if raw_mv is None:
                continue
            mk_clean = str(raw_mk).strip().lower()
            if mk_clean in {
                "serialnumber",
                "serial_number",
                "serial number",
                "serial",
                "sn",
                "drone_id",
                "droneid",
                "uas_id",
                "uasid",
            }:
                _record_observed_serial(raw_mv)

        blob_lower = blob.lower()
        for sn in SERIAL_NUMBER_ENUM:
            sn_clean = sn.strip()
            if sn_clean not in ("Unknown", "Not Applicable") and sn_clean.lower() in blob_lower:
                if sn_clean.upper() not in observed_serials:
                    self.serial_votes[sn] += eff_w
                self.has_serial_evidence = True
                observed_serials.add(sn_clean.upper())

        for m_sn in _EXPLICIT_SERIAL_KEY_RE.finditer(blob):
            _record_observed_serial(m_sn.group(1))

        if self._friendly_priors is not None and blob:
            for blue_sn in self._friendly_priors.serials:
                blue_clean = normalize_friendly_serial(blue_sn)
                if blue_clean and re.search(rf"(?<![A-Za-z0-9]){re.escape(blue_clean)}(?![A-Za-z0-9])", blob, re.I):
                    observed_serials.add(blue_clean)
                    self.has_serial_evidence = True

        band, freq_ev, observed_mhz = _extract_freq_details(blob, signal_meta=meas.metadata.get("signal"))
        if freq_ev:
            self.has_freq_evidence = True
        if band is not None:
            self.freq_votes[band] += eff_w

        if not is_quarantined and (
            matched_canon_model is not None
            or oov_fixed
            or oov_rotary
            or matched_protocol is not None
            or bool(observed_serials)
        ):
            self.has_specific_uas_evidence = True

        # 4. NATO 1241 Identity cues
        explicit_friendly = bool(FRIENDLY_ID_RE.search(blob))
        explicit_hostile = bool(HOSTILE_ID_RE.search(blob))

        if is_utm:
            self.has_identity_obs = True
            self.id_log_probs += max(float(assoc_weight), 0.75) * np.log(np.array([0.08, 0.92]))
        if explicit_friendly:
            self.has_identity_obs = True
            self.id_log_probs += eff_w * np.log(np.array([0.08, 0.92]))
        elif explicit_hostile:
            self.has_identity_obs = True
            self.id_log_probs += eff_w * np.log(np.array([0.92, 0.08]))

        if self._friendly_priors is not None and not explicit_hostile:
            self._apply_friendly_priors_update(
                blob=blob,
                eff_w=eff_w,
                assoc_weight=float(assoc_weight) * source_weight_mult,
                observed_serials=observed_serials,
                matched_canon_model=matched_canon_model,
                matched_protocol=matched_protocol,
                matched_band=band,
                observed_mhz=observed_mhz,
            )
        elif not is_utm and not explicit_friendly and self._friendly_priors is None:
            if (
                is_rf_or_cyber
                and not self.has_utm_obs
                and (
                    matched_canon_model in {"FPV", "FPV Chimera"}
                    or matched_protocol in {"DIY Crossfire", "Video", "Digital video link type 2"}
                )
            ):
                self.has_identity_obs = True
                self.id_log_probs += 0.65 * rate_discount * float(assoc_weight) * source_weight_mult * np.log(
                    np.array([0.84, 0.16])
                )

        track_span_s = (
            ((self.last_ts_ns - self.first_ts_ns) * 1e-9)
            if (self.first_ts_ns is not None and self.last_ts_ns is not None)
            else 0.0
        )
        if (
            self.episode_has_utm
            and not self.has_utm_obs
            and self._friendly_priors is None
            and not explicit_friendly
            and self.total_updates >= 6
            and track_span_s >= 4.0
        ):
            self.has_identity_obs = True
            self.id_log_probs += 0.20 * rate_discount * np.log(np.array([0.82, 0.18]))

        self.id_log_probs -= float(np.max(self.id_log_probs))

    def _apply_friendly_priors_update(
        self,
        *,
        blob: str,
        eff_w: float,
        assoc_weight: float,
        observed_serials: Set[str],
        matched_canon_model: Optional[str],
        matched_protocol: Optional[str],
        matched_band: Optional[str],
        observed_mhz: Sequence[float],
    ) -> None:
        fp = self._friendly_priors
        if fp is None:
            return

        serial_match = any(_serial_matches_friendly(s, fp.serials) for s in observed_serials)
        model_match = bool(
            (matched_canon_model is not None and matched_canon_model in fp.canonical_models)
            or any(pat.search(blob) for pat in fp.raw_model_patterns)
        )
        if model_match and not self.has_model_evidence:
            self.has_model_evidence = True

        exact_freq_match = False
        for fm in observed_mhz:
            if any(abs(fm - pt) <= 5.0 for pt in fp.freq_points_mhz):
                exact_freq_match = True
                break
            if any((lo - 1.0) <= fm <= (hi + 1.0) for lo, hi in fp.freq_ranges_mhz):
                exact_freq_match = True
                break

        band_match = bool(matched_band is not None and matched_band in fp.freq_bands)
        proto_match = bool(matched_protocol is not None and matched_protocol in fp.protocols)

        if serial_match:
            # Unique airframe identifier match in FriendDroneList
            self.has_identity_obs = True
            self.id_log_probs += max(eff_w, assoc_weight) * np.log(np.array([0.04, 0.96]))
            return

        if model_match and (exact_freq_match or band_match or proto_match):
            self.has_identity_obs = True
            self.id_log_probs += max(eff_w, 0.85 * assoc_weight) * np.log(np.array([0.12, 0.88]))
            return

        if model_match:
            self.has_identity_obs = True
            self.id_log_probs += max(eff_w, 0.80 * assoc_weight) * np.log(np.array([0.22, 0.78]))
            return

        # Guard frequency-only Friendly priors against tracks already voted as a non-Blue model
        has_conflicting_model = bool(
            self.model_votes
            and fp.canonical_models
            and set(self.model_votes.keys()).isdisjoint(fp.canonical_models)
        )
        if has_conflicting_model:
            return

        if exact_freq_match:
            self.has_identity_obs = True
            self.id_log_probs += 0.75 * eff_w * np.log(np.array([0.25, 0.75]))
        elif band_match:
            self.has_identity_obs = True
            if matched_band not in _BROAD_ISM_BANDS:
                self.id_log_probs += 0.70 * eff_w * np.log(np.array([0.28, 0.72]))
            else:
                self.id_log_probs += 0.50 * eff_w * np.log(np.array([0.38, 0.62]))

    def apply_kinematic_hint(
        self,
        speed_horiz: float,
        alt_agl_proxy: float,
        mode_probs: np.ndarray,
        dt_s: float = 1.0,
        *,
        trust_reported_velocity: Optional[bool] = None,
        is_frozen_hold: Optional[bool] = None,
    ) -> None:
        """
        Time-normalized kinematic likelihood update for cruise, agile/hover, and stationary radar ghosts.
        Suppresses STAT hover-clutter demotion when reported velocity is untrusted (e.g. VKYY 0.0 m/s)
        or during frozen-hold repeat bursts (e.g. UXYJ held frames).
        """
        eff_frozen = self.last_update_was_frozen_hold if is_frozen_hold is None else bool(is_frozen_hold)
        if trust_reported_velocity is None:
            eff_trust_vel = not (self.has_untrusted_velocity_obs or self.last_update_untrusted_velocity)
        else:
            eff_trust_vel = bool(trust_reported_velocity) and not self.has_untrusted_velocity_obs

        suppress_stat_demotion = (not eff_trust_vel) or eff_frozen

        w_dt = 0.12 * float(np.clip(dt_s, 0.05, 2.0))
        if speed_horiz > 14.0 and mode_probs[0] > 0.45 and not eff_frozen:
            self.class_log_probs += w_dt * np.log(np.array([0.70, 0.22, 0.02, 0.06]))
        elif (
            1.2 <= speed_horiz <= 11.0
            and alt_agl_proxy > 8.0
            and (mode_probs[1] + mode_probs[2]) > 0.55
            and not eff_frozen
        ):
            self.class_log_probs += 0.6 * w_dt * np.log(np.array([0.12, 0.72, 0.06, 0.10]))
        elif (
            not suppress_stat_demotion
            and speed_horiz < 0.9
            and mode_probs[2] > 0.55
            and not self.has_rf_or_cyber_obs
            and not self.has_classifying_obs
        ):
            self.class_log_probs += 1.5 * w_dt * np.log(np.array([0.04, 0.06, 0.05, 0.85]))
        self.class_log_probs -= float(np.max(self.class_log_probs))

    def snapshot(self, class_conf_threshold: float = 0.40, id_conf_threshold: float = 0.65) -> TrackAttributesSnapshot:
        """
        Produce standardized dropdown values and multi-sensor-corroborated s_UAS confidence:
          - Full 2D/3D multi-sensor (>=2 range/pos sensors with classifying/RF cues), cooperative UTM,
            dual-bearing baselines, or RF-ID-verified tracks scale up to 0.99.
          - Partial corroboration (1 radar + 1 unverified BEARING_1D cone or unlabelled 2-radar track)
            caps at <= 0.89 so 1D ray crossings cannot flood the 0.95 threshold bin.
          - Single-sensor tracks cap at <= 0.86 with explicit UAS/RF evidence, or <= 0.72 when unlabelled.
        """
        probs = self.posterior_probs()
        raw_clutter_p = float(probs[3])

        if self.total_updates > 0:
            n_loc = len(self._loc_sensor_hits)
            n_strong_brg = sum(
                1
                for k, cnt in self._bearing_sensor_hits.items()
                if k not in self._loc_sensor_hits
                and cnt >= 4
                and float(self._bearing_sensor_weight.get(k, 0.0)) >= 2.20
            )
            n_triang_brg = sum(1 for cnt in self._bearing_sensor_hits.values() if cnt >= 2)
            if n_loc == 0 and len(self._bearing_sensor_hits) == 0 and len(self._sensor_hits) > 0:
                n_loc = len(self._sensor_hits)

            has_auth_rf_id = bool(
                self.has_utm_obs
                or self.has_serial_evidence
                or bool(self.serial_votes)
                or bool(self.protocol_votes)
                or bool(self.model_votes)
            )
            has_uas_ev = bool(
                self.has_specific_uas_evidence
                or self.has_rf_or_cyber_obs
                or has_auth_rf_id
            )

            # Prevent apply_kinematic_hint alone from collapsing P(Clutter) -> 0 on unlabelled radar tracks
            eff_raw_clutter_p = (
                raw_clutter_p
                if has_uas_ev
                else max(raw_clutter_p, min(0.20, 0.65 * self.mean_clutter_prior))
            )
            bayesian_s_uas = float(np.clip(1.0 - eff_raw_clutter_p, 0.0, 1.0))

            span_s = (
                max((self.last_ts_ns - self.first_ts_ns) * 1e-9, 0.0)
                if (self.first_ts_ns is not None and self.last_ts_ns is not None)
                else 0.0
            )
            persistence = 1.0 - float(np.exp(-(self.total_updates / 8.0) - (span_s / 6.0)))

            full_multi_corrob = bool(
                self.has_utm_obs
                or (n_loc >= 2 and (self.has_classifying_obs or has_uas_ev))
                or (n_loc >= 1 and n_strong_brg >= 2)
                or (n_loc >= 1 and n_strong_brg >= 1 and has_auth_rf_id)
                or (n_loc == 0 and n_triang_brg >= 2 and has_uas_ev)
            )
            partial_corrob = bool(
                not full_multi_corrob
                and (
                    n_loc >= 2
                    or (n_loc == 1 and n_strong_brg >= 1)
                    or (n_loc == 0 and n_triang_brg >= 2)
                )
            )

            if full_multi_corrob:
                n_eff_sens = max(
                    n_loc + n_strong_brg,
                    n_triang_brg if n_loc == 0 else n_loc,
                    1 if self.has_utm_obs else 2,
                )
                corrob_bonus = min(0.14 * max(n_eff_sens - 1, 0) + (0.15 if self.has_utm_obs else 0.0), 0.28)
                quality_factor = float(np.clip(0.38 + 0.62 * persistence + corrob_bonus, 0.20, 1.0))
                cap_s_uas = 0.99
            elif partial_corrob:
                quality_factor = float(np.clip(0.32 + 0.57 * persistence, 0.18, 0.89))
                cap_s_uas = 0.89
            elif has_uas_ev:
                quality_factor = float(np.clip(0.28 + 0.58 * persistence, 0.15, 0.86))
                cap_s_uas = 0.86
            else:
                quality_factor = float(np.clip(0.22 + 0.50 * persistence, 0.12, 0.72))
                cap_s_uas = 0.72

            eff_s_uas = float(np.clip(bayesian_s_uas * quality_factor, 0.01, cap_s_uas))
            clutter_p = float(np.clip(1.0 - eff_s_uas, 0.01, 0.99))
        else:
            eff_s_uas = float(np.clip(1.0 - raw_clutter_p, 0.0, 1.0))
            clutter_p = raw_clutter_p

        s_uas = round(eff_s_uas, 4)

        uas_probs = probs[:3]
        best_idx = int(np.argmax(uas_probs))
        true_best_conf = float(uas_probs[best_idx])
        p_cls_star = round(true_best_conf, 4)

        if not self.has_classifying_obs:
            cls_str = "Unknown" if self.has_explicit_unknown_class else "Not Applicable"
        elif true_best_conf < class_conf_threshold:
            cls_str = "Unknown"
        else:
            cls_str = HYPOTHESES[best_idx]

        if not self.has_identity_obs:
            id_str = "Unknown" if self.has_rf_or_cyber_obs else "Not Applicable"
        else:
            ip = np.exp(self.id_log_probs - float(np.max(self.id_log_probs)))
            ip /= np.sum(ip)
            if float(np.max(ip)) < id_conf_threshold:
                id_str = "Unknown"
            else:
                id_str = "Hostile" if ip[0] >= ip[1] else "Friendly"

        def pick_vote(votes: Dict[str, float], has_field_ev: bool) -> str:
            if votes:
                return max(votes.items(), key=lambda kv: kv[1])[0]
            return "Unknown" if (has_field_ev or self.has_rf_or_cyber_obs) else "Not Applicable"

        return TrackAttributesSnapshot(
            classification=cls_str,
            classification_confidence=p_cls_star,
            identity=id_str,
            uav_model=pick_vote(self.model_votes, self.has_model_evidence),
            protocol=pick_vote(self.protocol_votes, self.has_protocol_evidence),
            serial_number=pick_vote(self.serial_votes, self.has_serial_evidence),
            signal_frequency_band=pick_vote(self.freq_votes, self.has_freq_evidence),
            clutter_prob=clutter_p,
            uas_confidence=s_uas,
            winning_class_prob=p_cls_star,
        )