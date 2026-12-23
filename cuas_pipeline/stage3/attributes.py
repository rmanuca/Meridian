from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
import json
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from stage1.models import CanonicalMeasurement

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
    (re.compile(r"\buav\s+fixed\s+wing\b"), "uav fixed wing"),
    (re.compile(r"\buav\s+rotary\s+wing\b"), "uav rotary wing"),
    (re.compile(r"\buav\s+transmitter\b"), "uav transmitter"),
    (re.compile(r"\bem\s+transmitter\b"), "em transmitter"),
    (re.compile(r"\bfixed\s+object\b"), "fixed object"),
    (re.compile(r"\bland\s+vehicle\b"), "land vehicle"),
    (re.compile(r"\bsea\s+vessel\b"), "sea vessel"),
    (re.compile(r"\bair\s+vehicle\b"), "air vehicle"),
    (re.compile(r"\bfixed\s+wing\b"), "fixed_wing"),
    (re.compile(r"\buav\b"), "uav"),
    (re.compile(r"\bbird\b"), "bird"),
    (re.compile(r"\banimal\b"), "animal"),
    (re.compile(r"\bhome\b"), "home"),
    (re.compile(r"\bother\b"), "other"),
    (re.compile(r"\bunknown\b"), "unknown"),
]

# Modality reliability multipliers for classification log-odds updates
MODALITY_CLASS_WEIGHT: Dict[str, float] = {
    "PASSIVE-RF": 0.95,
    "CYBER": 1.35,
    "CAMERA": 1.25,
    "EO/IR": 1.25,
    "UTM": 1.30,
    "RADAR": 0.55,
    "ACOUSTIC": 0.65,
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
OOV_FIXED_WING_MODEL_RE = re.compile(r"\b(?:heidrun|vector)\b", re.I)
OOV_ROTARY_MODEL_RE = re.compile(r"\bskyranger\b", re.I)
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


def _normalize_confidence(raw_conf: Any) -> Optional[float]:
    if raw_conf is None:
        return None
    try:
        val = float(raw_conf)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val) or val < 0.0:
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
    if sid in {"WCFX", "NJQL", "FGIX"}:
        return MODALITY_CLASS_WEIGHT["CAMERA"]
    if sid in {"ILYS", "MMJJ", "ORFH", "SMFS", "IKJX", "OEPS", "GTYT"}:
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
    return 0.6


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
    if val >= 1e8:          # Hz (e.g., 2440000000 or 2.44e9)
        return val * 1e-6
    if 1e5 <= val < 1e8:    # kHz
        return val * 1e-3
    if 100.0 <= val <= 10_000.0:  # MHz
        return val
    if 0.8 <= val <= 10.0:  # GHz
        return val * 1000.0
    return None


def _extract_freq_band_with_evidence(text: str, signal_meta: Any = None) -> Tuple[Optional[str], bool]:
    """
    Extract canonical Table C.4 frequency band and whether ANY explicit RF frequency
    evidence (including out-of-vocabulary bands like 433 MHz) was observed.
    Never matches bare meter distances ('2450 m').
    """
    has_freq_evidence = False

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
                                    band = _freq_mhz_to_band(f_mhz, bw_mhz=bw_mhz)
                                    if band is not None:
                                        return band, True
                            except (TypeError, ValueError):
                                pass

    if not text:
        return None, has_freq_evidence

    for _, _, label in FREQ_BAND_RANGES:
        if re.search(rf"(?<![0-9.]){re.escape(label)}(?![0-9.])", text):
            return label, True

    for m in re.finditer(r"(?<![A-Za-z0-9_])(\d{2,4}(?:\.\d+)?)\s*mhz\b", text, re.I):
        f_mhz = float(m.group(1))
        has_freq_evidence = True
        band = _freq_mhz_to_band(f_mhz)
        if band is not None:
            return band, True

    for m in re.finditer(r"(?<![A-Za-z0-9_])(\d{1,2}(?:\.\d{1,6})?)\s*ghz\b", text, re.I):
        f_mhz = float(m.group(1)) * 1000.0
        has_freq_evidence = True
        band = _freq_mhz_to_band(f_mhz)
        if band is not None:
            return band, True

    for m in re.finditer(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*hz\b", text, re.I):
        f_mhz = _numeric_to_mhz(float(m.group(1)))
        if f_mhz is not None:
            has_freq_evidence = True
            band = _freq_mhz_to_band(f_mhz)
            if band is not None:
                return band, True

    for m in re.finditer(
        r"(?:center_?frequency|carrier_?frequency|frequency|freq)\s*['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\b",
        text,
        re.I,
    ):
        f_mhz = _numeric_to_mhz(float(m.group(1)))
        if f_mhz is not None:
            has_freq_evidence = True
            band = _freq_mhz_to_band(f_mhz)
            if band is not None:
                return band, True

    return None, has_freq_evidence


def _extract_freq_band(text: str) -> Optional[str]:
    """Backward-compatible wrapper returning matched canonical frequency band or None."""
    band, _ = _extract_freq_band_with_evidence(text, signal_meta=None)
    return band


class AttributeFusionState:
    """Recursive Bayesian classifier, NATO 1241 identity tracker, and Table C.4 metadata store."""

    def __init__(self) -> None:
        self.class_log_probs = np.log(np.array([0.30, 0.35, 0.15, 0.20], dtype=np.float64))
        self.has_classifying_obs = False

        self.id_log_probs = np.log(np.array([0.50, 0.50], dtype=np.float64))
        self.has_identity_obs = False

        self.model_votes: Dict[str, float] = defaultdict(float)
        self.protocol_votes: Dict[str, float] = defaultdict(float)
        self.serial_votes: Dict[str, float] = defaultdict(float)
        self.freq_votes: Dict[str, float] = defaultdict(float)

        self.has_rf_or_cyber_obs = False
        self.has_model_evidence = False
        self.has_protocol_evidence = False
        self.has_serial_evidence = False
        self.has_freq_evidence = False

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
        conf = float(np.clip(c_norm if c_norm is not None else 0.65, 0.15, 0.95))
        tempered = (1.0 - conf) * 0.25 + conf * lik_mix

        probs = self.posterior_probs()
        compat_ratio = float(np.dot(probs, tempered)) / 0.25
        return float(np.clip(np.log(max(compat_ratio, 1e-3)), -3.5, 0.0))

    def update(self, meas: CanonicalMeasurement, assoc_weight: float = 1.0) -> None:
        """Incorporate classification, identity, and RF/cyber metadata from an associated detection."""
        if assoc_weight <= 0.05:
            return

        mod_w = _modality_weight(meas.modality, meas.canonical_sensor_id) * assoc_weight
        c_norm = _normalize_confidence(meas.detection_confidence)
        conf = float(np.clip(c_norm if c_norm is not None else 0.70, 0.15, 0.99))

        # 1. Classification update via confidence-weighted mixture across parsed SAPIENT labels
        weighted_classes = _extract_weighted_classes(meas.raw_classification, meas.metadata)
        if weighted_classes:
            non_unk = [(lbl, w) for lbl, w in weighted_classes if lbl != "unknown"]
            if non_unk:
                self.has_classifying_obs = True
            tot_w = sum(max(w, 1e-3) for _, w in weighted_classes)
            lik_vec = sum(max(w, 1e-3) * RAW_CLASS_LIKELIHOOD[lbl] for lbl, w in weighted_classes) / tot_w
            tempered = (1.0 - conf) * 0.25 + conf * lik_vec
            self.class_log_probs += mod_w * np.log(np.maximum(tempered, 1e-6))

        self.class_log_probs -= float(np.max(self.class_log_probs))

        # 2. Gather metadata blob for structured & regex extraction
        parts = [meas.raw_classification or ""]
        for key in ("objectInfo", "trackInfo", "signal", "additionalInformation", "behaviour"):
            val = meas.metadata.get(key)
            if val is not None:
                parts.append(str(val))
        blob = " | ".join(p for p in parts if p)

        mod_upper = meas.modality.upper()
        sid_upper = meas.canonical_sensor_id.upper()
        is_utm = (sid_upper in {"VKYY", "QTVS"}) or (mod_upper.split("--")[0].strip() == "UTM")
        is_rf_or_cyber = (
            any(k in mod_upper for k in ("RF", "CYBER", "UTM"))
            or sid_upper in {"CEQX", "STUG", "VKYY", "QTVS", "ILYS", "MMJJ", "ORFH", "SMFS", "IKJX", "OEPS", "GTYT"}
            or ("signal" in meas.metadata and str(meas.metadata["signal"]).strip() != "")
        )
        if is_rf_or_cyber:
            self.has_rf_or_cyber_obs = True

        # 3. NATO 1241 Identity cues (conservative: explicit affiliation or cooperative UTM)
        if is_utm:
            self.has_identity_obs = True
            self.id_log_probs += assoc_weight * np.log(np.array([0.15, 0.85]))
        if FRIENDLY_ID_RE.search(blob):
            self.has_identity_obs = True
            self.id_log_probs += mod_w * np.log(np.array([0.10, 0.90]))
        elif HOSTILE_ID_RE.search(blob):
            self.has_identity_obs = True
            self.id_log_probs += mod_w * np.log(np.array([0.90, 0.10]))
        self.id_log_probs -= float(np.max(self.id_log_probs))

        # 4. Table C.4 metadata extraction (with OOV platform tracking)
        matched_model = False
        for pat, canon in MODEL_PATTERNS:
            if pat.search(blob):
                self.model_votes[canon] += mod_w
                self.has_model_evidence = True
                self.has_classifying_obs = True
                self.class_log_probs += 0.6 * assoc_weight * np.log(np.array([0.05, 0.90, 0.03, 0.02]))
                matched_model = True
                break

        if not matched_model:
            if OOV_FIXED_WING_MODEL_RE.search(blob):
                self.has_model_evidence = True
                self.has_classifying_obs = True
                self.class_log_probs += 0.5 * assoc_weight * np.log(np.array([0.88, 0.07, 0.02, 0.03]))
            elif OOV_ROTARY_MODEL_RE.search(blob):
                self.has_model_evidence = True
                self.has_classifying_obs = True
                self.class_log_probs += 0.5 * assoc_weight * np.log(np.array([0.07, 0.88, 0.02, 0.03]))
            elif EXPLICIT_MODEL_KEY_RE.search(blob):
                self.has_model_evidence = True

        self.class_log_probs -= float(np.max(self.class_log_probs))

        sig_text = str(meas.metadata.get("signal", ""))
        for pat, canon in PROTOCOL_PATTERNS:
            if pat.search(blob):
                self.protocol_votes[canon] += mod_w
                self.has_protocol_evidence = True
                break
        else:
            if is_rf_or_cyber and re.search(r"\bvideo\b", sig_text, re.I):
                self.protocol_votes["Video"] += mod_w
                self.has_protocol_evidence = True
            elif re.search(r"\bprotocol\s*['\"]?\s*[:=]\s*['\"]?[A-Za-z0-9_\-]+", blob, re.I):
                self.has_protocol_evidence = True

        for sn in SERIAL_NUMBER_ENUM:
            if sn not in ("Unknown", "Not Applicable") and sn in blob:
                self.serial_votes[sn] += mod_w
                self.has_serial_evidence = True
                break
        else:
            if re.search(r"\b(?:serial|serial_?number|sn)\s*['\"]?\s*[:=]\s*['\"]?[A-Za-z0-9\-]{5,}", blob, re.I):
                self.has_serial_evidence = True

        band, freq_ev = _extract_freq_band_with_evidence(blob, signal_meta=meas.metadata.get("signal"))
        if freq_ev:
            self.has_freq_evidence = True
        if band is not None:
            self.freq_votes[band] += mod_w

    def apply_kinematic_hint(
        self,
        speed_horiz: float,
        alt_agl_proxy: float,
        mode_probs: np.ndarray,
        dt_s: float = 1.0,
    ) -> None:
        """
        Time-normalized soft kinematic likelihood nudge (scaled by dt_s so 20 Hz radars
        do not accumulate 20x the drift per second of 1 Hz sensors).
        """
        w_dt = 0.05 * float(np.clip(dt_s, 0.05, 2.0))
        if speed_horiz > 14.0 and mode_probs[0] > 0.5:
            self.class_log_probs += w_dt * np.log(np.array([0.65, 0.25, 0.02, 0.08]))
        elif speed_horiz < 2.0 and alt_agl_proxy > 8.0 and mode_probs[2] > 0.5:
            self.class_log_probs += w_dt * np.log(np.array([0.05, 0.75, 0.10, 0.10]))
        self.class_log_probs -= float(np.max(self.class_log_probs))

    def snapshot(self, class_conf_threshold: float = 0.40, id_conf_threshold: float = 0.65) -> TrackAttributesSnapshot:
        """Produce standardized dropdown values and calibrated posterior confidence for export."""
        probs = self.posterior_probs()
        clutter_p = float(probs[3])

        uas_probs = probs[:3]
        best_idx = int(np.argmax(uas_probs))
        # Use true posterior P(best_UAS_class | Z) = uas_norm[best_idx] * (1 - P(Clutter))
        true_best_conf = float(uas_probs[best_idx])

        if not self.has_classifying_obs:
            cls_str = "Not Applicable"
            cls_conf = 0.0
        elif true_best_conf < class_conf_threshold:
            cls_str = "Unknown"
            cls_conf = round(true_best_conf, 4)
        else:
            cls_str = HYPOTHESES[best_idx]
            cls_conf = round(true_best_conf, 4)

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
            classification_confidence=cls_conf,
            identity=id_str,
            uav_model=pick_vote(self.model_votes, self.has_model_evidence),
            protocol=pick_vote(self.protocol_votes, self.has_protocol_evidence),
            serial_number=pick_vote(self.serial_votes, self.has_serial_evidence),
            signal_frequency_band=pick_vote(self.freq_votes, self.has_freq_evidence),
            clutter_prob=clutter_p,
        )
