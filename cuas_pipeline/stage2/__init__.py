"""Stage 2: Physical sanity filtering, domain gating, MSL-to-WGS84 harmonization, clutter scoring, and Pass C pruning."""

from .preprocess import (
    PreprocessConfig,
    PreprocessReport,
    apply_domain_gate,
    deduplicate_exact_measurements,
    normalize_friend_drone_rows,
    normalize_friendly_serial,
    preprocess_measurements,
    prune_low_utility_outliers,
    rescue_mirror_swap_by_file,
    resolve_measurement_alt_m,
    sanitize_and_harmonize,
    score_and_mask_clutter,
    tag_frozen_holds,
    trust_reported_velocity,
)

__all__ = [
    "PreprocessConfig",
    "PreprocessReport",
    "apply_domain_gate",
    "deduplicate_exact_measurements",
    "normalize_friend_drone_rows",
    "normalize_friendly_serial",
    "preprocess_measurements",
    "prune_low_utility_outliers",
    "rescue_mirror_swap_by_file",
    "resolve_measurement_alt_m",
    "sanitize_and_harmonize",
    "score_and_mask_clutter",
    "tag_frozen_holds",
    "trust_reported_velocity",
]