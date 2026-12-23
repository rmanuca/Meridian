from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

# WGS 84 ellipsoid parameters
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_EP2 = (WGS84_A ** 2 - WGS84_B ** 2) / (WGS84_B ** 2)


def wrap_angle_rad(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap radians strictly to (-pi, pi]."""
    arr = np.asarray(angle, dtype=np.float64)
    wrapped = (arr + np.pi) % (2.0 * np.pi) - np.pi
    wrapped = np.where(wrapped <= -np.pi, wrapped + 2.0 * np.pi, wrapped)
    wrapped = np.where(wrapped == 0.0, 0.0, wrapped)
    if np.isscalar(angle):
        return float(wrapped)
    return wrapped


def ecef_to_neu_matrix(lat_rad: float, lon_rad: float) -> np.ndarray:
    """
    Orthonormal rotation matrix R_ECEF->NEU at reference (lat_rad, lon_rad).
    Rows correspond to North, East, Up unit vectors in ECEF.
    """
    s_lat, c_lat = np.sin(lat_rad), np.cos(lat_rad)
    s_lon, c_lon = np.sin(lon_rad), np.cos(lon_rad)
    return np.array(
        [
            [-s_lat * c_lon, -s_lat * s_lon, c_lat],
            [-s_lon,          c_lon,         0.0],
            [c_lat * c_lon,   c_lat * s_lon, s_lat],
        ],
        dtype=np.float64,
    )


def lla_to_ecef(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    alt_m: np.ndarray | float,
) -> np.ndarray:
    """Convert WGS 84 (lat_deg, lon_deg, alt_m above ellipsoid) to ECEF [..., 3] in meters."""
    lat_arr, lon_arr, alt_arr = np.broadcast_arrays(
        np.asarray(lat_deg, dtype=np.float64),
        np.asarray(lon_deg, dtype=np.float64),
        np.asarray(alt_m, dtype=np.float64),
    )
    lat = np.deg2rad(lat_arr)
    lon = np.deg2rad(lon_arr)
    s_lat, c_lat = np.sin(lat), np.cos(lat)
    s_lon, c_lon = np.sin(lon), np.cos(lon)

    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * s_lat * s_lat)
    x = (N + alt_arr) * c_lat * c_lon
    y = (N + alt_arr) * c_lat * s_lon
    z = (N * (1.0 - WGS84_E2) + alt_arr) * s_lat
    return np.stack([x, y, z], axis=-1)


def ecef_to_lla(ecef: np.ndarray) -> np.ndarray:
    """
    Convert ECEF [..., 3] meters to WGS 84 [lat_deg, lon_deg, alt_m]
    via singularity-free Bowring parametric-latitude iteration.
    """
    ecef_arr = np.asarray(ecef, dtype=np.float64)
    x = ecef_arr[..., 0]
    y = ecef_arr[..., 1]
    z = ecef_arr[..., 2]

    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    beta = np.arctan2(z, (1.0 - WGS84_F) * p)
    lat = beta

    for _ in range(3):
        s_beta = np.sin(beta)
        c_beta = np.cos(beta)
        lat = np.arctan2(
            z + WGS84_EP2 * WGS84_B * (s_beta ** 3),
            p - WGS84_E2 * WGS84_A * (c_beta ** 3),
        )
        beta = np.arctan2((1.0 - WGS84_F) * np.sin(lat), np.cos(lat))

    s_lat = np.sin(lat)
    c_lat = np.cos(lat)
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * s_lat * s_lat)
    alt = p * c_lat + (z + WGS84_E2 * N * s_lat) * s_lat - N
    return np.stack([np.rad2deg(lat), np.rad2deg(lon), alt], axis=-1)


def enu_vel_to_neu_vel(
    v_east: np.ndarray | float,
    v_north: np.ndarray | float,
    v_up: np.ndarray | float,
) -> np.ndarray:
    """Permute ENU velocity (E, N, U) to NEU velocity (N, E, U)."""
    ve, vn, vu = np.broadcast_arrays(
        np.asarray(v_east, dtype=np.float64),
        np.asarray(v_north, dtype=np.float64),
        np.asarray(v_up, dtype=np.float64),
    )
    return np.stack([vn, ve, vu], axis=-1)


@dataclass(frozen=True)
class LocalNEUFrame:
    """Scenario-origin North-East-Up tangent Cartesian frame."""
    origin_lat_deg: float
    origin_lon_deg: float
    origin_alt_m: float
    _origin_ecef: np.ndarray = field(init=False, repr=False, compare=False)
    _rot_ecef_to_neu: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_origin_ecef",
            lla_to_ecef(self.origin_lat_deg, self.origin_lon_deg, self.origin_alt_m),
        )
        object.__setattr__(
            self,
            "_rot_ecef_to_neu",
            ecef_to_neu_matrix(np.deg2rad(self.origin_lat_deg), np.deg2rad(self.origin_lon_deg)),
        )

    @property
    def origin_ecef(self) -> np.ndarray:
        return self._origin_ecef

    @property
    def rot_ecef_to_neu(self) -> np.ndarray:
        return self._rot_ecef_to_neu

    def lla_to_neu(
        self,
        lat_deg: np.ndarray | float,
        lon_deg: np.ndarray | float,
        alt_m: np.ndarray | float,
    ) -> np.ndarray:
        ecef = lla_to_ecef(lat_deg, lon_deg, alt_m)
        diff = ecef - self._origin_ecef
        return diff @ self._rot_ecef_to_neu.T

    def neu_to_lla(self, neu: np.ndarray) -> np.ndarray:
        ecef = np.asarray(neu, dtype=np.float64) @ self._rot_ecef_to_neu + self._origin_ecef
        return ecef_to_lla(ecef)

    def rotate_cov_to_target_neu(
        self,
        cov_origin_neu: np.ndarray,
        target_lat_deg: float,
        target_lon_deg: float,
    ) -> np.ndarray:
        """Rotate 3x3 positional covariance from scenario-origin NEU to target-centered NEU."""
        R_target = ecef_to_neu_matrix(np.deg2rad(target_lat_deg), np.deg2rad(target_lon_deg))
        R_rel = R_target @ self._rot_ecef_to_neu.T
        C = R_rel @ cov_origin_neu @ R_rel.T
        return 0.5 * (C + C.T)


def meters_per_degree(lat_deg: float) -> tuple[float, float]:
    """Return approximate (meters_per_deg_lat, meters_per_deg_lon) on WGS 84 ellipsoid."""
    lat = np.deg2rad(lat_deg)
    s_lat = np.sin(lat)
    denom = np.sqrt(1.0 - WGS84_E2 * s_lat * s_lat)
    M = WGS84_A * (1.0 - WGS84_E2) / (denom ** 3)
    N = WGS84_A / denom
    return float(np.deg2rad(1.0) * M), float(np.deg2rad(1.0) * N * np.cos(lat))
