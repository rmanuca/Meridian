from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.linalg import expm

from stage1.geo import wrap_angle_rad
from stage1.models import MeasurementType

STATE_DIM = 7  # [n, e, u, vn, ve, vu, omega]
MODE_NAMES = ("CV", "CT", "STAT")

ANGULAR_INDICES: Dict[MeasurementType, Tuple[int, ...]] = {
    MeasurementType.SPHERICAL_3D: (1, 2),
    MeasurementType.POLAR_2D: (1,),
    MeasurementType.BEARING_1D: (0,),
}


@dataclass
class IMMConfig:
    # Continuous-time process noise intensities
    q_h_cv: float = 1.5          # m^2/s^3 (fixed-wing cruise)
    q_u_cv: float = 0.4
    q_omega_cv: float = 0.02     # rad^2/s^3
    tau_omega_cv: float = 1.0    # s

    q_h_ct: float = 20.0         # m^2/s^3 (maneuvering / FPV)
    q_u_ct: float = 6.0
    q_omega_ct: float = 0.25     # rad^2/s^3
    tau_omega_ct: float = 6.0    # s

    q_h_stat: float = 0.12       # m^2/s^3 (hover / ground transmitter)
    q_u_stat: float = 0.08
    q_omega_stat: float = 0.01
    tau_v_stat: float = 1.0      # s

    # Continuous-time Markov generator (rows sum to 0, units s^-1)
    # Order: CV, CT, STAT
    generator_matrix: Tuple[Tuple[float, float, float], ...] = (
        (-0.07, 0.05, 0.02),
        (0.12, -0.17, 0.05),
        (0.02, 0.04, -0.06),
    )
    min_mode_prob: float = 1e-4

    # Positive-weight scaled UT parameters (n=7 -> lambda=1, all Wc > 0)
    ut_alpha: float = 1.0
    ut_kappa: float = 1.0
    ut_beta: float = 2.0


@dataclass
class ModeMeasurementStats:
    """Predicted measurement moments for one IMM mode (used for gating, likelihood & update)."""
    z_hat: np.ndarray
    S: np.ndarray
    L_S: np.ndarray
    K: np.ndarray
    H_linear: Optional[np.ndarray]  # Non-None for linear modalities


@dataclass
class PredictionTransition:
    """Combined IMM moments from step k -> k+1 needed for the RTS backward pass."""
    x_pred: np.ndarray            # (7,) combined predicted state x_{k+1|k}
    P_pred: np.ndarray            # (7, 7) combined predicted covariance P_{k+1|k}
    C_cross: np.ndarray           # (7, 7) exact cross-covariance Cov(x_k, x_{k+1} | Z_{1:k})


@dataclass
class SmoothingCheckpoint:
    """Single forward-pass node (measurement scan or 100 ms grid tick) for RTS smoothing."""
    ts_ns: int
    x_filt: np.ndarray            # (7,) combined filtered state x_{k|k}
    P_filt: np.ndarray            # (7, 7) combined filtered covariance P_{k|k}
    transition: Optional[PredictionTransition] = None  # Transition from checkpoint k-1 -> k
    grid_slot_idx: Optional[int] = None                # Non-None if this node sits on a 100 ms grid tick
    exportable: bool = False                           # True if confirmed & within coast window
    coast_valid: bool = False                          # True if within temporal coast window
    attrs: Any = None                                  # Causal TrackAttributesSnapshot at this tick


def ensure_spd(P: np.ndarray, min_eig: float = 1e-9) -> np.ndarray:
    """Symmetrize and clamp eigenvalues to guarantee symmetric positive-definiteness."""
    P_sym = 0.5 * (P + P.T)
    try:
        np.linalg.cholesky(P_sym)
        return P_sym
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(P_sym)
        eigvals = np.maximum(eigvals, min_eig)
        P_fixed = (eigvecs * eigvals) @ eigvecs.T
        return 0.5 * (P_fixed + P_fixed.T)


def safe_cholesky(P: np.ndarray) -> np.ndarray:
    """Lower-triangular Cholesky factor with SPD fallback."""
    P_spd = ensure_spd(P)
    try:
        return np.linalg.cholesky(P_spd)
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(P_spd + 1e-6 * np.eye(P.shape[0]))


def _ut_weights(n: int, cfg: IMMConfig) -> Tuple[float, np.ndarray, np.ndarray]:
    denom = (cfg.ut_alpha ** 2) * (n + cfg.ut_kappa)
    if denom <= 1e-6:
        raise ValueError(
            f"Invalid UT scaling parameters: alpha^2 * (n + kappa) = {denom:.6g} must be > 1e-6."
        )
    lam = denom - n
    scale = float(np.sqrt(denom))
    wm = np.full(2 * n + 1, 0.5 / denom, dtype=np.float64)
    wc = wm.copy()
    wm[0] = lam / denom
    wc[0] = lam / denom + (1.0 - cfg.ut_alpha ** 2 + cfg.ut_beta)
    return scale, wm, wc


def _generate_sigma_points(x: np.ndarray, P: np.ndarray, scale: float) -> np.ndarray:
    """Return sigma points with shape (2n + 1, n)."""
    n = x.size
    L = safe_cholesky(P)
    pts = np.empty((2 * n + 1, n), dtype=np.float64)
    pts[0] = x
    cols = (scale * L).T
    pts[1 : 1 + n] = x + cols
    pts[1 + n :] = x - cols
    return pts


def _build_cv_matrices(dt: float, cfg: IMMConfig) -> Tuple[np.ndarray, np.ndarray]:
    beta_w = float(np.exp(-dt / cfg.tau_omega_cv))
    F = np.eye(STATE_DIM, dtype=np.float64)
    F[0:3, 3:6] = dt * np.eye(3)
    F[6, 6] = beta_w

    qa = np.array([cfg.q_h_cv, cfg.q_h_cv, cfg.q_u_cv], dtype=np.float64)
    Q = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
    Q[0:3, 0:3] = np.diag((dt ** 3 / 3.0) * qa)
    Q[0:3, 3:6] = np.diag((dt ** 2 / 2.0) * qa)
    Q[3:6, 0:3] = Q[0:3, 3:6]
    Q[3:6, 3:6] = np.diag(dt * qa)
    Q[6, 6] = 0.5 * cfg.q_omega_cv * cfg.tau_omega_cv * (1.0 - beta_w * beta_w)
    return F, Q


def _build_stat_matrices(dt: float, cfg: IMMConfig) -> Tuple[np.ndarray, np.ndarray]:
    tau = cfg.tau_v_stat
    u = dt / tau
    beta_v = float(np.exp(-u))
    beta_w = float(np.exp(-dt / cfg.tau_omega_cv))

    F = np.eye(STATE_DIM, dtype=np.float64)
    F[0:3, 3:6] = tau * (1.0 - beta_v) * np.eye(3)
    F[3:6, 3:6] = beta_v * np.eye(3)
    F[6, 6] = beta_w

    qs = np.array([cfg.q_h_stat, cfg.q_h_stat, cfg.q_u_stat], dtype=np.float64)
    if u < 1e-3:
        q_pp = (dt ** 3) / 3.0 - (dt ** 4) / (4.0 * tau)
        q_pv = 0.5 * (dt ** 2) * (1.0 - u)
        q_vv = dt * (1.0 - u)
    else:
        q_pp = (tau ** 2) * (dt - 2.0 * tau * (1.0 - beta_v) + 0.5 * tau * (1.0 - beta_v * beta_v))
        q_pv = 0.5 * (tau ** 2) * ((1.0 - beta_v) ** 2)
        q_vv = 0.5 * tau * (1.0 - beta_v * beta_v)

    Q = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
    Q[0:3, 0:3] = np.diag(max(q_pp, 1e-12) * qs)
    Q[0:3, 3:6] = np.diag(max(q_pv, 0.0) * qs)
    Q[3:6, 0:3] = Q[0:3, 3:6]
    Q[3:6, 3:6] = np.diag(max(q_vv, 1e-12) * qs)
    Q[6, 6] = 0.5 * cfg.q_omega_stat * cfg.tau_omega_cv * (1.0 - beta_w * beta_w)
    return F, Q


def _f_ct(pts: np.ndarray, dt: float, cfg: IMMConfig) -> np.ndarray:
    """Vectorized horizontal coordinated turn + vertical CV propagation for (K, 7) sigma points."""
    n, e, u = pts[:, 0], pts[:, 1], pts[:, 2]
    vn, ve, vu = pts[:, 3], pts[:, 4], pts[:, 5]
    w = pts[:, 6]

    wdt = w * dt
    small = np.abs(wdt) < 1e-5
    safe_w = np.where(small, 1.0, w)

    s1 = np.where(small, dt * (1.0 - (wdt ** 2) / 6.0), np.sin(wdt) / safe_w)
    s2 = np.where(small, 0.5 * w * (dt ** 2) * (1.0 - (wdt ** 2) / 12.0), (1.0 - np.cos(wdt)) / safe_w)
    cw = np.cos(wdt)
    sw = np.sin(wdt)
    beta_w = float(np.exp(-dt / cfg.tau_omega_ct))

    out = np.empty_like(pts)
    out[:, 0] = n + vn * s1 - ve * s2
    out[:, 1] = e + vn * s2 + ve * s1
    out[:, 2] = u + vu * dt
    out[:, 3] = vn * cw - ve * sw
    out[:, 4] = vn * sw + ve * cw
    out[:, 5] = vu
    out[:, 6] = beta_w * w
    return out


def _q_ct(dt: float, cfg: IMMConfig) -> np.ndarray:
    beta_w = float(np.exp(-dt / cfg.tau_omega_ct))
    qa = np.array([cfg.q_h_ct, cfg.q_h_ct, cfg.q_u_ct], dtype=np.float64)
    Q = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
    Q[0:3, 0:3] = np.diag((dt ** 3 / 3.0) * qa)
    Q[0:3, 3:6] = np.diag((dt ** 2 / 2.0) * qa)
    Q[3:6, 0:3] = Q[0:3, 3:6]
    Q[3:6, 3:6] = np.diag(dt * qa)
    Q[6, 6] = 0.5 * cfg.q_omega_ct * cfg.tau_omega_ct * (1.0 - beta_w * beta_w)
    return Q


def _linear_H(mtype: MeasurementType) -> Optional[np.ndarray]:
    dims = {
        MeasurementType.POS_3D: 3,
        MeasurementType.POS_3D_VEL_3D: 6,
        MeasurementType.POS_3D_VEL_2D: 5,
        MeasurementType.POS_2D: 2,
    }
    m = dims.get(mtype)
    if m is None:
        return None
    H = np.zeros((m, STATE_DIM), dtype=np.float64)
    H[:m, :m] = np.eye(m)
    return H


def _h_nonlinear(
    pts: np.ndarray,
    mtype: MeasurementType,
    sensor_neu: np.ndarray,
    use_2d_ground_range: bool = False,
) -> np.ndarray:
    """Evaluate nonlinear measurement model h(X; s) on (K, 7) sigma points."""
    dp = pts[:, 0:3] - sensor_neu[None, :]
    r_horiz = np.hypot(dp[:, 0], dp[:, 1])
    r_3d = np.linalg.norm(dp, axis=1)
    az = np.arctan2(dp[:, 1], dp[:, 0])

    if mtype == MeasurementType.SPHERICAL_3D:
        el = np.arctan2(dp[:, 2], np.maximum(r_horiz, 1e-6))
        return np.stack([r_3d, az, el], axis=1)
    if mtype == MeasurementType.POLAR_2D:
        r = r_horiz if use_2d_ground_range else r_3d
        return np.stack([r, az], axis=1)
    if mtype == MeasurementType.BEARING_1D:
        return az[:, None]

    raise ValueError(f"Unsupported nonlinear MeasurementType: {mtype}")


def _circular_weighted_mean(Z: np.ndarray, wm: np.ndarray, ang_idx: Tuple[int, ...]) -> np.ndarray:
    z_mean = wm @ Z
    for d in ang_idx:
        s = float(np.dot(wm, np.sin(Z[:, d])))
        c = float(np.dot(wm, np.cos(Z[:, d])))
        z_mean[d] = float(np.arctan2(s, c))
    return z_mean


def _wrap_vec(v: np.ndarray, ang_idx: Tuple[int, ...]) -> np.ndarray:
    out = v.copy()
    for d in ang_idx:
        out[..., d] = wrap_angle_rad(out[..., d])
    return out


class IMMUKF:
    """3-Mode Asynchronous IMM-UKF (CV, CT, STAT) operating in scenario-origin NEU."""

    def __init__(
        self,
        x0: np.ndarray,
        P0: np.ndarray,
        init_mode_probs: Optional[np.ndarray] = None,
        cfg: Optional[IMMConfig] = None,
    ) -> None:
        self.cfg = cfg or IMMConfig()
        self.scale, self.wm, self.wc = _ut_weights(STATE_DIM, self.cfg)
        self.gen = np.array(self.cfg.generator_matrix, dtype=np.float64)

        self._use_eig_expm = False
        self._gen_eigvals: Optional[np.ndarray] = None
        self._gen_V: Optional[np.ndarray] = None
        self._gen_V_inv: Optional[np.ndarray] = None
        try:
            eigvals, V = np.linalg.eig(self.gen)
            V_inv = np.linalg.inv(V)
            if np.all(np.isfinite(eigvals)) and np.all(np.isfinite(V)) and np.all(np.isfinite(V_inv)):
                self._gen_eigvals = eigvals
                self._gen_V = V
                self._gen_V_inv = V_inv
                self._use_eig_expm = True
        except np.linalg.LinAlgError:
            self._use_eig_expm = False

        self._cached_dt: float = -1.0
        self._cached_Pi: Optional[np.ndarray] = None

        self.x_modes: List[np.ndarray] = [x0.astype(np.float64).copy() for _ in range(3)]
        self.P_modes: List[np.ndarray] = [ensure_spd(P0) for _ in range(3)]
        if init_mode_probs is None:
            self.mu = np.array([0.45, 0.35, 0.20], dtype=np.float64)
        else:
            p = np.asarray(init_mode_probs, dtype=np.float64)
            self.mu = p / np.sum(p)

        self._bar_c = self.mu.copy()

    def _transition_matrix(self, dt: float) -> np.ndarray:
        """Compute continuous-time Markov transition matrix exp(Lambda * dt) via cached 3x3 eigendecomposition."""
        if dt == self._cached_dt and self._cached_Pi is not None:
            return self._cached_Pi

        if self._use_eig_expm and self._gen_V is not None and self._gen_eigvals is not None and self._gen_V_inv is not None:
            Pi_raw = (self._gen_V * np.exp(self._gen_eigvals * dt)) @ self._gen_V_inv
            if np.iscomplexobj(Pi_raw):
                Pi_raw = Pi_raw.real
        else:
            Pi_raw = expm(self.gen * dt)

        Pi = np.clip(Pi_raw, 0.0, 1.0)
        Pi /= Pi.sum(axis=1, keepdims=True)
        self._cached_dt = dt
        self._cached_Pi = Pi
        return Pi

    def combined_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Step 4: Moment-matched combined IMM state vector and 7x7 covariance."""
        x_comb = sum(self.mu[j] * self.x_modes[j] for j in range(3))
        P_comb = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
        for j in range(3):
            dx = self.x_modes[j] - x_comb
            P_comb += self.mu[j] * (self.P_modes[j] + np.outer(dx, dx))
        return x_comb, ensure_spd(P_comb)

    def _mix_and_predict(
        self,
        dt: float,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
        """Non-mutating Step 1 (IMM Mixing) + Step 3A (Mode-Matched Prediction)."""
        dt = max(float(dt), 0.0)
        if dt == 0.0:
            return (
                [x.copy() for x in self.x_modes],
                [P.copy() for P in self.P_modes],
                self.mu.copy(),
            )

        Pi = self._transition_matrix(dt)
        bar_c = np.maximum(self.mu @ Pi, 1e-12)
        bar_c /= np.sum(bar_c)

        x_mix: List[np.ndarray] = []
        P_mix: List[np.ndarray] = []
        for j in range(3):
            w = (Pi[:, j] * self.mu) / bar_c[j]
            xm = sum(w[i] * self.x_modes[i] for i in range(3))
            Pm = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
            for i in range(3):
                dx = self.x_modes[i] - xm
                Pm += w[i] * (self.P_modes[i] + np.outer(dx, dx))
            x_mix.append(xm)
            P_mix.append(ensure_spd(Pm))

        # Mode 0: CV (linear)
        F_cv, Q_cv = _build_cv_matrices(dt, self.cfg)
        x_cv = F_cv @ x_mix[0]
        P_cv = ensure_spd(F_cv @ P_mix[0] @ F_cv.T + Q_cv)

        # Mode 1: CT (nonlinear UKF)
        pts = _generate_sigma_points(x_mix[1], P_mix[1], self.scale)
        y_pts = _f_ct(pts, dt, self.cfg)
        x_ct = self.wm @ y_pts
        dy = y_pts - x_ct[None, :]
        P_ct = ensure_spd((dy.T * self.wc) @ dy + _q_ct(dt, self.cfg))

        # Mode 2: STAT (linear)
        F_st, Q_st = _build_stat_matrices(dt, self.cfg)
        x_st = F_st @ x_mix[2]
        P_st = ensure_spd(F_st @ P_mix[2] @ F_st.T + Q_st)

        return [x_cv, x_ct, x_st], [P_cv, P_ct, P_st], bar_c

    def predict(self, dt: float) -> None:
        """Advance internal filter state forward by dt seconds."""
        if dt <= 0.0:
            self._bar_c = self.mu.copy()
            return
        self.x_modes, self.P_modes, self._bar_c = self._mix_and_predict(dt)
        self.mu = self._bar_c.copy()

    def predict_clone(self, dt: float) -> "IMMUKF":
        """Return a non-mutating mode-preserving predicted clone at +dt seconds."""
        x_p, P_p, bar_c = self._mix_and_predict(dt)
        clone = object.__new__(IMMUKF)
        clone.cfg = self.cfg
        clone.scale, clone.wm, clone.wc = self.scale, self.wm, self.wc
        clone.gen = self.gen
        clone._use_eig_expm = self._use_eig_expm
        clone._gen_eigvals = self._gen_eigvals
        clone._gen_V = self._gen_V
        clone._gen_V_inv = self._gen_V_inv
        clone._cached_dt = self._cached_dt
        clone._cached_Pi = self._cached_Pi
        clone.x_modes = x_p
        clone.P_modes = P_p
        clone.mu = bar_c.copy()
        clone._bar_c = bar_c.copy()
        return clone

    def predict_only(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """Non-mutating prediction used for sampling onto the 100 ms submission grid."""
        x_p, P_p, bar_c = self._mix_and_predict(dt)
        x_comb = sum(bar_c[j] * x_p[j] for j in range(3))
        P_comb = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
        for j in range(3):
            dx = x_p[j] - x_comb
            P_comb += bar_c[j] * (P_p[j] + np.outer(dx, dx))
        return x_comb, ensure_spd(P_comb)

    def predict_with_cross_cov(self, dt: float) -> PredictionTransition:
        """
        Advance the IMM forward by dt seconds and return exact combined moments
        (x_{k+1|k}, P_{k+1|k}, C_{k,k+1}) for RTS backward smoothing.
        """
        dt = max(float(dt), 0.0)
        x_prev_comb, P_prev_comb = self.combined_state()

        if dt == 0.0:
            self._bar_c = self.mu.copy()
            return PredictionTransition(
                x_pred=x_prev_comb,
                P_pred=P_prev_comb,
                C_cross=P_prev_comb.copy(),
            )

        Pi = self._transition_matrix(dt)
        bar_c = np.maximum(self.mu @ Pi, 1e-12)
        bar_c /= np.sum(bar_c)

        # Step 1: IMM Mixing
        x_mix: List[np.ndarray] = []
        P_mix: List[np.ndarray] = []
        for j in range(3):
            w = (Pi[:, j] * self.mu) / bar_c[j]
            xm = sum(w[i] * self.x_modes[i] for i in range(3))
            Pm = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
            for i in range(3):
                dx = self.x_modes[i] - xm
                Pm += w[i] * (self.P_modes[i] + np.outer(dx, dx))
            x_mix.append(xm)
            P_mix.append(ensure_spd(Pm))

        # Step 3A: Mode-matched predictions + mode-conditioned cross-covariances
        F_cv, Q_cv = _build_cv_matrices(dt, self.cfg)
        x_cv = F_cv @ x_mix[0]
        P_cv = ensure_spd(F_cv @ P_mix[0] @ F_cv.T + Q_cv)
        C_cv = P_mix[0] @ F_cv.T

        pts = _generate_sigma_points(x_mix[1], P_mix[1], self.scale)
        y_pts = _f_ct(pts, dt, self.cfg)
        x_ct = self.wm @ y_pts
        dx_ct = pts - x_mix[1][None, :]
        dy_ct = y_pts - x_ct[None, :]
        P_ct = ensure_spd((dy_ct.T * self.wc) @ dy_ct + _q_ct(dt, self.cfg))
        C_ct = (dx_ct.T * self.wc) @ dy_ct

        F_st, Q_st = _build_stat_matrices(dt, self.cfg)
        x_st = F_st @ x_mix[2]
        P_st = ensure_spd(F_st @ P_mix[2] @ F_st.T + Q_st)
        C_st = P_mix[2] @ F_st.T

        x_preds = [x_cv, x_ct, x_st]
        P_preds = [P_cv, P_ct, P_st]
        C_modes = [C_cv, C_ct, C_st]

        self.x_modes = x_preds
        self.P_modes = P_preds
        self._bar_c = bar_c.copy()
        self.mu = bar_c.copy()

        x_pred_comb = sum(bar_c[j] * x_preds[j] for j in range(3))
        P_pred_comb = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
        C_cross_comb = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
        for j in range(3):
            dy_j = x_preds[j] - x_pred_comb
            dx_j = x_mix[j] - x_prev_comb
            P_pred_comb += bar_c[j] * (P_preds[j] + np.outer(dy_j, dy_j))
            C_cross_comb += bar_c[j] * (C_modes[j] + np.outer(dx_j, dy_j))

        return PredictionTransition(
            x_pred=x_pred_comb,
            P_pred=ensure_spd(P_pred_comb),
            C_cross=C_cross_comb,
        )

    def measurement_prediction(
        self,
        mtype: MeasurementType,
        R: np.ndarray,
        sensor_neu: np.ndarray,
        use_2d_ground_range: bool = False,
    ) -> List[ModeMeasurementStats]:
        """Compute predicted measurement moments (z_hat, S, L_S, K) for all 3 modes."""
        H = _linear_H(mtype)
        ang_idx = ANGULAR_INDICES.get(mtype, ())
        stats: List[ModeMeasurementStats] = []

        for j in range(3):
            x_p, P_p = self.x_modes[j], self.P_modes[j]
            if H is not None:
                z_hat = H @ x_p
                S = ensure_spd(H @ P_p @ H.T + R)
                L_S = safe_cholesky(S)
                K_T = np.linalg.solve(L_S.T, np.linalg.solve(L_S, H @ P_p))
                stats.append(ModeMeasurementStats(z_hat=z_hat, S=S, L_S=L_S, K=K_T.T, H_linear=H))
            else:
                pts = _generate_sigma_points(x_p, P_p, self.scale)
                Z = _h_nonlinear(pts, mtype, sensor_neu, use_2d_ground_range=use_2d_ground_range)
                z_hat = _circular_weighted_mean(Z, self.wm, ang_idx)
                dX = pts - x_p[None, :]
                dZ = _wrap_vec(Z - z_hat[None, :], ang_idx)
                S = ensure_spd((dZ.T * self.wc) @ dZ + R)
                P_xz = (dX.T * self.wc) @ dZ
                L_S = safe_cholesky(S)
                K_T = np.linalg.solve(L_S.T, np.linalg.solve(L_S, P_xz.T))
                stats.append(ModeMeasurementStats(z_hat=z_hat, S=S, L_S=L_S, K=K_T.T, H_linear=None))

        return stats

    def innovation_likelihood(
        self,
        z: np.ndarray,
        mtype: MeasurementType,
        mode_stats: List[ModeMeasurementStats],
    ) -> Tuple[float, float, List[np.ndarray], np.ndarray]:
        """
        Evaluate mode-matched innovations, minimum Mahalanobis d^2, and mixture log-likelihood.
        Returns (min_d2, mix_log_lik, innovations_per_mode, mode_log_liks).
        """
        ang_idx = ANGULAR_INDICES.get(mtype, ())
        m = z.size
        invs: List[np.ndarray] = []
        mode_lls = np.empty(3, dtype=np.float64)
        d2_list = []

        for j in range(3):
            st = mode_stats[j]
            nu = _wrap_vec(z - st.z_hat, ang_idx)
            u = np.linalg.solve(st.L_S, nu)
            d2 = float(np.dot(u, u))
            log_det_S = 2.0 * float(np.sum(np.log(np.diag(st.L_S))))
            ll = -0.5 * (m * np.log(2.0 * np.pi) + log_det_S + d2)
            invs.append(nu)
            mode_lls[j] = ll
            d2_list.append(d2)

        weighted = mode_lls + np.log(np.maximum(self.mu, 1e-12))
        m_star = float(np.max(weighted))
        mix_ll = m_star + float(np.log(np.sum(np.exp(weighted - m_star))))
        return float(min(d2_list)), mix_ll, invs, mode_lls

    def update_jpda(
        self,
        z_list: List[np.ndarray],
        betas: np.ndarray,
        beta_0: float,
        mtype: MeasurementType,
        R: Optional[np.ndarray] = None,
        mode_stats: Optional[List[ModeMeasurementStats]] = None,
        p_d: float = 0.85,
        p_g: float = 0.99,
        clutter_density: float = 1e-5,
        R_list: Optional[List[np.ndarray]] = None,
        mode_stats_list: Optional[List[List[ModeMeasurementStats]]] = None,
    ) -> None:
        """
        Perform heterogeneous-covariance JPDA Gaussian-mixture moment-matching update across
        M gated detections and marginal-weighted IMM mode probability update (math.md Section 3D).
        Supports both per-detection (R_list, mode_stats_list) and single (R, mode_stats) callers.
        """
        n_cand = len(z_list)
        if n_cand == 0 or beta_0 >= 1.0 - 1e-12:
            return

        if R_list is None:
            if R is None:
                raise ValueError("Either R_list or R must be provided to update_jpda.")
            R_list = [R] * n_cand
        if mode_stats_list is None:
            if mode_stats is None:
                raise ValueError("Either mode_stats_list or mode_stats must be provided to update_jpda.")
            mode_stats_list = [mode_stats] * n_cand

        b_vec = np.asarray(betas, dtype=np.float64).copy()
        b0 = max(float(beta_0), 0.0)
        tot_b = b0 + float(np.sum(b_vec))
        if tot_b <= 0.0:
            return
        b0 /= tot_b
        b_vec /= tot_b

        ang_idx = ANGULAR_INDICES.get(mtype, ())
        m = z_list[0].size
        ll_mat = np.empty((n_cand, 3), dtype=np.float64)

        for j in range(3):
            x_p, P_p = self.x_modes[j], self.P_modes[j]
            x_cands: List[np.ndarray] = []
            P_cands: List[np.ndarray] = []

            for l in range(n_cand):
                st = mode_stats_list[l][j]
                R_l = R_list[l]
                nu = _wrap_vec(z_list[l] - st.z_hat, ang_idx)

                x_l = x_p + st.K @ nu
                if st.H_linear is not None:
                    I_KH = np.eye(STATE_DIM) - st.K @ st.H_linear
                    P_c_l = ensure_spd(I_KH @ P_p @ I_KH.T + st.K @ R_l @ st.K.T)
                else:
                    P_c_l = ensure_spd(P_p - st.K @ st.S @ st.K.T)

                x_cands.append(x_l)
                P_cands.append(P_c_l)

                u = np.linalg.solve(st.L_S, nu)
                d2 = float(np.dot(u, u))
                log_det_S = 2.0 * float(np.sum(np.log(np.diag(st.L_S))))
                ll_mat[l, j] = -0.5 * (m * np.log(2.0 * np.pi) + log_det_S + d2)

            x_upd = b0 * x_p + sum(b_vec[l] * x_cands[l] for l in range(n_cand))
            dx0 = x_p - x_upd
            P_upd = b0 * (P_p + np.outer(dx0, dx0))
            for l in range(n_cand):
                dxl = x_cands[l] - x_upd
                P_upd += b_vec[l] * (P_cands[l] + np.outer(dxl, dxl))

            self.x_modes[j] = x_upd
            self.P_modes[j] = ensure_spd(P_upd)

        # Marginal-weighted multi-target IMM-JPDA mode probability update (overflow/underflow proof)
        log_bar_c = np.log(np.maximum(self._bar_c, 1e-12))
        mode_resp = np.full(3, b0, dtype=np.float64)
        for l in range(n_cand):
            w_l = log_bar_c + ll_mat[l]
            m_star = float(np.max(w_l))
            log_L_bar = m_star + float(np.log(np.sum(np.exp(w_l - m_star))))
            mode_resp += b_vec[l] * np.exp(np.clip(ll_mat[l] - log_L_bar, -80.0, 80.0))

        mu_new = self._bar_c * np.maximum(mode_resp, 1e-300)
        mu_new /= np.sum(mu_new)
        mu_new = np.maximum(mu_new, self.cfg.min_mode_prob)
        self.mu = mu_new / np.sum(mu_new)


def run_imm_urts_smoother(
    checkpoints: List[SmoothingCheckpoint],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Execute an O(K) backward URTS pass over a chronologically ordered sequence of
    SmoothingCheckpoints (works for both fixed-lag windows and full-batch trajectories).
    Returns [(x_smooth, P_smooth), ...] aligned 1-to-1 with `checkpoints`.
    """
    k_len = len(checkpoints)
    if k_len == 0:
        return []

    x_s: List[np.ndarray] = [cp.x_filt.copy() for cp in checkpoints]
    P_s: List[np.ndarray] = [ensure_spd(cp.P_filt) for cp in checkpoints]

    for k in range(k_len - 2, -1, -1):
        tr = checkpoints[k + 1].transition
        if tr is None:
            continue

        L_pred = safe_cholesky(tr.P_pred)
        G_T = np.linalg.solve(L_pred.T, np.linalg.solve(L_pred, tr.C_cross.T))
        G = G_T.T

        x_s[k] = checkpoints[k].x_filt + G @ (x_s[k + 1] - tr.x_pred)
        P_diff = P_s[k + 1] - tr.P_pred
        P_s[k] = ensure_spd(checkpoints[k].P_filt + G @ P_diff @ G.T)

    return list(zip(x_s, P_s))
