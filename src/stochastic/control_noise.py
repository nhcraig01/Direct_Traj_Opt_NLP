"""Control execution-error model + Monte Carlo control helpers.

Ported from Lib/dynamics.py. gates2Gexe (the thruster gate execution-error
covariance + its square-root factor) is shared by the error propagators and
the MC runners; MC_U_tcm_k / MC_U_exe are the per-arc feedback + sampled
execution-noise draws used by the MC trials.
"""

import jax
import jax.numpy as jnp


def gates2Gexe(U, gates, a=100.0):
    """Control execution-error covariance and its (3,3) square-root factor.

    Returns (P_exe, S_exe) with P_exe == S_exe @ S_exe.T. gates =
    [fixed_mag, prop_mag, fixed_point, prop_point]. Frame-free Gates
    model, smoothed to isotropic sig_par as u -> 0:
        S_exe = sig_par I + eta (sig_par - sig_perp)(u u^T/|u|^2 - I),
        eta = tanh(a |u|^2), a = switch sharpness [1/ND^2].
    """
    s = U.T @ U
    sig_par = jnp.sqrt(gates[0] ** 2 + gates[1] ** 2 * s)
    sig_perp = jnp.sqrt(gates[2] ** 2 + gates[3] ** 2 * s)
    eta = jnp.tanh(a * s)
    uuT = U @ U.T / (s + 1e-30)   # u_hat u_hat^T; eps only guards 0/0 at u = 0
    S_exe = sig_par * jnp.eye(3) + eta * (sig_par - sig_perp) * (uuT - jnp.eye(3))
    return S_exe @ S_exe.T, S_exe


gates2Gexe_vmap = jax.vmap(gates2Gexe, in_axes=(0, None))


def MC_U_tcm_k(X_k_nom, X_k_trial, K_k):
    """Feedback trajectory-correction control for one arc: K @ (X_trial - X_nom)."""
    return K_k @ (X_k_trial - X_k_nom)


def MC_U_exe(U_nom, gates, rng_key):
    """Sample a control execution-error draw for one arc from gates2Gexe(U_nom)."""
    P_exe, _ = gates2Gexe(U_nom, gates)
    return jax.random.multivariate_normal(rng_key, jnp.zeros(3), P_exe)
