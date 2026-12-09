import jax
import jax.numpy as jnp
from jax import Array

from src.problem.problem_definition import ProblemDefinition
from src.stochastic.control_noise import gates2Gexe_vmap
from src.utils.math_utils import mat_lmax, mat_norm2_leak

from .base import ErrorPropagator


def _lifted_transition_matrices(A_arc_hst: Array, B_arc_hst: Array,
                                Hq_arc_hst: Array, K_arc_hst: Array) -> tuple[Array, Array]:
    """Trajectory-wide ("lifted") transition matrices A_big, B_big for

        X = [dx_0; dx_1; ...; dx_N] = A_big @ dx_0 + B_big @ U
        U = [du_0; ...; du_{N-1}]     (one frozen noise draw per arc, ZOH)

    A_big stacks [I; Acl_0; Acl_1 Acl_0; ...] and B_big is block lower
    triangular with block (i, j) = Acl_{i-1}...Acl_{j+1} Phi_u,j - the
    transition from arc j's control to state i. Closed loop per arc is
    Acl_i = Phi_x,i + Phi_u,i Hq_i K_i.

    One step per arc is exact for true-state feedback: with no measurement
    update there is nothing forcing sub-arc granularity, and the control is
    ZOH (one command, one execution-error draw per arc), so the arc-level
    sensitivities A_arc_hst/B_arc_hst carry the whole story. Both are built
    by one forward sweep - each row is the previous row pushed through Acl,
    with the new arc's Phi_u written into its own column block.
    """
    N, n = A_arc_hst.shape[0], A_arc_hst.shape[1]
    m = B_arc_hst.shape[2]
    Acl = A_arc_hst + B_arc_hst @ Hq_arc_hst @ K_arc_hst        # (N, n, n)

    A_big = jnp.zeros(((N + 1) * n, n)).at[:n, :].set(jnp.eye(n))
    B_big = jnp.zeros(((N + 1) * n, N * m))

    def row_body(i, carry):
        A_row, B_row, A_big, B_big = carry
        A_row = Acl[i] @ A_row
        B_row = jax.lax.dynamic_update_slice(Acl[i] @ B_row, B_arc_hst[i], (0, i * m))
        A_big = jax.lax.dynamic_update_slice(A_big, A_row, ((i + 1) * n, 0))
        B_big = jax.lax.dynamic_update_slice(B_big, B_row, ((i + 1) * n, 0))
        return A_row, B_row, A_big, B_big

    _, _, A_big, B_big = jax.lax.fori_loop(
        0, N, row_body, (jnp.eye(n), jnp.zeros((n, N * m)), A_big, B_big))
    return A_big, B_big


def _lifted_gain_matrix(K_arc_hst: Array) -> Array:
    """K_big = blkdiag(K_0, ..., K_{N-1}), shape (N*m, N*n).

    dQ = [dq_0; ...; dq_{N-1}] = K_big @ X[:N*n], i.e. it acts on every
    state block EXCEPT the last - dx_N has no control after it, so the final
    block row/column of the lifted state covariance is dropped before
    applying this. (dx_N is what terminal_constraint_value uses instead.)

    Note Hq does NOT appear here - dq is the deviation in the control
    variable's own units, which is what the control-norm constraint and the
    Patnaik fit both want."""
    N, m, n = K_arc_hst.shape
    K_big = jnp.zeros((N * m, N * n))

    def body(i, K_big):
        return jax.lax.dynamic_update_slice(K_big, K_arc_hst[i], (i * m, i * n))

    return jax.lax.fori_loop(0, N, body, K_big)


class TrueStateErrorPropagator(ErrorPropagator):
    """True-state feedback (problem_type 'true_state'): feedback acts on the
    true state, so the error state is the state deviation alone.
    REPRS maps uncertainty_repr -> concrete class."""
    REPRS: dict = {}


class TrueStateCovPropagator(TrueStateErrorPropagator):
    """True-state feedback ErrorPropagator ('true_state').

    propagate_cov() is per-arc/per-subarc fori_loop orchestration only -
    the actual covariance recursion is subarc_cov_step(), a standalone
    @staticmethod with no loop structure baked in. That split matters for
    reuse: legacy code calls the exact same subarc recursion
    (cov_propagators['subArc']) from objective_and_constraints (this
    propagator's job), sim_Det_traj (detailed-plotting granularity), and
    single_MC_trial - three different loop granularities, one shared
    formula. subarc_cov_step() preserves that: it can be called directly,
    with no TrueStateCovPropagator instance required, at whatever
    granularity a future solution-prep/MC-trial routine needs (including
    the post-insertion coast, by passing K_arc/G_exe_arc/G_stoch as zeros).

    Always uses the general tau/gam cross-correlation recursion, even for
    N_subarcs == 1 (legacy's cheaper single-step shortcut is algebraically
    identical there, since tau_0 = P0_arc and gam_0 = 0 makes the general
    formula collapse to the same thing) - one formula, no branching.
    """

    @staticmethod
    def subarc_cov_step(
        A_j: Array, B_j: Array, Hq_arc: Array, K_arc: Array, P_u_arc: Array, P0_arc: Array,
        P_j: Array, tau_j: Array, gam_j: Array,
    ) -> tuple[Array, Array, Array]:
        """One sub-arc covariance step: (P_j, tau_j, gam_j) -> (P_j1, tau_j1, gam_j1).

        Pure function of its arguments - no instance state, no loop
        structure - so it's reusable verbatim at any granularity/context.

        Hq_arc (d(U_cart)/d(U_repr), identity for cartesian control) only
        applies where B_j pairs with the feedback gain K_arc - the closed
        loop command is Hq_arc @ K_arc @ dx, not K_arc @ dx directly. It does
        NOT apply where B_j pairs with P_u_arc (process/execution-error
        noise, injected directly in cartesian units regardless of control
        representation) - see control_representation.py. tau_j (feedback
        cross-correlation) and gam_j (noise cross-correlation) were already
        separate accumulators; P_j1/tau_gam_term combined the two under one
        B_j @ (...) sandwich, so those need to split into a raw-B_j noise
        term and a (B_j @ Hq_arc) feedback term rather than one shared B_j.
        """
        B_fb_j = B_j @ Hq_arc
        tau_gam_term = A_j @ tau_j @ K_arc.T @ B_fb_j.T + A_j @ gam_j @ B_j.T
        P_j1 = (A_j @ P_j @ A_j.T + B_j @ P_u_arc @ B_j.T
                + B_fb_j @ (K_arc @ P0_arc @ K_arc.T) @ B_fb_j.T + tau_gam_term + tau_gam_term.T)
        tau_j1 = A_j @ tau_j + B_fb_j @ K_arc @ P0_arc
        gam_j1 = A_j @ gam_j + B_j @ P_u_arc
        return P_j1, tau_j1, gam_j1

    def init_error_state(self, problem_def: ProblemDefinition) -> Array:
        return problem_def.uncertainty.Phat_0

    def propagate_cov(self, problem_def: ProblemDefinition, sol_data: dict) -> dict:
        dims = problem_def.dims
        unc = problem_def.uncertainty

        U_arc_hst = sol_data['U_arc_hst'].reshape(dims.N_arcs, dims.control_dim)
        P_exe_arc_hst, _ = gates2Gexe_vmap(U_arc_hst, unc.gates)

        A_big, B_big = _lifted_transition_matrices(
            sol_data['A_arc_hst'], sol_data['B_arc_hst'],
            sol_data['Hq_arc_hst'], sol_data['K_arc_hst'],
        )
        K_big = _lifted_gain_matrix(sol_data['K_arc_hst'])

        # Block diagonal of each arc's process + execution noise. Cross-arc
        # blocks are zero under the usual independent-draws assumption; the
        # cross-correlations that matter downstream come from the shared
        # trajectory, and B_big carries those.
        P_U = jax.scipy.linalg.block_diag(*(unc.G_stoch + P_exe_arc_hst))
        P_x0 = self.init_error_state(problem_def)

        P_X = A_big @ P_x0 @ A_big.T + B_big @ P_U @ B_big.T
        # Drop the final block row/column (dx_N has no control after it)
        # before mapping states to feedback commands.
        n_ctrl = dims.N_arcs * dims.state_dim
        sol_data['P_X'] = P_X
        sol_data['P_Xf'] = P_X[-dims.state_dim:, -dims.state_dim:]   # final state's diagonal block
        sol_data['P_control_fb'] = K_big @ P_X[:n_ctrl, :n_ctrl] @ K_big.T
        return sol_data

    def terminal_constraint_value(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        dims = problem_def.dims
        unc = problem_def.uncertainty
        n = dims.state_dim

        A_postinsert = sol_data['A_postinsert']
        P_Xf_full = sol_data['P_Xf']

        S_Xf_targ_inv = unc.S_XT_targ_inv @ A_postinsert
        tmp_P_Xf_con_val = S_Xf_targ_inv @ P_Xf_full @ S_Xf_targ_inv.T - jnp.eye(n)
        return jnp.log10(mat_lmax(tmp_P_Xf_con_val) + 1)


class TrueStateSqrtCovPropagator(TrueStateErrorPropagator):
    """Square-root form of true-state feedback covariance propagation."""

    @staticmethod
    def subarc_sqrt_step(A_j: Array, B_j: Array, Hq_arc: Array, K_arc: Array, Saug_j: Array) -> Array:
        """One subarc step for z_j = [w_arc; x0_arc; x_j].
        w_arc (this arc's frozen process+execution noise draw) is already
        part of the augmented state rather than re-injected each step, so
        this is a pure linear map.

        Hq_arc (d(U_cart)/d(U_repr), identity for cartesian control) applies
        only to the x0_arc column, which carries the feedback path - the
        closed-loop command is Hq_arc @ K_arc @ dx. The w_arc column is the
        noise path (process/execution error, injected in cartesian units
        regardless of representation) and keeps the raw B_j. Same split as
        TrueStateCovPropagator.subarc_cov_step, but the block structure here
        keeps the two paths in separate columns already, so no algebraic
        splitting is needed.
        """
        n, m = A_j.shape[0], B_j.shape[1]
        A_aug = jnp.block([[jnp.eye(m),            jnp.zeros((m, n)),      jnp.zeros((m, n))],
                            [jnp.zeros((n, m)),     jnp.eye(n),             jnp.zeros((n, n))],
                            [B_j,                   B_j @ Hq_arc @ K_arc,   A_j]])
        return A_aug @ Saug_j

    @staticmethod
    def _augment_arc_initial(S0_arc: Array, S_w_arc: Array) -> Array:
        """Build an arc's initial augmented sqrt for z = [w_arc; x0_arc; x_j],
        literally from items 1-6 of the derivation: item 1 (S11=S_w_arc) in
        row 1, items 2/3 (S21=S31=0) and 4/5 (S22=S32=S0_arc) and 6 (S33=0)
        in rows 2/3.
        """
        n = S0_arc.shape[0]
        m, k = S_w_arc.shape

        zeros_col1 = jnp.zeros((n, k))
        zeros_owncol = jnp.zeros((n, n))

        return jnp.block([
            [S_w_arc,    jnp.zeros((m, n)), jnp.zeros((m, n))],  # item 1
            [zeros_col1, S0_arc,            zeros_owncol],        # items 2, 4
            [zeros_col1, S0_arc,            zeros_owncol],        # items 3, 5, 6
        ])

    def init_error_state(self, problem_def: ProblemDefinition) -> Array:
        S_0 = jnp.linalg.cholesky(problem_def.uncertainty.Phat_0, upper=False)
        return S_0

    def propagate_cov(self, problem_def: ProblemDefinition, sol_data: dict) -> dict:
        dims = problem_def.dims
        unc = problem_def.uncertainty
        n, m = dims.state_dim, dims.control_dim

        U_arc_hst = sol_data['U_arc_hst'].reshape(dims.N_arcs, dims.control_dim)
        _, S_exe_arc_hst = gates2Gexe_vmap(U_arc_hst, unc.gates)

        A_big, B_big = _lifted_transition_matrices(
            sol_data['A_arc_hst'], sol_data['B_arc_hst'],
            sol_data['Hq_arc_hst'], sol_data['K_arc_hst'],
        )
        K_big = _lifted_gain_matrix(sol_data['K_arc_hst'])

        # Per-arc square noise factor: S_w @ S_w.T == G_stoch + G_exe_arc,
        # QR-compressed straight from the two sqrt pieces rather than
        # Cholesky-ing their sum. Block-diagonal across arcs (independent
        # draws), same assumption the covariance form makes.
        S_stoch = jnp.linalg.cholesky(unc.G_stoch, upper=False)
        S_w_arc_hst = jax.vmap(
            lambda S_exe: jnp.linalg.qr(jnp.block([[S_stoch, S_exe]]).T, mode='r').T
        )(S_exe_arc_hst)
        S_U = jax.scipy.linalg.block_diag(*S_w_arc_hst)

        S_x0 = self.init_error_state(problem_def)
        # S_X @ S_X.T == A_big P_x0 A_big.T + B_big P_U B_big.T, never
        # forming either product. No QR here: the factor is ((N+1)n, n+N*m),
        # already minimal-width since its rank is bounded by the column
        # count, so a QR would be size-neutral - and it would have to run on
        # the transposed (wide) orientation, which JAX cannot differentiate
        # (it yields NaN gradients rather than an error).
        S_X = jnp.block([[A_big @ S_x0, B_big @ S_U]])

        # Drop the final block row (dx_N has no control after it) before
        # mapping states to feedback commands.
        n_ctrl = dims.N_arcs * n
        sol_data['S_X'] = S_X
        sol_data['S_Xf'] = S_X[-n:, :]   # final state's block row
        sol_data['S_control_fb'] = K_big @ S_X[:n_ctrl, :]
        return sol_data

    def terminal_constraint_value(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        dims = problem_def.dims
        unc = problem_def.uncertainty
        n = dims.state_dim

        A_postinsert = sol_data['A_postinsert']
        S_Xf_full = sol_data['S_Xf']

        S_Xf_targ_inv = unc.S_XT_targ_inv @ A_postinsert
        M = S_Xf_targ_inv @ S_Xf_full

        # lam_max(M@M.T - I) + 1 == lam_max(M@M.T) == sigma_max(M)**2
        sigma_max = mat_norm2_leak(M)
        # Hybrid: k(sigma - 1) up to sigma = 10, logarithmic above (C1), k = 1/ln(a)
        a = jnp.sqrt(10.0)
        k = 1.0 / jnp.log(a)
        c_log = 9.0 + 10.0 * jnp.log(sigma_max / 10.0)
        return k * jnp.where(sigma_max <= 10.0, sigma_max - 1.0, c_log)


class TrueStatePerArcCovPropagator(TrueStateCovPropagator):
    """Per-arc true-state covariance ('cov_per_arc'): the recursive form -
    each arc propagates its own marginal covariance from the arc-initial one
    (subarc_cov_step), no lifted cross-arc blocks. Terminal constraint and
    initial state are inherited from the lifted class, so the two forms
    only differ in how P_Xf / P_control_fb are produced."""

    def propagate_cov(self, problem_def: ProblemDefinition, sol_data: dict) -> dict:
        dims = problem_def.dims
        unc = problem_def.uncertainty
        n, m = dims.state_dim, dims.control_dim

        U_arc_hst = sol_data['U_arc_hst'].reshape(dims.N_arcs, m)
        P_exe_arc_hst, _ = gates2Gexe_vmap(U_arc_hst, unc.gates)
        K_arc_hst, Hq_arc_hst = sol_data['K_arc_hst'], sol_data['Hq_arc_hst']
        A_hst, B_hst = sol_data['A_hst'], sol_data['B_hst']

        def arc_body(i, carry):
            P0_arc, P_control_arc_hst = carry
            K_arc = K_arc_hst[i]
            P_control_arc_hst = P_control_arc_hst.at[i].set(K_arc @ P0_arc @ K_arc.T)
            P_u_arc = unc.G_stoch + P_exe_arc_hst[i]

            def subarc_body(j, carry2):
                P_j, tau_j, gam_j = carry2
                return self.subarc_cov_step(A_hst[i, j], B_hst[i, j], Hq_arc_hst[i], K_arc, P_u_arc,
                                            P0_arc, P_j, tau_j, gam_j)

            P_end, _, _ = jax.lax.fori_loop(0, dims.N_subarcs, subarc_body, (P0_arc, P0_arc, jnp.zeros((n, m))))
            return P_end, P_control_arc_hst

        P_Xf, P_control_arc_hst = jax.lax.fori_loop(
            0, dims.N_arcs, arc_body, (self.init_error_state(problem_def), jnp.zeros((dims.N_arcs, m, m))))

        sol_data['P_Xf'] = P_Xf
        # Per-arc only (no cross-arc correlation tracked) -> block-diagonal.
        sol_data['P_control_fb'] = jax.scipy.linalg.block_diag(*P_control_arc_hst)
        return sol_data


class TrueStatePerArcSqrtCovPropagator(TrueStateSqrtCovPropagator):
    """Per-arc true-state square-root covariance ('cov_sqrt_per_arc'): each
    arc propagates the augmented sqrt z = [w_arc; x0_arc; x_j]
    (_augment_arc_initial / subarc_sqrt_step), then QR-compresses the x_j
    rows back to a square (n, n) factor - the next arc's S0. Terminal
    constraint and initial state are inherited from the lifted class."""

    def propagate_cov(self, problem_def: ProblemDefinition, sol_data: dict) -> dict:
        dims = problem_def.dims
        unc = problem_def.uncertainty
        n, m = dims.state_dim, dims.control_dim

        U_arc_hst = sol_data['U_arc_hst'].reshape(dims.N_arcs, m)
        _, S_exe_arc_hst = gates2Gexe_vmap(U_arc_hst, unc.gates)
        K_arc_hst, Hq_arc_hst = sol_data['K_arc_hst'], sol_data['Hq_arc_hst']
        A_hst, B_hst = sol_data['A_hst'], sol_data['B_hst']
        S_stoch = jnp.linalg.cholesky(unc.G_stoch, upper=False)

        def arc_body(i, carry):
            S0_arc, S_control_arc_hst = carry
            K_arc = K_arc_hst[i]
            S_control_arc_hst = S_control_arc_hst.at[i].set(K_arc @ S0_arc)
            # Square (m, m) noise factor: S_w @ S_w.T == G_stoch + G_exe_arc.
            S_w_arc = jnp.linalg.qr(jnp.block([[S_stoch, S_exe_arc_hst[i]]]).T, mode='r').T
            Saug = jax.lax.fori_loop(
                0, dims.N_subarcs,
                lambda j, S: self.subarc_sqrt_step(A_hst[i, j], B_hst[i, j], Hq_arc_hst[i], K_arc, S),
                self._augment_arc_initial(S0_arc, S_w_arc))
            # x_j rows are wide (n, m+2n) -> compress to the next arc's (n, n) S0.
            S0_next = jnp.linalg.qr(Saug[m + n:, :].T, mode='r').T
            return S0_next, S_control_arc_hst

        S_Xf, S_control_arc_hst = jax.lax.fori_loop(
            0, dims.N_arcs, arc_body, (self.init_error_state(problem_def), jnp.zeros((dims.N_arcs, m, n))))

        sol_data['S_Xf'] = S_Xf
        # Per-arc only (no cross-arc correlation tracked) -> block-diagonal.
        sol_data['S_control_fb'] = jax.scipy.linalg.block_diag(*S_control_arc_hst)
        return sol_data


TrueStateErrorPropagator.REPRS = {'cov': TrueStateCovPropagator, 'cov_sqrt': TrueStateSqrtCovPropagator,
                                  'cov_per_arc': TrueStatePerArcCovPropagator,
                                  'cov_sqrt_per_arc': TrueStatePerArcSqrtCovPropagator}
