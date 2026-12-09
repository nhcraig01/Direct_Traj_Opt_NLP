"""ControlRepresentation hierarchy - 07b_control_representation.puml (tbd).

ControlRepresentation <|-- CartesianControl   (control_representation == 'cartesian')
ControlRepresentation <|-- RegularizedControl (control_representation == 'regularized')

Owns everything that differs between representations so DeterministicTOP/
StochasticTOP can stay branch-free regardless of which one is active - how
the control optimization variable is interpreted, the cartesian conversion
needed before dynamics propagation, the control-sensitivity jacobian
(identity for cartesian, non-trivial for regularized - feeds into both gain
parameterization and error propagation via sol_data['Hq_arc_hst'], never by
mutating B_hst/B_arc_hst in place), and the objective/constraint control-norm
terms (deterministic-only and stochastic).

There is exactly ONE control optimization variable, always named
'control_arc_hst', whatever units the active representation works in - no
per-representation variable names, so nothing downstream has to case-switch
to find it. TOP.evaluate() converts it once, at the top of the run, into
sol_data['U_arc_hst'] (physical cartesian thrust) via to_cartesian(); every
physically-cartesian consumer downstream - dynamics integration,
gates2Gexe's execution-error model, dV accounting, spherical plotting -
reads that derived key and never needs to know which representation
produced it.

ErrorPropagator is deliberately decoupled from this: it just stashes the
whole-trajectory feedback-command dispersion in whichever form is natural for
it - P_control_fb (covariance) or S_control_fb (sqrt factor, with
S @ S.T == P), row block i = arc i - and the bound methods below consume it.
Nothing in the propagator hierarchy knows about control representation or
quantile levels, and nothing here needs an ErrorPropagator instance.
"""

import jax
import jax.numpy as jnp
from jax import Array

from src.problem.data_structures import OptimizationVariable
from src.problem.problem_definition import ProblemDefinition
from src.utils.math_utils import (
    U_cart_to_U_reg_vmap, U_reg_to_U_cart, U_reg_to_U_cart_vmap,
    chi2_inv_cdf_vmap, mat_lmax_vmap, mat_norm2_leak, patnaik_rho_nu_from_cov_vmap,
)


def _arc_blocks(problem_def: ProblemDefinition, M: Array) -> Array:
    """Per-arc (m, ...) row blocks of a trajectory-wide control matrix.

    Every stochastic propagator hands back a whole-trajectory object -
    P_control_fb (N_arcs*m square) or S_control_fb (N_arcs*m rows) - whose
    per-arc content lives in row block i. For P the diagonal block (i, i) is
    that arc's own covariance; for S row block i is its sqrt factor. Both are
    what the per-arc control-norm constraint wants."""
    dims = problem_def.dims
    m, N = dims.control_dim, dims.N_arcs
    rows = M.reshape(N, m, M.shape[-1])
    if M.shape[0] == M.shape[-1] and M.shape[-1] == N * m:
        return jax.vmap(lambda i, blk: jax.lax.dynamic_slice(blk, (0, i * m), (m, m)),
                        in_axes=(0, 0))(jnp.arange(N), rows)
    return rows


class ControlRepresentation:
    """+variables(problem_def, scale) : list[OptimizationVariable]
    +to_cartesian(problem_def, U_repr_flat) : array
    +from_cartesian(problem_def, U_cart_flat) : array
    +control_jacobian_hst(problem_def, sol_data) : array
    +control_norm_term(problem_def, sol_data) : array
    +stochastic_objective_term(problem_def, sol_data, error_propagator) : array
    +stochastic_constraint_term(problem_def, sol_data, error_propagator) : array

    `scale` on variables() is the initial-guess std-dev multiplier - 1e-1 for
    DeterministicTOP, 1e0 for StochasticTOP, matching the existing (working)
    values for 'cartesian' today; not representation-dependent, so it's an
    argument here rather than baked into each subclass.
    """

    def variables(self, problem_def: ProblemDefinition, scale: float) -> list[OptimizationVariable]:
        """The random guess is drawn in cartesian and mapped in via from_cartesian()."""
        dims = problem_def.dims
        U_size = dims.control_dim * dims.N_arcs
        return [
            OptimizationVariable(
                name='control_arc_hst', size=U_size,
                lower=-jnp.ones(U_size), upper=jnp.ones(U_size), value=jnp.zeros(U_size),
                guess_fn=lambda key, prior: self.from_cartesian(
                    problem_def, jnp.sqrt(scale) * jax.random.normal(key, shape=(U_size,))),
            ),
        ]

    def to_cartesian(self, problem_def: ProblemDefinition, U_repr_flat: Array) -> Array:
        raise NotImplementedError

    def from_cartesian(self, problem_def: ProblemDefinition, U_cart_flat: Array) -> Array:
        """Inverse of to_cartesian() - for initial guesses / hot starts, which
        are always given in cartesian."""
        raise NotImplementedError

    def to_cartesian_single(self, problem_def: ProblemDefinition, U_repr_vec: Array) -> Array:
        """Single-arc, non-batched sibling of to_cartesian() - for MC-trial
        code, which operates per-arc in an unrolled Python loop rather than
        on the full (N_arcs, control_dim) array."""
        raise NotImplementedError

    def control_jacobian_hst(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        raise NotImplementedError

    def control_jacobian_single(self, problem_def: ProblemDefinition, U_repr_vec: Array) -> Array:
        """Single-arc, non-batched sibling of control_jacobian_hst() - for
        MC-trial code (the per-trial EKF's Hq_arc, evaluated at the fixed
        mean regularized command, identical to what control_jacobian_hst()
        computes for that same arc during optimization/deterministic
        propagation)."""
        raise NotImplementedError

    def control_norm_term(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        """Deterministic-only nominal control-norm term (length N_arcs) -
        consumed by ControlNormConstraint/objective() when there's no
        ErrorPropagator (plain DeterministicTOP)."""
        raise NotImplementedError

    def stochastic_objective(self, problem_def: ProblemDefinition, sol_data: dict,
                             weights: Array) -> float:
        """Scalar 99%-quantile dV over the whole transfer, weighting each
        arc's contribution by weights[i] (arc lengths for the optimization
        objective, dimensional U_acc/mass*dt*Vs for a reported dV_99).

        Returns a scalar rather than a per-arc array because the weighting
        has to happen inside the quantile for representations that combine
        arcs distributionally - see RegularizedControl."""
        raise NotImplementedError

    def stochastic_constraint_term(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        """Per-arc term (length N_arcs) for ControlNormConstraint's 99.9%
        quantile control-norm bound. Stays per-arc - thruster saturation is
        inherently an per-arc limit, not something to combine across arcs."""
        raise NotImplementedError


class CartesianControl(ControlRepresentation):
    """Direct thrust-vector optimization ('cartesian'). Nominal control-norm
    and stochastic TCM-dispersion terms combine additively - valid here
    because the stochastic TCM is zero-mean and adds linearly to the nominal
    thrust vector before the (separately handled) norm is taken."""

    def to_cartesian(self, problem_def: ProblemDefinition, U_repr_flat: Array) -> Array:
        return U_repr_flat

    def from_cartesian(self, problem_def: ProblemDefinition, U_cart_flat: Array) -> Array:
        return U_cart_flat

    def to_cartesian_single(self, problem_def: ProblemDefinition, U_repr_vec: Array) -> Array:
        return U_repr_vec

    def control_jacobian_hst(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        dims = problem_def.dims
        return jnp.broadcast_to(jnp.eye(dims.control_dim), (dims.N_arcs, dims.control_dim, dims.control_dim))

    def control_jacobian_single(self, problem_def: ProblemDefinition, U_repr_vec: Array) -> Array:
        return jnp.eye(problem_def.dims.control_dim)

    def control_norm_term(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        dims = problem_def.dims
        eps = 1e-12
        control_arc_hst = sol_data['control_arc_hst'].reshape(dims.N_arcs, dims.control_dim)
        return jnp.sqrt(control_arc_hst[:, 0] ** 2 + control_arc_hst[:, 1] ** 2
                        + control_arc_hst[:, 2] ** 2 + eps)

    @staticmethod
    def _control_dispersion(problem_def: ProblemDefinition, sol_data: dict) -> Array:
        """Per-arc sqrt(lambda_max(P_control)) - the max-direction 1-sigma
        feedback-command magnitude. Taken as sigma_max straight off a sqrt
        factor when the propagator supplied one (no squaring of the
        condition number), else from the covariance."""
        if 'S_control_fb' in sol_data:
            return jax.vmap(mat_norm2_leak)(_arc_blocks(problem_def, sol_data['S_control_fb']))
        return jnp.sqrt(mat_lmax_vmap(_arc_blocks(problem_def, sol_data['P_control_fb'])))

    def stochastic_objective(self, problem_def: ProblemDefinition, sol_data: dict,
                             weights: Array) -> float:
        # No distributional object to combine here (the bound is a norm plus
        # a scaled dispersion, not a quadratic form), so arcs stay summed
        # independently - the weighted sum of per-arc bounds, as before.
        unc = problem_def.uncertainty
        per_arc = self.control_norm_term(problem_def, sol_data) + \
            unc.mx_dV_bound * self._control_dispersion(problem_def, sol_data)
        return per_arc @ weights

    def stochastic_constraint_term(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        unc = problem_def.uncertainty
        return self.control_norm_term(problem_def, sol_data) + \
            unc.mx_tcm_bound * self._control_dispersion(problem_def, sol_data)


class RegularizedControl(ControlRepresentation):
    """Regularized-thrust optimization ('regularized').

    STATUS: works for deterministic problems. For stochastic problems it runs
    but is UNVERIFIED - current research, treat results with care.

    The nominal command
    and stochastic TCM dispersion do NOT combine additively here - the
    physical quantity of interest (||U_cart||) is the quadratic form q^T q of
    the total (non-central) regularized command, so mean and dispersion are
    combined via the Patnaik/scaled-chi-squared quantile fit (see
    math_utils.patnaik_rho_nu_from_cov), not added after the fact.

    Both the constraint and the objective are per-arc quantiles, the
    objective simply weighted and summed - the same formulation for every
    error propagator, lifted or not. (The objective returns a scalar and
    takes its weights as an argument so a joint, all-arcs-at-once quantile
    using the lifted propagators' cross-arc blocks of P_control_fb can drop
    in later without touching callers.)

    Works from either dispersion form the propagators supply - the Patnaik
    fit needs tr(P), tr(P^2) and q^T P q, all of which come from the compact
    (m, m) P, so a sqrt factor is simply squared up first (free at control
    dimension).
    """

    def to_cartesian(self, problem_def: ProblemDefinition, U_repr_flat: Array) -> Array:
        dims = problem_def.dims
        U_reg_arc_hst = U_repr_flat.reshape(dims.N_arcs, dims.control_dim)
        return U_reg_to_U_cart_vmap(U_reg_arc_hst).flatten()

    def from_cartesian(self, problem_def: ProblemDefinition, U_cart_flat: Array) -> Array:
        dims = problem_def.dims
        return U_cart_to_U_reg_vmap(U_cart_flat.reshape(dims.N_arcs, dims.control_dim)).flatten()

    def to_cartesian_single(self, problem_def: ProblemDefinition, U_repr_vec: Array) -> Array:
        return U_reg_to_U_cart(U_repr_vec)

    def control_jacobian_hst(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        dims = problem_def.dims
        U_reg_arc_hst = sol_data['control_arc_hst'].reshape(dims.N_arcs, dims.control_dim)
        return jax.vmap(jax.jacfwd(U_reg_to_U_cart))(U_reg_arc_hst)

    def control_jacobian_single(self, problem_def: ProblemDefinition, U_repr_vec: Array) -> Array:
        return jax.jacfwd(U_reg_to_U_cart)(U_repr_vec)

    def control_norm_term(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        dims = problem_def.dims
        U_reg_arc_hst = sol_data['control_arc_hst'].reshape(dims.N_arcs, dims.control_dim)
        return jnp.sum(U_reg_arc_hst ** 2, axis=1)

    @staticmethod
    def _control_cov_arc_hst(problem_def: ProblemDefinition, sol_data: dict) -> Array:
        """Per-arc (m, m) feedback-command covariance, from whichever form
        the propagator supplied. Patnaik needs tr(P), tr(P^2) and q^T P q,
        all of which come from the compact P, so a sqrt factor is squared up
        here - cheap and no conditioning penalty at control dimension."""
        if 'S_control_fb' in sol_data:
            S = _arc_blocks(problem_def, sol_data['S_control_fb'])
            return jnp.einsum('aij,akj->aik', S, S)
        return _arc_blocks(problem_def, sol_data['P_control_fb'])

    def _quantile_term(self, problem_def: ProblemDefinition, sol_data: dict, p: float) -> Array:
        """Per-arc p-quantile of the total command's quadratic form."""
        dims = problem_def.dims
        q_bar_hst = sol_data['control_arc_hst'].reshape(dims.N_arcs, dims.control_dim)
        rho_hst, nu_hst = patnaik_rho_nu_from_cov_vmap(
            q_bar_hst, self._control_cov_arc_hst(problem_def, sol_data))
        return rho_hst * chi2_inv_cdf_vmap(nu_hst, p)

    def stochastic_objective(self, problem_def: ProblemDefinition, sol_data: dict,
                             weights: Array) -> float:
        """dV_99 as the weighted sum of per-arc 99% quantiles (a conservative
        bound - per-arc worst cases are added as if they co-occur)."""
        return self._quantile_term(problem_def, sol_data, p=0.99) @ weights

    def stochastic_constraint_term(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        return self._quantile_term(problem_def, sol_data, p=0.999)
