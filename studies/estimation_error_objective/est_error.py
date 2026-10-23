# Terminal estimation-error objective term - kept in this study, not in src/.
#
# EstErrTOP is StochasticTOP with the objective swapped for
#     J = (1 - nu) * J_fuel + nu * J_est
# where J_fuel is the usual stochastic objective and J_est the integrated
# estimation-error trace below. DetEstErrTOP is the same trade on a
# deterministic problem: J_fuel is the deterministic dV, and there are no gains
# or covariance constraint (Ptild doesn't depend on either).

import jax
import jax.numpy as jnp

from src.optimization.trajectory_optimization_problem import DeterministicTOP, StochasticTOP, _build_propagator
from src.stochastic.error_propagator import EstimatedStateCovPropagator


def terminal_est_error_cov(problem_def, sol_data):
    """Ptild_f, the terminal estimation-error covariance, from either
    estimated-state propagator."""


def J_est(problem_def, sol_data):
    """sum_i tr(W Ptild_i W^T)/n * dt_i over arc ends, W = target whitening."""
    n = problem_def.dims.state_dim
    W = problem_def.uncertainty.S_XT_targ_inv

    if 'Paug_hst' in sol_data:                    # cov: Paug = [[Phat, Phattild], [., Ptild]]
        Ptild_arc_hst = sol_data['Paug_hst'][:, -1, n:, n:]
    else:                                         # cov_sqrt: rows [w; xhat_0; xtilde; xhat]
        Saug_arc_hst = sol_data['Saug_hst'][:, -1]
        m = Saug_arc_hst.shape[-1] - 3 * n
        Stild_arc_hst = Saug_arc_hst[:, m + n:m + 2 * n, :]
        Ptild_arc_hst = Stild_arc_hst @ Stild_arc_hst.transpose((0, 2, 1))

    cov_term = jnp.trace(W @ Ptild_arc_hst @ W.T, axis1=-2, axis2=-1)
    return cov_term @ sol_data['arc_length_hst']



class EstErrTOP(StochasticTOP):
    """StochasticTOP with the weighted fuel / estimation-error objective.
    nu and the two refs are plain attributes - set them before to_pyoptsparse()."""
    nu = 0.0

    def objective(self, sol_data):
        J_fuel = super().objective(sol_data)
        J_e = J_est(self._problem_def, sol_data)
        return (1.0 - self.nu) * J_fuel + self.nu * J_e

    def terms(self, x):
        """(J_fuel, J_est) at a point x - evaluate()'s pipeline, without the
        constraints or progress print."""
        inputs = {v.name: jnp.reshape(jnp.asarray(x.get(v.name, v.value)), (v.size,))
                  for v in self.variables()}
        inputs['U_arc_hst'] = self._control_repr.to_cartesian(self._problem_def, inputs['control_arc_hst'])
        sol_data = self.propagate(inputs)
        sol_data['Hq_arc_hst'] = self._control_repr.control_jacobian_hst(self._problem_def, sol_data)
        sol_data = self._gain_param.compute_gains(self._problem_def, sol_data)
        sol_data = self._error_propagator.propagate_cov(self._problem_def, sol_data)
        return StochasticTOP.objective(self, sol_data), J_est(self._problem_def, sol_data)


class DetEstErrTOP(DeterministicTOP):
    """DeterministicTOP + Ptild propagation, objective (1 - nu) J_det + nu J_est.
    Ptild comes from the estimated-state EKF recursion with K = 0 - its block
    doesn't depend on K, so J_est matches EstErrTOP's on the same trajectory."""
    nu = 0.0

    def __init__(self, problem_def):
        super().__init__(problem_def)
        self._propagator = _build_propagator(problem_def, sensitivities=True)
        self._est = EstimatedStateCovPropagator(problem_def)

    def propagate(self, sol_data):
        pd = self._problem_def
        dims = pd.dims
        sol_data = super().propagate(sol_data)
        sol_data['Hq_arc_hst'] = self._control_repr.control_jacobian_hst(pd, sol_data)
        sol_data['K_arc_hst'] = jnp.zeros((dims.N_arcs, dims.control_dim, dims.state_dim))
        return self._est.propagate_cov(pd, sol_data)

    def objective(self, sol_data):
        J_det = DeterministicTOP.objective(self, sol_data)
        return (1.0 - self.nu) * J_det + self.nu * J_est(self._problem_def, sol_data)

    def terms(self, x):
        """(J_det, J_est) at a point x."""
        inputs = {v.name: jnp.reshape(jnp.asarray(x.get(v.name, v.value)), (v.size,))
                  for v in self.variables()}
        inputs['U_arc_hst'] = self._control_repr.to_cartesian(self._problem_def, inputs['control_arc_hst'])
        sol_data = self.propagate(inputs)
        return DeterministicTOP.objective(self, sol_data), J_est(self._problem_def, sol_data)
