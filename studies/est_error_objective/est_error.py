# Terminal estimation-error objective term - kept in this study, not in src/.
#
# DetEstErrTOP is DeterministicTOP with the objective swapped for
#     J = (1 - nu) * J_dV / J_dV_ref + nu * J_est / J_est_ref
# where J_dV is the deterministic dV and J_est the terminal estimation-error
# trace below. Ptild depends only on the trajectory and measurements (not on
# gains), so no stochastic machinery is needed. The refs are both terms at the
# transfer's starting (dV-optimal) solution, fixed for its whole sweep.

import jax.numpy as jnp

from src.optimization.trajectory_optimization_problem import DeterministicTOP, _build_propagator
from src.stochastic.error_propagator import EstimatedStateCovPropagator


def J_est(problem_def, sol_data):
    """tr(W Ptild_N W^T), the terminal estimation-error covariance whitened by
    the target, W = S_targ^-1."""
    n = problem_def.dims.state_dim
    W = problem_def.uncertainty.S_XT_targ_inv

    if 'Paug_hst' in sol_data:                    # cov: Paug = [[Phat, Phattild], [., Ptild]]
        Ptild_arc_hst = sol_data['Paug_hst'][:, -1, n:, n:]
    else:                                         # cov_sqrt: rows [w; xhat_0; xtilde; xhat]
        Saug_arc_hst = sol_data['Saug_hst'][:, -1]
        m = Saug_arc_hst.shape[-1] - 3 * n
        Stild_arc_hst = Saug_arc_hst[:, m + n:m + 2 * n, :]
        Ptild_arc_hst = Stild_arc_hst @ Stild_arc_hst.transpose((0, 2, 1))

    cov_term = jnp.trace(W @ Ptild_arc_hst[:,:,:] @ W.T, axis1=-2, axis2=-1) @ sol_data['arc_length_hst']
    return cov_term


class DetEstErrTOP(DeterministicTOP):
    """DeterministicTOP + Ptild propagation, objective (1 - nu) J_det/ref + nu J_est/ref.
    Ptild comes from the estimated-state EKF recursion with K = 0 - its block
    doesn't depend on K. nu and the refs are plain attributes - set them
    before to_pyoptsparse()."""
    nu = 0.0
    J_fuel_ref = 1.0
    J_est_ref = 1.0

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
        return (1.0 - self.nu) * J_det / self.J_fuel_ref + self.nu * J_est(self._problem_def, sol_data) / self.J_est_ref

    def terms(self, x):
        """(J_det, J_est) at a point x."""
        inputs = {v.name: jnp.reshape(jnp.asarray(x.get(v.name, v.value)), (v.size,))
                  for v in self.variables()}
        inputs['U_arc_hst'] = self._control_repr.to_cartesian(self._problem_def, inputs['control_arc_hst'])
        sol_data = self.propagate(inputs)
        return DeterministicTOP.objective(self, sol_data), J_est(self._problem_def, sol_data)
