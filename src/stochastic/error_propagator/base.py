"""ErrorPropagator hierarchy.

Three methods, all called internally by each subclass rather than
orchestrated by StochasticTOP (keeps StochasticTOP.evaluate() branch-free):
  - init_error_state(): the internal initial condition fed into
    propagate_cov() - shape/meaning is private to the subclass (e.g.
    Phat_0 for TrueStateCovPropagator vs. the augmented Phat_0/Ptild_0
    block for a future EstimatedStateCovPropagator).
  - propagate_cov(): the main propagation loop, adding whatever covariance
    fields (P_X/S_X, P_control_fb/S_control_fb, ...) this subclass produces to sol_data.
  - terminal_constraint_value(): the c_P_Xf-style "is the final error
    within the target bound" constraint value. Lives here (rather than as
    a standalone Constraint operating generically on sol_data) because
    different representations may need genuinely different formulations -
    e.g. a future square-root propagator computing this directly from
    S_hst rather than reconstructing P_hst, for numerical conditioning. A
    StochasticTOP-level Constraint subclass still owns the name/size/bounds
    bookkeeping and just forwards sol_data here with zero reconstruction.
"""


from jax import Array

from src.problem.problem_definition import ProblemDefinition


class ErrorPropagator:
    """+init_error_state(problem_def) : array
    +propagate_cov(problem_def, sol_data) : dict
    +terminal_constraint_value(problem_def, sol_data) : array

    All subclasses share a uniform __init__(problem_def) so StochasticTOP can
    dispatch them by a single {name: cls} lookup with no per-type argument
    plumbing. Subclasses that need extra state (e.g. EstimatedStateCovPropagator
    building its MeasurementModel) construct it from problem_def alone; the
    ones that don't simply inherit this no-op.

    Control-dispersion contract: propagate_cov() stashes the WHOLE-trajectory
    covariance of the feedback command - covariance classes write
    P_control_fb (N_arcs*m, N_arcs*m), sqrt classes write S_control_fb
    (N_arcs*m, k) with S @ S.T == P. Row block i is arc i. Lifted classes
    carry the cross-arc blocks; per-arc/estimated classes fill it
    block-diagonally (no cross-arc correlation). ControlRepresentation forms
    its objective/constraint terms from it, so nothing here needs to know
    about control representation or quantile levels.
    """

    def __init__(self, problem_def: ProblemDefinition):
        pass

    def init_error_state(self, problem_def: ProblemDefinition) -> Array:
        raise NotImplementedError

    def propagate_cov(self, problem_def: ProblemDefinition, sol_data: dict) -> dict:
        raise NotImplementedError

    def terminal_constraint_value(self, problem_def: ProblemDefinition, sol_data: dict) -> Array:
        raise NotImplementedError
