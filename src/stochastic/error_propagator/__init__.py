from src.problem.problem_definition import ProblemDefinition

from .base import ErrorPropagator
from .estimated_state import (EstimatedStateCovPropagator, EstimatedStateErrorPropagator,
                              EstimatedStateSqrtCovPropagator)
from .true_state import (TrueStateCovPropagator, TrueStateErrorPropagator, TrueStatePerArcCovPropagator,
                         TrueStatePerArcSqrtCovPropagator, TrueStateSqrtCovPropagator)

# problem_type -> feedback family; each family's REPRS maps uncertainty_repr -> class.
ERROR_PROPAGATORS = {'true_state': TrueStateErrorPropagator, 'estimated_state': EstimatedStateErrorPropagator}


def build_error_propagator(problem_def: ProblemDefinition) -> ErrorPropagator:
    """The concrete ErrorPropagator for problem_def's problem_type + uncertainty_repr."""
    tg = problem_def.toggles
    family = ERROR_PROPAGATORS.get(tg.problem_type.lower())
    if family is None:
        raise ValueError(f"problem_type={tg.problem_type!r} has no error propagator - "
                         f"expected one of {list(ERROR_PROPAGATORS)}.")
    cls = family.REPRS.get(tg.uncertainty_repr.lower())
    if cls is None:
        raise ValueError(f"uncertainty_repr={tg.uncertainty_repr!r} isn't implemented for {tg.problem_type!r} - "
                         f"expected one of {list(family.REPRS)}.")
    return cls(problem_def)
