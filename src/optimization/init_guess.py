"""Initial-guess generation - standalone module, independent of any
TrajectoryOptimizationProblem subclass.

Each OptimizationVariable carries its own random-guess policy as `guess_fn`
((PRNGKey, prior-guesses dict) -> Array), defined alongside the variable itself
in variables() - adding a new variable never requires touching this module.
Variables with `guess_fn is None` simply keep variables()'s default `value`.
guess_fn may read an earlier variable's already-resolved guess out of the
second arg (e.g. X0 derived from alpha) - only earlier ones, since the dict
fills in list order, so variables() must order accordingly. The resulting
override dicts are consumed by to_pyoptsparse(init_guess) via
init_guess.get(v.name, v.value), so hot-starting a stochastic problem from a
deterministic solution (or vice versa) is just a matter of which override
dict gets passed in - variables() never changes.
"""

import h5py
import jax
import jax.numpy as jnp
from jax import Array

from src.problem.data_structures import OptimizationVariable


def random_init_guess(variables: list[OptimizationVariable], key: Array) -> dict[str, Array]:
    """Apply each variable's `guess_fn` (if any) to its own split of `key`, plus
    the guesses resolved so far (for cross-variable dependencies)."""
    keys = jax.random.split(key, len(variables))

    init_guess = {}
    for v, k in zip(variables, keys):
        if v.guess_fn is not None:
            init_guess[v.name] = v.guess_fn(k, init_guess)

    return init_guess


def hot_start_init_guess(path: str, top) -> dict[str, Array]:
    """Load an override dict from a previously saved solution (sol.h5, see
    src.utils.io.save_solution).

    The saved cartesian U_arc_hst is converted to top's control
    representation. Only entries whose name matches one of top's variables
    are kept, so a deterministic solution can hot-start a stochastic problem -
    extra variables like gain_weights simply fall back to variables()'s
    default value.
    """
    names = {v.name for v in top.variables()}
    with h5py.File(path, "r") as f:
        saved = {name: jnp.asarray(f[name][:]) for name in f.keys()}
    return {k: v for k, v in top.native_solution(saved).items() if k in names}
