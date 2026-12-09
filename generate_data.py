"""Generate detailed-trajectory + Monte Carlo DATA for a solved case.

Second stage of the pipeline (solve -> generate -> plot). generate_data() is
handed a solution dict + the case.yaml toggles that go with it, rebuilds the
exact ProblemDefinition/StochasticTOP, replays the detailed deterministic
trajectory + orbit histories (src/postprocess/detailed_trajectory.py), runs the
Monte Carlo trials with the runner the feedback type implies, and writes the
grouped data.h5 + Sys.mat into case_dir for plot_traj.py / MATLAB.

It does no loading of its own - reading sol.h5/case.yaml off disk is the
caller's job (see __main__ below). That lets dir_traj_opt.py pass the solution
it already has in memory, solved or not, and lets a solution be run through a
DIFFERENT formulation's data generation (e.g. a true_state solution through the
estimated_state Monte Carlo) without staging files to match.

Fully OOP - no legacy code: the detailed generator, MC runners and results
writer all live in src/. The MC dispatch and measurement model are automatic,
reconstructed from case.yaml via StochasticTOP.

Run directly (edit the config block to pick a case) or call generate_data().
"""

import glob
import os
import sys

# Ensure the repo root (this script's directory) is on sys.path and is the cwd
# so scenario yamls resolve their data/... paths and Results/... reads/writes
# are root-relative.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.chdir(_REPO_ROOT)

import jax
jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platform_name', 'cpu')

from src.problem.case_manifest import case_dir as build_case_dir, load_case_spec, pool_dir
from src.postprocess.detailed_trajectory import generate_detailed_data
from src.utils.console import banner, saved, step
from src.utils.io import yaml_load, load_solution, save_results
from src.stochastic.mc_runner import EstimatedStateMCRunner, TrueStateMCRunner
from src.problem.problem_definition import Toggles, build_problem_def
from src.optimization.trajectory_optimization_problem import DeterministicTOP, StochasticTOP


def generate_data(xStar, scenario, toggles, case_dir, seed=0, solve_stats=True):
    """Propagate + run Monte Carlo for `xStar` under `toggles`, and write the
    grouped data.h5 + Sys.mat into case_dir.

    xStar/toggles are passed in rather than read from case_dir, so the solution
    need not be the one sitting in that directory. solve_stats as in
    save_results: True = the solve's logs are in case_dir, a path = they're
    there, False = NaN-fill (no solve logs for this solution).
    """
    problem_def = build_problem_def(yaml_load(f"Scenarios/{scenario}.yaml"), toggles)

    stochastic = toggles.stochastic
    top = StochasticTOP(problem_def) if stochastic else DeterministicTOP(problem_def)

    print("\n  generating data")
    with step("detailed trajectory", indent=4):
        data = generate_detailed_data(problem_def, top, xStar)

    if stochastic:
        det = data['Det']
        # Keyed on feedback only. A future representation-specific measurement
        # update (e.g. higher-order terms) would have to reach the MC runner too.
        runner_cls = EstimatedStateMCRunner if toggles.problem_type.lower() == 'estimated_state' else TrueStateMCRunner
        runner = runner_cls(problem_def, top._propagator, top._error_propagator, top._control_repr)
        data['MC_Runs'] = runner.run(det, seed=seed)  # prints its own progress bar

    # data.h5 + Sys.mat; the caller reports what was saved.
    save_results(case_dir, data, problem_def, solve_stats=solve_stats)
    return data


if __name__ == "__main__":

    # ===== Problem: locates Results/<scenario>/<case>/ (same names as dir_traj_opt.py).
    # The toggles used to rebuild the problem come from the case's case.yaml.
    Scenario = "L2_S-NRHO_to_L2_N-NRHO"
    Problem_Type = "deterministic"                    # deterministic | true_state | estimated_state
    Uncertainty_Repr = "cov"                       # cov | cov_sqrt | cov_per_arc | cov_sqrt_per_arc
    Measurements = ("range", "range-rate", "angles")   # estimated_state only
    # deterministic only: an entry in deterministic_sol_pool/, or "all" for every
    # entry that doesn't have a data.h5 yet
    Pool_Entry = "all"

    case_dirs = [build_case_dir(Scenario, Toggles(problem_type=Problem_Type, uncertainty_repr=Uncertainty_Repr,
                                                  measurements=Measurements))]
    pooled = Problem_Type == 'deterministic'
    if pooled and Pool_Entry == "all":
        case_dirs = [d for d in sorted(glob.glob(os.path.join(pool_dir(Scenario), 'dV*')))
                     if not os.path.exists(os.path.join(d, 'data.h5'))]
        print(f"{len(case_dirs)} pool entries without a data.h5")
    elif pooled:
        case_dirs = [os.path.join(pool_dir(Scenario), Pool_Entry)]

    # The reading lives here, not in generate_data().
    for case_dir in case_dirs:
        scenario_name, toggles = load_case_spec(case_dir)
        xStar = load_solution(os.path.join(case_dir, 'sol.h5'))
        banner(scenario_name, toggles, [('data', f"regenerating from {case_dir}/sol.h5")])
        generate_data(xStar, scenario_name, toggles, case_dir, solve_stats=not pooled)   # pool entries carry no logs
        saved(case_dir, ['data.h5', 'Sys.mat'])
