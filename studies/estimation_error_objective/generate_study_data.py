# data.h5 + Sys.mat for every solved nu in runs/<TAG>/, for the MATLAB study plots
# (Plotting/studies/estimation_error_objective/). Each nu_<nu>/ with a sol.h5 gets
# the detailed replay only - no Monte Carlo, so data.h5 has no /mc group - with
# the problem rebuilt from its own case.yaml.
#
#     python studies/estimation_error_objective/generate_study_data.py [TAG]

import glob
import os
import sys

_STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_STUDY_DIR))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.chdir(_REPO_ROOT)

import jax
jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platform_name', 'cpu')

from src.optimization.trajectory_optimization_problem import StochasticTOP
from src.postprocess.detailed_trajectory import generate_detailed_data
from src.problem.case_manifest import load_case_spec
from src.problem.problem_definition import build_problem_def
from src.utils.console import saved, step
from src.utils.io import load_solution, save_results, yaml_load

TAG = "NRHO_cov_sqrt"


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else TAG
    run_dirs = sorted(glob.glob(os.path.join(_STUDY_DIR, 'runs', tag, 'nu_*')),
                      key=lambda d: float(os.path.basename(d)[3:]))
    for run_dir in run_dirs:
        if not os.path.exists(os.path.join(run_dir, 'sol.h5')):
            print(f"\n##### {os.path.basename(run_dir)}: no sol.h5, skipping")
            continue
        print(f"\n##### {os.path.basename(run_dir)}")
        scenario, toggles = load_case_spec(run_dir)
        problem_def = build_problem_def(yaml_load(f"Scenarios/{scenario}.yaml"), toggles)
        top = StochasticTOP(problem_def)
        with step("detailed trajectory", indent=4):
            # deterministic-formulation solutions have no gain_weights: use the
            # defaults (Ptild and the trajectory don't depend on them)
            xStar = {v.name: v.value for v in top.variables()} | load_solution(os.path.join(run_dir, 'sol.h5'))
            data = generate_detailed_data(problem_def, top, xStar)
        save_results(run_dir, data, problem_def)
        saved(run_dir, ['data.h5', 'Sys.mat'])
