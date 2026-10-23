# Trade study - fuel vs terminal estimation error, estimated-state feedback.
#
# Solves J = (1 - nu) J_fuel + nu J_est (see est_error.py) for each nu in NUS, on
# either formulation: 'stochastic' (EstErrTOP - gains, covariance constraint,
# stochastic dV) or 'deterministic' (DetEstErrTOP - deterministic dV, no gains).
# Every nu starts from the same point: HOT_START's sol.h5, with
# any variable it doesn't have (e.g. gain_weights) at its default from src.
# The refs are both terms evaluated at HOT_START (saved to runs/<TAG>/refs.yaml).
# Per nu, runs/<TAG>/nu_<nu>/ gets sol.h5, case.yaml, the SNOPT logs and
# terms.yaml. Every run starts by deleting runs/<TAG>/, so it's always a fresh sweep.
#
#     python studies/estimation_error_objective/run_study.py

import dataclasses
import os
import shutil
import sys

_STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_STUDY_DIR))
for p in (_REPO_ROOT, _STUDY_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(_REPO_ROOT)

import jax
jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platform_name', 'cpu')
import yaml
from pyoptsparse.pySNOPT.pySNOPT import SNOPT

from est_error import DetEstErrTOP, EstErrTOP
from src.optimization.init_guess import hot_start_init_guess
from src.problem.case_manifest import load_case_spec, write_case_yaml
from src.problem.problem_definition import build_problem_def
from src.utils.console import _final_major, banner, snopt_summary, step
from src.utils.io import SOLVE_LOG_NAMES, parse_snopt_stats, save_solution, yaml_load

# ===== Study settings ================================================================
#   HOT_START         case dir to start from - its case.yaml sets the toggles, its sol.h5 the start
#   TOGGLE_OVERRIDES  changes on top of HOT_START's toggles, e.g. {'adaptive_mesh_type': 'adaptive_fixedtof'}
#   TAG               output folder, runs/<TAG>/
#   NUS               weights on the estimation term, solved in this order
#   FORMULATION       'stochastic' (EstErrTOP) | 'deterministic' (DetEstErrTOP)
HOT_START        = "Results/L2_S-NRHO_to_L2_N-NRHO/deterministic"
TOGGLE_OVERRIDES = {'problem_type': 'estimated_state', 
                    'uncertainty_repr': 'cov_sqrt',
                    'measurements': ('range', 'range-rate', 'angles',),
                    'integrator': 'heyoka',}
TAG              = "NRHO_to_NRHO"
NUS              = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
FORMULATION      = 'stochastic'
TIME_LIMIT       = None     # s per solve
GENERATE_DATA    = False    # data.h5 + Sys.mat per nu (detailed replay + MC), for plotting
SNOPT_OPTIONS = {'Major optimality tolerance': 1e-5,
                 'Major feasibility tolerance': 1e-6,
                 'Minor feasibility tolerance': 1e-6,
                 'Major iterations limit': 20000,
                 'Partial price': 1,
                 'Linesearch tolerance': .99,
                 'Function precision': 1e-10,
                 'Verify level': -1,
                 'Nonderivative linesearch': 1,
                 'Major step limit': 1e-1,
                 'Elastic weight': 1.e4,
                 'Hessian': 'limited memory'}
# =====================================================================================


if __name__ == "__main__":
    scenario, toggles = load_case_spec(HOT_START)
    toggles = dataclasses.replace(toggles, **TOGGLE_OVERRIDES)
    assert toggles.problem_type == 'estimated_state', "J_est needs an estimated_state case"

    out_dir = os.path.join(_STUDY_DIR, 'runs', TAG)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)

    problem_def = build_problem_def(yaml_load(f"Scenarios/{scenario}.yaml"), toggles)
    TOP = {'stochastic': EstErrTOP, 'deterministic': DetEstErrTOP}[FORMULATION]
    top = TOP(problem_def)
    terms = jax.jit(top.terms)

    with step("initial guess"):
        x = hot_start_init_guess(os.path.join(HOT_START, 'sol.h5'), top.variables())

    with step("reference terms at the hot start", timed=True):
        J_fuel_ref, J_est_ref = terms(x)
    refs = {'formulation': FORMULATION, 'hot_start': HOT_START, 'J_fuel_ref': float(J_fuel_ref), 'J_est_ref': float(J_est_ref)}
    with open(os.path.join(out_dir, 'refs.yaml'), 'w') as f:
        yaml.safe_dump(refs, f, sort_keys=False)
    top.J_fuel_ref, top.J_est_ref = refs['J_fuel_ref'], refs['J_est_ref']
    print(f"  refs: J_fuel = {top.J_fuel_ref:.6g}, J_est = {top.J_est_ref:.6g}")

    for nu in NUS:
        run_dir = os.path.join(out_dir, f"nu_{nu:g}")
        sol_file = os.path.join(run_dir, 'sol.h5')
        os.makedirs(run_dir)
        summary_file = os.path.join(run_dir, SOLVE_LOG_NAMES['summary'])
        # Fresh TOP per nu: jax.jit(self.evaluate) caches on the bound method, and
        # reusing one TOP hands SNOPT a previous nu's objective with this nu's gradient.
        top = TOP(problem_def)
        top.nu = nu
        top.J_fuel_ref, top.J_est_ref = refs['J_fuel_ref'], refs['J_est_ref']
        banner(scenario, toggles, [('objective', f"(1 - nu) J_fuel + nu J_est, nu = {nu:g}"),
                                   ('start', HOT_START)])
        with step("building SNOPT problem", timed=True):
            optprob, sens = top.to_pyoptsparse(x)

        top.progress.start()
        try:
            sol = SNOPT(options={**SNOPT_OPTIONS,
                                 'Print file': os.path.join(run_dir, SOLVE_LOG_NAMES['print']),
                                 'Summary file': summary_file})(
                optprob, sens=sens, timeLimit=TIME_LIMIT, storeSens=False)
        finally:
            top.progress.finish()
        stats = parse_snopt_stats(summary_file)
        snopt_summary(stats, summary_file)

        save_solution(sol_file, sol.xStar)
        write_case_yaml(run_dir, scenario, toggles)

        J_fuel, J_e = terms(sol.xStar)
        feas, opt = _final_major(summary_file)
        with open(os.path.join(run_dir, 'terms.yaml'), 'w') as f:
            yaml.safe_dump({'nu': nu, 'J_fuel': float(J_fuel), 'J_est': float(J_e), **refs,
                            'f_star': stats.get('f_star'), 'majors': stats.get('major_iterations'),
                            'solve_time_s': stats.get('solve_time_s'),
                            'final_feas': feas, 'final_opt': opt}, f, sort_keys=False)

        if GENERATE_DATA:
            from generate_data import generate_data
            generate_data(sol.xStar, scenario, toggles, run_dir)

    # Summary -----------------------------------------------
    print(f"\n{'nu':>6} {'J_fuel':>12} {'J_est':>12} {'feas':>12} {'majors':>7} {'time [s]':>9}")
    for nu in NUS:
        tf = os.path.join(out_dir, f"nu_{nu:g}", 'terms.yaml')
        if os.path.exists(tf):
            with open(tf) as f:
                t = yaml.safe_load(f)
            print(f"{nu:6g} {t['J_fuel']:12.6g} {t['J_est']:12.6g} {str(t['final_feas']):>12} "
                  f"{t['majors']!s:>7} {t['solve_time_s']!s:>9}")
