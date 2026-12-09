# Trade study - dV vs terminal estimation error, over a set of pool transfers.
#
# For each ENTRIES transfer in the scenario's deterministic solution pool, sweeps
#     J = (1 - nu) J_dV/J_dV_ref + nu J_est/J_est_ref        (see ../est_error.py)
# through NUS, each nu starting from the previous nu's solution and the first
# from the pool solution itself. The refs are both terms at that pool solution.
# Transfers run in parallel (one worker each); a transfer's nu sweep is serial.
# Per transfer, runs/<TAG>/<entry>/ gets refs.yaml and nu_<nu>/ with sol.h5,
# case.yaml, terms.yaml, data.h5 + Sys.mat (detailed replay, no MC). A transfer's
# folder is cleared when its sweep starts, so each sweep is fresh.
#
#     python studies/est_error_objective/homotopy/run_study.py

import os

# One thread per worker, set before jax loads: the workers use the cores.
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
os.environ['OMP_NUM_THREADS'] = '1'

import dataclasses
import multiprocessing
import shutil
import sys
import tempfile

_STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_STUDY_DIR)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.chdir(_REPO_ROOT)

import numpy as np

# ===== Study settings ================================================================
#   ENTRIES           pool entries (Results/<SCENARIO>/deterministic_sol_pool/<entry>) to sweep
#   TOGGLE_OVERRIDES  changes on top of the entries' toggles - must make it estimated_state
#   TAG               output folder, runs/<TAG>/
#   NUS               weights on the estimation term, solved in this order
SCENARIO         = "L2_S-NRHO_to_L2_N-NRHO"
ENTRIES          = ["dV0.41523_s2_sig1.00e-04",
                    "dV0.64320_s5_sig3.16e-03",
                    "dV0.52331_s1_sig1.00e-02",
                    "dV0.53989_s5_sig3.16e-04",
                    "dV0.16435_s8_sig1.00e-01",]
TOGGLE_OVERRIDES = {'problem_type': 'estimated_state',
                    'uncertainty_repr': 'cov',
                    'measurements': ('angles',),
                    'integrator': 'heyoka'}
TAG              = "NRHO_to_NRHO_ang_pool"
NUS              = np.linspace(0.0, 1.0, 26)
N_WORKERS        = 5
TIME_LIMIT       = None     # s per solve
SNOPT_OPTIONS = {'Major optimality tolerance': 1e-5,
                 'Major feasibility tolerance': 1e-6,
                 'Minor feasibility tolerance': 1e-6,
                 'Major iterations limit': 5000,
                 'Partial price': 1,
                 'Linesearch tolerance': .99,
                 'Function precision': 1e-10,
                 'Verify level': -1,
                 'Nonderivative linesearch': 1,
                 'Major step limit': 1e-2,
                 'Elastic weight': 1.e4,
                 'Hessian': 'limited memory'}
# =====================================================================================

OUT_DIR = os.path.join(_STUDY_DIR, 'runs', TAG)
_W = {}   # per-worker problem + replay TOP, built once and reused for every transfer


def _init_worker():
    sys.stdout = open(os.devnull, 'w')
    import jax
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_platform_name', 'cpu')
    from src.optimization.trajectory_optimization_problem import StochasticTOP
    from src.problem.case_manifest import load_case_spec, pool_dir
    from src.problem.problem_definition import build_problem_def
    from src.utils.io import yaml_load
    _, toggles = load_case_spec(os.path.join(pool_dir(SCENARIO), ENTRIES[0]))
    _W['toggles'] = dataclasses.replace(toggles, **TOGGLE_OVERRIDES)
    _W['pd'] = build_problem_def(yaml_load(f"Scenarios/{SCENARIO}.yaml"), _W['toggles'])
    _W['replay'] = StochasticTOP(_W['pd'])


def _sweep(entry):
    """One transfer's nu sweep. Returns its status lines."""
    import jax
    import yaml
    from pyoptsparse.pySNOPT.pySNOPT import SNOPT
    from studies.est_error_objective.est_error import DetEstErrTOP
    from src.optimization.init_guess import hot_start_init_guess
    from src.postprocess.detailed_trajectory import generate_detailed_data
    from src.problem.case_manifest import pool_dir, write_case_yaml
    from src.utils.io import parse_snopt_iterations, parse_snopt_stats, save_results, save_solution

    pd, replay = _W['pd'], _W['replay']
    entry_dir = os.path.join(OUT_DIR, entry)
    shutil.rmtree(entry_dir, ignore_errors=True)
    os.makedirs(entry_dir)
    lines = [entry]
    try:
        top = DetEstErrTOP(pd)
        terms = jax.jit(top.terms)
        x = hot_start_init_guess(os.path.join(pool_dir(SCENARIO), entry, 'sol.h5'), top)
        J_dV_ref, J_est_ref = (float(v) for v in terms(x))
        refs = {'entry': entry, 'J_fuel_ref': J_dV_ref, 'J_est_ref': J_est_ref}
        with open(os.path.join(entry_dir, 'refs.yaml'), 'w') as f:
            yaml.safe_dump(refs, f, sort_keys=False)

        for nu in NUS:
            run_dir = os.path.join(entry_dir, f"nu_{nu:g}")
            os.makedirs(run_dir)
            log_dir = tempfile.mkdtemp()
            summary = os.path.join(log_dir, 'summary.out')
            # Fresh TOP per nu: jax.jit(self.evaluate) caches on the bound method, and
            # reusing one TOP hands SNOPT a previous nu's objective with this nu's gradient.
            top = DetEstErrTOP(pd)
            top.nu, top.J_fuel_ref, top.J_est_ref = nu, J_dV_ref, J_est_ref
            optprob, sens = top.to_pyoptsparse(x)
            sol = SNOPT(options={**SNOPT_OPTIONS, 'Print file': os.path.join(log_dir, 'print.out'),
                                 'Summary file': summary})(optprob, sens=sens, timeLimit=TIME_LIMIT)
            stats = parse_snopt_stats(summary)
            it = parse_snopt_iterations(os.path.join(log_dir, 'print.out'))
            # last major, as SNOPT prints it - parentheses mean within tolerance
            feas, opt = (f"({it[k][-1]:.1E})" if it[met][-1] else f"{it[k][-1]:.1E}"
                         for k, met in (('feasibility', 'feasible_met'), ('optimality', 'optimal_met')))
            shutil.rmtree(log_dir, ignore_errors=True)
            x = sol.xStar   # next nu starts here

            save_solution(os.path.join(run_dir, 'sol.h5'), x, top)
            write_case_yaml(run_dir, SCENARIO, _W['toggles'])
            J_dV, J_e = (float(v) for v in terms(x))
            with open(os.path.join(run_dir, 'terms.yaml'), 'w') as f:
                yaml.safe_dump({'nu': float(nu), 'J_fuel': J_dV, 'J_est': J_e, **refs,
                                'f_star': stats.get('f_star'), 'majors': stats.get('major_iterations'),
                                'solve_time_s': stats.get('solve_time_s'),
                                'final_feas': feas, 'final_opt': opt}, f, sort_keys=False)
            xr = {v.name: v.value for v in replay.variables()} | x
            save_results(run_dir, generate_detailed_data(pd, replay, xr), pd, solve_stats=False)
            lines.append(f"    nu {nu:5.3f}: J_dV {J_dV:.5g}, J_est {J_e:.5g}, feas {feas}, "
                         f"{stats.get('major_iterations')} majors, {stats.get('solve_time_s')} s")
    except Exception as e:
        lines.append(f"    stopped: {type(e).__name__}: {e}")
    return '\n'.join(lines)


if __name__ == "__main__":
    from src.problem.case_manifest import pool_dir

    missing = [e for e in ENTRIES if not os.path.exists(os.path.join(pool_dir(SCENARIO), e, 'sol.h5'))]
    assert not missing, f"not in the {SCENARIO} pool: {missing}"
    assert TOGGLE_OVERRIDES.get('problem_type') == 'estimated_state', "J_est needs an estimated_state case"
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"{SCENARIO}: {len(ENTRIES)} transfers x {len(NUS)} nu on {N_WORKERS} workers -> {OUT_DIR}")
    with multiprocessing.get_context('spawn').Pool(N_WORKERS, initializer=_init_worker) as pool:
        for i, status in enumerate(pool.imap_unordered(_sweep, ENTRIES), 1):
            print(f"  [{i}/{len(ENTRIES)}] {status}")
