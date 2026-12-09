# Global search - dV vs terminal estimation error, over a seed x nu sweep.
#
# The deterministic global search (studies/global_search/) with the sigma_u axis
# swapped for nu: cold-starts every (seed, nu) in SEEDS x NUS, in parallel, on
#     J = (1 - nu) J_dV + nu J_est        (raw terms, see ../est_error.py)
# from random_init_guess(seed) with one fixed SIGMA_U - so a seed is the same
# initial guess at every nu (and the deterministic search's at that sigma_u).
# Feasible solves (SNOPT tolerance, or last major under FEAS_ACCEPT) go into runs/<TAG>/J<J>_s<seed>_nu<nu>/ (sol.h5, case.yaml,
# terms.yaml) unless they match any entry already there (POOL_RTOL/ATOL);
# nothing else is kept; a new entry also gets its detailed replay (data.h5 +
# Sys.mat, no Monte Carlo). Tasks already in runs/<TAG>/ are skipped on a rerun,
# and at the end any entry still without a data.h5 gets one.
#
#     python studies/est_error_objective/global_search/run_study.py

import os

# One thread per worker, set before jax loads: the workers use the cores.
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
os.environ['OMP_NUM_THREADS'] = '1'

import glob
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
SCENARIO      = "L2_S-NRHO_to_L2_N-NRHO"
TOGGLES       = {'problem_type': 'estimated_state', 'uncertainty_repr': 'cov',
                 'measurements': ('angles',),
                 'control_representation': 'cartesian', 
                 'adaptive_mesh_type': 'fixed',
                 'integrator': 'heyoka'}
TAG           = "NRHO_to_NRHO_ang_sum_obj"
SIGMA_U       = 1e-2
SEEDS         = range(1, 11)
NUS_K, NUS_P  = 10, 3                                     # count, power (1 = linear, higher = more bunched toward 1)
NUS           = 1 - (1 - np.linspace(0, 1, NUS_K))**NUS_P
N_WORKERS     = 6
TIME_LIMIT    = 600.0   # s per solve
FEAS_ACCEPT   = 1e-5    # also save a solve whose last major's feasibility (SNOPT's scaled value) is
                        # under this, e.g. stalled near convergence, oscillating about SNOPT's own 1e-6
POOL_RTOL     = 1e-3    # a solve within these (np.allclose, every variable) of an
POOL_ATOL     = 1e-5    # existing entry is a duplicate and isn't added
SNOPT_OPTIONS = {'Major optimality tolerance': 1e-5,      # as studies/global_search (cold starts)
                 'Major feasibility tolerance': 1e-6,
                 'Minor feasibility tolerance': 1e-6,
                 'Major iterations limit': 10000,
                 'Partial price': 1,
                 'Linesearch tolerance': .99,
                 'Function precision': 1e-10,
                 'Verify level': -1,
                 'Nonderivative linesearch': 1,
                 'Major step limit': 1e0,
                 'Hessian': 'Limited memory',
                 'Hessian frequency': 10}
# =====================================================================================

OUT_DIR = os.path.join(_STUDY_DIR, 'runs', TAG)
_W = {}   # per-worker problem + replay TOP, built once and reused for every task


def _entry_id(seed, nu):
    return f"s{seed}_nu{nu:.4f}"


def _init_worker():
    sys.stdout = open(os.devnull, 'w')
    import jax
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_platform_name', 'cpu')
    from src.optimization.trajectory_optimization_problem import StochasticTOP
    from src.problem.problem_definition import Toggles, build_problem_def
    from src.utils.io import yaml_load
    _W['toggles'] = Toggles(**TOGGLES)
    _W['config'] = yaml_load(f"Scenarios/{SCENARIO}.yaml")
    _W['pd'] = build_problem_def(_W['config'], _W['toggles'])
    _W['replay'] = StochasticTOP(_W['pd'])


def _solve(task):
    """One cold start; a feasible, new one is saved into OUT_DIR. Returns a status line."""
    import jax
    import yaml
    from pyoptsparse.pySNOPT.pySNOPT import SNOPT
    from studies.est_error_objective.est_error import DetEstErrTOP
    from src.optimization.init_guess import random_init_guess
    from src.problem.case_manifest import write_case_yaml
    from src.utils.io import (check_pool_hash, equivalent_pool_entry, parse_snopt_iterations,
                              parse_snopt_stats, save_results, save_solution)

    seed, nu = task
    name = f"seed {seed}, nu {nu:.4f}"
    log_dir = tempfile.mkdtemp()
    try:
        # Fresh TOP per task: jax.jit(self.evaluate) caches on the bound method (stale objective).
        top = DetEstErrTOP(_W['pd'])
        top.nu = nu                      # refs stay 1: raw terms
        top.control_sigma = SIGMA_U
        optprob, sens = top.to_pyoptsparse(random_init_guess(top.variables(), jax.random.PRNGKey(seed)))
        summary, printf = os.path.join(log_dir, 'summary.out'), os.path.join(log_dir, 'print.out')
        x = SNOPT(options={**SNOPT_OPTIONS, 'Print file': printf, 'Summary file': summary})(
            optprob, sens=sens, timeLimit=TIME_LIMIT).xStar
        stats = parse_snopt_stats(summary)
        it = parse_snopt_iterations(printf)
        if not (it['feasible_met'][-1] or it['feasibility'][-1] <= FEAS_ACCEPT):
            return (f"{name}: infeasible, feas {it['feasibility'][-1]:.1E}, "
                    f"INFO {stats.get('info_code')} ({stats.get('info_text')})")
        duplicate = equivalent_pool_entry(OUT_DIR, x, top, POOL_RTOL, POOL_ATOL)
        if duplicate:
            return f"{name}: same as {duplicate}"
        check_pool_hash(OUT_DIR, _W['config'])

        J_dV, J_e = (float(v) for v in jax.jit(top.terms)(x))
        J = (1 - nu) * J_dV + nu * J_e   # this nu's objective, names the entry
        data = _replay_data(x)
        dV = float(data['Det']['dV_mean'])
        entry = os.path.join(OUT_DIR, f"J{J:.5f}_{_entry_id(seed, nu)}")
        os.makedirs(entry)
        save_solution(os.path.join(entry, 'sol.h5'), x, top)
        save_results(entry, data, _W['pd'], solve_stats=False)
        write_case_yaml(entry, SCENARIO, _W['toggles'])
        # last major, as SNOPT prints it - parentheses mean within tolerance
        feas, opt = (f"({it[k][-1]:.1E})" if it[met][-1] else f"{it[k][-1]:.1E}"
                     for k, met in (('feasibility', 'feasible_met'), ('optimality', 'optimal_met')))
        with open(os.path.join(entry, 'terms.yaml'), 'w') as f:
            yaml.safe_dump({'seed': seed, 'nu': float(nu), 'sigma_u': float(SIGMA_U),
                            'J_fuel': J_dV, 'J_est': J_e, 'f_star': stats.get('f_star'),
                            'majors': stats.get('major_iterations'), 'solve_time_s': stats.get('solve_time_s'),
                            'final_feas': feas, 'final_opt': opt, 'info': stats.get('info_text')}, f, sort_keys=False)
        return f"{name}: J {J:.5f}, dV {dV:.5f} km/s, J_est {J_e:.5g}, opt {opt}, {stats.get('major_iterations')} majors"
    except Exception as e:
        return f"{name}: {type(e).__name__}: {e}"
    finally:
        shutil.rmtree(log_dir, ignore_errors=True)


def _replay_data(x):
    from src.postprocess.detailed_trajectory import generate_detailed_data
    replay = _W['replay']
    # deterministic solutions carry no gain_weights: defaults (Ptild doesn't use them)
    return generate_detailed_data(_W['pd'], replay, {v.name: v.value for v in replay.variables()} | x)


def _replay(entry):
    """data.h5 + Sys.mat for one entry. Returns a status line."""
    from src.utils.io import load_solution, save_results
    try:
        data = _replay_data(load_solution(os.path.join(entry, 'sol.h5')))
        save_results(entry, data, _W['pd'], solve_stats=False)
        return os.path.basename(entry)
    except Exception as e:
        return f"{os.path.basename(entry)}: {type(e).__name__}: {e}"


if __name__ == "__main__":
    from src.utils.io import check_pool_hash, yaml_load

    os.makedirs(OUT_DIR, exist_ok=True)
    check_pool_hash(OUT_DIR, yaml_load(f"Scenarios/{SCENARIO}.yaml"))   # fail fast on a stale folder
    tasks = [(seed, float(nu)) for seed in SEEDS for nu in NUS
             if not glob.glob(os.path.join(OUT_DIR, f"J*_{_entry_id(seed, nu)}"))]
    print(f"{SCENARIO}: {len(tasks)} of {len(SEEDS) * len(NUS)} solves to run on {N_WORKERS} workers -> {OUT_DIR}")
    with multiprocessing.get_context('spawn').Pool(N_WORKERS, initializer=_init_worker) as pool:
        for i, status in enumerate(pool.imap_unordered(_solve, tasks), 1):
            print(f"  [{i}/{len(tasks)}] {status}")

        # data.h5 + Sys.mat for any entry still without one (e.g. a crash mid-save)
        missing = [d for d in sorted(glob.glob(os.path.join(OUT_DIR, 'J*')))
                   if not os.path.exists(os.path.join(d, 'data.h5'))]
        print(f"\ngenerating data for {len(missing)} entries")
        for i, status in enumerate(pool.imap_unordered(_replay, missing), 1):
            print(f"  [{i}/{len(missing)}] {status}")
