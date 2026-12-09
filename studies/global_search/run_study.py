# Global search - deterministic dV minima over a paired seed x sigma_u sweep.
#
# Cold-starts DeterministicTOP for every (seed, sigma_u) in SEEDS x SIGMAS, in
# parallel. Paired: one seed fixes alpha, beta and the control draw's
# direction, sigma_u only scales the control guess. Feasible solves are added
# to the scenario's pool, Results/<scenario>/deterministic_sol_pool/, exactly as
# dir_traj_opt.py adds them, unless they match an entry already there
# (POOL_RTOL/ATOL); nothing else is kept. Tasks already in the pool are
# skipped on a rerun (infeasible and duplicate ones are solved again). Once all
# solves are done, every pool entry without a data.h5 gets one (generate_data).
#
#     python studies/global_search/run_study.py

import os

# One thread per worker, set before jax loads: the workers use the cores.
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
os.environ['OMP_NUM_THREADS'] = '1'

import glob
import multiprocessing
import shutil
import sys
import tempfile

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.chdir(_REPO_ROOT)

import numpy as np

# ===== Study settings ================================================================
SCENARIO      = "L1_N-HO_to_L2_N-HO"
TOGGLES       = {'control_representation': 'cartesian', 'adaptive_mesh_type': 'fixed', 'integrator': 'heyoka'}
SEEDS         = range(1, 21)
SIGMAS        = 10 ** np.linspace(-4, -1, 7)
N_WORKERS     = 6
TIME_LIMIT    = 300.0   # s per solve
POOL_RTOL     = 1e-3    # a solve within these (np.allclose, every variable) of an
POOL_ATOL     = 1e-5    # existing pool entry is a duplicate and isn't added
SNOPT_OPTIONS = {'Problem Type': 'Minimize',
                 'Major optimality tolerance': 1e-5,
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

_W = {}   # per-worker problem + TOP, built once and reused for every task


def _init_worker():
    sys.stdout = open(os.devnull, 'w')
    import jax
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_platform_name', 'cpu')
    from src.optimization.trajectory_optimization_problem import DeterministicTOP
    from src.problem.problem_definition import Toggles, build_problem_def
    from src.utils.io import yaml_load
    _W['toggles'] = Toggles(problem_type='deterministic', **TOGGLES)
    _W['config'] = yaml_load(f"Scenarios/{SCENARIO}.yaml")
    _W['pd'] = build_problem_def(_W['config'], _W['toggles'])
    _W['top'] = DeterministicTOP(_W['pd'])


def _solve(task):
    """One cold start; a feasible one is saved into the pool. Returns a status line."""
    import jax
    from pyoptsparse.pySNOPT.pySNOPT import SNOPT
    from src.optimization.init_guess import random_init_guess
    from src.postprocess.detailed_trajectory import generate_detailed_data
    from src.problem.case_manifest import pool_dir, pool_entry_dir, write_case_yaml
    from src.utils.console import _final_major
    from src.utils.io import check_pool_hash, equivalent_pool_entry, save_solution

    seed, sigma = task
    top = _W['top']
    log_dir = tempfile.mkdtemp()
    try:
        top.control_sigma = sigma
        optprob, sens = top.to_pyoptsparse(random_init_guess(top.variables(), jax.random.PRNGKey(seed)))
        summary = os.path.join(log_dir, 'summary.out')
        x = SNOPT(options={**SNOPT_OPTIONS, 'Print file': os.path.join(log_dir, 'print.out'),
                           'Summary file': summary})(optprob, sens=sens, timeLimit=TIME_LIMIT).xStar
        if not str(_final_major(summary)[0]).startswith('('):
            return f"seed {seed}, sigma {sigma:.2e}: infeasible"
        duplicate = equivalent_pool_entry(pool_dir(SCENARIO), x, top, POOL_RTOL, POOL_ATOL)
        if duplicate:
            return f"seed {seed}, sigma {sigma:.2e}: same as {duplicate}"
        check_pool_hash(pool_dir(SCENARIO), _W['config'])
        dV = float(generate_detailed_data(_W['pd'], top, x)['Det']['dV_mean'])
        entry = pool_entry_dir(SCENARIO, dV, seed, sigma)
        os.makedirs(entry)
        save_solution(os.path.join(entry, 'sol.h5'), x, top)
        write_case_yaml(entry, SCENARIO, _W['toggles'])
        return f"seed {seed}, sigma {sigma:.2e}: dV {dV:.5f} km/s"
    except Exception as e:
        return f"seed {seed}, sigma {sigma:.2e}: {type(e).__name__}: {e}"
    finally:
        shutil.rmtree(log_dir, ignore_errors=True)


if __name__ == "__main__":
    from src.problem.case_manifest import pool_dir, pool_entry_id
    from src.utils.io import check_pool_hash, yaml_load

    check_pool_hash(pool_dir(SCENARIO), yaml_load(f"Scenarios/{SCENARIO}.yaml"))   # fail fast on a stale pool
    tasks = [(seed, float(sigma)) for seed in SEEDS for sigma in SIGMAS
             if not glob.glob(os.path.join(pool_dir(SCENARIO), f"dV*_{pool_entry_id(seed, sigma)}"))]
    print(f"{SCENARIO}: {len(tasks)} of {len(SEEDS) * len(SIGMAS)} solves to run on {N_WORKERS} workers")
    with multiprocessing.get_context('spawn').Pool(N_WORKERS, initializer=_init_worker) as pool:
        for i, status in enumerate(pool.imap_unordered(_solve, tasks), 1):
            print(f"  [{i}/{len(tasks)}] {status}")

    # data.h5 + Sys.mat for every pool entry still without one, once all solves are in
    from generate_data import generate_data
    from src.problem.case_manifest import load_case_spec
    from src.utils.io import load_solution
    missing = [d for d in sorted(glob.glob(os.path.join(pool_dir(SCENARIO), 'dV*')))
               if not os.path.exists(os.path.join(d, 'data.h5'))]
    print(f"\ngenerating data for {len(missing)} pool entries")
    for d in missing:
        _, toggles = load_case_spec(d)
        generate_data(load_solution(os.path.join(d, 'sol.h5')), SCENARIO, toggles, d, solve_stats=False)
