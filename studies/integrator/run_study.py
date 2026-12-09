# Integrator trade study - heyoka vs diffrax inside real SNOPT solves.
#
# Each case is solved once per integrator, in its own subprocess, one after
# another (so timings don't compete):
#   - deterministic cold starts: the 3 study scenarios x seeds 1, 2
#   - true_state_sqrt, hot-started from the deterministic solution: NRHO, N-HO
#   - estimated_state_sqrt (range, range-rate, angles), hot-started: NRHO
#
# Per solve, a row in studies/integrator/results.h5: J*, majors, function calls,
# solve time, function time, per-call time, function share of the solve, final
# feasibility. Once both integrators have solved a case, a row in the
# 'comparison' group: the largest relative difference in each free-variable
# group, the J difference and the speedups. Solutions aren't kept - x* goes to
# a temporary file only until that comparison is made. Already-solved cases are
# skipped, so a rerun picks up where it stopped.
#
# Run one group at a time (det, tss, ess), several, or single case ids:
#     python studies/integrator/run_study.py det
#     python studies/integrator/run_study.py tss ess
#     python studies/integrator/run_study.py det_NRHO_s1
# With no arguments it runs the groups listed in RUN below (IDE run button).

import argparse
import os
import subprocess
import sys
import time

_STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_STUDY_DIR))   # studies/<study>/ -> repo root
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.chdir(_REPO_ROOT)

import h5py
import numpy as np

NRHO, NHO, LYAP = "L2_S-NRHO_to_L2_N-NRHO", "L1_N-HO_to_L2_N-HO", "L2_S-HO_to_L1_Lyap"
# Deterministic pool entry (Results/<scenario>/deterministic_sol_pool/) the 'hot' cases start from.
HOT_START_ENTRY = {NRHO: "dV0.53766_legacy", NHO: "dV0.25559_legacy"}
# case id -> (scenario, feedback type or None for deterministic, start: seed int or 'hot')
CASES = {
    'det_NRHO_s1': (NRHO, None, 1), 'det_NRHO_s2': (NRHO, None, 2),
    'det_NHO_s1':  (NHO,  None, 1), 'det_NHO_s2':  (NHO,  None, 2),
    'det_LYAP_s1': (LYAP, None, 1), 'det_LYAP_s2': (LYAP, None, 2),
    'tss_NRHO': (NRHO, 'true_state_sqrt', 'hot'),
    'tss_NHO':  (NHO,  'true_state_sqrt', 'hot'),
    'ess_NRHO': (NRHO, 'estimated_state_sqrt', 'hot'),
}
# Groups run when none are given on the command line, in this order.
RUN = ['det', 'tss', 'ess']

INTEGRATORS = ('diffrax', 'heyoka')
TIME_LIMIT = 1800.0   # s per solve
GROUPS = ('control_arc_hst', 'X0', 'Xf', 'alpha', 'beta', 'gain_weights')

RESULTS = os.path.join(_STUDY_DIR, 'results.h5')
TMP_DIR = os.path.join(_STUDY_DIR, '_tmp')
_STR = h5py.string_dtype('ascii', 64)
FIELDS = {'case': _STR, 'integrator': _STR, 'J': 'f8', 'majors': 'i8', 'func_calls': 'i8',
          'solve_time': 'f8', 'func_time': 'f8', 'ms_per_call': 'f8', 'func_frac': 'f8',
          'build_time': 'f8', 'final_feas': 'f8', 'info_code': 'i8'}
CMP_FIELDS = {'case': _STR, 'J_rel_diff': 'f8', 'speedup_solve': 'f8', 'speedup_per_call': 'f8',
              **{f'd_{g}': 'f8' for g in GROUPS}}


def append(group: str, fields: dict, row: dict):
    """One row onto a flat table (a resizable 1-D dataset per field) in results.h5."""
    with h5py.File(RESULTS, 'a') as f:
        g = f.require_group(group)
        for name, dtype in fields.items():
            if name not in g:
                g.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype)
            ds = g[name]
            ds.resize((ds.shape[0] + 1,))
            ds[-1] = row[name].encode() if dtype is _STR else row[name]


def done(group: str) -> set:
    if not os.path.exists(RESULTS):
        return set()
    with h5py.File(RESULTS, 'r') as f:
        if group not in f:
            return set()
        g = f[group]
        if 'integrator' in g:
            return {(c.decode(), i.decode()) for c, i in zip(g['case'][:], g['integrator'][:])}
        return {c.decode() for c in g['case'][:]}


def solve_case(case_id: str, integrator: str):
    import jax
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_platform_name', 'cpu')
    from pyoptsparse.pySNOPT.pySNOPT import SNOPT

    from src.optimization.init_guess import hot_start_init_guess, random_init_guess
    from src.optimization.trajectory_optimization_problem import DeterministicTOP, StochasticTOP
    from src.problem.problem_definition import Toggles, build_problem_def
    from src.utils.console import _final_major, banner, snopt_summary
    from src.utils.io import parse_snopt_stats, yaml_load

    scenario, feedback, start = CASES[case_id]
    deterministic = feedback is None
    run_dir = os.path.join(_STUDY_DIR, 'runs', case_id, integrator)
    os.makedirs(run_dir, exist_ok=True)
    summary_file = os.path.join(run_dir, 'SNOPT_summary.out')

    tg = Toggles(problem_type='deterministic' if deterministic else feedback.removesuffix('_sqrt'),
                 uncertainty_repr='cov_sqrt' if (feedback or '').endswith('_sqrt') else 'cov',
                 control_representation='cartesian',
                 measurements=('range', 'range-rate', 'angles'), gain_param_type='arc_lqr',
                 adaptive_mesh_type='fixed', integrator=integrator)
    banner(scenario, tg, [('case', case_id), ('integrator', integrator),
                          ('start', f"cold start, seed {start}" if start != 'hot' else 'hot start from deterministic')])

    pd = build_problem_def(yaml_load(f"Scenarios/{scenario}.yaml"), tg)
    top = DeterministicTOP(pd) if deterministic else StochasticTOP(pd)
    guess = random_init_guess(top.variables(), jax.random.PRNGKey(start if start != 'hot' else 1))
    if start == 'hot':
        guess = {**guess, **hot_start_init_guess(f"Results/{scenario}/deterministic_sol_pool/{HOT_START_ENTRY[scenario]}/sol.h5", top)}

    t0 = time.perf_counter()
    optprob, sens = top.to_pyoptsparse(guess)     # includes the first evaluation (and compile)
    build_time = time.perf_counter() - t0

    # Same options as dir_traj_opt.py
    SNOPT_Options = {'Major optimality tolerance': 1e-5 if deterministic else 1e-4,
            'Major feasibility tolerance': 1e-6, 'Minor feasibility tolerance': 1e-6,
            'Major iterations limit': 20000, 'Partial price': 1, 'Linesearch tolerance': .99,
            'Function precision': 1e-10, 'Verify level': -1, 'Nonderivative linesearch': 1,
            'Major step limit': 1e-2, 'Elastic weight': 1.e4, 'Hessian': 'limited memory',
            'Print file': os.path.join(run_dir, 'SNOPT_print.out'), 'Summary file': summary_file}
    top.progress.start()
    try:
        sol = SNOPT(options=SNOPT_Options)(optprob, sens=sens, timeLimit=TIME_LIMIT, storeSens=False)
    finally:
        top.progress.finish()
    stats = parse_snopt_stats(summary_file)
    snopt_summary(stats, summary_file)

    os.makedirs(TMP_DIR, exist_ok=True)
    np.savez(os.path.join(TMP_DIR, f"{case_id}_{integrator}.npz"),
             **{k: np.asarray(v) for k, v in sol.xStar.items()})

    feas, _ = _final_major(summary_file)
    func_time = stats['constraint_func_time_s'] + stats['objective_func_time_s']
    append('solves', FIELDS, {
        'case': case_id, 'integrator': integrator, 'J': stats['f_star'],
        'majors': stats['major_iterations'], 'func_calls': stats['user_func_calls'],
        'solve_time': stats['solve_time_s'], 'func_time': func_time,
        'ms_per_call': 1e3 * func_time / stats['user_func_calls'],
        'func_frac': func_time / stats['solve_time_s'], 'build_time': build_time,
        'final_feas': float(feas.strip('()')) if feas else np.nan, 'info_code': stats['info_code']})


def compare(case_id: str):
    """Largest relative difference per free-variable group between the two
    integrators' solutions, plus J difference and speedups; then drop the
    temporary solutions."""
    paths = {i: os.path.join(TMP_DIR, f"{case_id}_{i}.npz") for i in INTEGRATORS}
    x = {i: dict(np.load(p)) for i, p in paths.items()}
    with h5py.File(RESULTS, 'r') as f:
        g = f['solves']
        rows = {g['integrator'][k].decode(): k for k in range(g['case'].shape[0]) if g['case'][k].decode() == case_id}
        get = lambda field, i: float(g[field][rows[i]])
        row = {'case': case_id,
               'J_rel_diff': abs(get('J', 'heyoka') - get('J', 'diffrax')) / abs(get('J', 'diffrax')),
               'speedup_solve': get('solve_time', 'diffrax') / get('solve_time', 'heyoka'),
               'speedup_per_call': get('ms_per_call', 'diffrax') / get('ms_per_call', 'heyoka')}
    for grp in GROUPS:
        a, b = x['diffrax'].get(grp), x['heyoka'].get(grp)
        row[f'd_{grp}'] = (np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-300)) if a is not None else np.nan
    append('comparison', CMP_FIELDS, row)
    for p in paths.values():
        os.remove(p)
    print(f"\n##### {case_id}: J rel diff {row['J_rel_diff']:.2e}, solve {row['speedup_solve']:.1f}x, "
          f"per call {row['speedup_per_call']:.1f}x, controls rel diff {row['d_control_arc_hst']:.2e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('cases', nargs='*', default=RUN, help="groups (det, tss, ess) and/or case ids")
    parser.add_argument('--case', nargs=2, metavar=('CASE', 'INTEGRATOR'), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.case:
        solve_case(*args.case)
        sys.exit(0)

    # Expand group names (case-id prefixes) into their cases, keeping order.
    selected = []
    for name in args.cases:
        matches = [c for c in CASES if c == name or c.startswith(name + '_')]
        if not matches:
            sys.exit(f"unknown group or case '{name}' - groups: det, tss, ess; cases: {', '.join(CASES)}")
        selected += [c for c in matches if c not in selected]

    for case_id in selected:
        for integrator in INTEGRATORS:
            if (case_id, integrator) in done('solves'):
                continue
            print(f"\n##### {case_id} | {integrator}")
            ret = subprocess.run([sys.executable, os.path.abspath(__file__), '--case', case_id, integrator]).returncode
            if ret != 0:
                print(f"##### {case_id} | {integrator} FAILED (exit {ret}) - not recorded, rerun to retry")
        if case_id not in done('comparison') and all((case_id, i) in done('solves') for i in INTEGRATORS):
            compare(case_id)
