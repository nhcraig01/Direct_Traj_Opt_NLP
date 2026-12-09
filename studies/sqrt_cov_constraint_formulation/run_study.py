# Trade study - formulation of the sqrt-form terminal covariance constraint.
#
# For one scenario at a time, solves the true_state_sqrt problem with the
# terminal covariance constraint c_P_Xf written as
#     'log':  k * ln(sigma_max)        'lin':  k * (sigma_max - 1)
#     'hyb':  lin up to sigma_max = HYB_SWITCH, log above (C1)
# with k = 1/ln(a) over a grid of bases a, plus one classical full-covariance
# true_state 'baseline' (its unpatched log10(lam_max + 1) == 2*log10(sigma_max),
# i.e. the same scale as a = sqrt(10)). Every solve appends one row to
# studies/sqrt_cov_constraint_formulation/results.h5; cases already in the file are skipped,
# so scenarios can be run (or re-run after a crash) one at a time:
#
#     python studies/sqrt_cov_constraint_formulation/run_study.py L2_S-NRHO_to_L2_N-NRHO
#
# Each case runs in its own subprocess, so JAX/heyoka state and the constraint
# patch never carry between cases. Per run, runs/<scenario>/<shape>_a<a>/ keeps
# sol.h5 + case.yaml + SNOPT's print/summary; data.h5 is deleted once the KL
# divergence has been taken from it (generate_data regenerates it from sol.h5).

import argparse
import os
import subprocess
import sys

_STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_STUDY_DIR))   # studies/<study>/ -> repo root
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.chdir(_REPO_ROOT)

import h5py
import numpy as np

# Scenarios run, in order, when none are given on the command line (IDE run button).
SCENARIOS = ["L2_S-NRHO_to_L2_N-NRHO", "L1_N-HO_to_L2_N-HO", "L2_S-HO_to_L1_Lyap"]
# Deterministic pool entry (Results/<scenario>/deterministic_sol_pool/) each scenario hot-starts from.
HOT_START_ENTRY = {"L2_S-NRHO_to_L2_N-NRHO": "dV0.53766_legacy",
                   "L1_N-HO_to_L2_N-HO":     "dV0.25559_legacy",
                   "L2_S-HO_to_L1_Lyap":     "dV0.30390_legacy"}

# Bases a (scale k = 1/ln(a)): a fine mesh from 1.25 to 4, spaced roughly
# evenly in k (4.48 down to 0.72) around e and sqrt(10), plus the tails.
BASES = {'1.25': 1.25, '1.5': 1.5, '1.75': 1.75, '2': 2.0, '2.25': 2.25, '2.5': 2.5,
         'e': np.e, '3': 3.0, 'sqrt10': np.sqrt(10.0), '3.5': 3.5, '4': 4.0,
         '5': 5.0, '10': 10.0, '20': 20.0, '100': 100.0, '1000': 1000.0}
SHAPES = ('log', 'lin', 'hyb')
HYB_SWITCH = 10.0  # 'hyb': linear for sigma_max <= HYB_SWITCH, logarithmic above (C1)
CASES = [('baseline', 'sqrt10')] + [(shape, a) for shape in SHAPES for a in BASES]
TIME_LIMIT = 500.0  # s per solve
# (scenario, shape, a label) cases to leave out of a run, e.g. a solve that
# crawls without converging. Not recorded, so removing an entry reruns it.
SKIP = set()

RESULTS = os.path.join(_STUDY_DIR, 'results.h5')
_STR = h5py.string_dtype('ascii', 64)
FIELDS = {'scenario': _STR, 'shape': _STR, 'a': 'f8', 'k': 'f8',
          'majors': 'i8', 'func_calls': 'i8', 'solve_time': 'f8', 'J': 'f8', 'KL': 'f8',
          'feasible': 'i8', 'final_feas': 'f8'}


def run_dir_of(scenario: str, shape: str, a: float) -> str:
    a_label = next(lbl for lbl, val in BASES.items() if np.isclose(val, a))
    return os.path.join(_STUDY_DIR, 'runs', scenario, f'{shape}_a{a_label}')


def feasibility_flag(summary_file: str) -> dict:
    """Final feasibility off SNOPT's last major line, and whether SNOPT itself
    marked it within tolerance (printed in parentheses). Flags runs that ended
    infeasible - J and KL from those aren't comparable to the rest."""
    from src.utils.console import _final_major
    feas, _ = _final_major(summary_file)
    if feas is None:
        return {'feasible': 0, 'final_feas': np.nan}
    return {'feasible': int(feas.startswith('(')), 'final_feas': float(feas.strip('()'))}


def done_cases() -> set:
    if not os.path.exists(RESULTS):
        return set()
    with h5py.File(RESULTS, 'r') as f:
        return {(s.decode(), sh.decode(), round(float(a), 10))
                for s, sh, a in zip(f['scenario'][:], f['shape'][:], f['a'][:])}


def append_row(row: dict):
    """One row onto results.h5's flat table - a resizable 1-D dataset per field."""
    with h5py.File(RESULTS, 'a') as f:
        n = f['J'].shape[0] if 'J' in f else 0
        for name, dtype in FIELDS.items():
            if name not in f:
                f.create_dataset(name, shape=(n,), maxshape=(None,), dtype=dtype)
                if n and name in ('feasible', 'final_feas'):
                    # Added after rows already existed - backfill from each
                    # row's own SNOPT summary, which every run dir keeps.
                    for i in range(n):
                        rd = run_dir_of(f['scenario'][i].decode(), f['shape'][i].decode(), f['a'][i])
                        f[name][i] = feasibility_flag(os.path.join(rd, 'SNOPT_summary.out'))[name]
            ds = f[name]
            ds.resize((ds.shape[0] + 1,))
            ds[-1] = row[name].encode() if dtype is _STR else row[name]


def patch_constraint(shape: str, k: float):
    """Swap TrueStateSqrtCovPropagator.terminal_constraint_value's return for
    the study's form - the rest of the body is copied unchanged."""
    import jax.numpy as jnp
    from src.stochastic.error_propagator import TrueStateSqrtCovPropagator
    from src.utils.math_utils import mat_norm2_leak

    def terminal_constraint_value(self, problem_def, sol_data):
        n = problem_def.dims.state_dim
        S_Xf_targ_inv = problem_def.uncertainty.S_XT_targ_inv @ sol_data['A_postinsert']
        M = S_Xf_targ_inv @ sol_data['S_Xf']
        sigma_max = mat_norm2_leak(M)
        if shape == 'log':
            return k * jnp.log(sigma_max)
        if shape == 'lin':
            return k * (sigma_max - 1.0)
        # 'hyb': value and slope match at the switch, so it's C1
        c_log = (HYB_SWITCH - 1.0) + HYB_SWITCH*jnp.log(sigma_max/HYB_SWITCH)
        return k * jnp.where(sigma_max <= HYB_SWITCH, sigma_max - 1.0, c_log)

    TrueStateSqrtCovPropagator.terminal_constraint_value = terminal_constraint_value


def solve_case(scenario: str, shape: str, a_label: str):
    import jax
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_platform_name', 'cpu')
    import scipy.linalg
    from pyoptsparse.pySNOPT.pySNOPT import SNOPT

    from generate_data import generate_data
    from src.optimization.init_guess import hot_start_init_guess, random_init_guess
    from src.optimization.trajectory_optimization_problem import StochasticTOP
    from src.problem.case_manifest import write_case_yaml
    from src.problem.problem_definition import Toggles, build_problem_def
    from src.utils.console import banner, snopt_summary, step
    from src.utils.io import parse_snopt_stats, save_solution, yaml_load

    a = BASES[a_label]
    k = 1.0 / np.log(a)
    if shape != 'baseline':
        patch_constraint(shape, k)

    run_dir = os.path.join(_STUDY_DIR, 'runs', scenario, f'{shape}_a{a_label}')
    os.makedirs(run_dir, exist_ok=True)
    summary_file = os.path.join(run_dir, 'SNOPT_summary.out')

    # Same settings as dir_traj_opt.py
    toggles = Toggles(
        problem_type='true_state',
        uncertainty_repr='cov' if shape == 'baseline' else 'cov_sqrt',
        control_representation='cartesian',
        measurements=('range', 'range-rate', 'angles'),
        gain_param_type='arc_lqr',
        adaptive_mesh_type='fixed',
        integrator='heyoka',
    )
    SNOPT_Options = {'Major optimality tolerance': 1e-4,
                  'Major feasibility tolerance': 1e-6,
                  'Minor feasibility tolerance': 1e-6,
                  'Major iterations limit': 20000,
                  'Partial price': 1,
                  'Linesearch tolerance': .99,
                  'Function precision': 1e-10,
                  'Verify level': -1,
                  'Nonderivative linesearch': 1,
                  'Major step limit': 1e-2,
                  'Elastic weight': 1.e4,
                  'Hessian': 'limited memory',
                  'Print file': os.path.join(run_dir, 'SNOPT_print.out'),
                  'Summary file': summary_file}

    form = 'log10(lam_max + 1), full covariance' if shape == 'baseline' else \
        f"{shape}, a = {a_label} (k = {k:.3f})"
    banner(scenario, toggles, [('form', form), ('start', 'hot start from deterministic')])

    problem_def = build_problem_def(yaml_load(f"Scenarios/{scenario}.yaml"), toggles)
    top = StochasticTOP(problem_def)
    with step("initial guess"):
        init_guess = random_init_guess(top.variables(), jax.random.PRNGKey(1))
        init_guess = {**init_guess, **hot_start_init_guess(
            f"Results/{scenario}/deterministic_sol_pool/{HOT_START_ENTRY[scenario]}/sol.h5", top)}
    with step("building SNOPT problem", timed=True):
        optprob, sens = top.to_pyoptsparse(init_guess)

    top.progress.start()
    try:
        sol = SNOPT(options=SNOPT_Options)(optprob, sens=sens, timeLimit=TIME_LIMIT, storeSens=False)
    finally:
        top.progress.finish()
    stats = parse_snopt_stats(summary_file)
    snopt_summary(stats, summary_file)

    save_solution(os.path.join(run_dir, 'sol.h5'), sol.xStar, top)
    write_case_yaml(run_dir, scenario, toggles)
    data = generate_data(sol.xStar, scenario, toggles, run_dir)

    # KL divergence of the MC final covariance from the predicted one, 6x6 r/v
    # block: with r_i the eigenvalues of P_pred^-1 P_MC, KL = 1/2 sum(r - 1 - ln r).
    P_pred = data['Det']['P_hst'][-1][:6, :6]
    P_MC = data['MC_Runs']['P_trial_hst'][-1][:6, :6]
    r = scipy.linalg.eigh(P_MC, P_pred, eigvals_only=True)
    KL = 0.5 * float(np.sum(r - 1.0 - np.log(r)))

    for name in ('data.h5', 'Sys.mat'):
        os.remove(os.path.join(run_dir, name))

    append_row({'scenario': scenario, 'shape': shape, 'a': a, 'k': k,
                'majors': stats['major_iterations'], 'func_calls': stats['user_func_calls'],
                'solve_time': stats['solve_time_s'], 'J': stats['f_star'], 'KL': KL,
                **feasibility_flag(summary_file)})
    print(f"\n  KL = {KL:.4f}  ->  appended to {os.path.relpath(RESULTS, _REPO_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('scenarios', nargs='*', default=SCENARIOS)
    parser.add_argument('--case', nargs=3, metavar=('SCENARIO', 'SHAPE', 'A'), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.case:
        solve_case(*args.case)
        sys.exit(0)

    for scenario in args.scenarios:
        done = done_cases()
        todo = [(sh, a) for sh, a in CASES if (scenario, sh, round(BASES[a], 10)) not in done
                and (scenario, sh, a) not in SKIP]
        print(f"\n{scenario}: {len(CASES) - len(todo)} of {len(CASES)} cases already in results.h5")
        for i, (shape, a_label) in enumerate(todo, 1):
            print(f"\n##### {scenario} | case {i}/{len(todo)}: {shape}, a = {a_label}")
            ret = subprocess.run([sys.executable, os.path.abspath(__file__),
                                  '--case', scenario, shape, a_label]).returncode
            if ret != 0:
                print(f"##### {shape}, a = {a_label} FAILED (exit {ret}) - not recorded, rerun to retry")
