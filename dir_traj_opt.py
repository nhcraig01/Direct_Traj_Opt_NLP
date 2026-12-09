# Direct Trajectory Optimization - solve entry point.
#
# Builds a ProblemDefinition + TrajectoryOptimizationProblem from a scenario
# yaml, runs SNOPT, and writes the optimizer solution (sol.h5) plus its case
# manifest (case.yaml) into Results/<scenario>/<case>/. That's the whole job:
# the detailed-trajectory + Monte Carlo DATA generation is a separate step
# (generate_data.py, which rebuilds the exact problem from case.yaml), and
# plotting is plot_traj.py. Set Generate_Data = True below to chain the data
# step right after solving.
#
# Deterministic solves feed the scenario's solution pool,
# Results/<scenario>/deterministic_sol_pool/dV<dV>_s<Seed>_sig<Control_Sigma>/
# (or ..._<parent>_hs when hot-started from a pool entry) - feasible solves
# only, sol.h5 + case.yaml, no logs. Infeasible solves and the SNOPT print/
# summary files go to Results/<scenario>/deterministic/ (gitignored scratch,
# overwritten).

import glob
import os
import shutil
import sys

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.chdir(_REPO_ROOT)

import jax
jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platform_name', 'cpu')

from pyoptsparse.pySNOPT.pySNOPT import SNOPT

from src.utils.console import _final_major, banner, saved, snopt_summary, step
from src.utils.io import yaml_load, save_solution, parse_snopt_stats, check_pool_hash, equivalent_pool_entry, SOLVE_LOG_NAMES
from src.problem.case_manifest import case_dir as build_case_dir, write_case_yaml, pool_dir, pool_entry_dir, pool_entry_id
from src.postprocess.detailed_trajectory import generate_detailed_data
from src.optimization.init_guess import hot_start_init_guess, random_init_guess
from src.problem.problem_definition import Toggles, build_problem_def
from src.optimization.trajectory_optimization_problem import DeterministicTOP, StochasticTOP


if __name__ == "__main__":

    # ===== Problem: what is solved (sets Results/<scenario>/<case>/) =================
    #   Scenario          Sandbox | L2_S-NRHO_to_L2_N-NRHO | L1_N-HO_to_L2_N-HO |
    #                     L2_S-HO_to_L1_Lyap | L1_Lyap_to_L2_Lyap | L2_S-HO_to_L4_N-Axial
    #   Problem_Type      deterministic | true_state | estimated_state  (feedback type implies stochastic)
    #   Uncertainty_Repr  stochastic only: cov | cov_sqrt | cov_per_arc | cov_sqrt_per_arc
    #   Measurements      estimated_state only: range | range-rate | angles
    Scenario         = "Sandbox"
    Problem_Type     = "deterministic"  # deterministic | true_state | estimated_state
    Uncertainty_Repr = "cov"
    Measurements     = ("range","range-rate","angles")

    # ===== Formulation: how the same problem is posed (recorded in case.yaml) ========
    #   Control_Representation  cartesian | regularized  (stochastic regularized: unverified WIP)
    #   Gain_Param_Type         stochastic only: arc_lqr | fulltraj_lqr
    #   Adaptive_Mesh_Type      fixed | adaptive_fixedtof
    Control_Representation = "cartesian"
    Gain_Param_Type        = "arc_lqr"
    Adaptive_Mesh_Type     = "fixed"

    # ===== Run control ===============================================================
    #   Hot_Start_Case    case path relative to Results/<scenario>/ to warm-start from (its sol.h5),
    #                     e.g. "deterministic_sol_pool/dV0.53766_s1_sig1.00e-04" or "true_state/cov_sqrt";
    #                     None = cold start
    #   Seed              initial-guess seed for anything the hot start doesn't supply
    #   Control_Sigma     std-dev of the random (cartesian) control guess, deterministic only
    #   Run_Optimization  False skips SNOPT and keeps the initial guess as the solution
    #   Generate_Data     also run generate_data.py after solving (data.h5 for plotting)
    #   Pool_Rtol/Atol    deterministic: a solve within these (np.allclose, every variable)
    #                     of an existing pool entry is a duplicate and isn't added
    Hot_Start_Case   = None
    Seed             = 1
    Control_Sigma    = 1e-4
    Run_Optimization = True
    Generate_Data    = True
    Pool_Rtol        = 1e-3
    Pool_Atol        = 1e-5

    # ===== Numerics ==================================================================
    #   Integrator     diffrax | heyoka
    #   SNOPT_Options  passed straight to pyoptsparse's SNOPT
    Integrator    = "heyoka"
    SNOPT_Options = {'Problem Type': 'Minimize',
                     'Major optimality tolerance': 1e-5 if Problem_Type == 'deterministic' else 1e-3,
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
                     'Hessian frequency': 10,}

    # =================================================================================


    # Derived: toggles, scenario config and case paths --------------------------------
    toggles = Toggles(
        problem_type=Problem_Type,
        uncertainty_repr=Uncertainty_Repr,
        measurements=Measurements,
        control_representation=Control_Representation,
        gain_param_type=Gain_Param_Type,
        adaptive_mesh_type=Adaptive_Mesh_Type,
        integrator=Integrator,
    )
    config_file = f"Scenarios/{Scenario}.yaml"
    hot_start_file = f"Results/{Scenario}/{Hot_Start_Case}/sol.h5" if Hot_Start_Case else None
    from_pool = bool(Hot_Start_Case) and os.path.dirname(os.path.normpath(f"Results/{Scenario}/{Hot_Start_Case}")) == pool_dir(Scenario)
    # deterministic: the scratch dir for logs + anything not pooled; stochastic: the case dir
    case_dir = build_case_dir(Scenario, toggles)

    # Build the problem ---------------------------------------------------------------
    config = yaml_load(config_file)
    banner(Scenario, toggles, [
        ('start', f"hot start from {Hot_Start_Case}" if Hot_Start_Case
                  else f"cold start, seed {Seed}" + ('' if toggles.stochastic else f", sigma_u {Control_Sigma:.2e}")),
        *([] if Run_Optimization else [('solve', 'skipped - generating data for the starting point')]),
    ])
    problem_def = build_problem_def(config, toggles)
    top = StochasticTOP(problem_def) if toggles.stochastic else DeterministicTOP(problem_def)
    if not toggles.stochastic:
        top.control_sigma = Control_Sigma

    # Initial guess (+ optional hot start) ---------------------------------------------
    with step("initial guess"):
        init_guess = random_init_guess(top.variables(), jax.random.PRNGKey(Seed))
        if hot_start_file is not None:
            if from_pool:
                check_pool_hash(pool_dir(Scenario), config, strict=False)
            init_guess = {**init_guess, **hot_start_init_guess(hot_start_file, top)}

    os.makedirs(case_dir, exist_ok=True)
    log_dir = case_dir   # SNOPT's print/summary files; stays put if the solve moves to the pool
    summary_file = os.path.join(log_dir, SOLVE_LOG_NAMES['summary'])

    if not Run_Optimization:
        xStar = {v.name: jax.numpy.reshape(init_guess.get(v.name, v.value), (v.size,))
                 for v in top.variables()}
    else:
        # Build the pyoptsparse problem (addVarGroup/addConGroup + sparsity) -----------
        with step("building SNOPT problem", timed=True):
            optprob, sens = top.to_pyoptsparse(init_guess)

        # Solve ------------------------------------------------------------------------
        # No storeHistory: pyoptsparse writing every call to it was ~17x the
        # whole solve. The per-major history is parsed from the print file.
        top.progress.start()
        try:
            sol = SNOPT(options={**SNOPT_Options,
                                 'Print file': os.path.join(log_dir, SOLVE_LOG_NAMES['print']),
                                 'Summary file': summary_file})(
                optprob, sens=sens, timeLimit=None, storeSens=False,
            )
        finally:
            top.progress.finish()
        xStar = sol.xStar
        snopt_summary(parse_snopt_stats(summary_file), summary_file)

    # Deterministic: a feasible solve is saved as a pool entry instead of in scratch ----
    feasible = (not toggles.stochastic and Run_Optimization
                and str(_final_major(summary_file)[0]).startswith('('))
    parent = Hot_Start_Case if from_pool else None
    entry_id = pool_entry_id(Seed, Control_Sigma, parent)
    duplicate = feasible and equivalent_pool_entry(pool_dir(Scenario), xStar, top, Pool_Rtol, Pool_Atol)
    if duplicate and duplicate.endswith('_' + entry_id):
        duplicate = None   # it matches its own earlier solve, which it replaces below
    pooled = feasible and not duplicate
    if pooled:
        check_pool_hash(pool_dir(Scenario), config)
        if Hot_Start_Case and not from_pool:
            print("  (hot start isn't a pool entry - named as a cold start of this Seed/Control_Sigma)")
        for old in glob.glob(os.path.join(pool_dir(Scenario), f"dV*_{entry_id}")):
            shutil.rmtree(old)   # same seed/sigma (or parent): the new solve replaces it
        dV = float(generate_detailed_data(problem_def, top, xStar)['Det']['dV_mean'])
        case_dir = pool_entry_dir(Scenario, dV, Seed, Control_Sigma, parent)
        os.makedirs(case_dir)
    elif duplicate:
        print(f"\n  same solution as pool entry {duplicate} - not added, kept in {case_dir}")
    elif not toggles.stochastic and Run_Optimization:
        print(f"\n  infeasible - not added to the pool, kept in {case_dir}")

    # Save the solution + its case manifest --------------------------------------------
    written = []
    if Run_Optimization:
        save_solution(os.path.join(case_dir, "sol.h5"), xStar, top)
        write_case_yaml(case_dir, Scenario, toggles)
        written += ['sol.h5', 'case.yaml']

    if Generate_Data:
        from generate_data import generate_data
        # solve stats from this solve's logs (log_dir - for a pool entry, the scratch dir)
        generate_data(xStar, Scenario, toggles, case_dir, solve_stats=log_dir if Run_Optimization else False)
        written += ['data.h5', 'Sys.mat']

    if written:
        saved(case_dir, written)
