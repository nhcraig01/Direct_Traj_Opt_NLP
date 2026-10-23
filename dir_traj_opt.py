# Direct Trajectory Optimization - solve entry point.
#
# Builds a ProblemDefinition + TrajectoryOptimizationProblem from a scenario
# yaml, runs SNOPT, and writes the optimizer solution (sol.h5) plus its case
# manifest (case.yaml) into Results/<scenario>/<case>/. That's the whole job:
# the detailed-trajectory + Monte Carlo DATA generation is a separate step
# (generate_data.py, which rebuilds the exact problem from case.yaml), and
# plotting is plot_traj.py. Set Generate_Data = True below to chain the data
# step right after solving.

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.chdir(_REPO_ROOT)

import jax
jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platform_name', 'cpu')

from pyoptsparse.pySNOPT.pySNOPT import SNOPT

from src.utils.console import banner, saved, snopt_summary, step
from src.utils.io import yaml_load, save_solution, parse_snopt_stats, SOLVE_LOG_NAMES
from src.problem.case_manifest import case_dir as build_case_dir, write_case_yaml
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
    Scenario         = "L2_S-NRHO_to_L2_N-NRHO"
    Problem_Type     = "true_state"  # deterministic | true_state | estimated_state
    Uncertainty_Repr = "cov"
    Measurements     = ("range", "range-rate", "angles")

    # ===== Formulation: how the same problem is posed (recorded in case.yaml) ========
    #   Control_Representation  cartesian | regularized  (stochastic regularized: unverified WIP)
    #   Gain_Param_Type         stochastic only: arc_lqr | fulltraj_lqr
    #   Adaptive_Mesh_Type      fixed | adaptive_fixedtof
    Control_Representation = "cartesian"
    Gain_Param_Type        = "arc_lqr"
    Adaptive_Mesh_Type     = "fixed"

    # ===== Run control ===============================================================
    #   Hot_Start_Case    case path relative to Results/<scenario>/ to warm-start from (its sol.h5),
    #                     e.g. "deterministic" or "true_state/cov_sqrt"; None = cold start
    #   Seed              initial-guess seed for anything the hot start doesn't supply
    #   Run_Optimization  False skips SNOPT and keeps the initial guess as the solution
    #   Generate_Data     also run generate_data.py after solving (data.h5 for plotting)
    Hot_Start_Case   = "deterministic"
    Seed             = 1
    Run_Optimization = True
    Generate_Data    = True

    # ===== Numerics ==================================================================
    #   Integrator     diffrax | heyoka
    #   SNOPT_Options  passed straight to pyoptsparse's SNOPT
    Integrator    = "heyoka"
    SNOPT_Options = {'Major optimality tolerance': 1e-5 if Problem_Type == 'deterministic' else 1e-3,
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
                     'Hessian': 'limited memory'}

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
    case_dir = build_case_dir(Scenario, toggles)

    # Build the problem ---------------------------------------------------------------
    config = yaml_load(config_file)
    banner(Scenario, toggles, [
        ('start', f"hot start from {Hot_Start_Case}" if Hot_Start_Case else f"cold start, seed {Seed}"),
        *([] if Run_Optimization else [('solve', 'skipped - generating data for the starting point')]),
    ])
    problem_def = build_problem_def(config, toggles)
    top = StochasticTOP(problem_def) if toggles.stochastic else DeterministicTOP(problem_def)

    # Initial guess (+ optional hot start) ---------------------------------------------
    with step("initial guess"):
        init_guess = random_init_guess(top.variables(), jax.random.PRNGKey(Seed))
        if hot_start_file is not None:
            init_guess = {**init_guess, **hot_start_init_guess(hot_start_file, top.variables())}

    os.makedirs(case_dir, exist_ok=True)

    if not Run_Optimization:
        xStar = {v.name: jax.numpy.reshape(init_guess.get(v.name, v.value), (v.size,))
                 for v in top.variables()}
    else:
        # Build the pyoptsparse problem (addVarGroup/addConGroup + sparsity) -----------
        with step("building SNOPT problem", timed=True):
            optprob, sens = top.to_pyoptsparse(init_guess)

        # Solve ------------------------------------------------------------------------
        top.progress.start()
        try:
            sol = SNOPT(options=SNOPT_Options)(
                optprob, sens=sens, timeLimit=None,
                storeHistory=os.path.join(case_dir, SOLVE_LOG_NAMES['history']),
                storeSens=False,
            )
        finally:
            top.progress.finish()
        xStar = sol.xStar
        snopt_summary(parse_snopt_stats(SOLVE_LOG_NAMES['summary']), SOLVE_LOG_NAMES['summary'])

    # Save the solution + its case manifest --------------------------------------------
    written = []
    if Run_Optimization:
        save_solution(os.path.join(case_dir, "sol.h5"), xStar)
        write_case_yaml(case_dir, Scenario, toggles)
        written += ['sol.h5', 'case.yaml']

    if Generate_Data:
        from generate_data import generate_data
        generate_data(xStar, Scenario, toggles, case_dir, solve_stats=Run_Optimization)
        written += ['data.h5', 'Sys.mat']

    if written:
        saved(case_dir, written)
