"""Quick-look plotting entry point - companion to dir_traj_opt.py.

Edit the config block below to pick a case, then run this file. It mirrors
Plotting.m / dir_traj_opt.py: choose scenario, problem type, feedback, and
(for estimated_state) measurements, and it plots the saved data.h5 for that
case. The actual plotting lives in src/postprocess/plotting.py.

Produces, saved as PNGs next to the case's data.h5:
  - Traj_Ctrl.png       : 3D trajectory + control profile (always)
  - Deviation_Hist.png  : true-state deviation history (stochastic only)
"""

import os
import sys

# Ensure the repo root (this script's directory) is on sys.path and is the cwd
# so the Scenarios/... and Results/... paths resolve correctly regardless of
# how this is launched.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.chdir(_REPO_ROOT)

from src.postprocess.plotting import plot_case
from src.problem.case_manifest import case_dir as build_case_dir, pool_dir
from src.problem.problem_definition import Toggles


if __name__ == "__main__":

    # ===== Problem: locates Results/<scenario>/<case>/ (same names as dir_traj_opt.py)
    # Scenario:  L2_S-NRHO_to_L2_N-NRHO | L1_N-HO_to_L2_N-HO | L1_Lyap_to_L2_Lyap |
    #            L2_S-HO_to_L1_Lyap | L2_S-HO_to_L4_N-Axial | Sandbox
    Scenario = "L2_S-NRHO_to_L2_N-NRHO"
    Problem_Type = "true_state"                    # deterministic | true_state | estimated_state
    Uncertainty_Repr = "cov"                       # cov | cov_sqrt | cov_per_arc | cov_sqrt_per_arc
    Measurements = ("range", "range-rate", "angles")   # estimated_state only
    Pool_Entry = "dV0.53766_legacy"                    # deterministic only: entry in deterministic_sol_pool/

    # ===== Display ==============================================================
    # Plot theme:  light | dark
    Theme = "light"

    # Open an interactive figure window (rotate the 3D trajectory, zoom) in
    # addition to saving PNGs.
    Show = True
    # -------------------------------------------------------------------------

    case_dir = build_case_dir(Scenario, Toggles(problem_type=Problem_Type, uncertainty_repr=Uncertainty_Repr,
                                                   measurements=Measurements))
    if Problem_Type == 'deterministic':
        case_dir = os.path.join(pool_dir(Scenario), Pool_Entry)

    print(f"Plotting case: {case_dir}")
    plot_case(case_dir, theme=Theme, save=True, show=Show)
