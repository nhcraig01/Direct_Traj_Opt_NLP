"""Per-case manifest (case.yaml).

A solution is meaningless without the problem formulation that produced it, so
`dir_traj_opt.py` writes a small `case.yaml` next to `sol.h5` recording the
scenario + the Toggles seed. `generate_data.py` / plotting then rebuild the
exact ProblemDefinition/StochasticTOP from it - no folder-name parsing, and the
Monte Carlo dispatch (true_state vs estimated_state, measurement set) falls out
automatically because StochasticTOP is reconstructed from these toggles.

Only the user-chosen Toggles seed is stored; config-derived settings
(det_col_avoid/stat_col_avoid, the alpha/beta phasing bounds) are re-folded in by build_problem_def() from the
scenario yaml, so they are intentionally not duplicated here.
"""

import os

import yaml

from .problem_definition import Toggles

CASE_FILENAME = 'case.yaml'


def write_case_yaml(case_dir: str, scenario: str, toggles: Toggles) -> str:
    """Write case_dir/case.yaml capturing the scenario + Toggles seed."""
    os.makedirs(case_dir, exist_ok=True)
    spec = {
        'scenario': scenario,
        'problem_type': toggles.problem_type,
        'uncertainty_repr': toggles.uncertainty_repr,
        'control_representation': toggles.control_representation,
        'measurements': list(toggles.measurements),
        'gain_param_type': toggles.gain_param_type,
        'adaptive_mesh_type': toggles.adaptive_mesh_type,
        'integrator': toggles.integrator,
    }
    path = os.path.join(case_dir, CASE_FILENAME)
    with open(path, 'w') as f:
        yaml.safe_dump(spec, f, sort_keys=False)
    return path


def _from_legacy(spec: dict) -> tuple[str, str]:
    """(problem_type, uncertainty_repr) for a case.yaml written before the
    toggle split: problem_type 'stochastic_gauss_zoh' + feedback_control_type
    'true_state[_sqrt]' / 'estimated_state[_sqrt]'."""
    if spec['problem_type'].lower() == 'deterministic':
        return 'deterministic', 'cov'
    fb = spec['feedback_control_type'].lower()
    return fb.removesuffix('_sqrt'), 'cov_sqrt' if fb.endswith('_sqrt') else 'cov'


def load_case_spec(case_dir: str) -> tuple[str, Toggles]:
    """Read case_dir/case.yaml -> (scenario, Toggles). Old-style manifests
    (feedback_control_type) are mapped onto the split toggles."""
    with open(os.path.join(case_dir, CASE_FILENAME)) as f:
        spec = yaml.safe_load(f)
    if 'feedback_control_type' in spec:
        problem_type, uncertainty_repr = _from_legacy(spec)
    else:
        problem_type, uncertainty_repr = spec['problem_type'], spec.get('uncertainty_repr', 'cov')
    toggles = Toggles(
        problem_type=problem_type,
        uncertainty_repr=uncertainty_repr,
        control_representation=spec.get('control_representation', 'cartesian'),
        measurements=tuple(spec['measurements']),
        gain_param_type=spec['gain_param_type'],
        adaptive_mesh_type=spec['adaptive_mesh_type'],
        integrator=spec.get('integrator', 'diffrax'),
    )
    return spec['scenario'], toggles


def case_dir(scenario: str, toggles: Toggles, root: str = 'Results') -> str:
    """Case directory for these toggles - the Results layout mirrors them:

        <root>/<scenario>/deterministic/
        <root>/<scenario>/true_state/<uncertainty_repr>/
        <root>/<scenario>/estimated_state/<uncertainty_repr>/<measurements>/
    """
    parts = [root, scenario, toggles.problem_type.lower()]
    if toggles.stochastic:
        parts.append(toggles.uncertainty_repr.lower())
        if toggles.problem_type.lower() == 'estimated_state':
            parts.append('_'.join(toggles.measurements))
    return os.path.join(*parts)


def pool_dir(scenario: str, root: str = 'Results') -> str:
    """Deterministic solution pool: <root>/<scenario>/deterministic_sol_pool/."""
    return os.path.join(root, scenario, 'deterministic_sol_pool')


def pool_entry_id(seed=None, sigma=None, parent=None) -> str:
    """Identity part of a pool entry's name: s<seed>_sig<sigma> for a seeded
    cold start, <parent id>_hs when hot-started from another entry, else 'legacy'."""
    if parent is not None:
        return os.path.basename(parent).split('_', 1)[1] + '_hs'
    if seed is not None:
        return f"s{seed}_sig{sigma:.2e}"
    return 'legacy'


def pool_entry_dir(scenario: str, dV: float, seed=None, sigma=None, parent=None, root: str = 'Results') -> str:
    """Pool entry dir, dV-first so a listing sorts by dV [km/s]:
    dV0.53766_s12_sig3.16e-04, dV..._s12_sig3.16e-04_hs, dV..._legacy."""
    return os.path.join(pool_dir(scenario, root), f"dV{dV:.5f}_{pool_entry_id(seed, sigma, parent)}")
