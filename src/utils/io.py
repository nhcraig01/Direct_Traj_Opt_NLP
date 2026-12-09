"""File/data I/O for the rework: config + orbit-family loading, gradient-sparsity
processing, and (added in the detailed-data rewrite) the solution / results HDF5
readers-writers.

Ported from the legacy Lib/utilities.py I/O helpers so src/ no longer depends on
Lib. The results-data schema and its save/load land here alongside these.
"""

import glob
import hashlib
import os
import re
import warnings

import h5py
import numpy as np
import jax.numpy as jnp
import yaml
from scipy.io import savemat


# --------------------------------------------------------------------------- #
# YAML config
# --------------------------------------------------------------------------- #

def yaml_load(filename):
    with open(filename, 'r') as file:
        return yaml.safe_load(file)


def yaml_save(config, filename):
    with open(filename, 'w') as file:
        yaml.safe_dump(config, file)


def check_pool_hash(pool_dir, config, strict=True):
    """Failsafe that a deterministic solution pool matches the scenario config.

    Hashes the parsed config (canonically re-dumped, so comment/whitespace
    edits don't count) against pool_dir/scenario.sha1, writing it if missing.
    A mismatch raises (strict) or warns."""
    digest = hashlib.sha1(yaml.safe_dump(config, sort_keys=True).encode()).hexdigest()
    path = os.path.join(pool_dir, 'scenario.sha1')
    if not os.path.exists(path):
        if strict:
            os.makedirs(pool_dir, exist_ok=True)
            with open(path, 'w') as f:
                f.write(digest + '\n')
        return
    with open(path) as f:
        stored = f.read().strip()
    if stored != digest:
        msg = f"{pool_dir} was built for a different version of this scenario's yaml"
        if strict:
            raise ValueError(msg + " - archive/clear the pool before adding to it")
        warnings.warn(msg)


# --------------------------------------------------------------------------- #
# Orbit-family data
# --------------------------------------------------------------------------- #

def load_family(input_loc: str) -> dict:
    """Load a CR3BP periodic-orbit family (X/t histories, JCs, STMs, break values)."""
    with h5py.File(input_loc, "r") as f:
        return {
            "X_hst": f["X_hst"][:],     # (6, n, N)
            "t_hst": f["t_hst"][:],     # (1, n, N)
            "JCs": f["JCs"][:],         # (1, N)
            "STMs": f["STMs"][:],       # (6, 6, N)
            "BrkVals": f["BrkVals"][:],
        }


# --------------------------------------------------------------------------- #
# Optimizer gradient sparsity
# --------------------------------------------------------------------------- #

def process_sparsity(grad_nonsparse):
    """Reshape a dense jacfwd gradient dict into pyoptsparse's per-constraint
    sparse jac dict, dropping all-zero blocks."""
    grad_sparse = {}
    for key, cur_obj_constr in grad_nonsparse.items():
        new_obj_constr = {}
        for key2, val2_jax in cur_obj_constr.items():
            val2 = np.array(val2_jax)
            if len(val2.shape) != 2:
                if key == 'c_P_Xf':
                    new_obj_constr[key2] = val2.reshape(1, -1)
                else:
                    new_obj_constr[key2] = val2.reshape(-1, 1)
            else:
                new_obj_constr[key2] = val2
            if jnp.all(new_obj_constr[key2] == 0):
                new_obj_constr.pop(key2, None)
        grad_sparse[key] = new_obj_constr
    return grad_sparse


# --------------------------------------------------------------------------- #
# SNOPT solve statistics
# --------------------------------------------------------------------------- #

# Label (as it appears in the file) -> (output dict key, caster). SNOPT's own
# self-reported counts/timings, not pyoptsparse's separate Python-side call
# counter (sol.userObjCalls) - these come straight from SNOPT's fixed-format
# summary block, present verbatim in both SNOPT_print.out and the
# much-shorter SNOPT_summary.out.
_SNOPT_STAT_LABELS = {
    'No. of iterations': ('minor_iterations', int),
    'No. of major iterations': ('major_iterations', int),
    'User function calls (total)': ('user_func_calls', int),
    'Time for solving problem': ('solve_time_s', float),
    'Time for constraint functions': ('constraint_func_time_s', float),
    'Time for objective function': ('objective_func_time_s', float),
}

# Per-major-iteration series, one per column of SNOPT_print.out's major
# iteration table (header label -> data.h5 name), plus feasible_met /
# optimal_met (SNOPT parenthesises a value within tolerance) and the trailing
# flags text. Columns absent from a solve's table stay NaN.
_SNOPT_ITER_COLUMNS = {'Itns': 'nItns', 'Major': 'nMajor', 'Minors': 'nMinor', 'Step': 'step',
                       'nCon': 'nCon', 'Feasible': 'feasibility', 'Optimal': 'optimality',
                       'MeritFunction': 'merit', 'L+U': 'LU', 'BSwap': 'BSwap', 'nS': 'nS',
                       'condZHZ': 'condZHZ', 'Penalty': 'penalty'}
_SNOPT_ITER_KEYS = (*_SNOPT_ITER_COLUMNS.values(), 'feasible_met', 'optimal_met')


def parse_snopt_stats(path='SNOPT_summary.out') -> dict:
    """Pull iteration/call/timing stats out of SNOPT's summary block. Each
    label's line also has a second, unrelated label:value pair sharing the
    line (fixed-width columns), so match on the label prefix and take the
    first number after it."""
    with open(path, 'r') as f:
        text = f.read()

    stats = {}
    for label, (key, cast) in _SNOPT_STAT_LABELS.items():
        m = re.search(re.escape(label) + r'\s+([\d.]+)', text)
        if m:
            stats[key] = cast(m.group(1))

    # Final objective and the EXIT/INFO status pair, which only appear in the
    # trailing block rather than as label:value columns.
    m = re.search(r'Objective\s+(-?[\d.]+E[-+]\d+)', text)
    if m:
        stats['f_star'] = float(m.group(1))
    for tag, key in (('EXIT', 'exit'), ('INFO', 'info')):
        m = re.search(r'SNOPTC ' + tag + r'\s+(\d+)\s*--\s*(.+)', text)
        if m:
            stats[key + '_code'] = int(m.group(1))
            stats[key + '_text'] = m.group(2).strip()
    return stats


SOLVE_LOG_NAMES = {'print': 'SNOPT_print.out',
                   'summary': 'SNOPT_summary.out'}


def parse_snopt_iterations(path='SNOPT_print.out') -> dict:
    """Every column of SNOPT_print.out's major-iteration table, one array per
    _SNOPT_ITER_COLUMNS entry, plus feasible_met/optimal_met and flags.

    The table is fixed-width with blank cells (no Step at major 0, BSwap only
    on a swap, ...), so rows are sliced at the header's column ends rather
    than split on whitespace. Values are right-aligned to their label; a
    parenthesised (within-tolerance) value spills one character past it,
    hence each slice runs to end + 1. The header repeats every so often, so
    each block is sliced with its own header."""
    cols, rows = None, []
    with open(path) as f:
        for line in f:
            if line.lstrip().startswith('Itns Major Minors'):
                cols = [(m.group(), m.end()) for m in re.finditer(r'\S+', line)]
            elif cols and re.match(r'^\s*\d+\s+\d+\s+\d+\s', line):
                cells, start = {}, 0
                for label, end in cols:
                    cells[label] = line[start:end + 1].strip()
                    start = end + 1
                cells['flags'] = line[start:].strip()
                rows.append(cells)
            elif cols and not line.strip():
                cols = None   # a blank line ends the block

    def num(cell):
        return float(cell.strip('()')) if cell.strip('()') else np.nan

    out = {key: np.array([num(r.get(label, '')) for r in rows])
           for label, key in _SNOPT_ITER_COLUMNS.items()}
    out['feasible_met'] = np.array([float(r.get('Feasible', '').startswith('(')) for r in rows])
    out['optimal_met'] = np.array([float(r.get('Optimal', '').startswith('(')) for r in rows])
    out['flags'] = np.array([r['flags'] for r in rows], dtype='S')
    return out


def parse_solve_stats(log_dir) -> dict:
    """Solver diagnostics for a solve, as a {iterations, summary} dict ready to
    drop into data.h5, read purely from SNOPT_print.out: its closing stats
    block (parse_snopt_stats) and its major-iteration table
    (parse_snopt_iterations).

    log_dir is where that solve's print file is - dir_traj_opt.py points
    SNOPT's print/summary files at the case dir (deterministic: the scratch
    Results/<scenario>/deterministic/).
    Falls back to the working directory, SNOPT's default location.

    Every key is always present. Anything unavailable (a case solved before
    this existed, or data regenerated without a matching solve) is filled with
    NaN rather than omitted, so the HDF5 schema stays fixed and MATLAB can
    isnan() instead of testing for field existence.

    log_dir=None returns the NaN defaults without looking for any logs - for
    data generated without a solve of its own (see dir_traj_opt.py's
    Run_Optimization bypass, and pool entries), where any logs lying around
    belong to a different solution."""
    summary = {k: np.nan for _, (k, _c) in _SNOPT_STAT_LABELS.items()}
    summary.update({'f_star': np.nan, 'exit_code': np.nan, 'info_code': np.nan,
                    'exit_text': '', 'info_text': ''})
    iterations = {k: np.full(1, np.nan) for k in _SNOPT_ITER_KEYS}
    iterations['flags'] = np.array([b''])

    if log_dir is None:
        return {'iterations': iterations, 'summary': summary}

    print_path = next(
        (p for p in (os.path.join(log_dir, SOLVE_LOG_NAMES['print']),
                     SOLVE_LOG_NAMES['print']) if os.path.exists(p)),
        None,
    )
    if print_path is not None:
        parsed = parse_snopt_stats(print_path)
        # exit_text/info_text are strings - keep them out of the numeric dict
        # and hang them off as attributes via 0-d writes.
        summary.update({k: v for k, v in parsed.items() if not k.endswith('_text')})
        for k in ('exit_text', 'info_text'):
            summary[k] = parsed.get(k, '')
        parsed_iters = parse_snopt_iterations(print_path)
        if len(parsed_iters['nMajor']):
            iterations = parsed_iters

    return {'iterations': iterations, 'summary': summary}


# --------------------------------------------------------------------------- #
# Solution (sol.h5) I/O
# --------------------------------------------------------------------------- #

_SOL_KEYS = ('X0', 'Xf', 'U_arc_hst', 'arc_length_hst', 'alpha', 'beta', 'gain_weights')


def save_solution(path, xStar, top):
    """Write the optimizer solution to sol.h5 - only optimization variables,
    nothing derived. Each key is written iff xStar actually has it, covering
    X0/Xf/U_arc_hst/arc_length_hst (always present) and the
    genuinely-optional alpha/beta/gain_weights with the same rule.

    Node times are NOT stored: they are the cumulative sum of arc_length_hst
    (see propagator.node_times), and storing a derived quantity alongside the
    variable it comes from is how the two drift apart.

    The control is stored as cartesian U_arc_hst whatever the control
    representation (converted by top.cartesian_solution), so any sol.h5 can
    hot-start any problem; top.native_solution converts it back."""
    xStar = top.cartesian_solution(xStar)
    with h5py.File(path, "w") as f:
        for k in _SOL_KEYS:
            if k in xStar:
                f.create_dataset(k, data=np.asarray(xStar[k]))


def load_solution(path) -> dict:
    """Read sol.h5 back into an xStar-style dict (control as cartesian
    U_arc_hst - see TrajectoryOptimizationProblem.native_solution)."""
    sol = {}
    with h5py.File(path, "r") as f:
        for k in _SOL_KEYS:
            if k in f:
                sol[k] = f[k][:]
    return sol


def equivalent_pool_entry(pool_dir, xStar, top, rtol, atol):
    """Name of the first pool entry whose saved solution matches xStar - every
    variable in both, compared in the saved (cartesian) form with
    np.allclose(rtol, atol) - else None. Duplicate solves reach the same
    minimum by different paths, hence the tolerances."""
    x = {k: np.ravel(v) for k, v in top.cartesian_solution(xStar).items()}
    for path in sorted(glob.glob(os.path.join(pool_dir, '*', 'sol.h5'))):   # any entry naming
        saved = load_solution(path)
        shared = [k for k in saved if k in x]
        if all(saved[k].size == x[k].size and np.allclose(x[k], np.ravel(saved[k]), rtol=rtol, atol=atol)
               for k in shared):
            return os.path.basename(os.path.dirname(path))
    return None


# --------------------------------------------------------------------------- #
# Results (data.h5) I/O - generic schema
# --------------------------------------------------------------------------- #
#
# /meta holds the same fixed set of attributes as always (name, scenario,
# feedback_type, measurements, stochastic, N_arcs, N_subarcs, N_save,
# length_transfer, length_arc). /orbits, /det, /mc mirror data['Orb0']/
# ['Orbf']/['Det']/['MC_Runs'] directly, one dataset/attribute/subgroup per
# dict key, named verbatim - no separate name-mapping table to keep in sync
# by hand every time a field is added on the Python side (see _write_group).

def _write_group(group, d):
    """Recursively write dict `d` into HDF5 `group`: nested dicts become
    subgroups, 0-d values become attributes, everything else becomes a
    dataset (gzip-compressed if 2D+). Names are the dict keys verbatim."""
    for k, v in d.items():
        if isinstance(v, dict):
            _write_group(group.create_group(k), v)
        else:
            arr = np.asarray(v)
            if arr.ndim == 0:
                group.attrs[k] = arr.item()
            else:
                kw = {'compression': 'gzip'} if arr.ndim >= 2 else {}
                group.create_dataset(k, data=arr, **kw)


def save_results(case_dir, data, problem_def, solve_stats=True):
    """Write the grouped results data.h5 (+ Sys.mat) for a case.

    `data` is the {Name, Orb0, Orbf, Det, MC_Runs?} dict from the detailed
    generator / MC runner; problem_def supplies the metadata + Sys.

    solve_stats: True reads the solve's SNOPT print file from case_dir, a path
    reads it from that directory instead (a pool entry's solve logs stay in
    the scratch deterministic/), False NaN-fills the solve_stats group - for data
    whose solution did not come from a solve with logs at hand."""
    tg = problem_def.toggles
    det = data['Det']
    with h5py.File(os.path.join(case_dir, 'data.h5'), 'w') as f:
        meta = f.create_group('meta')
        meta.attrs['name'] = data['Name']
        meta.attrs['scenario'] = problem_def.name
        meta.attrs['feedback_type'] = tg.problem_type          # true_state | estimated_state (| deterministic)
        meta.attrs['uncertainty_repr'] = tg.uncertainty_repr
        meta.attrs['measurements'] = '_'.join(tg.measurements)
        meta.attrs['stochastic'] = int(tg.stochastic)
        meta.attrs['N_arcs'] = problem_def.dims.N_arcs
        meta.attrs['N_subarcs'] = problem_def.dims.N_subarcs
        meta.attrs['N_save'] = problem_def.dims.N_save
        meta.attrs['length_transfer'] = int(det['length_transfer'])
        meta.attrs['length_arc'] = int(det['length_arc'])

        _write_group(f.create_group('orbits'), {'Orb0': data['Orb0'], 'Orbf': data['Orbf']})
        _write_group(f.create_group('det'), det)
        if 'MC_Runs' in data:
            _write_group(f.create_group('mc'), data['MC_Runs'])
        # Always written, NaN-filled when no matching solve artifacts exist,
        # so the schema MATLAB reads never changes shape.
        _write_group(f.create_group('solve_stats'),
                     parse_solve_stats(solve_stats if isinstance(solve_stats, str)
                                       else case_dir if solve_stats else None))

    savemat(os.path.join(case_dir, 'Sys.mat'), problem_def.Sys)


def load_results(case_dir) -> dict:
    """Read data.h5 back into a nested {meta, orbits, det, mc} dict (schema
    single-source-of-truth for the Python plotter)."""
    out = {'meta': {}, 'orbits': {}, 'det': {}, 'mc': {}}
    with h5py.File(os.path.join(case_dir, 'data.h5'), 'r') as f:
        for k, v in f['meta'].attrs.items():
            out['meta'][k] = v
        for k in f['orbits']:
            out['orbits'][k] = f['orbits'][k][()]
        for k in f['det']:
            out['det'][k] = f['det'][k][()]
        for k, v in f['det'].attrs.items():
            out['det'][k] = v
        if 'mc' in f:
            for k in f['mc']:
                out['mc'][k] = f['mc'][k][()]
    return out
