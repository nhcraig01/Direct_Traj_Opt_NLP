function data = load_TrajData(path)
% Reader for the grouped data.h5 schema written by src/utils/io.py
% (save_results / _write_group). Metadata attributes stay hand-mapped here
% (small, stable, and some are derived - e.g. Det_or_Stoch from the raw
% "stochastic" flag). /orbits, /det, /mc are read generically via
% localH5GroupToStruct, matching how io.py writes them: one struct field
% per dataset/attribute/subgroup, named verbatim - so a new field added on
% the Python side shows up here with zero changes to this file.

% ---- meta (attributes) ----
data.Name = h5readatt(path,"/meta","name");
if h5readatt(path,"/meta","stochastic") == 1
    data.Det_or_Stoch = "stochastic_gauss_zoh";
else
    data.Det_or_Stoch = "deterministic";
end

data.info.N_arcs          = h5readatt(path,"/meta","N_arcs");
data.info.N_subarcs       = h5readatt(path,"/meta","N_subarcs");
data.info.N_save          = h5readatt(path,"/meta","N_save");
data.info.length_transfer = h5readatt(path,"/meta","length_transfer");
data.info.length_arc      = h5readatt(path,"/meta","length_arc");

% ---- orbits, deterministic trajectory, Monte Carlo (generic) ----
data.Orb0 = localH5GroupToStruct(path, "/orbits/Orb0");
data.Orbf = localH5GroupToStruct(path, "/orbits/Orbf");
data.Det  = localH5GroupToStruct(path, "/det");

if data.Det_or_Stoch == "stochastic_gauss_zoh"
    data.Feedback_type = h5readatt(path,"/meta","feedback_type");
    data.Measurements  = h5readatt(path,"/meta","measurements");
    % Absent when data was generated without Monte Carlo (detailed replay only)
    if localHasGroup(path, "/mc")
        data.MC_runs = localH5GroupToStruct(path, "/mc");
    end
end

% ---- solver diagnostics ----
% .SolveStats.iterations : per-major series (feasibility/optimality/merit/...)
% .SolveStats.summary    : end-of-solve scalars + EXIT/INFO text
% io.py always writes this group, NaN-filled when no matching solve exists,
% so only genuinely older files (written before it existed) lack it.
if localHasGroup(path, "/solve_stats")
    data.SolveStats = localH5GroupToStruct(path, "/solve_stats");
end

end

% ========================= Local helpers =========================

function tf = localHasGroup(path, group_path)
% Does the file contain this top-level group? h5info errors rather than
% returning empty for a missing path, so probe the root's group list.
    info = h5info(path, "/");
    tf = any(string({info.Groups.Name}) == string(group_path));
end

function s = localH5GroupToStruct(path, group_path)
% Recursively load an HDF5 group into a struct: attributes and datasets
% become fields, subgroups become nested structs - names used verbatim.
%
% Datasets are permuted to undo h5py/numpy's row-major storage, based on
% the dataset's true on-disk rank (info.Datasets(i).Dataspace.Size) rather
% than MATLAB's ndims, which can't distinguish a genuine 1D vector from a
% 2D array (MATLAB has no true 1D arrays). Rank <= 1 (vectors) are left
% as-is; rank >= 2 gets a full dimension-reversal permute.
    info = h5info(path, group_path);
    s = struct();

    for i = 1:numel(info.Attributes)
        s.(info.Attributes(i).Name) = info.Attributes(i).Value;
    end

    for i = 1:numel(info.Datasets)
        name = info.Datasets(i).Name;
        arr = h5read(path, group_path + "/" + name);
        rank = numel(info.Datasets(i).Dataspace.Size);
        if rank >= 2
            arr = permute(arr, rank:-1:1);
        end
        s.(name) = arr;
    end

    for i = 1:numel(info.Groups)
        parts = strsplit(info.Groups(i).Name, '/');
        name = parts{end};
        s.(name) = localH5GroupToStruct(path, info.Groups(i).Name);
    end
end
