%% Estimation-Error Objective, Homotopy - Plotting
% runs/<TAG>/<entry>/nu_*/ in the repo: one trajectory figure per transfer's
% homotopy (every nu, coloured by nu), then dV vs J_est for all of them.
clc; clearvars; close all;

% Plotting library on the path: find <repo>/matlab from the current folder
% (repo root or anywhere below it), unless it's already on the MATLAB path.
if ~exist('traj_paths', 'file')
    d = pwd; while ~isfile(fullfile(d, 'matlab', 'traj_paths.m')) && ~strcmp(d, fileparts(d)); d = fileparts(d); end
    addpath(fullfile(d, 'matlab'));
end
repo = traj_paths();
addpath(fullfile(repo, "studies", "est_error_objective"), ...             % shared (plotting_est_err_cases)
        fullfile(repo, "studies", "est_error_objective", "homotopy"))

TAG = "NRHO_to_NRHO_rng_rng-rt_pool";
fam = "Angles";   % title line for this family of runs
opts.proj = ["yz","xz"];
opts.traj_only = true;
% ------------------------------------------

run_dir = fullfile(repo, "studies", "est_error_objective", "homotopy", "runs", TAG);
d = dir(run_dir);
entries = string({d([d.isdir] & ~startsWith({d.name}, '.')).name});

for e = entries
    opts.title_lines = estErrEntryLabel(e);
    plotting_est_err_cases(fullfile(run_dir, e), "light", "on", opts);
end
plotting_est_err_homotopy_trade(run_dir, fam);
