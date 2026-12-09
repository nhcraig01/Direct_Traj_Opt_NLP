%% Estimation-Error Objective, Global Search - Plotting
% runs/<TAG>/J*_s*_nu*/ in the repo: a linked explorer of every solve (3D,
% control norm, dV vs J_est with the Pareto front), then detailed figures for
% chosen solves. Safe to run mid-study (entries without a data.h5 yet are skipped).
clc; clearvars; close all;

% Plotting library on the path: find <repo>/matlab from the current folder
% (repo root or anywhere below it), unless it's already on the MATLAB path.
if ~exist('traj_paths', 'file')
    d = pwd; while ~isfile(fullfile(d, 'matlab', 'traj_paths.m')) && ~strcmp(d, fileparts(d)); d = fileparts(d); end
    addpath(fullfile(d, 'matlab'));
end
repo = traj_paths();
addpath(fullfile(repo, "studies", "est_error_objective"), ...             % shared (plotting_est_err_cases)
        fullfile(repo, "studies", "est_error_objective", "global_search"))

TAG = "NRHO_to_NRHO_ang";
fam = "Angles";   % title for this family of runs
% ------------------------------------------

run_dir = fullfile(repo, "studies", "est_error_objective", "global_search", "runs", TAG);
% Linked explorer: 3D | control norm | dV vs J_est. Click solves in any panel
% to select them (their names are copied to the clipboard for `entries` below).
H_gs = plotting_est_err_gs_explorer(run_dir, fam);
% plotting_est_err_gs_trade(run_dir, fam);   % just the trade plot, e.g. for export

%% Detailed figures for chosen solves
% Trajectory + controls, estimation-error history, terminal covariance
% projections (and their own small trade plot), the solves overlaid and
% coloured by nu. Names as in runs/<TAG>/ - one, or several to compare.
entries = ["J0.96237_s7_nu0.8285"];
opts.proj = ["yz","xz"];
% ------------------------------------------

H = plotting_est_err_cases(fullfile(run_dir, entries), "light", "on", opts);
