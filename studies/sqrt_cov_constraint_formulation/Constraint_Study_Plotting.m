%% Terminal Covariance Constraint Trade Study - Plotting
% Reads studies/sqrt_cov_constraint_formulation/results.h5 (written by
% run_study.py) and builds two one-row figures, one column per scenario:
%   - objective, normalized by each scenario's full-covariance baseline (= 1)
%   - solve time
% Feasibility shows in the markers (hollow = infeasible).
clc; clearvars; close all;

% Plotting library on the path: find <repo>/matlab from the current folder
% (repo root or anywhere below it), unless it's already on the MATLAB path.
if ~exist('traj_paths', 'file')
    d = pwd; while ~isfile(fullfile(d, 'matlab', 'traj_paths.m')) && ~strcmp(d, fileparts(d)); d = fileparts(d); end
    addpath(fullfile(d, 'matlab'));
end
repo = traj_paths();
addpath(fullfile(repo, "studies", "sqrt_cov_constraint_formulation"))

theme = "light";
title = "off";
layout = "paper";    % "auto" (MATLAB default sizing, laptop) | "paper" (1920 wide, slide/document fonts)

% What to plot (see plotting_constraint_study for every option) ------
%   shapes  : any of "log", "lin", "hyb", "pow" (empty = all in the file)
opts.shapes   = ["log", "lin", "hyb"];
opts.baseline = true;
opts.feas_tol = 1e-3;   % final feasibility at or below this plots as feasible (SNOPT's own is 1e-6)
% ------------------------------------------

study_dir = fullfile(repo, "studies", "sqrt_cov_constraint_formulation");
results   = fullfile(study_dir, "results.h5");

opts_obj = opts;
opts_obj.metrics = "J_norm";
% opts_obj.ylim  = [0.97 1.15];   % fixed shared range (blow-ups pinned to the top edge); commented out = MATLAB autoscale
H_obj = plotting_constraint_study(results, theme, title, layout, opts_obj);

opts_time = opts;
opts_time.metrics = "solve_time";
H_time = plotting_constraint_study(results, theme, title, layout, opts_time);

%% Save it
exportgraphics(H_obj.fig,  fullfile(study_dir, "Constraint_Study_Objective.png"),  'BackgroundColor','current', 'Resolution',200);
exportgraphics(H_time.fig, fullfile(study_dir, "Constraint_Study_SolveTime.png"), 'BackgroundColor','current', 'Resolution',200);
