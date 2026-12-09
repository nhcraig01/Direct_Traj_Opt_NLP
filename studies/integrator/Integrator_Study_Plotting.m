%% Integrator Trade Study (heyoka vs diffrax) - Plotting
% Reads studies/integrator/results.h5 (written by run_study.py) and
% builds bar charts, one panel per group that has results (deterministic,
% true state, estimated state), bars per case: diffrax then heyoka.
clc; clearvars; close all;

% Plotting library on the path: find <repo>/matlab from the current folder
% (repo root or anywhere below it), unless it's already on the MATLAB path.
if ~exist('traj_paths', 'file')
    d = pwd; while ~isfile(fullfile(d, 'matlab', 'traj_paths.m')) && ~strcmp(d, fileparts(d)); d = fileparts(d); end
    addpath(fullfile(d, 'matlab'));
end
repo = traj_paths();
addpath(fullfile(repo, "studies", "integrator"))

theme = "light";
title = "on";
layout = "paper";    % "auto" (MATLAB default sizing, laptop) | "paper" (1920x1280, document fonts)

% Which figures (see plotting_integrator_study):
%   "solve_time"  SNOPT solve time split into function evaluations + SNOPT-internal,
%                 function share on each bar, heyoka speedup inside its bar
%   "ms_per_call" time per function evaluation, heyoka speedup just above its bar
%   "objective"   J* of every solve - matching bars = same solution from both integrators
metrics = ["solve_time", "ms_per_call", "objective"];
% ------------------------------------------

study_dir = fullfile(repo, "studies", "integrator");
results   = fullfile(study_dir, "results.h5");

for m = metrics
    try
        H.(m) = plotting_integrator_study(results, theme, title, layout, m);
    catch err
        % e.g. no results yet
        warning('Skipping %s: %s', m, err.message);
        continue
    end
    exportgraphics(H.(m).fig, fullfile(study_dir, "Integrator_" + m + ".png"), ...
                   'BackgroundColor','current', 'Resolution',200);
end
