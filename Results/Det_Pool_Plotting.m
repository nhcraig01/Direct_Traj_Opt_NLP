%% Deterministic Solution Pool - Plotting
% Transfers + control profiles for Results/<scenario>/deterministic_sol_pool/.
% Each entry needs a data.h5: run generate_data.py with Pool_Entry = "all".
%   one entry  -> the usual deterministic figure
%   several    -> every transfer coloured by dV; hover one to focus it
%                 (thrust/coast colours, projections, its controls, info box)
clc; clearvars; close all;

% Plotting library on the path: find <repo>/matlab from the current folder
% (repo root or anywhere below it), unless it's already on the MATLAB path.
if ~exist('traj_paths', 'file')
    d = pwd; while ~isfile(fullfile(d, 'matlab', 'traj_paths.m')) && ~strcmp(d, fileparts(d)); d = fileparts(d); end
    addpath(fullfile(d, 'matlab'));
end
repo = traj_paths();

theme = "light";
title = "off";

Name = "L2_S-NRHO_to_L2_N-NRHO";
opts.entries = "all";            % "all" | n (the n lowest dV) | ["dV0.53766_legacy", ...]
opts.proj = ["yz","xz"];         % walls to project onto: any of "xy","xz","yz"
opts.cscale = "linear";             % dV -> colour: "log" (spreads the crowded low dV) | "linear"
% ------------------------------------------

pool = fullfile(repo, "Results", Name, "deterministic_sol_pool");
H = plotting_det_pool(pool, theme, title, opts);

%% Save it
% One entry: into its own folder. Several: next to them in the pool folder.
if numel(H.entries) == 1
    out = fullfile(H.entries(1).dir, "Traj_CtrlProf.png");
else
    out = fullfile(pool, "Pool_Traj_CtrlProf.png");
end
exportgraphics(H.TrajCtrl.fig, out, 'BackgroundColor','current', 'Resolution',200);
