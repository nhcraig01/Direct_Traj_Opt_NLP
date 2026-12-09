%% Measurement Cadence - Plotting
% Covariance and CRLB histories of every case in studies/measurement_cadence/
% (one subfolder per cadence, e.g. 4_meas_per_arc/, each with data.h5 +
% Sys.mat), overlaid. Formerly a commented block in Results/Plotting.m.
clc; clearvars; close all;

% Plotting library on the path: find <repo>/matlab from the current folder
% (repo root or anywhere below it), unless it's already on the MATLAB path.
if ~exist('traj_paths', 'file')
    d = pwd; while ~isfile(fullfile(d, 'matlab', 'traj_paths.m')) && ~strcmp(d, fileparts(d)); d = fileparts(d); end
    addpath(fullfile(d, 'matlab'));
end
repo = traj_paths();
addpath(fullfile(repo, "studies", "measurement_cadence"))

theme = "light";
title = "off";
% ------------------------------------------

comp_dir = fullfile(repo, "studies", "measurement_cadence");
d = dir(fullfile(comp_dir, "*", "Sys.mat"));
Sys = load(fullfile(d(1).folder, d(1).name));   % same system for every case
H = plotting_CRLB(comp_dir, Sys, theme, title);

%% Save it
exportgraphics(H.fullcov_fig.fig, fullfile(comp_dir, "Full_Cov_Hst.png"), 'BackgroundColor','current', 'Resolution',200);
exportgraphics(H.crlb_fig.fig,    fullfile(comp_dir, "CRLB_Hst.png"),     'BackgroundColor','current', 'Resolution',200);
