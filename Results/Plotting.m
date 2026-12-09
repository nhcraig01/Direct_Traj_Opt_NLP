%% Case to Plot and Plotting
clc; clearvars; close all;

% Plotting library on the path: find <repo>/matlab from the current folder
% (repo root or anywhere below it), unless it's already on the MATLAB path.
if ~exist('traj_paths', 'file')
    d = pwd; while ~isfile(fullfile(d, 'matlab', 'traj_paths.m')) && ~strcmp(d, fileparts(d)); d = fileparts(d); end
    addpath(fullfile(d, 'matlab'));
end
repo = traj_paths();

% Choose Scenario and Type ------------------
% Scenarios
%   - L2_S-NRHO_to_L2_N-NRHO
%   - L1_N-HO_to_L2_N-HO
%   - L1_Lyap_to_L2_Lyap
%   - L2_S-HO_to_L1_Lyap
%   - L2_S-HO_to_L4_N-Axial
%   - Sandbox
% 
% Problem Types (feedback type implies stochastic)
%   - deterministic
%   - true_state
%   - estimated_state
%
% Uncertainty Representation (stochastic only)
%   - cov
%   - cov_sqrt
%   
% Measurements
%   - position
%   - range
%   - range-rate
%   - angles
% ------------------------------------------ 
Name = "L2_S-NRHO_to_L2_N-NRHO";
Problem_type = "deterministic";
Uncertainty_repr = "cov_sqrt";

measurements = ["range","range-rate","angles"];

% deterministic only: an entry in deterministic_sol_pool/ (needs its data.h5),
% or "best" for the lowest-dV entry
Pool_Entry = "dV0.41523_s2_sig1.00e-04";

theme = "light";
 
title = "off"; 
% ------------------------------------------
% Results/<scenario>/deterministic_sol_pool/<entry>/
% Results/<scenario>/true_state/<repr>/
% Results/<scenario>/estimated_state/<repr>/<measurements>/
if Problem_type == "deterministic"
    pool = fullfile(repo, "Results", Name, "deterministic_sol_pool");
    if Pool_Entry == "best"   % names start dV<dV>, so sorted names = sorted dV
        d = dir(fullfile(pool, "dV*", "data.h5"));
        assert(~isempty(d), "No pool entry with a data.h5 in %s - run generate_data.py with Pool_Entry = ""all""", pool);
        names = sort(string({d.folder}));
        path = names(1) + filesep;
    else
        path = fullfile(pool, Pool_Entry) + filesep;
    end
else
    folder_name = fullfile(Problem_type, Uncertainty_repr);
    if Problem_type == "estimated_state"
        folder_name = fullfile(folder_name, strjoin(measurements,"_"));
    end
    path = fullfile(repo,"Results",Name,folder_name)+filesep;
end

Data = load_TrajData(path + "data.h5");
Sys = load(path + "Sys.mat");

% Main Plotting of individual case
H = plotting_results(Data,Sys,theme,title);


%% Save it
exportgraphics(H.TrajCtrl.fig, path+"Traj_CtrlProf.png", 'BackgroundColor','current', 'Resolution',200);
if Data.Det_or_Stoch == "stochastic_gauss_zoh"

    exportgraphics(H.FullDist.fig, path+"Final_Full_Disp_Dist.png", 'BackgroundColor','current', 'Resolution',200);
    exportgraphics(H.FullDispHst.fig, path+"Full_Disp_Hst.png", 'BackgroundColor','current', 'Resolution',200);
    if extractBefore(Data.Feedback_type,"_") == "estimated"
        exportgraphics(H.EstDisp.fig, path+"Final_Est_Disp_Dist.png", 'BackgroundColor','current', 'Resolution',200);
        exportgraphics(H.EstDispHst.fig, path+"Est_Disp_Hst.png", 'BackgroundColor','current', 'Resolution',200);


        exportgraphics(H.EstErr.fig, path+"Final_Est_Err_Dist.png", 'BackgroundColor','current', 'Resolution',200);
        exportgraphics(H.EstErrHst.fig, path+"Est_Err_Hst.png", 'BackgroundColor','current', 'Resolution',200);

    end
end
