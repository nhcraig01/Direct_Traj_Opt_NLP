%% Video Generation Script
% This code has all the functions and utilities to plot, update and save
% frames to a .mp4 video file for viewing.
clc; clearvars; close all;
% NOTE: outdated - still reads the pre-restructure ./Scenarios/<Name>/ layout.
% To be rewritten for Results/<scenario>/<case>/ (same tooling, updated).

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
%   - Sandbox
% 
% Problem Types
%   - deterministic
%   - stochastic_gauss_zoh
% 
% Feedback Types
%   - true_state
    %   - estimated_state
% ------------------------------------------
Name = "Sandbox";
Det_or_stoch = "stochastic_gauss_zoh";
Feedback_type = "true_state";
% ------------------------------------------
if Det_or_stoch == "deterministic"
    folder_name = Det_or_stoch;
else
    folder_name = Det_or_stoch + "_" + Feedback_type;
end
% -------------------------------------------

path = "./Scenarios/"+Name+"/"+folder_name+"/";
    
Data = load_TrajData(path + "data.h5");
Sys = load(path + "Sys.mat");

% Video Configuration ---------------------
color_scheme = "light";
fps = 45;
    resolution = 200;
Save_Title = "L1-NHO_to_L2-SNRHO_20TOF_light";
% -----------------------------------------
Save_String = "./Videos/"+Save_Title+".mp4";
% -----------------------------------------

% For Testing and Frame Setup
% H = vid_makeFrame_init(Data,Sys,color_scheme); 
% vid_makeFrame_update(H,Data,Sys,length(Data.Det.t_hst));

makeVideo(Data,Sys,[1,length(Data.Det.t_hst)],...
    Save_String,"fps",fps,'resolution',resolution,'color_scheme',color_scheme);




%% Functions


% ---------- helper ----------






