function repo = traj_paths()
%TRAJ_PATHS Put the MATLAB plotting library on the path; return the repo root.
%   repo = traj_paths();
% Every plotting driver starts with this. It finds the repo from this file's
% own location (reliable for functions, unlike scripts run by section), so
% nothing is hard-coded. One-time setup per machine: add <repo>/matlab to
% the MATLAB path (Home > Set Path, or addpath + savepath).
    here = fileparts(mfilename('fullpath'));    % <repo>/matlab
    addpath(genpath(fullfile(here, 'lib')));
    repo = string(fileparts(here));
end
