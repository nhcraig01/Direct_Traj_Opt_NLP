function vid_makeFrame_update(H,Data,Sys,k)
% Set Title
t_days = Data.Det.t_hst(k)*Sys.Ts/(3600*24);
title_tot = {Data.Name+H.title_str.Type+H.title_str.MC,...
    H.title_str.dV+sprintf('%05.2f',t_days)+H.title_str.T};
% H.title
set(H.title,'String',title_tot);


% t_traj = Data.Det.t_hst(k);
% --- 3D Trajectory Plot (tile 1) ---
update_traj3D_axis(H.traj3D_axes,Data,Sys,k);

% --- Control History Plot (tile 4) ---
% Magnitude vals
update_ctrl_axis(H.ctrl_axes,Data,Sys,k);


% --- MC Distribution Projections (tiles 2,3,5,6) ---
dist_data.X_mc = Data.MC_runs.X_hsts;
dist_data.X_ref = Data.Det.X_hst;
dist_data.P_pred = Data.Det.P_hst;
dist_data.P_targ = Data.Det.P_Targ_hst;
dist_data.info.length_transfer = Data.info.length_transfer;
update_dist_axes(H.dist_axes,dist_data,Sys,k);

% Small, fast draw; avoid full layout recompute
drawnow limitrate nocallbacks
end
