function H = plotting_results(Data,Sys,color_scheme,show_title)
%PLOTTING_RESULTS Build the figure set for one solved case.
%
%   show_title (optional, default "yes"): "yes"/"no" (or a logical) toggling
%   the sgtitle on every figure. Papers generally want it off, since the
%   caption carries the same information.

if nargin < 4 || isempty(show_title); show_title = "yes"; end
use_title = localIsYes(show_title);

k = length(Data.Det.t_hst); % Point in history to plot
if Data.Det_or_Stoch == "deterministic"
    alph = .3;
elseif Data.Det_or_Stoch == "stochastic_gauss_zoh"
    N_trials = length(Data.MC_runs.X_hsts(:,1,1));
    alph = .3/(log10(N_trials)+.3);
    [Data.nom_idx, Data.out_idx] = localMCOutlierIdx(Data,k);
end
if color_scheme == "light"
    % Figure Colors
    colors.fig = "white";
    colors.axis = "black";
    colors.text = "black";
    colors.grid = [0.0,0.0,0.0];
    
    % Trajectory Colors
    colors.Orb0 = [0.1,0.1,0.1];
    colors.Orbf = [0.2,0.9,0.2];
    colors.traj_shadow = [0.5,0.5,0.5,0.5];   % wall projections - context, not data
    colors.mc_traj = [0.5,0.5,0.5,alph/2];

    % Control Colors
    colors.det = [0.0,0.0,0.0];
    colors.mc = [0.2,0.3,0.9];
    colors.mc_out = [0.9,0.3,0.2];
    % alph = 0.03;
    colors.mc_ctrl = [colors.mc,alph];
    colors.mc_ctrl_out = [colors.mc_out,alph];
    colors.mc_ctrl_bnd = [0,0,0];%[0.2,0.2,0.9];
    
    % Distribution Heatmap Colors
    colors.diag_dist = colors.mc;
    colors.dist   = [0.9 0.1 0.1;...    % center-ish (0σ) – red or white
                    0.6 0.4 0.0;...
                    0.1 0.9 0.1;...     % around 1σ – green-ish
                    0.0 0.6 0.4;...
                    0.1 0.1 0.9;...     % around 2σ – blue-ish
                    1.0 1.0 1.0];       % tails – maybe white

    colors.dist_cmap = makeSigmaColormap(256,colors.dist);
    
    % Ellipse Colors
    colors.dist_pred = [0,0,0];
    colors.dist_avg = [0,0,0];
    colors.dist_targ = [0.3,0.7,0.3];
    colors.dist_trial = [0.7,0.3,0.3];

elseif color_scheme == "dark"
    % Figure Colors
    colors.fig = "black";
    colors.axis = "white";
    colors.text = "white";

    % Trajectory Colors
    colors.grid = [0.9,0.9,0.9];
    colors.Orb0 = [0.9,0.9,0.9];
    colors.Orbf = [0.2,0.9,0.2];
    colors.traj_shadow = [0.5,0.5,0.5,0.5];   % wall projections - context, not data
    
    % Control Colors
    colors.det = [1.0,1.0,1.0];
    colors.mc = [0.9,0.9,0.1];
    colors.mc_out = [0.9,0.3,0.2];
    % alph = 0.03;
    colors.mc_ctrl = [colors.mc,alph];
    colors.mc_ctrl_out = [colors.mc_out,alph];

    % Distribution Heatmap Colors
    colors.diag_dist = colors.mc;
    colors.dist   = [1.0 1.0 1.0;...    % center-ish (0σ)
                    1.0 1.0 0.0;...
                    1.0 0.5 0.0;...     % around 1σ
                    0.6 0.5 0.0;...
                    1.0 0.0 0.0;...     % around 2σ
                    0.0 0.0 0.0];       % tails – black
    
    colors.dist_cmap = makeSigmaColormap(256,colors.dist);
    
    % Ellipse Colors
    colors.dist_pred = [1.0,1.0,1.0];
    colors.dist_avg = [1.0,1.0,1.0];
    colors.dist_targ = [0.3,0.7,0.3];
    colors.dist_trial = [0.85,0.5,0.95];

end

fonts.title_size = 60;
fonts.tick_size = 42;
fonts.label_size = 56;
fonts.lgnd_size = 56;

% ---- Title band height ----------------------------------------------
% Vertical slice reserved above the axes for the sgtitle. With a title it
% is a fixed value; with the title off it collapses to that figure's
% right-hand pad, so the top margin mirrors the right one and the frame
% reads as evenly inset rather than leaving a blank strip.
%
% Note this is per FIGURE, not per axis set: the trajectory/control figure
% holds two axis sets side by side and they have to share a top edge, so
% both take the value derived from the right-hand (control) pad.
title_h_set = 0.1;

pad_axDist    = [0.12,0.13,0.01,0.01];
pad_axErrHist = [0.08,0.1,0.01,0.01];
pad_ax3D      = [0.13,0.05,0.07,0.01];
pad_axCtrl    = [0.08,0.1,0.01,0.01];

title_h_Dist    = localTitleHeight(use_title, title_h_set, pad_axDist(3));
title_h_ErrHist = localTitleHeight(use_title, title_h_set, pad_axErrHist(3));
title_h_TrajCtrl = localTitleHeight(use_title, title_h_set, pad_axCtrl(3));

% Axis Options
opts_axDist.colors = colors;
opts_axDist.fonts = fonts;
opts_axDist.ax_pos = [0,0,1,1-title_h_Dist];
opts_axDist.ax_pad = pad_axDist;
opts_axDist.ax_gap = 0.01;

Dist_h = 1920;
Dist_w = round(Dist_h*2/3);
opts_axErrHist.colors = colors;
opts_axErrHist.fonts = fonts;
opts_axErrHist.ax_pos = [0,0,1,1-title_h_ErrHist];
opts_axErrHist.ax_pad = pad_axErrHist;
opts_axErrHist.ax_gap = 0.01;




%% Plot the determinisitic trajectory and control profile
H.TrajCtrl.fig = figure('Color',colors.fig,'Units','pixels','Position',[10,10,Dist_h,Dist_w], ...
               'Renderer','opengl');
opengl hardwarebasic;

Type = ", Deterministic";
title_dV = "$\Delta V$ = " + string(round(Data.Det.dV_mean,3)) + " [km/s]";
if Data.Det_or_Stoch == "stochastic_gauss_zoh"
    Type = ", Stochastic";
    title_dV = "$\Delta V_\mathrm{mean}$ = " + string(round(Data.Det.dV_mean,3))+...
        ", $\Delta V_\mathrm{99}$ = " + string(round(Data.Det.dV_bound,3))+ " [km/s]";
end
localSgtitle(use_title, {Data.Name+Type,title_dV}, fonts, colors);


% Plot Deterministic Trajectory
w_3D = 0.6;
opts_ax3D.LagPts = [1,2];
opts_ax3D.colors = colors;
opts_ax3D.fonts = fonts;
opts_ax3D.ax_pos = [0,0,w_3D,1-title_h_TrajCtrl];
opts_ax3D.ax_pad = pad_ax3D;
opts_ax3D.projections = ["yz","xz"];
opts_ax3D.mc_frac = 0.25;
opts_ax3D.proj_n = 7;
H.TrajCtrl.ax3D = init_Traj3D_axis(H.TrajCtrl.fig,Data,Sys,opts_ax3D);
update_traj3D_axis(H.TrajCtrl.ax3D,Data,Sys,k);

% Plot Control Profile
opts_axCtrl.colors = colors;
opts_axCtrl.fonts = fonts;
opts_axCtrl.ax_pos = [w_3D,0,1-w_3D,1-title_h_TrajCtrl];
opts_axCtrl.ax_pad = pad_axCtrl;
opts_axCtrl.ax_gap = 0.01;
H.TrajCtrl.ctrl_axes = init_ctrl_axes(H.TrajCtrl.fig,Data,Sys,opts_axCtrl);
update_ctrl_axis(H.TrajCtrl.ctrl_axes,Data,Sys,k);


%% Plot the full distribution at final time
if Data.Det_or_Stoch == "stochastic_gauss_zoh"
    % Identify the nominal and outlying trials

    H.FullDist.fig = figure('Color',colors.fig,'Units','pixels','Position',[10,10,Dist_w,Dist_w], ...
                   'Renderer','opengl');
    localSgtitle(use_title, {"Final True State Dispersion from Reference Trajectory"}, fonts, colors);
    
    H.FullDist.axes = init_dist_axes(H.FullDist.fig,Data,Sys,opts_axDist);
    dist_data.X_mc = Data.MC_runs.X_hsts;
    dist_data.X_ref = Data.Det.X_hst;
    dist_data.P_pred = Data.Det.P_hst;
    dist_data.P_targ = Data.Det.P_Targ_hst;
    dist_data.P_trial = Data.MC_runs.P_trial_hst;
    dist_data.info.length_transfer = Data.info.length_transfer;
    update_dist_axes(H.FullDist.axes,dist_data,Sys,k);
    
    % Plot the full dispersion history
    H.FullDispHst.fig = figure('Color',colors.fig,'Units','pixels','Position',[10,10,Dist_h,Dist_w]);
    localSgtitle(use_title, {"True State Deviation History from Reference Trajectory"}, fonts, colors);
    
    H.FullDispHst.axes = init_err_hst_axes(H.FullDispHst.fig,Data,Sys,opts_axErrHist);
    FullDispHst_data.X_mc = Data.MC_runs.X_hsts;
    FullDispHst_data.X_ref = Data.Det.X_hst;
    FullDispHst_data.P_hst = Data.Det.P_hst;
    FullDispHst_data.P_trial_hst = Data.MC_runs.P_trial_hst;
    FullDispHst_data.t_hst = Data.Det.t_hst;
    FullDispHst_data.nom_idx = Data.nom_idx;
    FullDispHst_data.out_idx = Data.out_idx;
    update_err_hst_axes(H.FullDispHst.axes,FullDispHst_data,Sys,k);
    
    
    if extractBefore(Data.Feedback_type,"_") == "estimated"
        % Plot the estimated dispersion distribution at final time
        H.EstDisp.fig = figure('Color',colors.fig,'Units','pixels','Position',[10,10,Dist_w,Dist_w], ...
                       'Renderer','opengl');
        localSgtitle(use_title, {"Final Estimated State Deviation from Reference Trajectory"}, fonts, colors);
        
        H.EstDisp.axes = init_dist_axes(H.EstDisp.fig,Data,Sys,opts_axDist);
        clear("dist_data");
        dist_data.X_mc = Data.MC_runs.Xhat_hsts;
        dist_data.X_ref = Data.Det.X_hst;
        dist_data.P_pred = Data.Det.Phat_hst;
        dist_data.P_trial = Data.MC_runs.Phat_trial_hst;
        dist_data.info.length_transfer = Data.info.length_transfer;
        update_dist_axes(H.EstDisp.axes,dist_data,Sys,k);
    
        % Plot the estimated dispersion history
        H.EstDispHst.fig = figure('Color',colors.fig,'Units','pixels','Position',[10,10,Dist_h,Dist_w]);
        localSgtitle(use_title, {"Estimated State Deviation History from Reference Trajectory"}, fonts, colors);
    
        H.EstDispHst.axes = init_err_hst_axes(H.EstDispHst.fig,Data,Sys,opts_axErrHist);
        EstDispHst_data.X_mc = Data.MC_runs.Xhat_hsts;
        EstDispHst_data.X_ref = Data.Det.X_hst;
        EstDispHst_data.P_hst = Data.Det.Phat_hst;
        EstDispHst_data.P_trial_hst = Data.MC_runs.Phat_trial_hst;
        EstDispHst_data.t_hst = Data.Det.t_hst;
        EstDispHst_data.nom_idx = Data.nom_idx;
        EstDispHst_data.out_idx = Data.out_idx;
        update_err_hst_axes(H.EstDispHst.axes,EstDispHst_data,Sys,k);
        
        
        %% Plot the estimation error distribution at final time
        H.EstErr.fig = figure('Color',colors.fig,'Units','pixels','Position',[10,10,Dist_w,Dist_w], ...
                       'Renderer','opengl');
        localSgtitle(use_title, {"Final Estimation Error Dispersion"}, fonts, colors);
        
        H.EstErr.axes = init_dist_axes(H.EstErr.fig,Data,Sys,opts_axDist);
        clear("dist_data");
        dist_data.X_mc = Data.MC_runs.Xhat_hsts;
        dist_data.X_ref = Data.MC_runs.X_hsts;
        dist_data.P_pred = Data.Det.Ptild_hst;
        dist_data.P_trial = Data.MC_runs.Ptild_trial_hst;
        dist_data.info.length_transfer = Data.info.length_transfer;
        update_dist_axes(H.EstErr.axes,dist_data,Sys,k);
    
        % Plot the estimated dispersion history
        H.EstErrHst.fig = figure('Color',colors.fig,'Units','pixels','Position',[10,10,Dist_h,Dist_w]);
        localSgtitle(use_title, {"Estimation Error History"}, fonts, colors);
    
        H.EstErrHst.axes = init_err_hst_axes(H.EstErrHst.fig,Data,Sys,opts_axErrHist);
        EstErrHst_data.X_mc = Data.MC_runs.Xhat_hsts;
        EstErrHst_data.X_ref = Data.MC_runs.X_hsts;
        EstErrHst_data.P_hst = Data.Det.Ptild_hst;
        EstErrHst_data.P_trial_hst = Data.MC_runs.Ptild_trial_hst;
        EstErrHst_data.t_hst = Data.Det.t_hst;
        EstErrHst_data.nom_idx = Data.nom_idx;
        EstErrHst_data.out_idx = Data.out_idx;
        update_err_hst_axes(H.EstErrHst.axes,EstErrHst_data,Sys,k);
    end
end

end

function tf = localIsYes(v)
% Accept "yes"/"y"/"true"/"on" (any case) or a logical/numeric flag.

    if islogical(v) || isnumeric(v)
        tf = any(logical(v));
        return;
    end
    tf = ismember(lower(string(v)), ["yes","y","true","on","1"]);
end

function h = localTitleHeight(use_title, h_set, pad_right)
% Height of the band reserved above the axes for the sgtitle.
%
% With a title it is the fixed slice h_set. Without one it collapses to the
% figure's right-hand pad, so the top margin matches the right and the
% axes stay evenly inset instead of floating below an empty strip.

    if use_title
        h = h_set;
    else
        h = pad_right;
    end
end

function localSgtitle(use_title, txt, fonts, colors)
% Draw the figure title, or skip it entirely when toggled off.

    if ~use_title
        return;
    end
    sgtitle(txt, 'Interpreter','latex', 'fontsize',fonts.title_size, ...
        'Color',colors.text);
end

function [nom_idx, out_idx] = localMCOutlierIdx(Data, k)
% Identify nominal and outlying MC trials at time index k using
% a 3-sigma Mahalanobis-distance criterion.
%
% Uses:
%   Data.MC_runs.X_hsts(MC_i, k, :)
%   Data.MC_runs.P_hsts(MC_i, k, :, :)
%
% Reference mean is taken as Data.Det.X_hst(k,:).
    states = 1:6;
    X_mc = squeeze(Data.MC_runs.X_hsts(:, k, states));      % N_trials x n_state
    P_mc = squeeze(Data.Det.P_hst(k, states, states));   % N_trials x n_state x n_state
    x_ref = Data.Det.X_hst(k, states).';                    % n_state x 1

    N_trials = size(X_mc, 1);
    dM = zeros(N_trials, 1);

    for i = 1:N_trials
        dx = X_mc(i,:).' - x_ref;
        Pk = P_mc;

        % Symmetrize for numerical safety
        Pk = 0.5 * (Pk + Pk.');

        % Mahalanobis distance squared = dx' * P^{-1} * dx
        dM(i) = sqrt(dx.' * (Pk \ dx));
    end

    out_mask = dM > sqrt(chi2inv(0.99,length(states)));
    out_idx = find(out_mask);
    nom_idx = find(~out_mask);
end