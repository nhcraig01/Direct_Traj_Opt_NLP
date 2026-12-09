function H = vid_makeFrame_init(Data,Sys,color_scheme)
% Build figure, axes, and graphic objects ONCE. Return handles.
% Data.t is evenly spaced time; cfg can hold limits, colors, bin edges, etc.

% Format Axis Locations
W_fig_px = 1920;
a = 80;
b = 10;
c = 20;
t = 120;
R_3D = 0.7;

A_mat = [1 -3 0 -5 0;...
        0 0 0 -5 0;...
        0 -1 0 -5 -1;...
        0 -3 -4 0 0];
B_mat = [1 0 6 0;...
        -2 0 6 0;...
        0 0 6 -1;...
        0 6 0 -1];
tmp_in = [W_fig_px;a;b;c;t];
tmp_out = B_mat\A_mat*tmp_in;
W_C = tmp_out(1);
H_C = tmp_out(2);
D = tmp_out(3);
H_fig_px = tmp_out(4);

W_3D = R_3D*W_C;
H_3D = R_3D*(3*H_C+2*b);
x_3D = (W_C-W_3D)/2;
y_3D = (H_3D-(3*H_C+2*b))/2;

fig_ND_arr = [W_fig_px H_fig_px W_fig_px H_fig_px];

N_trials = length(Data.MC_runs.X_hsts(:,1,1));
alph = 0.1/log10(N_trials);
if color_scheme == "light"
    % Figure Colors
    colors.fig = "white";
    colors.axis = "black";
    colors.text = "black";
    colors.grid = [0.0,0.0,0.0];
    
    % Trajectory Colors
    colors.Orb0 = [0.1,0.1,0.1];
    colors.Orbf = [0.2,0.9,0.2];
    
    % Control Colors
    colors.det = [0.0,0.0,0.0];
    colors.mc = [0.2,0.3,0.9];
    colors.mc_ctrl = [colors.mc,alph];
    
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
    colors.dist_targ = [0.3,0.7,0.3];

elseif color_scheme == "dark"
    % Figure Colors
    colors.fig = "black";
    colors.axis = "white";
    colors.text = "white";

    % Trajectory Colors
    colors.grid = [0.9,0.9,0.9];
    colors.Orb0 = [0.9,0.9,0.9];
    colors.Orbf = [0.2,0.9,0.2];
    
    % Control Colors
    colors.det = [1.0,1.0,1.0];
    colors.mc = [0.9,0.9,0.1];
    colors.mc_ctrl = [colors.mc,alph];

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
    colors.dist_targ = [0.3,0.7,0.3];

end

H.fig = figure('Color',colors.fig,'Units','pixels','Position',[10 60 W_fig_px H_fig_px], ...
               'Renderer','opengl');
opengl hardwarebasic;

H.title_str.Type = ", Stochastic";
H.title_str.MC = ", $N_\mathrm{MC}$ = " + sprintf('%0.0d',N_trials);
H.title_str.dV = "$\Delta V_\mathrm{mean}$ = " + sprintf('%.3f',Data.Det.dV_mean)+...
           ", $\Delta V_\mathrm{99}$ = " + sprintf('%.3f',Data.Det.dV_bound)+ ...
           " [km/s], t = ";
H.title_str.T = " [days]";
H.title = sgtitle({}, 'Interpreter','latex','fontsize',22,'Color',colors.text);

fonts.tick_size = 10;
fonts.label_size = 16;
fonts.lgnd_size = 14;

% --- 3D Trajectory Plot (tile 1) ---
opts_ax3D.LagPts = [1,2];
opts_ax3D.colors = colors;
opts_ax3D.fonts = fonts;
opts_ax3D.ax_pos = [0,0.45,1/3,0.45];
opts_ax3D.ax_pad = [0.04,0.04,0.01,0.01]+0.02;

H.traj3D_axes = init_Traj3D_axis(H.fig,Data,Sys,opts_ax3D);


% --- Control History Plot (tile 4) ---
% Format Tiled Control Figures
opts_axCtrl.colors = colors;
opts_axCtrl.fonts = fonts;
opts_axCtrl.ax_pos = [0,0,1/3,0.45];
opts_axCtrl.ax_pad = [0.04,0.04,0.01,0.01];
opts_axCtrl.ax_gap = 0.01;
H.ctrl_axes = init_ctrl_axes(H.fig,Data,Sys,opts_axCtrl);

% --- MC Distribution Projections (tiles 2,3,5,6) ---
opts_axDist.colors = colors;
opts_axDist.fonts = fonts;
opts_axDist.ax_pos = [1/3,0,2/3,0.9];
opts_axDist.ax_pad = [0.04,0.04,0.01,0.01];
opts_axDist.ax_gap = 0.02;
H.dist_axes = init_dist_axes(H.fig,Data,Sys,opts_axDist);


end
