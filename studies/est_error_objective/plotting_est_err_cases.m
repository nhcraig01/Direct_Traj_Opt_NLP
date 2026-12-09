function H = plotting_est_err_cases(runs_dir, color_scheme, show_title, opts)
%PLOTTING_EST_ERR_CASES Estimation-error objective solves overlaid, coloured by nu.
%
%   runs_dir     : either a homotopy sweep folder (homotopy/runs/<TAG>/<entry>/,
%                  one nu_<nu>/ subfolder per solve), or a string array of solution
%                  folders (e.g. global_search/runs/<TAG>/J..._s.._nu..), nu read from
%                  each one's terms.yaml. Each needs data.h5 + Sys.mat.
%   color_scheme : "light" | "dark"
%   show_title   : "yes"/"no" (default "yes")
%   opts.nus      : which nu to plot (default: every nu_* folder with a data.h5)
%   opts.cmap     : N-by-3 colormap swept over the plotted nu range (default: blue -> yellow -> red)
%   opts.cbar_pos : [L B W H] of the colorbar in each figure (default: right edge)
%   opts.lw_end, opts.lw_mid, opts.alpha_mid : line width of the end nu (min dV,
%                   min est. error) / of the intermediate nu, and the intermediate
%                   lines' alpha (defaults 6, 2, 0.45)
%   opts.proj       : walls to project the end-nu transfers onto, any of "xy","xz","yz"
%                     (default ["xy","xz"])
%   opts.proj_n     : connector lines per projected transfer (default 7)
%   opts.proj_gray, opts.proj_alpha : how far the projections' colour is blended
%                     to gray, and their alpha (defaults 0.4, 0.35)
%   opts.title_lines : extra title lines under each figure's title (default none)
%   opts.X_lims     : extra ND states (rows, as Det.X_hst) the 3D limits/camera must
%                     also cover - e.g. every transfer's, so their figures share a view
%
% Four figures, each case coloured by its nu, the end nu bold:
%   H.TrajCtrl  - transfers (with the first case's orbits, bodies and L1/L2)
%                 next to the control profiles (|U|, azimuth, elevation)
%   H.EstErrHst - 3-sigma estimation-error (Ptild) history per state
%   H.Trade     - dV [km/s] vs J_est per nu
%   H.CovTri    - final Ptild 3-sigma ellipses / pdfs per state pair [km, km/s]

    if nargin < 2 || isempty(color_scheme); color_scheme = "light"; end
    if nargin < 3 || isempty(show_title);   show_title   = "yes";   end
    if nargin < 4 || isempty(opts);         opts = struct();        end
    use_title = localIsYes(show_title);

    runs_dir = string(runs_dir);
    if isscalar(runs_dir) && ~isempty(dir(fullfile(runs_dir, "nu_*")))
        [folders, nus] = localCaseFolders(runs_dir);
    else
        [folders, nus] = localListedFolders(runs_dir);
    end
    if isfield(opts,'nus') && ~isempty(opts.nus)
        keep = ismembertol(nus, opts.nus, 1e-9);
        folders = folders(keep);
        nus = nus(keep);
    end
    if isempty(folders)
        error('plotting_est_err_cases:noCases', 'No solution folders with a data.h5 in %s', strjoin(runs_dir, ', '));
    end

    [colors, fonts] = localStyle(color_scheme);
    if isfield(opts,'cmap') && ~isempty(opts.cmap); colors.nu_cmap = opts.cmap; end
    % colour scale spans the nu actually plotted
    nu_rng = [min(nus), max(nus)];
    if diff(nu_rng) == 0; nu_rng = nu_rng + [-0.5 0.5]; end
    C = interp1(linspace(nu_rng(1),nu_rng(2),size(colors.nu_cmap,1)), colors.nu_cmap, nus(:));
    if isfield(opts,'cbar_pos') && ~isempty(opts.cbar_pos)
        cbar_pos = opts.cbar_pos;
    else
        cbar_pos = [0.925, 0.10, 0.012, 0.80];
    end

    % End nu (min dV, min est. error) bold and drawn last; the rest thin and faded
    if ~isfield(opts,'lw_end');    opts.lw_end = 6;       end
    if ~isfield(opts,'lw_mid');    opts.lw_mid = 2;       end
    if ~isfield(opts,'alpha_mid'); opts.alpha_mid = 0.45; end
    if ~isfield(opts,'proj');       opts.proj = ["xy","xz"]; end
    if ~isfield(opts,'proj_n');     opts.proj_n = 7;         end
    if ~isfield(opts,'proj_gray');  opts.proj_gray = 0.4;    end
    if ~isfield(opts,'proj_alpha'); opts.proj_alpha = 0.35;  end
    if ~isfield(opts,'title_lines'); opts.title_lines = string.empty(1,0); end
    if ~isfield(opts,'X_lims');      opts.X_lims = [];                   end
    extra = string(opts.title_lines(:)).';
    nC = numel(nus);
    is_end = false(1,nC); is_end([1 nC]) = true;
    order = [find(~is_end), find(is_end)];
    style = @(d) localCaseStyle(d, is_end, C, opts);

    Sys = load(fullfile(folders(1), "Sys.mat"));
    Data = cell(1, numel(folders));
    for d = 1:numel(folders)
        Data{d} = load_TrajData(fullfile(folders(d), "data.h5"));
    end

    fig_h = 1920;
    fig_w = round(fig_h*2/3);
    title_h_set = 0.1;
    pad_right = 0.09;   % room for the colorbar
    % title_lines given: the trajectory figure's title is just those lines
    if ~use_title; title_h = 0.01; elseif isempty(extra); title_h = title_h_set; else; title_h = 0.04 + 0.03*numel(extra); end


    %% Transfers + control profiles
    H.TrajCtrl.fig = figure('Color',colors.fig, 'Units','pixels', ...
                            'Position',[10,10,fig_h,fig_w],'Renderer','painters');   % vector lines; opengl rasterizes them
    if isempty(extra); ttl = [string(Data{1}.Name), "Fuel vs Estimation Error Weighting"]; else; ttl = extra; end
    localSgtitle(use_title, ttl, fonts, colors);

    % 3D axes from the existing trajectory helpers, built on the first case
    % (orbits, Earth/Moon, Lagrange points, legend, camera). Its limits are
    % computed over every case's transfer, stacked into Det.X_hst for init
    % only. The first case's own transfer, burn feathers and shadows are then
    % hidden, and every case's transfer is drawn in its nu colour instead.
    w_3D = 0.6;
    Data_lims = rmfield(Data{1}, intersect(fieldnames(Data{1}), "MC_runs"));
    Data_lims.Det.X_hst = [cell2mat(cellfun(@(D) D.Det.X_hst, Data(:), 'UniformOutput', false)); opts.X_lims];

    opts_ax3D.LagPts = [1,2];
    opts_ax3D.colors = colors;
    opts_ax3D.fonts = fonts;
    opts_ax3D.ax_pos = [0,0,w_3D,1-title_h];
    opts_ax3D.ax_pad = [0.13,0.05,0.07,0.01];
    opts_ax3D.projections = opts.proj;
    opts_ax3D.proj_n = opts.proj_n;
    ax3D = init_Traj3D_axis(H.TrajCtrl.fig, Data_lims, Sys, opts_ax3D);

    Data_1 = rmfield(Data{1}, intersect(fieldnames(Data{1}), "MC_runs"));
    ax3D = update_traj3D_axis(ax3D, Data_1, Sys, length(Data_1.Det.t_hst));
    set([ax3D.traj, ax3D.burn, ax3D.mc, ax3D.traj_shadow, ax3D.traj_connect], 'Visible','off');

    ax3D.lgnd.AutoUpdate = 'off';
    ax3D.proj = localEndProjections(ax3D, Data, Sys, C, find(is_end), opts);
    ax3D.cases = gobjects(1, numel(Data));
    for d = order
        X = Data{d}.Det.X_hst(:,1:3) * Sys.Ls;
        sty = style(d);
        ax3D.cases(d) = plot3(ax3D.hand, X(:,1), X(:,2), X(:,3), sty{:});
    end
    H.TrajCtrl.ax3D = ax3D;

    % Control profiles: same panels, limits and labels as init_ctrl_axes
    axPos = stackAxes([w_3D, 0, 1-w_3D, 1-title_h], [0.08,0.1,pad_right,0.01], 0.01, 3);
    ylims  = {[-0.1 1.1], [-190 190], [-95 95]};
    yticks = {linspace(0,1,6), linspace(-180,180,5), linspace(-90,90,5)};
    ylabs  = ["$\|\mathbf{U}^*\|$ [ND]", "$U_\theta$ [deg]", "$U_\phi$ [deg]"];

    H.TrajCtrl.ctrl.hand = gobjects(1,3);
    H.TrajCtrl.ctrl.cases = gobjects(3, numel(Data));
    for i = 1:3
        ax = axes(H.TrajCtrl.fig, 'Units','normalized', 'Position', axPos{i});
        localStyleAxis(ax, colors, fonts);
        for d = order
            t_days = Data{d}.Det.t_hst(:) * Sys.Ts / (3600*24);
            sty = style(d);
            H.TrajCtrl.ctrl.cases(i,d) = plot(ax, t_days, Data{d}.Det.U_hst_sph(:,i), '-', sty{:});
        end
        t_days = Data{1}.Det.t_hst(:) * Sys.Ts / (3600*24);
        xlim(ax, [t_days(1), t_days(end)]);
        ylim(ax, ylims{i});
        set(ax, 'YTick', yticks{i});
        ylabel(ax, ylabs(i), 'Interpreter','latex', 'FontSize',fonts.label_size);
        if i < 3
            ax.XTickLabel = [];
        else
            xlabel(ax, 'Time [days]', 'Interpreter','latex', 'FontSize',fonts.label_size);
        end
        H.TrajCtrl.ctrl.hand(i) = ax;
    end

    H.TrajCtrl.cbar = localNuColorbar(H.TrajCtrl.fig, colors, fonts, nus, nu_rng, cbar_pos);
    if isfield(opts,'traj_only') && opts.traj_only; return; end   % skip the other three figures


    %% Estimation-error histories
    % Linear, per-axis limits (init/update_est_err_hst_axes), cases coloured by nu.
    H.EstErrHst.fig = figure('Color',colors.fig, 'Units','pixels', ...
                             'Position',[10,10,fig_h,fig_w], 'Renderer','opengl');
    localSgtitle(use_title, [string(Data{1}.Name), "Estimation Error History", extra], fonts, colors);

    opts_hst.colors = colors;
    opts_hst.fonts = fonts;
    opts_hst.ax_pos = [0,0,1,1-title_h];
    opts_hst.ax_pad = [0.09,0.1,pad_right,0.01];
    opts_hst.ax_gap = 0.01;
    opts_hst.colorset = C;
    opts_hst.order = order;
    opts_hst.case_style = style;
    axHst = init_est_err_hst_axes(H.EstErrHst.fig, opts_hst);
    axHst = update_est_err_hst_axes(axHst, folders, Sys, opts_hst);
    H.EstErrHst.axes = axHst;

    H.EstErrHst.cbar = localNuColorbar(H.EstErrHst.fig, colors, fonts, nus, nu_rng, cbar_pos);


    %% Objective trade: dV vs J_est
    % dV [km/s] from each data.h5, J_est and feasibility from terms.yaml.
    % Connected in nu order; open markers = solve ended infeasible.
    [~, J_est, feas] = localReadTerms(folders);
    dV = cellfun(@(D) double(D.Det.dV_mean), Data(:));
    H.Trade.fig = figure('Color',colors.fig, 'Units','pixels', 'Position',[10,10,1400,1100]);
    localSgtitle(use_title, [string(Data{1}.Name), "Fuel vs Estimation Error", extra], fonts, colors);
    ax = axes(H.Trade.fig, 'Units','normalized', 'Position',[0.16, 0.13, 0.66, 0.80-title_h]);
    localStyleAxis(ax, colors, fonts);
    plot(ax, dV, J_est, '-', 'LineWidth',2, 'Color',[0.6 0.6 0.6]);
    mid = ~is_end(:);
    scatter(ax, dV(mid & feas), J_est(mid & feas), 120, C(mid & feas,:), 'filled', 'MarkerFaceAlpha',opts.alpha_mid+0.2);
    scatter(ax, dV(mid & ~feas), J_est(mid & ~feas), 120, C(mid & ~feas,:), 'LineWidth',2);
    scatter(ax, dV(~mid & feas), J_est(~mid & feas), 600, C(~mid & feas,:), 'filled', 'MarkerEdgeColor',colors.axis, 'LineWidth',2);
    scatter(ax, dV(~mid & ~feas), J_est(~mid & ~feas), 600, C(~mid & ~feas,:), 'LineWidth',4);
    text(ax, dV(1), J_est(1), "  min $\Delta V$", 'Interpreter','latex', 'FontSize',fonts.tick_size, ...
        'Color',colors.text, 'VerticalAlignment','bottom');
    if nC > 1
        text(ax, dV(nC), J_est(nC), "  min est. error", 'Interpreter','latex', 'FontSize',fonts.tick_size, ...
            'Color',colors.text, 'VerticalAlignment','top');
    end
    xlabel(ax, '$\Delta V$ [km/s]', 'Interpreter','latex', 'FontSize',fonts.label_size);
    ylabel(ax, '$J_{\mathrm{est}}$ [ND]', 'Interpreter','latex', 'FontSize',fonts.label_size);
    H.Trade.ax = ax;
    H.Trade.cbar = localNuColorbar(H.Trade.fig, colors, fonts, nus, nu_rng, [0.85, 0.13, 0.02, 0.80-title_h]);


    %% Final estimation-error covariance, every state pair
    % 3-sigma ellipses of Ptild_f in km, km/s; diagonal: the matching 1-D pdfs.
    % Symmetric limits/ticks per state and one x10^n per group of three, as in
    % update_dist_axes.
    ns = 6;
    ND = [Sys.Ls Sys.Ls Sys.Ls Sys.Vs Sys.Vs Sys.Vs];
    P = cell(1, nC);
    for d = 1:nC
        P{d} = ND(:) .* squeeze(Data{d}.Det.Ptild_hst(end,1:ns,1:ns)) .* ND;
    end
    lim3 = 3 * max(cell2mat(cellfun(@(Pd) sqrt(diag(Pd)).', P(:), 'UniformOutput',false)), [], 1);
    lims = 1.1 * lim3;
    ticks = arrayfun(@(l) linspace(-l, l, 3), lim3, 'UniformOutput', false);

    H.CovTri.fig = figure('Color',colors.fig, 'Units','pixels', 'Position',[10,10,1920,1800]);
    localSgtitle(use_title, [string(Data{1}.Name), "Final Estimation Error Covariance", extra], fonts, colors);
    names = "\delta " + ["x","y","z","\dot{x}","\dot{y}","\dot{z}"];
    units = ["", "\mathrm{km}", "", "", "\frac{\mathrm{km}}{\mathrm{s}}", ""];
    expo = zeros(1, ns);
    for g = [1 4]
        expo(g:g+2) = max(floor(log10(lim3(g:g+2))));
    end
    g0 = [0.08, 0.07]; gW = 0.905 - 0.08 - 0.03; gH = 0.98 - title_h - 0.07;
    pw = gW/ns; ph = gH/ns; gap = 0.006;
    ell = struct('sig_lvl',3, 'pdf_npts',200);
    H.CovTri.hand = gobjects(ns, ns);
    for r = 1:ns
        for c = 1:r
            ax = axes(H.CovTri.fig, 'Units','normalized', 'Position', ...
                [g0(1)+(c-1)*pw+gap, g0(2)+(ns-r)*ph+gap, pw-2*gap, ph-2*gap]);
            localStyleAxis(ax, colors, fonts);
            ax.FontSize = round(0.65*fonts.tick_size);   % 21 small panels
            if r == c
                x = linspace(-lims(c), lims(c), 300);
                for d = order
                    s = sqrt(P{d}(c,c));
                    sty = style(d);
                    plot(ax, x, exp(-x.^2/(2*s^2)) / (s*sqrt(2*pi)), sty{:});
                end
                ax.YTick = [];
                ylim(ax, [0, 1.1*max(arrayfun(@(l) max(l.YData), findobj(ax,'Type','line')))]);
            else
                for d = order
                    pts = makeCovEllip(zeros(ns,1), P{d}, c, r, [1 1], ell);
                    sty = style(d);
                    plot(ax, pts(1,:), pts(2,:), sty{:});
                end
                ylim(ax, [-lims(r), lims(r)]);
                ax.YTick = ticks{r};
                ax.YAxis.Exponent = expo(r);
                ytickformat(ax, '%0.1f');
                ax.YAxis.SecondaryLabel.Visible = 'off';
            end
            xlim(ax, [-lims(c), lims(c)]);
            ax.XTick = ticks{c};
            ax.XAxis.Exponent = expo(c);
            xtickformat(ax, '%0.1f');
            ax.XAxis.SecondaryLabel.Visible = 'off';
            lab = @(i) axisScaleLabel(names(i), units(i), expo(i));
            if r < ns; ax.XTickLabel = []; else
                xlabel(ax, lab(c), 'Interpreter','latex', 'FontSize',round(0.8*fonts.label_size)); end
            if c > 1 || r == 1; ax.YTickLabel = []; else
                ylabel(ax, lab(r), 'Interpreter','latex', 'FontSize',round(0.8*fonts.label_size)); end
            H.CovTri.hand(r,c) = ax;
        end
    end
    H.CovTri.cbar = localNuColorbar(H.CovTri.fig, colors, fonts, nus, nu_rng, cbar_pos);
end

% ========================= Local helpers =========================

function args = localCaseStyle(d, is_end, C, opts)
% plot() name-value pairs for case d: bold at the end nu, thin + faded between.
    if is_end(d)
        args = {'LineWidth', opts.lw_end, 'Color', C(d,:)};
    else
        args = {'LineWidth', opts.lw_mid, 'Color', [C(d,:), opts.alpha_mid]};
    end
end

function h = localEndProjections(ax3D, Data, Sys, C, ends, opts)
% Wall projections of the end-nu transfers, in their nu colour blended toward
% gray and faded. Walls picked from the camera as in update_traj3D_axis
% (the far side), on the planes selected by ax3D.shadow_on = [xy, xz, yz].
    ax = ax3D.hand;
    xl = xlim(ax); yl = ylim(ax); zl = zlim(ax);
    xw = xl(1 + (cosd(ax3D.cam.az) < 0));
    yw = yl(1 + (sind(ax3D.cam.az) > 0));
    zw = zl(1 + (ax3D.cam.el < 0));
    h = gobjects(6, numel(ends));   % rows 1-3 projections, 4-6 connectors
    for k = 1:numel(ends)
        X = Data{ends(k)}.Det.X_hst(:,1:3) * Sys.Ls;
        o = ones(size(X,1),1);
        clr = [(1-opts.proj_gray)*C(ends(k),:) + opts.proj_gray*0.5, opts.proj_alpha];
        P = {{X(:,1), X(:,2), zw*o}, {X(:,1), yw*o, X(:,3)}, {xw*o, X(:,2), X(:,3)}};
        % Connectors at equal arc-length stations, as in init_Traj3D_axis
        sl = [0; cumsum(vecnorm(diff(X), 2, 2))];
        [~, idx] = min(abs(sl - linspace(0, sl(end), opts.proj_n)), [], 1);
        p = X(unique(idx),:); c = ones(size(p,1),1); e = nan(size(c));
        Q = {{[p(:,1) p(:,1) e], [p(:,2) p(:,2) e], [p(:,3) zw*c e]}, ...
             {[p(:,1) p(:,1) e], [p(:,2) yw*c e],   [p(:,3) p(:,3) e]}, ...
             {[p(:,1) xw*c e],   [p(:,2) p(:,2) e], [p(:,3) p(:,3) e]}};
        for s = find(ax3D.shadow_on)
            h(s,k) = plot3(ax, P{s}{:}, 'LineWidth',opts.lw_end, 'Color',clr);
            q = cellfun(@(M) reshape(M.',1,[]), Q{s}, 'UniformOutput', false);
            h(s+3,k) = plot3(ax, q{:}, 'LineWidth',2, 'LineStyle',':', 'Color',clr);
        end
    end
end

function [J_fuel, J_est, feas] = localReadTerms(folders)
% J_fuel, J_est and final feasibility from each folder's terms.yaml (flat
% key: value lines). feas is false only when SNOPT's final feasibility is
% printed without parentheses, i.e. outside tolerance.
    n = numel(folders);
    J_fuel = nan(n,1); J_est = nan(n,1); feas = true(n,1);
    for i = 1:n
        txt = fileread(fullfile(folders(i), "terms.yaml"));
        J_fuel(i) = str2double(regexp(txt, '^J_fuel:\s*(\S+)', 'tokens', 'once', 'lineanchors'));
        J_est(i)  = str2double(regexp(txt, '^J_est:\s*(\S+)',  'tokens', 'once', 'lineanchors'));
        f = regexp(txt, '^final_feas:\s*(\S+)', 'tokens', 'once', 'lineanchors');
        if ~isempty(f); f = strip(string(f), "'"); feas(i) = f == "null" || startsWith(f, "("); end
    end
end

function [folders, nus] = localListedFolders(list)
% The given solution folders that hold a data.h5, sorted by the nu in their terms.yaml.
    folders = list(arrayfun(@(f) isfile(fullfile(f, "data.h5")), list));
    nus = arrayfun(@(f) str2double(regexp(fileread(fullfile(f, "terms.yaml")), ...
        '^nu:\s*(\S+)', 'tokens', 'once', 'lineanchors')), folders);
    [nus, order] = sort(nus);
    folders = folders(order);
end

function [folders, nus] = localCaseFolders(runs_dir)
% Every nu_<nu> subfolder holding a data.h5, sorted by nu.
    d = dir(fullfile(runs_dir, "nu_*"));
    d = d([d.isdir]);
    folders = string.empty(1,0);
    nus = [];
    for i = 1:numel(d)
        p = string(fullfile(d(i).folder, d(i).name));
        if isfile(fullfile(p, "data.h5"))
            folders(end+1) = p;                                        %#ok<AGROW>
            nus(end+1) = str2double(extractAfter(string(d(i).name), "nu_")); %#ok<AGROW>
        end
    end
    [nus, order] = sort(nus);
    folders = folders(order);
end

function cb = localNuColorbar(fig, colors, fonts, nus, nu_rng, pos)
% nu colorbar drawn as its own axes: the colormap as a truecolor image, with
% the ticks and label explicitly on the right (MATLAB's colorbar put them on
% the left at a manual position). Truecolor leaves the figure colormap alone,
% which the Earth/Moon surfaces use. Ticks at the plotted nu when few.
    cb = axes(fig, 'Units','normalized', 'Position', pos);
    image(cb, [0 1], nu_rng, reshape(colors.nu_cmap, [], 1, 3));
    set(cb, 'YDir','normal', 'XTick',[], 'YAxisLocation','right', 'Box','on', 'Layer','top', ...
        'TickLabelInterpreter','latex', 'FontSize',fonts.tick_size, ...
        'XColor',colors.axis, 'YColor',colors.axis);
    ylim(cb, nu_rng);
    if numel(unique(nus)) <= 8; cb.YTick = unique(nus); end
    ylabel(cb, '$\nu$', 'Interpreter','latex', 'FontSize',fonts.label_size, 'Color',colors.text);
end

function [colors, fonts] = localStyle(color_scheme)
% What these figures use: plotting_results' figure and orbit colours, plus a
% colormap swept over nu (fuel only -> estimation error only).
    if color_scheme == "light"
        colors.fig  = "white";
        colors.axis = "black";
        colors.text = "black";
        colors.grid = [0.0,0.0,0.0];
        colors.Orb0 = [0.1,0.1,0.1];
        colors.Orbf = [0.2,0.9,0.2];
    elseif color_scheme == "dark"
        colors.fig  = "black";
        colors.axis = "white";
        colors.text = "white";
        colors.grid = [0.9,0.9,0.9];
        colors.Orb0 = [0.9,0.9,0.9];
        colors.Orbf = [0.2,0.9,0.2];
    else
        error('plotting_est_err_cases:scheme', 'color_scheme must be "light" or "dark"');
    end
    colors.traj_shadow = [0.5,0.5,0.5,0.5];
    % Three MATLAB default line colours: blue -> yellow -> red. They differ in
    % lightness as well as hue, so they stay distinguishable for colour-blind readers.
    nu_anchor = [0.0000 0.4470 0.7410; 0.9290 0.6940 0.1250; 0.6350 0.0780 0.1840];
    colors.nu_cmap = interp1(linspace(0,1,3), nu_anchor, linspace(0,1,256));

    % Matches plotting_results.m
    fonts.title_size = 60;
    fonts.tick_size  = 42;
    fonts.label_size = 56;
    fonts.lgnd_size  = 56;
end

function localStyleAxis(ax, colors, fonts)
    set(ax, ...
        'Color',     colors.fig, ...
        'XColor',    colors.axis, ...
        'YColor',    colors.axis, ...
        'GridColor', colors.grid, ...
        'TickLabelInterpreter', 'latex', ...
        'FontSize',  fonts.tick_size);
    grid(ax, 'on');
    hold(ax, 'on');
    box(ax, 'on');
end

function tf = localIsYes(v)
    if islogical(v) || isnumeric(v)
        tf = any(logical(v));
        return;
    end
    tf = ismember(lower(string(v)), ["yes","y","true","on","1"]);
end

function localSgtitle(use_title, txt, fonts, colors)
    if ~use_title
        return;
    end
    sgtitle(txt, 'Interpreter','latex', 'fontsize',fonts.title_size, 'Color',colors.text);
end
