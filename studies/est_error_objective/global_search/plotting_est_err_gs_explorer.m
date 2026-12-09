function H = plotting_est_err_gs_explorer(tag_dir, title_txt, opts)
%PLOTTING_EST_ERR_GS_EXPLORER Linked view of a global-search run, runs/<TAG>/.
%   Left: 3D transfers. Upper right: control norm |U| vs time. Lower right:
%   dV vs J_est for every solve (coloured by nu) with the Pareto front.
%   Each solve has one colour, its nu colour, in all three panels. Lines are
%   drawn very transparent; selected solves are drawn bold and opaque (and
%   ringed on the trade plot), and the unselected points fade to match.
%
%   Click a solve in any panel (a point, a 3D line, a control line) to toggle
%   it in/out of the selection; click empty space to clear it. Dragging still
%   rotates/pans, and scrolling zooms. The selection's names are copied to the
%   clipboard as a string array, ready to paste into the detailed-figures entries.
%
%   A second figure shows each solve's position (x, y, z [km]) and velocity
%   (km/s) as a 3x2 block on the left, and its nominal measurements as one
%   column on the right, against time - same colours, sharing the selection:
%   clicking in either window updates both.
%
%   opts.theme  : "light" (default) | "dark"
%   opts.proj   : walls for the orbits' projections (default ["yz","xz"])
%   opts.states : position/velocity panels in the second figure (default true)
%   opts.meas   : nominal-measurement panels in the second figure (default true):
%                 one per measurement component (range [km], range rate [km/s],
%                 azimuth/elevation [deg], position [km]). Needs /det/h_hst in
%                 data.h5 (replays made before it existed are skipped there).
%   opts.meas_space : third figure, the nominal measurement-space curves (default
%                 true): every pair of measurement components against each other,
%                 as a lower-triangular grid with m-1 rows (one panel for m = 2).
%                 Same colours and shared selection as the other two figures.
%                 A thin strip along its bottom marks ||h_{j+1} - h_j|| (ND) between
%                 consecutive nodes, N-1 markers per solve, against time.

    if nargin < 2; title_txt = ""; end
    if nargin < 3; opts = struct(); end
    if ~isfield(opts,'theme'); opts.theme = "light"; end
    if ~isfield(opts,'proj');  opts.proj = ["yz","xz"]; end
    if ~isfield(opts,'states'); opts.states = true; end
    if ~isfield(opts,'meas');   opts.meas = true;   end
    if ~isfield(opts,'meas_space'); opts.meas_space = true; end
    [colors, fonts] = localStyle(opts.theme);

    % ---- every entry with a data.h5 (others may still be being written) ----
    d = dir(fullfile(tag_dir, "J*"));
    d = d([d.isdir]);
    d = d(arrayfun(@(e) isfile(fullfile(e.folder, e.name, "data.h5")), d));
    n = numel(d);
    assert(n > 0, "No J*/ entries with a data.h5 in %s", tag_dir);
    names = string({d.name}).';
    dirs = string(fullfile({d.folder}, {d.name})).';
    dV = nan(n,1); J = nan(n,1); nu = nan(n,1);
    X = cell(n,1); t = cell(n,1); Umag = cell(n,1); h = cell(n,1); tn = cell(n,1);
    for i = 1:n
        txt = fileread(fullfile(dirs(i), "terms.yaml"));
        J(i)  = str2double(regexp(txt, '^J_est:\s*(\S+)', 'tokens', 'once', 'lineanchors'));
        nu(i) = str2double(regexp(txt, '^nu:\s*(\S+)',    'tokens', 'once', 'lineanchors'));
        f = fullfile(dirs(i), "data.h5");
        dV(i) = double(h5readatt(f, "/det", "dV_mean"));
        X{i} = h5read(f, "/det/X_hst").';          % h5py row-major -> transpose
        t{i} = h5read(f, "/det/t_hst");
        U = h5read(f, "/det/U_hst_sph").';
        Umag{i} = U(:,1);
        tn{i} = h5read(f, "/det/t_node_hst");
        try; h{i} = h5read(f, "/det/h_hst").'; catch; h{i} = []; end   % older replays lack it
    end
    meas_types = split(string(h5readatt(fullfile(dirs(1), "data.h5"), "/meta", "measurements")), "_");
    Data1 = load_TrajData(fullfile(dirs(1), "data.h5"));   % orbits etc. for the 3D axes
    Sys = load(fullfile(dirs(1), "Sys.mat"));

    fig = figure('Color',colors.fig, 'Units','pixels', 'Position',[10,10,1920,1280], 'Renderer','opengl');
    cmap = parula(256);
    C = interp1(linspace(0,1,size(cmap,1)), cmap, nu);   % one colour per solve, its nu colour
    a_line = 0.12;   % unselected lines' opacity
    a_pt = 0.2;      % unselected points' opacity, while something is selected
    small = @(s) round(0.75*s);   % right-hand panels are smaller than full figures

    % ---- 3D (left): base scene from the trajectory helpers, limits over every solve ----
    Data_lims = Data1;
    Data_lims.Det.X_hst = cell2mat(X);
    o3.LagPts = [1,2]; o3.colors = colors; o3.fonts = fonts;
    o3.ax_pos = [0,0,0.52,1]; o3.ax_pad = [0.13,0.05,0.07,0.01];
    o3.projections = opts.proj; o3.proj_n = 7;
    ax3D = init_Traj3D_axis(fig, Data_lims, Sys, o3);
    ax3D = update_traj3D_axis(ax3D, Data1, Sys, length(Data1.Det.t_hst));
    set([ax3D.traj, ax3D.burn, ax3D.mc, ax3D.traj_shadow, ax3D.traj_connect], 'Visible','off');
    ax3D.lgnd.AutoUpdate = 'off';
    L3 = gobjects(n,1);
    for i = 1:n
        P = X{i}(:,1:3) * Sys.Ls;
        L3(i) = plot3(ax3D.hand, P(:,1), P(:,2), P(:,3), 'Color',[C(i,:) a_line], 'LineWidth',1.5, ...
            'Tag','gs_sol', 'UserData',i);
    end

    % ---- control norm (upper right) ----
    axC = axes(fig, 'Units','normalized', 'Position',[0.59, 0.72, 0.31, 0.24]);
    localStyleAxis(axC, colors, small(fonts.tick_size));
    Lc = gobjects(n,1);
    for i = 1:n
        Lc(i) = plot(axC, t{i} * Sys.Ts / 86400, Umag{i}, 'Color',[C(i,:) a_line], 'LineWidth',1.5, ...
            'Tag','gs_sol', 'UserData',i);
    end
    xlim(axC, [0, max(cellfun(@(v) v(end), t)) * Sys.Ts / 86400]);
    ylim(axC, [-0.1 1.1]);
    xlabel(axC, 'Time [days]', 'Interpreter','latex', 'FontSize',small(fonts.label_size));
    ylabel(axC, '$\|\mathbf{U}^*\|$ [ND]', 'Interpreter','latex', 'FontSize',small(fonts.label_size));

    % ---- dV vs J_est (lower right) ----
    axT = axes(fig, 'Units','normalized', 'Position',[0.59, 0.09, 0.31, 0.53]);
    localStyleAxis(axT, colors, small(fonts.tick_size));
    [dVs, i] = sort(dV); Js = J(i);
    front = Js < [inf; cummin(Js(1:end-1))];   % Pareto front: lower J_est than every lower-dV solve
    plot(axT, dVs(front), Js(front), '-', 'Color',colors.axis, 'LineWidth',3, ...
        'DisplayName','Pareto front', 'PickableParts','none');
    sc = scatter(axT, dV, J, 160, C, 'filled', 'MarkerEdgeColor',[0.3 0.3 0.3], ...
        'AlphaData',ones(n,1), 'AlphaDataMapping','none', 'MarkerFaceAlpha','flat', 'MarkerEdgeAlpha','flat', ...
        'Tag','gs_pts', 'HandleVisibility','off');
    ring = plot(axT, nan, nan, 'o', 'MarkerSize',24, 'LineWidth',3, 'Color',colors.axis, ...
        'PickableParts','none', 'HandleVisibility','off');
    axT.YScale = 'log';
    colormap(axT, cmap); clim(axT, [0 1]);
    cb = colorbar(axT); cb.TickLabelInterpreter = 'latex'; cb.FontSize = small(fonts.tick_size);
    ylabel(cb, '$\nu$', 'Interpreter','latex', 'FontSize',small(fonts.label_size));
    axT.Position = [0.59, 0.09, 0.31, 0.53];   % colorbar would otherwise shrink the axes
    xlabel(axT, '$\Delta V$ [km/s]', 'Interpreter','latex', 'FontSize',small(fonts.label_size));
    ylabel(axT, '$J_{\mathrm{est}}$ [ND]', 'Interpreter','latex', 'FontSize',small(fonts.label_size));
    legend(axT, 'Interpreter','latex', 'Location','best', 'FontSize',small(fonts.tick_size), 'AutoUpdate','off');

    % ---- selection list (top-left of the 3D view) ----
    tip = annotation(fig, 'textbox', [0.01 0.90 0.1 0.08], 'String','', 'Visible','off', ...
        'FitBoxToText','on', 'Interpreter','tex', 'FontSize',small(fonts.tick_size)*0.7, ...
        'BackgroundColor',colors.fig, 'Color',colors.text, 'EdgeColor',colors.axis, 'Margin',8);

    % MATLAB's default interactions minus data tips (they'd fight the clicks):
    % drag rotates (3D) or pans (2D), drag on an axis's tick labels pans along it, scroll zooms
    ax3D.hand.Interactions = [rotateInteraction, rulerPanInteraction, zoomInteraction];
    axC.Interactions = [panInteraction, rulerPanInteraction, zoomInteraction];
    axT.Interactions = [panInteraction, rulerPanInteraction, zoomInteraction];

    % ---- second figure: states (3x2, left) | nominal measurements (m x 1, right) ----
    Lx = gobjects(0, n); Lm = gobjects(0, n);
    if opts.states || opts.meas
        fig2 = figure('Color',colors.fig, 'Units','pixels', 'Position',[40,40,1920,1280], 'Renderer',fig.Renderer);
        t_end = max(cellfun(@(v) v(end), t)) * Sys.Ts / 86400;
        w_states = opts.states * (1 - 0.34*opts.meas);   % figure width share of each half
        tlab = @(ax) xlabel(ax, 'Time [days]', 'Interpreter','latex', 'FontSize',small(fonts.label_size));
    end
    if opts.states
        % position x,y,z (left column) / velocity (right column)
        Lx = gobjects(6, n);
        scale = [Sys.Ls Sys.Ls Sys.Ls Sys.Vs Sys.Vs Sys.Vs];
        labs = ["$x$ [km]", "$y$ [km]", "$z$ [km]", ...
                "$\dot{x}$ [km/s]", "$\dot{y}$ [km/s]", "$\dot{z}$ [km/s]"];
        cols = {stackAxes([0, 0, w_states/2, 1], [0.065 0.08 0.015 0.03], 0.02, 3), ...
                stackAxes([w_states/2, 0, w_states/2, 1], [0.065 0.08 0.015 0.03], 0.02, 3)};
        for s = 1:6
            r = mod(s-1, 3) + 1; c = ceil(s / 3);
            ax = axes(fig2, 'Units','normalized', 'Position',cols{c}{r});
            localStyleAxis(ax, colors, small(fonts.tick_size));
            for i = 1:n
                Lx(s,i) = plot(ax, t{i} * Sys.Ts / 86400, X{i}(:,s) * scale(s), 'Color',[C(i,:) a_line], ...
                    'LineWidth',1.5, 'Tag','gs_sol', 'UserData',i);
            end
            xlim(ax, [0 t_end]);
            ylabel(ax, labs(s), 'Interpreter','latex', 'FontSize',small(fonts.label_size));
            if r < 3; ax.XTickLabel = []; else; tlab(ax); end
            ax.Interactions = [panInteraction, rulerPanInteraction, zoomInteraction];
        end
    end
    if opts.meas
        % one panel per measurement component
        [mlab, mscale, mwrap] = localMeasComponents(meas_types, Sys);
        nm = numel(mlab);
        Lm = gobjects(nm, n);
        pos = stackAxes([w_states, 0, 1 - w_states, 1], [0.065 0.08 0.015 0.03], 0.02, nm);
        for c = 1:nm
            ax = axes(fig2, 'Units','normalized', 'Position',pos{c});
            localStyleAxis(ax, colors, small(fonts.tick_size));
            for i = 1:n
                if isempty(h{i}); continue; end
                y = h{i}(:,c) * mscale(c);
                if mwrap(c); y(abs([0; diff(y)]) > 180) = nan; end   % break the line at +-180 deg wraps
                Lm(c,i) = plot(ax, t{i} * Sys.Ts / 86400, y, 'Color',[C(i,:) a_line], ...
                    'LineWidth',1.5, 'Tag','gs_sol', 'UserData',i);
            end
            xlim(ax, [0 t_end]);
            ylabel(ax, mlab(c), 'Interpreter','latex', 'FontSize',small(fonts.label_size));
            if c < nm; ax.XTickLabel = []; else; tlab(ax); end
            ax.Interactions = [panInteraction, rulerPanInteraction, zoomInteraction];
        end
        if any(cellfun(@isempty, h))
            warning('%d of %d solves have no h_hst (replayed before it was saved) and are left out of the measurement panels.', ...
                nnz(cellfun(@isempty, h)), n);
        end
    end
    if opts.states || opts.meas
        setappdata(fig2, 'gs_owner', fig);   % its clicks go to the main figure's selection
        addlistener(fig2, 'WindowMousePress', @localPress);
        addlistener(fig2, 'WindowMouseRelease', @localRelease);
    end

    % ---- third figure: measurement space, every pair of components (lower triangle) ----
    % Panel (r, c) is component r+1 against component c, so rows share a y and
    % columns share an x; m components give m-1 rows.
    Lp = gobjects(0, n); Lq = gobjects(n, 1);
    [mlab, mscale, mwrap] = localMeasComponents(meas_types, Sys);
    nm = numel(mlab);
    if opts.meas_space && nm >= 2 && ~all(cellfun(@isempty, h))
        fig3 = figure('Color',colors.fig, 'Units','pixels', 'Position',[70,70,1280,1280], 'Renderer',fig.Renderer);
        hp = cell(n,1);   % plotted units, NaN where an angle wraps at +-180 deg (breaks the curve)
        for i = 1:n
            if isempty(h{i}); continue; end
            hp{i} = h{i} .* mscale.';
            brk = any(abs([zeros(1,nm); diff(hp{i})]) > 180 & mwrap.', 2);
            hp{i}(brk,:) = nan;
        end
        k = nm - 1;
        pad = [0.11 0.24 0.02 0.02]; gap = 0.015;   % [L B R T] in figure units (bottom: room for the strip)
        w = (1 - pad(1) - pad(3) - gap*(k-1)) / k;
        hh = (1 - pad(2) - pad(4) - gap*(k-1)) / k;
        Lp = gobjects(k*(k+1)/2, n);
        axP = gobjects(k, k);
        p = 0;
        for r = 1:k
            for c = 1:r
                p = p + 1;
                ax = axes(fig3, 'Units','normalized', 'Position', ...
                    [pad(1) + (c-1)*(w+gap), 1 - pad(4) - r*hh - (r-1)*gap, w, hh]);
                localStyleAxis(ax, colors, small(fonts.tick_size));
                for i = 1:n
                    if isempty(hp{i}); continue; end
                    Lp(p,i) = plot(ax, hp{i}(:,c), hp{i}(:,r+1), 'Color',[C(i,:) a_line], ...
                        'LineWidth',1.5, 'Tag','gs_sol', 'UserData',i);
                end
                if r == k; xlabel(ax, mlab(c), 'Interpreter','latex', 'FontSize',small(fonts.label_size));
                else; ax.XTickLabel = []; end
                if c == 1; ylabel(ax, mlab(r+1), 'Interpreter','latex', 'FontSize',small(fonts.label_size));
                else; ax.YTickLabel = []; end
                ax.Interactions = [panInteraction, rulerPanInteraction, zoomInteraction];
                axP(r,c) = ax;
            end
        end
        % a column shares its x component, a row its y (linkprop: linkaxes would undo one with the other)
        links = cell(1, 2*k);
        for j = 1:k
            links{j} = linkprop(axP(j:k, j), 'XLim');
            links{k+j} = linkprop(axP(j, 1:j), 'YLim');
        end
        setappdata(fig3, 'gs_links', links);   % links only live while referenced

        % thin strip along the bottom: ||h(node j+1) - h(node j)|| for each pair of
        % consecutive nodes (N-1 markers), at the later node's time. ND measurement
        % vector (angles in rad); angle steps across +-180 deg taken the short way.
        axQ = axes(fig3, 'Units','normalized', 'Position',[pad(1), 0.075, 1 - pad(1) - pad(3), 0.08]);
        localStyleAxis(axQ, colors, small(fonts.tick_size));
        for i = 1:n
            if isempty(h{i}); continue; end
            [~, kn] = min(abs(t{i}(:).' - tn{i}(:)), [], 2);   % history point nearest each node
            dh = diff(h{i}(kn,:));
            dh(:,mwrap) = mod(dh(:,mwrap) + pi, 2*pi) - pi;
            Lq(i) = scatter(axQ, tn{i}(2:end) * Sys.Ts / 86400, vecnorm(dh, 2, 2), 60, ...
                'MarkerEdgeColor',C(i,:), 'MarkerEdgeAlpha',a_line, 'LineWidth',1.5, 'Tag','gs_sol', 'UserData',i);
        end
        xlim(axQ, [0, max(cellfun(@(v) v(end), t)) * Sys.Ts / 86400]);
        xlabel(axQ, 'Time [days]', 'Interpreter','latex', 'FontSize',small(fonts.label_size));
        ylabel(axQ, '$\|\Delta\mathbf{h}\|$ [ND]', 'Interpreter','latex', 'FontSize',small(fonts.label_size));
        axQ.Interactions = [panInteraction, rulerPanInteraction, zoomInteraction];
        setappdata(fig3, 'gs_owner', fig);
        addlistener(fig3, 'WindowMousePress', @localPress);
        addlistener(fig3, 'WindowMouseRelease', @localRelease);
    end

    S = struct('L3',L3, 'Lc',Lc, 'Lx',[Lx; Lm; Lp], 'Lq',Lq, 'sc',sc, 'ring',ring, 'tip',tip, 'axT',axT, 'dV',dV, 'J',J, 'nu',nu, ...
        'names',names, 'C',C, 'a_line',a_line, 'a_pt',a_pt, 'text',colors.text, ...
        'sel',zeros(0,1), 'press',[]);
    setappdata(fig, 'gs', S);
    % Listeners, not WindowButton*Fcn callbacks: setting those switches off the
    % axes' built-in rotate/pan/zoom. A press+release within 3 px is a click.
    addlistener(fig, 'WindowMousePress', @localPress);
    addlistener(fig, 'WindowMouseRelease', @localRelease);

    H = struct('fig',fig, 'ax3D',ax3D, 'axCtrl',axC, 'axTrade',axT, 'scatter',sc, 'names',names);
    if opts.states || opts.meas; H.figStates = fig2; end
    if exist('fig3', 'var'); H.figMeasSpace = fig3; end
end

% ========================= Selection =========================

function fig = localOwner(fig)
% The figure holding the selection: the main one, also for clicks in the states figure.
    if isappdata(fig, 'gs_owner'); fig = getappdata(fig, 'gs_owner'); end
end

function localPress(fig, evt)
    fig = localOwner(fig);
    S = getappdata(fig, 'gs');
    S.press = struct('pt', evt.Point, 'hit', evt.HitObject);
    setappdata(fig, 'gs', S);
end

function localRelease(fig, evt)
% A click toggles the solve under it in the selection; on empty space, clears it.
    fig = localOwner(fig);
    S = getappdata(fig, 'gs');
    if isempty(S.press) || norm(evt.Point - S.press.pt) > 3   % a drag: rotate/pan
        S.press = [];
        setappdata(fig, 'gs', S);
        return
    end
    hit = S.press.hit;
    S.press = [];
    k = 0;
    if isgraphics(hit) && strcmp(get(hit,'Tag'), 'gs_sol')
        k = get(hit, 'UserData');
    elseif isgraphics(hit) && strcmp(get(hit,'Tag'), 'gs_pts')
        % nearest point to the click, measured as seen (log y)
        p = S.axT.CurrentPoint(1,1:2);
        xl = xlim(S.axT); yl = log10(ylim(S.axT));
        [~, k] = min(hypot((S.dV - p(1)) / diff(xl), (log10(S.J) - log10(p(2))) / diff(yl)));
    end
    if k == 0
        S.sel = zeros(0,1);
    elseif ismember(k, S.sel)
        S.sel(S.sel == k) = [];
    else
        S.sel(end+1,1) = k;
    end
    localApply(S);
    setappdata(fig, 'gs', S);
end

function localApply(S)
% Restyle: with no selection, every line transparent in its own colour; with one,
% only the selected solves are shown (opaque, bold) everywhere but the trade plot,
% where the other points stay and fade.
    n = numel(S.L3);
    show = isempty(S.sel);
    for i = 1:n
        g = [S.L3(i); S.Lc(i); S.Lx(:,i)];
        set(g(isgraphics(g)), 'Color',[S.C(i,:) S.a_line], 'LineWidth',1.5, 'Visible',show);   % skips solves missing from a figure
        if isgraphics(S.Lq(i)); set(S.Lq(i), 'MarkerEdgeAlpha',S.a_line, 'MarkerFaceColor','none', 'LineWidth',1.5, 'Visible',show); end
    end
    for k = S.sel.'
        h = [S.L3(k); S.Lc(k); S.Lx(:,k)];
        h = h(isgraphics(h));
        set(h, 'Color',[S.C(k,:) 1], 'LineWidth',5, 'Visible','on');
        for j = 1:numel(h); uistack(h(j), 'top'); end
        if isgraphics(S.Lq(k))
            set(S.Lq(k), 'MarkerEdgeAlpha',1, 'MarkerFaceColor',S.C(k,:), 'LineWidth',2, 'Visible','on');
            uistack(S.Lq(k), 'top');
        end
    end
    if isempty(S.sel)
        S.sc.AlphaData = ones(n,1);
        set(S.ring, 'XData',nan, 'YData',nan);
        S.tip.Visible = 'off';
        return
    end
    a = S.a_pt * ones(n,1); a(S.sel) = 1;
    S.sc.AlphaData = a;
    set(S.ring, 'XData',S.dV(S.sel), 'YData',S.J(S.sel));
    S.tip.String = arrayfun(@(k) sprintf('\\color[rgb]{%g,%g,%g}\\bullet \\color{%s}%s:  \\nu = %.3f,  \\DeltaV = %.4f km/s,  J_{est} = %.4g', ...
        S.C(k,:), S.text, strrep(S.names(k), '_', '\_'), S.nu(k), S.dV(k), S.J(k)), ...
        S.sel, 'UniformOutput', false);
    S.tip.Visible = 'on';
    clipboard('copy', char("[""" + strjoin(S.names(S.sel), """, """) + """]"));
end

% ========================= Measurements =========================

function [labs, scale, wrap] = localMeasComponents(types, Sys)
% Label, ND -> plotted-units scale and "wraps at +-180 deg" flag for each
% component of the measurement vector, in the order measurement_model.py stacks them.
    labs = strings(0,1); scale = zeros(0,1); wrap = false(0,1);
    for k = 1:numel(types)
        switch lower(types(k))
            case {"position", "pos"}
                labs = [labs; "$x$ [km]"; "$y$ [km]"; "$z$ [km]"]; scale = [scale; Sys.Ls*[1;1;1]]; wrap = [wrap; false(3,1)]; %#ok<AGROW>
            case {"range", "rng"}
                labs = [labs; "Range [km]"]; scale = [scale; Sys.Ls]; wrap = [wrap; false]; %#ok<AGROW>
            case {"range-rate", "rng-rate", "rate"}
                labs = [labs; "Range rate [km/s]"]; scale = [scale; Sys.Vs]; wrap = [wrap; false]; %#ok<AGROW>
            case {"angles", "ang"}
                labs = [labs; "Azimuth [deg]"; "Elevation [deg]"]; scale = [scale; 180/pi; 180/pi]; wrap = [wrap; true; false]; %#ok<AGROW>
            otherwise
                error('Unknown measurement type "%s"', types(k));
        end
    end
end

% ========================= Style =========================

function [colors, fonts] = localStyle(theme)
% As plotting_est_err_cases (what init/update_Traj3D_axis need).
    if theme == "light"
        colors.fig = "white"; colors.axis = "black"; colors.text = "black";
        colors.grid = [0 0 0]; colors.Orb0 = [0.1 0.1 0.1]; colors.Orbf = [0.2 0.9 0.2];
    else
        colors.fig = "black"; colors.axis = "white"; colors.text = "white";
        colors.grid = [0.9 0.9 0.9]; colors.Orb0 = [0.9 0.9 0.9]; colors.Orbf = [0.2 0.9 0.2];
    end
    colors.traj_shadow = [0.5 0.5 0.5 0.5];
    fonts.title_size = 60; fonts.tick_size = 42; fonts.label_size = 56; fonts.lgnd_size = 56;
end

function localStyleAxis(ax, colors, tick_size)
    set(ax, 'Color',colors.fig, 'XColor',colors.axis, 'YColor',colors.axis, 'GridColor',colors.grid, ...
        'TickLabelInterpreter','latex', 'FontSize',tick_size);
    grid(ax,'on'); hold(ax,'on'); box(ax,'on');
end
