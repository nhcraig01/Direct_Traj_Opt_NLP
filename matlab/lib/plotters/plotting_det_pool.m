function H = plotting_det_pool(pool_dir, color_scheme, show_title, opts)
%PLOTTING_DET_POOL Transfer + control figure for a scenario's deterministic solution pool.
%
%   pool_dir     : Results/<scenario>/deterministic_sol_pool/ - one dV<dV>_... folder
%                  per solution, each with data.h5 + Sys.mat (generate_data.py,
%                  Pool_Entry = "all")
%   color_scheme : "light" | "dark"
%   show_title   : "yes"/"no" (default "yes")
%   opts.entries    : "all" (default), n (the n lowest-dV entries), or a string
%                     array of entry folder names
%   opts.proj       : wall projections, any of "xy","xz","yz" (default ["yz","xz"])
%   opts.cmap       : colormap swept over the plotted dV range (default parula)
%   opts.cscale     : "log" (default) | "linear" - how dV maps to colour. "log"
%                     spends more of the colormap on the (usually crowded) low dV
%   opts.lw, opts.lw_hot : transfer line width, normal / hovered (defaults 3, 5)
%
% One entry: the same figure plotting_results makes for a deterministic case.
% Several: every transfer coloured by its dV (colorbar on the right). Hovering
% a transfer or one of its control lines brings it into focus - thrust/coast
% colouring, its wall projections, its controls in front - and greys out the
% rest; a box by the cursor shows its dV, seed, sigma_u, alpha, beta. Clicking
% one pins it (click empty space to unpin). The usual mouse rotate/zoom/pan
% still work; the focus holds while a button is down.

    if nargin < 2 || isempty(color_scheme); color_scheme = "light"; end
    if nargin < 3 || isempty(show_title);   show_title   = "yes";   end
    if nargin < 4 || isempty(opts);         opts = struct();        end
    if ~isfield(opts,'entries'); opts.entries = "all";        end
    if ~isfield(opts,'proj');    opts.proj = ["yz","xz"];     end
    if ~isfield(opts,'cmap');    opts.cmap = parula(256);     end
    if ~isfield(opts,'cscale');  opts.cscale = "log";         end
    if ~isfield(opts,'lw');      opts.lw = 3;                 end
    if ~isfield(opts,'lw_hot');  opts.lw_hot = 5;             end
    use_title = any(strcmpi(string(show_title), ["yes","y","true","on","1"]));

    E = localEntries(pool_dir, opts.entries);
    nE = numel(E);
    Sys = load(fullfile(E(1).dir, "Sys.mat"));
    Data = cell(1, nE);
    for d = 1:nE
        Data{d} = load_TrajData(fullfile(E(d).dir, "data.h5"));
    end
    [colors, fonts] = localStyle(color_scheme);

    fig_h = 1920; fig_w = round(fig_h*2/3);
    pad_right = 0.01 + 0.14*(nE > 1);   % room for the dV colorbar
    if use_title; title_h = 0.1; else; title_h = 0.01 + 0.08*(nE > 1); end
    H.TrajCtrl.fig = figure('Color',colors.fig, 'Units','pixels', 'Position',[10,10,fig_h,fig_w], ...
                            'Renderer','opengl');   % vector lines; opengl rasterizes them
    H.entries = E;

    % ---- Base figure: same axes helpers as plotting_results ----
    % Limits come from every plotted transfer (stacked into Det.X_hst for init
    % only), so the view is the same whatever subset is shown.
    w_3D = 0.6;
    Data_lims = Data{1};
    Data_lims.Det.X_hst = cell2mat(cellfun(@(D) D.Det.X_hst, Data(:), 'UniformOutput', false));
    opts_ax3D.LagPts = [1,2];
    opts_ax3D.colors = colors;
    opts_ax3D.fonts = fonts;
    opts_ax3D.ax_pos = [0,0,w_3D,1-title_h];
    opts_ax3D.ax_pad = [0.13,0.05,0.07,0.01];
    opts_ax3D.projections = opts.proj;
    opts_ax3D.mc_frac = 0.25;
    opts_ax3D.proj_n = 7;
    ax3D = init_Traj3D_axis(H.TrajCtrl.fig, Data_lims, Sys, opts_ax3D);
    ax3D = update_traj3D_axis(ax3D, Data{1}, Sys, length(Data{1}.Det.t_hst));

    opts_axCtrl.colors = colors;
    opts_axCtrl.fonts = fonts;
    opts_axCtrl.ax_pos = [w_3D,0,1-w_3D,1-title_h];
    opts_axCtrl.ax_pad = [0.08,0.1,pad_right,0.01];
    opts_axCtrl.ax_gap = 0.01;
    ctrl = init_ctrl_axes(H.TrajCtrl.fig, Data{1}, Sys, opts_axCtrl);
    update_ctrl_axis(ctrl, Data{1}, Sys, length(Data{1}.Det.t_hst));
    H.TrajCtrl.ax3D = ax3D;
    H.TrajCtrl.ctrl_axes = ctrl;

    if nE == 1
        localSgtitle(use_title, {Data{1}.Name+", Deterministic", ...
            "$\Delta V$ = " + string(round(Data{1}.Det.dV_mean,3)) + " [km/s]"}, fonts, colors);
        return
    end

    % ---- Every transfer, coloured by dV ----
    localSgtitle(use_title, {Data{1}.Name+", Deterministic", nE + " solutions"}, fonts, colors);
    set([ax3D.traj, ax3D.burn, ax3D.mc, ax3D.traj_shadow, ax3D.traj_connect], 'Visible','off');
    set([ctrl.axUmag.Det, ctrl.axUaz.Det, ctrl.axUel.Det], 'Visible','off');
    legend(ctrl.axUmag.hand, 'off');
    ax3D.lgnd.AutoUpdate = 'off';

    dV = [E.dV];
    dV_rng = [min(dV), max(dV)];
    if diff(dV_rng) == 0; dV_rng = dV_rng .* [0.99 1.01]; end
    if opts.cscale == "log"; f = @log10; else; f = @(v) v; end   % dV -> colour coordinate
    C = interp1(linspace(f(dV_rng(1)), f(dV_rng(2)), size(opts.cmap,1)), opts.cmap, f(dV(:)));

    S.P = gobjects(1, nE);          % transfer patches
    S.ctrl = gobjects(3, nE);       % control lines (mag, az, el)
    S.proj = gobjects(3, nE);       % wall projections (xy, xz, yz)
    S.conn = gobjects(3, nE);       % connectors to them
    S.X = cell(1, nE);
    ctrl_ax = [ctrl.axUmag.hand, ctrl.axUaz.hand, ctrl.axUel.hand];
    for d = nE:-1:1                  % highest dV first, so the best draws on top
        X = Data{d}.Det.X_hst(:,1:3) * Sys.Ls;
        n = size(X,1);
        t_days = Data{d}.Det.t_hst(:) * Sys.Ts / (3600*24);
        S.X{d} = X;
        S.P(d) = patch(ax3D.hand, 'Faces',[(1:n-1)' (2:n)'], 'Vertices',X, ...
            'FaceColor','none', 'EdgeColor',C(d,:), 'LineWidth',opts.lw, ...
            'FaceVertexCData',DetTraj2ClrDat(Data{d}, n), 'Tag','pool_sol', 'UserData',d);
        for s = 1:3
            S.proj(s,d) = plot3(ax3D.hand, nan, nan, nan, 'LineWidth',opts.lw, ...
                'Color',colors.traj_shadow, 'Visible','off', 'PickableParts','none');
            S.conn(s,d) = plot3(ax3D.hand, nan, nan, nan, 'LineWidth',2, 'LineStyle',':', ...
                'Color',colors.traj_shadow, 'Visible','off', 'PickableParts','none');
            S.ctrl(s,d) = plot(ctrl_ax(s), t_days, Data{d}.Det.U_hst_sph(:,s), '-', ...
                'LineWidth',opts.lw, 'Color',C(d,:), 'Tag','pool_sol', 'UserData',d);
        end
    end

    % Hover info box (drawn by localHover) in place of MATLAB's data tips,
    % which are dropped from these axes - rotate/zoom/pan stay.
    ax3D.hand.Interactions = [rotateInteraction, rulerPanInteraction, zoomInteraction];
    for s = 1:3; ctrl_ax(s).Interactions = [panInteraction, rulerPanInteraction, zoomInteraction]; end
    S.tip = annotation(H.TrajCtrl.fig, 'textbox', [0 0 0.1 0.1], 'String','', 'Visible','off', ...
        'FitBoxToText','on', 'Interpreter','tex', 'FontSize',round(0.6*fonts.tick_size), ...
        'BackgroundColor',colors.fig, 'Color',colors.text, 'EdgeColor',colors.axis, 'Margin',8);
    S.E = E;

    S.ax = ax3D.hand;
    S.C = C;
    S.det = colors.det;
    S.gray = [0.75 0.75 0.75];
    S.lw = opts.lw;
    S.lw_hot = opts.lw_hot;
    S.proj_on = ismember(["xy","xz","yz"], replace(lower(string(opts.proj)), ["yx","zx","zy"], ["xy","xz","yz"]));
    S.proj_n = 7;
    S.hot = 0;          % transfer in focus (0 = none)
    S.pinned = false;   % focus held by a click
    S.frozen = false;   % mouse button down
    S.press = [];       % where the button went down, and what was under it
    setappdata(H.TrajCtrl.fig, 'pool', S);
    % Listeners, not WindowButtonMotionFcn: setting a figure callback turns off
    % the axes' built-in rotate/zoom/data-tip interactions. A button held down
    % (rotate/pan drag, toolbar modes included) freezes the focus; a click
    % without a drag pins a transfer (or unpins, on empty space).
    addlistener(H.TrajCtrl.fig, 'WindowMouseMotion', @localHover);
    addlistener(H.TrajCtrl.fig, 'WindowMousePress', @localPress);
    addlistener(H.TrajCtrl.fig, 'WindowMouseRelease', @localRelease);

    H.TrajCtrl.cbar = localColorbar(H.TrajCtrl.fig, opts.cmap, dV_rng, f, colors, fonts, ...
        [0.87, 0.10, 0.012, 1 - title_h - 0.11]);   % spans the control axes
    H.TrajCtrl.sol = S;
end

% ========================= Hover =========================

function localPress(fig, evt)
% Freeze the focus while the button is down; remember where it went down.
    S = getappdata(fig, 'pool');
    S.frozen = true;
    S.press = struct('pt', evt.Point, 'd', localUnder(evt.HitObject));
    setappdata(fig, 'pool', S);
end

function localRelease(fig, evt)
% A click (released within a few pixels of the press) pins the transfer under
% it, or unpins on empty space. A drag (rotate/pan) leaves the focus as it
% was and redraws its projections for the new view.
    S = getappdata(fig, 'pool');
    S.frozen = false;
    if ~isempty(S.press) && norm(evt.Point - S.press.pt) <= 3
        d = S.press.d;
        S.pinned = d > 0;
        S = localFocus(S, d);
        localTip(S, fig, evt, d);
    elseif S.hot > 0
        localProjections(S, S.hot);
    end
    S.press = [];
    setappdata(fig, 'pool', S);
end

function localHover(fig, evt)
% Unless pinned, focus the transfer under the cursor (0 = none) and keep the
% info box beside the cursor.
    S = getappdata(fig, 'pool');
    if S.frozen || S.pinned; return; end
    d = localUnder(evt.HitObject);
    localTip(S, fig, evt, d);
    if d == S.hot; return; end
    S = localFocus(S, d);
    setappdata(fig, 'pool', S);
end

function d = localUnder(obj)
% Index of the transfer obj belongs to (a transfer patch or control line), else 0.
    d = 0;
    if isgraphics(obj) && strcmp(get(obj,'Tag'), 'pool_sol'); d = get(obj,'UserData'); end
end

function S = localFocus(S, d)
% Restyle for transfer d in focus (0 = none): it in thrust/coast colours with
% its projections and controls in front, the rest greyed out (hovering) or
% hidden (clicked, i.e. pinned).
    S.hot = d;
    nE = numel(S.P);
    for i = 1:nE
        if d == 0
            set(S.P(i), 'EdgeColor',S.C(i,:), 'EdgeAlpha',1, 'LineWidth',S.lw, 'Visible','on');
            set(S.ctrl(:,i), 'Color',S.C(i,:), 'LineWidth',S.lw, 'Visible','on');
        elseif i == d
            set(S.P(i), 'EdgeColor','interp', 'EdgeAlpha',1, 'LineWidth',S.lw_hot, 'Visible','on');
            set(S.ctrl(:,i), 'Color',S.det, 'LineWidth',S.lw_hot, 'Visible','on');
            for s = 1:3; uistack(S.ctrl(s,i), 'top'); end
        else
            set(S.P(i), 'EdgeColor',S.gray, 'EdgeAlpha',0.15, 'LineWidth',S.lw, 'Visible',~S.pinned);
            set(S.ctrl(:,i), 'Color',[S.gray 0.25], 'LineWidth',S.lw, 'Visible',~S.pinned);
        end
    end
    set([S.proj(:); S.conn(:)], 'Visible','off');
    if d > 0
        localProjections(S, d);
    end
end

function localTip(S, fig, evt, d)
% Info box for transfer d, top-left of the 3D axes: entry, dV, seed, sigma_u, alpha, beta.
    if d == 0
        S.tip.Visible = 'off';
        return
    end
    e = S.E(d);
    S.tip.String = {strrep(char(e.name), '_', '\_'), ...
        sprintf('\\DeltaV = %.5f km/s', e.dV), ...
        sprintf('seed %g,  \\sigma_u = %.2e', e.seed, e.sigma), ...
        sprintf('\\alpha = %.4f,  \\beta = %.4f', e.alpha, e.beta)};
    % Fixed spot: top-left corner of the 3D axes (the legend is top-right)
    pos = S.ax.Position;                          % normalized in the figure
    S.tip.Position(1:2) = [pos(1) + 0.01, pos(2) + pos(4) - S.tip.Position(4) - 0.01];
    S.tip.Visible = 'on';
end

function localProjections(S, d)
% Wall projections + connectors of transfer d, on the walls facing away from
% the current camera (as update_traj3D_axis picks them).
    [az, el] = view(S.ax);
    xl = xlim(S.ax); yl = ylim(S.ax); zl = zlim(S.ax);
    xw = xl(1 + (cosd(az) < 0));
    yw = yl(1 + (sind(az) > 0));
    zw = zl(1 + (el < 0));
    X = S.X{d};
    o = ones(size(X,1),1);
    P = {{X(:,1), X(:,2), zw*o}, {X(:,1), yw*o, X(:,3)}, {xw*o, X(:,2), X(:,3)}};
    sl = [0; cumsum(vecnorm(diff(X), 2, 2))];
    [~, idx] = min(abs(sl - linspace(0, sl(end), S.proj_n)), [], 1);
    p = X(unique(idx),:); c = ones(size(p,1),1); e = nan(size(c));
    Q = {{[p(:,1) p(:,1) e], [p(:,2) p(:,2) e], [p(:,3) zw*c e]}, ...
         {[p(:,1) p(:,1) e], [p(:,2) yw*c e],   [p(:,3) p(:,3) e]}, ...
         {[p(:,1) xw*c e],   [p(:,2) p(:,2) e], [p(:,3) p(:,3) e]}};
    for s = find(S.proj_on)
        set(S.proj(s,d), 'XData',P{s}{1}, 'YData',P{s}{2}, 'ZData',P{s}{3}, 'Visible','on');
        q = cellfun(@(M) reshape(M.',1,[]), Q{s}, 'UniformOutput', false);
        set(S.conn(s,d), 'XData',q{1}, 'YData',q{2}, 'ZData',q{3}, 'Visible','on');
    end
end

% ========================= Local helpers =========================

function E = localEntries(pool_dir, sel)
% Pool entries with a data.h5, sorted by dV, filtered by opts.entries.
    d = dir(fullfile(pool_dir, "dV*"));
    d = d([d.isdir]);
    E = struct('name',{}, 'dir',{}, 'dV',{}, 'seed',{}, 'sigma',{}, 'alpha',{}, 'beta',{});
    for i = 1:numel(d)
        p = string(fullfile(d(i).folder, d(i).name));
        if ~isfile(fullfile(p, "data.h5")); continue; end
        e.name = string(d(i).name);
        e.dir = p;
        e.dV = str2double(regexp(d(i).name, '^dV([\d.]+)', 'tokens', 'once'));
        tok = regexp(d(i).name, '_s(\d+)_sig([\d.eE+-]+)', 'tokens', 'once');   % none for _legacy
        if isempty(tok); tok = {'', ''}; end
        e.seed = str2double(tok{1});
        e.sigma = str2double(tok{2});
        e.alpha = localScalar(fullfile(p, "sol.h5"), "/alpha");
        e.beta = localScalar(fullfile(p, "sol.h5"), "/beta");
        E(end+1) = e; %#ok<AGROW>
    end
    if isempty(E)
        error('plotting_det_pool:empty', 'No entries with a data.h5 under %s - run generate_data.py with Pool_Entry = "all"', pool_dir);
    end
    [~, order] = sort([E.dV]);
    E = E(order);
    if isnumeric(sel)
        E = E(1:min(sel, numel(E)));
    elseif ~any(strcmpi(string(sel), "all"))
        E = E(ismember([E.name], string(sel)));
        if isempty(E); error('plotting_det_pool:none', 'None of the requested entries have a data.h5'); end
    end
end

function v = localScalar(file, ds)
    try
        v = double(h5read(file, ds)); v = v(1);
    catch
        v = NaN;
    end
end

function cb = localColorbar(fig, cmap, rng, f, colors, fonts, pos)
% dV colorbar as its own axes (a truecolor image), ticks on the right - the
% figure colormap is left alone for the Earth/Moon surfaces. Drawn in the
% colour coordinate f(dV) (log10 or identity) and labelled in dV [km/s].
    cb = axes(fig, 'Units','normalized', 'Position', pos);
    image(cb, [0 1], f(rng), reshape(cmap, [], 1, 3));
    set(cb, 'YDir','normal', 'XTick',[], 'YAxisLocation','right', 'Box','on', 'Layer','top', ...
        'TickLabelInterpreter','latex', 'FontSize',fonts.tick_size, ...
        'XColor',colors.axis, 'YColor',colors.axis);
    ylim(cb, f(rng));
    % ticks at round dV values inside the range, ends included
    nice = [0.05 0.1 0.15 0.2 0.25 0.3 0.4 0.5 0.6 0.8 1 1.25 1.5 2 2.5 3 4 5 6 8 10];
    tk = unique([rng(1), nice(nice > rng(1)*1.04 & nice < rng(2)/1.04), rng(2)]);
    set(cb, 'YTick', f(tk), 'YTickLabel', compose('%.3g', tk));
    ylabel(cb, '$\Delta V$ [km/s]', 'Interpreter','latex', 'FontSize',fonts.label_size, 'Color',colors.text);
end

function [colors, fonts] = localStyle(color_scheme)
% The plotting_results colours the trajectory/control helpers need.
    if color_scheme == "light"
        colors.fig  = "white";  colors.axis = "black";  colors.text = "black";
        colors.grid = [0.0,0.0,0.0];
        colors.Orb0 = [0.1,0.1,0.1];
        colors.det  = [0.0,0.0,0.0];
        colors.mc   = [0.2,0.3,0.9];
        colors.mc_ctrl_bnd = [0,0,0];
    else
        colors.fig  = "black";  colors.axis = "white";  colors.text = "white";
        colors.grid = [0.9,0.9,0.9];
        colors.Orb0 = [0.9,0.9,0.9];
        colors.det  = [1.0,1.0,1.0];
        colors.mc   = [0.9,0.9,0.1];
        colors.mc_ctrl_bnd = [1,1,1];
    end
    colors.Orbf = [0.2,0.9,0.2];
    colors.traj_shadow = [0.5,0.5,0.5,0.5];
    colors.mc_traj = [0.5,0.5,0.5,0.15];
    colors.mc_out = [0.9,0.3,0.2];
    colors.mc_ctrl = [colors.mc, 0.3];
    colors.mc_ctrl_out = [colors.mc_out, 0.3];

    fonts.title_size = 60;
    fonts.tick_size  = 42;
    fonts.label_size = 56;
    fonts.lgnd_size  = 56;
end

function localSgtitle(use_title, txt, fonts, colors)
    if ~use_title; return; end
    sgtitle(txt, 'Interpreter','latex', 'fontsize',fonts.title_size, 'Color',colors.text);
end
