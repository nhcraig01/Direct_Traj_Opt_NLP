function H = plotting_integrator_study(results_file, color_scheme, show_title, layout, metric)
%PLOTTING_INTEGRATOR_STUDY Bar charts for the heyoka vs diffrax trade study.
%
%   results_file : integrator_study/results.h5 (written by run_study.py) -
%                  /solves: one row per (case, integrator) solve
%   color_scheme : "light" | "dark"
%   show_title   : "yes"/"no" (default "yes")
%   layout       : "paper" (default) - 1920x1280, same fonts as
%                  plotting_results/plotting_CRLB; "auto" - MATLAB default size
%   metric       : what the bars show (default "solve_time")
%       "solve_time"  SNOPT solve time [s] (log scale), each bar split into
%                     function evaluations + SNOPT-internal time, function
%                     share on top of each bar, heyoka's speedup inside its bar
%       "ms_per_call" time per function evaluation [ms] (log scale), heyoka's
%                     speedup just above its bar
%       "objective"   J* of every solve (log scale) - matching bars mean
%                     both integrators reached the same solution
%
% One row of panels - deterministic, true state, estimated state - each only
% if that group has results, widths following its number of cases. Bars are
% grouped per case: diffrax then heyoka.

    if nargin < 2 || isempty(color_scheme); color_scheme = "light"; end
    if nargin < 3 || isempty(show_title);   show_title   = "yes";   end
    if nargin < 4 || isempty(layout);       layout       = "paper"; end
    if nargin < 5 || isempty(metric);       metric       = "solve_time"; end
    use_title = localIsYes(show_title);
    auto = layout == "auto";
    [colors, fonts, sz] = localStyle(color_scheme, auto);

    S = localReadGroup(results_file, "/solves");

    groups = { "det_", "Deterministic"
               "tss_", "True state"
               "ess_", "Est. state" };
    all_cases = unique(S.case, 'stable');
    present = false(size(groups,1), 1);
    for g = 1:size(groups,1); present(g) = any(startsWith(all_cases, groups{g,1})); end
    groups = groups(present, :);
    nG = size(groups,1);
    if nG == 0; error('plotting_integrator_study:empty', 'No results for metric "%s" yet.', metric); end

    % Panel widths follow the case count (at least 2, so a one-case panel
    % still has room for its title).
    nCase = zeros(nG,1);
    for g = 1:nG; nCase(g) = sum(startsWith(all_cases, groups{g,1})); end
    wts = max(nCase, 2);

    switch metric
        case "solve_time"
            ylab = "\mathrm{solve\ time}\ [\mathrm{s}]";
            ttl  = "Total Solve Time: Function-Evaluation Share and Heyoka Speedup";
            yscale = "log";
        case "ms_per_call"
            ylab = "\mathrm{time\ per\ evaluation}\ [\mathrm{ms}]";
            ttl  = "Time per Function Evaluation";
            yscale = "log";
        case "objective"
            ylab = "J^*";
            ttl  = "Optimal Objective Value $J^*$";
            yscale = "log";
        otherwise; error('plotting_integrator_study:metric', 'Unknown metric "%s"', metric);
    end

    fig_h = 1280;
    pad = [0.09, 200/fig_h, 0.01, 150/fig_h];      % [L B R T]: rotated case labels below, legend + panel titles above
    if use_title; title_h = 100/fig_h; else; title_h = 0; end
    gap = 0.05;
    W = 1 - pad(1) - pad(3) - (nG-1)*gap;
    if auto
        H.fig = figure('Color',colors.fig, 'Renderer','painters');   % CPU renderer - see below
        tl = tiledlayout(H.fig, 1, sum(wts), 'TileSpacing','compact', 'Padding','compact');
        if use_title
            title(tl, ttl, 'Interpreter','latex', ...
                  'FontSize',fonts.title_size, 'Color',colors.text);
        end
    else
        % 'painters' (CPU, vector) rather than 'opengl': MATLAB's OpenGL path
        % crashes on this Mac, and flat 2-D bars don't need the GPU.
        H.fig = figure('Color',colors.fig, 'Units','pixels', 'Position',[10,10,1920,fig_h], 'Renderer','painters');
        if use_title
            sgtitle(ttl, 'Interpreter','latex', ...
                    'FontSize',fonts.title_size, 'Color',colors.text);
        end
    end

    H.ax = gobjects(1, nG);
    x_left = pad(1);
    for g = 1:nG
        cases = all_cases(startsWith(all_cases, groups{g,1}));
        n = numel(cases);
        if auto
            ax = nexttile(tl, [1 wts(g)]);
        else
            w = W * wts(g) / sum(wts);
            ax = axes(H.fig, 'Units','normalized', ...
                      'Position',[x_left, pad(2), w, 1 - title_h - pad(2) - pad(4)]);
            x_left = x_left + w + gap;
        end
        H.ax(g) = ax;
        hold(ax,'on'); box(ax,'on'); grid(ax,'on');
        set(ax, 'Color',colors.fig, 'XColor',colors.axis, 'YColor',colors.axis, 'GridColor',colors.grid, ...
            'TickLabelInterpreter','latex', 'FontSize',fonts.tick_size, 'YScale',yscale, ...
            'XLim',[0.5, n + 0.5], 'XTick',1:n, 'XTickLabel',localCaseLabel(cases, groups{g,1}), ...
            'XTickLabelRotation',30);

        switch metric
            case "ms_per_call"
                Y = [localGet(S, cases, "diffrax", metric), localGet(S, cases, "heyoka", metric)];
                lo = localLogFloor(Y);                    % log axis: bars rise from the bottom decade
                xc = localGroupedBars(ax, Y, [colors.diffrax; colors.heyoka], ["Diffrax", "Heyoka"], 0.8, lo, sz);
                % How much faster heyoka is, just above its (short) bar.
                localSpeedup(ax, xc(2,:), Y(:,2), Y(:,1)./Y(:,2), fonts, "above", colors.text);
                ylim(ax, [lo, 2*max(Y(isfinite(Y)))]);

            case "solve_time"
                % Total solve time per bar, split into function evaluations
                % (bottom, integrator color) and SNOPT-internal time (top,
                % grey). Each bar's function share is printed on top of it,
                % and heyoka's overall speedup inside its bar.
                f  = [localGet(S, cases, "diffrax", "func_time"),  localGet(S, cases, "heyoka", "func_time")];
                st = [localGet(S, cases, "diffrax", "solve_time"), localGet(S, cases, "heyoka", "solve_time")];
                lo = localLogFloor(f);                    % log axis: bars rise from the bottom decade
                xc = localGroupedBars(ax, f, [colors.diffrax; colors.heyoka], ["Diffrax", "Heyoka"], 0.8, lo, sz);
                bw = 0.8/2;
                ok = isfinite(st) & isfinite(f);
                xs = xc.'; xs = xs(ok); fs = f(ok); ss = st(ok);
                localRects(ax, xs - bw/2, xs + bw/2, fs, ss, colors.snopt);
                for i = 1:numel(xs)
                    text(ax, xs(i), ss(i), sprintf('$%.0f\\%%$', 100*fs(i)/ss(i)), ...
                         'Interpreter','latex', 'FontSize',fonts.annot_size, 'Color',colors.text, ...
                         'HorizontalAlignment','center', 'VerticalAlignment','bottom');
                end
                localKey(ax, colors.snopt, "SNOPT total", sz);
                % How much faster heyoka's whole solve is, inside its bar
                % (in the function segment).
                localSpeedup(ax, xc(2,:), f(:,2), st(:,1)./st(:,2), fonts, "inside", colors.text);
                ylim(ax, [lo, 3*max(st(isfinite(st)))]);   % headroom for the share labels

            case "objective"
                Y = [localGet(S, cases, "diffrax", "J"), localGet(S, cases, "heyoka", "J")];
                lo = localLogFloor(Y);                    % log axis: bars rise from the bottom decade
                localGroupedBars(ax, Y, [colors.diffrax; colors.heyoka], ["Diffrax", "Heyoka"], 0.8, lo, sz);
                ylim(ax, [lo, 2*max(Y(isfinite(Y)))]);
        end

        if g == 1
            ylabel(ax, "$" + ylab + "$", 'Interpreter','latex', 'FontSize',fonts.label_size);
        end
        title(ax, groups{g,2}, 'Interpreter','latex', 'FontSize',fonts.tick_size, 'Color',colors.text);
    end

    % One horizontal legend above the panels.
    H.lgnd = legend(H.ax(1), 'Interpreter','latex', 'FontSize',fonts.lgnd_size, ...
                    'Orientation','horizontal', 'TextColor',colors.text, 'Color',colors.fig, ...
                    'EdgeColor',colors.axis);
    if auto
        H.lgnd.Layout.Tile = 'north';
    else
        H.lgnd.Units = 'normalized';
        H.lgnd.Position(1:2) = [0.5 - H.lgnd.Position(3)/2, 1 - title_h - pad(4) + 70/fig_h];
    end
end

% ========================= Local helpers =========================

function xc = localGroupedBars(ax, Y, cols, names, total_w, base, sz)
% Grouped bars (MATLAB's bar() won't group a single case): Y is nCase x
% nSeries, bar j of case i centred at xc(j,i), rising from base. Each series
% is ONE patch; its legend key is a marker swatch.
    [n, m] = size(Y);
    w = total_w / m;
    xc = zeros(m, n);
    for j = 1:m
        xc(j,:) = (1:n) + (j - (m+1)/2) * w;
        ok = isfinite(Y(:,j)).';
        localRects(ax, xc(j,ok) - w/2, xc(j,ok) + w/2, repmat(base, 1, sum(ok)), Y(ok,j).', cols(j,:));
        localKey(ax, cols(j,:), names(j), sz);
    end
end

function localSpeedup(ax, x, y_top, ratio, fonts, where, text_color)
% "N.Nx" (how much faster heyoka is) on each heyoka bar, rotated to run up
% the bar. where = "inside": ending just below the top of the given segment,
% white on the bar color. "above": starting just above the bar's top, in the
% normal text color.
    for i = 1:numel(x)
        if ~(isfinite(ratio(i)) && isfinite(y_top(i)) && y_top(i) > 0); continue; end
        if where == "inside"
            y = y_top(i)/1.15; align = 'right'; clr = 'white';
        else
            y = y_top(i)*1.15; align = 'left';  clr = text_color;
        end
        text(ax, x(i), y, sprintf('$%.1f\\times$', ratio(i)), ...
             'Interpreter','latex', 'FontSize',fonts.annot_size, 'Color',clr, 'Rotation',90, ...
             'HorizontalAlignment',align, 'VerticalAlignment','middle');
    end
end

function localRects(ax, x0, x1, y0, y1, col)
% Filled rectangles [x0,x1] x [y0,y1] as a single patch object.
    k = numel(x0);
    if k == 0; return; end
    x0 = x0(:); x1 = x1(:); y0 = y0(:); y1 = y1(:);
    V = [x0 y0; x1 y0; x1 y1; x0 y1];               % 4k x 2, grouped by corner
    F = (1:k).' + k*(0:3);                          % face i -> its 4 corners
    patch(ax, 'Faces',F, 'Vertices',V, 'FaceColor',col, 'EdgeColor','none', 'HandleVisibility','off');
end

function localKey(ax, col, name, sz)
% Legend swatch: an undrawn square marker (no empty patches in the renderer).
    plot(ax, NaN, NaN, 's', 'LineStyle','none', 'MarkerSize',sz.key, ...
         'MarkerFaceColor',col, 'MarkerEdgeColor',col, 'DisplayName',name);
end

function lo = localLogFloor(Y)
% Bottom of a log axis: the decade below the smallest positive value.
    v = Y(isfinite(Y) & Y > 0);
    if isempty(v); lo = 1e-3; else; lo = 10^floor(log10(min(v))); end
end

function v = localGet(S, cases, integrator, field)
% Column of S.(field) for these cases and one integrator (NaN where missing).
    v = nan(numel(cases), 1);
    for i = 1:numel(cases)
        k = find(S.case == cases(i) & S.integrator == integrator, 1);
        if ~isempty(k); v(i) = S.(field)(k); end
    end
end

function labels = localCaseLabel(cases, prefix)
% "det_NRHO_s1" -> "NRHO s1", "tss_NHO" -> "N-HO"
    labels = erase(cases, prefix);
    labels = replace(labels, "NHO", "N-HO");
    labels = replace(labels, "LYAP", "HO$\rightarrow$Lyap");
    labels = replace(labels, "_", " ");
    labels = labels(:).';
end

function R = localReadGroup(file, group)
% Every dataset in an HDF5 group as a struct field, strings as string arrays.
    info = h5info(file, group);
    n = info.Datasets(1).Dataspace.Size;
    R = struct();
    for d = 1:numel(info.Datasets)
        name = info.Datasets(d).Name;
        v = h5read(file, group + "/" + name);
        if ischar(v)
            % Fixed-length strings can come back as a char matrix.
            if size(v,1) ~= n; v = v.'; end
            v = cellstr(v);
        end
        if iscell(v) || isstring(v)
            v = strip(erase(string(v(:)), char(0)));
        else
            v = double(v(:));
        end
        R.(name) = v;
    end
end

function [colors, fonts, sz] = localStyle(color_scheme, auto)
    if color_scheme == "light"
        colors.fig  = "white";
        colors.axis = "black";
        colors.text = "black";
        colors.grid = [0.0,0.0,0.0];
        colors.snopt = [0.80,0.80,0.80];
    elseif color_scheme == "dark"
        colors.fig  = "black";
        colors.axis = "white";
        colors.text = "white";
        colors.grid = [0.9,0.9,0.9];
        colors.snopt = [0.35,0.35,0.35];
    else
        error('plotting_integrator_study:scheme', 'color_scheme must be "light" or "dark"');
    end
    colors.diffrax = [0.2,0.3,0.9];
    colors.heyoka  = [0.9,0.45,0.1];

    if auto
        fonts.title_size = 14;
        fonts.tick_size  = 10;
        fonts.label_size = 12;
        fonts.lgnd_size  = 10;
        fonts.annot_size = 9;
    else
        % Matches plotting_results.m / plotting_CRLB.m - same document.
        fonts.title_size = 60;
        fonts.tick_size  = 42;
        fonts.label_size = 56;
        fonts.lgnd_size  = 56;
        fonts.annot_size = 32;
    end
    if auto; sz.key = 8; else; sz.key = 30; end
end

function tf = localIsYes(v)
    if islogical(v) || isnumeric(v)
        tf = any(logical(v));
        return;
    end
    tf = ismember(lower(string(v)), ["yes","y","true","on","1"]);
end
