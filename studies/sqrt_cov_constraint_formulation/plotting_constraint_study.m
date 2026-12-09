function H = plotting_constraint_study(results_file, color_scheme, show_title, layout, opts)
%PLOTTING_CONSTRAINT_STUDY Summary grid for the terminal covariance constraint trade study.
%
%   results_file : covariance_constraint_study/results.h5 (written by
%                  run_study.py) - a flat table, one dataset per field.
%   color_scheme : "light" | "dark"
%   show_title   : "yes"/"no" (default "yes") - papers usually want it off,
%                  since the caption carries the same information.
%   layout       : "paper" (default) - 1920x1280 px figure with the same
%                  fonts and line weights as plotting_results/plotting_CRLB,
%                  hand-placed axes (stackAxes).
%                  "auto" - MATLAB's default figure size, tiledlayout and
%                  default-scale fonts, for a quick look on a small screen.
%   opts         : struct, every field optional (a bare [a_min a_max] is
%                  also accepted, as opts.a_range)
%       .a_range   [a_min a_max] - only runs with a in this range
%       .shapes    which constraint shapes to draw, e.g. ["lin","hyb"]
%                  (default: every shape in the file)
%       .metrics   which rows, from "J", "J_norm" (J over that scenario's
%                  full-covariance baseline, log scale), "KL", "solve_time",
%                  "majors", "func_calls", "final_feas"
%                  (default ["J","KL","solve_time"])
%       .baseline  draw the full-covariance baseline (default true)
%       .feas_tol  a run counts as feasible (filled marker) when its final
%                  feasibility is <= this (default 1e-3) - looser than
%                  SNOPT's own 1e-6, which flags near misses as infeasible
%       .scenarios which columns (default: every scenario in the file)
%       .ylim      [lo hi] y-range for every panel (default: MATLAB's). Runs
%                  outside it are pinned to that edge with their usual marker
%                  (filled/hollow by feasibility, like every other point).
%
% One figure. Columns are scenarios, rows are metrics, each against the
% constraint base a on an evenly spaced categorical axis (one slot per base).
% Values are plotted as they are: each shape is one marker series, infeasible
% runs are hollow, and MATLAB picks the y limits. The full-covariance baseline
% is a horizontal reference line plus a star at its equivalent base sqrt(10).
% The legend sits above the panels.

    if nargin < 2 || isempty(color_scheme); color_scheme = "light"; end
    if nargin < 3 || isempty(show_title);   show_title   = "yes";   end
    if nargin < 4 || isempty(layout);       layout       = "paper"; end
    if nargin < 5 || isempty(opts);         opts         = struct(); end
    if isnumeric(opts); opts = struct('a_range', opts); end
    use_title = localIsYes(show_title);
    auto = layout == "auto";

    [colors, fonts, sz] = localStyle(color_scheme, auto);
    R = localReadResults(results_file);

    keep = true(size(R.J));
    if isfield(opts,'a_range') && ~isempty(opts.a_range)
        keep = keep & R.a >= opts.a_range(1) & R.a <= opts.a_range(2);
    end
    if isfield(opts,'scenarios') && ~isempty(opts.scenarios)
        keep = keep & ismember(R.scenario, string(opts.scenarios));
    end
    R = structfun(@(v) v(keep), R, 'UniformOutput', false);

    scenarios = unique(R.scenario, 'stable');
    nCol = numel(scenarios);

    shapes = setdiff(unique(R.shape, 'stable'), "baseline", 'stable');
    if isfield(opts,'shapes') && ~isempty(opts.shapes)
        shapes = intersect(string(opts.shapes), shapes, 'stable');
    end
    show_base = ~isfield(opts,'baseline') || opts.baseline;
    feas_tol = 1e-3;
    if isfield(opts,'feas_tol') && ~isempty(opts.feas_tol); feas_tol = opts.feas_tol; end
    ylim_fix = [];
    if isfield(opts,'ylim') && ~isempty(opts.ylim); ylim_fix = opts.ylim; end
    if isfield(R, 'final_feas')
        ok = R.final_feas <= feas_tol;      % NaN (no SNOPT log) counts as infeasible
    else
        ok = R.feasible == 1;                % files written before final_feas existed
    end

    % Objective over each scenario's full-covariance baseline, so the
    % baseline sits at 1 in every column.
    R.J_norm = nan(size(R.J));
    for sc = scenarios.'
        b = find(R.scenario == sc & R.shape == "baseline", 1);
        if ~isempty(b); R.J_norm(R.scenario == sc) = R.J(R.scenario == sc) / R.J(b); end
    end

    % KL a perfect prediction still shows from MC sampling alone: 95th
    % percentile for a 6x6 covariance at 1000 trials (mean is n(n+1)/(4N)).
    KL_noise = 0.017;

    % Every plottable metric: field, y label, y scale.
    all_rows = { 'J',          "J^*",                                "linear"
                 'J_norm',     "J^* / J^*_{\mathrm{full\ cov}}",      "log"
                 'KL',         "\mathrm{KL}",                        "log"
                 'solve_time', "\mathrm{solve\ time}\ [\mathrm{s}]", "linear"
                 'majors',     "\mathrm{majors}",                    "linear"
                 'func_calls', "\mathrm{function\ calls}",           "linear"
                 'final_feas', "\mathrm{final\ feasibility}",        "log" };
    metrics = ["J", "KL", "solve_time"];
    if isfield(opts,'metrics') && ~isempty(opts.metrics); metrics = string(opts.metrics); end
    [found, idx] = ismember(metrics, string(all_rows(:,1)));
    if ~all(found)
        error('plotting_constraint_study:metric', 'Unknown metric(s): %s', strjoin(metrics(~found), ', '));
    end
    rows = all_rows(idx, :);

    % Figure title: specific to the metric when there's just one row.
    ttl = "Terminal Covariance Constraint Formulations";
    if numel(metrics) == 1
        switch metrics
            case "J_norm";     ttl = "Optimal Objective Relative to Full-Covariance Baseline";
            case "J";          ttl = "Optimal Objective by Constraint Formulation";
            case "solve_time"; ttl = "Solve Time by Constraint Formulation";
            case "KL";         ttl = "Monte Carlo vs.\ Predicted Terminal Covariance (KL)";
        end
    end
    nRow = size(rows,1);

    % Bases on an evenly spaced categorical axis, in order of a: every base
    % gets a slot and a label. e and sqrt(10) get their symbols.
    a_vals   = unique(round(R.a, 10));
    a_labels = "$" + string(a_vals.') + "$";
    a_labels(abs(a_vals - exp(1)) < 1e-6)   = "$e$";
    a_labels(abs(a_vals - sqrt(10)) < 1e-6) = "$\sqrt{10}$";
    xpos     = @(a) arrayfun(@(v) find(abs(a_vals - v) < 1e-6, 1), a);   % a -> slot
    a_ticks  = 1:numel(a_vals);
    a_lim    = [0.5, numel(a_vals) + 0.5];
    nShape   = numel(shapes);

    % Paper geometry: 1920x1280 like plotting_results/plotting_CRLB, pads in
    % pixels. Top pad holds the legend and column titles; bottom holds the
    % rotated a labels and the x label.
    fig_h = 1280;
    title_h_set = 100/fig_h;
    pad = [0.09, 210/fig_h, 0.01, 200/fig_h];
    if use_title; title_h = title_h_set; else; title_h = pad(3); end
    col_gap = 0.04;
    bbox_w = (1 - pad(1) - pad(3) - (nCol-1)*col_gap) / nCol;

    if auto
        H.fig = figure('Color',colors.fig);
        tl = tiledlayout(H.fig, nRow, nCol, 'TileSpacing','compact', 'Padding','compact');
        if use_title
            title(tl, ttl, 'Interpreter','latex', ...
                  'FontSize',fonts.title_size, 'Color',colors.text);
        end
    else
        H.fig = figure('Color',colors.fig, 'Units','pixels', ...
                       'Position',[10,10,1920,fig_h], 'Renderer','opengl');
        localSgtitle(use_title, ttl, fonts, colors);
    end

    H.ax = gobjects(nRow, nCol);
    for c = 1:nCol
        bbox = [pad(1) + (c-1)*(bbox_w + col_gap), 0, bbox_w, 1 - title_h];
        axPos = stackAxes(bbox, [0, pad(2), 0, pad(4)], 0.015, nRow);
        in_col = R.scenario == scenarios(c);

        for r = 1:nRow
            if auto
                ax = nexttile(tl, (r-1)*nCol + c);
            else
                ax = axes(H.fig, 'Units','normalized', 'Position', axPos{r});
            end
            H.ax(r,c) = ax;
            grid(ax,'on'); hold(ax,'on'); box(ax,'on');
            set(ax, 'Color',colors.fig, 'XColor',colors.axis, 'YColor',colors.axis, ...
                'GridColor',colors.grid, 'TickLabelInterpreter','latex', ...
                'FontSize',fonts.axis_tick, 'YScale',rows{r,3}, ...
                'XLim',a_lim, 'XTick',a_ticks, 'XTickLabel',a_labels, 'XTickLabelRotation',45);

            y  = R.(rows{r,1});

            for si = 1:nShape
                s = shapes(si);
                st = localShapeStyle(s, si, colors);
                % Feasible runs filled, infeasible hollow - markers only.
                sel = in_col & R.shape == s & ok;
                plot(ax, xpos(R.a(sel)), y(sel), 'LineStyle','none', 'Color',st.color, ...
                     'Marker',st.marker, 'MarkerSize',sz.marker, 'MarkerFaceColor',st.color, ...
                     'LineWidth',sz.edge, 'DisplayName',s);
                bad = in_col & R.shape == s & ~ok;
                plot(ax, xpos(R.a(bad)), y(bad), 'LineStyle','none', 'Color',st.color, ...
                     'Marker',st.marker, 'MarkerSize',sz.marker, 'MarkerFaceColor',colors.fig, ...
                     'LineWidth',sz.edge, 'HandleVisibility','off');
                if ~isempty(ylim_fix)
                    % Runs beyond a fixed y-range: pinned to that edge.
                    hi = in_col & R.shape == s & y > ylim_fix(2);
                    lo = in_col & R.shape == s & y < ylim_fix(1);
                    localOffScale(ax, xpos(R.a(hi)), ylim_fix(2), st.marker, st.color, ok(hi), colors.fig, sz);
                    localOffScale(ax, xpos(R.a(lo)), ylim_fix(1), st.marker, st.color, ok(lo), colors.fig, sz);
                end
            end

            base = find(in_col & R.shape == "baseline", 1);
            if show_base && ~isempty(base)
                % Same dashed reference line in every panel; the star follows
                % the same rule as every other marker (hollow if infeasible).
                if ok(base); face = colors.baseline; else; face = colors.fig; end
                yline(ax, y(base), '--', 'Color',colors.baseline, 'LineWidth',sz.base_line, ...
                      'HandleVisibility','off');
                plot(ax, xpos(R.a(base)), y(base), 'p', 'Color',colors.baseline, ...
                     'MarkerSize',sz.star, 'MarkerFaceColor',face, 'LineWidth',sz.edge, ...
                     'DisplayName',"baseline");
            end

            if ~isempty(ylim_fix); ylim(ax, ylim_fix); end
            if rows{r,3} == "log"
                % A log axis spanning under a decade gets almost no labelled
                % ticks from MATLAB (often just 10^0) - give it plain ones.
                yl = ylim(ax);
                if log10(yl(2)/yl(1)) < 1
                    cand = [0.5 0.8 0.9 0.95 0.97 0.98 0.99 1 1.01 1.02 1.03 1.05 1.1 1.15 1.2 1.3 1.5 2 3 5 10];
                    yt = cand(cand >= yl(1) & cand <= yl(2));
                    set(ax, 'YTick',yt, 'YTickLabel',"$" + string(yt) + "$", 'YMinorTick','off', 'YMinorGrid','off');
                end
            end

            if rows{r,1} == "KL"
                % Shade below the noise floor, behind the data, without
                % changing the limits MATLAB picked.
                yl = ylim(ax);
                h = patch(ax, a_lim([1 2 2 1]), [yl(1) yl(1) KL_noise KL_noise], colors.noise, ...
                          'FaceAlpha',0.15, 'EdgeColor','none', 'HandleVisibility','off');
                uistack(h, 'bottom');
                ylim(ax, yl);
            end

            if c == 1
                ylabel(ax, "$" + rows{r,2} + "$", 'Interpreter','latex', 'FontSize',fonts.label_size);
            end
            if r == 1
                title(ax, localScenarioLabel(scenarios(c)), 'Interpreter','latex', ...
                      'FontSize',fonts.tick_size, 'Color',colors.text);
            end
            if r < nRow
                ax.XTickLabel = [];
            else
                xlabel(ax, "$a$", 'Interpreter','latex', 'FontSize',fonts.label_size);
            end
        end
    end

    % One horizontal legend above the panels, clear of the data.
    H.lgnd = legend(H.ax(1,1), 'Interpreter','latex', 'FontSize',fonts.lgnd_in, ...
                    'Orientation','horizontal', 'TextColor',colors.text, 'Color',colors.fig, ...
                    'EdgeColor',colors.axis);
    if auto
        H.lgnd.Layout.Tile = 'north';
    else
        H.lgnd.Units = 'normalized';
        ax_top = 1 - title_h - pad(4);
        H.lgnd.Position(1:2) = [0.5 - H.lgnd.Position(3)/2, ax_top + 80/fig_h];
    end
end

% ========================= Local helpers =========================

function st = localShapeStyle(shape, i, colors)
% Fixed color/marker for the known shapes; anything new gets a distinct
% fallback so it still plots.
    if isfield(colors.shape, shape)
        st = colors.shape.(shape);
    else
        fallback = lines(7);
        markers = 'v^<>hx+';
        st.color  = fallback(mod(i-1,7)+1, :);
        st.marker = markers(mod(i-1,7)+1);
    end
end

function localOffScale(ax, x, yedge, mk, clr, filled, bg, sz)
% Off-scale runs at the panel edge, with the series' own marker and size,
% filled if feasible, hollow if not. Drawn unclipped so it sits on the edge.
    for f = [true false]
        xi = x(filled == f);
        if isempty(xi); continue; end
        if f; face = clr; else; face = bg; end
        plot(ax, xi, repmat(yedge, size(xi)), 'LineStyle','none', 'Marker',mk, 'Color',clr, ...
             'MarkerFaceColor',face, 'MarkerSize',sz.marker, 'LineWidth',sz.edge, ...
             'Clipping','off', 'HandleVisibility','off');
    end
end

function R = localReadResults(file)
% Every column of results.h5 as a struct field, strings as string arrays.
    info = h5info(file);
    n = info.Datasets(1).Dataspace.Size;
    R = struct();
    for d = 1:numel(info.Datasets)
        name = info.Datasets(d).Name;
        v = h5read(file, "/" + name);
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
    if ~isfield(R, 'feasible'); R.feasible = ones(size(R.J)); end   % files written before the flag existed
end

function label = localScenarioLabel(scenario)
% "L2_S-NRHO_to_L2_N-NRHO" -> "L2 S-NRHO $\rightarrow$ L2 N-NRHO"
    label = replace(scenario, "_to_", " $\rightarrow$ ");
    label = replace(label, "_", " ");
end

function [colors, fonts, sz] = localStyle(color_scheme, auto)
    if color_scheme == "light"
        colors.fig  = "white";
        colors.axis = "black";
        colors.text = "black";
        colors.grid = [0.0,0.0,0.0];
        colors.baseline = [0.0,0.0,0.0];
        colors.shape.log = struct('color',[0.2,0.3,0.9], 'marker','o');
        colors.shape.lin = struct('color',[0.9,0.3,0.2], 'marker','s');
        colors.shape.hyb = struct('color',[0.1,0.6,0.3], 'marker','d');
        colors.shape.pow = struct('color',[0.55,0.25,0.75], 'marker','h');
        colors.noise = [0.5,0.5,0.5];
    elseif color_scheme == "dark"
        colors.fig  = "black";
        colors.axis = "white";
        colors.text = "white";
        colors.grid = [0.9,0.9,0.9];
        colors.baseline = [1.0,1.0,1.0];
        colors.shape.log = struct('color',[0.9,0.9,0.1], 'marker','o');
        colors.shape.lin = struct('color',[0.9,0.3,0.2], 'marker','s');
        colors.shape.hyb = struct('color',[0.3,0.9,0.5], 'marker','d');
        colors.shape.pow = struct('color',[0.8,0.55,1.0], 'marker','h');
        colors.noise = [0.7,0.7,0.7];
    else
        error('plotting_constraint_study:scheme', 'color_scheme must be "light" or "dark"');
    end

    if auto
        % Default-scale text and markers for MATLAB's default figure size.
        fonts.title_size = 14;
        fonts.tick_size  = 10;
        fonts.axis_tick  = 9;      % tick labels, a touch under tick_size
        fonts.label_size = 12;
        fonts.lgnd_size  = 10;
        fonts.lgnd_in    = 9;
        sz.marker = 7;  sz.edge = 1.2;  sz.star = 11;  sz.base_line = 1.0;
    else
        % Matches plotting_results.m / plotting_CRLB.m - same document:
        % same fonts, and their 5.0 reference-line weight for the baseline.
        fonts.title_size = 60;
        fonts.tick_size  = 42;
        fonts.axis_tick  = 30;     % tick labels, a touch under tick_size
        fonts.label_size = 56;
        fonts.lgnd_size  = 56;
        fonts.lgnd_in    = fonts.lgnd_size;
        sz.marker = 20;  sz.edge = 3;  sz.star = 32;  sz.base_line = 5.0;
    end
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
