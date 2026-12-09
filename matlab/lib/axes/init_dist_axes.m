function H = init_dist_axes(parent_fig, Data, Sys, opts)
%INIT_DIST_AXES Initialize lower-triangular distribution axes grid (e.g., 6x6).
%
% Required:
%   opts.colors, opts.fonts
%   opts.err_str : 1xN (or Nx1) string/cellstr of axis labels for each variable
%
% Layout:
%   opts.ax_pos  : [L B W H] normalized bbox in parent_fig (optional)
%   opts.ax_pad  : [pL pB pR pT] normalized inset inside bbox (optional, default 0)
%   opts.ax_gap  : [gapX gapY] normalized gaps between cells (optional)
%                  or opts.ax_gap_x, opts.ax_gap_y
%
% Notes:
% - Only axes with i<=j are created (lower triangular).
% - Legend is drawn in a dedicated small axes in an "unused" cell.

    arguments
        parent_fig (1,1) matlab.ui.Figure
        Data
        Sys
        opts struct
    end

    % ---- Style inputs ----
    if ~isfield(opts,'colors'); error('opts.colors is required'); end
    if ~isfield(opts,'fonts');  error('opts.fonts is required');  end
    colors = opts.colors;
    fonts  = opts.fonts;

    % ---- Labels ----
    % Names and units are kept APART: update_dist_axes composes them with the
    % group's decade via axisScaleLabel, which puts the factor inside the unit
    % bracket ("[10^-3 km]") rather than trailing after it.
    %
    % Units sit on the CENTER member of each group of three (indices 2 and 5),
    % which is where update_dist_axes puts the shared scale - so scale and
    % units read as one bracket, and the group's other two members read off it.
    err_str  = ["x","y","z","\dot{x}","\dot{y}","\dot{z}","m"];
    name_str = "\delta " + err_str;
    unit_str = ["", "\mathrm{km}", "", ...
                "", "\frac{\mathrm{km}}{\mathrm{s}}", "", ""];


    % ---- Grid size (default 6) ----
    if isfield(opts,'N'); N = opts.N; else; N = 6; end

    % ---- Bounding box + padding ----
    if isfield(opts,'ax_pos')
        bbox = opts.ax_pos(:).';
    else
        bbox = [0.10 0.10 0.80 0.80];
    end

    if isfield(opts,'ax_pad')
        pad = opts.ax_pad(:).';
        if numel(pad) == 1, pad = repmat(pad,1,4); end
    else
        pad = [0 0 0 0];
    end

    % ---- Gaps ----
    if isfield(opts,'ax_gap')
        g = opts.ax_gap(:).';
        if numel(g) == 1, g = [g g]; end
        gapX = g(1)*bbox(3); gapY = g(2)*bbox(4);
    else
        gapX = 0.01 * bbox(3);  % mild defaults
        gapY = 0.01 * bbox(4);
        if isfield(opts,'ax_gap_x'); gapX = opts.ax_gap_x; end
        if isfield(opts,'ax_gap_y'); gapY = opts.ax_gap_y; end
    end

    % ---- Preallocate handles (struct arrays) ----
    H = struct();
    H.hand           = gobjects(N,N);
    H.diag_data      = gobjects(1,N);
    H.diag_normP     = gobjects(1,N);
    H.diag_normTrial = gobjects(1,N);
    H.offD_data      = gobjects(N,N);
    H.offD_ellP      = gobjects(N,N);
    H.offD_ellT      = gobjects(N,N);
    H.offD_ellMC     = gobjects(N,N);

    % ---- Compute cell positions inside bbox ----
    [cellPos, cellW, cellH] = localGridPositions(bbox, pad, N, gapX, gapY);

    % ---- Create axes in lower triangle ----
    for j = 1:N           % row index (Y label index)
        for i = 1:j       % col index (X label index), i<=j => lower triangle

            % MATLAB axes Y increases upward; our cellPos accounts for "top row is j=1"
            pos = cellPos{i,j};

            ax = axes('Parent', parent_fig, 'Units','normalized', 'Position', pos);
            localStyleAxis2D(ax, colors, fonts);

            H.hand(i,j) = ax;

            % ---- Create plots ----
            if i == j
                % Diagonal: histogram-like bar + predicted curve
                H.diag_data(j) = bar(ax, NaN, NaN, ...
                    'BarWidth', 1, 'FaceColor', colors.diag_dist, 'EdgeColor','none');

                H.diag_normP(j) = plot(ax, NaN, NaN, ...
                    'LineWidth', 5.0, 'LineStyle','--', 'Color', colors.dist_pred);

                H.diag_normTrial(j) = plot(ax, NaN, NaN, ...
                    'LineWidth', 5.0, 'LineStyle',':', 'Color', colors.dist_trial);

            else
                % Off-diagonal: density image + predicted/target ellipses
                colormap(ax, colors.dist_cmap);

                H.offD_data(i,j) = imagesc(ax, 'XData',[], 'YData',[], 'CData',[]);
                set(ax, 'YDir','normal'); % imagesc default is reverse; often you want normal

                H.offD_ellP(i,j) = plot(ax, NaN, NaN, ...
                    'LineWidth', 5.0, 'LineStyle','--', 'Color', colors.dist_pred);

                H.offD_ellT(i,j) = plot(ax, NaN, NaN, ...
                    'LineWidth', 5.0, 'LineStyle','--', 'Color', colors.dist_targ);

                H.offD_ellMC(i,j) = plot(ax, NaN, NaN, ...
                    'LineWidth', 5.0, 'LineStyle',':', 'Color', colors.dist_trial);
            end

            % ---- Axis label formatting (only outer edge labels) ----
            set(ax,'FontSize',fonts.tick_size);

            % Suppress MATLAB's own "x10^n" ruler labels - oversized and
            % awkwardly placed. update_dist_axes folds the factor into the
            % axis label text instead (see localApplyGroupExponents there).
            ax.XAxis.SecondaryLabel.Visible = 'off';
            ax.YAxis.SecondaryLabel.Visible = 'off';

            % Left column gets y labels; others hide y tick labels. Keep the
            % handle and un-suffixed base string so update can append the
            % group exponent.
            if i == 1
                H.ylab(j)        = ylabel(ax, axisScaleLabel(name_str(j), unit_str(j), 0), ...
                    'Interpreter','latex', 'FontSize',fonts.label_size);
                H.ylabel_base(j) = name_str(j);
                H.ylabel_unit(j) = unit_str(j);

                % Top row's only cell is the (1,1) marginal, whose y-axis is
                % probability density rather than a state deviation - not a
                % scale worth reading off, and it shares neither units nor
                % exponent with the rest of the column. Keep the variable
                % name, drop the tick labels (grid lines stay, matching how
                % every other interior cell is handled).
                if i == j
                    ax.YTickLabel = [];
                end
            else
                ax.YTickLabel = [];
            end

            % Bottom row (j==N) gets x labels; others hide x tick labels
            if j == N
                H.xlab(i)        = xlabel(ax, axisScaleLabel(name_str(i), unit_str(i), 0), ...
                    'Interpreter','latex', 'FontSize',fonts.label_size);
                H.xlabel_base(i) = name_str(i);
                H.xlabel_unit(i) = unit_str(i);
            else
                ax.XTickLabel = [];
            end
        end
    end

    % ---- Legend axes (create once) ----
    % Put legend in the "unused" upper-triangle region of the top row if
    % possible - cells (2,1) through (N,1) don't exist in the lower
    % triangle, so span all of them for a wide bounding box (rather than
    % just cell (2,1) alone, which is only 1/N of the row's width - too
    % narrow for a multi-column legend to auto-place inside without
    % overflowing into neighboring cells).
    if N >= 2
        legPos = [cellPos{2,1}(1), cellPos{2,1}(2), ...
                  (cellPos{N,1}(1) + cellPos{N,1}(3)) - cellPos{2,1}(1), cellPos{2,1}(4)];
    else
        % fallback: tuck it in top-right corner of bbox
        legPos = [bbox(1)+bbox(3)-cellW, bbox(2)+bbox(4)-cellH, cellW, cellH];
    end

    H.legend_ax = localCreateDistLegend(parent_fig, legPos, colors, fonts);

end

% ========================= Local helpers =========================

function localStyleAxis2D(ax, colors, fonts)
    set(ax, ...
        'Color',     colors.fig, ...
        'XColor',    colors.axis, ...
        'YColor',    colors.axis, ...
        'ZColor',    colors.axis, ...
        'GridColor', colors.grid, ...
        'Layer',     'top', ...
        'TickLabelInterpreter', 'latex', ...
        'FontSize',  fonts.tick_size);
    grid(ax,'on');
    hold(ax,'on');
    box(ax,'on');
end

function [cellPos, cellW, cellH] = localGridPositions(bbox, pad, N, gapX, gapY)
% Returns cellPos{i,j} = [L B W H] for each i,j in 1..N
% with j=1 at top row, j=N at bottom row (matches your original intent).

    L = bbox(1); B = bbox(2); W = bbox(3); H = bbox(4);
    pL = pad(1); pB = pad(2); pR = pad(3); pT = pad(4);

    innerL = L + pL;
    innerB = B + pB;
    innerW = W - pL - pR;
    innerH = H - pB - pT;

    cellW = (innerW - (N-1)*gapX) / N;
    cellH = (innerH - (N-1)*gapY) / N;

    cellPos = cell(N,N);

    for j = 1:N
        for i = 1:N
            x = innerL + (i-1) * (cellW + gapX);

            % Top row should be j=1
            yTop = innerB + innerH - cellH;
            y = yTop - (j-1) * (cellH + gapY);

            cellPos{i,j} = [x, y, cellW, cellH];
        end
    end
end

function legAx = localCreateDistLegend(parent_fig, pos, colors, fonts)
% Creates a "dummy" axes holding a legend for the distribution colormap bands/lines.

    legAx = axes('Parent', parent_fig, 'Units','normalized', 'Position', pos);
    hold(legAx,'on');
    set(legAx, 'Color', colors.fig, 'XColor','none', 'YColor','none', 'Box','off');

    % Dummy artists for legend
    patch(legAx, nan, nan, colors.dist(2,:), 'FaceAlpha',0.9, 'EdgeColor','none');
    patch(legAx, nan, nan, colors.dist(4,:), 'FaceAlpha',0.9, 'EdgeColor','none');
    patch(legAx, nan, nan, colors.dist(5,:), 'FaceAlpha',0.9, 'EdgeColor','none');
    plot(legAx, nan, nan, '--', 'LineWidth',5.0, 'Color', colors.dist_pred);
    plot(legAx, nan, nan, '--', 'LineWidth',5.0, 'Color', colors.dist_targ);
    plot(legAx, nan, nan, ':',  'LineWidth',5.0, 'Color', colors.dist_trial);

    legend(legAx, { ...
        '$\leq1\sigma$ (39.4\%)', ...
        '$\leq2\sigma$ (86.5\%)', ...
        '$\geq2\sigma$', ...
        '$P_{t,3\sigma}$ (98.9\%)', ...
        '$P_\mathrm{t,targ}$', ...
        '$P_\mathrm{t,MC}$' }, ...
        'Interpreter','latex', ...
        'FontSize',fonts.lgnd_size, ...
        'AutoUpdate','off', ...
        'NumColumns',2, ...
        'TextColor',colors.text, ...
        'Location','north');
end
