function H = init_ctrl_axes(parent_fig, Data, Sys, opts)
%INIT_CTRL_AXES Initialize control history axes (mag, az, el) and plot handles
%
% opts.ax_pos   = [left bottom width height] in normalized units (relative to parent_fig)
% opts.ax_gap   = vertical gap between axes (normalized, default 0.02 of bbox height)
% opts.ax_pad   = [padL padB padR padT] padding inside bbox (normalized, default 0)
%
% opts.colors, opts.fonts must exist (or adapt defaults below).

    arguments
        parent_fig (1,1) matlab.ui.Figure
        Data
        Sys
        opts struct
    end

    % ---- Required style inputs (adapt if you have different naming) ----
    if isfield(opts,'colors'); colors = opts.colors;
    else; error('opts.colors is required'); end

    if isfield(opts,'fonts');  fonts  = opts.fonts;
    else; error('opts.fonts is required'); end

    % ---- Bounding box in parent coords (normalized) ----
    if isfield(opts,'ax_pos')
        bbox = opts.ax_pos(:).';  % [L B W H]
    else
        % Reasonable default: lower-left-ish and tall
        bbox = [0.10 0.10 0.80 0.80];
    end

    % ---- Layout knobs ----
    % Padding inside bbox: [L B R T] in normalized coords
    if isfield(opts,'ax_pad')
        pad = opts.ax_pad(:).';
        if numel(pad) == 1
            pad = repmat(pad,1,4);
        end
    else
        pad = [0 0 0 0];
    end

    % Gap between stacked axes (normalized)
    if isfield(opts,'ax_gap')
        gap = opts.ax_gap;
    else
        gap = 0.02 * bbox(4); % 2% of bbox height
    end

    % ---- Compute 3 stacked axes positions within bbox ----
    [posMag, posAz, posEl] = localStack3(bbox, pad, gap);

    % ---- Common x vector in days ----
    t_days = Data.Det.t_hst(:) * Sys.Ts / (3600*24);
    xLims  = [t_days(1), t_days(end)];

    % ---- Create and style axes + placeholder lines ----

    % Magnitude axis (top)
    H.axUmag.hand = axes(parent_fig, 'Units','normalized', 'Position', posMag);
    localStyleAxis(H.axUmag.hand, colors, fonts);
    H.axUmag.MC  = plot(H.axUmag.hand, NaN, NaN, '-',  'LineWidth',1, 'Color',colors.mc_ctrl);
    H.axUmag.MC_out = plot(H.axUmag.hand, NaN, NaN, '-',  'LineWidth',5, 'Color',colors.mc_ctrl_out);
    H.axUmag.Det = plot(H.axUmag.hand, NaN, NaN, '-',  'LineWidth',5, 'Color',colors.det);
    H.axUmag.bnd = plot(H.axUmag.hand, NaN, NaN, '--', 'LineWidth',5, 'Color',colors.mc_ctrl_bnd);

    xlim(H.axUmag.hand, xLims);
    ylim(H.axUmag.hand, [-0.1 1.1]);
    set(H.axUmag.hand, 'YTick', linspace(0,1,6), 'FontSize', fonts.tick_size);
    ylabel(H.axUmag.hand, '$\|\mathbf{U}^*\|$ [ND]', 'Interpreter','latex', 'FontSize',fonts.label_size);

    % Legend (if you want bounds label)
    % If your bound is 99.9% control norm bound, you'll update the bnd line later.
    legend(H.axUmag.hand, [H.axUmag.Det, H.axUmag.bnd], {'Det','99.9\%'}, ...
        'Interpreter','latex', 'Location','best', 'FontSize',fonts.lgnd_size, 'TextColor',colors.text);

    % Azimuth axis (middle)
    H.axUaz.hand = axes(parent_fig, 'Units','normalized', 'Position', posAz);
    localStyleAxis(H.axUaz.hand, colors, fonts);
    H.axUaz.MC  = plot(H.axUaz.hand, NaN, NaN, '-', 'LineWidth',1, 'Color',colors.mc_ctrl);
    H.axUaz.MC_out = plot(H.axUaz.hand, NaN, NaN, '-', 'LineWidth',5, 'Color',colors.mc_ctrl_out);
    H.axUaz.Det = plot(H.axUaz.hand, NaN, NaN, '-', 'LineWidth',5, 'Color',colors.det);

    xlim(H.axUaz.hand, xLims);
    ylim(H.axUaz.hand, [-190 190]);
    set(H.axUaz.hand, 'YTick', linspace(-180,180,5), 'FontSize', fonts.tick_size);
    ylabel(H.axUaz.hand, '$U_\theta$ [deg]', 'Interpreter','latex', 'FontSize',fonts.label_size);

    % Elevation axis (bottom)
    H.axUel.hand = axes(parent_fig, 'Units','normalized', 'Position', posEl);
    localStyleAxis(H.axUel.hand, colors, fonts);
    H.axUel.MC  = plot(H.axUel.hand, NaN, NaN, '-', 'LineWidth',1, 'Color',colors.mc_ctrl);
    H.axUel.MC_out  = plot(H.axUel.hand, NaN, NaN, '-', 'LineWidth',5, 'Color',colors.mc_ctrl_out);
    H.axUel.Det = plot(H.axUel.hand, NaN, NaN, '-', 'LineWidth',5, 'Color',colors.det);

    xlim(H.axUel.hand, xLims);
    ylim(H.axUel.hand, [-95 95]);
    set(H.axUel.hand, 'YTick', linspace(-90,90,5), 'FontSize', fonts.tick_size);
    ylabel(H.axUel.hand, '$U_\phi$ [deg]', 'Interpreter','latex', 'FontSize',fonts.label_size);
    xlabel(H.axUel.hand, 'Time [days]', 'Interpreter','latex', 'FontSize',fonts.label_size);

    % Hide x tick labels on upper axes
    set(H.axUmag.hand, 'XTickLabel', []);
    set(H.axUaz.hand,  'XTickLabel', []);

end

% ========================= Local helpers =========================

function localStyleAxis(ax, colors, fonts)
    set(ax, ...
        'Color',     colors.fig, ...
        'XColor',    colors.axis, ...
        'YColor',    colors.axis, ...
        'ZColor',    colors.axis, ...
        'GridColor', colors.grid, ...
        'TickLabelInterpreter', 'latex', ...
        'FontSize',  fonts.tick_size);
    grid(ax, 'on');
    hold(ax, 'on');
    box(ax, 'on');
end

function [posTop, posMid, posBot] = localStack3(bbox, pad, gap)
% bbox = [L B W H] normalized
% pad  = [pL pB pR pT] normalized
% gap  = scalar normalized vertical gap between axes

    L = bbox(1); B = bbox(2); W = bbox(3); H = bbox(4);
    pL = pad(1); pB = pad(2); pR = pad(3); pT = pad(4);

    innerL = L + pL;
    innerB = B + pB;
    innerW = W - pL - pR;
    innerH = H - pB - pT;

    % 3 axes, 2 gaps
    axH = (innerH - 2*gap) / 3;

    posBot = [innerL, innerB,                 innerW, axH];
    posMid = [innerL, innerB + (axH + gap),   innerW, axH];
    posTop = [innerL, innerB + 2*(axH + gap), innerW, axH];
end
