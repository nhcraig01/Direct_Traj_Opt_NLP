function H = init_err_hst_axes(parent_fig, Data, Sys, opts)
%INIT_MCERROR_AXES Initialize stacked MC error history axes (6 states).
%
% opts.ax_pos  : [L B W H] normalized bounding box in parent figure
% opts.ax_pad  : [pL pB pR pT] padding inside bounding box (optional)
% opts.ax_gap  : vertical gap between axes (optional)
%
% Requires:
%   opts.colors
%   opts.fonts

    arguments
        parent_fig (1,1) matlab.ui.Figure
        Data
        Sys
        opts struct
    end

    % ---- Style ----
    if ~isfield(opts,'colors'); error('opts.colors required'); end
    if ~isfield(opts,'fonts');  error('opts.fonts required');  end
    colors = opts.colors;
    fonts  = opts.fonts;

    % ---- Bounding box ----
    if isfield(opts,'ax_pos')
        bbox = opts.ax_pos(:).';
    else
        bbox = [0.10 0.10 0.80 0.80];
    end

    if isfield(opts,'ax_pad')
        pad = opts.ax_pad(:).';
        if numel(pad)==1, pad = repmat(pad,1,4); end
    else
        pad = [0 0 0 0];
    end

    if isfield(opts,'ax_gap')
        gap = opts.ax_gap;
    else
        gap = 0.01 * bbox(4);
    end

    % ---- Labels ----
    % Names and units are kept APART: update_err_hst_axes composes them with
    % the group's decade via axisScaleLabel, which puts the factor inside the
    % unit bracket ("[10^-3 km]") rather than trailing after it.
    %
    % Only the CENTER panel of each group of three carries a unit (indices 2
    % and 5) - it is the one that shows the group's shared scale, and the
    % three panels are stacked adjacent, so the outer two read off it.
    err_str  = ["x","y","z","\dot{x}","\dot{y}","\dot{z}","m"];
    name_str = "\delta " + err_str;
    unit_str = ["", "\mathrm{km}", "", ...
                "", "\frac{\mathrm{km}}{\mathrm{s}}", "", ""];

    % ---- Grid geometry ----
    N = 6;
    [axPos] = stackAxes(bbox, pad, gap, N);


    % ---- Initialize axes ----
    for i = 1:N
        ax = axes(parent_fig, 'Units','normalized', 'Position', axPos{i});
        H.axErr.hand(i) = ax;

        grid(ax,'on'); hold(ax,'on'); box(ax,'on');
        set(ax, ...
            'Color',     colors.fig, ...
            'XColor',    colors.axis, ...
            'YColor',    colors.axis, ...
            'GridColor', colors.grid, ...
            'TickLabelInterpreter', 'latex', ...
            'FontSize',  fonts.tick_size, ...
            'YScale',    'linear');

        % Y limits/ticks/exponent are data-dependent and set per frame by
        % update_err_hst_axes (opts.nticks / opts.pad), so nothing is fixed
        % here. Seed the exponent at 0 so the first frame doesn't flash
        % MATLAB's default tick formatting before that runs.
        ax.YAxis.Exponent = 0;
        ytickformat(ax, '%0.1f');

        % Suppress MATLAB's own "x10^n" label - it renders oversized and in
        % an awkward spot above the axis. The exponent is folded into the
        % ylabel by update_err_hst_axes instead, where the placement and
        % font are ours to control. (Re-applied there each frame too, since
        % changing Exponent can bring this back.)
        ax.YAxis.SecondaryLabel.Visible = 'off';

        % ---- Placeholder plots ----
        H.axErr.P_bnd(i) = plot(ax, NaN, NaN, ...
            'LineWidth',5.0,'LineStyle','--','Color',colors.dist_pred);

        H.axErr.P_trial(i) = plot(ax, NaN, NaN, ...
            'LineWidth',5.0,'LineStyle',':','Color',colors.dist_trial);

        H.axErr.MC(i) = plot(ax, NaN, NaN, ...
            'LineWidth',1.0,'Color',colors.mc_ctrl);
        H.axErr.MC_out(i) = plot(ax, NaN, NaN, ...
            'LineWidth',1.0,'Color',colors.mc_ctrl_out);

        % ---- Labels ----
        % Keep both the handle and the un-suffixed base string: update
        % rewrites the String each frame to append the current x10^n, and
        % needs the original to append to.
        H.axErr.ylab(i)        = ylabel(ax, axisScaleLabel(name_str(i), unit_str(i), 0), ...
            'Interpreter','latex', 'FontSize',fonts.label_size);
        H.axErr.ylabel_base(i) = name_str(i);
        H.axErr.ylabel_unit(i) = unit_str(i);

        if i < N
            ax.XTickLabel = [];
        else
            xlabel(ax,'Time [days]', ...
                'Interpreter','latex','FontSize',fonts.label_size);
        end
    end
end
