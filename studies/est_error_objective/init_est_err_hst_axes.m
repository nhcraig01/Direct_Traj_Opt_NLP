function axE = init_est_err_hst_axes(parent_fig, opts)
%INIT_EST_ERR_HST_AXES Six stacked linear estimation-error history axes.
%
% Same geometry and labels as init_CRLB_hst_axes, but linear y with the
% per-axis limits / group x10^n of init_err_hst_axes (set by
% update_est_err_hst_axes).
%
% opts.ax_pos, opts.ax_pad, opts.ax_gap : as init_CRLB_hst_axes
% opts.colors, opts.fonts : required

    colors = opts.colors;
    fonts  = opts.fonts;

    if isfield(opts,'ax_pos'); bbox = opts.ax_pos(:).'; else; bbox = [0.10 0.10 0.80 0.80]; end
    if isfield(opts,'ax_pad'); pad = opts.ax_pad(:).'; else; pad = [0 0 0 0]; end
    if isscalar(pad); pad = repmat(pad,1,4); end
    if isfield(opts,'ax_gap'); gap = opts.ax_gap; else; gap = 0.01 * bbox(4); end

    err_str  = ["x","y","z","\dot{x}","\dot{y}","\dot{z}"];
    name_str = "\delta " + err_str;
    unit_str = ["", "\mathrm{km}", "", ...
                "", "\frac{\mathrm{km}}{\mathrm{s}}", ""];

    N = 6;
    axPos = stackAxes(bbox, pad, gap, N);
    axE.hand = gobjects(1,N);
    axE.ylab = gobjects(1,N);

    for i = 1:N
        ax = axes(parent_fig, 'Units','normalized', 'Position', axPos{i});
        axE.hand(i) = ax;

        grid(ax,'on'); hold(ax,'on'); box(ax,'on');
        set(ax, ...
            'Color',     colors.fig, ...
            'XColor',    colors.axis, ...
            'YColor',    colors.axis, ...
            'GridColor', colors.grid, ...
            'TickLabelInterpreter', 'latex', ...
            'FontSize',  fonts.tick_size, ...
            'YScale',    'linear');
        ax.YAxis.Exponent = 0;
        ytickformat(ax, '%0.1f');
        ax.YAxis.SecondaryLabel.Visible = 'off';

        axE.ylab(i) = ylabel(ax, axisScaleLabel(name_str(i), unit_str(i), 0), ...
            'Interpreter','latex', 'FontSize',fonts.label_size);
        axE.ylabel_base(i) = name_str(i);
        axE.ylabel_unit(i) = unit_str(i);

        if i < N
            ax.XTickLabel = [];
        else
            xlabel(ax,'Time [days]','Interpreter','latex','FontSize',fonts.label_size);
        end
    end
end
