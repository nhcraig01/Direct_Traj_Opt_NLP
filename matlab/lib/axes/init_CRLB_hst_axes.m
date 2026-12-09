function axCov = init_CRLB_hst_axes(parent_fig, opts)
%INIT_CRLB_HST_AXES Six stacked log-scale covariance-history axes.
%
% Styled to match init_err_hst_axes: same stacked geometry (shared stackAxes),
% same latex tick labels, same name/unit label split. Differs in two ways that
% follow from the data:
%   - YScale is log. These span decades across cases, and a log axis puts its
%     own ticks on powers of ten, so none of the x10^n machinery the linear
%     error-history axes need applies here.
%   - Limits are set per GROUP of three by update_CRLB_hst_axes once all cases
%     are loaded, so the position rows share one scale and the velocity rows
%     another, and cases can be compared by eye down a column.
%
% opts.ax_pos  : [L B W H] normalized bounding box in parent_fig
% opts.ax_pad  : [pL pB pR pT] inset inside the bounding box (optional)
% opts.ax_gap  : vertical gap between axes (optional)
% opts.colors, opts.fonts : required

    arguments
        parent_fig (1,1) matlab.ui.Figure
        opts struct
    end

    if ~isfield(opts,'colors'); error('opts.colors is required'); end
    if ~isfield(opts,'fonts');  error('opts.fonts is required');  end
    colors = opts.colors;
    fonts  = opts.fonts;

    if isfield(opts,'ax_pos'); bbox = opts.ax_pos(:).'; else; bbox = [0.10 0.10 0.80 0.80]; end

    if isfield(opts,'ax_pad')
        pad = opts.ax_pad(:).';
        if isscalar(pad); pad = repmat(pad,1,4); end
    else
        pad = [0 0 0 0];
    end

    if isfield(opts,'ax_gap'); gap = opts.ax_gap; else; gap = 0.01 * bbox(4); end

    % ---- Labels ----
    % Same convention as the error-history axes: only the CENTER panel of each
    % group of three carries a unit, since the three share one scale.
    err_str  = ["x","y","z","\dot{x}","\dot{y}","\dot{z}"];
    name_str = "\delta " + err_str;
    unit_str = ["", "\mathrm{km}", "", ...
                "", "\frac{\mathrm{km}}{\mathrm{s}}", ""];

    N = 6;
    axPos = stackAxes(bbox, pad, gap, N);

    axCov.hand = gobjects(1,N);

    for i = 1:N
        ax = axes(parent_fig, 'Units','normalized', 'Position', axPos{i});
        axCov.hand(i) = ax;

        grid(ax,'on'); hold(ax,'on'); box(ax,'on');
        set(ax, ...
            'Color',     colors.fig, ...
            'XColor',    colors.axis, ...
            'YColor',    colors.axis, ...
            'GridColor', colors.grid, ...
            'TickLabelInterpreter', 'latex', ...
            'FontSize',  fonts.tick_size, ...
            'YScale',    'log');

        ylabel(ax, axisScaleLabel(name_str(i), unit_str(i), 0), ...
            'Interpreter','latex', 'FontSize',fonts.label_size);

        if i < N
            ax.XTickLabel = [];
        else
            xlabel(ax,'Time [days]','Interpreter','latex','FontSize',fonts.label_size);
        end
    end
end
