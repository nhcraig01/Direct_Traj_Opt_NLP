function dist_axes = update_dist_axes(dist_axes, Data, Sys, k, opts)
%UPDATE_DIST_AXES Update lower-triangular distribution axes up to frame k.
%
% Updates:
%   - diagonal: bar histogram + predicted PDF
%   - off-diagonal: density image + predicted/target ellipses
%   - per-axis limits/ticks and exponent formatting on outer labels

    % ---- Frame options (keep simple for now) ----
    if nargin < 5 || isempty(opts); opts = struct(); end
    if ~isfield(opts,'nbins');   opts.nbins = 100; end
    if ~isfield(opts,'sig_lvl'); opts.sig_lvl = 3; end

    % ---- Grid size ----
    % Prefer inferred from handle array
    if isfield(dist_axes,'hand') && ~isempty(dist_axes.hand)
        N = size(dist_axes.hand, 1);
    else
        N = 6;
    end

    % Outer-edge ticks, collected for the grouped-exponent pass below: the
    % bottom row carries the x labels (one per column i) and the left
    % column the y labels (one per row j). Column i's x-extent and row j's
    % y-extent are the same in every cell of that column/row - both frame
    % functions derive them from the state index alone - so one sample per
    % column/row is enough.
    xticks_bottom = cell(1, N);
    yticks_left   = cell(1, N);

    for j = 1:N           % row (Y index)
        for i = 1:j       % col (X index), lower triangle

            % ---- Compute frame data ----
            if i == j
                out = getMCDiagFrame(Data, Sys, i, j, k, opts);
                localUpdateDiag(dist_axes, j, out);
            else
                out = getMCoffDiagFrame(Data, Sys, i, j, k, opts);
                localUpdateOffDiag(dist_axes, i, j, out);
            end

            % ---- Apply axes limits/ticks ----
            ax = dist_axes.hand(i,j);
            localApplyAxesFormatting(ax, out);

            if j == N
                xticks_bottom{i} = out.xticks;
            end
            % Skip the diagonal: cell (1,1)'s y-axis is a probability
            % density, not a state deviation, so it shares neither the
            % units nor the scale of the other left-column cells.
            if i == 1 && i ~= j
                yticks_left{j} = out.yticks;
            end

        end
    end

    % ---- Shared exponent per group of three, on the outer labels ----
    localApplyGroupExponents(dist_axes, xticks_bottom, yticks_left, N);

end

% ========================= Local helpers =========================

function localUpdateDiag(dist_axes, j, out)
    set(dist_axes.diag_data(j), ...
        'XData', out.bin_centers, ...
        'YData', out.hist_norm);

    set(dist_axes.diag_normP(j), ...
        'XData', out.x_pdf, ...
        'YData', out.pdf_pred);

    if isfield(out,'pdf_trial')
        set(dist_axes.diag_normTrial(j), ...
            'XData', out.x_pdf, ...
            'YData', out.pdf_trial);
    end
end

function localUpdateOffDiag(dist_axes, i, j, out)
    set(dist_axes.offD_data(i,j), ...
        'XData', out.xc, ...
        'YData', out.yc, ...
        'CData', out.colors);

    set(dist_axes.offD_ellP(i,j), ...
        'XData', out.pred_ellip(1,:), ...
        'YData', out.pred_ellip(2,:));
    if isfield(out,'targ_ellip')
        set(dist_axes.offD_ellT(i,j), ...
            'XData', out.targ_ellip(1,:), ...
            'YData', out.targ_ellip(2,:));
    end
    if isfield(out,'trial_ellip')
        set(dist_axes.offD_ellMC(i,j), ...
            'XData', out.trial_ellip(1,:), ...
            'YData', out.trial_ellip(2,:));
    end
end

function localApplyAxesFormatting(ax, out)
    set(ax, ...
        'XLim',  out.xlims, ...
        'XTick', out.xticks, ...
        'YLim',  out.ylims, ...
        'YTick', out.yticks);
end

function localApplyGroupExponents(dist_axes, xticks_bottom, yticks_left, N)
% One shared x10^n per group of three, mirroring update_err_hst_axes:
% position states (1-3) and velocity states (4-6) each read on a common
% scale, with the factor shown only on the group's CENTER label - which is
% also the one carrying the units, folded into one bracket by
% axisScaleLabel, so it reads as "[10^-3 km]".
%
% X runs along the bottom row (one label per column i), Y down the left
% column (one label per row j). Both are indexed by state, so the same
% grouping applies to each.
%
% MATLAB's own ruler labels stay suppressed throughout - setting Exponent
% can bring them back, so they are re-hidden here every frame.

    for g = 1:3:N
        grp = g : min(g+2, N);
        ctr = grp(ceil(numel(grp)/2));

        expX = localGroupExponent(xticks_bottom, grp);
        expY = localGroupExponent(yticks_left,   grp);

        for idx = grp
            % --- X: bottom row, column idx ---
            axX = dist_axes.hand(idx, N);
            if isgraphics(axX)
                axX.XAxis.Exponent = expX;
                xtickformat(axX, '%0.1f');
                axX.XAxis.SecondaryLabel.Visible = 'off';
                localSetLabel(dist_axes, 'xlab', 'xlabel_base', 'xlabel_unit', ...
                              idx, idx == ctr, expX);
            end

            % --- Y: left column, row idx. Row 1's left cell is the
            %     diagonal (a density axis), so it is left out of the
            %     grouping entirely - no shared scale, no units. ---
            if idx == 1; continue; end
            axY = dist_axes.hand(1, idx);
            if isgraphics(axY)
                axY.YAxis.Exponent = expY;
                ytickformat(axY, '%0.1f');
                axY.YAxis.SecondaryLabel.Visible = 'off';
                localSetLabel(dist_axes, 'ylab', 'ylabel_base', 'ylabel_unit', ...
                              idx, idx == ctr, expY);
            end
        end
    end
end

function e = localGroupExponent(ticks_by_idx, grp)
% Largest exponent among a group's members, so no member's mantissas
% overflow. Empty/zero/non-finite tick sets are skipped; an entirely empty
% group falls back to 0.

    e = -inf;
    for idx = grp
        t = ticks_by_idx{idx};
        if isempty(t) || all(t == 0) || ~isfinite(t(end))
            continue;
        end
        ei = floor(log10(abs(t(end))));
        if isfinite(ei); e = max(e, ei); end
    end
    if ~isfinite(e); e = 0; end
end

function localSetLabel(dist_axes, hfield, basefield, unitfield, idx, show_exp, expV)
% Rewrite one outer label as "name [10^n unit]" via axisScaleLabel. The decade
% goes inside the unit bracket rather than trailing after it.
%
% Only the group's center axis shows the factor, and only it carries a unit
% at all - so for every other member this just restores the bare name.
% Non-center labels are rewritten explicitly rather than skipped, so this
% stays idempotent if a previous frame put the factor on a different axis.

    if ~isfield(dist_axes, hfield) || ~isfield(dist_axes, basefield) ...
            || ~isfield(dist_axes, unitfield)
        return;
    end
    h = dist_axes.(hfield);
    b = dist_axes.(basefield);
    u = dist_axes.(unitfield);
    if idx > numel(h) || ~isgraphics(h(idx)) || idx > numel(b) || idx > numel(u)
        return;
    end

    if show_exp
        e = expV;
    else
        e = 0;
    end
    set(h(idx), 'String', axisScaleLabel(b(idx), u(idx), e));
end
