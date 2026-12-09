function axCov = update_CRLB_hst_axes(axCov, Data_folders, Component, Sys, opts)
%UPDATE_CRLB_HST_AXES Overlay one covariance component across several cases.
%
% Data_folders : string array of case directories, each holding a data.h5.
%                The folder NAME becomes that case's legend entry.
% Component    : "P_hst" (true-state deviation) or "Ptild_hst" (estimation
%                error / CRLB). true_state cases have no estimation error, so
%                for "Ptild_hst" they are drawn as a zero reference instead.
% Sys          : Sys.Ts / Ls / Vs for dimensionalizing.
%
% opts (all optional):
%   .N        number of stacked panels            (default 6)
%   .sig      sigma multiplier for the bound      (default 3)
%   .pad      y-range headroom factor, in decades (default 1.3)
%   .min_ticks minimum whole-decade ticks shown   (default 2)
%   .lgnd_cols legend column count for the cases   (default 2)
%   .k        truncate the history at this index  (default: all)
%   .colorset nData-by-3 line colors              (default: lines())
%   .state_map, .ND   as in update_err_hst_axes

    if nargin < 5 || isempty(opts); opts = struct(); end
    if ~isfield(opts,'N');   opts.N = 6;   end
    if ~isfield(opts,'sig'); opts.sig = 3; end
    if ~isfield(opts,'pad'); opts.pad = 1.1; end
    if ~isfield(opts,'min_ticks'); opts.min_ticks = 2; end
    if ~isfield(opts,'lgnd_cols'); opts.lgnd_cols = 3; end

    nData = numel(Data_folders);
    if isfield(opts,'colorset') && ~isempty(opts.colorset)
        C = opts.colorset;
        if size(C,1) < nData; error('opts.colorset needs at least nData rows.'); end
    else
        C = lines(nData);
    end

    % ---- Load every case once, up front ---------------------------------
    % Limits are shared across each group of three panels, so no axis can be
    % finalized until all cases are in hand.
    cases = struct('sig_hist',{},'t_days',{},'label',{},'is_true_state',{});
    targ = [];
    for d = 1:nData
        Data = load_TrajData(Data_folders(d) + "/data.h5");
        t_hst = Data.Det.t_hst;

        if isfield(opts,'k') && ~isempty(opts.k)
            k = min(opts.k, size(t_hst,1));
        else
            k = size(t_hst,1);
        end

        is_ts = Data.Feedback_type == "true_state";
        if is_ts && Component == "Ptild_hst"
            P_hst = zeros(length(t_hst),7,7);
        else
            P_hst = Data.Det.(Component);
        end

        sig_hist = zeros(k, opts.N);
        for ii = 1:opts.N
            idx = localMapState(ii, opts);
            sig_hist(:,ii) = sqrt(squeeze(P_hst(1:k, idx, idx))) * opts.sig * localGetND(Sys, idx, opts);
        end

        cases(d).sig_hist = sig_hist;
        cases(d).t_days   = t_hst(1:k) * Sys.Ts / (3600*24);
        cases(d).label    = localFolderLabel(Data_folders(d));
        cases(d).is_true_state = is_ts;

        if d == 1
            targ = zeros(1, opts.N);
            for ii = 1:opts.N
                idx = localMapState(ii, opts);
                targ(ii) = sqrt(Data.Det.P_Targ_hst(end,idx,idx)) * opts.sig * localGetND(Sys, idx, opts);
            end
            t_ref = cases(d).t_days;
        end
    end

    % ---- Draw ------------------------------------------------------------
    axCov.targ = gobjects(1, opts.N);
    axCov.bnd  = gobjects(opts.N, nData);

    for ii = 1:opts.N
        ax = axCov.hand(ii);

        axCov.targ(ii) = plot(ax, t_ref(:).', repmat(targ(ii),1,numel(t_ref)), ...
            'LineWidth',5.0, 'LineStyle','-.', 'Color',[0.3,0.7,0.3]);

        for d = 1:nData
            if cases(d).is_true_state
                % No estimation error to show - a black dashed reference.
                style = {'LineStyle','--','Color',[0,0,0]};
            else
                style = {'LineStyle','-','Color',C(d,:)};
            end
            axCov.bnd(ii,d) = plot(ax, cases(d).t_days(:).', cases(d).sig_hist(:,ii).', ...
                'LineWidth',5.0, style{:});
        end

        xlim(ax, [t_ref(1), t_ref(end)]);
    end

    % ---- One y-scale per group of three ---------------------------------
    % Limits run from the min to the max over all three panels of a group, so
    % the position rows can be compared by eye down a column and likewise the
    % velocity rows, padded by opts.pad the way the error-history axes pad
    % theirs - here multiplicatively in decades, since the axis is log.
    %
    % Ticks are the whole decades falling INSIDE those padded limits, which is
    % also what keeps the outermost labels clear of the panel borders (and so
    % clear of the neighbouring panel's labels).
    for g = 1:3:opts.N
        grp = g : min(g+2, opts.N);

        v = [];
        for ii = grp
            for d = 1:nData
                sg = cases(d).sig_hist(:,ii);
                v = [v; sg(isfinite(sg) & sg > 0)];  %#ok<AGROW>
            end
            if isfinite(targ(ii)) && targ(ii) > 0
                v = [v; targ(ii)];                   %#ok<AGROW>
            end
        end
        if isempty(v); continue; end

        [ylims, e] = localLogLimTicks(v, opts.pad, opts.min_ticks);
        labels = "$10^{" + string(e) + "}$";

        for ii = grp
            ax = axCov.hand(ii);
            ylim(ax, ylims);
            set(ax, 'YTick', 10.^e, 'YTickLabel', labels);
        end
    end

    % ---- Legend ----------------------------------------------------------
    % On the y-velocity row, right-hand side: that panel and its neighbours
    % carry the least information, so covering part of them costs nothing.
    %
    % One legend, Target first so it heads the top row. MATLAB fills
    % column-major and cannot span a cell, so Target occupies one grid
    % position like any other entry. A second legend object would be needed to
    % span, and that requires an overlaying axes which occludes the panel.
    %
    % Row count = ceil(nEntries / lgnd_cols); a panel is ~177px and a row is
    % ~1.34*lgnd_size px, so lgnd_cols and the legend font have to be chosen
    % together or the block is clipped by the panel.
    lgnd_row = min(5, opts.N);

    entries = [axCov.targ(lgnd_row), axCov.bnd(lgnd_row,:)];
    labels  = ["Target", cases.label];

    lgnd_args = {'Interpreter','latex', 'Location','east', ...
                 'NumColumns', opts.lgnd_cols};
    if isfield(opts,'fonts') && isfield(opts.fonts,'lgnd_size')
        lgnd_args = [lgnd_args, {'FontSize', opts.fonts.lgnd_size}];
    end
    axCov.lgnd = legend(axCov.hand(lgnd_row), entries, labels, lgnd_args{:});
end

% ========================= Local helpers =========================

function [ylims, e] = localLogLimTicks(v, pad, min_ticks)
% Log-axis limits and whole-decade ticks for one group of panels.
%
% The data range is padded by `pad` about its midpoint - the log-axis analogue
% of the linear headroom factor the error-history axes use - and the ticks are
% the integer decades lying strictly within the result. If fewer than
% min_ticks decades fit, the limits open up symmetrically until they do, which
% is what stops a group spanning less than a decade from rendering with one
% tick or none.

    e_lo = log10(min(v));
    e_hi = log10(max(v));
    mid  = (e_hi + e_lo) / 2;
    half = max(e_hi - e_lo, eps) / 2 * pad;

    lo = mid - half;
    hi = mid + half;
    e  = ceil(lo):floor(hi);

    while numel(e) < min_ticks
        lo = lo - 0.5;
        hi = hi + 0.5;
        e  = ceil(lo):floor(hi);
    end

    ylims = [10^lo, 10^hi];
end

function lbl = localFolderLabel(folder)
% Case label from the folder name.
%
% A name starting with digits is read as a per-arc count - "4_meas_per_arc"
% becomes "4/arc" - which is what lets the legend carry a '/' that a directory
% name cannot. Anything else falls back to the name with underscores turned
% into spaces, since an underscore is a subscript operator to the latex
% interpreter (the same treatment the measurement string already gets).
    parts = split(string(folder), filesep);
    parts = parts(strlength(parts) > 0);
    name  = parts(end);

    n = regexp(char(name), '^\d+', 'match', 'once');
    if ~isempty(n)
        lbl = string(n) + "/arc";
    else
        lbl = replace(name, "_", " ");
    end
end

function idx = localMapState(ii, opts)
    if isfield(opts,'state_map') && ~isempty(opts.state_map)
        idx = opts.state_map(ii);
    else
        idx = ii;
    end
end

function ND = localGetND(Sys, state_idx, opts)
    if isfield(opts,'ND') && ~isempty(opts.ND)
        NDopt = opts.ND;
        if isscalar(NDopt)
            ND = NDopt;
            return;
        elseif isvector(NDopt) && numel(NDopt) >= state_idx
            ND = NDopt(state_idx);
            return;
        else
            error('opts.ND must be a scalar or a vector with length >= state_idx.');
        end
    end
    if state_idx <= 3
        ND = Sys.Ls;
    else
        ND = Sys.Vs;
    end
end
