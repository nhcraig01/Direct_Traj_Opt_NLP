function err_hst_axes = update_err_hst_axes(err_hst_axes, Data, Sys, k, opts)
%UPDATE_MCERROR_AXES Update stacked MC error history plots up to frame k.
%
% Required Data fields:
%   Data.X_mc  : (N_trials x N_time x N_states)
%   Data.X_ref : (N_trials x N_time x N_states) OR (1 x N_time x N_states)
%                OR (N_time x N_states)  (broadcast to all trials)
%   Data.P_hst : (N_time x N_states x N_states)
%   Data.t_hst : (N_time x 1) time history (same convention as elsewhere)
%
% Sys fields used:
%   Sys.Ts, Sys.Ls, Sys.Vs (unless opts.ND overrides)
%
% opts (optional):
%   opts.N         (default 6) number of stacked plots
%   opts.sig       (default 3) sigma multiplier for bound
%   opts.nticks    (default 3) y-axis tick count
%   opts.pad       (default 1.3) y-axis headroom factor; also sets how far
%                  the outermost ticks sit in from the borders
%   opts.state_map (optional) mapping plot index -> state index
%   opts.ND        (optional) scalar or vector length >= N_states
%
% Only the y-axis gets the tick/pad treatment - x is time, and its limits
% track the animation frame (see the xlim call below).

    if nargin < 5 || isempty(opts); opts = struct(); end
    if ~isfield(opts,'N');      opts.N = 6; end
    if ~isfield(opts,'sig');    opts.sig = 3; end
    if ~isfield(opts,'nticks'); opts.nticks = 3; end
    if ~isfield(opts,'pad');    opts.pad = 1.3; end

    % ---- pull data ----
    X_mc  = Data.X_mc;
    X_ref = Data.X_ref;
    P_hst = Data.P_hst;
    t_hst = Data.t_hst;

    N_trials = size(X_mc, 1);
    N = opts.N;

    % ---- common time vector in days ----
    t_days = t_hst(1:k) * Sys.Ts / (3600*24);

    % ---- update each axis ----
    % Two passes: limits/ticks are per-axis, but the exponent is shared
    % across each group of three (see localApplyGroupExponents), so it
    % can't be decided until every axis in the group has its ticks.
    yticks_all = cell(1, N);

    for ii = 1:N
        idx = localMapState(ii, opts);
        ND  = localGetND(Sys, idx, opts);

        ax = err_hst_axes.axErr.hand(ii);

        % --- deterministic sigma bound ---
        sig_hist = sqrt(max(P_hst(1:k, idx, idx), 0)) * opts.sig * ND;  % k x 1
        set(err_hst_axes.axErr.P_bnd(ii), 'XData', t_days, 'YData', sig_hist(:).');

        % --- trial (empirical) sigma history ---
        % No max(.,0) floor here: P_trial_hst's diagonal is a sample
        % variance (sum of squares), never negative by construction. This
        % is a time-varying curve like P_bnd above, not a single constant
        % bound - sqrt of each diagonal term, per time step, scaled by the
        % sigma level and dimensionalized.
        trial_max = -inf;
        if isfield(Data,'P_trial_hst') && ~isempty(Data.P_trial_hst)
            P_trial_hst = Data.P_trial_hst;
            sig_hist_trial = sqrt(P_trial_hst(1:k, idx, idx)) * opts.sig * ND;  % k x 1
            set(err_hst_axes.axErr.P_trial(ii), 'XData', t_days, 'YData', sig_hist_trial(:).');
            trial_max = max(sig_hist_trial(:));
        end

        % --- MC error curves (NaN-separated polyline) ---
        x_mc_blk  = squeeze(X_mc(:, 1:k, idx));                      % N_trials x k
        x_ref_blk = localRefBlock(X_ref, 1:k, idx, N_trials);        % N_trials x k

        err_blk = abs(x_mc_blk - x_ref_blk) * ND;                    % N_trials x k
        
        nom_idx = Data.nom_idx;
        out_idx = Data.out_idx;

        [xMC, yMC] = localMCLineData(t_days, err_blk(nom_idx,:));
        set(err_hst_axes.axErr.MC(ii), 'XData', xMC, 'YData', yMC);

        [xMC, yMC] = localMCLineData(t_days, err_blk(out_idx,:));
        set(err_hst_axes.axErr.MC_out(ii), 'XData', xMC, 'YData', yMC);

        % --- keep x-limits consistent during animation ---
        xlim(ax, [t_days(1), t_days(end)]);

        % --- y limits/ticks ---
        % Spans everything drawn on the axis (both sigma curves and the MC
        % traces, outliers included) so nothing is clipped off the top.
        ymax_data = max([max(sig_hist(:)), trial_max, max(err_blk(:))], [], 'omitnan');
        [ylims, yticks] = localYLimTicks(ymax_data, opts);
        set(ax, 'YLim', ylims, 'YTick', yticks);
        yticks_all{ii} = yticks;
    end

    % ---- shared exponent per group of three ----
    localApplyGroupExponents(err_hst_axes.axErr, yticks_all, N);
end

% ========================= Local helpers =========================

function [ylims, yticks] = localYLimTicks(ymax_data, opts)
% Same pad-and-inset idiom as the distribution axes, in its [0, ymax] form
% (see the diagonal block of getMCDiagFrame): error histories are
% non-negative, so the range starts at zero rather than being symmetric.
%
% opts.pad does double duty - it pushes the top limit out past the data,
% and the ticks are then inset back by (1 - 1/pad)/2 of the full range at
% each end so the outermost labels clear the axis borders.

    if ~isfinite(ymax_data) || ymax_data <= 0
        ymax_data = eps;   % avoid a degenerate range
    end

    ymax  = opts.pad * ymax_data;
    ylims = [0, ymax];

    pad_frac = 1/opts.pad;
    tmp      = ymax*(1-pad_frac)/2;
    yticks   = linspace(0+tmp, ymax-tmp, opts.nticks);
end

function localApplyGroupExponents(axErr, yticks_all, N)
% One shared x10^n per group of three stacked axes - i.e. the position
% states (1-3) and the velocity states (4-6) each read on a common scale,
% rather than each panel carrying its own factor.
%
% The group's exponent is the largest of its members' (taken from each
% axis's outermost tick), so no panel's mantissas overflow. Only the
% group's CENTER axis shows the factor, folded into its ylabel's unit
% bracket by axisScaleLabel, so it reads as "[10^-3 km]".
%
% MATLAB's own ruler label is suppressed throughout: it renders oversized
% and in an awkward spot, and setting Exponent can bring it back, so it is
% re-hidden here every frame rather than only at init.

    for g = 1:3:N
        grp = g : min(g+2, N);
        ctr = grp(ceil(numel(grp)/2));

        % Group exponent = max over members (monotonic in the tick value,
        % so this is the same as the exponent of the largest tick).
        expG = -inf;
        for ii = grp
            yt = yticks_all{ii};
            if isempty(yt) || all(yt == 0) || ~isfinite(yt(end))
                continue;
            end
            e = floor(log10(abs(yt(end))));
            if isfinite(e); expG = max(expG, e); end
        end
        if ~isfinite(expG); expG = 0; end

        for ii = grp
            ax = axErr.hand(ii);
            ax.YAxis.Exponent = expG;
            ytickformat(ax, '%0.1f');
            ax.YAxis.SecondaryLabel.Visible = 'off';

            if ~isfield(axErr,'ylab') || ~isgraphics(axErr.ylab(ii))
                continue;
            end
            % Reset the outer panels explicitly rather than leaving them be -
            % keeps this idempotent if a previous frame put the factor on a
            % different axis.
            if ii == ctr
                e_ii = expG;
            else
                e_ii = 0;
            end
            set(axErr.ylab(ii), 'String', ...
                axisScaleLabel(axErr.ylabel_base(ii), axErr.ylabel_unit(ii), e_ii));
        end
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
    % Override: opts.ND
    if isfield(opts,'ND') && ~isempty(opts.ND)
        NDopt = opts.ND;
        if isscalar(NDopt)
            ND = NDopt;
            return;
        elseif isvector(NDopt) && numel(NDopt) >= state_idx
            ND = NDopt(state_idx);
            return;
        else
            error('opts.ND must be a scalar or vector with length >= state_idx.');
        end
    end

    % Default: position vs velocity scaling
    if state_idx <= 3
        ND = Sys.Ls;
    else
        ND = Sys.Vs;
    end
end

function Xref_blk = localRefBlock(X_ref, kRange, state_idx, N_trials)
% Return (N_trials x numel(kRange)) reference block for given state.
%
% Accepts:
%   (N_time x N_states)               -> broadcast to all trials
%   (1 x N_time x N_states)           -> broadcast to all trials
%   (N_trials x N_time x N_states)    -> per-trial reference

    if ndims(X_ref) == 2
        v = X_ref(kRange, state_idx).';            % 1 x k
        Xref_blk = repmat(v, N_trials, 1);

    elseif ndims(X_ref) == 3
        sz = size(X_ref);
        if sz(1) == 1
            v = squeeze(X_ref(1, kRange, state_idx));   % k x 1
            Xref_blk = repmat(v(:).', N_trials, 1);
        elseif sz(1) == N_trials
            Xref_blk = squeeze(X_ref(:, kRange, state_idx)); % N_trials x k
        else
            error('X_ref first dim must be 1 or N_trials when 3D.');
        end

    else
        error('X_ref must be 2D (N_time x N_states) or 3D (1/N_trials x N_time x N_states).');
    end
end

function [xOut, yOut] = localMCLineData(t_days, yTrials)
% Build NaN-separated polyline for many trials in one line object.

    t = t_days(:).';                  % 1 x k
    [N_trials, k] = size(yTrials);

    xMat = repmat([t, NaN], N_trials, 1);         % N_trials x (k+1)
    yMat = [yTrials, NaN(N_trials,1)];            % N_trials x (k+1)

    xOut = reshape(xMat.', 1, []);
    yOut = reshape(yMat.', 1, []);
end
