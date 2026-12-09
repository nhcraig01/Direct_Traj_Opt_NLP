function out = getMCoffDiagFrame(Data, Sys, i, j, k, opts)
%GETMCOFFDIAGFRAME Build off-diagonal (i<j) distribution frame data.
%
% Expected Data fields:
%   Data.X_mc   : (N_trials x N_time x N_states)  true MC histories
%   Data.X_ref  : (1 x N_time x N_states) OR (N_trials x N_time x N_states)
%                 OR (N_time x N_states) (treated as trial-invariant)
%   Data.P_pred : (N_time x N_states x N_states)  covariance history (predicted)
% Optional:
%   Data.P_targ  : (N_time x N_states x N_states)  target covariance history
%   Data.P_trial : (N_time x N_states x N_states)  empirical (MC sample) covariance history
%
% Indices:
%   i,j : triangular plot indices (off-diagonal expects i<j)
%   k   : time index (frame)
%
% opts (optional):
%   opts.nbins       (default 100)   -> number of bins per axis
%   opts.nticks      (default 5)
%   opts.pad         (default 1.3)
%   opts.sig_lvl     (default 3)     -> passed to makeCovEllip
%   opts.smooth_sig  (default 5)     -> Gaussian kernel sigma (in bins)
%   opts.smooth_rad  (default 5)     -> kernel radius (bins), kernel is (2R+1)^2
%   opts.state_map   (default identity: state_idx = i/j)
%   opts.ND          optional ND scaling (scalar or vector length N_states)
%
% Output 'out' includes:
%   out.xlims, out.xticks, out.ylims, out.yticks
%   out.bins_x, out.bins_y, out.xc, out.yc
%   out.hist_cts, out.colors
%   out.pred_ellip
%   out.targ_ellip (if Data.P_targ exists)
%   out.has_target
%   out.trial_ellip (if Data.P_trial exists)
%   out.has_trial

    if nargin < 6 || isempty(opts); opts = struct(); end
    if ~isfield(opts,'nbins');      opts.nbins = 100; end
    if ~isfield(opts,'nticks');     opts.nticks = 3;  end
    if ~isfield(opts,'pdf_npts');   opts.pdf_npts = 200; end
    if ~isfield(opts,'pad');        opts.pad = 1.3;   end
    if ~isfield(opts,'sig_lvl');    opts.sig_lvl = 3; end
    if ~isfield(opts,'smooth_sig'); opts.smooth_sig = 5; end
    if ~isfield(opts,'smooth_rad'); opts.smooth_rad = 5; end

    % Map triangular indices -> state indices
    if isfield(opts,'state_map')
        state_x = opts.state_map(i);
        state_y = opts.state_map(j);
    else
        state_x = i;
        state_y = j;
    end

    % Pull required arrays
    X_mc   = Data.X_mc;
    X_ref  = Data.X_ref;
    P_pred = Data.P_pred;

    has_target = isfield(Data,'P_targ') && ~isempty(Data.P_targ);
    if has_target
        P_targ = Data.P_targ;
    end

    % ND scaling per axis
    ND_x = localGetND(Sys, state_x, opts);
    ND_y = localGetND(Sys, state_y, opts);

    % ---- error samples at time k (trial-wise ref broadcasting) ----
    N_trials = size(X_mc, 1);

    x_mc_k  = squeeze(X_mc(:, k, state_x));                  % (N_trials x 1)
    y_mc_k  = squeeze(X_mc(:, k, state_y));                  % (N_trials x 1)
    x_ref_k = localRefAtK(X_ref, k, state_x, N_trials);      % (N_trials x 1)
    y_ref_k = localRefAtK(X_ref, k, state_y, N_trials);      % (N_trials x 1)

    errs_x = ND_x * (x_mc_k - x_ref_k);
    errs_y = ND_y * (y_mc_k - y_ref_k);

    % ---- axis limits/ticks (symmetric) ----
    lim_x = max(abs(errs_x));
    lim_y = max(abs(errs_y));
    if ~isfinite(lim_x) || lim_x == 0; lim_x = 1; end
    if ~isfinite(lim_y) || lim_y == 0; lim_y = 1; end

    xlims  = opts.pad * [-1 1] * lim_x;
    ylims  = opts.pad * [-1 1] * lim_y;
    xticks = linspace(-lim_x, lim_x, opts.nticks);
    yticks = linspace(-lim_y, lim_y, opts.nticks);

    % ---- 2D histogram on fixed range ----
    % Use nbins+1 edges so you get nbins cells
    bins_x = linspace(xlims(1), xlims(2), opts.nbins+1);
    bins_y = linspace(ylims(1), ylims(2), opts.nbins+1);

    xc = 0.5 * (bins_x(1:end-1) + bins_x(2:end));
    yc = 0.5 * (bins_y(1:end-1) + bins_y(2:end));

    hist_cts = histcounts2(errs_x, errs_y, bins_x, bins_y).'; % transpose to match imagesc orientation

    % Smooth histogram (Gaussian kernel in "bin space")
    hist_cts = localSmooth2(hist_cts, opts.smooth_sig, opts.smooth_rad);

    % Convert counts to sigma-level colormap bins (your existing function)
    colors = makeSigmaLevelMap(hist_cts);

    % ---- Predicted ellipse from covariance ----
    Sigma_pred = squeeze(P_pred(k, :, :));   % (N_states x N_states)
    mu         = zeros(size(Sigma_pred,1), 1);

    pred_ellip = makeCovEllip(mu, Sigma_pred, state_x, state_y, [ND_x, ND_y], opts);

    % ---- Target ellipse from covariance (optional) ----
    targ_ellip = [];
    if has_target
        if k <= Data.info.length_transfer
            sigma_targ = squeeze(P_targ(1,:,:));
        else
            k_post_insert = k-Data.info.length_transfer+1;
            sigma_targ = squeeze(P_targ(k_post_insert,:,:));
        end
        targ_ellip = makeCovEllip(mu, sigma_targ, state_x, state_y, [ND_x, ND_y], opts);
    end

    % ---- Trial (empirical MC) ellipse from covariance (optional) ----
    has_trial = isfield(Data,'P_trial') && ~isempty(Data.P_trial);
    if has_trial
        P_trial = Data.P_trial;
        Sigma_trial = squeeze(P_trial(k, :, :));
        trial_ellip = makeCovEllip(mu, Sigma_trial, state_x, state_y, [ND_x, ND_y], opts);
    end

    % ---- pack outputs ----
    out.xlims      = xlims;
    out.xticks     = xticks;
    out.ylims      = ylims;
    out.yticks     = yticks;

    out.bins_x     = bins_x;
    out.bins_y     = bins_y;
    out.xc         = xc;
    out.yc         = yc;

    out.hist_cts   = hist_cts;
    out.colors     = colors;

    out.pred_ellip = pred_ellip;

    out.has_target = has_target;
    if has_target
        out.targ_ellip = targ_ellip;
    end

    out.has_trial = has_trial;
    if has_trial
        out.trial_ellip = trial_ellip;
    end

end

% ========================= Local helpers =========================

function ND = localGetND(Sys, state_idx, opts)
    % Priority: opts.ND overrides everything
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

    % Default behavior: first 3 states scale by Ls, others by Vs
    if state_idx <= 3
        ND = Sys.Ls;
    else
        ND = Sys.Vs;
    end
end

function x_ref_k = localRefAtK(X_ref, k, state_idx, N_trials)
% Returns (N_trials x 1) reference values at time k, state_idx.
%
% Accepts:
%   (N_time x N_states)               -> broadcast to all trials
%   (1 x N_time x N_states)           -> broadcast to all trials
%   (N_trials x N_time x N_states)    -> per-trial reference

    if ndims(X_ref) == 2
        x_ref_k = repmat(X_ref(k, state_idx), N_trials, 1);

    elseif ndims(X_ref) == 3
        sz = size(X_ref);
        if sz(1) == 1
            x_ref_k = repmat(squeeze(X_ref(1, k, state_idx)), N_trials, 1);
        elseif sz(1) == N_trials
            x_ref_k = squeeze(X_ref(:, k, state_idx));
        else
            error('X_ref first dim must be 1 or N_trials when 3D.');
        end

    else
        error('X_ref must be 2D (N_time x N_states) or 3D (1/N_trials x N_time x N_states).');
    end
end

function A = localSmooth2(A, sig, rad)
% Gaussian smoothing in bin space using conv2.
    if sig <= 0 || rad <= 0
        return;
    end

    r = -rad:rad;
    [xG, yG] = meshgrid(r, r);
    g = exp(-(xG.^2 + yG.^2) ./ (2*sig^2));
    g = g ./ sum(g(:));

    A = conv2(A, g, 'same');
end
