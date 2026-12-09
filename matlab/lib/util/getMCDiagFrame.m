function out = getMCDiagFrame(Data, Sys, i, j, k, opts)
%GETMCDIAGFRAME Build diagonal distribution frame data for a triangular plot.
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
%   i,j : triangular plot indices (must have i==j here)
%   k   : time index (frame)
%
% opts (optional):
%   opts.nbins     (default 50)
%   opts.pdf_npts  (default 200)
%   opts.nticks    (default 5)
%   opts.pad       (default 1.3)
%   opts.state_map (default identity: state_idx = i)
%   opts.ND        (optional scaling per-state OR scalar)
%                 - if provided as scalar: ND = opts.ND
%                 - if provided as vector length N_states: ND = opts.ND(state_idx)
%
% Output 'out' includes:
%   out.xlims, out.xticks, out.ylims, out.yticks
%   out.bin_edges, out.bin_centers, out.hist_norm
%   out.x_pdf, out.pdf_pred
%   out.pdf_targ (if Data.P_targ exists)
%   out.has_target
%   out.pdf_trial (if Data.P_trial exists)
%   out.has_trial

    % ---- checks/options ----
    assert(i == j, 'getMCDiagFrame: diagonal only (i must equal j).');

    if nargin < 6 || isempty(opts); opts = struct(); end
    if ~isfield(opts,'nbins');    opts.nbins = 50;     end
    if ~isfield(opts,'pdf_npts'); opts.pdf_npts = 200; end
    if ~isfield(opts,'nticks');   opts.nticks = 3;     end
    if ~isfield(opts,'pad');      opts.pad = 1.3;      end

    % Map triangular index -> state index
    if isfield(opts,'state_map')
        state_idx = opts.state_map(i);
    else
        state_idx = i;
    end

    % Pull required arrays
    X_mc   = Data.X_mc;
    X_ref  = Data.X_ref;
    P_pred = Data.P_pred;

    % ---- determine ND scaling ----
    ND = localGetND(Sys, state_idx, opts);

    % ---- build error samples at time k ----
    % X_mc: (N_trials x N_time x N_states)
    N_trials = size(X_mc, 1);

    x_mc_k  = squeeze(X_mc(:, k, state_idx));  % (N_trials x 1)
    x_ref_k = localRefAtK(X_ref, k, state_idx, N_trials); % (N_trials x 1)

    err_samples = ND * (x_mc_k - x_ref_k);
    err_samples = err_samples(:);

    % ---- choose symmetric x-lims ----
    x_lim = max(abs(err_samples));
    if x_lim == 0 || ~isfinite(x_lim)
        x_lim = 1; % avoid degenerate ranges
    end
    xlims = opts.pad * [-1 1] * x_lim;

    % ---- histogram ----
    bin_edges   = linspace(xlims(1), xlims(2), opts.nbins+1);
    bin_centers = 0.5 * (bin_edges(1:end-1) + bin_edges(2:end));

    counts = histcounts(err_samples, bin_edges);
    total  = sum(counts);
    if total > 0
        hist_norm = counts / total;
    else
        hist_norm = zeros(size(counts));
    end

    % ---- predicted / target PDFs from covariances ----
    x_pdf = linspace(xlims(1), xlims(2), opts.pdf_npts);

    sig_pred = ND * sqrt( max(P_pred(k, state_idx, state_idx), 0) );
    if sig_pred == 0 || ~isfinite(sig_pred)
        pdf_pred = zeros(size(x_pdf));
    else
        pdf_pred = normpdf(x_pdf, 0, sig_pred);
    end

    % Scale PDFs to histogram peak (use SAME scaling for pred/targ for comparability)
    if any(hist_norm) && max(pdf_pred) > 0
        scale_factor = max(hist_norm) / max(pdf_pred);
    else
        scale_factor = 1;
    end
    pdf_pred = pdf_pred * scale_factor;

    % ---- trial (empirical) PDF, same scale_factor for comparability ----
    has_trial = isfield(Data,'P_trial') && ~isempty(Data.P_trial);
    if has_trial
        P_trial = Data.P_trial;
        % No max(.,0): P_trial's diagonal is a sample variance, never
        % negative by construction.
        sig_trial = ND * sqrt(P_trial(k, state_idx, state_idx));
        if sig_trial == 0 || ~isfinite(sig_trial)
            pdf_trial = zeros(size(x_pdf));
        else
            pdf_trial = normpdf(x_pdf, 0, sig_trial) * scale_factor;
        end
    end

    % ---- ticks/ylims ----
    xticks = linspace(-x_lim, x_lim, opts.nticks);

    ymax = max(pdf_pred);
    ymax = opts.pad * max(ymax, eps);

    ylims = [0 ymax];

    % keep ticks away from borders a bit (your original style)
    pad_frac = 1/opts.pad;
    tmp = ymax*(1-pad_frac)/2;
    tick_lim = [0+tmp, ymax-tmp];
    yticks = linspace(tick_lim(1), tick_lim(2), opts.nticks);

    % ---- pack outputs ----
    out.xlims       = xlims;
    out.xticks      = xticks;
    out.ylims       = ylims;
    out.yticks      = yticks;
    out.bin_edges   = bin_edges;
    out.bin_centers = bin_centers;
    out.hist_norm   = hist_norm;

    out.x_pdf    = x_pdf;
    out.pdf_pred = pdf_pred;

    out.sigma_pred = sig_pred;

    out.has_trial = has_trial;
    if has_trial
        out.pdf_trial   = pdf_trial;
        out.sigma_trial = sig_trial;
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
% Returns (N_trials x 1) reference values at time k and state_idx.
%
% Accepts:
%   (N_time x N_states)               -> broadcast to all trials
%   (1 x N_time x N_states)           -> broadcast to all trials
%   (N_trials x N_time x N_states)    -> per-trial reference

    sz = size(X_ref);

    if ndims(X_ref) == 2
        % (N_time x N_states)
        x_ref_k = repmat(X_ref(k, state_idx), N_trials, 1);

    elseif ndims(X_ref) == 3
        if sz(1) == 1
            % (1 x N_time x N_states)
            x_ref_k = repmat(squeeze(X_ref(1, k, state_idx)), N_trials, 1);
        elseif sz(1) == N_trials
            % (N_trials x N_time x N_states)
            x_ref_k = squeeze(X_ref(:, k, state_idx));
        else
            error('X_ref first dim must be 1 or N_trials when 3D.');
        end

    else
        error('X_ref must be 2D (N_time x N_states) or 3D (1/N_trials x N_time x N_states).');
    end
end
