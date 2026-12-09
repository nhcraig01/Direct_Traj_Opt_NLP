function ctrl_axes = update_ctrl_axis(ctrl_axes, Data, Sys, k)
%UPDATE_CTRL_AXIS Update control history axes (mag, az, el) up to index k.
%
% Updates deterministic lines and MC multi-trial lines (NaN-separated).
% Also separates nominal vs outlying MC trials using a 3-sigma Mahalanobis criterion.
%
% Returns ctrl_axes so any future state you add can persist.

    % ---- Common time vector (days) ----
    t_days = Data.Det.t_hst(1:k) * Sys.Ts / (3600*24);

    % ---- Magnitude (component 1) ----
    set(ctrl_axes.axUmag.Det, 'XData', t_days, 'YData', Data.Det.U_hst_sph(1:k,1));
    if Data.Det_or_Stoch == "stochastic_gauss_zoh"
        % ---- Trial count ----
        % U_hst_sph is (N_trials x N_time x 3)
        N_trials = size(Data.MC_runs.U_hst_sph, 1);
        set(ctrl_axes.axUmag.bnd, 'XData', t_days, 'YData', Data.Det.U_norm_bound_hst(1:k,1));

        nom_idx = Data.nom_idx;
        out_idx = Data.out_idx;

        [xMC, yMC] = localMCLineData(t_days, Data.MC_runs.U_hst_sph(nom_idx,1:k,1), numel(nom_idx));
        set(ctrl_axes.axUmag.MC, 'XData', xMC, 'YData', yMC);

        [xMC, yMC] = localMCLineData(t_days, Data.MC_runs.U_hst_sph(out_idx,1:k,1), numel(out_idx));
        set(ctrl_axes.axUmag.MC_out, 'XData', xMC, 'YData', yMC);
    end

    % ---- Azimuth (component 2) ----
    set(ctrl_axes.axUaz.Det, 'XData', t_days, 'YData', Data.Det.U_hst_sph(1:k,2));
    if Data.Det_or_Stoch == "stochastic_gauss_zoh"
        [xMC, yMC] = localMCLineData(t_days, Data.MC_runs.U_hst_sph(nom_idx,1:k,2), numel(nom_idx));
        set(ctrl_axes.axUaz.MC, 'XData', xMC, 'YData', yMC);

        [xMC, yMC] = localMCLineData(t_days, Data.MC_runs.U_hst_sph(out_idx,1:k,2), numel(out_idx));
        set(ctrl_axes.axUaz.MC_out, 'XData', xMC, 'YData', yMC);
    end

    % ---- Elevation (component 3) ----
    set(ctrl_axes.axUel.Det, 'XData', t_days, 'YData', Data.Det.U_hst_sph(1:k,3));
    if Data.Det_or_Stoch == "stochastic_gauss_zoh"
        [xMC, yMC] = localMCLineData(t_days, Data.MC_runs.U_hst_sph(nom_idx,1:k,3), numel(nom_idx));
        set(ctrl_axes.axUel.MC, 'XData', xMC, 'YData', yMC);

        [xMC, yMC] = localMCLineData(t_days, Data.MC_runs.U_hst_sph(out_idx,1:k,3), numel(out_idx));
        set(ctrl_axes.axUel.MC_out, 'XData', xMC, 'YData', yMC);
    end

end

% ========================= Local helpers =========================

function [xOut, yOut] = localMCLineData(t_days, yTrials, N_trials)
% Build NaN-separated polyline data for MC trials.
%
% Inputs:
%   t_days  : (k x 1) or (1 x k)
%   yTrials : (N_trials x k)
%
% Outputs:
%   xOut, yOut : 1 x (N_trials*(k+1)) vectors suitable for a single line object

    if N_trials == 0
        xOut = NaN;
        yOut = NaN;
        return
    end

    t = t_days(:).';        % 1 x k
    k = numel(t);

    % X: repeat time for each trial, add NaN separator
    xMat = repmat([t, NaN], N_trials, 1);  % N_trials x (k+1)

    % Y: append NaN separator per trial
    yTrials = reshape(yTrials, N_trials, k);
    yMat = [yTrials, NaN(N_trials,1)];     % N_trials x (k+1)

    % Convert to 1D "polyline with breaks"
    xOut = reshape(xMat.', 1, []);
    yOut = reshape(yMat.', 1, []);
end

