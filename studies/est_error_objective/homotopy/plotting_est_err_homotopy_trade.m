function plotting_est_err_homotopy_trade(tag_dir, title_txt)
%PLOTTING_EST_ERR_HOMOTOPY_TRADE dV vs J_est for every transfer's nu sweep in runs/<TAG>/.
% One line per transfer in nu order, starting at its pool solution (nu = 0).
    d = dir(tag_dir);
    entries = string({d([d.isdir] & ~startsWith({d.name}, '.')).name});

    % Same window and fonts as the trajectory figures (plotting_est_err_cases)
    figure('Color', 'white', 'Units', 'pixels', 'Position', [10, 10, 1920, 1280]);
    hold on; grid on; box on;
    for e = entries
        [dV, J] = localReadSweep(fullfile(tag_dir, e));
        h = plot(dV, J, '-o', 'LineWidth', 3, 'MarkerSize', 10, 'DisplayName', estErrEntryLabel(e));
        h.MarkerFaceColor = h.Color;
    end

    set(gca, 'YScale', 'log', 'TickLabelInterpreter', 'latex', 'FontSize', 42);
    xlabel('$\Delta V$ [km/s]', 'Interpreter', 'latex', 'FontSize', 56);
    ylabel('$J_{\mathrm{est}}$ [ND]', 'Interpreter', 'latex', 'FontSize', 56);
    title(title_txt, 'Interpreter', 'latex', 'FontSize', 60);
    legend('Interpreter', 'latex', 'Location', 'best', 'FontSize', 36);
end

function [dV, J] = localReadSweep(entry_dir)
% Per nu (sorted): dV [km/s] from data.h5, J_est from terms.yaml.
    d = dir(fullfile(entry_dir, "nu_*"));
    [~, o] = sort(str2double(extractAfter(string({d.name}), "nu_")));
    d = d(o);
    n = numel(d);
    dV = nan(n,1); J = nan(n,1);
    for i = 1:n
        f = fullfile(entry_dir, d(i).name);
        txt = fileread(fullfile(f, "terms.yaml"));
        J(i) = str2double(regexp(txt, '^J_est:\s*(\S+)', 'tokens', 'once', 'lineanchors'));
        dV(i) = double(h5readatt(fullfile(f, "data.h5"), "/det", "dV_mean"));
    end
end
