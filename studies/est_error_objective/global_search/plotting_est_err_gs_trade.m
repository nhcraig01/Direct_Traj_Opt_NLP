function plotting_est_err_gs_trade(tag_dir, title_txt)
%PLOTTING_EST_ERR_GS_TRADE dV vs J_est for every global-search solve in runs/<TAG>/.
% One point per J*_s*_nu* entry (with a data.h5), coloured by nu. The line is
% the Pareto front: the solves no other solve beats on both dV and J_est.
% Click a point: ringed, its info shown, and its entry name copied to the
% clipboard (for the detailed figures' entries list). Click empty space to clear.
    d = dir(fullfile(tag_dir, "J*"));
    d = d([d.isdir]);
    n = numel(d);
    names = string({d.name}).';
    dV = nan(n,1); J = nan(n,1); nu = nan(n,1); majors = nan(n,1); opt = strings(n,1);
    for i = 1:n
        f = fullfile(tag_dir, d(i).name);
        if ~isfile(fullfile(f, "data.h5")); continue; end   % still being written
        txt = fileread(fullfile(f, "terms.yaml"));
        val = @(key) string(regexp(txt, ['^' key ':\s*''?(\S+?)''?$'], 'tokens', 'once', 'lineanchors'));
        J(i)  = str2double(val('J_est'));
        nu(i) = str2double(val('nu'));
        majors(i) = str2double(val('majors'));
        opt(i) = val('final_opt');
        dV(i) = double(h5readatt(fullfile(f, "data.h5"), "/det", "dV_mean"));
    end
    ok = ~isnan(dV);
    names = names(ok); dV = dV(ok); J = J(ok); nu = nu(ok); majors = majors(ok); opt = opt(ok);

    % Pareto front: sorted by dV, keep each point with a lower J_est than all before it
    [dVs, i] = sort(dV); Js = J(i);
    front = Js < [inf; cummin(Js(1:end-1))];

    % Same window and fonts as the homotopy figures
    figure('Color', 'white', 'Units', 'pixels', 'Position', [10, 10, 1920, 1280]);
    ax = gca; hold on; grid on; box on;
    plot(dVs(front), Js(front), 'k-', 'LineWidth', 3, 'DisplayName', 'Pareto front', 'PickableParts', 'none');
    sc = scatter(dV, J, 200, nu, 'filled', 'MarkerEdgeColor', [0.3 0.3 0.3], 'DisplayName', 'solves');

    set(ax, 'YScale', 'log', 'TickLabelInterpreter', 'latex', 'FontSize', 42);
    colormap(ax, parula); clim([0 1]);
    cb = colorbar; cb.TickLabelInterpreter = 'latex';
    ylabel(cb, '$\nu$', 'Interpreter', 'latex', 'FontSize', 56);
    xlabel('$\Delta V$ [km/s]', 'Interpreter', 'latex', 'FontSize', 56);
    ylabel('$J_{\mathrm{est}}$ [ND]', 'Interpreter', 'latex', 'FontSize', 56);
    title(title_txt + " (" + numel(dV) + " solves)", 'Interpreter', 'latex', 'FontSize', 60);
    legend('Interpreter', 'latex', 'Location', 'best', 'FontSize', 36, 'AutoUpdate', 'off');

    % Click-to-inspect: a ring + info box, both ignored by clicks themselves
    ring = plot(ax, nan, nan, 'o', 'MarkerSize', 30, 'LineWidth', 4, 'Color', 'r', 'PickableParts', 'none');
    tip = text(ax, nan, nan, '', 'Interpreter', 'none', 'FontSize', 26, 'BackgroundColor', 'w', ...
        'EdgeColor', 'k', 'Margin', 8, 'Clipping', 'off', 'PickableParts', 'none', 'VerticalAlignment', 'bottom');
    ax.Interactions = [panInteraction, rulerPanInteraction, zoomInteraction];   % no built-in data tips
    sc.ButtonDownFcn = @(~, evt) pick(evt.IntersectionPoint);
    ax.ButtonDownFcn = @(~, ~) unpick();

    function pick(p)
        % nearest point to the click, in screen-like units (log y)
        xl = xlim(ax); yl = log10(ylim(ax));
        [~, k] = min(hypot((dV - p(1)) / diff(xl), (log10(J) - log10(p(2))) / diff(yl)));
        set(ring, 'XData', dV(k), 'YData', J(k));
        if dV(k) > mean(xl); ha = 'right'; else; ha = 'left'; end
        tip.Position = [dV(k), J(k) * 1.06, 0];
        tip.HorizontalAlignment = ha;
        tip.String = {char(names(k)), ...
            sprintf('nu = %.4f', nu(k)), ...
            sprintf('dV = %.5f km/s,  J_est = %.4g', dV(k), J(k)), ...
            sprintf('%d majors, final opt %s', majors(k), opt(k)), ...
            '(name copied to clipboard)'};
        clipboard('copy', char(names(k)));
    end

    function unpick()
        set(ring, 'XData', nan, 'YData', nan);
        tip.String = '';
    end
end
