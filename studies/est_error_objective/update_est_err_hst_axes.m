function axE = update_est_err_hst_axes(axE, Data_folders, Sys, opts)
%UPDATE_EST_ERR_HST_AXES Overlay each case's 3-sigma estimation error (Ptild).
%
% Data_folders : string array of case directories, each holding a data.h5
% Sys          : Sys.Ts / Ls / Vs for dimensionalizing
% opts.colorset : nData-by-3 line colors (required)
% opts.sig       sigma multiplier             (default 3)
% opts.nticks    y ticks per axis              (default 3)
% opts.pad       y headroom factor             (default 1.3)
% opts.order     draw order of the cases (default 1:nData)
% opts.case_style @(d) cell of plot() name-value pairs for case d
%                 (default: LineWidth 5, colorset colour)
%
% Limits/ticks are per axis, with one x10^n per group of three, as in
% update_err_hst_axes.

    if ~isfield(opts,'sig');       opts.sig = 3;           end
    if ~isfield(opts,'nticks');    opts.nticks = 3;        end
    if ~isfield(opts,'pad');       opts.pad = 1.3;         end

    N = 6;
    nData = numel(Data_folders);
    C = opts.colorset;
    ND = [Sys.Ls Sys.Ls Sys.Ls Sys.Vs Sys.Vs Sys.Vs];

    axE.bnd  = gobjects(N, nData);
    ymax = zeros(1, N);

    if isfield(opts,'order'); order = opts.order; else; order = 1:nData; end
    if isfield(opts,'case_style'); style = opts.case_style; else; style = @(d) {'LineWidth',5.0, 'Color',C(d,:)}; end

    for d = order
        Data = load_TrajData(Data_folders(d) + "/data.h5");
        t_days = Data.Det.t_hst(:).' * Sys.Ts / (3600*24);
        for ii = 1:N
            sig_hist = sqrt(squeeze(Data.Det.Ptild_hst(:,ii,ii))).' * opts.sig * ND(ii);
            sty = style(d);
            axE.bnd(ii,d) = plot(axE.hand(ii), t_days, sig_hist, sty{:});
            ymax(ii) = max(ymax(ii), max(sig_hist));
        end
        if d == 1; t_ref = t_days; end
    end

    yticks_all = cell(1, N);
    for ii = 1:N
        ax = axE.hand(ii);
        xlim(ax, t_ref([1 end]));

        ytop = opts.pad * max(ymax(ii), eps);
        inset = ytop * (1 - 1/opts.pad) / 2;
        yticks_all{ii} = linspace(inset, ytop - inset, opts.nticks);
        set(ax, 'YLim', [0, ytop], 'YTick', yticks_all{ii});
    end

    % One x10^n per group of three, shown on the group's center label
    for g = [1 4]
        grp = g:g+2;
        expG = max(cellfun(@(yt) floor(log10(yt(end))), yticks_all(grp)));
        for ii = grp
            ax = axE.hand(ii);
            ax.YAxis.Exponent = expG;
            ytickformat(ax, '%0.1f');
            ax.YAxis.SecondaryLabel.Visible = 'off';
            set(axE.ylab(ii), 'String', axisScaleLabel(axE.ylabel_base(ii), axE.ylabel_unit(ii), ...
                expG * (ii == g+1)));
        end
    end
end
