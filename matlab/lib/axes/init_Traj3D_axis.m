function ax3D = init_Traj3D_axis(parent_fig, Data, Sys, opts)
%INIT_TRAJ3D_AXIS Initialize the 3D trajectory axes and plot handles.
%
% opts.ax_pos = [left bottom width height] normalized wrt parent_fig
% opts.ax_pad = [padL padB padR padT] normalized inset inside bbox (optional)
% opts.LagPts = vector of Lagrange point indices to plot (default [1 2])
% opts.burn_stride = plot every burn_stride-th control sample (optional)
% opts.burn_scale  = feather length scale in km per unit |U| (optional)
% opts.projections = which wall projections of the transfer to draw, any of
%                    "xy" / "xz" / "yz" (default: all three). Reversed axis
%                    order is accepted too, so "zx" means the same as "xz".
% opts.proj_n      = how many connector lines to draw between the trajectory
%                    and its projections (default 40, endpoints included)
% opts.mc_frac     = fraction of the window half-span the largest Monte Carlo
%                    dispersion should occupy once amplified (default 0.05)
% opts.mc_trials   = how many trials to draw, evenly sampled from the ensemble
%                    (default: all). Overlapping lines accumulate opacity, so
%                    a full 1000-trial ensemble saturates whatever the alpha.
%
% Requires: opts.colors, opts.fonts

    arguments
        parent_fig (1,1) matlab.ui.Figure
        Data
        Sys
        opts struct
    end

    % ---- Style inputs ----
    if ~isfield(opts,'colors'); error('opts.colors is required'); end
    if ~isfield(opts,'fonts');  error('opts.fonts is required');  end
    colors = opts.colors;
    fonts  = opts.fonts;

    % ---- Axes position (normalized) ----
    if isfield(opts,'ax_pos')
        bbox = opts.ax_pos(:).';   % [L B W H]
    else
        bbox = []; % let MATLAB place it
    end

    % Optional padding: [L B R T]
    if isfield(opts,'ax_pad')
        pad = opts.ax_pad(:).';
        if numel(pad) == 1
            pad = repmat(pad,1,4);
        end
    else
        pad = [0 0 0 0];
    end

    % ---- Create axes ----
    ax3D.hand = axes('Parent', parent_fig);
    if ~isempty(bbox)
        pos = localInsetPosition(bbox, pad);
        view(ax3D.hand,0,0);
        set(ax3D.hand,'Position',pos);
    end
    enableDefaultInteractivity(ax3D.hand);

    localStyleAxis3D(ax3D.hand, colors, fonts);

    % ---- Static geometry (bodies, Lagrange points) ----
    ax3D.earth = plot_Earth(50,0,Sys.dim.r1); 
    ax3D.moon  = plot_Moon(50, Sys.dim.r2);

    if isfield(opts,'LagPts')
        LagPts = opts.LagPts;
    else
        LagPts = [1 2];
    end

    localPlotLagPts(ax3D.hand, Sys, LagPts, colors,opts);

    % ---- Dynamic objects (patches for orbits/transfer) ----
    alpha_orb = linspace(0.1, 0.99, length(Data.Orb0.t_hst)+1).';

    ax3D.Orb0 = patch(ax3D.hand, 'Faces',[],'Vertices',[], ...
        'FaceColor','none', 'EdgeColor','flat', 'LineWidth',5, ...
        'FaceVertexCData',colors.Orb0, 'FaceVertexAlphaData',alpha_orb, ...
        'EdgeAlpha','flat','FaceAlpha','flat');

    ax3D.Orbf = patch(ax3D.hand, 'Faces',[],'Vertices',[], ...
        'FaceColor','none', 'EdgeColor','flat', 'LineWidth',5, ...
        'FaceVertexCData',colors.Orbf, 'FaceVertexAlphaData',alpha_orb, ...
        'EdgeAlpha','flat','FaceAlpha','flat');

    % ---- Monte Carlo trials, dispersions amplified ----
    % Created BEFORE the transfer patch so the mean trajectory draws on top of
    % the cloud, and before the legend so AutoUpdate doesn't pull it in.
    %
    % Raw dispersions sit well under 1% of the window half-span - invisible at
    % this scale - so each trial is drawn as reference + mc_scale*(trial -
    % reference). That is NOT a physical trajectory; it is the deviation blown
    % up about the mean path. mc_scale is frozen here rather than recomputed
    % per frame, so the cloud doesn't breathe as k advances.
    %
    % One line object holds every trial, NaN-separated (the same trick the MC
    % error histories use) - a handle per trial would be thousands to update.
    [~, ~, lim_max_mc] = localComputeLimitsAndCamera(Data, Sys);
    [ax3D.mc_scale, mc_clr] = localMCScale(Data, Sys, opts, lim_max_mc);
    ax3D.mc_idx = localMCTrialIdx(Data, opts);
    ax3D.mc = plot3(ax3D.hand, nan, nan, nan, 'LineWidth',1.0, 'Color',mc_clr);

    ax3D.traj = patch(ax3D.hand, 'Faces',[],'Vertices',[], ...
        'FaceColor','none', 'EdgeColor','interp', 'LineWidth',5, ...
        'FaceVertexCData',[]);

    % ---- Wall projections ("shadows") of the transfer ----
    % Order is fixed: [XY on the floor, XZ on a y-wall, YZ on an x-wall].
    % opts.projections selects which of those are drawn; the other handles
    % still exist (so indices stay meaningful) but are Visible='off'.
    %
    % Which wall each one lands on is chosen per frame from the camera (see
    % update_traj3D_axis), so it stays correct if the view is animated.
    % Created BEFORE the legend below, so legend's AutoUpdate doesn't pull
    % them in - same as the Lagrange points and burn quiver.
    shadow_clr = colors.traj_shadow;

    ax3D.shadow_on = localProjectionMask(opts);
    vis = ["off","on"];

    ax3D.traj_shadow = gobjects(1,3);
    for s = 1:3
        ax3D.traj_shadow(s) = plot3(ax3D.hand, nan, nan, nan, ...
            'LineWidth', 5, 'Color', shadow_clr, 'linestyle','-', ...
            'Visible', vis(1 + ax3D.shadow_on(s)));
    end

    % ---- Connectors from the trajectory down to each projection ----
    % One line object per projection, holding every connector for that wall
    % as a single NaN-separated polyline (same trick the MC error plots use
    % to draw hundreds of trials in one object) - drawing them individually
    % would mean hundreds of handles to update per frame.
    %
    % Sampled rather than drawn at every point, or the connectors read as a
    % solid sheet. Spaced by equal ARC LENGTH along the trajectory rather
    % than by equal index, so they stay evenly spread instead of bunching up
    % wherever the trajectory is slow (apoapsis) and thinning out where it is
    % fast - opts.proj_n sets how many, see localConnectorIdx.
    %
    % Resolved here from the full trajectory rather than per frame, so
    % connectors stay anchored and accumulate as k advances instead of
    % reshuffling - same as burn feathers. update_traj3D_axis always adds the
    % current last point on top of these, so the leading end stays anchored.
    ax3D.proj_idx = localConnectorIdx(opts, Data.Det.X_hst(:,1:3));

    ax3D.traj_connect = gobjects(1,3);
    for s = 1:3
        ax3D.traj_connect(s) = plot3(ax3D.hand, nan, nan, nan, ...
            'LineWidth', 2, 'Color', shadow_clr, 'LineStyle', ':', ...
            'Visible', vis(1 + ax3D.shadow_on(s)));
    end

    % ---- Burn feather settings ----
    % Plot roughly every burn_stride-th control sample
    if isfield(opts,'burn_stride')
        ax3D.burn_stride = opts.burn_stride;
    else
        ax3D.burn_stride = round(length(Data.Det.U_hst(:,1))/Data.info.N_arcs/5);
    end


    % ---- Burn feathers: shaft-only quiver ----
    ax3D.burn = quiver3(ax3D.hand, ...
        nan, nan, nan, ...
        nan, nan, nan, ...
        0, ...
        'Color', [1 0 0], ...
        'LineWidth', 2, ...
        'ShowArrowHead', 'off');

    % ---- Labels ----
    % Names and units kept apart, same as the error-history and distribution
    % axes: localApplyAxisExponent composes them with the shared decade via
    % axisScaleLabel, which puts the factor inside the unit bracket.
    %
    % Only X carries the unit. All three rulers are on one common scale
    % (localComputeLimitsAndCamera gives them equal spans, and the axes are
    % 'equal'), so repeating "[10^5 km]" three times around one box is noise -
    % Y and Z are left as bare direction names and read off X.
    ax3D.label_base = ["\hat{X}", "\hat{Y}", "\hat{Z}"];
    ax3D.label_unit = ["\mathrm{km}", "", ""];
    ax3D.lab = [ ...
        xlabel(ax3D.hand, axisScaleLabel(ax3D.label_base(1), ax3D.label_unit(1), 0), 'Interpreter','latex', 'FontSize',fonts.label_size), ...
        ylabel(ax3D.hand, axisScaleLabel(ax3D.label_base(2), ax3D.label_unit(2), 0), 'Interpreter','latex', 'FontSize',fonts.label_size), ...
        zlabel(ax3D.hand, axisScaleLabel(ax3D.label_base(3), ax3D.label_unit(3), 0), 'Interpreter','latex', 'FontSize',fonts.label_size)];

    % ---- Legend ----
    ax3D.lgnd = localMakeLegend(ax3D.hand, ax3D.moon, colors, fonts);

    % ---- Limits + camera ----
    [lims, cam, lim_max] = localComputeLimitsAndCamera(Data, Sys);
    ax3D.cam = cam;
    
    set(ax3D.hand,'XLimMode','manual','YLimMode','manual','ZLimMode','manual');
    xlim(ax3D.hand, lims.x);
    ylim(ax3D.hand, lims.y);
    zlim(ax3D.hand, lims.z);

    % Exponent out of the tick labels and into the axis labels - same idiom as
    % the error-history and distribution axes. Done once here rather than per
    % frame because these limits are manual and never move.
    localApplyAxisExponent(ax3D.hand, ax3D.lab, ax3D.label_base, ax3D.label_unit, lims);

    set(ax3D.hand, 'CameraTarget', cam.tar);
    set(ax3D.hand, 'CameraPosition', cam.pos);
    set(ax3D.hand, 'CameraViewAngle', camva(ax3D.hand));

    % Feather length scaling [km / control-unit]
    if isfield(opts,'burn_scale')
        ax3D.burn_scale = opts.burn_scale;
    else
        ax3D.burn_scale = 0.1 * lim_max;
    end
end

% ========================= Local helpers =========================

function idx = localMCTrialIdx(Data, opts)
% Which trials to draw. Opacity accumulates where lines overlap - 1000 trials
% at any sane alpha reach effective opacity 1 and bury the mean trajectory -
% so the ensemble is thinned by drawing an even sample of it rather than by
% chasing a smaller alpha. Frozen at init so the same trials are shown every
% frame instead of the cloud reshuffling.

    idx = [];
    if ~isfield(Data,'MC_runs') || ~isfield(Data.MC_runs,'X_hsts')
        return;
    end
    N = size(Data.MC_runs.X_hsts,1);

    if isfield(opts,'mc_trials') && ~isempty(opts.mc_trials)
        n_want = min(N, max(1, round(opts.mc_trials)));
    else
        n_want = N;
    end
    idx = unique(round(linspace(1, N, n_want)));
end

function [scale, clr] = localMCScale(Data, Sys, opts, lim_max)
% Amplification factor and colour for the Monte Carlo cloud.
%
% scale puts the LARGEST dispersion at opts.mc_frac of the window half-span,
% rounded to a multiple of 5 so the figure can quote a round number, and
% floored at 5 so it can never round away to nothing. Taking the max rather
% than a percentile guarantees no trial escapes that bound.
%
% Colour is a flat matted grey: the red/blue thrust colouring is the mean
% trajectory's language and the cloud shouldn't borrow it. Alpha follows the
% same trial-count taper the MC control plots use, so a bigger ensemble thins
% out instead of saturating.

    if isfield(opts,'mc_frac') && ~isempty(opts.mc_frac)
        frac = opts.mc_frac;
    else
        frac = 0.15;
    end

    scale = 5;
    if isfield(opts,'colors') && isfield(opts.colors,'mc_traj')
        clr = opts.colors.mc_traj;
    else
        clr = [0.45 0.45 0.45];
    end

    if ~isfield(Data,'MC_runs') || ~isfield(Data.MC_runs,'X_hsts')
        if size(clr,2) < 4; clr(4) = 0.1; end
        return;                 % deterministic: handle exists, stays empty
    end

    X_mc  = Data.MC_runs.X_hsts(:,:,1:3);
    X_ref = Data.Det.X_hst(:,1:3);
    dev   = (X_mc - reshape(X_ref, 1, size(X_ref,1), 3)) * Sys.Ls;   % km
    dev_max = max(vecnorm(dev,2,3), [], 'all');

    if isfinite(dev_max) && dev_max > 0
        scale = max(5, round(frac*lim_max/dev_max/5)*5);
    end

    if size(clr,2) < 4
        clr(4) = 0.3/(log10(max(size(X_mc,1),1))+0.3);
    end
end

function idx = localConnectorIdx(opts, pos)
% Trajectory indices at which to draw projection connectors, spaced by equal
% arc length. opts.proj_n is how many to draw across the whole trajectory,
% both endpoints included - a count rather than a raw stride so it doesn't
% have to be retuned when the trajectory resolution changes.
%
% Arc length is the cumulative CHORD length through 3D position space, which
% is exact enough at these sample densities. No need to dimensionalize by Ls:
% a uniform scaling of pos leaves the normalized arc length - and therefore
% the chosen indices - unchanged.

    if isfield(opts,'proj_n') && ~isempty(opts.proj_n)
        n_want = max(2, round(opts.proj_n));
    else
        n_want = 40;
    end

    n_pts = size(pos,1);
    if n_pts < 2
        idx = 1;
        return;
    end

    s = [0; cumsum(vecnorm(diff(pos),2,2))];

    % A stationary trajectory has no arc length to distribute along, so fall
    % back to index spacing rather than dividing by zero.
    if s(end) <= 0
        idx = unique(round(linspace(1, n_pts, n_want)));
        return;
    end

    % Snap each equal-arc-length station to its nearest real sample index, so
    % connectors always land exactly on plotted vertices. Done as an explicit
    % nearest search rather than interp1(...,'nearest') because s is only
    % non-decreasing, not strictly increasing - a repeated position (zero
    % length segment at an arc join, say) would make interp1 error on
    % non-unique sample points.
    %
    % unique() also collapses duplicate hits from asking for more connectors
    % than there are samples. Both endpoints come along for free as the
    % first/last station.
    stations = linspace(0, s(end), n_want);        % (1 x n_want)
    [~, idx]  = min(abs(s - stations), [], 1);     % s is (n_pts x 1)
    idx = unique(idx);
end

function localApplyAxisExponent(ax, labs, base, unit, lims)
% Move the x10^n off the tick labels and into the axis labels, matching what
% the error-history and distribution axes do.
%
% ONE shared exponent across X/Y/Z rather than one per ruler. The three share
% a common spatial scale - localComputeLimitsAndCamera gives all three the
% same span about their own centers, and the axes are 'equal' - so per-ruler
% factors would let a reader misjudge the shape of the trajectory. Taken from
% the largest limit magnitude so no ruler's mantissas overflow, and read off
% the limits rather than the ticks because tick values aren't necessarily
% resolved yet this early in init.
%
% Only X carries the units and the factor; Y and Z are bare direction names.
% Since all three rulers share one scale, repeating "[10^5 km]" on every edge
% of the box is noise. Note this differs from the stacked 2D axes only in
% WHICH member is chosen (there, the group's center) - the rule is the same:
% one label per shared scale. If this figure ever gets a per-ruler scale, the
% other two need their units back.
%
% MATLAB's own ruler label (SecondaryLabel) is suppressed: it renders
% oversized and in an awkward spot. Setting Exponent is what can bring it
% back, so it is hidden after, not before.

    v = abs([lims.x, lims.y, lims.z]);
    v = v(isfinite(v) & v > 0);
    if isempty(v)
        expo = 0;
    else
        expo = floor(log10(max(v)));
    end

    rulers = [ax.XAxis, ax.YAxis, ax.ZAxis];
    setfmt = {@xtickformat, @ytickformat, @ztickformat};

    for i = 1:3
        rulers(i).Exponent = expo;
        setfmt{i}(ax, '%0.1f');
        rulers(i).SecondaryLabel.Visible = 'off';

        if ~isgraphics(labs(i))
            continue;
        end
        % A member with no unit gets the bare name back, factor and all
        % dropped - axisScaleLabel handles that, so no branch needed here.
        set(labs(i), 'String', axisScaleLabel(base(i), unit(i), expo));
    end
end

function mask = localProjectionMask(opts)
% Which wall projections to draw, as a logical over [xy, xz, yz].
%
% opts.projections holds any of "xy"/"xz"/"yz" in any order; the reversed
% spellings ("yx"/"zx"/"zy") mean the same plane and are accepted. Omitting
% the field draws all three, which keeps callers that predate this option
% behaving as they did.

    names = ["xy","xz","yz"];

    if ~isfield(opts,'projections') || isempty(opts.projections)
        mask = true(1,3);
        return;
    end

    sel = lower(string(opts.projections(:)).');
    sel = replace(sel, "yx", "xy");
    sel = replace(sel, "zx", "xz");
    sel = replace(sel, "zy", "yz");

    unknown = sel(~ismember(sel, names));
    if ~isempty(unknown)
        warning('init_Traj3D_axis:unknownProjection', ...
            'Ignoring unknown projection(s): %s. Valid values are xy, xz, yz.', ...
            strjoin(unknown, ', '));
    end

    mask = ismember(names, sel);
end

function localStyleAxis3D(ax, colors, fonts)
    grid(ax,'on'); hold(ax,'on'); 
    set(ax, ...
        'Color',     colors.fig, ...
        'XColor',    colors.axis, ...
        'YColor',    colors.axis, ...
        'ZColor',    colors.axis, ...
        'GridColor', colors.grid, ...
        'TickLabelInterpreter', 'latex', ...
        'FontSize',  fonts.tick_size);
    axis(ax,'equal');
end

function pos = localInsetPosition(bbox, pad)
% bbox = [L B W H], pad = [pL pB pR pT]
    L = bbox(1); B = bbox(2); W = bbox(3); H = bbox(4);
    pL = pad(1); pB = pad(2); pR = pad(3); pT = pad(4);
    pos = [L+pL, B+pB, W-pL-pR, H-pB-pT];
end

function localPlotLagPts(ax, Sys, LagPts, colors,opts)
    P = Sys.LagrPts(LagPts,:) * Sys.Ls;
    plot3(ax, P(:,1), P(:,2), P(:,3), ...
        'LineStyle','none','Marker','^','MarkerSize',20, ...
        'LineWidth',5,'Color',colors.text);

    text(ax, P(:,1), P(:,2), P(:,3), ...
        "$L_{"+string(LagPts(:))+"}$", ...
        'Interpreter','latex', 'VerticalAlignment','bottom', ...
        'FontSize',opts.fonts.lgnd_size, 'Color',colors.text);
end

function lgnd = localMakeLegend(ax, hMoon, colors, fonts)
    tmp0 = plot3(ax, nan, nan, nan, '-', 'LineWidth',4, 'Color',colors.Orb0);
    tmp1 = plot3(ax, nan, nan, nan, '-', 'LineWidth',4, 'Color',colors.Orbf);

    lgnd = legend(ax, [hMoon,tmp0,tmp1], ...
        {'Moon','$\mathrm{Orb}_0$','$\mathrm{Orb}_f$'}, ...
        'Interpreter','latex', 'FontSize',fonts.lgnd_size, 'TextColor',colors.text);

    lgnd.Units = 'normalized';
    ax.Units = 'normalized';
    lgnd.Location = 'northeast';
end

function [lims, cam, lim_max] = localComputeLimitsAndCamera(Data, Sys)
    pos_vals = [Data.Orb0.X_hst(:,1:3); Data.Orbf.X_hst(:,1:3); Data.Det.X_hst(:,1:3)];
    center = (max(pos_vals) + min(pos_vals))./2;
    center_km = center * Sys.Ls;

    orb0_max = max(max(abs(Data.Orb0.X_hst(:,1:3) - center))) * Sys.Ls;
    orbf_max = max(max(abs(Data.Orbf.X_hst(:,1:3) - center))) * Sys.Ls;
    tran_max = max(max(abs(Data.Det.X_hst(:,1:3)  - center))) * Sys.Ls;

    lim_max = 1.1 * max([orb0_max, orbf_max, tran_max]);

    lims.x = center_km(1) + [-1 1]*lim_max;
    lims.y = center_km(2) + [-1 1]*lim_max;
    lims.z = center_km(3) + [-1 1]*lim_max;

    cam.tar = center_km;
    cam.az0 = 30;
    cam.daz = 0.35;
    cam.az  = cam.az0;
    cam.el  = 25;
    cam.r   = lim_max*2*10;

    cam.pos = cam.tar + cam.r * [ ...
        cosd(cam.el)*cosd(cam.az), ...
        cosd(cam.el)*sind(cam.az), ...
        sind(cam.el) ];
end