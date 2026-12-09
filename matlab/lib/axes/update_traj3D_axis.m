function ax3D = update_traj3D_axis(ax3D, Data, Sys, k)
%UPDATE_3DAXIS Update 3D trajectory axis artists at frame index k.
%
% Updates:
%   ax3D.Orb0  : departure orbit patch
%   ax3D.Orbf  : arrival orbit patch
%   ax3D.traj  : transfer trajectory patch (0..k)
%   ax3D.burn  : burn feather quiver
%   ax3D.cam   : camera bookkeeping + view update
%
% Returns ax3D so updated cam state persists.

    % ---- Current time ----
    tNow = Data.Det.t_hst(k);

    % ---- Departure orbit ----
    posOrb0_km = Data.Orb0.X_hst(:,1:3) * Sys.Ls;
    tWrap0     = mod(tNow, Data.Orb0.t_hst(end));
    ax3D.Orb0  = localSetPolylinePatch(ax3D.Orb0, posOrb0_km, Data.Orb0.t_hst, tWrap0);

    % ---- Arrival orbit ----
    tEndTransfer = Data.Det.t_hst(Data.info.length_transfer);
    tRel         = tNow - tEndTransfer;

    posOrbf_km = Data.Orbf.X_hst(:,1:3) * Sys.Ls;
    tWrapF     = mod(tRel, Data.Orbf.t_hst(end));
    ax3D.Orbf  = localSetPolylinePatch(ax3D.Orbf, posOrbf_km, Data.Orbf.t_hst, abs(tWrapF));

    % ---- Transfer trajectory up to k ----
    posTraj_km = Data.Det.X_hst(1:k,1:3) * Sys.Ls;

    if size(posTraj_km,1) >= 2
        faces = [(1:size(posTraj_km,1)-1)' (2:size(posTraj_km,1))'];
    else
        faces = zeros(0,2);
    end

    clr_dat = DetTraj2ClrDat(Data, k);

    set(ax3D.traj, ...
        'Faces', faces, ...
        'Vertices', posTraj_km, ...
        'FaceVertexCData', clr_dat);

    % ---- Monte Carlo trials, deviations amplified about the mean ----
    localUpdateMC(ax3D, Data, Sys, k);

    % ---- Camera update ----
    cam = ax3D.cam;
    % cam.az  = cam.az0 - cam.daz * k; % uncomment for videos
    cam.pos = cam.tar + cam.r * [ ...
        cosd(cam.el)*cosd(cam.az), ...
        cosd(cam.el)*sind(cam.az), ...
        sind(cam.el) ];

    ax3D.cam = cam;
    view(ax3D.hand, [cam.az, cam.el]);

    % ---- Wall projections of the transfer ----
    % After the camera update, since which walls count as "far" depends on it.
    localUpdateShadows(ax3D, posTraj_km, cam);

    % ============================================================
    % ---- Burn feathers (quiver update) ----
    % Assumes:
    %   Data.U_arc_hst is [N x 3]
    %   Data.Det.X_hst is [M x ...]
    %   k is the current plotted transfer index
    %
    % Feather bases are sampled from the currently plotted trajectory.
    % Feather directions are opposite the burn direction, proportional
    % to magnitude, and downsampled by ax3D.burn_stride.
    % ============================================================

    U = Data.Det.U_hst;                 % [N x 3]
    N_u = size(U,1);

    if k >= 2 && N_u >= 1
        % Number of burn samples to show up to current frame
        nShow = min(k, N_u);

        % Downsample so plot does not get too busy
        idx = 1:ax3D.burn_stride:nShow;
        idx = idx(:);

        % Base points along currently plotted trajectory
        Xq = Data.Det.X_hst(idx,1) * Sys.Ls;
        Yq = Data.Det.X_hst(idx,2) * Sys.Ls;
        Zq = Data.Det.X_hst(idx,3) * Sys.Ls;

        % Feather vectors: opposite to control direction
        Uq = -ax3D.burn_scale * U(idx,1);
        Vq = -ax3D.burn_scale * U(idx,2);
        Wq = -ax3D.burn_scale * U(idx,3);

        set(ax3D.burn, ...
            'XData', Xq, ...
            'YData', Yq, ...
            'ZData', Zq, ...
            'UData', Uq, ...
            'VData', Vq, ...
            'WData', Wq);
    else
        set(ax3D.burn, ...
            'XData', nan, ...
            'YData', nan, ...
            'ZData', nan, ...
            'UData', nan, ...
            'VData', nan, ...
            'WData', nan);
    end

end

% ========================= Local helpers =========================

function localUpdateMC(ax3D, Data, Sys, k)
% Draw every trial as reference + mc_scale*(trial - reference), truncated at
% the current frame, as one NaN-separated polyline.
%
% The amplification (fixed at init, see localMCScale) is what makes the cloud
% visible: raw dispersions are a fraction of a percent of the window. The
% trials are therefore deliberately NOT physical paths - they show the shape
% of the dispersion about the mean, at an exaggerated scale.

    if ~isfield(ax3D,'mc') || ~isgraphics(ax3D.mc)
        return;
    end
    if ~isfield(Data,'MC_runs') || ~isfield(Data.MC_runs,'X_hsts')
        return;                       % deterministic: leave the handle empty
    end

    if isfield(ax3D,'mc_idx') && ~isempty(ax3D.mc_idx)
        sel = ax3D.mc_idx;
    else
        sel = 1:size(Data.MC_runs.X_hsts,1);
    end
    X_mc  = Data.MC_runs.X_hsts(sel, 1:k, 1:3);        % (n_sel, k, 3)
    X_ref = Data.Det.X_hst(1:k, 1:3);                  % (k, 3)
    ref   = reshape(X_ref, 1, k, 3);

    amp = (ref + ax3D.mc_scale * (X_mc - ref)) * Sys.Ls;   % (N, k, 3) km

    % NaN column between trials so one line object holds them all.
    N = size(amp,1);
    pad = NaN(N,1);
    xs = reshape([amp(:,:,1), pad].', 1, []);
    ys = reshape([amp(:,:,2), pad].', 1, []);
    zs = reshape([amp(:,:,3), pad].', 1, []);

    set(ax3D.mc, 'XData', xs, 'YData', ys, 'ZData', zs);
end

function localUpdateShadows(ax3D, pos_km, cam)
% Project the transfer onto three walls of the axis box by replotting it
% with one coordinate pinned to an axis limit. MATLAB has no native
% projection, so this is the standard trick.
%
% The wall picked for each axis is the one FACING AWAY from the camera -
% pinning to the near wall would draw the shadows in front of the
% trajectory instead of behind it. Derived from the camera angles each
% frame rather than fixed at init, so it stays right if the azimuth sweep
% in the video path is re-enabled.
%
% Relies on the axis limits being manual (set in init_Traj3D_axis): with
% auto limits, adding a shadow at the current limit would extend the data
% extent, MATLAB would refit, and the shadow would drift off the wall.

    if ~isfield(ax3D,'traj_shadow')
        return;
    end

    ax = ax3D.hand;
    xl = xlim(ax); yl = ylim(ax); zl = zlim(ax);

    % index 1 = low wall, 2 = high wall; flip when the camera crosses to the
    % negative side of that axis
    xw = xl(1 + (cosd(cam.az) < 0));
    yw = yl(1 + (sind(cam.az) > 0));
    zw = zl(1 + (cam.el < 0));

    if isempty(pos_km)
        pos_km = nan(1,3);
    end
    o = ones(size(pos_km,1),1);

    set(ax3D.traj_shadow(1), 'XData',pos_km(:,1), 'YData',pos_km(:,2), 'ZData',zw*o);
    set(ax3D.traj_shadow(2), 'XData',pos_km(:,1), 'YData',yw*o,        'ZData',pos_km(:,3));
    set(ax3D.traj_shadow(3), 'XData',xw*o,        'YData',pos_km(:,2), 'ZData',pos_km(:,3));

    % ---- Connectors from the trajectory to each projection ----
    if ~isfield(ax3D,'traj_connect')
        return;
    end
    % Equal-arc-length stations, picked once in init_Traj3D_axis from the FULL
    % trajectory - so keep only the ones reached by frame k, and force in the
    % current last point so the leading end is always anchored rather than
    % stopping short of the trajectory tip.
    n = size(pos_km,1);
    if isfield(ax3D,'proj_idx')
        idx = ax3D.proj_idx(:).';
    else
        % Stale ax3D from an older init_Traj3D_axis. Degrade to a coarse index
        % spacing rather than 1:n - every point would draw a connector at every
        % sample, which reads as a solid sheet across the whole box, not as an
        % obviously-wrong plot you could diagnose at a glance.
        idx = round(linspace(1, n, min(n, 40)));
    end
    idx = unique([idx(idx <= n), n]);

    p = pos_km(idx,:);
    c = ones(numel(idx),1);
    e = nan(numel(idx),1);      % NaN breaks between connectors

    % Each row is one connector: [start, end, break].
    localSetConnector(ax3D.traj_connect(1), [p(:,1) p(:,1) e], [p(:,2) p(:,2) e], [p(:,3) zw*c  e]);
    localSetConnector(ax3D.traj_connect(2), [p(:,1) p(:,1) e], [p(:,2) yw*c   e], [p(:,3) p(:,3) e]);
    localSetConnector(ax3D.traj_connect(3), [p(:,1) xw*c   e], [p(:,2) p(:,2) e], [p(:,3) p(:,3) e]);
end

function localSetConnector(h, X, Y, Z)
% Flatten [start end NaN] rows into one NaN-separated polyline, so every
% connector for a wall lives in a single line object.
    set(h, 'XData', reshape(X.',1,[]), ...
           'YData', reshape(Y.',1,[]), ...
           'ZData', reshape(Z.',1,[]));
end

function hPatch = localSetPolylinePatch(hPatch, pos_km, tVec, tQuery)
% Rotate polyline so the point closest to tQuery is first, then assign to patch.

    [~, idx0] = min(abs(tVec - tQuery));

    posRot = [pos_km(idx0:end,:); pos_km(1:idx0,:)];

    N = size(posRot,1);
    if N >= 2
        faces = [(1:N-1)' (2:N)'];
    else
        faces = zeros(0,2);
    end

    set(hPatch, 'Faces', faces, 'Vertices', posRot);
end