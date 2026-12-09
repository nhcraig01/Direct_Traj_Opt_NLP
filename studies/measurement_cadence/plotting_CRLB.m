function H = plotting_CRLB(Directory, Sys, color_scheme, show_title)
%PLOTTING_CRLB Covariance histories of several cases, overlaid.
%
%   Directory : folder holding one subfolder per case, each with a data.h5.
%               Every subfolder is used, and its NAME becomes the legend entry
%               (so name them for whatever is being varied, e.g. the
%               measurement cadence). A name starting with digits is read as
%               a per-arc count, so "4_meas_per_arc" is labelled "4/arc".
%   Sys       : Sys.mat contents, for dimensionalizing.
%   color_scheme : "light" | "dark"
%   show_title   : "yes"/"no" (default "yes") - papers usually want it off,
%                  since the caption carries the same information.
%
% Two figures: the true-state deviation covariance (P_hst) and the estimation
% error covariance / CRLB (Ptild_hst).

    if nargin < 3 || isempty(color_scheme); color_scheme = "light"; end
    if nargin < 4 || isempty(show_title);   show_title   = "yes";   end
    use_title = localIsYes(show_title);

    [colors, fonts] = localStyle(color_scheme);

    % Same title-band treatment as plotting_results: a fixed slice when the
    % title is on, collapsing to the right-hand pad when off so the frame
    % stays evenly inset.
    pad = [0.09,0.1,0.01,0.01];
    title_h_set = 0.1;
    if use_title; title_h = title_h_set; else; title_h = pad(3); end

    opts.colors = colors;
    opts.fonts  = fonts;
    opts.ax_pos = [0,0,1,1-title_h];
    opts.ax_pad = pad;
    opts.ax_gap = 0.01;

    Data_folders = localCaseFolders(Directory);
    if isempty(Data_folders)
        error('plotting_CRLB:noCases', 'No case subfolders with a data.h5 under %s', Directory);
    end
    Name = load_TrajData(Data_folders(1) + "/data.h5").Name;

    fig_h = 1920;
    fig_w = round(fig_h*2/3);

    figs = { 'fullcov_fig', "P_hst",     "True State Deviation Covariance History"
             'crlb_fig',    "Ptild_hst", "Estimation Error CRLB History" };

    for f = 1:size(figs,1)
        H.(figs{f,1}).fig = figure('Color',colors.fig, 'Units','pixels', ...
                                   'Position',[10,10,fig_h,fig_w], 'Renderer','opengl');
        localSgtitle(use_title, {Name, figs{f,3}}, fonts, colors);
        H.(figs{f,1}).axes = init_CRLB_hst_axes(H.(figs{f,1}).fig, opts);
        H.(figs{f,1}).axes = update_CRLB_hst_axes(H.(figs{f,1}).axes, Data_folders, figs{f,2}, Sys, opts);
    end
end

% ========================= Local helpers =========================

function [colors, fonts] = localStyle(color_scheme)
% Only what this figure actually uses. plotting_results.m carries the full
% palette (MC alphas, distribution colormap, ellipse colors); none of that
% applies here, and its block can't be shared verbatim anyway since some of
% it depends on the trial count. Case line colors come from lines(), the
% target from update_CRLB_hst_axes.

    if color_scheme == "light"
        colors.fig  = "white";
        colors.axis = "black";
        colors.text = "black";
        colors.grid = [0.0,0.0,0.0];
    elseif color_scheme == "dark"
        colors.fig  = "black";
        colors.axis = "white";
        colors.text = "white";
        colors.grid = [0.9,0.9,0.9];
    else
        error('plotting_CRLB:scheme', 'color_scheme must be "light" or "dark"');
    end

    % Matches plotting_results.m - these figures go in the same document.
    fonts.title_size = 60;
    fonts.tick_size  = 42;
    fonts.label_size = 56;
    % Smaller than plotting_results' 56: the legend sits INSIDE a panel here,
    % and at 2 columns a 5-entry legend is 3 rows. A panel is ~177px and a row
    % is ~1.34*FontSize px, so 56 would overflow and clip.
    fonts.lgnd_size  = 56;
end

function folders = localCaseFolders(Directory)
% Every immediate subfolder holding a STOCHASTIC data.h5, sorted by name.
%
% Explicit rather than ls()-indexed: the old form took whatever the last N+1
% entries happened to be, which depended on ls ordering and silently shifted
% if a folder was added. Deterministic cases are skipped - they carry no
% covariance history (and no feedback_type attribute) so there is nothing for
% them to contribute here.
    d = dir(Directory);
    d = d([d.isdir]);
    d = d(~ismember(string({d.name}), [".",".."]));
    folders = string.empty(1,0);
    for i = 1:numel(d)
        p = fullfile(d(i).folder, d(i).name);
        f = fullfile(p, 'data.h5');
        if isfile(f) && h5readatt(f, '/meta', 'stochastic') == 1
            folders(end+1) = string(p); %#ok<AGROW>
        end
    end
    folders = sort(folders);
end

function tf = localIsYes(v)
    if islogical(v) || isnumeric(v)
        tf = any(logical(v));
        return;
    end
    tf = ismember(lower(string(v)), ["yes","y","true","on","1"]);
end

function localSgtitle(use_title, txt, fonts, colors)
    if ~use_title
        return;
    end
    sgtitle(txt, 'Interpreter','latex', 'fontsize',fonts.title_size, 'Color',colors.text);
end
