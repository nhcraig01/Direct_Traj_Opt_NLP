function makeVideo(Data, Sys, idxRange, outFile, opts)
% makeTrajMCVideo  Render trajectory + MC frames into a video.
%
%   makeTrajMCVideo(Data, Sys, [iStart iEnd], "out.mp4")
%   makeTrajMCVideo(..., opts)
%
% INPUTS
%   Data     : your data struct (must contain Det.t_hst, etc.)
%   Sys      : system struct
%   idxRange : [iStart iEnd] indices into Data.Det.t_hst
%   outFile  : output video filename (e.g., "traj_mc.mp4")
%
%   opts (optional struct):
%       .fps      : frames per second (default tries to match real time)
%       .step     : index step between frames (default 1)
%       .useExportGraphics : true/false (default false → use getframe)
%       .resolution        : DPI for exportgraphics (default 150)
%       .overwrite         : true/false (default true)
%       .verbose           : true/false (default true)
%
% REQUIREMENTS
%   Assumes you have:
%       H = makeFrame_init(Data, Sys);
%       makeFrame_update(H, Data, Sys, i);
%   where H.fig is the figure handle.

arguments
    Data
    Sys
    idxRange (1,2) double {mustBeInteger, mustBePositive}
    outFile (1,1) string
    opts.fps (1,1) double {mustBePositive} = NaN   % auto if NaN
    opts.color_scheme (1,1) string
    opts.step (1,1) double {mustBePositive} = 1
    opts.useExportGraphics (1,1) logical = false
    opts.resolution (1,1) double {mustBePositive} = 150
    opts.overwrite (1,1) logical = true
    opts.verbose (1,1) logical = true
end

iStart = idxRange(1);
iEnd   = idxRange(2);

if iEnd < iStart
    error('idxRange must be [iStart iEnd] with iEnd >= iStart.');
end

% Output file handling
if exist(outFile,"file") && ~opts.overwrite
    error('Output file "%s" already exists and opts.overwrite=false.', outFile);
end
outDir = fileparts(outFile);
if ~isempty(outDir) && ~exist(outDir,'dir')
    mkdir(outDir);
end

% ---- Choose FPS (try to match real time if not provided) ----
if isnan(opts.fps)
    t = Data.Det.t_hst;       % assume evenly spaced
    dt = t(2) - t(1);         % physical dt per index
    timeScale = 1.0;          % 1.0 = ~real time, <1 = slower, >1 = faster
    opts.fps = timeScale / dt;
end

% ---- Initialize figure & handles once ----
H = vid_makeFrame_init(Data, Sys, opts.color_scheme);
fig = H.fig;

% Make sure figure is visible & stable in size
figure(fig);  %#ok<LFIG>
drawnow;

% ---- VideoWriter setup ----
v = VideoWriter(outFile, 'MPEG-4');
v.FrameRate = opts.fps;
try
    v.Quality = 95;
catch
end
open(v);

cleanupObj = onCleanup(@() safeCloseVideo(v));

% For exportgraphics path
if opts.useExportGraphics
    tmpPNG = tempname + ".png";
else
    tmpPNG = "";
end

idxList = iStart:opts.step:iEnd;
nFrames = numel(idxList);

if opts.verbose
    fprintf('Writing %d frames (%d→%d) to "%s" at %.2f fps...\n', ...
        nFrames, iStart, iEnd, outFile, opts.fps);
end

t0 = tic;

for k = 1:nFrames
    i = idxList(k);

    % Update figure contents for this frame
    vid_makeFrame_update(H, Data, Sys, i);

    % Capture frame
    if opts.useExportGraphics
        % Higher quality, a bit slower
        exportgraphics(fig, tmpPNG, ...
            'Resolution', opts.resolution, ...
            'BackgroundColor','white');
        img = imread(tmpPNG);
        frame = im2frame(img);
    else
        % Simpler, usually fine for video
        drawnow limitrate nocallbacks;
        frame = getframe(fig);
    end

    writeVideo(v, frame);

    if opts.verbose && (k==1 || mod(k, max(1,floor(nFrames/10)))==0 || k==nFrames)
        fprintf('  Frame %d/%d (i = %d) – %.1fs elapsed\n', ...
            k, nFrames, i, toc(t0));
    end
end

if opts.useExportGraphics && ~isempty(tmpPNG) && isfile(tmpPNG)
    delete(tmpPNG);
end

if opts.verbose
    fprintf('Done. Saved video: %s\n', outFile);
end

end % function

function safeCloseVideo(v)
    if ~isempty(v) && isvalid(v)
        try, close(v); end
    end
end
