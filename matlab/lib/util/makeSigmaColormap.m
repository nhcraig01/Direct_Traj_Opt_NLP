function [cmap,cols] = makeSigmaColormap(nLevels,cols)
    if nargin < 1
        nLevels = 256;
    end

    % Positions in [0,1] that correspond to your desired blends
    from_third = 0.1;
    x_stops = [0,  1/3-from_third,  1/3,  2/3-from_third,  2/3, 1];

    t = linspace(0,1,nLevels);
    cmap = interp1(x_stops, cols, t);
end
