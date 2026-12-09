function str = axisScaleLabel(name, unit, expo)
%AXISSCALELABEL Compose a latex axis label from a name, its units and a decade.
%
%   axisScaleLabel("\delta y", "\mathrm{km}", -3)
%       -> "$\delta y \left[ 10^{-3}\,\mathrm{km} \right]$"
%
%   axisScaleLabel("\delta x", "", -3)      % axis carries no units
%       -> "$\delta x$"
%
% Inputs are math-mode bodies WITHOUT the surrounding $ - this function adds
% them - so that the scale can be placed inside the unit bracket.
%
% The decade goes INSIDE the bracket rather than trailing after it as
% "[km] x10^-3": the bracket then reads as one complete statement of what a
% tick value means, instead of closing before its own scale factor arrives.
% This is the usual convention in print, which is what these figures are for.
%
% An EMPTY unit means this axis is not the one carrying the scale for its
% group - only one label per group does, to keep the figure uncluttered - so
% the bare name comes back and the factor is dropped. Groups here are always
% adjacent (three stacked panels, or the three rulers of one 3D box), so the
% members without units read their scale off the one that has it.

    name = string(name);
    unit = string(unit);

    if ismissing(name)
        str = "";
        return;
    end

    if ismissing(unit) || strlength(unit) == 0
        str = "$" + name + "$";
        return;
    end

    if expo == 0
        inner = unit;
    else
        inner = "10^{" + string(expo) + "}\," + unit;
    end

    str = "$" + name + " \left[ " + inner + " \right]$";
end
