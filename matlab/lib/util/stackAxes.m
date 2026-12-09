function axPos = stackAxes(bbox, pad, gap, N)
%STACKAXES Positions for N axes stacked top-to-bottom inside a bounding box.
%
%   bbox = [L B W H] normalized in the parent figure
%   pad  = [padL padB padR padT] inset inside bbox
%   gap  = vertical gap between adjacent axes
%
%   axPos{1} is the TOP axis.
%
% Shared by every stacked-panel figure (error history, CRLB history) so the
% geometry is defined once rather than copied per init function.

    L = bbox(1); B = bbox(2); W = bbox(3); H = bbox(4);
    pL = pad(1); pB = pad(2); pR = pad(3); pT = pad(4);

    innerL = L + pL;
    innerB = B + pB;
    innerW = W - pL - pR;
    innerH = H - pB - pT;

    axH = (innerH - (N-1)*gap) / N;

    axPos = cell(1,N);
    for i = 1:N
        y = innerB + innerH - i*axH - (i-1)*gap;
        axPos{i} = [innerL, y, innerW, axH];
    end
end
