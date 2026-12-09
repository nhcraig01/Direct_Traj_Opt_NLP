function C = makeSigmaLevelMap(Hist_cts)
    D = Hist_cts;
    D(D < 0) = 0;

    total = sum(D(:));
    if total <= 0
        C = zeros(size(D));
        return;
    end

    v = D(:);
    [vs, idx] = sort(v, 'descend');   % density rank
    w = vs / total;
    cumMass = cumsum(w);

    % 2D Gaussian probabilities
    p1 = chi2cdf(1^2, 2);   % 1σ mass in 2D
    p2 = chi2cdf(2^2, 2);   % 2σ mass in 2D

    level_flat = zeros(size(v));

    for k = 1:numel(v)
        p = cumMass(k);
        if p <= p1
            % 0σ → 1σ: map to [0, 1/3]
            t = p / p1;               % 0→1
            level_flat(k) = (1/3)*t;
        elseif p <= p2
            % 1σ → 2σ: map to [1/3, 2/3]
            t = (p - p1) / (p2 - p1); % 0→1
            level_flat(k) = 1/3 + (1/3)*t;
        else
            % 2σ → ∞: map to [2/3, 1]
            t = (p - p2) / (1 - p2);  % 0→1
            level_flat(k) = 2/3 + (1/3)*t;
        end
    end

    % Put those levels back in image shape
    C = zeros(size(D));
    C(idx) = level_flat;    % important: map by idx, not k
end
