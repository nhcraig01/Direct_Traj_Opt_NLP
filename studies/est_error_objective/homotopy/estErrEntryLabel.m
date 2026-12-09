function s = estErrEntryLabel(name)
%ESTERRENTRYLABEL LaTeX label for a pool entry name.
%   "dV0.41523_s2_sig1.00e-04" -> "$\Delta V_0 = 0.415$ km/s (seed 2, $\sigma_u = 10^{-4}$)"
%   Legacy entries ("dV0.53766_legacy") have no seed/sigma.
    name = string(name);
    dv = str2double(regexp(name, '^dV([\d.]+)', 'tokens', 'once'));
    s = sprintf("$\\Delta V_0 = %.3f$ km/s", dv);
    t = regexp(name, '_s(\d+)_sig([\d.eE+-]+)$', 'tokens', 'once');
    if isempty(t)
        s = s + " (legacy)";
        return;
    end
    sig = str2double(t{2});
    e = floor(log10(sig));
    m = sig / 10^e;
    if abs(m - 1) < 1e-6
        sig_txt = sprintf("10^{%d}", e);
    else
        sig_txt = sprintf("%.3g \\times 10^{%d}", m, e);
    end
    s = s + sprintf(" (seed %s, $\\sigma_u = %s$)", t{1}, sig_txt);
end
