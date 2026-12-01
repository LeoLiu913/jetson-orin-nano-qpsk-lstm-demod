function y = correct_cfo_nco(x, Fs, cfoHz, initialPhaseRad)
%CORRECT_CFO_NCO Apply sample-rate complex NCO frequency correction.

if nargin < 4
    initialPhaseRad = 0;
end

validateattributes(Fs, {'numeric'}, {'scalar', 'positive', 'finite'});
validateattributes(cfoHz, {'numeric'}, {'scalar', 'finite'});
validateattributes(initialPhaseRad, {'numeric'}, {'scalar', 'finite'});

wasRow = isrow(x);
x = x(:);
n = (0:numel(x)-1).';
y = x .* exp(-1j * (initialPhaseRad + 2*pi*cfoHz*n/Fs));

if wasRow
    y = y.';
end
end
