function [cfoHz, diagnostics] = estimate_qpsk_cfo_fourth_power(x, Fs, opts)
%ESTIMATE_QPSK_CFO_FOURTH_POWER Blind sample-domain QPSK CFO estimator.
% The fourth power removes the ideal QPSK data phase. The estimator does not
% require symbol timing or symbol-rate samples.

if nargin < 3
    opts = struct();
end
opts = apply_defaults(opts, Fs);

x = x(:);
x = x(isfinite(real(x)) & isfinite(imag(x)));
validateattributes(x, {'numeric'}, {'vector', 'nonempty'});
validateattributes(Fs, {'numeric'}, {'scalar', 'positive', 'finite'});

if numel(x) > opts.max_samples
    first = floor((numel(x) - opts.max_samples)/2) + 1;
    x = x(first:first + opts.max_samples - 1);
else
    first = 1;
end

x = x - mean(x);
rmsAmplitude = sqrt(mean(abs(x).^2));
amplitudeFloor = max(opts.amplitude_floor_ratio * rmsAmplitude, eps);
amplitude = abs(x);

% Unit-modulus fourth power with linear amplitude weighting suppresses
% low-amplitude pulse transitions without allowing peaks to dominate.
z = x.^4 ./ max(amplitude.^3, amplitudeFloor^3);

N = numel(z);
if N < 32
    error("estimate_qpsk_cfo_fourth_power:TooShort", ...
        "At least 32 complex samples are required.");
end

window = 0.5 - 0.5*cos(2*pi*(0:N-1).'/(N-1));
nfftRequested = N * opts.nfft_oversample;
nfft = 2^nextpow2(nfftRequested);
nfft = min(nfft, opts.max_nfft);
nfft = max(nfft, 2^nextpow2(N));

spectrum = fftshift(fft(z .* window, nfft));
powerSpectrum = abs(spectrum).^2;
fourthPowerFrequency = (-nfft/2:nfft/2-1).' * (Fs/nfft);

searchMask = abs(fourthPowerFrequency) <= 4*opts.max_abs_cfo_hz;
searchIndices = find(searchMask);
if isempty(searchIndices)
    error("estimate_qpsk_cfo_fourth_power:EmptySearch", ...
        "The configured CFO search interval is empty.");
end

[peakPower, localPeak] = max(powerSpectrum(searchMask));
peakIndex = searchIndices(localPeak);
binOffset = parabolic_bin_offset(powerSpectrum, peakIndex);
fourthPowerHz = fourthPowerFrequency(peakIndex) + binOffset*(Fs/nfft);
cfoHz = fourthPowerHz / 4;

searchPower = powerSpectrum(searchMask);
noiseFloor = median(searchPower);
qualityDb = 10*log10(max(peakPower, realmin)/max(noiseFloor, realmin));

plotMask = abs(fourthPowerFrequency/4) <= opts.max_abs_cfo_hz;
plotPower = powerSpectrum(plotMask);
plotPowerDb = 10*log10(max(plotPower, realmin));
plotPowerDb = plotPowerDb - max(plotPowerDb);

diagnostics.method = "qpsk-fourth-power-fft";
diagnostics.cfo_hz = cfoHz;
diagnostics.fourth_power_peak_hz = fourthPowerHz;
diagnostics.quality_db = qualityDb;
diagnostics.nfft = nfft;
diagnostics.bin_resolution_cfo_hz = Fs/(4*nfft);
diagnostics.input_sample_offset = first - 1;
diagnostics.input_sample_count = N;
diagnostics.frequency_hz = fourthPowerFrequency(plotMask)/4;
diagnostics.spectrum_db = plotPowerDb;
end

function opts = apply_defaults(opts, Fs)
if ~isfield(opts, "max_abs_cfo_hz")
    opts.max_abs_cfo_hz = 0.1 * Fs;
end
if ~isfield(opts, "max_samples")
    opts.max_samples = 131072;
end
if ~isfield(opts, "nfft_oversample")
    opts.nfft_oversample = 8;
end
if ~isfield(opts, "max_nfft")
    opts.max_nfft = 2^22;
end
if ~isfield(opts, "amplitude_floor_ratio")
    opts.amplitude_floor_ratio = 0.08;
end

validateattributes(opts.max_abs_cfo_hz, {'numeric'}, ...
    {'scalar', 'positive', 'finite', '<', Fs/8});
validateattributes(opts.max_samples, {'numeric'}, ...
    {'scalar', 'integer', 'positive'});
validateattributes(opts.nfft_oversample, {'numeric'}, ...
    {'scalar', 'integer', 'positive'});
end

function offset = parabolic_bin_offset(powerSpectrum, index)
offset = 0;
if index <= 1 || index >= numel(powerSpectrum)
    return
end

y1 = log(max(powerSpectrum(index-1), realmin));
y2 = log(max(powerSpectrum(index), realmin));
y3 = log(max(powerSpectrum(index+1), realmin));
denominator = y1 - 2*y2 + y3;
if abs(denominator) > eps
    offset = 0.5 * (y1 - y3) / denominator;
    offset = max(-0.5, min(0.5, offset));
end
end
