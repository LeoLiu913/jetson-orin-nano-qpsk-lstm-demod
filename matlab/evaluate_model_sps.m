function [metricsTable, streams] = evaluate_model_sps( ...
    xMatched, cfg, payloadCentersZeroBased, payloadSymbols, payloadIds)
%EVALUATE_MODEL_SPS Measure fixed-decimation fidelity at 4/8/16 sps.

xMatched = xMatched(:);
payloadCentersZeroBased = payloadCentersZeroBased(:);
payloadSymbols = payloadSymbols(:);
payloadIds = payloadIds(:);

targetSpsValues = cfg.model_sps(:);
numModes = numel(targetSpsValues);
decimation = zeros(numModes, 1);
sampleRateMsps = zeros(numModes, 1);
packedDataRateMbps = zeros(numModes, 1);
featureDimension = zeros(numModes, 1);
retainedSpectralPower = zeros(numModes, 1);
roundTripNmseDb = zeros(numModes, 1);
oracleEvmPercent = zeros(numModes, 1);
oracleSer = zeros(numModes, 1);
streams = cell(numModes, 1);

for k = 1:numModes
    targetSps = targetSpsValues(k);
    factor = cfg.tx_ovsr / targetSps;
    assert(factor == round(factor), "model_sps must divide tx_ovsr.");

    y = xMatched(1:factor:end);
    streams{k} = y;
    targetFs = cfg.Fs_adc/factor;

    decimation(k) = factor;
    sampleRateMsps(k) = targetFs/1e6;
    packedDataRateMbps(k) = targetFs*32/1e6;
    featureDimension(k) = 3*targetSps*2;
    retainedSpectralPower(k) = spectral_power_inside_nyquist( ...
        xMatched, cfg.Fs_adc, targetFs/2);
    roundTripNmseDb(k) = round_trip_nmse_db(xMatched, y, factor);

    targetCenters = payloadCentersZeroBased/factor;
    valid = targetCenters >= 0 & targetCenters <= numel(y)-1;
    sampled = interp1((0:numel(y)-1).', y, targetCenters(valid), ...
        "pchip");
    reference = payloadSymbols(valid);
    referenceIds = payloadIds(valid);

    gain = (sampled' * reference) / max(sampled' * sampled, eps);
    equalized = gain * sampled;
    oracleEvmPercent(k) = 100 * sqrt(mean(abs(equalized-reference).^2) / ...
        mean(abs(reference).^2));

    constellation = exp(1j * (pi/4 + (pi/2)*(0:3)));
    distances = abs(equalized - reshape(constellation, 1, [])).^2;
    [~, decisions] = min(distances, [], 2);
    oracleSer(k) = mean((decisions-1) ~= referenceIds);
end

metricsTable = table(targetSpsValues, decimation, sampleRateMsps, ...
    packedDataRateMbps, featureDimension, retainedSpectralPower, ...
    roundTripNmseDb, oracleEvmPercent, oracleSer, ...
    'VariableNames', {'model_sps', 'decimation', 'sample_rate_msps', ...
    'packed_data_rate_mbps', 'feature_dimension', ...
    'retained_spectral_power', 'round_trip_nmse_db', ...
    'oracle_evm_percent', 'oracle_ser'});
end

function retained = spectral_power_inside_nyquist(x, Fs, halfBandwidth)
maxSamples = min(numel(x), 131072);
first = floor((numel(x)-maxSamples)/2) + 1;
x = x(first:first+maxSamples-1);
x = x - mean(x);
N = numel(x);
window = 0.5 - 0.5*cos(2*pi*(0:N-1).'/(N-1));
nfft = 2^nextpow2(N);
powerSpectrum = abs(fftshift(fft(x.*window, nfft))).^2;
frequency = (-nfft/2:nfft/2-1).' * Fs/nfft;
retained = sum(powerSpectrum(abs(frequency) <= halfBandwidth)) / ...
    sum(powerSpectrum);
end

function nmseDb = round_trip_nmse_db(reference, decimated, factor)
if factor == 1
    nmseDb = -Inf;
    return
end

reconstructed = interpft(decimated, numel(decimated)*factor);
lengthToUse = min(numel(reference), numel(reconstructed));
trim = min(512, floor(lengthToUse/10));
indices = (trim+1:lengthToUse-trim).';
reference = reference(indices);
reconstructed = reconstructed(indices);

gain = (reconstructed' * reference) / ...
    max(reconstructed' * reconstructed, eps);
errorSignal = reference - gain*reconstructed;
nmse = sum(abs(errorSignal).^2) / sum(abs(reference).^2);
nmseDb = 10*log10(max(nmse, realmin));
end
