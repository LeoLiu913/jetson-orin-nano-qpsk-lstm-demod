function sim = simulate_qpsk_ovsr16(cfg)
%SIMULATE_QPSK_OVSR16 Generate a labeled complex-baseband QPSK capture.

if nargin == 0
    cfg = bb_default_config();
end

validateattributes(cfg.tx_ovsr, {'numeric'}, {'scalar', 'integer', 'positive'});
validateattributes(cfg.num_payload_symbols, {'numeric'}, {'scalar', 'integer', 'positive'});
rng(cfg.seed, "twister");

sps = cfg.tx_ovsr;
numGuard = cfg.num_guard_symbols;
numPayload = cfg.num_payload_symbols;
numAll = numPayload + 2 * numGuard;

symbolIdsAll = randi([0 3], numAll, 1);
symbolsAll = exp(1j * (pi/4 + (pi/2) * symbolIdsAll));
payloadRange = numGuard + (1:numPayload);

hTx = rcosdesign(cfg.rolloff, cfg.srrc_span_symbols, sps, "sqrt").';
hTx = hTx / norm(hTx);
txGroupDelay = (numel(hTx) - 1) / 2;

upsampled = zeros((numAll - 1) * sps + 1, 1);
upsampled(1:sps:end) = symbolsAll;
txWaveform = conv(upsampled, hTx, "full");

hChannel = cfg.channel_taps(:);
hChannel = hChannel / norm(hChannel);
channelWaveform = conv(txWaveform, hChannel, "full");

epsilon = cfg.sfo_ppm * 1e-6;
toSamples = cfg.to_symbols * sps;
lastSourceIndex = numel(channelWaveform) - 1;
lastRxIndex = floor((lastSourceIndex + toSamples) / (1 + epsilon));
n = (0:lastRxIndex).';
sourceIndex = n * (1 + epsilon) - toSamples;

rxBase = interp1((0:lastSourceIndex).', channelWaveform, sourceIndex, ...
    "pchip", 0);

carrierPhase = cfg.cpo_rad + 2*pi*cfg.cfo_hz*n/cfg.Fs_adc;
rxNoiseless = rxBase .* exp(1j * carrierPhase);

noiseVariance = 10^(-cfg.EsN0_dB/10);
noise = sqrt(noiseVariance/2) * ...
    (randn(size(rxNoiseless)) + 1j*randn(size(rxNoiseless)));
rx = rxNoiseless + noise;

symbolCentersSource = (0:numAll-1).' * sps + txGroupDelay;
symbolCentersRaw = (symbolCentersSource + toSamples) / (1 + epsilon);
payloadCentersRaw = symbolCentersRaw(payloadRange);

edgeMargin = (cfg.srrc_span_symbols + 4) * sps;
activeStart = max(0, floor(payloadCentersRaw(1) - edgeMargin));
activeStop = min(numel(rx)-1, ceil(payloadCentersRaw(end) + edgeMargin));
activeIndices = (activeStart:activeStop).' + 1;

sim.cfg = cfg;
sim.symbol_ids_all = symbolIdsAll;
sim.symbols_all = symbolsAll;
sim.payload_symbol_ids = symbolIdsAll(payloadRange);
sim.payload_symbols = symbolsAll(payloadRange);
sim.payload_range = payloadRange(:);
sim.h_tx = hTx;
sim.h_channel = hChannel;
sim.tx_group_delay_samples = txGroupDelay;
sim.rx_group_delay_samples = txGroupDelay;
sim.raw_symbol_centers_zero_based = symbolCentersRaw;
sim.payload_centers_raw_zero_based = payloadCentersRaw;
sim.active_indices = activeIndices;
sim.rx_without_cfo_or_noise = rxBase;
sim.rx_noiseless = rxNoiseless;
sim.rx = rx;
sim.noise_variance = noiseVariance;
sim.impairments = struct( ...
    "cfo_hz", cfg.cfo_hz, ...
    "cfo_over_Rs", cfg.cfo_hz/cfg.Rs, ...
    "cpo_rad", cfg.cpo_rad, ...
    "to_symbols", cfg.to_symbols, ...
    "to_samples", toSamples, ...
    "sfo_ppm", cfg.sfo_ppm);
end
