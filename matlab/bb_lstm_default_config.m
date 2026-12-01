function cfg = bb_lstm_default_config(profile)
%BB_LSTM_DEFAULT_CONFIG Deployment-matched settings for the baseband LSTM.

if nargin < 1
    profile = "standard";
end

thisDir = fileparts(mfilename("fullpath"));
basebandDir = fileparts(thisDir);

cfg.version = "baseband-lstm-v3-pre-mf-cfo-latency1";
cfg.seed = 20260716;

cfg.Fs_adc = 30.72e6;
cfg.tx_ovsr = 16;
cfg.Rs = cfg.Fs_adc / cfg.tx_ovsr;
cfg.model_sps = 8;
cfg.decimation = cfg.tx_ovsr / cfg.model_sps;

cfg.rolloff = 0.25;
cfg.srrc_span_symbols = 8;
cfg.num_guard_symbols = 32;

cfg.window.k = 1;
cfg.window.causal = true;
cfg.window.decision_latency_symbols = 1;
cfg.window.feature_mode = "iq_interleaved";

% The trained v3 model assumes coarse CFO correction before pulse shaping.
% Keeping this explicit lets us quantify non-equivalent hardware orderings.
cfg.receiver.cfo_correction_order = "pre_matched_filter";
cfg.receiver.matched_filter_group_delay_raw_samples = ...
    cfg.srrc_span_symbols * cfg.tx_ovsr / 2;
cfg.receiver.cfo_estimator_max_abs_hz = 60e3;

cfg.agc.update_rate = 1/256;
cfg.agc.power_floor = 1e-8;

cfg.impairments.EsN0_dB = -4:2:16;
cfg.impairments.to_symbols_range = [0.0 0.9];
cfg.impairments.sfo_ppm_range = [-20 20];
cfg.impairments.cfo_hz_range = [-50e3 50e3];
cfg.impairments.residual_cfo_hz_range = [-10 10];
cfg.impairments.cpo_rad_range = [0 0];
cfg.impairments.channel.num_paths = 3;
cfg.impairments.channel.delay_raw_samples_range = [2 10];
cfg.impairments.channel.gain = [0.34 0.17];

cfg.model.hidden_units = 32;
cfg.model.dropout = 0.10;

cfg.training.max_epochs = 60;
cfg.training.mini_batch_size = 8;
cfg.training.initial_learn_rate = 2e-3;
cfg.training.learn_rate_drop_factor = 0.5;
cfg.training.learn_rate_drop_period = 20;
cfg.training.l2_regularization = 1e-4;
cfg.training.gradient_threshold = 5;
cfg.training.validation_frequency = 20;
cfg.training.validation_patience = 15;
cfg.training.execution_environment = "gpu";

cfg.dataset.payload_symbols = 512;
cfg.dataset.num_train_frames = 384;
cfg.dataset.num_validation_frames = 64;
cfg.dataset.num_test_frames = 96;

cfg.paths.baseband_dir = string(basebandDir);
cfg.paths.output_dir = fullfile(basebandDir, "artifacts", "baseband_lstm_v3_latency1_full");

switch lower(string(profile))
    case "standard"
        % Keep the deployment-scale defaults above.
    case "smoke"
        cfg.dataset.payload_symbols = 128;
        cfg.dataset.num_train_frames = 8;
        cfg.dataset.num_validation_frames = 2;
        cfg.dataset.num_test_frames = 2;
        cfg.training.max_epochs = 1;
        cfg.training.mini_batch_size = 2;
        cfg.training.learn_rate_drop_period = 1;
        cfg.training.validation_frequency = 1;
        cfg.training.validation_patience = 1;
        cfg.paths.output_dir = fullfile(basebandDir, "artifacts", "baseband_lstm_smoke_v3");
    otherwise
        error("Unknown profile: %s", profile);
end

assert(cfg.decimation == round(cfg.decimation) && cfg.decimation > 0, ...
    "model_sps must divide tx_ovsr.");
assert(cfg.window.causal, "The deployment model is strictly causal.");
assert(cfg.window.k == 1, "Version v1 uses a three-symbol causal window.");
assert(cfg.receiver.matched_filter_group_delay_raw_samples == ...
    round(cfg.receiver.matched_filter_group_delay_raw_samples), ...
    "The deployed MF group delay must be an integer number of ADC samples.");
assert(numel(cfg.impairments.channel.gain) == ...
    cfg.impairments.channel.num_paths - 1, ...
    "One non-direct gain is required for each delayed channel path.");
end
