function cfg = bb_default_config()
%BB_DEFAULT_CONFIG Hardware-matched configuration for baseband milestone 1.

thisDir = fileparts(mfilename("fullpath"));
basebandDir = fileparts(thisDir);
projectRoot = fileparts(basebandDir);

cfg.version = "milestone1-v1";
cfg.seed = 20260716;

cfg.Fs_adc = 30.72e6;
cfg.tx_ovsr = 16;
cfg.Rs = cfg.Fs_adc / cfg.tx_ovsr;
cfg.model_sps = [4 8 16];

cfg.rolloff = 0.25;
cfg.srrc_span_symbols = 8;
cfg.num_payload_symbols = 8192;
cfg.num_guard_symbols = 64;

cfg.EsN0_dB = 16;
cfg.cfo_hz = 35e3;
cfg.cpo_rad = 0.45;
cfg.to_symbols = 0.37;
cfg.sfo_ppm = 7;

cfg.channel_taps = [ ...
    1.00, ...
    0, 0, 0, ...
    0.28 * exp(1j * 0.35), ...
    0, 0, 0, ...
    0.12 * exp(-1j * 0.55)];

cfg.cfo_estimator.max_abs_cfo_hz = 0.12 * cfg.Rs;
cfg.cfo_estimator.max_samples = 131072;
cfg.cfo_estimator.nfft_oversample = 8;
cfg.cfo_estimator.max_nfft = 2^22;
cfg.cfo_estimator.amplitude_floor_ratio = 0.08;

cfg.paths.project_root = string(projectRoot);
cfg.paths.capture_dir = fullfile(projectRoot, "matlab_dummy");
cfg.paths.hwh = fullfile(projectRoot, "Vivado_PYNQ", "kucpl_ps.hwh");
cfg.paths.notebook = fullfile(projectRoot, "Vivado_PYNQ", "zedboard_AD9361.ipynb");
cfg.paths.output_dir = fullfile(basebandDir, "artifacts", "milestone1");

assert(mod(cfg.Fs_adc, cfg.Rs) == 0, "Fs_adc/Rs must be an integer.");
assert(all(mod(cfg.tx_ovsr, cfg.model_sps) == 0), ...
    "Every model_sps value must divide tx_ovsr.");
end
