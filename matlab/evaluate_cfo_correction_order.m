function results = evaluate_cfo_correction_order(options)
%EVALUATE_CFO_CORRECTION_ORDER Measure the MF/CFO ordering sensitivity.
%   The live FPGA branch currently produces MF output.  This evaluation
%   prevents treating a post-MF NCO as equivalent to the model's trained
%   pre-MF coarse-CFO correction path.

if nargin < 1 || isempty(options)
    options = struct;
end

thisDir = fileparts(mfilename("fullpath"));
basebandDir = fileparts(thisDir);
defaultModelFile = fullfile(basebandDir, "artifacts", ...
    "baseband_lstm_v3_latency1_full", "baseband_lstm_8sps_agc.mat");
defaultOutputFile = fullfile(basebandDir, "artifacts", ...
    "baseband_lstm_v3_latency1_full", "cfo_order_ablation.mat");
defaultSummaryFile = fullfile(basebandDir, "artifacts", ...
    "baseband_lstm_v3_latency1_full", "CFO_ORDER_ABLATION.md");

options = set_default(options, "model_file", defaultModelFile);
options = set_default(options, "output_file", defaultOutputFile);
options = set_default(options, "summary_file", defaultSummaryFile);
options = set_default(options, "execution_environment", "auto");

artifact = load(options.model_file, "net", "cfg", "testSet");
cfg = artifact.cfg;
numFrames = numel(artifact.testSet.features);
preFrameSer = zeros(numFrames, 1);
postFrameSer = zeros(numFrames, 1);
cfoHz = zeros(numFrames, 1);
snrDb = zeros(numFrames, 1);

fprintf("Evaluating %d deterministic test frames with the trained baseband LSTM.\n", ...
    numFrames);
for frameIndex = 1:numFrames
    frameSeed = cfg.seed + 300000 + frameIndex;

    cfg.receiver.cfo_correction_order = "pre_matched_filter";
    pre = simulate_baseband_lstm_frame(cfg, frameSeed);
    cfg.receiver.cfo_correction_order = "post_matched_filter";
    post = simulate_baseband_lstm_frame(cfg, frameSeed);

    expectedFeatures = single(artifact.testSet.features{frameIndex});
    assert(max(abs(pre.features.' - expectedFeatures), [], "all") < 1e-5, ...
        "Regenerated pre-MF frame %d no longer matches the trained test set.", frameIndex);
    assert(isequal(pre.labels, post.labels), "Labels changed across CFO ordering.");

    preFrameSer(frameIndex) = predict_ser(artifact.net, pre.features.', pre.labels);
    postFrameSer(frameIndex) = predict_ser(artifact.net, post.features.', post.labels);
    cfoHz(frameIndex) = pre.metadata.cfo_hz;
    snrDb(frameIndex) = pre.metadata.EsN0_dB;

    if mod(frameIndex, 16) == 0 || frameIndex == numFrames
        fprintf("  frame %d/%d\n", frameIndex, numFrames);
    end
end

results.model_file = string(options.model_file);
results.pre_mf = summarize(preFrameSer);
results.post_mf = summarize(postFrameSer);
results.delta_ser = results.post_mf.ser - results.pre_mf.ser;
results.pre_frame_ser = preFrameSer;
results.post_frame_ser = postFrameSer;
results.cfo_hz = cfoHz;
results.snr_db = snrDb;
results.abs_cfo_ser_correlation = corr(abs(cfoHz), postFrameSer - preFrameSer);

save(options.output_file, "results", "-v7.3");
write_summary(options.summary_file, results);
fprintf("Pre-MF correction SER:  %.8f\n", results.pre_mf.ser);
fprintf("Post-MF correction SER: %.8f\n", results.post_mf.ser);
fprintf("Post - pre delta SER:   %+.8f\n", results.delta_ser);
end

function options = set_default(options, fieldName, value)
if ~isfield(options, fieldName) || isempty(options.(fieldName))
    options.(fieldName) = value;
end
end

function ser = predict_ser(net, features, labels)
scores = predict(net, features);
if isa(scores, "dlarray")
    scores = extractdata(scores);
end
scores = gather(scores);
if size(scores, 1) == 4 && size(scores, 2) == numel(labels)
    scores = scores.';
end
[~, predicted] = max(scores, [], 2);
truth = double(labels(:)) + 1;
ser = mean(predicted ~= truth);
end

function metrics = summarize(frameSer)
symbolCount = numel(frameSer) * 510;
errorCount = round(sum(frameSer) * 510);
metrics.ser = errorCount / symbolCount;
metrics.error_count = errorCount;
metrics.symbol_count = symbolCount;
metrics.frame_ser_median = median(frameSer);
metrics.frame_ser_p95 = prctile(frameSer, 95);
end

function write_summary(path, results)
fid = fopen(path, "w");
if fid < 0
    error("Could not write summary: %s", path);
end
cleanup = onCleanup(@() fclose(fid));

fprintf(fid, "# CFO Correction Order Ablation\n\n");
fprintf(fid, "The trained model expects coarse CFO correction before the SRRC matched filter.\n\n");
fprintf(fid, "| Input ordering | SER | Errors / Symbols | Median frame SER | P95 frame SER |\n");
fprintf(fid, "| --- | ---: | ---: | ---: | ---: |\n");
fprintf(fid, "| CFO correction before MF | %.8f | %d / %d | %.8f | %.8f |\n", ...
    results.pre_mf.ser, results.pre_mf.error_count, results.pre_mf.symbol_count, ...
    results.pre_mf.frame_ser_median, results.pre_mf.frame_ser_p95);
fprintf(fid, "| CFO correction after MF | %.8f | %d / %d | %.8f | %.8f |\n", ...
    results.post_mf.ser, results.post_mf.error_count, results.post_mf.symbol_count, ...
    results.post_mf.frame_ser_median, results.post_mf.frame_ser_p95);
fprintf(fid, "\n- Post-MF minus pre-MF SER: %+.8f\n", results.delta_ser);
fprintf(fid, "- Correlation of |CFO| with per-frame SER delta: %.8f\n", ...
    results.abs_cfo_ser_correlation);
end
