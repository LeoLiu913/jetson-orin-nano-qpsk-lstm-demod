function generate_orin_formal_figures_matlab(dataDir, outDir)
%GENERATE_ORIN_FORMAL_FIGURES_MATLAB  MATLAB 版 Orin 正式實驗圖表
%
%   繪圖風格沿用 C_LSTMpred_QPSK_diff_fs_feature1.m 的 finish_ser_plot：
%   Times New Roman / FontSize 20 / semilogy / ylim([1e-5 1]) / grid on。
%   資料來源為 generate_orin_formal_figures.py 匯出的 data/*.csv，本腳本
%   只負責繪圖與匯出，不重新計算任何統計量。
%
%   用法：
%     generate_orin_formal_figures_matlab()
%     generate_orin_formal_figures_matlab(dataDir, outDir)

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    runId = 'orin_evidence_orin_nano_jp72_15w_run1';

    if nargin < 1 || isempty(dataDir)
        dataDir = fullfile(root, 'baseband_deployment', 'artifacts', ...
            'orin_formal_figures', runId, 'data');
    end
    if nargin < 2 || isempty(outDir)
        outDir = fullfile(root, 'baseband_deployment', 'artifacts', ...
            'orin_formal_figures_matlab', runId);
    end
    if ~exist(outDir, 'dir')
        mkdir(outDir);
    end

    figure_passband_parity(dataDir, outDir);
    figure_passband_ood(dataDir, outDir);
    figure_baseband_ser(dataDir, outDir);
    figure_fixed_latency(dataDir, outDir);
    figure_fixed_throughput(dataDir, outDir);
    figure_batch_throughput(dataDir, outDir);
    figure_power_thermal(dataDir, outDir);

    fprintf('MATLAB figures written to %s\n', outDir);
end

% ------------------------------------------------------------------------
% Figure 1A: Passband paper-equivalent parity
% ------------------------------------------------------------------------
function figure_passband_parity(dataDir, outDir)
    t = readtable(fullfile(dataDir, 'passband_paper_parity.csv'));
    fsList = [10000, 20000, 40000];
    common = ser_line();

    f = new_figure(16.5, 5.8);
    tl = tiledlayout(f, 1, numel(fsList), 'TileSpacing', 'compact', ...
        'Padding', 'compact');

    for k = 1:numel(fsList)
        s = sortrows(t(t.sample_rate_hz == fsList(k), :), 'snr_db');
        ax = nexttile(tl);
        semilogy(ax, s.snr_db, ser_floor(s.matlab_lstm_ser_common), '-ko', ...
            common{:}, 'DisplayName', 'MATLAB LSTM');
        hold(ax, 'on'); grid(ax, 'on');
        semilogy(ax, s.snr_db, ser_floor(s.orin_lstm_ser_common), '--^', ...
            common{:}, 'Color', palette('lstm'), 'DisplayName', 'Orin LSTM');
        style_ser_axes(ax, s.snr_db);
        title(ax, sprintf('Fs = %d kHz', fsList(k)/1000));
        text(ax, 0.52, 0.93, sprintf('decision mismatches = %d', ...
            sum(s.decision_mismatches)), 'Units', 'normalized', ...
            'FontName', 'Times New Roman', 'FontSize', 16, ...
            'BackgroundColor', 'w', 'EdgeColor', [0.6 0.6 0.6], ...
            'Margin', 3);
        if k == 1
            legend(ax, 'Location', 'southwest', 'Interpreter', 'none');
        end
    end

    label_tiles(tl, 'E_s / N_0 (dB)', 'Symbol Error Rate (SER)');
    title(tl, 'Passband Paper-Equivalent Parity: MATLAB vs Orin', ...
        'FontName', 'Times New Roman', 'FontSize', 22, 'FontWeight', 'bold');
    export_figure(f, outDir, 'fig01a_passband_paper_parity');
end

% ------------------------------------------------------------------------
% Figure 1B: Passband frozen-model OOD robustness (median + IQR)
% ------------------------------------------------------------------------
function figure_passband_ood(dataDir, outDir)
    t = readtable(fullfile(dataDir, 'passband_frozen_model_ood.csv'));
    fsList = [10000, 20000, 40000];

    f = new_figure(16.5, 5.8);
    tl = tiledlayout(f, 1, numel(fsList), 'TileSpacing', 'compact', ...
        'Padding', 'compact');

    for k = 1:numel(fsList)
        ax = nexttile(tl);
        hold(ax, 'on'); grid(ax, 'on');
        sub = t(t.sample_rate_hz == fsList(k), :);
        plot_method_family(ax, sub, 'median_ser', 'q25_ser', 'q75_ser', ...
            {'lstm'});
        style_ser_axes(ax, sub.snr_db);
        title(ax, sprintf('Fs = %d kHz', fsList(k)/1000));
        if k == 1
            legend(ax, 'Location', 'southwest', 'Interpreter', 'none');
        end
    end

    label_tiles(tl, 'E_s / N_0 (dB)', 'Symbol Error Rate (SER)');
    title(tl, ['Passband Frozen-Model OOD Robustness ' ...
        '(30 independent trials, median; shaded band = LSTM IQR)'], ...
        'FontName', 'Times New Roman', 'FontSize', 22, 'FontWeight', 'bold');
    export_figure(f, outDir, 'fig01b_passband_frozen_model_ood');
end

% ------------------------------------------------------------------------
% Figure 2: Baseband raw-I/Q SER (mean + 95% CI)
% ------------------------------------------------------------------------
function figure_baseband_ser(dataDir, outDir)
    t = readtable(fullfile(dataDir, 'baseband_ser.csv'));

    f = new_figure(10.5, 7.0);
    ax = axes(f); %#ok<LAXES>
    hold(ax, 'on'); grid(ax, 'on');
    plot_method_family(ax, t, 'mean_ser', 'ci95_low', 'ci95_high');
    style_ser_axes(ax, t.snr_db);
    xlabel(ax, 'E_s / N_0 (dB)');
    ylabel(ax, 'Symbol Error Rate (SER)');
    title(ax, ['Baseband Raw-I/Q SER on Orin' newline ...
        '(21 SNR \times 30 independent frames, mean with 95% CI)']);
    legend(ax, 'Location', 'southwest', 'Interpreter', 'none');
    export_figure(f, outDir, 'fig02_baseband_ser_native');
end

% ------------------------------------------------------------------------
% Figure 3: Fixed batch-1 latency (median bar, p95 whisker)
% ------------------------------------------------------------------------
function figure_fixed_latency(dataDir, outDir)
    t = readtable(fullfile(dataDir, 'fixed_benchmark.csv'));

    f = new_figure(14.0, 6.2);
    tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    axFirst = nexttile(tl);
    pb = t(strcmp(t.domain, 'real_passband'), :);
    grouped_bar_with_p95(axFirst, pb, {'passband_fs10k_h32', ...
        'passband_fs20k_h32', 'passband_fs40k_h32'}, ...
        {'Fs 10 kHz', 'Fs 20 kHz', 'Fs 40 kHz'}, 'median_ms', 'p95_ms');
    ylabel(axFirst, 'Latency (ms)');
    title(axFirst, 'Passband, 12 500-symbol sequence');

    ax = nexttile(tl);
    bb = t(strcmp(t.domain, 'complex_baseband_iq_features'), :);
    grouped_bar_with_p95(ax, bb, {'baseband_8sps_h32'}, {'8 sps'}, ...
        'median_ms', 'p95_ms');
    ylabel(ax, 'Latency (ms)');
    title(ax, 'Baseband, 510-symbol frame');

    shared_provider_legend(axFirst);
    title(tl, 'Fixed Batch-1 Inference Latency (median bar, p95 whisker)', ...
        'FontName', 'Times New Roman', 'FontSize', 22, 'FontWeight', 'bold');
    export_figure(f, outDir, 'fig03_fixed_batch1_latency');
end

% ------------------------------------------------------------------------
% Figure 4: Fixed batch-1 throughput vs real-time requirement
% ------------------------------------------------------------------------
function figure_fixed_throughput(dataDir, outDir)
    t = readtable(fullfile(dataDir, 'fixed_benchmark.csv'));

    f = new_figure(14.0, 6.2);
    tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    axFirst = nexttile(tl);
    pb = t(strcmp(t.domain, 'real_passband'), :);
    grouped_bar_with_p95(axFirst, pb, {'passband_fs10k_h32', ...
        'passband_fs20k_h32', 'passband_fs40k_h32'}, ...
        {'Fs 10 kHz', 'Fs 20 kHz', 'Fs 40 kHz'}, ...
        'symbols_per_second_median', '');
    set(axFirst, 'YScale', 'log');
    ylim(axFirst, [1e2 3e6]);
    yticks(axFirst, 10.^(2:6));
    add_realtime_line(axFirst, 500, '500 Baud (paper real-time)');
    ylabel(axFirst, 'Throughput (symbols/s)');
    title(axFirst, 'Passband: all providers clear the requirement');

    ax = nexttile(tl);
    bb = t(strcmp(t.domain, 'complex_baseband_iq_features'), :);
    grouped_bar_with_p95(ax, bb, {'baseband_8sps_h32'}, {'8 sps'}, ...
        'symbols_per_second_median', '');
    set(ax, 'YScale', 'log');
    ylim(ax, [1e4 6e6]);
    yticks(ax, 10.^(4:6));
    add_realtime_line(ax, 1.92e6, '1.92 Msym/s (SDR real-time)');
    ylabel(ax, 'Throughput (symbols/s)');
    title(ax, 'Baseband: single stream falls short');

    shared_provider_legend(axFirst);
    title(tl, 'Fixed Batch-1 Throughput vs Real-Time Requirement', ...
        'FontName', 'Times New Roman', 'FontSize', 22, 'FontWeight', 'bold');
    export_figure(f, outDir, 'fig04_fixed_batch1_throughput');
end

% ------------------------------------------------------------------------
% Figure 5: Dynamic-batch aggregate throughput
% ------------------------------------------------------------------------
function figure_batch_throughput(dataDir, outDir)
    t = readtable(fullfile(dataDir, 'baseband_acceleration.csv'));
    t = t(strcmpi(string(t.dynamic_batch), 'True'), :);

    providers = {'CPUExecutionProvider', 'CUDAExecutionProvider', ...
        'TensorrtExecutionProvider'};
    shortName = {'CPU', 'CUDA', 'TensorRT'};
    precisions = {'fp32', 'fp16'};
    styles = {'-', '--'};
    markers = {'o', '^', 's'};

    f = new_figure(11.0, 7.0);
    ax = axes(f); %#ok<LAXES>
    hold(ax, 'on'); grid(ax, 'on');

    for p = 1:numel(providers)
        for q = 1:numel(precisions)
            s = t(strcmp(t.provider, providers{p}) & ...
                strcmp(t.precision, precisions{q}), :);
            if isempty(s); continue; end
            s = sortrows(s, 'batch_size');
            plot(ax, s.batch_size, s.host_symbols_per_second / 1e6, ...
                [styles{q} markers{p}], 'LineWidth', 2.2, 'MarkerSize', 9, ...
                'Color', palette(shortName{p}), 'DisplayName', ...
                sprintf('%s %s', shortName{p}, upper(precisions{q})));
        end
    end

    add_realtime_line(ax, 1.92, '1.92 Msym/s (SDR real-time)', 'right');
    set(ax, 'XScale', 'log', 'FontName', 'Times New Roman', ...
        'FontSize', 20, 'LineWidth', 1.2);
    xticks(ax, [1 2 4 8 16]); xticklabels(ax, {'1', '2', '4', '8', '16'});
    xlim(ax, [0.9 18]);
    xlabel(ax, 'Dynamic batch size (sequences)');
    ylabel(ax, 'Aggregate host throughput (Msym/s)');
    title(ax, ['Dynamic-Batch Aggregate Throughput' newline ...
        '(multi-sequence aggregate, not a single live stream)']);
    legend(ax, 'Location', 'northwest', 'Interpreter', 'none');
    export_figure(f, outDir, 'fig05_baseband_batch_throughput');
end

% ------------------------------------------------------------------------
% Figure 6: Power and thermal timeline
% ------------------------------------------------------------------------
function figure_power_thermal(dataDir, outDir)
    t = readtable(fullfile(dataDir, 'tegrastats.csv'));

    f = new_figure(12.0, 6.5);
    ax = axes(f); %#ok<LAXES>
    grid(ax, 'on');

    yyaxis(ax, 'left');
    plot(ax, t.elapsed_minutes, t.vdd_in_w, '-', 'LineWidth', 1.2, ...
        'Color', [0.30 0.60 0.85], 'DisplayName', 'VDD\_IN instantaneous');
    hold(ax, 'on');
    plot(ax, t.elapsed_minutes, t.vdd_in_running_mean_w, '-', ...
        'LineWidth', 2.6, 'Color', [0.00 0.30 0.60], ...
        'DisplayName', 'VDD\_IN running mean');
    ylabel(ax, 'Board power VDD\_IN (W)');
    ylim(ax, [0 8]);
    set(ax, 'YColor', [0.00 0.30 0.60]);

    yyaxis(ax, 'right');
    plot(ax, t.elapsed_minutes, t.cpu_temp_c, '-', 'LineWidth', 2.0, ...
        'Color', [0.85 0.33 0.10], 'DisplayName', 'CPU temperature');
    hold(ax, 'on');
    plot(ax, t.elapsed_minutes, t.gpu_temp_c, '--', 'LineWidth', 2.0, ...
        'Color', [0.55 0.10 0.10], 'DisplayName', 'GPU / Tj temperature');
    ylabel(ax, 'Temperature (\circC)');
    ylim(ax, [20 90]);
    set(ax, 'YColor', [0.70 0.20 0.10]);

    set(ax, 'FontName', 'Times New Roman', 'FontSize', 20, 'LineWidth', 1.2);
    xlabel(ax, 'Elapsed time (minutes)');
    xlim(ax, [0 max(t.elapsed_minutes)]);
    title(ax, sprintf(['Orin Nano 15 W Power and Thermal Timeline' newline ...
        'mean %.3f W, peak %.3f W, CPU max %.2f \\circC, GPU max %.2f \\circC'], ...
        mean(t.vdd_in_w), max(t.vdd_in_w), max(t.cpu_temp_c), ...
        max(t.gpu_temp_c)));
    legend(ax, 'Location', 'southeast', 'Interpreter', 'tex');
    export_figure(f, outDir, 'fig06_power_thermal_timeline');
end

% ------------------------------------------------------------------------
% Shared helpers
% ------------------------------------------------------------------------
function plot_method_family(ax, tbl, centreVar, lowVar, highVar, bandMethods)
%PLOT_METHOD_FAMILY  以固定順序/樣式畫 LSTM 與三個 baseline，含區間陰影。
%   bandMethods 指定哪些 method 要畫區間陰影；四條全畫會互相重疊到看不清，
%   因此 OOD 圖只保留 LSTM 的 IQR。省略時預設全部都畫。
    methods = {'matched_filter', 'paper_rls_dfe', 'batch_mmse_dfe', 'lstm'};
    labels = {'Matched Filter', 'Paper RLS-DFE', 'Batch MMSE-DFE', ...
        'Causal LSTM (H32)'};
    specs = {'-o', '-s', '--s', '-^'};
    keys = {'mf', 'rls', 'mmse', 'lstm'};
    common = ser_line();

    if nargin < 6 || isempty(bandMethods)
        bandMethods = methods;
    end

    for m = 1:numel(methods)
        s = sortrows(tbl(strcmp(tbl.method, methods{m}), :), 'snr_db');
        if isempty(s); continue; end
        c = palette(keys{m});
        if any(strcmp(methods{m}, bandMethods))
            band = fill(ax, [s.snr_db; flipud(s.snr_db)], ...
                [ser_floor(s.(lowVar)); flipud(ser_floor(s.(highVar)))], c, ...
                'FaceAlpha', 0.15, 'EdgeColor', 'none');
            set(get(get(band, 'Annotation'), 'LegendInformation'), ...
                'IconDisplayStyle', 'off');
        end
        semilogy(ax, s.snr_db, ser_floor(s.(centreVar)), specs{m}, ...
            common{:}, 'Color', c, 'DisplayName', labels{m});
    end
end

function grouped_bar_with_p95(ax, tbl, models, groupLabels, valueVar, p95Var)
%GROUPED_BAR_WITH_P95  以 provider 為系列的分組長條圖，可選 p95 whisker。
    providers = {'CPUExecutionProvider', 'CUDAExecutionProvider', ...
        'TensorrtExecutionProvider'};
    shortName = {'CPU', 'CUDA', 'TensorRT'};

    vals = nan(numel(models), numel(providers));
    highs = nan(numel(models), numel(providers));
    for i = 1:numel(models)
        for p = 1:numel(providers)
            s = tbl(strcmp(tbl.model, models{i}) & ...
                strcmp(tbl.provider, providers{p}), :);
            if isempty(s); continue; end
            vals(i, p) = s.(valueVar)(1);
            if ~isempty(p95Var)
                highs(i, p) = s.(p95Var)(1);
            end
        end
    end

    % 單一 group 時 bar 會回傳一個 Bar 物件而非陣列，補一列 NaN 以維持
    % grouped 版面與逐 provider 上色，再把 x 軸裁回實際 group 數。
    nGroups = numel(models);
    if nGroups == 1
        vals = [vals; nan(1, numel(providers))];
        highs = [highs; nan(1, numel(providers))];
    end

    b = bar(ax, vals, 'grouped', 'BarWidth', 0.85);
    hold(ax, 'on'); grid(ax, 'on');
    for p = 1:numel(providers)
        b(p).FaceColor = palette(shortName{p});
        b(p).EdgeColor = [0.15 0.15 0.15];
        b(p).DisplayName = shortName{p};
    end

    if ~isempty(p95Var)
        for p = 1:numel(providers)
            e = errorbar(ax, b(p).XEndPoints, vals(:, p)', ...
                highs(:, p)' - vals(:, p)', 'k', 'LineStyle', 'none', ...
                'LineWidth', 1.6, 'CapSize', 10);
            set(get(get(e, 'Annotation'), 'LegendInformation'), ...
                'IconDisplayStyle', 'off');
        end
    end

    set(ax, 'FontName', 'Times New Roman', 'FontSize', 20, ...
        'LineWidth', 1.2, 'XTick', 1:nGroups, 'XTickLabel', groupLabels);
    xlim(ax, [0.4, nGroups + 0.6]);
end

function shared_provider_legend(ax)
%SHARED_PROVIDER_LEGEND  把 provider 圖例移到 tiledlayout 底部，避免壓到長條
%   或即時門檻標籤。
    lgd = legend(ax, 'Orientation', 'horizontal', 'Interpreter', 'none', ...
        'FontName', 'Times New Roman', 'FontSize', 19);
    lgd.Layout.Tile = 'south';
end

function add_realtime_line(ax, level, labelText, hAlign)
    if nargin < 4 || isempty(hAlign)
        hAlign = 'left';
    end
    yl = yline(ax, level, '--', labelText, 'LineWidth', 2.4, ...
        'Color', [0.65 0.00 0.10], 'FontName', 'Times New Roman', ...
        'FontSize', 15, 'LabelHorizontalAlignment', hAlign, ...
        'LabelVerticalAlignment', 'bottom');
    set(get(get(yl, 'Annotation'), 'LegendInformation'), ...
        'IconDisplayStyle', 'off');
end

function style_ser_axes(ax, snr)
    xlim(ax, [min(snr), max(snr)]);
    ylim(ax, [1e-5, 1]);
    yticks(ax, 10.^(-5:0));
    set(ax, 'YScale', 'log', 'FontName', 'Times New Roman', ...
        'FontSize', 20, 'LineWidth', 1.2);
end

function label_tiles(tl, xText, yText)
    xlabel(tl, xText, 'FontName', 'Times New Roman', 'FontSize', 20);
    ylabel(tl, yText, 'FontName', 'Times New Roman', 'FontSize', 20);
end

function y = ser_floor(x)
%SER_FLOOR  把 SER = 0 夾在 1e-5 座標下限，避免 log 軸掉點。
    y = max(x, 1e-5);
end

function c = ser_line()
    c = {'LineWidth', 2.2, 'MarkerSize', 9};
end

function c = palette(key)
    switch lower(key)
        case 'mf',       c = [0.00 0.00 0.00];
        case 'rls',      c = [0.85 0.33 0.10];
        case 'mmse',     c = [0.49 0.18 0.56];
        case 'lstm',     c = [0.00 0.45 0.74];
        case 'cpu',      c = [0.00 0.45 0.74];
        case 'cuda',     c = [0.47 0.67 0.19];
        case 'tensorrt', c = [0.85 0.33 0.10];
        otherwise,       c = [0.40 0.40 0.40];
    end
end

function f = new_figure(widthIn, heightIn)
    f = figure('Color', 'w', 'Visible', 'off', 'Units', 'inches', ...
        'Position', [0 0 widthIn heightIn], ...
        'PaperUnits', 'inches', 'PaperSize', [widthIn heightIn]);
end

function export_figure(f, outDir, name)
    exportgraphics(f, fullfile(outDir, [name '.png']), 'Resolution', 300);
    exportgraphics(f, fullfile(outDir, [name '.pdf']), 'ContentType', 'vector');
    close(f);
end
