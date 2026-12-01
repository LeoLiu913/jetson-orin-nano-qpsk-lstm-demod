function plot_frame_position_study(outDir)
%PLOT_FRAME_POSITION_STUDY  SER 對 frame 內位置：LSTM 冷啟動效應
%
%   LSTM 的 h/c 在每個 frame 開頭重設，所以前幾十個符號是在「狀態尚未建立」
%   的情況下判決的。Matched Filter 沒有內部狀態，因此作為對照組：若 LSTM 有
%   位置相依而 MF 沒有，就能把冷啟動效應單獨分離出來。
%
%   資料：orin_professor_e2e/baseband/all_snr（21 SNR × 30 frames），由
%   baseband_deployment/artifacts/frame_position_study/ser_by_position.csv 提供。
%
%   繪圖風格沿用 C_LSTMpred_QPSK_diff_fs_feature1.m 的 finish_ser_plot。

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    csvPath = fullfile(root, 'baseband_deployment', 'artifacts', ...
        'frame_position_study', 'ser_by_position.csv');
    if nargin < 1 || isempty(outDir)
        outDir = fullfile(root, 'baseband_deployment', 'artifacts', ...
            'frame_position_study');
    end
    if ~exist(outDir, 'dir'); mkdir(outDir); end

    T = readtable(csvPath);
    evalStart = 126;      % 目前 SER 只統計 LSTM index 126 以後
    smoothLen = 32;

    f = new_figure(16.5, 5.9);
    tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

    % --- (a) 正規化對照：MF 無狀態應為平坦，LSTM 若有冷啟動則會爬升 -------
    highSnr = unique(T.snr_db(T.snr_db >= 8));
    pos = sortrows(T(T.snr_db == highSnr(1), :), 'position').position;
    accL = []; accM = [];
    for i = 1:numel(highSnr)
        s2 = sortrows(T(T.snr_db == highSnr(i), :), 'position');
        stL = mean(s2.lstm_ser(s2.position >= 200));
        stM = mean(s2.mf_ser(s2.position >= 200));
        if stL > 0; accL = [accL, s2.lstm_ser / stL]; end %#ok<AGROW>
        if stM > 0; accM = [accM, s2.mf_ser / stM]; end %#ok<AGROW>
    end
    ax = nexttile(tl);
    hold(ax, 'on'); grid(ax, 'on');
    plot(ax, pos, movmean(mean(accM, 2), smoothLen), '-', 'LineWidth', 2.2, ...
        'Color', [0 0 0], 'DisplayName', 'Matched Filter（無狀態，對照組）');
    plot(ax, pos, movmean(mean(accL, 2), smoothLen), '-', 'LineWidth', 2.6, ...
        'Color', [0.00 0.45 0.74], 'DisplayName', 'LSTM');
    hide_legend(yline(ax, 1, '--', 'LineWidth', 1.8, 'Color', [0.35 0.35 0.35]));
    hide_legend(xline(ax, evalStart, '-.', 'LineWidth', 2.0, ...
        'Color', [0.85 0.20 0.10]));
    xlim(ax, [0, 300]); ylim(ax, [0, 6]);
    style_axes(ax);
    xlabel(ax, 'Position within frame');
    ylabel(ax, 'SER / 各自的穩態 SER');
    title(ax, {'(a) 正規化對照（SNR \geq 8 dB 匯總）', ...
        'MF 平坦，LSTM 開頭爬升'}, 'FontSize', 17);
    legend(ax, 'Location', 'northeast', 'Interpreter', 'none');

    % --- (b) 10 dB 的實際 SER，看絕對量級 ----------------------------------
    ax = nexttile(tl);
    hold(ax, 'on'); grid(ax, 'on');
    sub = sortrows(T(T.snr_db == 10, :), 'position');
    steady = mean(sub.lstm_ser(sub.position >= 200));
    semilogy(ax, sub.position, ser_floor(movmean(sub.lstm_ser, smoothLen)), ...
        '-', 'LineWidth', 2.4, 'Color', [0.00 0.45 0.74], ...
        'DisplayName', 'LSTM @ 10 dB');
    hide_legend(yline(ax, steady, '--', 'LineWidth', 1.8, ...
        'Color', [0.35 0.35 0.35]));
    hide_legend(xline(ax, evalStart, '-.', 'LineWidth', 2.0, ...
        'Color', [0.85 0.20 0.10]));
    xlim(ax, [0, 509]); ylim(ax, [3e-3, 1e-1]); yticks(ax, [1e-2 1e-1]);
    style_axes(ax); set(ax, 'YScale', 'log');
    xlabel(ax, 'Position within frame');
    ylabel(ax, 'Symbol Error Rate (SER)');
    title(ax, {'(b) 絕對量級（10 dB）', ...
        sprintf('起點 %.3f，穩態 %.4f', mean(sub.lstm_ser(sub.position < 16)), ...
        steady)}, 'FontSize', 17);
    legend(ax, 'Location', 'northeast', 'Interpreter', 'none');

    % --- (c) 對回報數字的實際影響 ------------------------------------------
    ax = nexttile(tl);
    hold(ax, 'on'); grid(ax, 'on');
    snrs = unique(T.snr_db); ratio = zeros(size(snrs));
    for i = 1:numel(snrs)
        s3 = T(T.snr_db == snrs(i), :);
        rep = mean(s3.lstm_ser(s3.position >= evalStart));
        ratio(i) = mean(s3.lstm_ser) / max(rep, eps);
    end
    plot(ax, snrs, ratio, '-o', 'LineWidth', 2.4, 'MarkerSize', 8, ...
        'Color', [0.85 0.20 0.10], 'DisplayName', '全 frame / 目前回報');
    hide_legend(yline(ax, 1, '--', 'LineWidth', 1.8, 'Color', [0.35 0.35 0.35]));
    xlim(ax, [-5, 15]); ylim(ax, [0.95, 1.5]);
    style_axes(ax); set(ax, 'YScale', 'linear');
    xlabel(ax, 'E_s / N_0 (dB)');
    ylabel(ax, 'SER 比值');
    title(ax, {'(c) 若改為統計全 frame', '高 SNR 會惡化到 1.4 倍'}, 'FontSize', 17);
    legend(ax, 'Location', 'northwest', 'Interpreter', 'none');

    title(tl, ['LSTM Cold Start: h and c Are Reset at Every Frame' newline ...
        '(21 SNR x 30 frames, 32-symbol moving average)'], ...
        'FontName', 'Times New Roman', 'FontSize', 21, 'FontWeight', 'bold');

    exportgraphics(f, fullfile(outDir, 'fig09_frame_position_ser.png'), ...
        'Resolution', 300);
    exportgraphics(f, fullfile(outDir, 'fig09_frame_position_ser.pdf'), ...
        'ContentType', 'vector');
    close(f);
    write_summary(T, outDir, evalStart);
    fprintf('Frame-position study written to %s\n', outDir);
end

function style_axes(ax)
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 17, 'LineWidth', 1.2);
end

function write_summary(T, outDir, evalStart)
    snrs = unique(T.snr_db);
    fid = fopen(fullfile(outDir, 'cold_start_summary.csv'), 'w');
    fprintf(fid, 'snr_db,reported_ser,full_frame_ser,ratio,first32_ser,steady_ser\n');
    for i = 1:numel(snrs)
        sub = sortrows(T(T.snr_db == snrs(i), :), 'position');
        rep = mean(sub.lstm_ser(sub.position >= evalStart));
        full = mean(sub.lstm_ser);
        steady = mean(sub.lstm_ser(sub.position >= 200));
        first32 = mean(sub.lstm_ser(sub.position < 32));
        fprintf(fid, '%d,%.6f,%.6f,%.4f,%.6f,%.6f\n', snrs(i), rep, full, ...
            full / max(rep, eps), first32, steady);
    end
    fclose(fid);
end

function hide_legend(h)
    set(get(get(h, 'Annotation'), 'LegendInformation'), ...
        'IconDisplayStyle', 'off');
end

function y = ser_floor(x)
    y = max(x, 1e-4);
end

function f = new_figure(widthIn, heightIn)
    f = figure('Color', 'w', 'Visible', 'off', 'Units', 'inches', ...
        'Position', [0 0 widthIn heightIn], ...
        'PaperUnits', 'inches', 'PaperSize', [widthIn heightIn]);
end
