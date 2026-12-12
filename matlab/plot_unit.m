function plot_unit(unitId, residualFile, thresholdFile)
%PLOT_UNIT Plot efficiency, smoothed residuals and CUSUM for one engine.
%   plot_unit('U01')
%   plot_unit('U01', residualFile, thresholdFile)
%
%   Uses the same files as residual_monitor. Run it from the matlab/ folder.

if nargin < 2, residualFile = fullfile('..', 'reports', 'evaluation', 'hourly_residuals.csv'); end
if nargin < 3, thresholdFile = fullfile('..', 'models', 'thresholds.json'); end

opts = detectImportOptions(residualFile);
opts = setvartype(opts, 'unit_id', 'string');
opts = setvartype(opts, 'timestamp', 'datetime');
opts = setvaropts(opts, 'timestamp', 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
T = readtable(residualFile, opts);
cfg = jsondecode(fileread(thresholdFile));

U = sortrows(T(T.unit_id == string(unitId), :), 'timestamp');
if isempty(U)
    error('No data for unit %s', unitId);
end

[s, a] = cusum_upper(U.nox_z, cfg.k, cfg.h);
noxSmooth = movmean(U.nox_z, 6, 'omitnan');   % 6-hour moving average
nh3Smooth = movmean(U.nh3_z, 6, 'omitnan');

figure('Name', sprintf('Unit %s', unitId), 'Color', 'w');

subplot(3, 1, 1);
plot(U.timestamp, U.efficiency, 'Color', [0.17 0.42 0.69]);
ylim([0 1]); grid on; ylabel('NOx conversion');
title(sprintf('Unit %s', unitId));

subplot(3, 1, 2);
plot(U.timestamp, noxSmooth, 'Color', [0.75 0.34 0.13]); hold on;
plot(U.timestamp, nh3Smooth, 'Color', [0.18 0.52 0.35]);
plot(U.timestamp([1 end]), [0 0], 'Color', [0.6 0.6 0.6]); hold off;
grid on; ylabel('residual (z), 6 h mean');
legend({'NOx out', 'NH3 slip'}, 'Location', 'northwest');

subplot(3, 1, 3);
plot(U.timestamp, s, 'Color', [0.33 0.24 0.6]); hold on;
plot(U.timestamp([1 end]), [cfg.h cfg.h], 'r--');
if any(a)
    t1 = U.timestamp(find(a, 1));
    yl = ylim;
    plot([t1 t1], yl, 'r-');
    title(sprintf('First alarm: %s', datestr(t1, 'dd mmm HH:MM')));
end
hold off; grid on; ylabel('CUSUM');
end
