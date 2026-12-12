function alarms = residual_monitor(residualFile, thresholdFile)
%RESIDUAL_MONITOR Recompute the CUSUM alarms in MATLAB and compare with Python.
%   alarms = residual_monitor()
%   alarms = residual_monitor(residualFile, thresholdFile)
%
%   residualFile  : hourly_residuals.csv written by  python src/pipeline.py analyse
%                   (default ../reports/evaluation/hourly_residuals.csv)
%   thresholdFile : thresholds.json written by  python src/pipeline.py train
%                   (default ../models/thresholds.json)
%
%   Returns a table with, for each engine, the first alarm found in MATLAB,
%   the first alarm Python found, and whether every hourly alarm flag agrees.
%   Run it from the matlab/ folder.

if nargin < 1, residualFile = fullfile('..', 'reports', 'evaluation', 'hourly_residuals.csv'); end
if nargin < 2, thresholdFile = fullfile('..', 'models', 'thresholds.json'); end

opts = detectImportOptions(residualFile);
opts = setvartype(opts, 'unit_id', 'string');
opts = setvartype(opts, 'alarm', 'string');
opts = setvartype(opts, 'timestamp', 'datetime');
opts = setvaropts(opts, 'timestamp', 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
T = readtable(residualFile, opts);
cfg = jsondecode(fileread(thresholdFile));
fprintf('CUSUM settings from Python: k = %.2f, h = %.2f\n', cfg.k, cfg.h);

units = unique(T.unit_id);
n = numel(units);
firstMatlab = NaT(n, 1);
firstPython = NaT(n, 1);
nAlarms = zeros(n, 1);
agree = false(n, 1);

for i = 1:n
    U = sortrows(T(T.unit_id == units(i), :), 'timestamp');
    [~, a] = cusum_upper(U.nox_z, cfg.k, cfg.h);
    py = strcmpi(U.alarm, "True");
    nAlarms(i) = sum(a);
    agree(i) = isequal(a(:), py(:));
    if any(a),  firstMatlab(i) = U.timestamp(find(a, 1));  end
    if any(py), firstPython(i) = U.timestamp(find(py, 1)); end
end

alarms = table(units, firstMatlab, firstPython, nAlarms, agree, ...
    'VariableNames', {'unit_id', 'first_alarm_matlab', 'first_alarm_python', 'n_alarm_hours', 'matches_python'});
disp(alarms)
fprintf('%d of %d engines match Python exactly.\n', sum(agree), n);
end
