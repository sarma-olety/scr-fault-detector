function [s, alarm] = cusum_upper(z, k, h)
%CUSUM_UPPER One-sided upper CUSUM with reset after each alarm.
%   [s, alarm] = cusum_upper(z, k, h)
%   z : vector of residual z-scores (NaN values are skipped)
%   k : drift allowance (shifts smaller than k are ignored)
%   h : decision limit
%   s : CUSUM statistic, same size as z
%   alarm : logical vector, true where the statistic crossed h
%
%   S_t = max(0, S_{t-1} + z_t - k); alarm when S_t > h, then S resets to 0.
%   Same algorithm as monitor.cusum in the Python code.

s = zeros(size(z));
alarm = false(size(z));
acc = 0;
for i = 1:numel(z)
    if isnan(z(i))
        s(i) = acc;
        continue
    end
    acc = max(0, acc + z(i) - k);
    s(i) = acc;
    if acc > h
        alarm(i) = true;
        acc = 0;
    end
end
end
