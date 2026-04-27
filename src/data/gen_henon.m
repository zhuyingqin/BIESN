function [y_train, y_test] = gen_henon(n_train, n_test, seed, a, b)
% Generate Henon map trajectory (discrete-time 2D chaos).
%   x_{t+1} = 1 - a*x_t^2 + y_t
%   y_{t+1} = b*x_t
%
% Defaults: a=1.4, b=0.3 -> classical chaotic regime.
% Returns (N x 2) matrices, per-dim standardised.

if nargin < 1, n_train = 10000; end
if nargin < 2, n_test  = 2000;  end
if nargin < 3, seed    = 42;    end
if nargin < 4, a       = 1.4;   end
if nargin < 5, b       = 0.3;   end

rng(seed);

n_warmup = 1000;
n_total  = n_warmup + n_train + n_test;

X = zeros(n_total, 2);
X(1, :) = [0.1, 0.1] + 1e-3*randn(1,2);
for t = 1:n_total-1
    X(t+1, 1) = 1 - a*X(t,1)^2 + X(t,2);
    X(t+1, 2) = b*X(t,1);
end

X = X(n_warmup+1 : end, :);      % (N x 2)

mn = mean(X);  sd = std(X);
X  = (X - mn) ./ sd;

y_train = X(1 : n_train, :);
y_test  = X(n_train+1 : end, :);
end
