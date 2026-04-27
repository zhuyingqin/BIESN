function [y_train, y_test] = gen_mackey_glass(n_train, n_test, tau, seed)
% Generate Mackey-Glass time series via Euler integration.
%   dx/dt = 0.2*x(t-tau)/(1+x(t-tau)^10) - 0.1*x(t)
%
% Defaults: tau=17, n_train=10000, n_test=2000
%
% Returns column vectors y_train and y_test (normalised to [0,1]).

if nargin < 1, n_train = 10000; end
if nargin < 2, n_test  = 2000;  end
if nargin < 3, tau     = 17;    end
if nargin < 4, seed    = 42;    end

rng(seed);

dt        = 1;
n_warmup  = 1000;
n_total   = n_warmup + n_train + n_test;

x = zeros(n_total + tau, 1);
x(1:tau) = 0.9 * ones(tau, 1);   % constant history

for t = tau+1 : n_total+tau
    x_tau = x(t - tau);
    x(t)  = x(t-1) + dt * (0.2 * x_tau / (1 + x_tau^10) - 0.1 * x(t-1));
end

data = x(tau + n_warmup + 1 : end);  % discard warmup

% normalise to [0,1]
mn = min(data);
mx = max(data);
data = (data - mn) / (mx - mn);

y_train = data(1 : n_train);
y_test  = data(n_train+1 : end);
end
