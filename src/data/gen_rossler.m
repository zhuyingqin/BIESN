function [y_train, y_test] = gen_rossler(n_train, n_test, dt, seed, a, b, c)
% Generate Rossler attractor trajectory via ode45.
%   dx/dt = -y - z
%   dy/dt = x + a*y
%   dz/dt = b + z*(x - c)
%
% Default (a,b,c) = (0.2, 0.2, 5.7) -> classical chaotic regime.
% Returns (N x 3) matrices, per-dim standardised.

if nargin < 1, n_train = 10000; end
if nargin < 2, n_test  = 2000;  end
if nargin < 3, dt      = 0.1;   end   % Rossler is slower than Lorenz -> larger dt
if nargin < 4, seed    = 42;    end
if nargin < 5, a       = 0.2;   end
if nargin < 6, b       = 0.2;   end
if nargin < 7, c       = 5.7;   end

rng(seed);

n_warmup = 1000;
n_total  = n_warmup + n_train + n_test;
tspan    = 0 : dt : n_total*dt;

x0 = [1; 1; 1] + 0.01*randn(3,1);
f  = @(~, s) [-s(2) - s(3); s(1) + a*s(2); b + s(3)*(s(1) - c)];
opts = odeset('RelTol', 1e-9, 'AbsTol', 1e-9);
[~, X] = ode45(f, tspan, x0, opts);

X = X(n_warmup+1 : n_total+1, :);    % (N x 3)

mn = mean(X);  sd = std(X);
X  = (X - mn) ./ sd;

y_train = X(1 : n_train, :);
y_test  = X(n_train+1 : end, :);
end
