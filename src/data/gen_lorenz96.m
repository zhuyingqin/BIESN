function [y_train, y_test] = gen_lorenz96(n_train, n_test, dt, seed, D, F)
% Generate Lorenz-96 trajectory via ode45 (high-dim chaotic system).
%   dx_i/dt = (x_{i+1} - x_{i-2}) * x_{i-1} - x_i + F    (cyclic)
%
% Default: D = 10 dims, F = 8 (chaotic regime).
% Returns (N x D) matrices, per-dim standardised.

if nargin < 1, n_train = 10000; end
if nargin < 2, n_test  = 2000;  end
if nargin < 3, dt      = 0.02;  end
if nargin < 4, seed    = 42;    end
if nargin < 5, D       = 10;    end
if nargin < 6, F       = 8;     end

rng(seed);

n_warmup = 1000;
n_total  = n_warmup + n_train + n_test;
tspan    = 0 : dt : n_total*dt;

x0 = F * ones(D, 1);
x0(1) = x0(1) + 1e-3 * randn;

f = @(~, x) l96_rhs(x, F);
opts = odeset('RelTol', 1e-8, 'AbsTol', 1e-8);
[~, X] = ode45(f, tspan, x0, opts);

X = X(n_warmup+1 : n_total+1, :);   % (N x D)

mn = mean(X);  sd = std(X);
X = (X - mn) ./ sd;

y_train = X(1:n_train, :);
y_test  = X(n_train+1:end, :);
end


function dx = l96_rhs(x, F)
    D = length(x);
    dx = zeros(D, 1);
    for i = 1:D
        ip1 = mod(i,     D) + 1;
        im1 = mod(i-2,   D) + 1;
        im2 = mod(i-3,   D) + 1;
        dx(i) = (x(ip1) - x(im2)) * x(im1) - x(i) + F;
    end
end
