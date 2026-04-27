function [y_train, y_test] = gen_lorenz63(n_train, n_test, dt, seed)
% Generate Lorenz-63 trajectory via ode45.
%   dx/dt = sigma*(y-x),   sigma=10
%   dy/dt = x*(rho-z)-y,   rho=28
%   dz/dt = x*y - beta*z,  beta=8/3
%
% Returns matrices of size (N x 3), each column normalised to zero mean / unit std.

if nargin < 1, n_train = 10000; end
if nargin < 2, n_test  = 2000;  end
if nargin < 3, dt      = 0.02;  end
if nargin < 4, seed    = 42;    end

rng(seed);

sigma = 10; rho = 28; beta = 8/3;
f = @(~,s) [sigma*(s(2)-s(1)); s(1)*(rho-s(3))-s(2); s(1)*s(2)-beta*s(3)];

n_warmup = 1000;
n_total  = n_warmup + n_train + n_test;
tspan    = 0 : dt : n_total*dt;

x0 = [1; 0; 0] + 0.01 * randn(3,1);   % near origin
opts = odeset('RelTol',1e-9,'AbsTol',1e-9);
[~, X] = ode45(f, tspan, x0, opts);

X = X(n_warmup+1 : n_total+1, :);    % discard warmup, (N x 3)

% standardise each dimension
mn = mean(X);  sd = std(X);
X  = (X - mn) ./ sd;

y_train = X(1 : n_train, :);          % (n_train x 3)
y_test  = X(n_train+1 : end, :);      % (n_test  x 3)
end
