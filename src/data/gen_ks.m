function [y_train, y_test] = gen_ks(n_train, n_test, dt, seed, L, Nx)
% Generate Kuramoto-Sivashinsky (KS) trajectory via ETDRK4 pseudo-spectral integrator.
%   u_t = -u*u_x - u_xx - u_xxxx,  x in [0, L], periodic BC
%
% Defaults: L=22 (chaotic), Nx=64 grid points, dt=0.25.
% Returns (N x Nx) matrices, per-dim standardised.
%
% Reference: Kassam & Trefethen (2005) ETDRK4 scheme.

if nargin < 1, n_train = 10000; end
if nargin < 2, n_test  = 2000;  end
if nargin < 3, dt      = 0.25;  end
if nargin < 4, seed    = 42;    end
if nargin < 5, L       = 22;    end
if nargin < 6, Nx      = 64;    end

rng(seed);

n_warmup = 1000;
n_total  = n_warmup + n_train + n_test;

% Spatial grid
x = L * (0:Nx-1)' / Nx;
u = cos(2*pi*x/L) .* (1 + sin(2*pi*x/L)) + 1e-3*randn(Nx,1);
v = fft(u);

% Wave numbers (2*pi/L scaling)
k = (2*pi/L) * [0:Nx/2-1, 0, -Nx/2+1:-1]';

% Linear operator L_hat = k^2 - k^4
Lhat = k.^2 - k.^4;
E    = exp(dt*Lhat);
E2   = exp(dt*Lhat/2);

% ETDRK4 coefficients via contour integral
M_c = 16;                       % # contour points
r   = exp(1i*pi*((1:M_c)-0.5)/M_c);   % roots of unity
LR  = dt*Lhat(:, ones(M_c,1)) + r(ones(Nx,1), :);
Q   = dt * real(mean( (exp(LR/2)-1)./LR ,                             2));
f1  = dt * real(mean( (-4-LR+exp(LR).*(4-3*LR+LR.^2))./LR.^3 ,         2));
f2  = dt * real(mean( (2+LR+exp(LR).*(-2+LR))./LR.^3 ,                 2));
f3  = dt * real(mean( (-4-3*LR-LR.^2+exp(LR).*(4-LR))./LR.^3 ,         2));

g   = -0.5i * k;
U   = zeros(n_total+1, Nx);
U(1,:) = u';
for t = 1:n_total
    Nv  = g .* fft(real(ifft(v)).^2);
    a_  = E2.*v + Q.*Nv;
    Na  = g .* fft(real(ifft(a_)).^2);
    bv  = E2.*v + Q.*Na;
    Nb  = g .* fft(real(ifft(bv)).^2);
    cv  = E2.*a_ + Q.*(2*Nb - Nv);
    Nc  = g .* fft(real(ifft(cv)).^2);
    v   = E.*v + Nv.*f1 + 2*(Na + Nb).*f2 + Nc.*f3;
    U(t+1,:) = real(ifft(v))';
end

X = U(n_warmup+1 : n_total+1, :);    % (N x Nx)

mn = mean(X);  sd = std(X) + 1e-8;
X  = (X - mn) ./ sd;

y_train = X(1 : n_train, :);
y_test  = X(n_train+1 : end, :);
end
