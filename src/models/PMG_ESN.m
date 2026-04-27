function out = PMG_ESN(Xn, trainLen, testLen, cfg)
% PMG-ESN core routine: train ESN + build transition matrix + closed-loop compare.
%
% Inputs:
%   Xn        : standardised trajectory, (d x N)
%   trainLen  : # training steps (training tail used for teacher forcing)
%   testLen   : # closed-loop test steps (must be <= cfg.H_max)
%   cfg       : struct with fields
%                 resSize, leak, specRad, inScale, ridge, washout
%                 K, H_max, alpha_lap, sigma_lik, beta_mix, seed
%                 posterior_variant, transition_mode, beta_mode
%
% Outputs: struct with fields
%   Y_esn, Y_pmg       : closed-loop predictions in normalised space (d x testLen)
%   Ytrue_n            : ground truth in normalised space (d x testLen)
%   err_esn_step, err_pmg_step : per-step RMSE in normalised space (1 x testLen)
%   rmse_esn, rmse_pmg         : total RMSE in normalised space
%   vpt_esn, vpt_pmg           : VPT with threshold 0.5 (steps)
%   long_err_esn, long_err_pmg : median err past vpt_esn
%   conf_t, ent_t, top1_p      : PMG posterior uncertainty series
%   rho_pmg, rho_esn           : Spearman(conf, per-step err)
%   cluster_count              : avg points per cluster (diagnostic)

rng(cfg.seed);
[d, ~] = size(Xn);

%% 1. ESN train
resSize = cfg.resSize; leak = cfg.leak; specRad = cfg.specRad;
inScale = cfg.inScale; ridge = cfg.ridge; washout = cfg.washout;

Win = (rand(resSize, d) - 0.5) * 2 * inScale;
W   = rand(resSize) - 0.5;
W   = W .* (rand(resSize) < 0.1);
W   = W * (specRad / max(abs(eig(W))));

States = zeros(resSize, trainLen);
xr = zeros(resSize, 1);
for t = 1:trainLen
    xr = (1-leak)*xr + leak*tanh(Win*Xn(:,t) + W*xr);
    States(:,t) = xr;
end
Sin  = [States(:, washout:trainLen-1); ones(1, trainLen-washout)];
Ytar = Xn(:, washout+1:trainLen);
Wout = (Ytar * Sin') / (Sin * Sin' + ridge * eye(size(Sin,1)));

%% 2. Attractor discretisation (K-means on normalised training tail)
K = cfg.K;
Xtrain = Xn(:, washout:trainLen)';                  % (n_clust x d)
opts = statset('Display','off','MaxIter',300);
[clust_train, C] = kmeans(Xtrain, K, ...
    'Replicates', 3, 'Options', opts);              % C: K x d
cluster_count = length(clust_train) / K;
assign_d2 = sum((Xtrain - C(clust_train, :)).^2, 2);
protect_dist_default = sqrt(median(assign_d2));

%% 3. Multi-step transition matrix M_h (Laplace smoothing)
H_max = cfg.H_max;
alpha_lap = cfg.alpha_lap;
M_all = zeros(K, K, H_max);
n_clust = length(clust_train);

transition_mode = 'direct';
if isfield(cfg, 'transition_mode')
    transition_mode = pmg_norm_token(cfg.transition_mode);
end

switch transition_mode
    case {'direct', 'direct_mh'}
        for h = 1:H_max
            src = clust_train(1 : n_clust - h);
            dst = clust_train(h+1 : n_clust);
            cnt = accumarray([src, dst], 1, [K, K]) + alpha_lap;
            M_all(:,:,h) = cnt ./ sum(cnt, 2);
        end

    case {'power_m1', 'm1_power'}
        src = clust_train(1 : n_clust - 1);
        dst = clust_train(2 : n_clust);
        cnt = accumarray([src, dst], 1, [K, K]) + alpha_lap;
        M_step = cnt ./ sum(cnt, 2);
        M_power = M_step;
        for h = 1:H_max
            M_all(:,:,h) = M_power;
            M_power = M_power * M_step;
        end

    otherwise
        error('Unknown transition_mode: %s', transition_mode);
end

%% 4. Closed-loop eval
if testLen > H_max, testLen = H_max; end

% -- 4a. vanilla ESN --
Y_esn = zeros(d, testLen);
u = Xn(:, trainLen);
xr_e = States(:, end);
for t = 1:testLen
    xr_e = (1-leak)*xr_e + leak*tanh(Win*u + W*xr_e);
    Y_esn(:, t) = Wout * [xr_e; 1];
    u = Y_esn(:, t);
end
Ytrue_eval = Xn(:, trainLen+1 : trainLen+testLen);
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'utils'));
vpt_esn_pre = compute_vpt(Y_esn', Ytrue_eval', 0.5);

% -- 4b. PMG-ESN --
sigma_lik = cfg.sigma_lik;
beta_max  = cfg.beta_mix;                 % "beta_mix" interpreted as upper bound
beta_mode = 'static';                     % default for backward compat
if isfield(cfg, 'beta_mode'), beta_mode = cfg.beta_mode; end
if isfield(cfg, 'beta_max'),  beta_max  = cfg.beta_max;  end
beta_mode = pmg_norm_token(beta_mode);

posterior_variant = 'full';
if isfield(cfg, 'posterior_variant')
    posterior_variant = pmg_norm_token(cfg.posterior_variant);
end
if isfield(cfg, 'variant')
    posterior_variant = pmg_norm_token(cfg.variant);
end

[~, c0] = min(sum((C - Xn(:, trainLen)').^2, 2));

Y_pmg  = zeros(d, testLen);
Y_hat_pmg = zeros(d, testLen);
ent_t  = zeros(1, testLen);
conf_t = zeros(1, testLen);
top1_p = zeros(1, testLen);
beta_t = zeros(1, testLen);
nearest_dist_t = zeros(1, testLen);
correction_norm_t = zeros(1, testLen);

shuffle_perm = randperm(K);

u = Xn(:, trainLen);
xr_p = States(:, end);
for t = 1:testLen
    xr_p = (1-leak)*xr_p + leak*tanh(Win*u + W*xr_p);
    y_hat = Wout * [xr_p; 1];
    Y_hat_pmg(:, t) = y_hat;

    d2 = sum((C - y_hat').^2, 2);
    q  = exp(-(d2 - min(d2)) / sigma_lik^2);
    q  = q / sum(q);

    p_direct = squeeze(M_all(c0, :, t))';
    switch posterior_variant
        case {'full', 'pmg_full'}
            r = q .* p_direct;
        case {'q_only', 'qonly'}
            r = q;
        case {'p_only', 'ponly'}
            r = p_direct;
        case {'uniform_prior', 'uniform'}
            r = ones(K, 1) / K;
        case {'shuffled_mh', 'shuffled'}
            r = q .* p_direct(shuffle_perm);
        otherwise
            error('Unknown posterior_variant: %s', posterior_variant);
    end
    r = r / max(sum(r), 1e-30);

    H_norm = -sum(r .* log(r + 1e-12)) / log(K);
    ent_t(t)  = H_norm;
    conf_t(t) = 1 - H_norm;
    top1_p(t) = max(r);
    nearest_dist_t(t) = sqrt(min(d2));

    % β 调度只改变介入强度，不改变后验本身，便于隔离短期保护效果。
    switch beta_mode
        case {'adaptive', 'entropy_linear'}
            b = beta_max * H_norm;
        case 'entropy_sigmoid'
            tau_H = 0.5;
            sig_s = 0.10;
            if isfield(cfg, 'entropy_threshold'), tau_H = cfg.entropy_threshold; end
            if isfield(cfg, 'entropy_scale'), sig_s = cfg.entropy_scale; end
            b = beta_max / (1 + exp(-(H_norm - tau_H) / max(sig_s, 1e-8)));
        case 'time_gated'
            gate_t = vpt_esn_pre;
            if isfield(cfg, 'time_gate')
                gate_t = pmg_resolve_time_gate(cfg.time_gate, vpt_esn_pre);
            end
            if t <= gate_t
                b = 0;
            else
                b = beta_max;
            end
        case 'confidence_protected'
            top_thr = 0.65;
            dist_thr = protect_dist_default;
            if isfield(cfg, 'protect_top1_threshold'), top_thr = cfg.protect_top1_threshold; end
            if isfield(cfg, 'protect_dist_threshold'), dist_thr = cfg.protect_dist_threshold; end
            b = beta_max;
            if top1_p(t) >= top_thr && nearest_dist_t(t) <= dist_thr
                b = 0;
            end
        otherwise
            b = beta_max;
    end
    beta_t(t) = b;

    y_post  = (r' * C)';
    y_final = (1 - b) * y_hat + b * y_post;
    correction_norm_t(t) = norm(y_final - y_hat);

    Y_pmg(:, t) = y_final;
    u = y_final;
end

%% 5. Metrics
Ytrue_n = Ytrue_eval;

rmse_esn = sqrt(mean((Y_esn(:) - Ytrue_n(:)).^2));
rmse_pmg = sqrt(mean((Y_pmg(:) - Ytrue_n(:)).^2));

err_esn_step = sqrt(mean((Y_esn - Ytrue_n).^2, 1));
err_pmg_step = sqrt(mean((Y_pmg - Ytrue_n).^2, 1));

vpt_esn = vpt_esn_pre;
vpt_pmg = compute_vpt(Y_pmg', Ytrue_n', 0.5);

long_idx = max(1, vpt_esn+1) : testLen;
long_err_esn = median(err_esn_step(long_idx));
long_err_pmg = median(err_pmg_step(long_idx));

rho_pmg = corr(conf_t', err_pmg_step', 'type', 'Spearman');
rho_esn = corr(conf_t', err_esn_step', 'type', 'Spearman');

out = struct( ...
    'Y_esn', Y_esn, 'Y_pmg', Y_pmg, 'Y_hat_pmg', Y_hat_pmg, 'Ytrue_n', Ytrue_n, ...
    'err_esn_step', err_esn_step, 'err_pmg_step', err_pmg_step, ...
    'rmse_esn', rmse_esn, 'rmse_pmg', rmse_pmg, ...
    'vpt_esn', vpt_esn, 'vpt_pmg', vpt_pmg, ...
    'long_err_esn', long_err_esn, 'long_err_pmg', long_err_pmg, ...
    'conf_t', conf_t, 'ent_t', ent_t, 'top1_p', top1_p, ...
    'nearest_dist_t', nearest_dist_t, 'correction_norm_t', correction_norm_t, ...
    'beta_t', beta_t, 'beta_mode', beta_mode, 'beta_max', beta_max, ...
    'posterior_variant', posterior_variant, 'transition_mode', transition_mode, ...
    'sigma_lik', sigma_lik, 'alpha_lap', alpha_lap, 'K', K, ...
    'rho_pmg', rho_pmg, 'rho_esn', rho_esn, ...
    'cluster_count', cluster_count);
end

function token = pmg_norm_token(value)
% 把配置名统一成小写下划线，兼容文档里的连字符写法。
token = char(string(value));
token = lower(strrep(strrep(token, '-', '_'), ' ', '_'));
end

function gate_t = pmg_resolve_time_gate(raw_gate, vpt_esn)
% 支持按 ESN VPT 定义短期保护窗口，也支持直接传入数值步数。
if isnumeric(raw_gate)
    gate_t = raw_gate;
    return;
end

gate_name = pmg_norm_token(raw_gate);
switch gate_name
    case {'half_vpt_esn', 'half_vpt'}
        gate_t = floor(0.5 * vpt_esn);
    case {'vpt_esn', 'vpt'}
        gate_t = vpt_esn;
    case {'none', 'zero'}
        gate_t = 0;
    otherwise
        parsed = str2double(gate_name);
        if isnan(parsed)
            error('Unknown time_gate: %s', gate_name);
        end
        gate_t = parsed;
end
end
