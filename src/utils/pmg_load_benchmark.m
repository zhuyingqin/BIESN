function [cfg, Xn] = pmg_load_benchmark(name, cfg_base)
% 加载 PMG-ESN 基准数据，并返回与主实验一致的配置。
%
% 输出:
%   cfg : 已填充 trainLen/testLen/K/H_max 的配置结构体
%   Xn  : 拼接后的归一化序列，形状为 N x d

cfg = cfg_base;

data_seed = 42;
if isfield(cfg_base, 'data_seed')
    data_seed = cfg_base.data_seed;
end

switch lower(name)
    case 'lorenz96'
        [ytr, yte] = gen_lorenz96(10000, 2000, 0.02, data_seed, 10, 8);
        cfg.K = pmg_default_if_missing(cfg, 'K', 128);
        cfg.H_max = pmg_default_if_missing(cfg, 'H_max', 200);
        cfg.testLen = pmg_default_if_missing(cfg, 'testLen', 200);

    case 'mackey_glass'
        [ytr, yte] = gen_mackey_glass(10000, 3000, 17, data_seed);
        full_emb = pmg_embed1d([ytr; yte], 3, 6);
        ytr = full_emb(1:10000, :);
        yte = full_emb(10001:end, :);
        cfg.K = pmg_default_if_missing(cfg, 'K', 64);
        cfg.H_max = pmg_default_if_missing(cfg, 'H_max', 1500);
        cfg.testLen = pmg_default_if_missing(cfg, 'testLen', 1500);

    case 'rossler'
        [ytr, yte] = gen_rossler(10000, 2000, 0.1, data_seed);
        cfg.K = pmg_default_if_missing(cfg, 'K', 64);
        cfg.H_max = pmg_default_if_missing(cfg, 'H_max', 250);
        cfg.testLen = pmg_default_if_missing(cfg, 'testLen', 250);

    case 'ks'
        [ytr, yte] = gen_ks(10000, 2000, 0.25, data_seed, 22, 64);
        cfg.K = pmg_default_if_missing(cfg, 'K', 256);
        cfg.H_max = pmg_default_if_missing(cfg, 'H_max', 200);
        cfg.testLen = pmg_default_if_missing(cfg, 'testLen', 200);
        cfg.resSize = pmg_default_if_missing(cfg, 'resSize', 1000);
        cfg.ridge = pmg_default_if_missing(cfg, 'ridge', 1e-4);

    case 'henon'
        [ytr, yte] = gen_henon(10000, 2000, data_seed);
        cfg.K = pmg_default_if_missing(cfg, 'K', 128);
        cfg.H_max = pmg_default_if_missing(cfg, 'H_max', 200);
        cfg.testLen = pmg_default_if_missing(cfg, 'testLen', 200);

    otherwise
        error('Unknown dataset: %s', name);
end

cfg.resSize = pmg_default_if_missing(cfg, 'resSize', 500);
cfg.leak = pmg_default_if_missing(cfg, 'leak', 0.3);
cfg.specRad = pmg_default_if_missing(cfg, 'specRad', 0.9);
cfg.inScale = pmg_default_if_missing(cfg, 'inScale', 1.0);
cfg.ridge = pmg_default_if_missing(cfg, 'ridge', 1e-4);
cfg.washout = pmg_default_if_missing(cfg, 'washout', 200);
cfg.alpha_lap = pmg_default_if_missing(cfg, 'alpha_lap', 1.0);
cfg.sigma_lik = pmg_default_if_missing(cfg, 'sigma_lik', 1.0);
cfg.beta_mix = pmg_default_if_missing(cfg, 'beta_mix', 0.5);
cfg.beta_max = pmg_default_if_missing(cfg, 'beta_max', cfg.beta_mix);
cfg.beta_mode = pmg_default_if_missing(cfg, 'beta_mode', 'static');
cfg.seed = pmg_default_if_missing(cfg, 'seed', 42);
cfg.trainLen = size(ytr, 1);
Xn = [ytr; yte];
end

function value = pmg_default_if_missing(cfg, field_name, default_value)
% 仅当调用者没有显式覆盖时使用主实验默认值。
if isfield(cfg, field_name) && ~isempty(cfg.(field_name))
    value = cfg.(field_name);
else
    value = default_value;
end
end

function Xe = pmg_embed1d(x, m, tau)
% 延迟嵌入，保持 Mackey-Glass 的 train/test 边界连续。
N = length(x) - (m - 1) * tau;
Xe = zeros(N, m);
for i = 1:m
    Xe(:, i) = x((i - 1) * tau + (1:N));
end
end
