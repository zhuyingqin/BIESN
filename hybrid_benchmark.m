function results = hybrid_benchmark(name, cfg)
% 通用混合模型基准实验: ESN (主预测) + 贝叶斯 BLR+RFF (辅助全局分布)
% 支持: mackey_glass, rossler, lorenz96, ks, henon
%
% 用法: results = hybrid_benchmark('rossler')
%       results = hybrid_benchmark('ks', struct('resSize',1000))
%       results = hybrid_benchmark('ks', struct('doPlot', false))

if nargin < 2, cfg = struct(); end
addpath(fullfile(fileparts(mfilename('fullpath')), 'src', 'data'));
addpath(fullfile(fileparts(mfilename('fullpath')), 'src', 'utils'));

%% 1. 数据集默认配置 + 加载
[cfg, Xn, dt, dim_label] = load_dataset(name, cfg);

[d, N] = size(Xn);
trainLen = cfg.trainLen;
washout  = def(cfg, 'washout', 200);
resSize  = def(cfg, 'resSize', 500);
leak     = def(cfg, 'leak', 0.08);
specRad  = def(cfg, 'specRad', 0.9);
inScale  = def(cfg, 'inScale', 0.9);
ridge_e  = def(cfg, 'ridge', 1e-4);
delay    = def(cfg, 'delay', 3);
D_rff    = def(cfg, 'D_rff', 300);
sigma_k  = def(cfg, 'sigma_k', 2.0);
alpha_p  = def(cfg, 'alpha_p', 3.0);
beta_n   = def(cfg, 'beta_n', 150.0);
tau      = def(cfg, 'tau', 2.0);
nSamp    = def(cfg, 'nSamp', 80);
testLen  = def(cfg, 'testLen', min(500, N - trainLen));
testLen  = min(testLen, N - trainLen);
doPlot   = def(cfg, 'doPlot', true);
plotLen  = min(testLen, def(cfg, 'plotLen', testLen));

fprintf('\n========== %s ==========\n', upper(name));
fprintf('维度=%d, 训练=%d, 测试=%d, dt=%.4f\n', d, trainLen, testLen, dt);

%% 2. 训练 ESN
rng(def(cfg, 'seed_esn', 4091));
Win   = (rand(resSize, d) - 0.5) * 2 * inScale;
W_res = rand(resSize) - 0.5;
W_res = W_res .* (rand(resSize) < 0.1);
W_res = W_res * (specRad / max(abs(eig(W_res))));

States = zeros(resSize, trainLen);
xr = zeros(resSize, 1);
for t = 1:trainLen
    xr = (1-leak)*xr + leak*tanh(Win*Xn(:,t) + W_res*xr);
    States(:,t) = xr;
end
Sin  = [States(:, washout:trainLen-1); ones(1, trainLen-washout)];
Ytar = Xn(:, washout+1:trainLen);
Wout = (Ytar*Sin') / (Sin*Sin' + ridge_e*eye(size(Sin,1)));
fprintf('  ESN 训练完成 (resSize=%d)\n', resSize);
%% 3. 训练贝叶斯 BLR+RFF
rng(def(cfg, 'seed_blr', 5011));
in_dim = d * (delay + 1);
Ntr_b  = trainLen - washout - delay;
Phi_raw = zeros(in_dim, Ntr_b);
Ytar_b  = zeros(d, Ntr_b);
for k = 1:Ntr_b
    t = washout + delay + k;
    Phi_raw(:,k) = reshape(Xn(:, t-1:-1:t-1-delay), [], 1);
    Ytar_b(:,k)  = Xn(:, t);
end

Omega  = randn(D_rff, in_dim) / sigma_k;
b_rff  = rand(D_rff, 1) * 2*pi;
rff_fn = @(Z) sqrt(2/D_rff) * cos(Omega*Z + b_rff);

Phi = [rff_fn(Phi_raw); ones(1, Ntr_b)];
Df  = D_rff + 1;
A   = alpha_p*eye(Df) + beta_n*(Phi*Phi');
S_N = A \ eye(Df);
M_N = zeros(d, Df);
for dd = 1:d
    M_N(dd,:) = (beta_n * S_N * Phi * Ytar_b(dd,:)')';
end
L_N = chol(S_N + 1e-9*eye(Df), 'lower');
fprintf('  BLR+RFF 训练完成 (D_rff=%d, in_dim=%d)\n', D_rff, in_dim);

%% 4. 融合多步预测
get_phi = @(past) [rff_fn(reshape(past(:, end:-1:1), [], 1)); 1];

% 4a. 纯 ESN 自回归基线
Y_esn_det = zeros(d, testLen);
u_ref  = Xn(:, trainLen);
xr_ref = States(:, end);
for t = 1:testLen
    xr_ref = (1-leak)*xr_ref + leak*tanh(Win*u_ref + W_res*xr_ref);
    Y_esn_det(:,t) = Wout * [xr_ref; 1];
    u_ref = Y_esn_det(:,t);
end
% 4b. 融合集合预测
Y_samp  = zeros(d, testLen, nSamp);
alpha_t = zeros(1, testLen);
rng(def(cfg, 'seed_samp', 6218));
for k = 1:nSamp
    W_k = zeros(d, Df);
    for dd = 1:d
        W_k(dd,:) = M_N(dd,:) + (L_N * randn(Df,1))';
    end
    u_fb = Xn(:, trainLen);
    xr_k = States(:, end);
    past = Xn(:, trainLen-delay:trainLen);
    for t = 1:testLen
        xr_k  = (1-leak)*xr_k + leak*tanh(Win*u_fb + W_res*xr_k);
        y_esn = Wout * [xr_k; 1];
        y_blr = W_k * get_phi(past);
        a_t   = exp(-t*dt/tau);
        y_fuse = a_t*y_esn + (1-a_t)*y_blr;
        Y_samp(:,t,k) = y_fuse;
        alpha_t(t) = a_t;
        u_fb = y_fuse;
        past = [past(:,2:end), y_fuse];
    end
end

% 4c. 后验均值主轨迹
Y_path_n = zeros(d, testLen);
u_path   = Xn(:, trainLen);
xr_path  = States(:, end);
past_p   = Xn(:, trainLen-delay:trainLen);
for t = 1:testLen
    xr_path = (1-leak)*xr_path + leak*tanh(Win*u_path + W_res*xr_path);
    y_esn   = Wout * [xr_path; 1];
    y_blr   = M_N * get_phi(past_p);
    a_t     = exp(-t*dt/tau);
    y_path  = a_t*y_esn + (1-a_t)*y_blr;
    Y_path_n(:,t) = y_path;
    u_path = y_path;
    past_p = [past_p(:,2:end), y_path];
end
%% 5. 指标计算
Y_mean = mean(Y_samp, 3);
Y_std  = std(Y_samp, 0, 3);
Ytrue  = Xn(:, trainLen+1 : trainLen+testLen);

rmse_hyb  = sqrt(mean((Y_mean(:) - Ytrue(:)).^2));
rmse_path = sqrt(mean((Y_path_n(:) - Ytrue(:)).^2));
rmse_esn  = sqrt(mean((Y_esn_det(:) - Ytrue(:)).^2));

err_esn_step = sqrt(mean((Y_esn_det - Ytrue).^2, 1));
err_hyb_step = sqrt(mean((Y_path_n - Ytrue).^2, 1));

vpt_thr = 0.5;
vpt_esn = find(err_esn_step > vpt_thr, 1) - 1;
vpt_hyb = find(err_hyb_step > vpt_thr, 1) - 1;
if isempty(vpt_esn), vpt_esn = testLen; end
if isempty(vpt_hyb), vpt_hyb = testLen; end

fprintf('  融合均值 RMSE=%.4f | 主轨迹 RMSE=%.4f | 纯ESN RMSE=%.4f\n', ...
        rmse_hyb, rmse_path, rmse_esn);
fprintf('  VPT(ESN)=%d步 | VPT(Hybrid)=%d步 | 提升=%.1f%%\n', ...
        vpt_esn, vpt_hyb, (vpt_hyb-vpt_esn)/max(vpt_esn,1)*100);

results = struct('name', name, 'dt', dt, 'd', d, ...
    'rmse_hyb', rmse_hyb, 'rmse_path', rmse_path, 'rmse_esn', rmse_esn, ...
    'vpt_esn', vpt_esn, 'vpt_hyb', vpt_hyb, ...
    'Y_mean', Y_mean, 'Y_std', Y_std, 'Y_path_n', Y_path_n, ...
    'Y_esn_det', Y_esn_det, 'Ytrue', Ytrue, 'Y_samp', Y_samp, ...
    'alpha_t', alpha_t, 'err_esn_step', err_esn_step, ...
    'err_hyb_step', err_hyb_step, 'testLen', testLen, ...
    'plotLen', plotLen, ...
    'dim_label', {dim_label});

%% 6. 绘图
if doPlot
    plot_hybrid_results(results, cfg);
end
end
%% ==================== 辅助函数 ====================

function [cfg, Xn, dt, dim_label] = load_dataset(name, cfg)
switch lower(name)
    case 'mackey_glass'
        [ytr, yte] = gen_mackey_glass(10000, 3000, 17, 42);
        full = [ytr; yte];
        m = 3; tau_e = 6;
        Ne = length(full) - (m-1)*tau_e;
        Xe = zeros(Ne, m);
        for i = 1:m, Xe(:,i) = full((i-1)*tau_e + (1:Ne)); end
        cfg.trainLen = min(10000, Ne) - 200;
        Xn = Xe'; dt = 1;
        dim_label = arrayfun(@(i) sprintf('x(t-%d\\tau)', (i-1)*tau_e), 1:m, 'Uni', false);
        cfg = set_defaults(cfg, 300, 0.1, 0.95, 0.5, 5, 200, 1.5, 3.0, 150, 550.0, 1500);
        cfg.plotLen = def(cfg, 'plotLen', 800);

    case 'rossler'
        [ytr, yte] = gen_rossler(10000, 2000, 0.1, 42);
        Xn = [ytr; yte]'; cfg.trainLen = 10000; dt = 0.1;
        dim_label = {'x','y','z'};
        cfg = set_defaults(cfg, 400, 0.1, 0.9, 0.8, 3, 250, 2.0, 3.0, 150, 1.0, 250);

    case 'lorenz96'
        [ytr, yte] = gen_lorenz96(10000, 2000, 0.02, 42, 10, 8);
        Xn = [ytr; yte]'; cfg.trainLen = 10000; dt = 0.02;
        dim_label = arrayfun(@(i) sprintf('x_%d',i), 1:10, 'Uni', false);
        cfg = set_defaults(cfg, 800, 0.1, 0.9, 0.7, 2, 400, 2.5, 2.0, 100, 0.75, 200);

    case 'ks'
        [ytr, yte] = gen_ks(10000, 2000, 0.25, 42, 22, 64);
        full = [ytr; yte];
        [coeff, score] = pca(full);
        pca_d = def(cfg, 'pca_dim', 8);
        Xn = score(:, 1:pca_d)'; cfg.trainLen = 10000; dt = 0.25;
        cfg.pca_coeff = coeff; cfg.pca_d = pca_d;
        dim_label = arrayfun(@(i) sprintf('PC%d',i), 1:pca_d, 'Uni', false);
        cfg = set_defaults(cfg, 1000, 0.1, 0.9, 0.5, 2, 500, 3.0, 2.0, 80, 32.0, 200);

    case 'henon'
        [ytr, yte] = gen_henon(10000, 2000, 42);
        Xn = [ytr; yte]'; cfg.trainLen = 10000; dt = 1;
        dim_label = {'x','y'};
        cfg = set_defaults(cfg, 200, 0.2, 0.9, 1.0, 4, 250, 1.0, 3.0, 200, 20.0, 200);

    otherwise
        error('未知数据集: %s', name);
end
end

function cfg = set_defaults(cfg, resSize, leak, specRad, inScale, ...
                            delay, D_rff, sigma_k, alpha_p, beta_n, tau, testLen)
cfg.resSize = def(cfg, 'resSize', resSize);
cfg.leak    = def(cfg, 'leak', leak);
cfg.specRad = def(cfg, 'specRad', specRad);
cfg.inScale = def(cfg, 'inScale', inScale);
cfg.delay   = def(cfg, 'delay', delay);
cfg.D_rff   = def(cfg, 'D_rff', D_rff);
cfg.sigma_k = def(cfg, 'sigma_k', sigma_k);
cfg.alpha_p = def(cfg, 'alpha_p', alpha_p);
cfg.beta_n  = def(cfg, 'beta_n', beta_n);
cfg.tau     = def(cfg, 'tau', tau);
cfg.testLen = def(cfg, 'testLen', testLen);
end

function v = def(s, f, d)
if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
function plot_hybrid_results(R, cfg)
d = R.d;  testLen = R.testLen;  dt = R.dt;
plotLen = min(testLen, def(cfg, 'plotLen', def(R, 'plotLen', testLen)));
idx = 1:plotLen;
t_axis = idx * dt;
nShow  = min(def(cfg, 'nShowSamples', 8), size(R.Y_samp, 3));
sample_idx = unique(round(linspace(1, size(R.Y_samp, 3), nShow)));
clrBand = [0.96 0.66 0.32];
clrSample = [0.55 0.55 0.55];
clrESN = [0.00 0.34 0.78];
clrPath = [0.74 0.22 0.04];
clrTrue = [0.05 0.05 0.05];

nPlot = min(d, def(cfg, 'nPlotDims', 3));
figH = 230 * (nPlot + 2);
figure('Position', [80 60 1180 figH], 'Color', 'w');
tl = tiledlayout(nPlot + 2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
displayNote = '';
if plotLen < testLen
    displayNote = sprintf(' | 显示前 %d/%d 步', plotLen, testLen);
end
title(tl, sprintf('%s | RMSE: 融合均值 %.3f，主轨迹 %.3f，纯 ESN %.3f | VPT: %d→%d 步%s', ...
    upper(R.name), R.rmse_hyb, R.rmse_path, R.rmse_esn, R.vpt_esn, R.vpt_hyb, displayNote), ...
    'FontWeight', 'bold', 'FontSize', 13);

for dd = 1:nPlot
    ax = nexttile(tl); hold(ax, 'on');
    up = R.Y_mean(dd,idx) + 2*R.Y_std(dd,idx);
    dn = R.Y_mean(dd,idx) - 2*R.Y_std(dd,idx);
    h_b = fill(ax, [t_axis fliplr(t_axis)], [up fliplr(dn)], clrBand, ...
               'FaceAlpha', 0.16, 'EdgeColor', 'none');
    h_s = gobjects(1, 1);
    for kk = 1:numel(sample_idx)
        k = sample_idx(kk);
        yk = R.Y_samp(dd,idx,k);
        if kk == 1
            h_s = plot(ax, t_axis, yk, '-', 'Color', [clrSample 0.20], 'LineWidth', 0.6);
        else
            plot(ax, t_axis, yk, '-', 'Color', [clrSample 0.20], 'LineWidth', 0.6, ...
                'HandleVisibility', 'off');
        end
    end
    h_e = plot(ax, t_axis, R.Y_esn_det(dd,idx), '--', 'Color', clrESN, 'LineWidth', 1.15);
    h_p = plot(ax, t_axis, R.Y_path_n(dd,idx), '-', 'Color', clrPath, 'LineWidth', 1.35);
    h_t = plot(ax, t_axis, R.Ytrue(dd,idx), '-', 'Color', clrTrue, 'LineWidth', 1.55);
    ylabel(ax, R.dim_label{dd});
    ylim(ax, robust_ylim([R.Ytrue(dd,idx), R.Y_path_n(dd,idx), R.Y_esn_det(dd,idx), up, dn]));
    style_axis(ax);
    if dd == 1
        legend(ax, [h_t h_p h_e h_b h_s], ...
               {'真实','融合主轨迹','纯 ESN','±2σ','样本轨迹'}, ...
               'Location', 'northeast', 'NumColumns', 3, 'Box', 'off');
    end
    if dd < nPlot
        ax.XTickLabel = [];
    end
end

axErr = nexttile(tl); hold(axErr, 'on');
plot(axErr, t_axis, max(R.err_esn_step(idx), 1e-5), '--', 'Color', clrESN, 'LineWidth', 1.2);
plot(axErr, t_axis, max(R.err_hyb_step(idx), 1e-5), '-', 'Color', clrPath, 'LineWidth', 1.35);
yline(axErr, 0.5, ':', 'VPT阈值', 'Color', [0.25 0.25 0.25], 'LineWidth', 0.9);
set(axErr, 'YScale', 'log');
ylabel(axErr, '逐步 RMSE');
legend(axErr, {'纯 ESN','融合主轨迹','VPT阈值'}, 'Location', 'northeast', 'Box', 'off');
style_axis(axErr);

axW = nexttile(tl); hold(axW, 'on');
plot(axW, t_axis, R.alpha_t(idx), '-', 'Color', clrPath, 'LineWidth', 1.6);
plot(axW, t_axis, 1 - R.alpha_t(idx), '--', 'Color', clrESN, 'LineWidth', 1.6);
ylabel(axW, '权重');
xlabel(axW, '时间');
ylim(axW, [0 1.05]);
legend(axW, {'\alpha(t): ESN', '1-\alpha(t): BLR'}, 'Location', 'east', 'Box', 'off');
style_axis(axW);

plotPrefix = def(cfg, 'plotPrefix', 'hybrid');
fname = sprintf('%s_%s.png', plotPrefix, lower(R.name));
exportgraphics(gcf, fname, 'Resolution', 200);
fprintf('  图已保存: %s\n', fname);
end

function lim = robust_ylim(values)
values = values(isfinite(values));
if isempty(values)
    lim = [-1 1];
    return;
end
lo = min(values);
hi = max(values);
if hi <= lo
    pad = max(1e-3, abs(hi) * 0.1 + 1e-3);
    lim = [lo - pad, hi + pad];
else
    pad = 0.08 * (hi - lo);
    lim = [lo - pad, hi + pad];
end
end

function style_axis(ax)
grid(ax, 'on');
box(ax, 'on');
set(ax, 'FontName', 'Microsoft YaHei', 'FontSize', 10, 'LineWidth', 0.8, ...
    'GridAlpha', 0.18, 'MinorGridAlpha', 0.10);
try
    ax.Toolbar.Visible = 'off';
catch
end
end
