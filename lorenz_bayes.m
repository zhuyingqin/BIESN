function lorenz_bayes()
% 贝叶斯分布估计: BLR + RFF 学习 Lorenz 系统
%
% 方法:
%   特征: 延迟嵌入 + Random Fourier Features (RFF) 近似 RBF 核
%   推断: 贝叶斯线性回归 — 解析高斯后验 (无需迭代)
%   预测: 蒙特卡洛多步滚动，传播认知 + 偶然不确定性
%
%   先验   p(W)     = N(0, α^{-1} I)
%   似然   p(y|W,x) = N(W^T φ(x), β^{-1})
%   后验   p(W|D)   = N(m_N, S_N)
%     S_N = (αI + β Φ Φ^T)^{-1}
%     m_N = β S_N Φ y

rng(42);

%% 1. 生成 Lorenz 数据
dt = 0.02; T = 50; N = round(T/dt);
X = zeros(3, N); X(:,1) = [1;1;1];
s_ = 10; r_ = 28; b_ = 8/3;
for i = 1:N-1
    xc = X(1,i); yc = X(2,i); zc = X(3,i);
    X(:,i+1) = X(:,i) + dt * [s_*(yc-xc); xc*(r_-zc)-yc; xc*yc-b_*zc];
end
mu_d = mean(X,2); sd_d = std(X,0,2);
Xn = (X - mu_d) ./ sd_d;

trainLen = round(0.7*N);
washout  = 200;
delay    = 2;           % 延迟阶数: 使用 [t-1, t-2, ..., t-1-delay]
in_dim   = 3*(delay+1);

%% 2. 延迟嵌入特征矩阵 (最新时刻排在前)
Ntr = trainLen - washout - delay;
Phi_raw = zeros(in_dim, Ntr);
Ytar    = zeros(3, Ntr);
for k = 1:Ntr
    t = washout + delay + k;
    Phi_raw(:,k) = reshape(Xn(:, t-1:-1:t-1-delay), [], 1);
    Ytar(:,k)    = Xn(:, t);
end

%% 3. Random Fourier Features (近似 RBF 核)
D_rff   = 400;
sigma_k = 1.5;          % 核带宽
Omega   = randn(D_rff, in_dim) / sigma_k;
b_rff   = rand(D_rff, 1) * 2*pi;
rff_fn  = @(Z) sqrt(2/D_rff) * cos(Omega*Z + b_rff);   % D_rff × N

Phi = [rff_fn(Phi_raw); ones(1, Ntr)];   % (D_rff+1) × Ntr

%% 4. 贝叶斯线性回归 — 解析后验
alpha_p = 8.0;    % 权重先验精度 (越大后验越集中, 轨迹分叉越慢)
beta_n  = 100.0;  % 噪声精度
D = D_rff + 1;

A   = alpha_p*eye(D) + beta_n*(Phi*Phi');
S_N = inv(A);                       % 后验协方差 D × D
M_N = zeros(3, D);                  % 后验均值 (每行一个输出维)
for d = 1:3
    M_N(d,:) = (beta_n * S_N * Phi * Ytar(d,:)')';
end
fprintf('[贝叶斯] 后验推断完成 | 特征维度=%d  训练样本=%d\n', D, Ntr);

%% 5. 后验权重采样 + 确定性滚动预测
% 正确贝叶斯预测: 从 p(W|D)=N(m_N, S_N) 采样权重, 每个 W_k 做确定性滚动
% 混沌敏感性自然放大不同 W_k 间的轨迹差异 → 初期集中、后期扩展的分布
testLen = min(150, N - trainLen);   % ~3秒: 能清晰看到"初期紧→后期扩"的分布演化
nSamp   = 80;
Y_samp  = zeros(3, testLen, nSamp);

init_past = Xn(:, trainLen-delay : trainLen);
get_phi   = @(past) [rff_fn(reshape(past(:, end:-1:1), [], 1)); 1];

% Cholesky 分解后验协方差 (正定, 一定成功)
L_N = chol(S_N + 1e-9*eye(D), 'lower');   % D × D

for k = 1:nSamp
    % 为每个输出维独立采样权重向量
    W_k = zeros(3, D);
    for d = 1:3
        W_k(d,:) = M_N(d,:) + (L_N * randn(D,1))';
    end
    % 用采样的 W_k 做确定性自回归滚动
    past = init_past;
    for t = 1:testLen
        phi_t         = get_phi(past);    % D × 1
        y_t           = W_k * phi_t;     % 3 × 1, 纯确定性 (无额外噪声注入)
        Y_samp(:,t,k) = y_t;
        past          = [past(:,2:end), y_t];
    end
end

Y_mean = mean(Y_samp, 3) .* sd_d + mu_d;
Y_std  = std(Y_samp, 0, 3) .* sd_d;
Ytrue  = X(:, trainLen+1 : trainLen+testLen);

%% 6. 绘图 — 轨迹束 (Ensemble / Spaghetti Plot)
% 画 nShow 条半透明样本轨迹: 初期束紧 → 后期分叉, 直观展示混沌预测分布
figure('Position',[100 100 1000 720],'Color','w');
t_axis = (1:testLen)*dt;
names  = {'x','y','z'};
nShow  = min(40, nSamp);
clr    = [0.25 0.55 0.9];

for d = 1:3
    subplot(3,1,d); hold on;
    % 半透明样本轨迹
    for k = 1:nShow
        yk = Y_samp(d,:,k) * sd_d(d) + mu_d(d);
        plot(t_axis, yk, '-', 'Color', [clr, 0.18], 'LineWidth', 0.8);
    end
    % ±2σ 包络
    up = Y_mean(d,:) + 2*Y_std(d,:);
    dn = Y_mean(d,:) - 2*Y_std(d,:);
    fill([t_axis, fliplr(t_axis)], [up, fliplr(dn)], ...
         clr, 'FaceAlpha', 0.15, 'EdgeColor','none');
    % 真实轨迹
    plot(t_axis, Ytrue(d,:), 'k-', 'LineWidth', 1.5);
    ylabel(names{d}); grid on; box on;
    if d == 1
        title('贝叶斯分布估计 (BLR + RFF): Lorenz 集合预测轨迹束 (\pm2\sigma 包络)');
        legend('样本轨迹','\pm2\sigma 包络','真实','Location','best');
    end
    if d == 3, xlabel('时间 t'); end
end

print(gcf, 'bayes_result.png', '-dpng', '-r150');
fprintf('[贝叶斯] 结果图已保存: bayes_result.png\n');
end
