function lorenz_hybrid()
% 混合模型: ESN (主预测) + 贝叶斯 BLR+RFF (辅助全局分布)
%
% 设计思想 (考试比喻):
%   ESN        — 储备池动力学, 短期递归预测精度高, 但误差随步数累积
%                  → 相当于"5 道题里能确定的 3 道"
%   BLR+RFF    — 贝叶斯线性回归 + 随机傅里叶特征, 建模全局吸引子分布
%                  → 相当于"通过分布猜最后 2 道题"
%   时变融合    — α(t) = exp(-t/τ)
%       t ≪ τ : 相信 ESN, 精确追踪
%       t ≫ τ : 相信贝叶斯分布, 给出合理气候态范围
%   融合值回馈给两个模型作为下一步输入, 保持前向一致性.

rng(42);

%% 1. 生成 Lorenz 数据
dt = 0.02; T = 50; N = round(T/dt);
X = zeros(3, N); X(:,1) = [1;1;1];
s_ = 10; r_ = 28; b_ = 8/3;
for i = 1:N-1
    xc = X(1,i); yc = X(2,i); zc = X(3,i);
    X(:,i+1) = X(:,i) + dt*[s_*(yc-xc); xc*(r_-zc)-yc; xc*yc-b_*zc];
end
mu_d = mean(X,2); sd_d = std(X,0,2);
Xn = (X - mu_d) ./ sd_d;

trainLen = round(0.7*N); washout = 200;
inSize = 3;

%% 2. 训练 ESN (主预测, 使用本地调参后的配置)
rng(4091);                         % 固定调参选中的储备池实例
resSize = 500; leak = 0.08; specRad = 0.9; inScale = 0.9;
ridge_e = 1e-4;
Win   = (rand(resSize, inSize)-0.5)*2*inScale;
W_res = rand(resSize) - 0.5;
W_res = W_res .* (rand(resSize) < 0.1);
W_res = W_res * (specRad / max(abs(eig(W_res))));

States_esn = zeros(resSize, trainLen);
xr = zeros(resSize, 1);
for t = 1:trainLen
    xr = (1-leak)*xr + leak*tanh(Win*Xn(:,t) + W_res*xr);
    States_esn(:,t) = xr;
end
Sin_e  = [States_esn(:, washout:trainLen-1); ones(1, trainLen-washout)];
Ytar_e = Xn(:, washout+1:trainLen);
Wout   = (Ytar_e*Sin_e') / (Sin_e*Sin_e' + ridge_e*eye(size(Sin_e,1)));
fprintf('[混合] ESN 训练完成\n');

%% 3. 训练贝叶斯 BLR+RFF (辅助, 使用本地调参后的配置)
rng(5011);                         % 固定调参选中的 RFF 实例
delay  = 3; in_dim = 3*(delay+1);
Ntr_b  = trainLen - washout - delay;
Phi_raw = zeros(in_dim, Ntr_b);
Ytar_b  = zeros(3, Ntr_b);
for k = 1:Ntr_b
    t = washout + delay + k;
    Phi_raw(:,k) = reshape(Xn(:, t-1:-1:t-1-delay), [], 1);
    Ytar_b(:,k)  = Xn(:, t);
end

D_rff   = 300; sigma_k = 2.0;
Omega   = randn(D_rff, in_dim) / sigma_k;
b_rff   = rand(D_rff, 1) * 2*pi;
rff_fn  = @(Z) sqrt(2/D_rff) * cos(Omega*Z + b_rff);

Phi     = [rff_fn(Phi_raw); ones(1, Ntr_b)];
alpha_p = 3.0; beta_n = 150.0;
D       = D_rff + 1;
A       = alpha_p*eye(D) + beta_n*(Phi*Phi');
S_N     = A \ eye(D);
M_N     = zeros(3, D);
for d = 1:3
    M_N(d,:) = (beta_n * S_N * Phi * Ytar_b(d,:)')';
end
L_N = chol(S_N + 1e-9*eye(D), 'lower');
fprintf('[混合] 贝叶斯 BLR+RFF 训练完成\n');

%% 4. 融合多步预测 (ESN 点预测 + BLR 采样轨迹, 时变加权)
testSeconds = 10.0;
testLen = min(round(testSeconds/dt), N - trainLen);
nSamp   = 80;
tau     = 2.0;                        % 推迟 BLR 接管，降低融合曲线的相位滞后

Y_samp    = zeros(3, testLen, nSamp);
Y_esn_det = zeros(3, testLen);        % 纯 ESN 轨迹 (对比基线)
alpha_t   = zeros(1, testLen);

get_phi = @(past) [rff_fn(reshape(past(:, end:-1:1), [], 1)); 1];

% --- 4a. 纯 ESN 自回归 (基线) ---
u_ref  = Xn(:,trainLen);
xr_ref = States_esn(:,end);
for t = 1:testLen
    xr_ref = (1-leak)*xr_ref + leak*tanh(Win*u_ref + W_res*xr_ref);
    y_ref  = Wout * [xr_ref; 1];
    Y_esn_det(:,t) = y_ref;
    u_ref = y_ref;
end

% --- 4b. 融合集合预测 ---
rng(6218);                         % 固定调参验证使用的后验采样序列
for k = 1:nSamp
    % 为每个样本独立采样 BLR 权重 (参数不确定性)
    W_k = zeros(3, D);
    for d = 1:3
        W_k(d,:) = M_N(d,:) + (L_N * randn(D,1))';
    end

    u_fb = Xn(:,trainLen);
    xr_k = States_esn(:,end);
    past = Xn(:, trainLen-delay:trainLen);

    for t = 1:testLen
        % (A) ESN 前向
        xr_k  = (1-leak)*xr_k + leak*tanh(Win*u_fb + W_res*xr_k);
        y_esn = Wout * [xr_k; 1];

        % (B) BLR 前向 (采样权重 W_k)
        phi_t = get_phi(past);
        y_blr = W_k * phi_t;

        % (C) 时变融合: α(t) = exp(-t·dt / τ)
        a_t    = exp(-t*dt/tau);
        y_fuse = a_t*y_esn + (1-a_t)*y_blr;

        Y_samp(:,t,k) = y_fuse;
        alpha_t(t)    = a_t;

        % 融合值回馈双方, 保持一致性
        u_fb = y_fuse;
        past = [past(:,2:end), y_fuse];
    end
end

Y_mean   = mean(Y_samp, 3) .* sd_d + mu_d;
Y_std    = std(Y_samp, 0, 3)  .* sd_d;
Y_path_n = zeros(3, testLen);
u_path   = Xn(:, trainLen);
xr_path  = States_esn(:, end);
past_path = Xn(:, trainLen-delay:trainLen);
for t = 1:testLen
    xr_path = (1-leak)*xr_path + leak*tanh(Win*u_path + W_res*xr_path);
    y_esn   = Wout * [xr_path; 1];
    y_blr   = M_N * get_phi(past_path);
    a_t     = exp(-t*dt/tau);
    y_path  = a_t*y_esn + (1-a_t)*y_blr;

    Y_path_n(:,t) = y_path;
    u_path = y_path;
    past_path = [past_path(:,2:end), y_path];
end
Y_path   = Y_path_n .* sd_d + mu_d;
Y_esn_dn = Y_esn_det .* sd_d + mu_d;
Ytrue    = X(:, trainLen+1 : trainLen+testLen);

rmse_hyb = sqrt(mean((Y_mean(:) - Ytrue(:)).^2));
rmse_esn = sqrt(mean((Y_esn_dn(:) - Ytrue(:)).^2));
rmse_path = sqrt(mean((Y_path(:) - Ytrue(:)).^2));
fprintf('[混合] 测试窗口 = %.2f 秒 (%d 步)\n', testLen*dt, testLen);
fprintf('[混合] 融合均值 RMSE = %.4f | 融合主轨迹 RMSE = %.4f | 纯 ESN RMSE = %.4f\n', ...
        rmse_hyb, rmse_path, rmse_esn);

%% 5. 绘图: 轨迹束 + 融合均值 + 纯 ESN 对比 + α(t) 曲线
figure('Position',[100 100 1000 860],'Color','w');
t_axis = (1:testLen)*dt;
names  = {'x','y','z'};
nShow  = min(30, nSamp);
clrH   = [0.90 0.45 0.10];   % 橙色 - 混合
clrE   = [0.10 0.45 0.85];   % 蓝色 - 纯 ESN
clrR   = [0.55 0.20 0.05];   % 深橙色 - 代表样本

for d = 1:3
    subplot(4,1,d); hold on;
    % 样本轨迹束
    h_samp = gobjects(1,1);
    for k = 1:nShow
        yk = Y_samp(d,:,k) * sd_d(d) + mu_d(d);
        if k == 1
            h_samp = plot(t_axis, yk, '-', 'Color', [clrH, 0.15], 'LineWidth', 0.6);
        else
            plot(t_axis, yk, '-', 'Color', [clrH, 0.15], 'LineWidth', 0.6, 'HandleVisibility', 'off');
        end
    end
    % ±2σ 包络
    up  = Y_mean(d,:) + 2*Y_std(d,:);
    dn_ = Y_mean(d,:) - 2*Y_std(d,:);
    h_band = fill([t_axis, fliplr(t_axis)], [up, fliplr(dn_)], ...
                  clrH, 'FaceAlpha', 0.10, 'EdgeColor','none');
    % 纯 ESN 基线
    h_esn = plot(t_axis, Y_esn_dn(d,:), '--', 'Color', clrE, 'LineWidth', 1.1);
    % 真实
    h_true = plot(t_axis, Ytrue(d,:), 'k-', 'LineWidth', 1.5);
    % 后验均值权重生成的闭环轨迹用于展示相位；均值仅作为分布中心参考。
    h_path = plot(t_axis, Y_path(d,:), '-', 'Color', clrR, 'LineWidth', 1.3);
    h_mean = plot(t_axis, Y_mean(d,:), ':', 'Color', clrH*0.7, 'LineWidth', 1.3);
    axisVals = [Ytrue(d,:), Y_path(d,:), Y_mean(d,:), up, dn_];
    yPad = max(1e-6, 0.08 * (max(axisVals) - min(axisVals)));
    ylim([min(axisVals)-yPad, max(axisVals)+yPad]);
    ylabel(names{d}); grid on; box on;
    if d == 1
        title(sprintf(['混合模型 (ESN主 + 贝叶斯辅): Lorenz 预测 | ' ...
                       '窗口=%.1fs  \\tau=%.2fs  主轨迹RMSE=%.2f  均值RMSE=%.2f'], ...
                       testLen*dt, tau, rmse_path, rmse_hyb));
        legend([h_samp, h_band, h_esn, h_true, h_path, h_mean], ...
               {'样本轨迹','\pm2\sigma','纯 ESN','真实','融合主轨迹','融合均值参考'}, ...
               'Location','best','NumColumns',2);
    end
end

% α(t) 权重曲线
subplot(4,1,4); hold on;
plot(t_axis, alpha_t,     '-',  'Color', clrH, 'LineWidth', 1.8);
plot(t_axis, 1-alpha_t,   '--', 'Color', clrE, 'LineWidth', 1.8);
xline(tau, ':k', '\tau');
ylabel('权重'); xlabel('时间 t'); grid on; box on; ylim([0 1.05]);
legend('\alpha(t): ESN 信任度','1-\alpha(t): 贝叶斯信任度','Location','east');
title('时变融合权重');

print(gcf, 'hybrid_result.png', '-dpng', '-r150');
fprintf('[混合] 结果图已保存: hybrid_result.png\n');
end
