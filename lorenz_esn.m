function lorenz_esn()
% 点估计模型: 标准 ESN 学习 Lorenz 系统
% 储备池 + 岭回归读出, 多步自回归预测

rng(42);

%% 1. 生成 Lorenz 数据 (与概率版本完全一致)
dt = 0.02; T = 50; N = round(T/dt);
X = zeros(3, N); X(:,1) = [1;1;1];
s_ = 10; r_ = 28; b_ = 8/3;
for i = 1:N-1
    x = X(1,i); y = X(2,i); z = X(3,i);
    X(:,i+1) = X(:,i) + dt*[s_*(y-x); x*(r_-z)-y; x*y-b_*z];
end
mu_d = mean(X,2); sd_d = std(X,0,2);
Xn = (X - mu_d) ./ sd_d;

trainLen = round(0.7*N); washout = 200;
inSize = 3; outSize = 3;

%% 2. 构建储备池 (与概率版本相同配置, 保证对比公平)
resSize = 500; leak = 0.3; specRad = 0.9; inScale = 1.0;
Win = (rand(resSize, inSize)-0.5)*2*inScale;
W = rand(resSize) - 0.5;
W = W .* (rand(resSize) < 0.1);
W = W * (specRad / max(abs(eig(W))));

%% 3. 收集状态
States = zeros(resSize, trainLen);
x_res = zeros(resSize, 1);
for t = 1:trainLen
    x_res = (1-leak)*x_res + leak*tanh(Win*Xn(:,t) + W*x_res);
    States(:,t) = x_res;
end

%% 4. 岭回归训练 (仅点估计, 无不确定性)
Sin = [States(:, washout:trainLen-1); ones(1, trainLen-washout)];
Ytar = Xn(:, washout+1:trainLen);
lambda = 1e-4;
Wout = (Ytar*Sin') / (Sin*Sin' + lambda*eye(size(Sin,1)));

%% 5. 自回归多步预测
testLen = min(150, N - trainLen);
Y_pred = zeros(outSize, testLen);
u = Xn(:,trainLen);
xr = States(:,end);
for t = 1:testLen
    xr = (1-leak)*xr + leak*tanh(Win*u + W*xr);
    sv = [xr; 1];
    y = Wout * sv;
    Y_pred(:,t) = y;
    u = y;
end

Y_pred_dn = Y_pred .* sd_d + mu_d;
Ytrue = X(:, trainLen+1 : trainLen+testLen);
rmse = sqrt(mean((Y_pred_dn(:) - Ytrue(:)).^2));
fprintf('[标准ESN] 多步预测 RMSE = %.4f\n', rmse);

%% 6. 绘图
figure('Position',[100 100 1000 720],'Color','w');
t_axis = (1:testLen)*dt;
names = {'x','y','z'};
for d = 1:3
    subplot(3,1,d); hold on;
    plot(t_axis, Ytrue(d,:), 'k-', 'LineWidth',1.3);
    plot(t_axis, Y_pred_dn(d,:), 'b--', 'LineWidth',1.2);
    ylabel(names{d}); grid on; box on;
    if d==1
        title(sprintf('点估计模型 (标准 ESN): Lorenz 多步预测 (RMSE=%.3f)', rmse));
        legend('真实','预测','Location','best');
    end
    if d==3, xlabel('时间 t'); end
end
print(gcf, 'esn_result.png', '-dpng', '-r150');
fprintf('[标准ESN] 结果图已保存: esn_result.png\n');
end
