function run_all_benchmarks()
% 批量运行 5 个基准数据集的混合模型实验，输出对比表格和汇总图
%
% 数据集:
%   1. Mackey-Glass  — 1D 延迟微分方程 (嵌入至 3D)
%   2. Rössler       — 3D 连续混沌吸引子
%   3. Lorenz-96     — 10D 高维混沌
%   4. KS            — 64D PDE (PCA 降至 8D)
%   5. Hénon         — 2D 离散映射

datasets = {'mackey_glass', 'rossler', 'lorenz96', 'ks', 'henon'};
labels   = {'Mackey-Glass', 'Rössler', 'Lorenz-96', 'KS (PCA-8)', 'Hénon'};
nDS = numel(datasets);

all_results = cell(1, nDS);
for i = 1:nDS
    fprintf('\n>>> 运行 %d/%d: %s\n', i, nDS, labels{i});
    all_results{i} = hybrid_benchmark(datasets{i});
end

%% 汇总表格
fprintf('\n\n');
fprintf('%-15s | %4s | %8s | %8s | %8s | %6s | %6s | %7s\n', ...
    '数据集','维度','ESN RMSE','Hyb RMSE','Path RMSE','VPT_E','VPT_H','VPT提升');
fprintf('%s\n', repmat('-', 1, 82));
for i = 1:nDS
    R = all_results{i};
    imp = (R.vpt_hyb - R.vpt_esn) / max(R.vpt_esn, 1) * 100;
    fprintf('%-15s | %4d | %8.4f | %8.4f | %8.4f | %6d | %6d | %6.1f%%\n', ...
        labels{i}, R.d, R.rmse_esn, R.rmse_hyb, R.rmse_path, ...
        R.vpt_esn, R.vpt_hyb, imp);
end

%% 汇总对比图: 逐步误差曲线
figure('Position', [50 50 1400 950], 'Color', 'w');
tl = tiledlayout(3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
clrE = [0.00 0.34 0.78]; clrH = [0.74 0.22 0.04];
rmse_ratio = zeros(1, nDS);
for i = 1:nDS
    R = all_results{i};
    plotLen = R.testLen;
    if isfield(R, 'plotLen')
        plotLen = min(R.testLen, R.plotLen);
    end
    idx = 1:plotLen;
    t_ax = idx * R.dt;
    ax = nexttile(tl); hold(ax, 'on');
    plot(ax, t_ax, max(R.err_esn_step(idx), 1e-5), '--', 'Color', clrE, 'LineWidth', 1.25);
    plot(ax, t_ax, max(R.err_hyb_step(idx), 1e-5), '-', 'Color', clrH, 'LineWidth', 1.35);
    yline(ax, 0.5, ':', 'Color', [0.25 0.25 0.25], 'LineWidth', 0.9);
    set(ax, 'YScale', 'log');
    ylabel(ax, '逐步 RMSE');
    grid(ax, 'on'); box(ax, 'on');
    set(ax, 'FontName', 'Microsoft YaHei', 'FontSize', 10, 'GridAlpha', 0.18);
    displayNote = '';
    if plotLen < R.testLen
        displayNote = sprintf(' | 显示%d/%d步', plotLen, R.testLen);
    end
    title(ax, sprintf('%s | RMSE %.3f/%.3f | VPT %d→%d%s', ...
        labels{i}, R.rmse_path, R.rmse_esn, R.vpt_esn, R.vpt_hyb, displayNote));
    if i == 1
        legend(ax, {'纯 ESN','混合主轨迹','VPT阈值'}, 'Location', 'southoutside', ...
            'Orientation', 'horizontal', 'Box', 'off');
    end
    if i >= nDS-1, xlabel(ax, '时间'); end
    try
        ax.Toolbar.Visible = 'off';
    catch
    end
    rmse_ratio(i) = R.rmse_path / R.rmse_esn;
end
ax = nexttile(tl); hold(ax, 'on');
cats = categorical(labels);
cats = reordercats(cats, labels);
barh(ax, cats, rmse_ratio, 'FaceColor', clrH, 'EdgeColor', 'none');
xline(ax, 1.0, '--', '纯 ESN', 'Color', [0.25 0.25 0.25], 'LineWidth', 0.9);
xlabel(ax, '主轨迹 RMSE / 纯 ESN RMSE');
title(ax, '整体误差比（越小越好）');
grid(ax, 'on'); box(ax, 'on');
set(ax, 'FontName', 'Microsoft YaHei', 'FontSize', 10, 'GridAlpha', 0.18);
try
    ax.Toolbar.Visible = 'off';
catch
end
title(tl, '混合模型 vs 纯 ESN：逐步误差与整体误差比', 'FontWeight', 'bold', 'FontSize', 13);
exportgraphics(gcf, 'hybrid_all_comparison.png', 'Resolution', 200);
fprintf('\n汇总图已保存: hybrid_all_comparison.png\n');

%% 保存结果
save('hybrid_benchmark_results.mat', 'all_results', 'datasets', 'labels');
fprintf('结果已保存: hybrid_benchmark_results.mat\n');
end
