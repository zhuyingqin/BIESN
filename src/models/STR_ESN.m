classdef STR_ESN
    % Support-Then-Rank ESN (STR-ESN)
    %
    % 单 ESN 主干 + Support Head (+ 可选 Rank Head)。
    % 流程：ESN rollout 得到 baseline suffix s0 → PCA 局部 proposal 采样 K 个候选
    %      → Support Head 筛选 → (可选) Rank Head 排序 → 取 top-1 首步闭环输出。
    %
    % 本类对应 IDEA_REPORT_v6 的 Idea 1 (STR-ESN)。最小 pilot 可先只用 Support
    % (A1 配置)，Rank Head 训练接口保留但 pilot 可关闭。

    properties
        esn                 % ESN baseline
        L_s                 % suffix length
        L_p                 % prefix length (number of past obs in prefix)
        d_y                 % observable dim
        K                   % number of proposals (including baseline s0)
        r                   % PCA rank for proposal directions
        sigma0              % proposal base scale
        gamma               % proposal scale growth per horizon step
        tau                 % support acceptance threshold

        % Proposal basis
        U_r                 % (d_y*L_s) x r PCA basis of real suffixes
        suffix_mean         % (1 x d_y*L_s) mean of real suffixes (for centering)

        % Support Head (MLP with [D_in -> h1 -> h2 -> 1], tanh act, sigmoid output)
        sup_W               % cell of weight mats
        sup_b               % cell of bias vecs
        sup_hidden          % hidden sizes, e.g. [128 128]

        % Rank Head (same architecture, linear output)
        rnk_W
        rnk_b
        rnk_hidden

        use_rank            % bool, enable rank head

        % Bookkeeping
        D_in                % input dim to heads: L_p*d_y + L_s*d_y
    end

    methods
        function obj = STR_ESN(esn, L_s, L_p, d_y, K, r, sigma0, gamma, tau)
            if nargin < 9, tau = 0.5; end
            if nargin < 8, gamma = 0.15; end
            if nargin < 7, sigma0 = 0.08; end
            if nargin < 6, r = 4; end
            if nargin < 5, K = 12; end

            obj.esn = esn;
            obj.L_s = L_s;
            obj.L_p = L_p;
            obj.d_y = d_y;
            obj.K = K;
            obj.r = r;
            obj.sigma0 = sigma0;
            obj.gamma = gamma;
            obj.tau = tau;

            obj.sup_hidden = [128 128];
            obj.rnk_hidden = [128 128];
            obj.use_rank = false;

            obj.D_in = (L_p + L_s) * d_y;
        end

        % ------------------------------------------------------------------
        % PCA proposal basis built from real training suffixes
        % ------------------------------------------------------------------
        function obj = fit_proposal_basis(obj, Y_train)
            % Y_train: (T x d_y). Collect overlapping suffix windows of length L_s.
            T = size(Y_train, 1);
            n_win = T - obj.L_s + 1;
            % Subsample for speed if very long
            max_win = min(n_win, 5000);
            idx = round(linspace(1, n_win, max_win));
            S = zeros(max_win, obj.L_s * obj.d_y);
            for k = 1:max_win
                w = Y_train(idx(k):idx(k)+obj.L_s-1, :);
                S(k, :) = w(:)';
            end
            obj.suffix_mean = mean(S, 1);
            Sc = S - obj.suffix_mean;
            [U, ~, ~] = svd(Sc, 'econ');
            % Right singular vectors of Sc = V; directions in feature space are V
            % We want top-r directions in the (L_s*d_y)-dim feature space, so use
            % the right singular vectors.
            [~, ~, V] = svd(Sc, 'econ');
            obj.U_r = V(:, 1:min(obj.r, size(V,2)));
        end

        % ------------------------------------------------------------------
        % Generate K proposal suffixes around baseline s0
        % s0: (L_s x d_y) -> candidates: (K x L_s x d_y) flattened into (K, L_s*d_y)
        % ------------------------------------------------------------------
        function C = sample_proposals(obj, s0_flat)
            % s0_flat: (1 x L_s*d_y)
            K = obj.K;
            C = zeros(K, obj.L_s * obj.d_y);
            C(1, :) = s0_flat;  % first candidate is baseline

            % horizon-dependent scale. NOTE: Flatten order is column-major, so
            % s_flat = [x_1..x_Ls, y_1..y_Ls, z_1..z_Ls]. scale_vec must follow
            % the same layout.
            sigma_h = obj.sigma0 * (1 + obj.gamma * (0:obj.L_s-1));  % (1 x L_s)
            scale_vec = repmat(sigma_h, 1, obj.d_y);                 % (1 x L_s*d_y)

            for k = 2:K
                z = randn(obj.r, 1);
                pert_pca = (obj.U_r * z)' .* scale_vec;   % (1 x L_s*d_y)
                eps_diag = 0.02 * randn(1, obj.L_s * obj.d_y) .* scale_vec;
                C(k, :) = s0_flat + pert_pca + eps_diag;
            end
        end

        function C = sample_proposals_seeded(obj, s0_flat, seed)
            % 用固定 seed 生成候选，避免候选集随机性污染方法比较。
            st = rng;
            rng(seed);
            C = obj.sample_proposals(s0_flat);
            rng(st);
        end

        % ------------------------------------------------------------------
        % Build prefix vector at time t (last L_p observations flattened)
        % Y_hist: (T x d_y) ending at time t
        % ------------------------------------------------------------------
        function p = build_prefix(obj, Y_hist)
            % Y_hist contains at least L_p past observations ending at current step
            T = size(Y_hist, 1);
            if T < obj.L_p
                % left-pad with zeros
                pad = zeros(obj.L_p - T, obj.d_y);
                W = [pad; Y_hist];
            else
                W = Y_hist(end-obj.L_p+1:end, :);
            end
            p = W(:)';  % (1 x L_p*d_y)
        end

        % ------------------------------------------------------------------
        % Support Head init / forward
        % ------------------------------------------------------------------
        function obj = init_support(obj, seed)
            if nargin < 2, seed = 42; end
            rng(seed);
            layers = [obj.D_in, obj.sup_hidden, 1];
            n_layers = length(layers) - 1;
            obj.sup_W = cell(n_layers, 1);
            obj.sup_b = cell(n_layers, 1);
            for i = 1:n_layers
                scale = sqrt(1 / layers(i));  % Xavier for tanh
                obj.sup_W{i} = randn(layers(i+1), layers(i)) * scale;
                obj.sup_b{i} = zeros(layers(i+1), 1);
            end
        end

        function a = support_forward(obj, X)
            % X: (D_in x N). Returns (1 x N) sigmoid probability.
            h = X;
            for i = 1:length(obj.sup_W)-1
                h = obj.sup_W{i} * h + obj.sup_b{i};
                h = tanh(h);
            end
            logit = obj.sup_W{end} * h + obj.sup_b{end};
            a = 1 ./ (1 + exp(-logit));
        end

        % ------------------------------------------------------------------
        % Train Support Head with BCE on (positive vs easy/medium negatives)
        % X_pos, X_neg: (D_in x N) matrices
        % ------------------------------------------------------------------
        function [obj, hist] = train_support(obj, X_pos, X_neg, n_epochs, lr, batch)
            if nargin < 6, batch = 128; end
            if nargin < 5, lr = 2e-3; end
            if nargin < 4, n_epochs = 30; end

            if isempty(obj.sup_W)
                obj = obj.init_support();
            end

            Npos = size(X_pos, 2);
            Nneg = size(X_neg, 2);

            % Adam state
            [mW, vW, mb, vb] = STR_ESN.init_adam_state(obj.sup_W, obj.sup_b);
            beta1 = 0.9; beta2 = 0.999; eps_a = 1e-8; step = 0;

            hist.loss = zeros(n_epochs, 1);
            n_batches = max(1, floor(min(Npos, Nneg) / (batch/2)));

            for ep = 1:n_epochs
                pos_idx = randperm(Npos);
                neg_idx = randperm(Nneg);
                epoch_loss = 0;
                for b = 1:n_batches
                    half = batch/2;
                    pi_ = pos_idx((b-1)*half+1 : min(b*half, Npos));
                    ni_ = neg_idx((b-1)*half+1 : min(b*half, Nneg));
                    Xb = [X_pos(:, pi_), X_neg(:, ni_)];
                    yb = [ones(1, numel(pi_)), zeros(1, numel(ni_))];

                    [loss, grads] = obj.support_loss_grad(Xb, yb);
                    step = step + 1;
                    for j = 1:length(obj.sup_W)
                        [obj.sup_W{j}, mW{j}, vW{j}] = STR_ESN.adam_update( ...
                            obj.sup_W{j}, grads.W{j}, mW{j}, vW{j}, lr, beta1, beta2, eps_a, step);
                        [obj.sup_b{j}, mb{j}, vb{j}] = STR_ESN.adam_update( ...
                            obj.sup_b{j}, grads.b{j}, mb{j}, vb{j}, lr, beta1, beta2, eps_a, step);
                    end
                    epoch_loss = epoch_loss + loss;
                end
                hist.loss(ep) = epoch_loss / n_batches;
                if mod(ep, 5) == 0 || ep == 1
                    fprintf('  [Support] epoch %d/%d  BCE=%.4f\n', ep, n_epochs, hist.loss(ep));
                end
            end
        end

        function [obj, hist] = train_support_soft(obj, X, y_soft, n_epochs, lr, batch)
            % Soft support：直接用 [0,1] 连续目标训练可行性分数。
            if nargin < 6, batch = 128; end
            if nargin < 5, lr = 2e-3; end
            if nargin < 4, n_epochs = 30; end

            if isempty(obj.sup_W)
                obj = obj.init_support();
            end

            N = size(X, 2);
            assert(numel(y_soft) == N, 'X / y_soft size mismatch');
            y_soft = reshape(y_soft, 1, []);

            [mW, vW, mb, vb] = STR_ESN.init_adam_state(obj.sup_W, obj.sup_b);
            beta1 = 0.9; beta2 = 0.999; eps_a = 1e-8; step = 0;

            hist.loss = zeros(n_epochs, 1);
            n_batches = max(1, ceil(N / batch));

            for ep = 1:n_epochs
                idx = randperm(N);
                epoch_loss = 0;
                for b = 1:n_batches
                    bi = idx((b-1)*batch+1 : min(b*batch, N));
                    Xb = X(:, bi);
                    yb = y_soft(bi);
                    [loss, grads] = obj.support_loss_grad(Xb, yb);
                    step = step + 1;
                    for j = 1:length(obj.sup_W)
                        [obj.sup_W{j}, mW{j}, vW{j}] = STR_ESN.adam_update( ...
                            obj.sup_W{j}, grads.W{j}, mW{j}, vW{j}, lr, beta1, beta2, eps_a, step);
                        [obj.sup_b{j}, mb{j}, vb{j}] = STR_ESN.adam_update( ...
                            obj.sup_b{j}, grads.b{j}, mb{j}, vb{j}, lr, beta1, beta2, eps_a, step);
                    end
                    epoch_loss = epoch_loss + loss;
                end
                hist.loss(ep) = epoch_loss / n_batches;
                if mod(ep, 5) == 0 || ep == 1
                    fprintf('  [SoftSupport] epoch %d/%d  BCE=%.4f\n', ep, n_epochs, hist.loss(ep));
                end
            end
        end

        function [loss, grads] = support_loss_grad(obj, X, y)
            % BCE loss with sigmoid. X: (D_in x N), y: (1 x N) in {0,1}
            N = size(X, 2);
            % forward with cache
            acts = cell(length(obj.sup_W)+1, 1);
            acts{1} = X;
            h = X;
            for i = 1:length(obj.sup_W)-1
                z = obj.sup_W{i} * h + obj.sup_b{i};
                h = tanh(z);
                acts{i+1} = h;
            end
            logit = obj.sup_W{end} * h + obj.sup_b{end};
            p = 1 ./ (1 + exp(-logit));
            p = min(max(p, 1e-7), 1 - 1e-7);
            loss = -mean(y .* log(p) + (1 - y) .* log(1 - p));

            % backward
            dlogit = (p - y) / N;   % (1 x N)
            grads.W = cell(size(obj.sup_W));
            grads.b = cell(size(obj.sup_b));

            delta = dlogit;
            for i = length(obj.sup_W):-1:1
                grads.W{i} = delta * acts{i}';
                grads.b{i} = sum(delta, 2);
                if i > 1
                    delta = obj.sup_W{i}' * delta;
                    delta = delta .* (1 - acts{i}.^2);  % tanh'
                end
            end
        end

        % ------------------------------------------------------------------
        % Rank Head forward (linear output)
        % ------------------------------------------------------------------
        function obj = init_rank(obj, seed)
            if nargin < 2, seed = 43; end
            rng(seed);
            layers = [obj.D_in, obj.rnk_hidden, 1];
            n_layers = length(layers) - 1;
            obj.rnk_W = cell(n_layers, 1);
            obj.rnk_b = cell(n_layers, 1);
            for i = 1:n_layers
                scale = sqrt(1 / layers(i));  % Xavier for tanh
                obj.rnk_W{i} = randn(layers(i+1), layers(i)) * scale;
                obj.rnk_b{i} = zeros(layers(i+1), 1);
            end
        end

        function r_out = rank_forward(obj, X)
            h = X;
            for i = 1:length(obj.rnk_W)-1
                h = obj.rnk_W{i} * h + obj.rnk_b{i};
                h = tanh(h);
            end
            r_out = obj.rnk_W{end} * h + obj.rnk_b{end};
        end

        % ------------------------------------------------------------------
        % Train Rank Head with pairwise hinge loss:
        %   L = max(0, margin + R(p, s+) - R(p, s-))
        % We want R(positive) SMALLER than R(negative). X_pos / X_neg paired
        % by column index i => (X_pos(:,i), X_neg(:,i)) is a (pos, neg) pair.
        % ------------------------------------------------------------------
        function [obj, hist] = train_rank(obj, X_pos, X_neg, n_epochs, lr, batch, margin)
            if nargin < 7, margin = 0.1; end
            if nargin < 6, batch = 128; end
            if nargin < 5, lr = 2e-3; end
            if nargin < 4, n_epochs = 30; end

            if isempty(obj.rnk_W)
                obj = obj.init_rank();
            end
            assert(size(X_pos,2) == size(X_neg,2), 'X_pos / X_neg must be same width');
            N = size(X_pos, 2);

            % Adam state
            [mW, vW, mb, vb] = STR_ESN.init_adam_state(obj.rnk_W, obj.rnk_b);
            beta1 = 0.9; beta2 = 0.999; eps_a = 1e-8; step = 0;

            hist.loss = zeros(n_epochs, 1);
            n_batches = max(1, floor(N / batch));

            for ep = 1:n_epochs
                idx = randperm(N);
                epoch_loss = 0;
                for b = 1:n_batches
                    bi = idx((b-1)*batch+1 : min(b*batch, N));
                    Xp = X_pos(:, bi);
                    Xn = X_neg(:, bi);
                    [loss, grads] = obj.rank_loss_grad(Xp, Xn, margin);
                    step = step + 1;
                    for j = 1:length(obj.rnk_W)
                        [obj.rnk_W{j}, mW{j}, vW{j}] = STR_ESN.adam_update( ...
                            obj.rnk_W{j}, grads.W{j}, mW{j}, vW{j}, lr, beta1, beta2, eps_a, step);
                        [obj.rnk_b{j}, mb{j}, vb{j}] = STR_ESN.adam_update( ...
                            obj.rnk_b{j}, grads.b{j}, mb{j}, vb{j}, lr, beta1, beta2, eps_a, step);
                    end
                    epoch_loss = epoch_loss + loss;
                end
                hist.loss(ep) = epoch_loss / n_batches;
                if mod(ep, 5) == 0 || ep == 1
                    fprintf('  [Rank] epoch %d/%d  hinge=%.4f\n', ep, n_epochs, hist.loss(ep));
                end
            end
        end

        function [loss, grads] = rank_loss_grad(obj, Xp, Xn, margin)
            % Pairwise hinge: l_i = max(0, margin + r_pos_i - r_neg_i)
            B = size(Xp, 2);

            % forward with cache for both
            [rp, acts_p] = obj.rank_forward_cache(Xp);
            [rn, acts_n] = obj.rank_forward_cache(Xn);

            diff = margin + rp - rn;           % (1 x B)
            active = diff > 0;                  % hinge active mask
            loss = mean(max(0, diff));

            % dL/d(rp) =  1[active] / B
            % dL/d(rn) = -1[active] / B
            d_rp =  double(active) / B;
            d_rn = -double(active) / B;

            grads_p = obj.rank_backward(acts_p, d_rp);
            grads_n = obj.rank_backward(acts_n, d_rn);

            grads.W = cell(size(obj.rnk_W));
            grads.b = cell(size(obj.rnk_b));
            for i = 1:length(obj.rnk_W)
                grads.W{i} = grads_p.W{i} + grads_n.W{i};
                grads.b{i} = grads_p.b{i} + grads_n.b{i};
            end
        end

        function [r_out, acts] = rank_forward_cache(obj, X)
            acts = cell(length(obj.rnk_W)+1, 1);
            acts{1} = X;
            h = X;
            for i = 1:length(obj.rnk_W)-1
                z = obj.rnk_W{i} * h + obj.rnk_b{i};
                h = tanh(z);
                acts{i+1} = h;
            end
            r_out = obj.rnk_W{end} * h + obj.rnk_b{end};
        end

        function grads = rank_backward(obj, acts, d_out)
            grads.W = cell(size(obj.rnk_W));
            grads.b = cell(size(obj.rnk_b));
            delta = d_out;
            for i = length(obj.rnk_W):-1:1
                grads.W{i} = delta * acts{i}';
                grads.b{i} = sum(delta, 2);
                if i > 1
                    delta = obj.rnk_W{i}' * delta;
                    delta = delta .* (1 - acts{i}.^2);  % tanh'
                end
            end
        end

        function [obj, hist] = train_rank_listwise(obj, X_groups, Pi_target, n_epochs, lr, batch_groups, temperature)
            % Listwise rank：每个时刻的一组候选共同提供排序监督。
            if nargin < 7, temperature = 1.0; end
            if nargin < 6, batch_groups = 64; end
            if nargin < 5, lr = 2e-3; end
            if nargin < 4, n_epochs = 30; end

            if isempty(obj.rnk_W)
                obj = obj.init_rank();
            end

            assert(ndims(X_groups) == 3, 'X_groups must be D_in x K x N_group');
            assert(size(X_groups, 2) == size(Pi_target, 1), 'K mismatch between X_groups and Pi_target');
            assert(size(X_groups, 3) == size(Pi_target, 2), 'group count mismatch');

            N_group = size(X_groups, 3);
            [mW, vW, mb, vb] = STR_ESN.init_adam_state(obj.rnk_W, obj.rnk_b);
            beta1 = 0.9; beta2 = 0.999; eps_a = 1e-8; step = 0;

            hist.loss = zeros(n_epochs, 1);
            n_batches = max(1, ceil(N_group / batch_groups));

            for ep = 1:n_epochs
                idx = randperm(N_group);
                epoch_loss = 0;
                for b = 1:n_batches
                    bi = idx((b-1)*batch_groups+1 : min(b*batch_groups, N_group));
                    Xb = X_groups(:, :, bi);
                    Pb = Pi_target(:, bi);
                    [loss, grads] = obj.rank_listwise_loss_grad(Xb, Pb, temperature);
                    step = step + 1;
                    for j = 1:length(obj.rnk_W)
                        [obj.rnk_W{j}, mW{j}, vW{j}] = STR_ESN.adam_update( ...
                            obj.rnk_W{j}, grads.W{j}, mW{j}, vW{j}, lr, beta1, beta2, eps_a, step);
                        [obj.rnk_b{j}, mb{j}, vb{j}] = STR_ESN.adam_update( ...
                            obj.rnk_b{j}, grads.b{j}, mb{j}, vb{j}, lr, beta1, beta2, eps_a, step);
                    end
                    epoch_loss = epoch_loss + loss;
                end
                hist.loss(ep) = epoch_loss / n_batches;
                if mod(ep, 5) == 0 || ep == 1
                    fprintf('  [ListwiseRank] epoch %d/%d  CE=%.4f\n', ep, n_epochs, hist.loss(ep));
                end
            end
        end

        function [loss, grads] = rank_listwise_loss_grad(obj, X_groups, Pi_target, temperature)
            B = size(X_groups, 3);
            K = size(X_groups, 2);

            grads.W = cell(size(obj.rnk_W));
            grads.b = cell(size(obj.rnk_b));
            for i = 1:length(obj.rnk_W)
                grads.W{i} = zeros(size(obj.rnk_W{i}));
                grads.b{i} = zeros(size(obj.rnk_b{i}));
            end

            loss = 0;
            for g = 1:B
                Xg = X_groups(:, :, g);
                pi_g = Pi_target(:, g)';
                pi_g = max(pi_g, 0);
                pi_g = pi_g / max(sum(pi_g), 1e-8);

                [r_g, acts_g] = obj.rank_forward_cache(Xg);
                z = -r_g / temperature;
                z = z - max(z, [], 2);
                p_g = exp(z);
                p_g = p_g / max(sum(p_g, 2), 1e-8);
                p_g = max(p_g, 1e-8);

                loss = loss + (-sum(pi_g .* log(p_g)));

                d_r = (pi_g - p_g) / max(temperature, 1e-8);
                d_r = d_r / B;
                grads_g = obj.rank_backward(acts_g, d_r);
                for i = 1:length(obj.rnk_W)
                    grads.W{i} = grads.W{i} + grads_g.W{i};
                    grads.b{i} = grads.b{i} + grads_g.b{i};
                end
            end
            loss = loss / B;
        end

        % ------------------------------------------------------------------
        % Closed-loop inference with Support (+ optional Rank)
        % y0: (1 x d_y) initial observation
        % warmup_hist: optional (T x d_y) recent history (for prefix)
        % ------------------------------------------------------------------
        function [Y_pred, info] = predict_closed_loop(obj, y0, n_steps, warmup_hist)
            if nargin < 4, warmup_hist = []; end

            Y_pred = zeros(n_steps, obj.d_y);
            accept_counts = zeros(n_steps, 1);
            used_baseline = zeros(n_steps, 1);

            hist = [warmup_hist; y0];  % accumulates predicted observations
            esn_inner = obj.esn;
            x_state = esn_inner.x_state;
            u = y0';

            for t = 1:n_steps
                % 1. Get baseline suffix s0 by inner rollout from current ESN state
                s0 = zeros(obj.L_s, obj.d_y);
                x_tmp = x_state;
                u_tmp = u;
                for h = 1:obj.L_s
                    x_tmp = esn_inner.update_state(u_tmp, x_tmp);
                    y_tmp = esn_inner.W_out * x_tmp;
                    s0(h, :) = y_tmp';
                    u_tmp = y_tmp;
                end
                s0_flat = s0(:)';

                % 2. Sample K proposals around s0
                C = obj.sample_proposals(s0_flat);  % (K x L_s*d_y)

                % 3. Build prefix
                p = obj.build_prefix(hist);

                % 4. Support scoring
                Xin = [repmat(p, obj.K, 1), C];   % (K x D_in)
                scores = obj.support_forward(Xin');   % (1 x K)

                % 5. Filter
                keep = scores >= obj.tau;
                accept_counts(t) = sum(keep);

                chosen_suffix = [];
                if any(keep)
                    idx_keep = find(keep);
                    if obj.use_rank
                        Xk = Xin(idx_keep, :)';
                        r_scores = obj.rank_forward(Xk);
                        [~, best] = min(r_scores);  % rank: smaller=better
                        chosen = idx_keep(best);
                    else
                        % No rank head: prefer baseline if it passes; else highest support
                        if keep(1)
                            chosen = 1;
                        else
                            [~, best] = max(scores(idx_keep));
                            chosen = idx_keep(best);
                        end
                    end
                    chosen_suffix = reshape(C(chosen, :), obj.L_s, obj.d_y);
                else
                    chosen_suffix = s0;  % fallback
                    used_baseline(t) = 1;
                end

                % 6. First step of chosen suffix is the output
                y_next = chosen_suffix(1, :);
                Y_pred(t, :) = y_next;

                % Advance ESN state by one actual step using y_next as input
                x_state = esn_inner.update_state(u, x_state);
                % Note: closed loop follows the chosen output, so set u = y_next
                u = y_next';
                hist = [hist; y_next];
            end

            info.accept_counts = accept_counts;
            info.used_baseline = used_baseline;
        end

        function [Y_pred, info] = predict_closed_loop_soft(obj, y0, n_steps, score_lambda, support_floor, seed_base, warmup_hist, support_weight)
            % Soft-STR 推理：不做 hard reject，直接用 soft support + rank 合成总分。
            if nargin < 8, support_weight = 1.0; end
            if nargin < 7, warmup_hist = []; end
            if nargin < 6, seed_base = 0; end
            if nargin < 5, support_floor = 0.10; end
            if nargin < 4, score_lambda = 1.0; end

            Y_pred = zeros(n_steps, obj.d_y);
            max_support = zeros(n_steps, 1);
            used_baseline = zeros(n_steps, 1);
            chosen_index = zeros(n_steps, 1);

            hist = [warmup_hist; y0];
            esn_inner = obj.esn;
            x_state = esn_inner.x_state;
            u = y0';

            for t = 1:n_steps
                s0 = zeros(obj.L_s, obj.d_y);
                x_tmp = x_state;
                u_tmp = u;
                for h = 1:obj.L_s
                    x_tmp = esn_inner.update_state(u_tmp, x_tmp);
                    y_tmp = esn_inner.W_out * x_tmp;
                    s0(h, :) = y_tmp';
                    u_tmp = y_tmp;
                end
                s0_flat = s0(:)';
                C = obj.sample_proposals_seeded(s0_flat, seed_base + t);

                p = obj.build_prefix(hist);
                Xin = [repmat(p, obj.K, 1), C]';
                sup_scores = obj.support_forward(Xin);
                max_support(t) = max(sup_scores);

                if ~isempty(obj.rnk_W)
                    r_scores = obj.rank_forward(Xin);
                else
                    r_scores = zeros(1, obj.K);
                end

                soft_score = support_weight * log(max(sup_scores, 1e-8)) - score_lambda * r_scores;
                if max_support(t) < support_floor
                    chosen = 1;
                    used_baseline(t) = 1;
                else
                    [~, chosen] = max(soft_score);
                end

                chosen_index(t) = chosen;
                chosen_suffix = reshape(C(chosen, :), obj.L_s, obj.d_y);
                y_next = chosen_suffix(1, :);
                Y_pred(t, :) = y_next;

                x_state = esn_inner.update_state(u, x_state);
                u = y_next';
                hist = [hist; y_next];
            end

            info.max_support = max_support;
            info.used_baseline = used_baseline;
            info.chosen_index = chosen_index;
        end
    end

    methods(Static)
        % Static Adam utilities used by both Support and Rank training.
        function [mW, vW, mb, vb] = init_adam_state(W, b)
            mW = cell(size(W)); vW = cell(size(W));
            mb = cell(size(b)); vb = cell(size(b));
            for i = 1:numel(W)
                mW{i} = zeros(size(W{i}));  vW{i} = zeros(size(W{i}));
                mb{i} = zeros(size(b{i}));  vb{i} = zeros(size(b{i}));
            end
        end

        function [w_new, m_new, v_new] = adam_update(w, g, m, v, lr, b1, b2, eps_a, step)
            m_new = b1 * m + (1 - b1) * g;
            v_new = b2 * v + (1 - b2) * (g .^ 2);
            m_hat = m_new / (1 - b1^step);
            v_hat = v_new / (1 - b2^step);
            w_new = w - lr * m_hat ./ (sqrt(v_hat) + eps_a);
        end
    end
end
