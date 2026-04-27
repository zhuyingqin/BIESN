classdef BSP_ESN < STR_ESN
    % BSP-ESN: Bayesian / distributional suffix posterior on top of STR proposals.
    % The model keeps the ESN backbone plus proposal generation, but can
    % learn a listwise posterior q(k | prefix, s0, s_k) over candidate futures.

    properties
        % Proposal guidance prior z | prefix
        prior_linear
        prior_var
        prior_hidden
        prior_W
        prior_b
        prior_min_var

        % Learned suffix posterior q(k | prefix, s0, s_k)
        posterior_hidden
        posterior_W
        posterior_b
        posterior_target_tau

        % Optional value / point heads kept for diagnostics and compatibility
        value_linear
        point_hidden
        point_W
        point_b
        point_min_var
        point_var_gate_scale
        point_var_trust_threshold
        point_correction_clip

        % Proposal geometry
        proposal_scale_vec
        proposal_basis_scaled
        proposal_basis_pinv

        % Legacy Bayesian posterior terms (still available as fallback)
        likelihood_sigma_h
        likelihood_sigma_floor
        prior_weight
        likelihood_weight
        posterior_temperature

        % Optional fusion for backward compatibility
        fusion_alpha_min
        fusion_alpha_max
        fusion_entropy_power

        % Proposal guidance
        guided_proposal_fraction
        guided_diag_noise
    end

    methods
        function obj = BSP_ESN(esn, L_s, L_p, d_y, K, r, sigma0, gamma, tau)
            obj@STR_ESN(esn, L_s, L_p, d_y, K, r, sigma0, gamma, tau);

            obj.likelihood_sigma_floor = 1e-3;
            obj.prior_weight = 1.0;
            obj.likelihood_weight = 1.0;
            obj.posterior_temperature = 1.0;

            obj.fusion_alpha_min = 0.0;
            obj.fusion_alpha_max = 0.95;
            obj.fusion_entropy_power = 2.0;

            obj.prior_hidden = [64 64];
            obj.prior_min_var = 1e-4;

            obj.posterior_hidden = [128 128];
            obj.posterior_target_tau = 0.5;

            obj.point_hidden = [64 64];
            obj.point_min_var = 1e-4;
            obj.point_var_gate_scale = 0.005;
            obj.point_var_trust_threshold = 0.05;
            obj.point_correction_clip = 0.5;

            obj.guided_proposal_fraction = 0.75;
            obj.guided_diag_noise = 0.01;
        end

        function obj = fit_proposal_basis(obj, Y_train)
            obj = fit_proposal_basis@STR_ESN(obj, Y_train);
            obj = obj.refresh_proposal_geometry();
        end

        function obj = refresh_proposal_geometry(obj)
            if isempty(obj.U_r)
                error('proposal basis is empty, call fit_proposal_basis first');
            end

            sigma_h = obj.sigma0 * (1 + obj.gamma * (0:obj.L_s-1));
            obj.proposal_scale_vec = repmat(sigma_h, 1, obj.d_y);

            scale_col = obj.proposal_scale_vec';
            obj.proposal_basis_scaled = obj.U_r .* repmat(scale_col, 1, size(obj.U_r, 2));
            obj.proposal_basis_pinv = pinv(obj.proposal_basis_scaled);
        end

        function r_eff = latent_dim(obj)
            r_eff = size(obj.proposal_basis_pinv, 1);
        end

        function d = posterior_input_dim(obj)
            d = obj.L_p * obj.d_y + 3 * obj.L_s * obj.d_y + obj.latent_dim();
        end

        function z = encode_latent(obj, s_flat, s0_flat)
            if isempty(obj.proposal_basis_pinv)
                error('proposal geometry is empty, call fit_proposal_basis first');
            end
            delta = (s_flat - s0_flat)';
            z = obj.proposal_basis_pinv * delta;
        end

        function Z = encode_candidates(obj, C, s0_flat)
            if isempty(obj.proposal_basis_pinv)
                error('proposal geometry is empty, call fit_proposal_basis first');
            end
            delta = (C - repmat(s0_flat, size(C, 1), 1))';
            Z = obj.proposal_basis_pinv * delta;
        end

        function s_flat = decode_latent(obj, z, s0_flat)
            if isempty(obj.proposal_basis_scaled)
                error('proposal geometry is empty, call fit_proposal_basis first');
            end
            s_flat = s0_flat + (obj.proposal_basis_scaled * z(:))';
        end

        function tf = has_prior_model(obj)
            tf = (~isempty(obj.prior_W) && ~isempty(obj.prior_b)) || ...
                 (~isempty(obj.prior_linear) && ~isempty(obj.prior_var));
        end

        function tf = has_learned_posterior(obj)
            tf = ~isempty(obj.posterior_W) && ~isempty(obj.posterior_b);
        end

        function obj = fit_prior_linear(obj, P, Z, ridge)
            if nargin < 4, ridge = 1e-4; end
            assert(size(P, 2) == size(Z, 2), 'P / Z sample count mismatch');

            X = [P; ones(1, size(P, 2))];
            reg = ridge * eye(size(X, 1));
            reg(end, end) = 0;

            obj.prior_linear = (Z * X') / (X * X' + reg);
            Z_hat = obj.prior_linear * X;
            resid = Z - Z_hat;
            obj.prior_var = mean(resid.^2, 2) + obj.prior_min_var;
        end

        function obj = init_prior_mlp(obj, seed)
            if nargin < 2, seed = 52; end
            rng(seed);

            layers = [obj.L_p * obj.d_y, obj.prior_hidden, 2 * obj.latent_dim()];
            n_layers = length(layers) - 1;
            obj.prior_W = cell(n_layers, 1);
            obj.prior_b = cell(n_layers, 1);
            for i = 1:n_layers
                scale = sqrt(1 / layers(i));
                obj.prior_W{i} = randn(layers(i+1), layers(i)) * scale;
                obj.prior_b{i} = zeros(layers(i+1), 1);
            end
        end

        function [obj, hist] = train_prior_mlp(obj, P, Z, n_epochs, lr, batch, seed)
            if nargin < 7, seed = 52; end
            if nargin < 6, batch = 128; end
            if nargin < 5, lr = 1e-3; end
            if nargin < 4, n_epochs = 60; end

            assert(size(P, 2) == size(Z, 2), 'P / Z sample count mismatch');
            if isempty(obj.prior_W)
                obj = obj.init_prior_mlp(seed);
            end

            N = size(P, 2);
            [mW, vW, mb, vb] = STR_ESN.init_adam_state(obj.prior_W, obj.prior_b);
            beta1 = 0.9; beta2 = 0.999; eps_a = 1e-8; step = 0;

            hist.loss = zeros(n_epochs, 1);
            hist.rmse = zeros(n_epochs, 1);
            n_batches = max(1, ceil(N / batch));

            for ep = 1:n_epochs
                idx = randperm(N);
                epoch_loss = 0;
                for b = 1:n_batches
                    bi = idx((b-1)*batch+1 : min(b*batch, N));
                    Xb = P(:, bi);
                    Zb = Z(:, bi);
                    [loss, grads] = obj.prior_mlp_loss_grad(Xb, Zb);
                    step = step + 1;
                    for j = 1:length(obj.prior_W)
                        [obj.prior_W{j}, mW{j}, vW{j}] = STR_ESN.adam_update( ...
                            obj.prior_W{j}, grads.W{j}, mW{j}, vW{j}, lr, beta1, beta2, eps_a, step);
                        [obj.prior_b{j}, mb{j}, vb{j}] = STR_ESN.adam_update( ...
                            obj.prior_b{j}, grads.b{j}, mb{j}, vb{j}, lr, beta1, beta2, eps_a, step);
                    end
                    epoch_loss = epoch_loss + loss;
                end

                [mu_ep, ~] = obj.prior_predict_batch(P);
                hist.loss(ep) = epoch_loss / n_batches;
                hist.rmse(ep) = sqrt(mean((mu_ep - Z).^2, 'all'));
                if mod(ep, 10) == 0 || ep == 1
                    fprintf('  [PriorMLP] epoch %d/%d  NLL=%.4f  RMSE=%.4f\n', ...
                        ep, n_epochs, hist.loss(ep), hist.rmse(ep));
                end
            end
        end

        function [mu, var_diag] = prior_predict(obj, p)
            if ~isempty(obj.prior_W)
                [mu_all, var_all] = obj.prior_predict_batch(p(:));
                mu = mu_all(:, 1);
                var_diag = var_all(:, 1);
                return;
            end

            if isempty(obj.prior_linear) || isempty(obj.prior_var)
                error('prior head is empty, call fit_prior_linear or train_prior_mlp first');
            end

            x = [p(:); 1];
            mu = obj.prior_linear * x;
            var_diag = obj.prior_var;
        end

        function [mu, var_diag] = prior_predict_batch(obj, P)
            if ~isempty(obj.prior_W)
                h = P;
                for i = 1:length(obj.prior_W)-1
                    h = obj.prior_W{i} * h + obj.prior_b{i};
                    h = tanh(h);
                end
                out = obj.prior_W{end} * h + obj.prior_b{end};
                r_eff = obj.latent_dim();
                mu = out(1:r_eff, :);
                raw_var = out(r_eff+1:end, :);
                var_diag = log(1 + exp(raw_var)) + obj.prior_min_var;
                return;
            end

            assert(~isempty(obj.prior_linear), 'prior head is empty');
            X = [P; ones(1, size(P, 2))];
            mu = obj.prior_linear * X;
            var_diag = repmat(obj.prior_var, 1, size(P, 2));
        end

        function [loss, grads] = prior_mlp_loss_grad(obj, X, Z)
            N = size(X, 2);
            acts = cell(length(obj.prior_W)+1, 1);
            acts{1} = X;

            h = X;
            for i = 1:length(obj.prior_W)-1
                h = obj.prior_W{i} * h + obj.prior_b{i};
                h = tanh(h);
                acts{i+1} = h;
            end

            out = obj.prior_W{end} * h + obj.prior_b{end};
            r_eff = obj.latent_dim();
            mu = out(1:r_eff, :);
            raw_var = out(r_eff+1:end, :);
            var_diag = log(1 + exp(raw_var)) + obj.prior_min_var;
            sig = 1 ./ (1 + exp(-raw_var));

            err = mu - Z;
            loss = 0.5 * mean(sum((err.^2) ./ var_diag + log(var_diag), 1));

            d_mu = err ./ var_diag / N;
            d_var = 0.5 * (1 ./ var_diag - (err.^2) ./ (var_diag.^2)) / N;
            d_raw = d_var .* sig;
            delta = [d_mu; d_raw];

            grads.W = cell(size(obj.prior_W));
            grads.b = cell(size(obj.prior_b));
            for i = length(obj.prior_W):-1:1
                grads.W{i} = delta * acts{i}';
                grads.b{i} = sum(delta, 2);
                if i > 1
                    delta = obj.prior_W{i}' * delta;
                    delta = delta .* (1 - acts{i}.^2);
                end
            end
        end

        function X_group = build_posterior_features(obj, p, s0_flat, C)
            K_local = size(C, 1);
            p_rep = repmat(p(:), 1, K_local);
            s0_rep = repmat(s0_flat(:), 1, K_local);
            delta = (C - repmat(s0_flat, K_local, 1))';
            Z = obj.encode_candidates(C, s0_flat);
            X_group = [p_rep; s0_rep; C'; delta; Z];
        end

        function obj = init_posterior_mlp(obj, seed)
            if nargin < 2, seed = 72; end
            rng(seed);

            layers = [obj.posterior_input_dim(), obj.posterior_hidden, 1];
            n_layers = length(layers) - 1;
            obj.posterior_W = cell(n_layers, 1);
            obj.posterior_b = cell(n_layers, 1);
            for i = 1:n_layers
                scale = sqrt(1 / layers(i));
                obj.posterior_W{i} = randn(layers(i+1), layers(i)) * scale;
                obj.posterior_b{i} = zeros(layers(i+1), 1);
            end
        end

        function scores = posterior_forward(obj, X)
            h = X;
            for i = 1:length(obj.posterior_W)-1
                h = obj.posterior_W{i} * h + obj.posterior_b{i};
                h = tanh(h);
            end
            scores = obj.posterior_W{end} * h + obj.posterior_b{end};
        end

        function [scores, acts] = posterior_forward_cache(obj, X)
            acts = cell(length(obj.posterior_W)+1, 1);
            acts{1} = X;
            h = X;
            for i = 1:length(obj.posterior_W)-1
                h = obj.posterior_W{i} * h + obj.posterior_b{i};
                h = tanh(h);
                acts{i+1} = h;
            end
            scores = obj.posterior_W{end} * h + obj.posterior_b{end};
        end

        function grads = posterior_backward(obj, acts, d_out)
            grads.W = cell(size(obj.posterior_W));
            grads.b = cell(size(obj.posterior_b));
            delta = d_out;
            for i = length(obj.posterior_W):-1:1
                grads.W{i} = delta * acts{i}';
                grads.b{i} = sum(delta, 2);
                if i > 1
                    delta = obj.posterior_W{i}' * delta;
                    delta = delta .* (1 - acts{i}.^2);
                end
            end
        end

        function [obj, hist] = train_posterior_listwise(obj, X_groups, Pi_target, n_epochs, lr, batch_groups, temperature, seed)
            if nargin < 8, seed = 72; end
            if nargin < 7, temperature = 1.0; end
            if nargin < 6, batch_groups = 64; end
            if nargin < 5, lr = 2e-3; end
            if nargin < 4, n_epochs = 40; end

            assert(ndims(X_groups) == 3, 'X_groups must be D x K x N_group');
            assert(size(X_groups, 2) == size(Pi_target, 1), 'K mismatch between X_groups and Pi_target');
            assert(size(X_groups, 3) == size(Pi_target, 2), 'group count mismatch');

            if isempty(obj.posterior_W)
                obj = obj.init_posterior_mlp(seed);
            end

            N_group = size(X_groups, 3);
            [mW, vW, mb, vb] = STR_ESN.init_adam_state(obj.posterior_W, obj.posterior_b);
            beta1 = 0.9; beta2 = 0.999; eps_a = 1e-8; step = 0;

            hist.loss = zeros(n_epochs, 1);
            hist.top1 = zeros(n_epochs, 1);
            n_batches = max(1, ceil(N_group / batch_groups));

            for ep = 1:n_epochs
                idx = randperm(N_group);
                epoch_loss = 0;
                epoch_top1 = 0;
                n_seen = 0;
                for b = 1:n_batches
                    bi = idx((b-1)*batch_groups+1 : min(b*batch_groups, N_group));
                    Xb = X_groups(:, :, bi);
                    Pb = Pi_target(:, bi);
                    [loss, grads, top1_hits] = obj.posterior_listwise_loss_grad(Xb, Pb, temperature);
                    step = step + 1;
                    for j = 1:length(obj.posterior_W)
                        [obj.posterior_W{j}, mW{j}, vW{j}] = STR_ESN.adam_update( ...
                            obj.posterior_W{j}, grads.W{j}, mW{j}, vW{j}, lr, beta1, beta2, eps_a, step);
                        [obj.posterior_b{j}, mb{j}, vb{j}] = STR_ESN.adam_update( ...
                            obj.posterior_b{j}, grads.b{j}, mb{j}, vb{j}, lr, beta1, beta2, eps_a, step);
                    end
                    epoch_loss = epoch_loss + loss;
                    epoch_top1 = epoch_top1 + top1_hits;
                    n_seen = n_seen + numel(bi);
                end
                hist.loss(ep) = epoch_loss / n_batches;
                hist.top1(ep) = epoch_top1 / max(n_seen, 1);
                if mod(ep, 10) == 0 || ep == 1
                    fprintf('  [Posterior] epoch %d/%d  CE=%.4f  top1=%.3f\n', ...
                        ep, n_epochs, hist.loss(ep), hist.top1(ep));
                end
            end
        end

        function [loss, grads, top1_hits] = posterior_listwise_loss_grad(obj, X_groups, Pi_target, temperature)
            B = size(X_groups, 3);

            grads.W = cell(size(obj.posterior_W));
            grads.b = cell(size(obj.posterior_b));
            for i = 1:length(obj.posterior_W)
                grads.W{i} = zeros(size(obj.posterior_W{i}));
                grads.b{i} = zeros(size(obj.posterior_b{i}));
            end

            loss = 0;
            top1_hits = 0;
            for g = 1:B
                Xg = X_groups(:, :, g);
                pi_g = Pi_target(:, g)';
                pi_g = max(pi_g, 0);
                pi_g = pi_g / max(sum(pi_g), 1e-8);

                [scores_g, acts_g] = obj.posterior_forward_cache(Xg);
                q_g = BSP_ESN.softmax_rows(scores_g / max(temperature, 1e-8));
                q_g = max(q_g, 1e-8);

                loss = loss + (-sum(pi_g .* log(q_g)));

                [~, pred_idx] = max(q_g);
                [~, true_idx] = max(pi_g);
                top1_hits = top1_hits + double(pred_idx == true_idx);

                d_scores = (q_g - pi_g) / max(temperature, 1e-8);
                d_scores = d_scores / B;
                grads_g = obj.posterior_backward(acts_g, d_scores);
                for i = 1:length(obj.posterior_W)
                    grads.W{i} = grads.W{i} + grads_g.W{i};
                    grads.b{i} = grads.b{i} + grads_g.b{i};
                end
            end
            loss = loss / B;
        end

        function q = posterior_predict_from_features(obj, X_group)
            if isempty(obj.posterior_W)
                error('posterior head is empty, call train_posterior_listwise first');
            end
            scores = obj.posterior_forward(X_group);
            q = BSP_ESN.softmax_rows(scores / max(obj.posterior_temperature, 1e-8));
        end

        function q = posterior_predict_weights(obj, p, C, s0_flat)
            X_group = obj.build_posterior_features(p, s0_flat, C);
            q = obj.posterior_predict_from_features(X_group);
        end

        function obj = init_point_mlp(obj, feature_dim, seed)
            if nargin < 3, seed = 62; end
            rng(seed);

            layers = [feature_dim, obj.point_hidden, 2 * obj.d_y];
            n_layers = length(layers) - 1;
            obj.point_W = cell(n_layers, 1);
            obj.point_b = cell(n_layers, 1);
            for i = 1:n_layers
                scale = sqrt(1 / layers(i));
                obj.point_W{i} = randn(layers(i+1), layers(i)) * scale;
                obj.point_b{i} = zeros(layers(i+1), 1);
            end
        end

        function [obj, hist] = train_point_mlp(obj, X_point, D_point, n_epochs, lr, batch, seed)
            if nargin < 7, seed = 62; end
            if nargin < 6, batch = 128; end
            if nargin < 5, lr = 1e-3; end
            if nargin < 4, n_epochs = 60; end

            assert(size(X_point, 2) == size(D_point, 2), 'X_point / D_point sample count mismatch');
            if isempty(obj.point_W)
                obj = obj.init_point_mlp(size(X_point, 1), seed);
            end

            N = size(X_point, 2);
            [mW, vW, mb, vb] = STR_ESN.init_adam_state(obj.point_W, obj.point_b);
            beta1 = 0.9; beta2 = 0.999; eps_a = 1e-8; step = 0;

            hist.loss = zeros(n_epochs, 1);
            hist.rmse = zeros(n_epochs, 1);
            n_batches = max(1, ceil(N / batch));

            for ep = 1:n_epochs
                idx = randperm(N);
                epoch_loss = 0;
                for b = 1:n_batches
                    bi = idx((b-1)*batch+1 : min(b*batch, N));
                    Xb = X_point(:, bi);
                    Db = D_point(:, bi);
                    [loss, grads] = obj.point_mlp_loss_grad(Xb, Db);
                    step = step + 1;
                    for j = 1:length(obj.point_W)
                        [obj.point_W{j}, mW{j}, vW{j}] = STR_ESN.adam_update( ...
                            obj.point_W{j}, grads.W{j}, mW{j}, vW{j}, lr, beta1, beta2, eps_a, step);
                        [obj.point_b{j}, mb{j}, vb{j}] = STR_ESN.adam_update( ...
                            obj.point_b{j}, grads.b{j}, mb{j}, vb{j}, lr, beta1, beta2, eps_a, step);
                    end
                    epoch_loss = epoch_loss + loss;
                end

                [mu_ep, ~] = obj.point_predict(X_point);
                hist.loss(ep) = epoch_loss / n_batches;
                hist.rmse(ep) = sqrt(mean((mu_ep - D_point).^2, 'all'));
                if mod(ep, 10) == 0 || ep == 1
                    fprintf('  [PointMLP] epoch %d/%d  NLL=%.4f  RMSE=%.4f\n', ...
                        ep, n_epochs, hist.loss(ep), hist.rmse(ep));
                end
            end
        end

        function [mu, var_diag] = point_predict(obj, X_point)
            if isempty(obj.point_W)
                error('point distribution head is empty, call train_point_mlp first');
            end

            h = X_point;
            for i = 1:length(obj.point_W)-1
                h = obj.point_W{i} * h + obj.point_b{i};
                h = tanh(h);
            end
            out = obj.point_W{end} * h + obj.point_b{end};
            mu = out(1:obj.d_y, :);
            raw_var = out(obj.d_y+1:end, :);
            var_diag = log(1 + exp(raw_var)) + obj.point_min_var;
        end

        function [loss, grads] = point_mlp_loss_grad(obj, X, D)
            N = size(X, 2);
            acts = cell(length(obj.point_W)+1, 1);
            acts{1} = X;

            h = X;
            for i = 1:length(obj.point_W)-1
                h = obj.point_W{i} * h + obj.point_b{i};
                h = tanh(h);
                acts{i+1} = h;
            end

            out = obj.point_W{end} * h + obj.point_b{end};
            mu = out(1:obj.d_y, :);
            raw_var = out(obj.d_y+1:end, :);
            var_diag = log(1 + exp(raw_var)) + obj.point_min_var;
            sig = 1 ./ (1 + exp(-raw_var));

            err = mu - D;
            loss = 0.5 * mean(sum((err.^2) ./ var_diag + log(var_diag), 1));

            d_mu = err ./ var_diag / N;
            d_var = 0.5 * (1 ./ var_diag - (err.^2) ./ (var_diag.^2)) / N;
            d_raw = d_var .* sig;
            delta = [d_mu; d_raw];

            grads.W = cell(size(obj.point_W));
            grads.b = cell(size(obj.point_b));
            for i = length(obj.point_W):-1:1
                grads.W{i} = delta * acts{i}';
                grads.b{i} = sum(delta, 2);
                if i > 1
                    delta = obj.point_W{i}' * delta;
                    delta = delta .* (1 - acts{i}.^2);
                end
            end
        end

        function obj = fit_value_head(obj, X_value, v_target, ridge)
            if nargin < 4, ridge = 1e-4; end
            assert(size(X_value, 2) == numel(v_target), 'X_value / v_target mismatch');

            X = [X_value; ones(1, size(X_value, 2))];
            reg = ridge * eye(size(X, 1));
            reg(end, end) = 0;

            obj.value_linear = (reshape(v_target, 1, []) * X') / (X * X' + reg);
        end

        function v = predict_value(obj, X_value)
            if isempty(obj.value_linear)
                error('value head is empty, call fit_value_head first');
            end
            X = [X_value; ones(1, size(X_value, 2))];
            v = obj.value_linear * X;
        end

        function obj = fit_likelihood_from_errors(obj, E_flat, sigma_floor)
            if nargin < 3, sigma_floor = 1e-3; end
            assert(size(E_flat, 2) == obj.L_s * obj.d_y, 'E_flat width mismatch');

            sigma_h = zeros(obj.L_s, 1);
            for h = 1:obj.L_s
                cols = h:obj.L_s:(obj.L_s * obj.d_y);
                sigma_h(h) = sqrt(mean(E_flat(:, cols).^2, 'all'));
            end

            obj.likelihood_sigma_floor = sigma_floor;
            obj.likelihood_sigma_h = max(sigma_h, sigma_floor);
        end

        function log_like = likelihood_logprob(obj, C, s0_flat)
            if isempty(obj.likelihood_sigma_h)
                error('likelihood sigma is empty, call fit_likelihood_from_errors first');
            end

            K_local = size(C, 1);
            log_like = zeros(1, K_local);
            sigma_h = max(obj.likelihood_sigma_h(:), obj.likelihood_sigma_floor);

            for h = 1:obj.L_s
                cols = h:obj.L_s:(obj.L_s * obj.d_y);
                diff_h = C(:, cols) - repmat(s0_flat(cols), K_local, 1);
                sq_norm = sum(diff_h.^2, 2)';
                log_like = log_like - 0.5 * sq_norm / (sigma_h(h)^2);
                log_like = log_like - 0.5 * obj.d_y * log(2 * pi * sigma_h(h)^2);
            end
        end

        function C = sample_proposals_bsp(obj, s0_flat, p, seed)
            if nargin < 4, seed = 0; end
            st = rng;
            rng(seed);
            if obj.has_prior_model()
                C = obj.sample_proposals_guided(s0_flat, p);
            else
                C = obj.sample_proposals(s0_flat);
            end
            rng(st);
        end

        function C = sample_proposals_guided(obj, s0_flat, p)
            K_local = obj.K;
            C = zeros(K_local, obj.L_s * obj.d_y);
            C(1, :) = s0_flat;

            [mu, var_diag] = obj.prior_predict(p);
            mu = mu(:);
            var_diag = max(var_diag(:), obj.prior_min_var);

            idx = 2;
            if idx <= K_local
                C(idx, :) = obj.decode_latent(mu, s0_flat);
                idx = idx + 1;
            end

            n_guided = max(1, round((K_local - 1) * obj.guided_proposal_fraction));
            [~, order] = sort(var_diag, 'descend');
            j = 1;
            while idx <= min(K_local, 1 + n_guided) && j <= numel(order)
                e = zeros(numel(var_diag), 1);
                e(order(j)) = sqrt(var_diag(order(j)));
                C(idx, :) = obj.decode_latent(mu + e, s0_flat);
                idx = idx + 1;
                if idx <= min(K_local, 1 + n_guided)
                    C(idx, :) = obj.decode_latent(mu - e, s0_flat);
                    idx = idx + 1;
                end
                j = j + 1;
            end

            while idx <= min(K_local, 1 + n_guided)
                z = mu + sqrt(var_diag) .* randn(numel(var_diag), 1);
                cand = obj.decode_latent(z, s0_flat);
                eps_diag = obj.guided_diag_noise * randn(1, obj.L_s * obj.d_y) .* obj.proposal_scale_vec;
                C(idx, :) = cand + eps_diag;
                idx = idx + 1;
            end

            if idx <= K_local
                C_base = obj.sample_proposals(s0_flat);
                n_fill = K_local - idx + 1;
                C(idx:K_local, :) = C_base(2:1+n_fill, :);
            end
        end

        function [w, stats] = compute_posterior_weights(obj, p, C, s0_flat)
            if obj.has_learned_posterior()
                w = obj.posterior_predict_weights(p, C, s0_flat);
                stats.source = 'learned';
                stats.log_prior = [];
                stats.log_like = [];
                stats.log_post = log(max(w, 1e-8));
                stats.latent = obj.encode_candidates(C, s0_flat);
                return;
            end

            Z = obj.encode_candidates(C, s0_flat);
            [mu, var_diag] = obj.prior_predict(p);
            mu = repmat(mu, 1, size(Z, 2));
            var_rep = repmat(max(var_diag, obj.prior_min_var), 1, size(Z, 2));

            log_prior = -0.5 * sum(((Z - mu).^2) ./ var_rep + log(2 * pi * var_rep), 1);
            log_like = obj.likelihood_logprob(C, s0_flat);

            log_post = obj.prior_weight * log_prior + obj.likelihood_weight * log_like;
            log_post = log_post / max(obj.posterior_temperature, 1e-8);
            log_post = log_post - max(log_post);

            w = exp(log_post);
            w = w / max(sum(w), 1e-8);

            stats.source = 'bayes';
            stats.log_prior = log_prior;
            stats.log_like = log_like;
            stats.log_post = log_post;
            stats.latent = Z;
        end

        function [alpha, entropy, entropy_norm] = compute_fusion_alpha(obj, w)
            w = reshape(w, 1, []);
            entropy = -sum(w .* log(max(w, 1e-8)));
            entropy_norm = entropy / max(log(numel(w)), 1e-8);
            entropy_norm = min(max(entropy_norm, 0), 1);
            entropy_norm_shaped = entropy_norm ^ obj.fusion_entropy_power;

            alpha = obj.fusion_alpha_min + ...
                (obj.fusion_alpha_max - obj.fusion_alpha_min) * entropy_norm_shaped;
        end

        function [Y_pred, info] = predict_closed_loop_bsp(obj, y0, n_steps, seed_base, warmup_hist, output_mode)
            if nargin < 6, output_mode = 'fused'; end
            if nargin < 5, warmup_hist = []; end
            if nargin < 4, seed_base = 0; end
            if ischar(warmup_hist) || (isstring(warmup_hist) && isscalar(warmup_hist))
                output_mode = char(warmup_hist);
                warmup_hist = [];
            end

            Y_pred = zeros(n_steps, obj.d_y);
            info.posterior_entropy = zeros(n_steps, 1);
            info.posterior_entropy_norm = zeros(n_steps, 1);
            info.baseline_mass = zeros(n_steps, 1);
            info.top_mass = zeros(n_steps, 1);
            info.value_mean = zeros(n_steps, 1);
            info.value_var = zeros(n_steps, 1);
            info.first_step_var = zeros(n_steps, 1);
            info.top_index = zeros(n_steps, 1);
            info.alpha = zeros(n_steps, 1);
            info.Y_esn = zeros(n_steps, obj.d_y);
            info.Y_post_mean = zeros(n_steps, obj.d_y);
            info.Y_map = zeros(n_steps, obj.d_y);
            info.Y_point_dist = zeros(n_steps, obj.d_y);
            info.Y_fused = zeros(n_steps, obj.d_y);
            info.point_var_mean = zeros(n_steps, 1);
            info.point_gate = zeros(n_steps, 1);
            info.output_mode = output_mode;
            info.posterior = cell(n_steps, 1);
            info.posterior_source = cell(n_steps, 1);

            hist = [warmup_hist; y0];
            esn_inner = obj.esn;
            x_state = esn_inner.x_state;
            u = y0';
            first_step_cols = 1:obj.L_s:(obj.L_s * (obj.d_y - 1) + 1);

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
                p = obj.build_prefix(hist);
                C = obj.sample_proposals_bsp(s0_flat, p, seed_base + t);

                [w, stats] = obj.compute_posterior_weights(p, C, s0_flat);
                if ~isempty(obj.value_linear)
                    X_value = [repmat(p, obj.K, 1), C]';
                    value_pred = obj.predict_value(X_value);
                else
                    value_pred = zeros(1, obj.K);
                end

                y_esn = s0(1, :);
                candidate_first = C(:, first_step_cols);
                y_post = w * candidate_first;
                centered_first = candidate_first - repmat(y_post, obj.K, 1);
                [top_mass, top_idx] = max(w);
                y_map = candidate_first(top_idx, :);

                if ~isempty(obj.point_W)
                    x_point = [p(:); y_esn(:)];
                    [delta_mu, delta_var] = obj.point_predict(x_point);
                    delta_mu = max(min(delta_mu, obj.point_correction_clip), -obj.point_correction_clip);
                    point_var_mean = mean(delta_var);
                    point_gate = 1 / (1 + point_var_mean / max(obj.point_var_gate_scale, 1e-8));
                    if point_var_mean > obj.point_var_trust_threshold
                        point_gate = 0;
                    end
                    y_point = y_esn + point_gate * delta_mu';
                else
                    y_point = y_esn;
                    point_var_mean = 0;
                    point_gate = 0;
                end
                [alpha_t, entropy_t, entropy_norm_t] = obj.compute_fusion_alpha(w);
                alpha_t = alpha_t * point_gate;
                y_fused = alpha_t * y_point + (1 - alpha_t) * y_post;

                switch lower(output_mode)
                    case {'post', 'post_mean'}
                        y_next = y_post;
                    case 'map'
                        y_next = y_map;
                    case 'point'
                        y_next = y_point;
                    case 'esn'
                        y_next = y_esn;
                    case 'fused'
                        y_next = y_fused;
                    otherwise
                        error('unknown output_mode %s', output_mode);
                end

                Y_pred(t, :) = y_next;
                info.posterior_entropy(t) = entropy_t;
                info.posterior_entropy_norm(t) = entropy_norm_t;
                info.baseline_mass(t) = w(1);
                info.top_mass(t) = top_mass;
                info.value_mean(t) = sum(w .* value_pred);
                info.value_var(t) = sum(w .* (value_pred - info.value_mean(t)).^2);
                info.first_step_var(t) = sum(w .* sum(centered_first.^2, 2)');
                info.top_index(t) = top_idx;
                info.alpha(t) = alpha_t;
                info.Y_esn(t, :) = y_esn;
                info.Y_post_mean(t, :) = y_post;
                info.Y_map(t, :) = y_map;
                info.Y_point_dist(t, :) = y_point;
                info.Y_fused(t, :) = y_fused;
                info.point_var_mean(t) = point_var_mean;
                info.point_gate(t) = point_gate;
                info.posterior{t} = w;
                info.posterior_source{t} = stats.source;

                x_state = esn_inner.update_state(u, x_state);
                u = y_next';
                hist = [hist; y_next];
            end
        end
    end

    methods(Static)
        function p = softmax_rows(x)
            x = x - max(x, [], 2);
            p = exp(x);
            p = p ./ max(sum(p, 2), 1e-8);
        end
    end
end
