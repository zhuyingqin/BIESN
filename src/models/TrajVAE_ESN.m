classdef TrajVAE_ESN
    % TrajVAE_ESN: 滑窗轨迹 VAE 重打分 + ESN 融合
    % 前段信任 ESN，后段用 VAE ELBO 对候选点重打分

    properties
        esn              % ESN baseline
        vae              % TrajVAE model

        T_trust          % trust threshold
        n_candidates     % number of candidate points to evaluate
        beta_proximity   % proximity penalty weight
        sigma_base       % base noise level for candidate generation
    end

    methods
        function obj = TrajVAE_ESN(esn_params, win_len, T_trust, n_candidates)
            if nargin < 4, n_candidates = 7; end
            if nargin < 3, T_trust = 24; end
            if nargin < 2, win_len = 16; end

            obj.esn = ESN(esn_params.N, esn_params.spectral_radius, ...
                         esn_params.leak_rate, esn_params.input_scaling, ...
                         esn_params.ridge_lambda);
            obj.vae = TrajVAE(3, win_len, 8);  % d_obs=3 for Lorenz
            obj.T_trust = T_trust;
            obj.n_candidates = n_candidates;
            obj.beta_proximity = 0.1;
            obj.sigma_base = 0.3;
        end

        function obj = train(obj, U_train, Y_train, n_warmup, vae_epochs)
            if nargin < 5, vae_epochs = 200; end
            if nargin < 4, n_warmup = 100; end

            % Step 1: Train ESN
            fprintf('=== Training ESN backbone ===\n');
            obj.esn = obj.esn.initialize(size(U_train, 2), 42);
            obj.esn = obj.esn.train(U_train, Y_train, n_warmup);

            % Step 2: Train TrajVAE on training trajectory
            fprintf('\n=== Training TrajVAE ===\n');
            obj.vae = obj.vae.initialize(42);
            obj.vae = obj.vae.train(Y_train, vae_epochs, 1e-3, 64);
        end

        function [Y_pred, Y_esn, info] = predict_closed_loop(obj, y0, n_steps)
            d = size(y0, 2);
            L = obj.vae.win_len;

            Y_pred = zeros(n_steps, d);
            Y_esn  = zeros(n_steps, d);
            info.elbo_esn = zeros(n_steps, 1);
            info.elbo_best = zeros(n_steps, 1);
            info.used_vae = false(n_steps, 1);
            info.alpha = ones(n_steps, 1);

            x = obj.esn.x_state;
            u = y0';

            % History buffer for sliding window
            history = zeros(L, d);
            history(end, :) = y0;
            hist_len = 1;

            for t = 1:n_steps
                % ESN prediction
                x = obj.esn.update_state(u, x);
                y_esn = (obj.esn.W_out * x)';

                if t <= obj.T_trust || hist_len < L - 1
                    % Trust ESN in early steps
                    y_final = y_esn;
                else
                    % === VAE rescue ===
                    info.used_vae(t) = true;

                    % Adaptive noise: grows with distance from T_trust
                    sigma_t = obj.sigma_base * min(3, 1 + (t - obj.T_trust) / 20);

                    % Generate candidates: ESN prediction + perturbations
                    candidates = zeros(obj.n_candidates, d);
                    candidates(1, :) = y_esn;  % always include ESN prediction
                    for c = 2:obj.n_candidates
                        candidates(c, :) = y_esn + sigma_t * randn(1, d);
                    end

                    % Score each candidate using VAE ELBO
                    scores = zeros(obj.n_candidates, 1);
                    for c = 1:obj.n_candidates
                        % Build window: history(last L-1 points) + candidate
                        win = [history(end-L+2:end, :); candidates(c, :)];
                        win_flat = reshape(win', [], 1);

                        % Deterministic ELBO (no sampling noise for scoring)
                        [elbo, ~, ~] = obj.vae.compute_elbo_det(win_flat);

                        % Proximity penalty to ESN prediction
                        prox = -obj.beta_proximity * sum((candidates(c,:) - y_esn).^2);

                        scores(c) = elbo + prox;
                    end

                    % Select best candidate
                    [best_score, best_idx] = max(scores);
                    y_best = candidates(best_idx, :);

                    % Adaptive alpha based on how much better the best is vs ESN
                    esn_score = scores(1);
                    info.elbo_esn(t) = esn_score;
                    info.elbo_best(t) = best_score;

                    if best_idx == 1
                        % ESN was already the best candidate
                        y_final = y_esn;
                        info.alpha(t) = 1.0;
                    else
                        % Use the best candidate directly (no blending)
                        % The candidate was already generated near y_esn
                        y_final = y_best;
                        info.alpha(t) = 0.0;
                    end
                end

                Y_pred(t, :) = y_final;
                Y_esn(t, :) = y_esn;

                % Update history buffer
                history = [history(2:end, :); y_final];
                hist_len = min(hist_len + 1, L);

                u = y_final';  % closed-loop feedback
            end
        end
    end
end
