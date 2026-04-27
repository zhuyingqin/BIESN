classdef CADR_ESN
    % CADR-ESN: Confidence-Aware Distribution Rescue for ESN
    % Horizon-gated soft fusion between ESN point prediction and distribution mean

    properties
        esn              % ESN baseline model
        mdn              % Mixture Density Network (optional, can use simple Gaussian)

        % CADR parameters
        alpha_schedule   % confidence schedule: alpha(t) in [0,1]
        horizon_max      % maximum horizon for gating
        use_simple_dist  % if true, use simple Gaussian instead of MDN

        % Simple distribution model (when use_simple_dist=true)
        dist_mean_net    % simple MLP for mean prediction
        dist_std_net     % simple MLP for std prediction
    end

    methods
        function obj = CADR_ESN(esn_params, horizon_max, use_simple_dist)
            if nargin < 3, use_simple_dist = true; end
            if nargin < 2, horizon_max = 50; end

            obj.esn = ESN(esn_params.N, esn_params.spectral_radius, ...
                         esn_params.leak_rate, esn_params.input_scaling, ...
                         esn_params.ridge_lambda);
            obj.horizon_max = horizon_max;
            obj.use_simple_dist = use_simple_dist;

            % Default alpha schedule: linear decay from 1 to 0
            obj.alpha_schedule = @(t) max(0, 1 - t/horizon_max);
        end

        function obj = train(obj, U_train, Y_train, n_warmup)
            if nargin < 4, n_warmup = 100; end

            % Train ESN backbone
            fprintf('Training ESN backbone...\n');
            obj.esn = obj.esn.train(U_train, Y_train, n_warmup);

            % Train distribution model
            if obj.use_simple_dist
                fprintf('Training simple distribution model...\n');
                obj = obj.train_simple_distribution(U_train, Y_train, n_warmup);
            else
                fprintf('Training MDN...\n');
                obj.mdn = MDN(size(U_train,2), size(Y_train,2), 3);
                obj.mdn = obj.mdn.train(U_train(n_warmup+1:end,:), ...
                                       Y_train(n_warmup+1:end,:), 50, 1e-3);
            end
        end

        function obj = train_simple_distribution(obj, U_train, Y_train, n_warmup)
            % Train a horizon-aware correction model
            % Key idea: learn to predict ESN's future error based on current state

            [n_train, d_in] = size(U_train);
            d_out = size(Y_train, 2);

            % Multi-step rollout to collect ESN errors at different horizons
            max_horizon = min(50, floor((n_train - n_warmup) / 2));

            % Collect training data: [reservoir_state, horizon] -> correction
            X_features = [];
            Y_corrections = [];

            fprintf('Collecting multi-step rollout data for distribution model...\n');

            % Sample multiple starting points
            n_samples = 100;
            sample_indices = randperm(n_train - n_warmup - max_horizon, n_samples) + n_warmup;

            for idx = sample_indices
                % Initialize from this point
                x = zeros(obj.esn.N_reservoir, 1);
                for t = 1:idx
                    x = obj.esn.update_state(U_train(t,:)', x);
                end

                % Rollout and collect errors
                u = U_train(idx, :)';
                for h = 1:max_horizon
                    x = obj.esn.update_state(u, x);
                    y_pred = obj.esn.W_out * x;
                    y_true = Y_train(idx + h, :)';

                    error = y_true - y_pred;

                    % Feature: [reservoir_state; horizon_encoding]
                    horizon_feat = h / max_horizon;
                    X_features = [X_features; [x', horizon_feat]];
                    Y_corrections = [Y_corrections; error'];

                    u = y_pred;  % closed-loop
                end
            end

            % Train linear correction model: correction = W_corr * [x; h]
            ridge = 1e-4;
            obj.dist_mean_net = (Y_corrections' * X_features) / ...
                               (X_features' * X_features + ridge * eye(size(X_features, 2)));

            % Estimate uncertainty (std) as function of horizon
            residuals = Y_corrections - (obj.dist_mean_net * X_features')';
            obj.dist_std_net = sqrt(mean(residuals.^2, 1));

            fprintf('Distribution model trained. Mean correction norm: %.4f, std: %.4f\n', ...
                    mean(vecnorm(Y_corrections, 2, 2)), mean(obj.dist_std_net));
        end

        function [Y_pred, Y_esn, alphas] = predict_closed_loop(obj, y0, n_steps)
            Y_pred = zeros(n_steps, size(y0, 2));
            Y_esn = zeros(n_steps, size(y0, 2));
            alphas = zeros(n_steps, 1);

            x = obj.esn.x_state;
            u = y0';

            for t = 1:n_steps
                % ESN prediction
                x = obj.esn.update_state(u, x);
                y_esn = obj.esn.W_out * x;

                % Distribution-based correction
                if obj.use_simple_dist && ~isempty(obj.dist_mean_net)
                    % Predict correction based on [reservoir_state; horizon]
                    horizon_feat = t / obj.horizon_max;
                    features = [x', horizon_feat];
                    correction = (obj.dist_mean_net * features')';
                    y_corrected = y_esn' + correction;
                else
                    y_corrected = y_esn';
                end

                % Compute confidence weight (alpha=1 means trust ESN, alpha=0 means trust correction)
                alpha = obj.alpha_schedule(t);
                alphas(t) = alpha;

                % CADR fusion: interpolate between ESN and corrected prediction
                y_fused = alpha * y_esn' + (1 - alpha) * y_corrected;

                Y_pred(t, :) = y_fused;
                Y_esn(t, :) = y_esn';

                u = y_fused';
            end
        end

        function obj = set_alpha_schedule(obj, schedule_type, params)
            % Set different alpha schedules
            % schedule_type: 'linear', 'exponential', 'step', 'constant'

            switch schedule_type
                case 'linear'
                    % alpha(t) = 1 - t/T
                    obj.alpha_schedule = @(t) max(0, 1 - t/obj.horizon_max);

                case 'exponential'
                    % alpha(t) = exp(-lambda * t)
                    lambda = params.lambda;
                    obj.alpha_schedule = @(t) exp(-lambda * t);

                case 'step'
                    % alpha(t) = 1 if t < T_step, else 0
                    T_step = params.T_step;
                    obj.alpha_schedule = @(t) double(t < T_step);

                case 'constant'
                    % alpha(t) = c
                    c = params.c;
                    obj.alpha_schedule = @(t) c;

                otherwise
                    error('Unknown schedule type: %s', schedule_type);
            end
        end
    end
end
