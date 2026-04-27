classdef kNN_ESN
    % kNN-ESN: Reservoir-kNN 经验轨迹先验
    % 不训练深模型，直接用训练集的 reservoir state → future suffix 做记忆库
    % 推理时用近邻后缀形成经验分布 prior

    properties
        esn              % ESN baseline model

        % kNN memory bank
        memory_states    % (N_memory x N_reservoir) reservoir states
        memory_suffixes  % (N_memory x suffix_len x d_out) future suffixes

        % kNN parameters
        K_neighbors      % number of neighbors to query
        suffix_len       % length of suffix to store/query
        T_trust          % trust threshold (start rescue after this step)
        alpha_schedule   % confidence schedule function
    end

    methods
        function obj = kNN_ESN(esn_params, K_neighbors, suffix_len, T_trust)
            if nargin < 4, T_trust = 24; end  % ~0.7 * VPT_baseline
            if nargin < 3, suffix_len = 8; end
            if nargin < 2, K_neighbors = 5; end

            obj.esn = ESN(esn_params.N, esn_params.spectral_radius, ...
                         esn_params.leak_rate, esn_params.input_scaling, ...
                         esn_params.ridge_lambda);
            obj.K_neighbors = K_neighbors;
            obj.suffix_len = suffix_len;
            obj.T_trust = T_trust;

            % Default alpha schedule: linear decay after T_trust
            obj.alpha_schedule = @(t) max(0, min(1, 1 - (t - T_trust) / 20));
        end

        function obj = train(obj, U_train, Y_train, n_warmup, seed)
            if nargin < 5, seed = 42; end
            if nargin < 4, n_warmup = 100; end

            % Step 1: Train ESN backbone
            fprintf('=== Training ESN backbone ===\n');
            obj.esn = obj.esn.initialize(size(U_train, 2), seed);
            obj.esn = obj.esn.train(U_train, Y_train, n_warmup);

            % Step 2: Build kNN memory bank
            fprintf('\n=== Building kNN memory bank ===\n');

            % Collect reservoir states and future suffixes
            n_samples = size(U_train, 1);
            max_memory = min(5000, n_samples - obj.suffix_len - n_warmup);

            % Get reservoir size from trained ESN
            reservoir_size = size(obj.esn.W_out, 2);
            obj.memory_states = zeros(max_memory, reservoir_size);
            obj.memory_suffixes = zeros(max_memory, obj.suffix_len, size(Y_train, 2));

            % Run ESN through training data to collect states
            x = obj.esn.x_state;
            idx = 0;

            for t = 1:n_samples
                u = U_train(t, :)';
                x = obj.esn.update_state(u, x);

                % Store state and future suffix if enough future available
                if t > n_warmup && t + obj.suffix_len <= size(Y_train, 1)
                    idx = idx + 1;
                    if idx > max_memory, break; end

                    obj.memory_states(idx, :) = x';
                    obj.memory_suffixes(idx, :, :) = Y_train(t:t+obj.suffix_len-1, :);
                end
            end

            % Trim to actual size
            if idx < max_memory
                obj.memory_states = obj.memory_states(1:idx, :);
                obj.memory_suffixes = obj.memory_suffixes(1:idx, :, :);
            end

            fprintf('Memory bank built: %d entries\n', idx);
            fprintf('kNN-ESN training complete.\n');
        end

        function [Y_pred, Y_esn, neighbor_info] = predict_closed_loop(obj, y0, n_steps)
            % Closed-loop prediction with kNN rescue
            %
            % Returns:
            %   Y_pred: final predictions (with kNN rescue)
            %   Y_esn: raw ESN predictions (no rescue)
            %   neighbor_info: struct with neighbor distances and indices

            Y_pred = zeros(n_steps, size(y0, 2));
            Y_esn = zeros(n_steps, size(y0, 2));

            neighbor_info.distances = zeros(n_steps, 1);
            neighbor_info.used_knn = false(n_steps, 1);
            neighbor_info.alpha = zeros(n_steps, 1);

            x = obj.esn.x_state;
            u = y0';

            for t = 1:n_steps
                % ESN prediction
                x = obj.esn.update_state(u, x);
                y_esn = obj.esn.W_out * x;

                % kNN rescue (if past trust threshold)
                if t > obj.T_trust
                    alpha = obj.alpha_schedule(t);

                    % Find K nearest neighbors in memory
                    [neighbor_idx, distances] = obj.find_neighbors(x);

                    % Adaptive alpha based on neighbor distance
                    mean_dist = mean(distances);
                    if mean_dist > 2.0  % far from training data
                        alpha = max(0, alpha - 0.3);
                    end

                    % Get neighbor suffix predictions (first point)
                    neighbor_preds = zeros(obj.K_neighbors, size(y0, 2));
                    for k = 1:obj.K_neighbors
                        neighbor_preds(k, :) = squeeze(obj.memory_suffixes(neighbor_idx(k), 1, :))';
                    end

                    % Weighted combination: ESN + neighbors
                    weights = exp(-distances / mean(distances));
                    weights = weights / sum(weights);
                    y_knn = weights' * neighbor_preds;

                    y_pred = alpha * y_esn' + (1 - alpha) * y_knn;

                    neighbor_info.distances(t) = mean_dist;
                    neighbor_info.used_knn(t) = true;
                    neighbor_info.alpha(t) = alpha;
                else
                    y_pred = y_esn';
                    neighbor_info.alpha(t) = 1.0;
                end

                Y_pred(t, :) = y_pred;
                Y_esn(t, :) = y_esn';

                u = y_pred';  % closed-loop feedback
            end
        end

        function [neighbor_idx, distances] = find_neighbors(obj, x_query)
            % Find K nearest neighbors in memory bank
            % x_query: (N_reservoir x 1)

            % Compute distances to all memory states
            diffs = obj.memory_states - x_query';
            distances_all = sqrt(sum(diffs.^2, 2));

            % Find K nearest
            [distances_sorted, sorted_idx] = sort(distances_all);
            neighbor_idx = sorted_idx(1:obj.K_neighbors);
            distances = distances_sorted(1:obj.K_neighbors);
        end

        function obj = set_alpha_schedule(obj, schedule_type, params)
            % Set different alpha schedules

            switch schedule_type
                case 'linear'
                    % alpha(t) = 1 - (t - T_trust) / T_decay
                    T_decay = params.T_decay;
                    obj.alpha_schedule = @(t) max(0, min(1, 1 - (t - obj.T_trust) / T_decay));

                case 'exponential'
                    % alpha(t) = exp(-lambda * (t - T_trust))
                    lambda = params.lambda;
                    obj.alpha_schedule = @(t) exp(-lambda * max(0, t - obj.T_trust));

                case 'adaptive'
                    % Will be computed based on neighbor distance in predict_closed_loop
                    obj.alpha_schedule = @(t) max(0, min(1, 1 - (t - obj.T_trust) / 20));

                otherwise
                    error('Unknown schedule type: %s', schedule_type);
            end
        end
    end
end
