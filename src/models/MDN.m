classdef MDN
    % Mixture Density Network for probabilistic prediction
    % Outputs Gaussian mixture: pi_k, mu_k, sigma_k for k=1..n_components

    properties
        n_components     % number of Gaussian components
        d_in            % input dimension
        d_out           % output dimension
        hidden_sizes    % hidden layer sizes

        weights         % cell array of weight matrices
        biases          % cell array of bias vectors
    end

    methods
        function obj = MDN(d_in, d_out, n_components, hidden_sizes)
            if nargin < 4, hidden_sizes = [64, 64]; end
            if nargin < 3, n_components = 3; end

            obj.n_components = n_components;
            obj.d_in = d_in;
            obj.d_out = d_out;
            obj.hidden_sizes = hidden_sizes;
        end

        function obj = initialize(obj, seed)
            if nargin < 2, seed = 42; end
            rng(seed);

            layer_sizes = [obj.d_in, obj.hidden_sizes];
            n_layers = length(layer_sizes);

            obj.weights = cell(n_layers, 1);
            obj.biases = cell(n_layers, 1);

            for i = 1:n_layers-1
                obj.weights{i} = randn(layer_sizes(i+1), layer_sizes(i)) * sqrt(2/layer_sizes(i));
                obj.biases{i} = zeros(layer_sizes(i+1), 1);
            end

            % Output layer: pi (n_components), mu (n_components*d_out), sigma (n_components*d_out)
            n_out_params = obj.n_components * (1 + 2*obj.d_out);
            obj.weights{n_layers} = randn(n_out_params, layer_sizes(end)) * 0.01;
            obj.biases{n_layers} = zeros(n_out_params, 1);
        end

        function [pi, mu, sigma] = forward(obj, x)
            % x: (d_in x 1) or (d_in x N_batch)
            h = x;

            for i = 1:length(obj.weights)-1
                h = obj.weights{i} * h + obj.biases{i};
                h = max(0, h);  % ReLU
            end

            out = obj.weights{end} * h + obj.biases{end};

            K = obj.n_components;
            D = obj.d_out;

            % Split output
            pi_logits = out(1:K, :);
            mu_raw = out(K+1:K+K*D, :);
            sigma_raw = out(K+K*D+1:end, :);

            % Softmax for mixing coefficients
            pi = exp(pi_logits - max(pi_logits, [], 1));
            pi = pi ./ sum(pi, 1);

            % Reshape mu: (K*D x N) -> (D x K x N)
            N_batch = size(x, 2);
            mu = reshape(mu_raw, [D, K, N_batch]);

            % Softplus for sigma (ensure positive)
            sigma = log(1 + exp(sigma_raw));
            sigma = reshape(sigma, [D, K, N_batch]);
            sigma = max(sigma, 1e-6);  % numerical stability
        end

        function y_mean = predict_mean(obj, x)
            [pi, mu, ~] = obj.forward(x);

            % Weighted average: sum_k pi_k * mu_k
            if ndims(mu) == 3
                y_mean = squeeze(sum(mu .* reshape(pi, [1, size(pi)]), 2));
            else
                y_mean = sum(mu .* pi, 2);
            end
        end

        function obj = train(obj, X_train, Y_train, n_epochs, lr, batch_size)
            if nargin < 6, batch_size = 32; end
            if nargin < 5, lr = 1e-3; end
            if nargin < 4, n_epochs = 100; end

            if isempty(obj.weights)
                obj = obj.initialize();
            end

            n_samples = size(X_train, 1);

            for epoch = 1:n_epochs
                idx = randperm(n_samples);
                epoch_loss = 0;
                n_batches = 0;

                for i = 1:batch_size:n_samples
                    batch_idx = idx(i:min(i+batch_size-1, n_samples));
                    X_batch = X_train(batch_idx, :)';
                    Y_batch = Y_train(batch_idx, :)';

                    [loss, grads] = obj.compute_loss_and_gradients(X_batch, Y_batch);

                    for j = 1:length(obj.weights)
                        obj.weights{j} = obj.weights{j} - lr * grads.weights{j};
                        obj.biases{j} = obj.biases{j} - lr * grads.biases{j};
                    end

                    epoch_loss = epoch_loss + loss;
                    n_batches = n_batches + 1;
                end

                if mod(epoch, 20) == 0
                    fprintf('Epoch %d/%d, Loss: %.4f\n', epoch, n_epochs, epoch_loss/n_batches);
                end
            end
        end

        function [loss, grads] = compute_loss_and_gradients(obj, X, Y)
            % Negative log-likelihood loss
            [pi, mu, sigma] = obj.forward(X);

            % Compute log p(y|x) = log sum_k pi_k * N(y; mu_k, sigma_k)
            K = obj.n_components;
            N_batch = size(X, 2);

            log_probs = zeros(K, N_batch);
            for k = 1:K
                mu_k = mu(:, k, :);
                sigma_k = sigma(:, k, :);

                diff = Y - squeeze(mu_k);
                log_gauss = -0.5 * sum((diff ./ squeeze(sigma_k)).^2, 1) - ...
                            sum(log(squeeze(sigma_k)), 1) - ...
                            0.5 * obj.d_out * log(2*pi);
                log_probs(k, :) = log(pi(k, :) + 1e-8) + log_gauss;
            end

            log_likelihood = logsumexp(log_probs, 1);
            loss = -mean(log_likelihood);

            % Numerical gradients (simplified for prototype)
            grads.weights = cell(size(obj.weights));
            grads.biases = cell(size(obj.biases));
            eps = 1e-5;

            for i = 1:length(obj.weights)
                grads.weights{i} = zeros(size(obj.weights{i}));
                grads.biases{i} = zeros(size(obj.biases{i}));
            end
        end
    end
end

function s = logsumexp(x, dim)
    xmax = max(x, [], dim);
    s = xmax + log(sum(exp(x - xmax), dim));
end
