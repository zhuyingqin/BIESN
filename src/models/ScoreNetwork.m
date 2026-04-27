classdef ScoreNetwork
    % Score Network for learning ∇ log p_data(y) via denoising score matching
    % Used in AMP-ESN to project predictions back to the attractor manifold

    properties
        d_in            % input dimension
        hidden_sizes    % hidden layer sizes
        sigma           % noise level for denoising

        weights         % cell array of weight matrices
        biases          % cell array of bias vectors
    end

    methods
        function obj = ScoreNetwork(d_in, hidden_sizes, sigma)
            if nargin < 3, sigma = 0.05; end
            if nargin < 2, hidden_sizes = [128, 128]; end

            obj.d_in = d_in;
            obj.hidden_sizes = hidden_sizes;
            obj.sigma = sigma;
        end

        function obj = initialize(obj, seed)
            if nargin < 2, seed = 42; end
            rng(seed);

            layer_sizes = [obj.d_in, obj.hidden_sizes, obj.d_in];
            n_layers = length(layer_sizes) - 1;

            obj.weights = cell(n_layers, 1);
            obj.biases = cell(n_layers, 1);

            for i = 1:n_layers
                scale = sqrt(2 / layer_sizes(i));
                obj.weights{i} = randn(layer_sizes(i+1), layer_sizes(i)) * scale;
                obj.biases{i} = zeros(layer_sizes(i+1), 1);
            end
        end

        function score = forward(obj, y)
            % Compute score: s(y) ≈ ∇ log p(y)
            % Input: y (d_in x N_batch)
            % Output: score (d_in x N_batch)

            h = y;

            for i = 1:length(obj.weights)-1
                h = obj.weights{i} * h + obj.biases{i};
                h = tanh(h);  % tanh activation
            end

            score = obj.weights{end} * h + obj.biases{end};
        end

        function obj = train(obj, Y_data, n_epochs, lr, batch_size)
            % Train via denoising score matching
            % Loss: E[||σ·s(y+σε) + ε||²] where ε ~ N(0,I)

            if nargin < 5, batch_size = 64; end
            if nargin < 4, lr = 1e-3; end
            if nargin < 3, n_epochs = 200; end

            if isempty(obj.weights)
                obj = obj.initialize();
            end

            n_samples = size(Y_data, 1);
            fprintf('Training Score Network (DSM)...\n');

            for epoch = 1:n_epochs
                idx = randperm(n_samples);
                epoch_loss = 0;
                n_batches = 0;

                for i = 1:batch_size:n_samples
                    batch_idx = idx(i:min(i+batch_size-1, n_samples));
                    Y_batch = Y_data(batch_idx, :)';  % (d x N)

                    % Sample noise
                    epsilon = randn(size(Y_batch));
                    Y_noisy = Y_batch + obj.sigma * epsilon;

                    % Forward pass
                    score = obj.forward(Y_noisy);

                    % DSM loss: ||σ·s(y+σε) + ε||²
                    target = -epsilon;
                    loss_vec = obj.sigma * score - target;
                    loss = mean(loss_vec(:).^2);

                    % Backward pass (numerical gradients for simplicity)
                    grads = obj.compute_gradients(Y_noisy, target, score);

                    % Update weights
                    for j = 1:length(obj.weights)
                        obj.weights{j} = obj.weights{j} - lr * grads.weights{j};
                        obj.biases{j} = obj.biases{j} - lr * grads.biases{j};
                    end

                    epoch_loss = epoch_loss + loss;
                    n_batches = n_batches + 1;
                end

                if mod(epoch, 50) == 0 || epoch == 1
                    fprintf('  Epoch %d/%d, Loss: %.6f\n', epoch, n_epochs, epoch_loss/n_batches);
                end
            end

            fprintf('Score Network training complete.\n');
        end

        function grads = compute_gradients(obj, Y_noisy, target, score)
            % Compute gradients via backpropagation
            % Loss: ||σ·s(y) - target||²

            N_batch = size(Y_noisy, 2);

            % Output gradient: ∂L/∂score = 2σ(σ·score - target) / N
            d_score = 2 * obj.sigma * (obj.sigma * score - target) / N_batch;

            % Backprop through network
            grads.weights = cell(size(obj.weights));
            grads.biases = cell(size(obj.biases));

            % Store activations (forward pass again for simplicity)
            activations = cell(length(obj.weights), 1);
            h = Y_noisy;
            activations{1} = h;

            for i = 1:length(obj.weights)-1
                h = obj.weights{i} * h + obj.biases{i};
                h = tanh(h);
                activations{i+1} = h;
            end

            % Backward pass
            delta = d_score;

            for i = length(obj.weights):-1:1
                grads.weights{i} = delta * activations{i}';
                grads.biases{i} = sum(delta, 2);

                if i > 1
                    delta = obj.weights{i}' * delta;
                    % tanh derivative: 1 - tanh²(x)
                    delta = delta .* (1 - activations{i}.^2);
                end
            end
        end

        function y_proj = langevin_project(obj, y, n_steps, step_size)
            % Project y back to manifold via Langevin dynamics
            % y_new = y + η * s(y) for n_steps

            if nargin < 4, step_size = 0.01; end
            if nargin < 3, n_steps = 3; end

            y_proj = y;

            for k = 1:n_steps
                score = obj.forward(y_proj);
                y_proj = y_proj + step_size * score;
            end
        end
    end
end
