classdef ESN
    properties
        N_reservoir      % reservoir size
        spectral_radius  % spectral radius of W
        leak_rate        % leaking rate
        input_scaling    % input scaling factor
        ridge_lambda     % ridge regression parameter

        W_in             % input weights (N x d_in)
        W                % reservoir weights (N x N)
        W_out            % output weights (d_out x N)

        x_state          % current reservoir state
    end

    methods
        function obj = ESN(N, spectral_radius, leak_rate, input_scaling, ridge_lambda)
            if nargin < 5, ridge_lambda = 1e-6; end
            if nargin < 4, input_scaling = 1.0; end
            if nargin < 3, leak_rate = 0.3; end
            if nargin < 2, spectral_radius = 0.9; end
            if nargin < 1, N = 500; end

            obj.N_reservoir = N;
            obj.spectral_radius = spectral_radius;
            obj.leak_rate = leak_rate;
            obj.input_scaling = input_scaling;
            obj.ridge_lambda = ridge_lambda;
        end

        function obj = initialize(obj, d_in, seed)
            if nargin < 3, seed = 42; end
            rng(seed);

            N = obj.N_reservoir;
            obj.W_in = (2*rand(N, d_in) - 1) * obj.input_scaling;

            W_raw = sprandn(N, N, 0.1);
            rho = max(abs(eigs(W_raw, 1)));
            obj.W = W_raw * (obj.spectral_radius / rho);

            obj.x_state = zeros(N, 1);
        end

        function x_next = update_state(obj, u, x)
            x_next = (1 - obj.leak_rate) * x + ...
                     obj.leak_rate * tanh(obj.W_in * u + obj.W * x);
        end

        function obj = train(obj, U_train, Y_train, n_warmup)
            if nargin < 4, n_warmup = 100; end

            [n_train, d_in] = size(U_train);
            d_out = size(Y_train, 2);

            if isempty(obj.W_in)
                obj = obj.initialize(d_in);
            end

            X_collect = zeros(n_train - n_warmup, obj.N_reservoir);
            x = obj.x_state;

            for t = 1:n_train
                x = obj.update_state(U_train(t, :)', x);
                if t > n_warmup
                    X_collect(t - n_warmup, :) = x';
                end
            end

            Y_target = Y_train(n_warmup+1:end, :);

            obj.W_out = (Y_target' * X_collect) / ...
                        (X_collect' * X_collect + obj.ridge_lambda * eye(obj.N_reservoir));

            obj.x_state = x;
        end

        function [Y_pred, X_states] = predict_closed_loop(obj, y0, n_steps)
            Y_pred = zeros(n_steps, size(y0, 2));
            X_states = zeros(n_steps, obj.N_reservoir);

            x = obj.x_state;
            u = y0';

            for t = 1:n_steps
                x = obj.update_state(u, x);
                y = obj.W_out * x;

                Y_pred(t, :) = y';
                X_states(t, :) = x';

                u = y;
            end
        end

        function y = predict_one_step(obj, u, x)
            x_next = obj.update_state(u, x);
            y = obj.W_out * x_next;
        end
    end
end
