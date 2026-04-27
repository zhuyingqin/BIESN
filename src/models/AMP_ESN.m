classdef AMP_ESN
    % AMP-ESN: Attractor-Manifold Projection via Score Network
    % Combines ESN with score-based manifold projection for improved long-term prediction

    properties
        esn              % ESN baseline model
        score_net        % Score network for manifold projection

        % AMP parameters
        K_langevin       % number of Langevin steps per prediction
        eta_schedule     % step size schedule: eta(t)
        T_warmup         % warmup period (no projection)
    end

    methods
        function obj = AMP_ESN(esn_params, K_langevin, T_warmup)
            if nargin < 3, T_warmup = 5; end
            if nargin < 2, K_langevin = 2; end

            obj.esn = ESN(esn_params.N, esn_params.spectral_radius, ...
                         esn_params.leak_rate, esn_params.input_scaling, ...
                         esn_params.ridge_lambda);
            obj.K_langevin = K_langevin;
            obj.T_warmup = T_warmup;

            % Default eta schedule: ramp up from 0 to eta_0
            eta_0 = 0.01;
            obj.eta_schedule = @(t) eta_0 * min(1, max(0, (t - T_warmup) / 10));
        end

        function obj = train(obj, U_train, Y_train, n_warmup, score_epochs)
            if nargin < 5, score_epochs = 200; end
            if nargin < 4, n_warmup = 100; end

            % Step 1: Train ESN backbone
            fprintf('=== Training ESN backbone ===\n');
            obj.esn = obj.esn.train(U_train, Y_train, n_warmup);

            % Step 2: Train score network on training trajectory
            fprintf('\n=== Training Score Network ===\n');
            d_out = size(Y_train, 2);
            obj.score_net = ScoreNetwork(d_out, [128, 128], 0.05);

            % Use all training data for score network (attractor manifold)
            Y_data = Y_train(n_warmup+1:end, :);
            obj.score_net = obj.score_net.train(Y_data, score_epochs, 1e-3, 64);

            fprintf('\nAMP-ESN training complete.\n');
        end

        function [Y_pred, Y_esn, Y_proj] = predict_closed_loop(obj, y0, n_steps)
            % Closed-loop prediction with Langevin projection
            %
            % Returns:
            %   Y_pred: final predictions (with projection)
            %   Y_esn: raw ESN predictions (no projection)
            %   Y_proj: projection deltas applied

            Y_pred = zeros(n_steps, size(y0, 2));
            Y_esn = zeros(n_steps, size(y0, 2));
            Y_proj = zeros(n_steps, size(y0, 2));

            x = obj.esn.x_state;
            u = y0';

            for t = 1:n_steps
                % ESN prediction
                x = obj.esn.update_state(u, x);
                y_esn = obj.esn.W_out * x;

                % Langevin projection (if past warmup)
                if t > obj.T_warmup
                    eta = obj.eta_schedule(t);
                    y_proj = obj.score_net.langevin_project(y_esn, obj.K_langevin, eta);
                else
                    y_proj = y_esn;
                end

                Y_pred(t, :) = y_proj';
                Y_esn(t, :) = y_esn';
                Y_proj(t, :) = (y_proj - y_esn)';

                u = y_proj;  % closed-loop feedback
            end
        end

        function obj = set_eta_schedule(obj, schedule_type, params)
            % Set different eta schedules
            % schedule_type: 'linear_ramp', 'constant', 'adaptive'

            switch schedule_type
                case 'linear_ramp'
                    % eta(t) = eta_0 * min(1, (t - T_warmup) / T_ramp)
                    eta_0 = params.eta_0;
                    T_ramp = params.T_ramp;
                    obj.eta_schedule = @(t) eta_0 * min(1, max(0, (t - obj.T_warmup) / T_ramp));

                case 'constant'
                    % eta(t) = eta_0 for t > T_warmup, else 0
                    eta_0 = params.eta_0;
                    obj.eta_schedule = @(t) eta_0 * double(t > obj.T_warmup);

                case 'exponential_decay'
                    % eta(t) = eta_0 * exp(-lambda * (t - T_warmup))
                    eta_0 = params.eta_0;
                    lambda = params.lambda;
                    obj.eta_schedule = @(t) eta_0 * exp(-lambda * max(0, t - obj.T_warmup));

                otherwise
                    error('Unknown schedule type: %s', schedule_type);
            end
        end
    end
end
