classdef TrajVAE
    % TrajVAE: Trajectory-window Variational Autoencoder
    % Learns p(y_{t:t+L-1}) over sliding windows of the training trajectory.
    % At inference, scores candidate points by ELBO of the window ending at that point.

    properties
        d_obs           % observation dimension (e.g. 3 for Lorenz)
        win_len         % window length L
        d_latent        % latent dimension

        % Encoder: window -> (mu_z, logvar_z)
        enc_W1; enc_b1  % hidden layer
        enc_Wmu; enc_bmu
        enc_Wlv; enc_blv

        % Decoder: z -> reconstructed window
        dec_W1; dec_b1
        dec_W2; dec_b2  % output layer (win_len * d_obs)
    end

    methods
        function obj = TrajVAE(d_obs, win_len, d_latent)
            if nargin < 3, d_latent = 8; end
            if nargin < 2, win_len = 16; end
            obj.d_obs = d_obs;
            obj.win_len = win_len;
            obj.d_latent = d_latent;
        end

        function obj = initialize(obj, seed)
            if nargin < 2, seed = 42; end
            rng(seed);
            D = obj.win_len * obj.d_obs;   % flattened window size
            H = 128;                        % hidden size
            Z = obj.d_latent;

            % Xavier init
            obj.enc_W1  = randn(H, D) * sqrt(2/D);
            obj.enc_b1  = zeros(H, 1);
            obj.enc_Wmu = randn(Z, H) * sqrt(2/H);
            obj.enc_bmu = zeros(Z, 1);
            obj.enc_Wlv = randn(Z, H) * sqrt(2/H);
            obj.enc_blv = zeros(Z, 1);

            obj.dec_W1 = randn(H, Z) * sqrt(2/Z);
            obj.dec_b1 = zeros(H, 1);
            obj.dec_W2 = randn(D, H) * sqrt(2/H);
            obj.dec_b2 = zeros(D, 1);
        end

        % ---- forward pass (single window, column vector D x 1) ----
        function [mu_z, logvar_z, z, x_hat, h_enc, h_dec] = forward(obj, x)
            h_enc = tanh(obj.enc_W1 * x + obj.enc_b1);
            mu_z    = obj.enc_Wmu * h_enc + obj.enc_bmu;
            logvar_z = obj.enc_Wlv * h_enc + obj.enc_blv;
            % reparameterisation
            z = mu_z + exp(0.5 * logvar_z) .* randn(size(mu_z));
            h_dec = tanh(obj.dec_W1 * z + obj.dec_b1);
            x_hat = obj.dec_W2 * h_dec + obj.dec_b2;
        end

        % ---- ELBO for a single window (lower = worse) ----
        function [elbo, recon, kl] = compute_elbo(obj, x)
            [mu_z, logvar_z, ~, x_hat] = obj.forward(x);
            recon = -0.5 * sum((x - x_hat).^2);          % log p(x|z) up to const
            kl    = -0.5 * sum(1 + logvar_z - mu_z.^2 - exp(logvar_z));
            elbo  = recon - kl;
        end

        % ---- deterministic ELBO (use mean, no sampling noise) ----
        function [elbo, recon, kl] = compute_elbo_det(obj, x)
            h_enc = tanh(obj.enc_W1 * x + obj.enc_b1);
            mu_z    = obj.enc_Wmu * h_enc + obj.enc_bmu;
            logvar_z = obj.enc_Wlv * h_enc + obj.enc_blv;
            h_dec = tanh(obj.dec_W1 * mu_z + obj.dec_b1);
            x_hat = obj.dec_W2 * h_dec + obj.dec_b2;
            recon = -0.5 * sum((x - x_hat).^2);
            kl    = -0.5 * sum(1 + logvar_z - mu_z.^2 - exp(logvar_z));
            elbo  = recon - kl;
        end

        % ---- training ----
        function obj = train(obj, Y_data, n_epochs, lr, batch_size)
            if nargin < 5, batch_size = 64; end
            if nargin < 4, lr = 1e-3; end
            if nargin < 3, n_epochs = 200; end

            if isempty(obj.enc_W1), obj = obj.initialize(); end

            % Build sliding-window dataset  (N_win x D)
            N = size(Y_data, 1);
            L = obj.win_len;
            D = L * obj.d_obs;
            n_win = N - L + 1;
            X = zeros(D, n_win);
            for i = 1:n_win
                X(:, i) = reshape(Y_data(i:i+L-1, :)', [], 1);
            end

            fprintf('TrajVAE training: %d windows, D=%d, Z=%d\n', n_win, D, obj.d_latent);

            for epoch = 1:n_epochs
                idx = randperm(n_win);
                epoch_loss = 0;
                n_batches = 0;

                for b = 1:batch_size:n_win
                    bi = idx(b:min(b+batch_size-1, n_win));
                    Xb = X(:, bi);
                    Nb = length(bi);

                    % --- accumulate gradients over mini-batch ---
                    [grads, loss_batch] = obj.batch_gradients(Xb);

                    % --- SGD update ---
                    obj.enc_W1  = obj.enc_W1  - lr * grads.enc_W1;
                    obj.enc_b1  = obj.enc_b1  - lr * grads.enc_b1;
                    obj.enc_Wmu = obj.enc_Wmu - lr * grads.enc_Wmu;
                    obj.enc_bmu = obj.enc_bmu - lr * grads.enc_bmu;
                    obj.enc_Wlv = obj.enc_Wlv - lr * grads.enc_Wlv;
                    obj.enc_blv = obj.enc_blv - lr * grads.enc_blv;
                    obj.dec_W1  = obj.dec_W1  - lr * grads.dec_W1;
                    obj.dec_b1  = obj.dec_b1  - lr * grads.dec_b1;
                    obj.dec_W2  = obj.dec_W2  - lr * grads.dec_W2;
                    obj.dec_b2  = obj.dec_b2  - lr * grads.dec_b2;

                    epoch_loss = epoch_loss + loss_batch;
                    n_batches = n_batches + 1;
                end

                if mod(epoch, 50) == 0 || epoch == 1
                    fprintf('  Epoch %d/%d  loss %.4f\n', epoch, n_epochs, epoch_loss / n_batches);
                end
            end
            fprintf('TrajVAE training complete.\n');
        end

        % ---- mini-batch gradient (backprop) ----
        function [grads, loss] = batch_gradients(obj, Xb)
            Nb = size(Xb, 2);
            D  = size(Xb, 1);
            H  = size(obj.enc_W1, 1);
            Z  = obj.d_latent;

            % init gradient accumulators
            fn = fieldnames(obj);
            grads = struct();
            param_names = {'enc_W1','enc_b1','enc_Wmu','enc_bmu','enc_Wlv','enc_blv',...
                           'dec_W1','dec_b1','dec_W2','dec_b2'};
            for k = 1:length(param_names)
                grads.(param_names{k}) = zeros(size(obj.(param_names{k})));
            end
            loss = 0;

            for i = 1:Nb
                x = Xb(:, i);

                % --- forward ---
                pre_enc = obj.enc_W1 * x + obj.enc_b1;
                h_enc   = tanh(pre_enc);
                mu_z    = obj.enc_Wmu * h_enc + obj.enc_bmu;
                logvar_z = obj.enc_Wlv * h_enc + obj.enc_blv;
                eps     = randn(Z, 1);
                z       = mu_z + exp(0.5 * logvar_z) .* eps;
                pre_dec = obj.dec_W1 * z + obj.dec_b1;
                h_dec   = tanh(pre_dec);
                x_hat   = obj.dec_W2 * h_dec + obj.dec_b2;

                % --- loss ---
                recon_err = x - x_hat;
                recon_loss = 0.5 * sum(recon_err.^2);
                kl = -0.5 * sum(1 + logvar_z - mu_z.^2 - exp(logvar_z));
                loss = loss + (recon_loss + kl);

                % --- backward: decoder ---
                dx_hat = -recon_err;                        % d(recon)/d(x_hat)
                grads.dec_W2 = grads.dec_W2 + dx_hat * h_dec';
                grads.dec_b2 = grads.dec_b2 + dx_hat;
                dh_dec = obj.dec_W2' * dx_hat;
                dpre_dec = dh_dec .* (1 - h_dec.^2);
                grads.dec_W1 = grads.dec_W1 + dpre_dec * z';
                grads.dec_b1 = grads.dec_b1 + dpre_dec;

                % --- backward: reparameterisation -> encoder ---
                dz = obj.dec_W1' * dpre_dec;
                dmu_z    = dz + mu_z;                       % + KL grad
                dlogvar_z = dz .* (0.5 * exp(0.5 * logvar_z) .* eps) ...
                            + 0.5 * (exp(logvar_z) - 1);   % + KL grad

                grads.enc_Wmu = grads.enc_Wmu + dmu_z * h_enc';
                grads.enc_bmu = grads.enc_bmu + dmu_z;
                grads.enc_Wlv = grads.enc_Wlv + dlogvar_z * h_enc';
                grads.enc_blv = grads.enc_blv + dlogvar_z;

                dh_enc = obj.enc_Wmu' * dmu_z + obj.enc_Wlv' * dlogvar_z;
                dpre_enc = dh_enc .* (1 - h_enc.^2);
                grads.enc_W1 = grads.enc_W1 + dpre_enc * x';
                grads.enc_b1 = grads.enc_b1 + dpre_enc;
            end

            % average
            for k = 1:length(param_names)
                grads.(param_names{k}) = grads.(param_names{k}) / Nb;
            end
            loss = loss / Nb;
        end
    end
end
