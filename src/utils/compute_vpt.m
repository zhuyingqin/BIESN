function vpt = compute_vpt(Y_pred, Y_true, threshold)
% Compute Valid Prediction Time (VPT)
% VPT is the number of steps until RMSE exceeds threshold
%
% Inputs:
%   Y_pred: predicted trajectory (n_steps x d)
%   Y_true: true trajectory (n_steps x d)
%   threshold: RMSE threshold
%
% Output:
%   vpt: number of valid prediction steps

if nargin < 3
    threshold = 0.5;
end

n_steps = size(Y_pred, 1);
rmse_per_step = sqrt(mean((Y_pred - Y_true).^2, 2));

% Find first step where RMSE exceeds threshold
exceed_idx = find(rmse_per_step > threshold, 1);

if isempty(exceed_idx)
    vpt = n_steps;  % All steps are valid
else
    vpt = exceed_idx - 1;
end

end
