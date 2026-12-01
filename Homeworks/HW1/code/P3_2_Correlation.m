%% Problem 3.2 (Soderstrom Ch. 3 - Correlation Analysis): Weighting Sequence h(k)
% System: y(t) - 1.5*y(t-1) + 0.7*y(t-2) = 1.0*u(t-1) + 0.5*u(t-2) + e(t)
% Course: System Identification (Fall 1405 / 2026) - Dr. Hamid Khaloozadeh
% Institution: K. N. Toosi University of Technology (KNTU)
% Script: Homeworks/HW1/code/P3_2_Correlation.m

clear; clc; close all;
rng(42); % Reproducibility seed

%% 1. System Definition & Horizon Justification
a_sys = [1, -1.5, 0.7];        % Stable poles: 0.75 +- j0.3708 (|p| = 0.8367)
b_sys = [0, 1.0, 0.5];         % Numerator B(q^-1) = q^-1 + 0.5*q^-2

M = 30;                        % Truncation length of weighting sequence h(1)...h(M)
                               % Justified since |p|^30 = 0.8367^30 ~ 0.0047 << 1
N = 2000;                      % Sample horizon N >> M for correlation convergence

% True weighting sequence h(1)...h(M) and true step response s(1)...s(M)
h_imp_full = filter(b_sys, a_sys, [1; zeros(M, 1)]);
h_true = h_imp_full(2:M+1);    % h(1), h(2), ..., h(M)
s_true = cumsum(h_true);       % True step response s(1), ..., s(M)

%% 2. Part (a): Correlation Analysis with Unit Step Input u(t) = 1
lam2_nom = 0.05;               % Nominal white noise variance
u_step   = ones(N, 1);         % Unit step input (PE of order 1 only!)
e_step   = sqrt(lam2_nom) * randn(N, 1);
y_step   = filter(b_sys, a_sys, u_step) + filter(1, a_sys, e_step);

% Sample autocorrelation R_u(0)...R_u(M-1) and cross-correlation R_yu(1)...R_yu(M)
Ru_step  = zeros(M, 1);
Ryu_step = zeros(M, 1);
for tau = 0:M-1
    Ru_step(tau+1) = mean(u_step(tau+1:N) .* u_step(1:N-tau));
end
for tau = 1:M
    Ryu_step(tau) = mean(y_step(tau+1:N) .* u_step(1:N-tau));
end

R_mat_step = toeplitz(Ru_step);
cond_step  = cond(R_mat_step); % Condition number (ill-conditioned / near singular!)
% Regularized pseudo-inverse / backslash to observe numerical instability
warning('off', 'MATLAB:nearlySingularMatrix');
h_hat_step = R_mat_step \ Ryu_step;
warning('on', 'MATLAB:nearlySingularMatrix');

%% 3. Part (b): Correlation Analysis with White Noise Input u(t) ~ N(0, 1)
% Compare two output noise variances: low (lam^2 = 0.05) and high (lam^2 = 1.0)
sigma_u2  = 1.0;
u_wn      = sqrt(sigma_u2) * randn(N, 1);

lam2_high = 1.00;
e_wn_low  = sqrt(lam2_nom)  * randn(N, 1);
e_wn_high = sqrt(lam2_high) * randn(N, 1);

y_wn_low  = filter(b_sys, a_sys, u_wn) + filter(1, a_sys, e_wn_low);
y_wn_high = filter(b_sys, a_sys, u_wn) + filter(1, a_sys, e_wn_high);

% Sample autocorrelation & cross-correlation for white noise input
Ru_wn       = zeros(M, 1);
Ryu_wn_low  = zeros(M, 1);
Ryu_wn_high = zeros(M, 1);
for tau = 0:M-1
    Ru_wn(tau+1) = mean(u_wn(tau+1:N) .* u_wn(1:N-tau));
end
for tau = 1:M
    Ryu_wn_low(tau)  = mean(y_wn_low(tau+1:N)  .* u_wn(1:N-tau));
    Ryu_wn_high(tau) = mean(y_wn_high(tau+1:N) .* u_wn(1:N-tau));
end

R_mat_wn   = toeplitz(Ru_wn);
cond_wn    = cond(R_mat_wn);   % Well-conditioned (~ 1.2)

% Wiener-Hopf solution: h_hat = R_u^-1 * r_yu (and direct simplified R_yu / R_u(0))
h_hat_wn_low  = R_mat_wn \ Ryu_wn_low;
h_hat_wn_high = R_mat_wn \ Ryu_wn_high;
h_hat_wn_diag = Ryu_wn_low / Ru_wn(1); % Simplified white-noise formula

%% 4. Part (d): Step Responses Reconstructed from Estimated Models
s_hat_step    = cumsum(h_hat_step);
s_hat_wn_low  = cumsum(h_hat_wn_low);
s_hat_wn_high = cumsum(h_hat_wn_high);

%% 5. Quantitative Metrics Summary
calc_fit   = @(y_t, y_e) 100 * (1 - norm(y_t - y_e) / norm(y_t - mean(y_t)));
calc_nrmse = @(y_t, y_e) norm(y_t - y_e) / norm(y_t - mean(y_t));

fprintf('===================================================================================\n');
fprintf('  Method / Input Scenario               | cond(R_u) | h(k) Fit%% | Step Fit%% | Step NRMSE\n');
fprintf('===================================================================================\n');
fprintf('  (a) Unit Step Input (lam^2=0.05)      | %9.2e | %8.2f%% | %8.2f%% | %10.4f\n', ...
    cond_step, calc_fit(h_true, h_hat_step), calc_fit(s_true, s_hat_step), calc_nrmse(s_true, s_hat_step));
fprintf('  (b1) White Noise u(t), lam^2=0.05     | %9.2f | %8.2f%% | %8.2f%% | %10.4f\n', ...
    cond_wn, calc_fit(h_true, h_hat_wn_low), calc_fit(s_true, s_hat_wn_low), calc_nrmse(s_true, s_hat_wn_low));
fprintf('  (b2) White Noise u(t), lam^2=1.00     | %9.2f | %8.2f%% | %8.2f%% | %10.4f\n', ...
    cond_wn, calc_fit(h_true, h_hat_wn_high), calc_fit(s_true, s_hat_wn_high), calc_nrmse(s_true, s_hat_wn_high));
fprintf('  (b3) White Noise Simplified (Ryu/Ru0) | %9.2f | %8.2f%% | %8.2f%% | %10.4f\n', ...
    1.0, calc_fit(h_true, h_hat_wn_diag), calc_fit(s_true, cumsum(h_hat_wn_diag)), calc_nrmse(s_true, cumsum(h_hat_wn_diag)));
fprintf('===================================================================================\n');

%% 6. Publication-Quality 2x2 Comparative Figure
k_idx = (1:M)';
fig = figure('Units', 'inches', 'Position', [0.8, 0.8, 8.2, 6.2], 'Color', 'w');

% Subplot 1: Part (a) Unit Step Input - Ill-Conditioned h_hat(k)
subplot(2,2,1);
stem(k_idx, h_true, 'k', 'LineWidth', 1.5, 'MarkerSize', 4); hold on;
plot(k_idx, h_hat_step, 'r--o', 'LineWidth', 1.2, 'MarkerSize', 4);
grid on; box on;
title('(a) Unit Step Input: Ill-Conditioned $\hat{h}(k)$', 'Interpreter', 'latex', 'FontSize', 10.5);
xlabel('Lag $k$', 'Interpreter', 'latex', 'FontSize', 9.5);
ylabel('$\hat{h}(k)$', 'Interpreter', 'latex', 'FontSize', 10);
legend({'True $h(k)$', 'Step Input $\hat{h}(k)$'}, 'Interpreter', 'latex', 'Location', 'northeast', 'FontSize', 8);

% Subplot 2: Part (b) White Noise Input - Noise Variance Sensitivity
subplot(2,2,2);
plot(k_idx, h_true, 'k-', 'LineWidth', 1.8); hold on;
plot(k_idx, h_hat_wn_low, 'b--o', 'LineWidth', 1.2, 'MarkerSize', 4);
plot(k_idx, h_hat_wn_high, 'm:s', 'LineWidth', 1.2, 'MarkerSize', 4);
grid on; box on;
title('(b) White Noise Input: $\hat{h}(k)$ vs. $\lambda^2$', 'Interpreter', 'latex', 'FontSize', 10.5);
xlabel('Lag $k$', 'Interpreter', 'latex', 'FontSize', 9.5);
ylabel('$\hat{h}(k)$', 'Interpreter', 'latex', 'FontSize', 10);
legend({'True $h(k)$', 'WN Input ($\lambda^2=0.05$)', 'WN Input ($\lambda^2=1.00$)'}, ...
       'Interpreter', 'latex', 'Location', 'northeast', 'FontSize', 7.5);

% Subplot 3: Part (c) Direct Comparison of h_hat(k) (Step vs. White Noise)
subplot(2,2,3);
plot(k_idx, h_true, 'k-', 'LineWidth', 1.8); hold on;
plot(k_idx, h_hat_wn_low, 'b--o', 'LineWidth', 1.2, 'MarkerSize', 4);
plot(k_idx, h_hat_wn_diag, 'g-.', 'LineWidth', 1.4);
grid on; box on;
title('(c) Wiener--Hopf vs. Simplified $\hat{R}_{yu}(k)/\hat{R}_u(0)$', 'Interpreter', 'latex', 'FontSize', 10);
xlabel('Lag $k$', 'Interpreter', 'latex', 'FontSize', 9.5);
ylabel('$\hat{h}(k)$', 'Interpreter', 'latex', 'FontSize', 10);
legend({'True $h(k)$', '$\hat{R}_u^{-1}\hat{r}_{yu}$', '$\hat{R}_{yu}(k)/\hat{R}_u(0)$'}, ...
       'Interpreter', 'latex', 'Location', 'northeast', 'FontSize', 7.5);

% Subplot 4: Part (d) Reconstructed Step Responses Comparison
subplot(2,2,4);
plot(k_idx, s_true, 'k-', 'LineWidth', 1.8); hold on;
plot(k_idx, s_hat_wn_low, 'b--o', 'LineWidth', 1.2, 'MarkerSize', 4);
plot(k_idx, s_hat_wn_high, 'm:s', 'LineWidth', 1.2, 'MarkerSize', 4);
plot(k_idx, s_hat_step, 'r-.', 'LineWidth', 1.3);
grid on; box on;
ylim([-5, 15]);
title('(d) Step Response Comparison $s(k)$ vs. $\hat{s}(k)$', 'Interpreter', 'latex', 'FontSize', 10.5);
xlabel('Sample $k$', 'Interpreter', 'latex', 'FontSize', 9.5);
ylabel('Step Response $\hat{s}(k)$', 'Interpreter', 'latex', 'FontSize', 10);
legend({'True $s(k)$', 'WN Model ($\lambda^2=0.05$)', 'WN Model ($\lambda^2=1.00$)', 'Step Model (Singular)'}, ...
       'Interpreter', 'latex', 'Location', 'southeast', 'FontSize', 7.2);

% Save PNG directly to E:\System-Identification-Fall-2026\Homeworks\HW1\results
script_path = mfilename('fullpath');
if ~isempty(script_path)
    res_dir = fullfile(fileparts(fileparts(script_path)), 'results');
else
    res_dir = 'E:\System-Identification-Fall-2026\Homeworks\HW1\results';
end

if ~exist(res_dir, 'dir')
    mkdir(res_dir);
end

out_file = fullfile(res_dir, 'P3_2_Correlation.png');
exportgraphics(fig, out_file, 'Resolution', 300);
fprintf('Saved PNG figure to: %s\n', out_file);