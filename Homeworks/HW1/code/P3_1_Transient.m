%% Problem 3.1 (Soderstrom Ch. 3 - Transient Analysis): Impulse & Step Response
% System: y(t) + a1*y(t-1) + a2*y(t-2) = b1*u(t-1) + b2*u(t-2) + e(t)
% Course: System Identification (Fall 1405 / 2026) - Dr. Hamid Khaloozadeh
% Institution: K. N. Toosi University of Technology (KNTU)
% Script: Homeworks/HW1/code/P3_1_Transient.m

clear; clc; close all;
rng(42); % Reproducibility seed

%% 1. System Parameters & Simulation Horizon Justification
% Stable second-order system: poles at 0.75 +- j*0.3708 (|p| = 0.8367 < 1)
% Settling time (~2% criterion): t_s ~ -4 / ln(0.8367) ~ 23 samples -> choose N = 60
a_stab = [1, -1.5, 0.7];
b_sys  = [0, 1.0, 0.5];       % B(q^-1) = 1.0*q^-1 + 0.5*q^-2
N_stab = 60;                  % Horizon for stable system
t_stab = (0:N_stab-1)';

% Unstable second-order system: poles at p1 = 1.2 (>1) and p2 = 0.9 (<1)
a_unst = [1, -2.1, 1.08];
N_unst = 30;                  % Shorter horizon before numerical overflow
t_unst = (0:N_unst-1)';

% True noise-free impulse and step responses
h_true_stab = filter(b_sys, a_stab, [1; zeros(N_stab-1, 1)]);
s_true_stab = filter(b_sys, a_stab, ones(N_stab, 1));

h_true_unst = filter(b_sys, a_unst, [1; zeros(N_unst-1, 1)]);
s_true_unst = filter(b_sys, a_unst, ones(N_unst, 1));

%% 2. Noise Scenarios (Low White, High White, Colored Noise)
lam2_low  = 0.01;             % Low noise variance (high SNR)
lam2_high = 0.50;             % High noise variance (low SNR)

% White noise realizations
e_low_stab  = sqrt(lam2_low)  * randn(N_stab, 1);
e_high_stab = sqrt(lam2_high) * randn(N_stab, 1);
e_low_unst  = sqrt(lam2_low)  * randn(N_unst, 1);

% Colored noise realization: e_col(t) = 1 / (1 - 0.85*q^-1) * w(t)
% Scaled so innovation variance is comparable, showing strong temporal correlation
w_col       = sqrt(lam2_low) * randn(N_stab, 1);
e_col_stab  = filter(1, [1, -0.85], w_col);

%% 3. Part (a): Impulse Input Analysis (u(t) = alpha * delta(t), alpha = 1)
alpha_imp = 1.0;
u_imp_stab = [alpha_imp; zeros(N_stab-1, 1)];
u_imp_unst = [alpha_imp; zeros(N_unst-1, 1)];

% Estimated impulse responses h_hat(t) = y(t) / alpha
h_est_low   = filter(b_sys, a_stab, u_imp_stab) + filter(1, a_stab, e_low_stab);
h_est_high  = filter(b_sys, a_stab, u_imp_stab) + filter(1, a_stab, e_high_stab);
h_est_col   = filter(b_sys, a_stab, u_imp_stab) + filter(1, a_stab, e_col_stab);
h_est_unst  = filter(b_sys, a_unst, u_imp_unst) + filter(1, a_unst, e_low_unst);

%% 4. Part (b): Step Input Analysis (u(t) = alpha * 1(t), alpha = 1)
alpha_step = 1.0;
u_step_stab = alpha_step * ones(N_stab, 1);
u_step_unst = alpha_step * ones(N_unst, 1);

% Estimated step responses s_hat(t) = y(t) / alpha
s_est_low   = filter(b_sys, a_stab, u_step_stab) + filter(1, a_stab, e_low_stab);
s_est_high  = filter(b_sys, a_stab, u_step_stab) + filter(1, a_stab, e_high_stab);
s_est_col   = filter(b_sys, a_stab, u_step_stab) + filter(1, a_stab, e_col_stab);
s_est_unst  = filter(b_sys, a_unst, u_step_unst) + filter(1, a_unst, e_low_unst);

% Differentiated impulse response from step: h_hat_diff(t) = s_hat(t) - s_hat(t-1)
h_from_step_low  = [s_est_low(1); diff(s_est_low)];
h_from_step_high = [s_est_high(1); diff(s_est_high)];

%% 5. Quantitative Metrics (Fit % and NRMSE)
calc_fit = @(y_true, y_est) 100 * (1 - norm(y_true - y_est) / norm(y_true - mean(y_true)));
calc_nrmse = @(y_true, y_est) norm(y_true - y_est) / norm(y_true - mean(y_true));

fprintf('=========================================================================\n');
fprintf('  Case / Scenario                     | Impulse Fit%% | Step Fit%% | Step NRMSE\n');
fprintf('=========================================================================\n');
fprintf('  Stable, Low White Noise (lam^2=0.01)| %11.2f%% | %8.2f%% | %10.4f\n', ...
    calc_fit(h_true_stab, h_est_low), calc_fit(s_true_stab, s_est_low), calc_nrmse(s_true_stab, s_est_low));
fprintf('  Stable, High White Noise (lam^2=0.5)| %11.2f%% | %8.2f%% | %10.4f\n', ...
    calc_fit(h_true_stab, h_est_high), calc_fit(s_true_stab, s_est_high), calc_nrmse(s_true_stab, s_est_high));
fprintf('  Stable, Colored Noise (a_e=-0.85)   | %11.2f%% | %8.2f%% | %10.4f\n', ...
    calc_fit(h_true_stab, h_est_col), calc_fit(s_true_stab, s_est_col), calc_nrmse(s_true_stab, s_est_col));
fprintf('  Unstable System (p1=1.2, lam^2=0.01)| %11.2f%% | %8.2f%% | %10.4f\n', ...
    calc_fit(h_true_unst, h_est_unst), calc_fit(s_true_unst, s_est_unst), calc_nrmse(s_true_unst, s_est_unst));
fprintf('=========================================================================\n');

%% 6. Publication-Quality 2x2 Comparative Figure
fig = figure('Units', 'inches', 'Position', [0.8, 0.8, 8.2, 6.2], 'Color', 'w');

% Subplot 1: Impulse Response - Noise Variance Comparison (Stable)
subplot(2,2,1);
plot(t_stab, h_true_stab, 'k-', 'LineWidth', 1.8); hold on;
plot(t_stab, h_est_low, 'b--o', 'MarkerSize', 3.5, 'LineWidth', 1.1);
plot(t_stab, h_est_high, 'r:', 'LineWidth', 1.4);
grid on; box on;
title('(a1) Impulse Response: Noise Variance', 'Interpreter', 'latex', 'FontSize', 10.5);
xlabel('Sample $t$', 'Interpreter', 'latex', 'FontSize', 9.5);
ylabel('$\hat{h}(t)$', 'Interpreter', 'latex', 'FontSize', 10);
legend({'True $h(t)$', 'Low Noise ($\lambda^2=0.01$)', 'High Noise ($\lambda^2=0.5$)'}, ...
       'Interpreter', 'latex', 'Location', 'northeast', 'FontSize', 7.5);

% Subplot 2: Impulse Response - Colored Noise vs. Unstable System
subplot(2,2,2);
yyaxis left;
plot(t_stab, h_true_stab, 'k-', 'LineWidth', 1.6); hold on;
plot(t_stab, h_est_col, 'm-.', 'LineWidth', 1.4);
ylabel('Stable $\hat{h}(t)$ (Colored Noise)', 'Interpreter', 'latex', 'FontSize', 9);
yyaxis right;
plot(t_unst, h_est_unst, 'g-s', 'MarkerSize', 3.5, 'LineWidth', 1.2);
ylabel('Unstable $\hat{h}(t)$ ($p_1=1.2$)', 'Interpreter', 'latex', 'FontSize', 9);
grid on; box on;
title('(a2) Impulse: Colored Noise \& Unstable', 'Interpreter', 'latex', 'FontSize', 10.5);
xlabel('Sample $t$', 'Interpreter', 'latex', 'FontSize', 9.5);
legend({'True Stable $h(t)$', 'Colored Noise', 'Unstable ($p_1=1.2$)'}, ...
       'Interpreter', 'latex', 'Location', 'northwest', 'FontSize', 7.5);

% Subplot 3: Step Response - Noise Variance & Colored Noise (Stable)
subplot(2,2,3);
plot(t_stab, s_true_stab, 'k-', 'LineWidth', 1.8); hold on;
plot(t_stab, s_est_low, 'b--o', 'MarkerSize', 3.5, 'LineWidth', 1.1);
plot(t_stab, s_est_high, 'r:', 'LineWidth', 1.4);
plot(t_stab, s_est_col, 'm-.', 'LineWidth', 1.4);
yline(sum(b_sys)/sum(a_stab), 'Color', [0.4 0.4 0.4], 'LineStyle', '--');
grid on; box on;
title('(b1) Step Response: Noise Effects (Stable)', 'Interpreter', 'latex', 'FontSize', 10.5);
xlabel('Sample $t$', 'Interpreter', 'latex', 'FontSize', 9.5);
ylabel('$\hat{s}(t)$', 'Interpreter', 'latex', 'FontSize', 10);
legend({'True $s(t)$', 'Low White ($\lambda^2=0.01$)', 'High White ($\lambda^2=0.5$)', 'Colored Noise', 'DC Gain $G(1)=7.5$'}, ...
       'Interpreter', 'latex', 'Location', 'southeast', 'FontSize', 7.2);

% Subplot 4: Step Response - Unstable System Divergence
subplot(2,2,4);
plot(t_unst, s_true_unst, 'k-', 'LineWidth', 1.8); hold on;
plot(t_unst, s_est_unst, 'r--o', 'MarkerSize', 4, 'LineWidth', 1.2);
grid on; box on;
title('(b2) Step Response: Unstable System ($p_1=1.2$)', 'Interpreter', 'latex', 'FontSize', 10.5);
xlabel('Sample $t$', 'Interpreter', 'latex', 'FontSize', 9.5);
ylabel('$\hat{s}(t)$', 'Interpreter', 'latex', 'FontSize', 10);
legend({'True Unstable $s(t)$', 'Estimated $\hat{s}(t)$'}, ...
       'Interpreter', 'latex', 'Location', 'northwest', 'FontSize', 8);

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

out_file = fullfile(res_dir, 'P3_1_Transient.png');
exportgraphics(fig, out_file, 'Resolution', 300);
fprintf('Saved PNG figure to: %s\n', out_file);