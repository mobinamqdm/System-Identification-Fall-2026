%% Problem 1 (Soderstrom & Stoica 2.1): Bias, Variance, and MSE Comparison
% Course: System Identification (Fall 1405 / 2026) - Dr. Hamid Khaloozadeh
% Institution: K. N. Toosi University of Technology (KNTU)
% Script: Homeworks/HW1/code/P1_Bias_Variance_MSE.m

clear; clc; close all;
rng(42); % Set random seed for reproducibility

%% 1. Problem Setup & Monte Carlo Parameters
theta_true = 2.5;                               % Arbitrary true scalar parameter theta
N_vals     = unique(round(logspace(0, 3, 25))); % Sample sizes N from 1 to 1000
M          = 1000;                              % Number of Monte Carlo realizations

% Preallocate analytical and empirical arrays
mse1_ana  = zeros(size(N_vals));
mse2_ana  = zeros(size(N_vals));
mse1_emp  = zeros(size(N_vals));
mse2_emp  = zeros(size(N_vals));
bias1_emp = zeros(size(N_vals));
var1_emp  = zeros(size(N_vals));

%% 2. Analytical Computation & Monte Carlo Simulation
for idx = 1:length(N_vals)
    N = N_vals(idx);
    
    % Analytical formulas (Soderstrom Problem 2.1)
    bias1 = 1 / N;
    var1  = 1 / N;
    mse1_ana(idx) = var1 + bias1^2;     % 1/N + 1/N^2
    
    bias2 = 0;
    var2  = 3 / N;
    mse2_ana(idx) = var2 + bias2^2;     % 3/N
    
    % Monte Carlo realization of estimators matching exact moments:
    % theta_hat_1 ~ N(theta + 1/N, 1/N)
    % theta_hat_2 ~ N(theta, 3/N)
    theta1_hat = (theta_true + bias1) + sqrt(var1) * randn(M, 1);
    theta2_hat = (theta_true + bias2) + sqrt(var2) * randn(M, 1);
    
    % Empirical statistics across M trials
    mse1_emp(idx)  = mean((theta1_hat - theta_true).^2);
    mse2_emp(idx)  = mean((theta2_hat - theta_true).^2);
    bias1_emp(idx) = mean(theta1_hat) - theta_true;
    var1_emp(idx)  = var(theta1_hat, 1);
end

%% 3. Summary Table for Representative Sample Sizes
N_report = [1, 2, 5, 10, 50, 100, 1000];
fprintf('---------------------------------------------------------------------------------\n');
fprintf('  N   | MSE1 (Ana) | MSE1 (MC)  | MSE2 (Ana) | MSE2 (MC)  | Ratio MSE2/MSE1\n');
fprintf('---------------------------------------------------------------------------------\n');
for k = 1:length(N_report)
    n_cur = N_report(k);
    i_m   = find(N_vals == n_cur, 1);
    ratio = mse2_ana(i_m) / mse1_ana(i_m);
    fprintf('%5d | %10.5f | %10.5f | %10.5f | %10.5f | %10.4f\n', ...
        n_cur, mse1_ana(i_m), mse1_emp(i_m), mse2_ana(i_m), mse2_emp(i_m), ratio);
end
fprintf('---------------------------------------------------------------------------------\n');

%% 4. Publication-Quality PNG Plot Export
fig = figure('Units', 'inches', 'Position', [1, 1, 7.5, 4.8], 'Color', 'w');

subplot(2,1,1);
loglog(N_vals, mse1_ana, 'b-', 'LineWidth', 1.8); hold on;
loglog(N_vals, mse1_emp, 'bo', 'MarkerSize', 5, 'LineWidth', 1.1);
loglog(N_vals, mse2_ana, 'r--', 'LineWidth', 1.8);
loglog(N_vals, mse2_emp, 'rs', 'MarkerSize', 5, 'LineWidth', 1.1);
grid on; box on;
ylabel('$\mathrm{MSE}(\hat{\theta}_i)$', 'Interpreter', 'latex', 'FontSize', 11);
title('Analytical vs. Monte Carlo ($M=1000$) MSE Comparison', 'Interpreter', 'latex', 'FontSize', 12);
legend({'$\hat{\theta}_1$ Analytical ($1/N + 1/N^2$)', ...
        '$\hat{\theta}_1$ Monte Carlo', ...
        '$\hat{\theta}_2$ Analytical ($3/N$)', ...
        '$\hat{\theta}_2$ Monte Carlo'}, ...
        'Interpreter', 'latex', 'Location', 'southwest', 'FontSize', 9);

subplot(2,1,2);
semilogx(N_vals, mse2_ana ./ mse1_ana, 'k-', 'LineWidth', 1.8); hold on;
semilogx(N_vals, mse2_emp ./ mse1_emp, 'gd', 'MarkerSize', 5, 'LineWidth', 1.1);
yline(3.0, 'm:', 'LineWidth', 1.4);
yline(1.0, 'Color', [0.5 0.5 0.5], 'LineStyle', '--');
grid on; box on;
xlabel('Sample Size $N$ (log scale)', 'Interpreter', 'latex', 'FontSize', 11);
ylabel('$\mathrm{MSE}(\hat{\theta}_2) / \mathrm{MSE}(\hat{\theta}_1)$', 'Interpreter', 'latex', 'FontSize', 11);
title('Relative Efficiency Ratio Across Sample Size $N$', 'Interpreter', 'latex', 'FontSize', 11);
legend({'Analytical Ratio $\frac{3N}{N+1}$', 'Monte Carlo Ratio', 'Asymptotic Limit ($3.0$)', 'Break-even ($1.0$)'}, ...
       'Interpreter', 'latex', 'Location', 'southeast', 'FontSize', 9);

% Resolve exact results folder path: E:\System-Identification-Fall-2026\Homeworks\HW1\results
script_path = mfilename('fullpath');
if ~isempty(script_path)
    % Resolves relative to .../Homeworks/HW1/code/ -> .../Homeworks/HW1/results
    res_dir = fullfile(fileparts(fileparts(script_path)), 'results');
else
    % Fallback if run via Evaluate Selection (F9) instead of Run (F5)
    res_dir = 'E:\System-Identification-Fall-2026\Homeworks\HW1\results';
end

if ~exist(res_dir, 'dir')
    mkdir(res_dir);
end

out_file = fullfile(res_dir, 'P1_Bias_Variance_MSE.png');
exportgraphics(fig, out_file, 'Resolution', 300);
fprintf('Saved PNG figure to: %s\n', out_file);