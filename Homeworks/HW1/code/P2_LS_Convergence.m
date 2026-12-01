%% Problem 2 (Soderstrom & Stoica 2.2): Convergence Rate of LS Estimator
% Non-stationary linear trend: y(t) = alpha * t + e(t)
% Course: System Identification (Fall 1405 / 2026) - Dr. Hamid Khaloozadeh
% Institution: K. N. Toosi University of Technology (KNTU)
% Script: Homeworks/HW1/code/P2_LS_Convergence.m

clear; clc; close all;
rng(42); % Set random seed for reproducibility

%% 1. Simulation Setup & Monte Carlo Parameters
alpha_true = 1.5;                                % True slope parameter alpha
lambda2    = 4.0;                                % White noise variance (sigma_e^2 = lambda^2)
N_vals     = unique(round(logspace(0.7, 3, 22))); % Sample sizes N from 5 to 1000
M          = 1000;                               % Number of Monte Carlo trials

% Preallocate arrays
var_exact = zeros(size(N_vals));
var_asymp = zeros(size(N_vals));
var_stat  = zeros(size(N_vals));
var_mc    = zeros(size(N_vals));
bias_mc   = zeros(size(N_vals));

%% 2. Analytical Formulas & Monte Carlo Simulation
for idx = 1:length(N_vals)
    N = N_vals(idx);
    t = (1:N)'; % Regressor vector phi(t) = t
    
    % Exact analytical variance: 6 * lambda^2 / (N * (N + 1) * (2*N + 1))
    var_exact(idx) = (6 * lambda2) / (N * (N + 1) * (2 * N + 1));
    
    % Asymptotic O(N^-3) approximation: 3 * lambda^2 / N^3
    var_asymp(idx) = (3 * lambda2) / (N^3);
    
    % Benchmark stationary O(N^-1) variance: lambda^2 / N
    var_stat(idx)  = lambda2 / N;
    
    % Monte Carlo simulation (M = 1000 independent realizations)
    E_mat = sqrt(lambda2) * randn(N, M);         % White noise realizations
    Y_mat = alpha_true * t + E_mat;              % Data matrix (N x M)
    
    % Least Squares estimator: alpha_hat = (t' * Y) / (t' * t)
    alpha_hat = (t' * Y_mat) / (t' * t);
    
    bias_mc(idx) = mean(alpha_hat) - alpha_true;
    var_mc(idx)  = var(alpha_hat, 1);            % Empirical variance across M trials
end

%% 3. Summary Table for Representative Sample Sizes
N_report = [5, 10, 20, 50, 100, 500, 1000];
fprintf('-----------------------------------------------------------------------------------------\n');
fprintf('  N   | Var Exact (Ana) | Var Monte Carlo | Var Asymp (3*lam^2/N^3) | Stationary (lam^2/N)\n');
fprintf('-----------------------------------------------------------------------------------------\n');
for k = 1:length(N_report)
    n_cur = N_report(k);
    i_m   = find(N_vals == n_cur, 1);
    fprintf('%5d | %15.4e | %15.4e | %23.4e | %20.4e\n', ...
        n_cur, var_exact(i_m), var_mc(i_m), var_asymp(i_m), var_stat(i_m));
end
fprintf('-----------------------------------------------------------------------------------------\n');

%% 4. Publication-Quality PNG Plot Export
fig = figure('Units', 'inches', 'Position', [1, 1, 7.5, 4.8], 'Color', 'w');

subplot(2,1,1);
loglog(N_vals, var_exact, 'b-', 'LineWidth', 1.8); hold on;
loglog(N_vals, var_mc, 'bo', 'MarkerSize', 5, 'LineWidth', 1.1);
loglog(N_vals, var_asymp, 'k--', 'LineWidth', 1.5);
loglog(N_vals, var_stat, 'r-.', 'LineWidth', 1.6);
grid on; box on;
ylabel('$\mathrm{var}(\hat{\alpha}_{\mathrm{LS}})$', 'Interpreter', 'latex', 'FontSize', 11);
title('Convergence Rate of LS Estimator: Non-Stationary $O(N^{-3})$ vs. Stationary $O(N^{-1})$', ...
      'Interpreter', 'latex', 'FontSize', 11.5);
legend({'Exact Variance $\frac{6\lambda^2}{N(N+1)(2N+1)}$', ...
        'Monte Carlo ($M=1000$)', ...
        'Asymptotic $3\lambda^2 / N^3$', ...
        'Stationary Benchmark $\lambda^2 / N$'}, ...
        'Interpreter', 'latex', 'Location', 'southwest', 'FontSize', 8.5);

subplot(2,1,2);
semilogx(N_vals, N_vals.^3 .* var_exact, 'b-', 'LineWidth', 1.8); hold on;
semilogx(N_vals, N_vals.^3 .* var_mc, 'gs', 'MarkerSize', 5, 'LineWidth', 1.1);
yline(3 * lambda2, 'm:', 'LineWidth', 1.5);
grid on; box on;
xlabel('Sample Size $N$ (log scale)', 'Interpreter', 'latex', 'FontSize', 11);
ylabel('$N^3 \cdot \mathrm{var}(\hat{\alpha}_{\mathrm{LS}})$', 'Interpreter', 'latex', 'FontSize', 11);
title('Normalized Variance Scaling ($N^3 \cdot \mathrm{var}(\hat{\alpha}_{\mathrm{LS}}) \to 3\lambda^2$)', ...
      'Interpreter', 'latex', 'FontSize', 11);
legend({'Exact Scaled Variance $\frac{6\lambda^2 N^2}{(N+1)(2N+1)}$', ...
        'Monte Carlo Scaled Variance', ...
        'Asymptotic Constant $3\lambda^2 = 12$'}, ...
        'Interpreter', 'latex', 'Location', 'southeast', 'FontSize', 8.5);

% Resolve exact results folder path: E:\System-Identification-Fall-2026\Homeworks\HW1\results
script_path = mfilename('fullpath');
if ~isempty(script_path)
    res_dir = fullfile(fileparts(fileparts(script_path)), 'results');
else
    res_dir = 'E:\System-Identification-Fall-2026\Homeworks\HW1\results';
end

if ~exist(res_dir, 'dir')
    mkdir(res_dir);
end

out_file = fullfile(res_dir, 'P2_LS_Convergence.png');
exportgraphics(fig, out_file, 'Resolution', 300);
fprintf('Saved PNG figure to: %s\n', out_file);