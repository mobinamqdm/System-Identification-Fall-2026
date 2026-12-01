%% Problem 4 (Soderstrom Ch. 3 - Frequency Analysis): Basic vs. Refined Methods
% Continuous-Time System: G(s) = 10 / (s^2 + 2*s + 10)
% Course: System Identification (Fall 1405 / 2026) - Dr. Hamid Khaloozadeh
% Institution: K. N. Toosi University of Technology (KNTU)
% Script: Homeworks/HW1/code/P4_Frequency_Analysis.m

clear; clc; close all;
rng(42); % Reproducibility seed

%% 1. Continuous-Time System & Discretization (ZOH)
num_c = 10;
den_c = [1, 2, 10];            % wn = sqrt(10) = 3.1623 rad/s, zeta = 0.3162
sys_c = tf(num_c, den_c);

Ts = 0.05;                     % Sampling period (ws = 62.83 rad/s >> wn)
sys_d = c2d(sys_c, Ts, 'zoh');
[b_d, a_d] = tfdata(sys_d, 'v');

N = 2048;                      % Number of samples (power of 2 for FFT)
t = (0:N-1)' * Ts;

%% 2. PRBS Excitation & Noisy Output Simulation
% Generate Pseudo-Random Binary Sequence (PRBS) in {-1, +1}
u_prbs = sign(randn(N, 1));
u_prbs(u_prbs == 0) = 1;

% Output white noise e(t) ~ N(0, lambda^2)
lam2 = 0.05;
e = sqrt(lam2) * randn(N, 1);

% Simulate discrete-time output
y = filter(b_d, a_d, u_prbs) + e;

%% 3. True Frequency Response on Positive Frequency Grid
w_nyq = pi / Ts;               % Nyquist frequency = 31.4159 rad/s
n_fft = N;
w_grid = (0:n_fft/2 - 1)' * (2 * pi / (n_fft * Ts));
w_pos  = w_grid(2:end);        % Exclude DC (w = 0) for log-frequency Bode plots

[mag_c, phase_c] = bode(sys_c, w_pos);
mag_c   = squeeze(mag_c);
phase_c = squeeze(phase_c);
% Unwrap phase smoothly around 0 to -180 deg
phase_c = mod(phase_c + 180, 360) - 180;
phase_c = unwrap(deg2rad(phase_c)) * 180 / pi;

%% 4. Method A: Basic Frequency Analysis (ETFE = Y(w) / U(w))
U_fft = fft(u_prbs, n_fft);
Y_fft = fft(y, n_fft);

G_etfe_full = Y_fft ./ U_fft;
G_etfe = G_etfe_full(2:n_fft/2);

mag_etfe   = abs(G_etfe);
phase_etfe = unwrap(angle(G_etfe)) * 180 / pi;

%% 5. Method B: Refined Frequency Analysis (Blackman-Tukey Spectral Smoothing)
% Cross-spectral & Auto-spectral estimation with Hamming lag-window of width M
M_win = 80;                    % Optimal lag-window width balancing bias & variance
lags = (-M_win:M_win)';
win  = 0.54 + 0.46 * cos(pi * lags / M_win); % Symmetric Hamming window

% Sample cross-covariance R_yu(tau) and auto-covariance R_u(tau)
[Ryu_full, ~] = xcorr(y - mean(y), u_prbs - mean(u_prbs), M_win, 'biased');
[Ru_full,  ~] = xcorr(u_prbs - mean(u_prbs), u_prbs - mean(u_prbs), M_win, 'biased');

% Apply lag window
Ryu_win = Ryu_full .* win;
Ru_win  = Ru_full  .* win;

% Evaluate smoothed spectra Phi_yu(w) and Phi_u(w) on w_pos
exp_mat = exp(-1j * (w_pos * Ts) * lags.');
Phi_yu  = exp_mat * Ryu_win;
Phi_u   = exp_mat * Ru_win;

G_spa = Phi_yu ./ Phi_u;
mag_spa   = abs(G_spa);
phase_spa = unwrap(angle(G_spa)) * 180 / pi;

%% 6. Quantitative Error Metrics (Magnitude dB RMSE & Phase deg RMSE)
mag_c_db    = 20 * log10(mag_c);
mag_etfe_db = 20 * log10(mag_etfe);
mag_spa_db  = 20 * log10(mag_spa);

% Evaluate in primary dynamic band: w in [0.2, 20] rad/s
idx_band = (w_pos >= 0.2) & (w_pos <= 20.0);

rmse_mag_etfe = sqrt(mean((mag_c_db(idx_band) - mag_etfe_db(idx_band)).^2));
rmse_mag_spa  = sqrt(mean((mag_c_db(idx_band) - mag_spa_db(idx_band)).^2));

rmse_ph_etfe  = sqrt(mean((phase_c(idx_band) - phase_etfe(idx_band)).^2));
rmse_ph_spa   = sqrt(mean((phase_c(idx_band) - phase_spa(idx_band)).^2));

fit_mag_etfe = 100 * (1 - norm(mag_c(idx_band) - mag_etfe(idx_band)) / norm(mag_c(idx_band) - mean(mag_c(idx_band))));
fit_mag_spa  = 100 * (1 - norm(mag_c(idx_band) - mag_spa(idx_band))  / norm(mag_c(idx_band) - mean(mag_c(idx_band))));

fprintf('=========================================================================\n');
fprintf('  Frequency Analysis Method     | Mag Fit%% | Mag RMSE (dB) | Phase RMSE (deg)\n');
fprintf('=========================================================================\n');
fprintf('  Basic Method (ETFE)           | %7.2f%% | %13.4f | %16.4f\n', ...
    fit_mag_etfe, rmse_mag_etfe, rmse_ph_etfe);
fprintf('  Refined Method (SPA, M = %d)  | %7.2f%% | %13.4f | %16.4f\n', ...
    M_win, fit_mag_spa, rmse_mag_spa, rmse_ph_spa);
fprintf('=========================================================================\n');

%% 7. Publication-Quality Bode Diagram (Magnitude & Phase)
fig = figure('Units', 'inches', 'Position', [0.8, 0.8, 8.2, 6.0], 'Color', 'w');

% Subplot 1: Bode Magnitude (dB)
subplot(2,1,1);
semilogx(w_pos, mag_etfe_db, 'Color', [0.75, 0.78, 0.85], 'LineWidth', 0.9); hold on;
semilogx(w_pos, mag_c_db, 'k-', 'LineWidth', 2.0);
semilogx(w_pos, mag_spa_db, 'b--', 'LineWidth', 1.8);
xline(sqrt(10), 'r:', 'LineWidth', 1.2);
grid on; box on;
xlim([0.1, w_nyq]);
ylim([-45, 15]);
ylabel('Magnitude (dB)', 'Interpreter', 'latex', 'FontSize', 10.5);
title('Bode Diagram: Basic Frequency Analysis (ETFE) vs. Refined Spectral Analysis', ...
      'Interpreter', 'latex', 'FontSize', 11);
legend({'Basic Method (ETFE)', 'True Continuous $G(j\omega)$', ...
        sprintf('Refined Method (Hamming, $M=%d$)', M_win), 'Natural Freq. $\omega_n = 3.16$ rad/s'}, ...
       'Interpreter', 'latex', 'Location', 'southwest', 'FontSize', 8);

% Subplot 2: Bode Phase (degrees)
subplot(2,1,2);
semilogx(w_pos, phase_etfe, 'Color', [0.75, 0.78, 0.85], 'LineWidth', 0.9); hold on;
semilogx(w_pos, phase_c, 'k-', 'LineWidth', 2.0);
semilogx(w_pos, phase_spa, 'b--', 'LineWidth', 1.8);
xline(sqrt(10), 'r:', 'LineWidth', 1.2);
grid on; box on;
xlim([0.1, w_nyq]);
ylim([-210, 20]);
xlabel('Frequency $\omega$ (rad/s)', 'Interpreter', 'latex', 'FontSize', 10.5);
ylabel('Phase (deg)', 'Interpreter', 'latex', 'FontSize', 10.5);
legend({'Basic Method (ETFE)', 'True Continuous $G(j\omega)$', ...
        sprintf('Refined Method (Hamming, $M=%d$)', M_win), 'Natural Freq. $\omega_n = 3.16$ rad/s'}, ...
       'Interpreter', 'latex', 'Location', 'southwest', 'FontSize', 8);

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

out_file = fullfile(res_dir, 'P4_Frequency_Analysis.png');
exportgraphics(fig, out_file, 'Resolution', 300);
fprintf('Saved PNG figure to: %s\n', out_file);