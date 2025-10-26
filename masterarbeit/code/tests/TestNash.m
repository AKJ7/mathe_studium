ResetEnv(); % Clear stored variables from environment

%% Variables initialization 
epsilon_lin = 1E-12; % Convergence tolerance of the Semismooth algorithm
u1 = 5; % Actual solution of $u_1$
u2 = 9; % Actual solution of $u_2$

%% Assemble components for the semismooth algorithm
S1 = [- 2, -8/3]; % $S1$ is built from the coefficient of the derivate of $F1$
S2 = [-5/4, - 2]; % $S2$ is build from the coefficient of the derivate of $F2$
b1 = [-34]; % $b1$ is built from the right side of the coefficient of the derivate of $F1$ 
b2 = [-24.25]; % $b2$ is built from the right side of the coefficient of the derivate of $F2$

%% Assemble Semismooth Newton components and prepare algorithm
[m_star, ~] = size(S1); % Get m^* value
m_hash = 2 * m_star; % Get m^# value
A = [S1;
    S2]; % $\mathbb{A}$ component of the algebraic formulation 
B = [-1 0;
     0 -1;
     1 0;
     0 1]'; % $\mathbb{B}$ component of the algebraic formulation 
E = [A, B]; % $\mathbb{E}$ component of the algebraic formulation
phi_h = [-10; -10; 0; 0];
F1 = b1 - zeros(m_star, 1); % $F_1$ component of the algebraic formulation
F2 = b2 - zeros(m_star, 1); % $F_2$ component of the algebraic formulation
F = [F1; F2]; % $F$ component of the algebraic formulation
semismoothAlgorithm = SemismoothNewton(F, E, B, phi_h, epsilon_lin); % Initialize Semismooth algorithm
addlistener(semismoothAlgorithm, "stepCompleted", @(src, data) fprintf("Iteration: %d, Residual: %e\n", data.currentIteration, data.residual)); % Register listener to store results of the Semismooth algorithm

%% Perform Semismooth optimization algorithm and plot solutions
x_h0 = rand(m_hash + m_star + 3, 1); % Initial value
x_h = semismoothAlgorithm.optimize(x_h0); % Run optimization algorithm
x_h1 = x_h(1:m_star, 1); % Set $x_h1$ data from solution
x_h2 = x_h(m_star+1 : m_star+m_star, 1); % Set $x_h2$ data from solution
lambda = x_h(m_hash+1: end); % Set $\lambda$ data from solution

%% Compute and print error
errorDiff = norm([u1 - x_h1, u2 - x_h2])