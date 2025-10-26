ResetEnv(); % Clear stored variables from environment

%% Variables initialization 
R = 1/3; % Distance to center of domain
N = 6; % Smoothness degree of the membranes
mu_1 = 1; % Elastic tensor of the first membrane
mu_2 = 1; % Elastic tensor of the second membrane
epsilon_lin = 1E-12; % Convergence tolerance of the Semismooth algorithm
center_x = 0.5; % x-coordinate of the center of the domain
center_y = 0.5; % y-coordinate of the center of the domain
hmax = 0.03125; % Maximum mesh edge length of the mesh
geometry = Rectg(0, 0, 1, 1); % Geometry of the domain
order = 2; % Polynomial order of the FEM-discretization

%% Construct discretization objects
rawMesh = Mesh.LoadFromGeometry(geometry, hmax); % Create mesh object
fem = FemSpace(rawMesh, order); % Create FEM space
mesh = fem.GetMesh(); % Get FEM mesh with given discretization
contact = ContactProblemJump(center_x, center_y, R, N); % Create analytical function

%% Assemble FEM components
S = fem.IsoStiffnessAssembler(); % Create stiffness matrix
b1 = fem.LoadAssembler(@(x, y) contact.f1(x, y)'); % Create load vector of first membrane
b2 = fem.LoadAssembler(@(x, y) contact.f2(x, y)'); % Create load vector of second membrane
np = mesh.numberNodes; % Get the number of nodes in the mesh
fixed = mesh.GetFixedEdges(); % Get the number of boundary nodes of the mesh
free = mesh.GetFreeEdges(); % Get the number of interior nodes of the mesh
x = mesh.nodes(1, :); % x-coordinates of every nodes of the mesh
y = mesh.nodes(2, :); % y-coordinates of every nodes of the mesh
g1 = contact.u1(x, y); % Compute position upper membrane to extract boundary values
b1 = b1(free) - mu_1 * S(free, fixed) * g1(fixed)'; % Perform lifting of the upper membrane
S1 = S(free, free); % Extract the stiffness matrix of the interior part of the upper membrane 
g2 = contact.u2(x, y); % Compute position lower membrane to extract boundary values
b2 = b2(free) - mu_2 * S(free, fixed) * g2(fixed)'; % Perform lifting of the lower membrane
S2 = S(free, free); % Extract the stiffness matrix of the interior nodes for the lower membrane

%% Assemble Semismooth Newton components and prepare algorithm
[m_star, ~] = size(S1); % Get m^* value
m_hash = 2 * m_star; % Get m^# value
zero_matrix = sparse(m_star, m_star);
identity_matrix = speye(m_star);
A = [mu_1 * S1, zero_matrix;
    zero_matrix, mu_2 * S2]; % $\mathbb{A}$ component of the algebraic formulation
B = [identity_matrix; -identity_matrix]; % $\mathbb{B}$ component of the algebraic formulation 
E = [A, -B]; % $\mathbb{E}$ component of the algebraic formulation
phi_h = zeros(m_star, 1); % $\phi$ component of the algebraic formulation
F1 = b1; % $F_1$ component of the algebraic formulation
F2 = b2; % $F_2$ component of the algebraic formulation
F = [F1; F2]; % $F$ component of the algebraic formulation
semismoothAlgorithm = SemismoothNewton(F, E, B, phi_h, epsilon_lin); % Initialize Semismooth algorithm
solverStats = SolverStats(fem, contact, mesh, g1, g2, m_star); % Inialize statistic handler of the Semismooth algorithm
addlistener(semismoothAlgorithm, "stepCompleted", @solverStats.LogIterationStatistics); % Register listener to store results of the Semismooth algorithm
u1h_figure = figure();
u1h = zeros(mesh.dof, 1);
u1h(fixed) = g1(fixed);
u1h(free) = S1 \ b1;
pdeplot(fem.p, fem.e, fem.t, XYData=u1h, ZData=u1h, ColorMap=jet, Mesh="on", colorbar="off"); % Plot solution u1h without effect of Lagrange Multiplier
exportgraphics(u1h_figure, "u1h.eps", Resolution=600);
u2h_figure = figure();
u2h = zeros(mesh.dof, 1);
u2h(fixed) = g2(fixed);
u2h(free) = S2 \ b2;
pdeplot(fem.p, fem.e, fem.t, XYData=u2h, ZData=u2h, ColorMap=jet, Mesh="on", colorbar="off"); % Plot solution u1h without effect of Lagrange Multiplier
exportgraphics(u2h_figure, "u2h.eps", Resolution=600);

%% Perform Semismooth optimization algorithm and plot solutions
disp(mesh); % Print mesh information
% plot(mesh);
x_h0 = rand(m_hash + m_star, 1); % Initial value
x_h = semismoothAlgorithm.optimize(x_h0); % Run optimization algorithm

x_h1 = zeros(mesh.dof, 1); % First component of the solution
x_h1(fixed) = g1(fixed); % Set boundary data
x_h1(free) = x_h(1:m_star, 1); % Set interior data
x_h2 = zeros(mesh.dof, 1); % Second component of the solution
x_h2(fixed) = g2(fixed); % Set boundary data
x_h2(free) = x_h(m_star+1 : m_star+m_star, 1); % Set interior data
solutionFigure = figure(); % Prepare solution plot of the membranes
pdeplot(fem.p, fem.e, fem.t, XYData=x_h2, ZData=x_h2, Mesh="on", FaceAlpha=0.8, ColorMap="jet", ColorBar="off"); % Plot solution of the lower membrane
hold on;
pdeplot(fem.p, fem.e, fem.t, XYData=x_h1, ZData=x_h1, Mesh="on", FaceAlpha=0.8, ColorMap="jet", ColorBar="off"); % Plot solution of the upper membrane
hold off;
exportgraphics(solutionFigure, "solution.eps", Resolution=600);
lambdaPlot = figure(); % Prepare solution plot of Lagrange multiplier
lambda = zeros(mesh.dof, 1); % Set boundary data
lambda(free) = x_h(m_hash+1: m_hash + m_star); % Set interior data
pdeplot(fem.p, fem.e, fem.t, XYData=lambda, ZData=lambda, ColorMap=jet, Mesh="off", colorbar="off"); % Plot solution of Lagrange multiplier
pdeplot(fem.p, fem.e, fem.t, XYData=lambda, ColorMap=jet, nodelabels="off", Mesh="on", colorbar="off"); % Plot solution of Lagrange multiplier
exportgraphics(lambdaPlot, "lambda.eps", Resolution=600);

%% Compute and plot error
[errH1Sum, errH1, errL2Sum, errL2] = fem.ComputeError(x_h1, x_h2, @contact.u1, @contact.u2, @contact.u1_r, @contact.u2_r, mu_1, mu_2); % Compute L2 and energy errors
fprintf("H1-error: %e, L2-error: %e\n", errH1Sum, errL2Sum); % Print the error values
errorPlot = figure(); % Prepare error plot
pdeplot(fem.p, fem.e, fem.t, XYData=errH1, Mesh="on", XYStyle="flat", ColorBar="on", colormap=hot(32)); % Plot contribution of each element of the energy error
exportgraphics(errorPlot, "h1_errorMap.eps", Resolution=600);
