ResetEnv(); % Clear stored variables from environment

%% Variables initialization 
R = 1/3; % Distance to center of domain
N = 6; % Smoothness degree of the membranes
mu_1 = 1; % Elastic tensor of the first membrane
mu_2 = 1; % Elastic tensor of the second membrane
epsilon_lin = 1E-12; % Convergence tolerance of the Semismooth algorithm
center_x = 0.5; % x-coordinate of the center of the domain
center_y = 0.5; % y-coordinate of the center of the domain
hmax = 0.25; % Maximum mesh edge length of the mesh
geometry = Rectg(0, 0, 1, 1); % Geometry of the domain
order = 2; % Polynomial order of the FEM-discretization

%% Construct discretization objects
rawMesh = Mesh.LoadFromGeometry(geometry, hmax); % Create mesh object
% % rawMesh = Mesh.CreateUnitSquare(4);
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
g1 = contact.u1(x, y); % Compute force exerces on the upper membrane for every node
b1 = b1(free) - S(free, fixed) * g1(fixed)'; % Perform lifting of the upper membrane
S1 = S(free, free); % Extract the stiffness matrix of the interior part of the upper membrane 
g2 = contact.u2(x, y); % Compute force exerced on the lower membrane for every node
b2 = b2(free) - S(free, fixed) * g2(fixed)'; % Perform lifting of the lower membrane
S2 = S(free, free); % Extract the stiffness matrix of the interior nodes for the lower membrane

%% Assemble Semismooth Newton components and prepare algorithm
[m_star, ~] = size(S1); % Get m^* value
m_hash = 2 * m_star; % Get m^# value
zero_matrix = zeros(m_star);
identity_matrix = eye(m_star);
A = [mu_1 * S1, zero_matrix;
    zero_matrix, mu_2 * S2]; % $\mathbb{A}$ component of the algebraic formulation
B = [identity_matrix; -identity_matrix]; % $\mathbb{B}$ component of the algebraic formulation 
E = [A, -B]; % $\mathbb{E}$ component of the algebraic formulation
phi_h = zeros(m_star, 1); % $\phi$ component of the algebraic formulation
F1 = b1 - zeros(m_star, 1); % $F_1$ component of the algebraic formulation
F2 = b2 - zeros(m_star, 1); % $F_2$ component of the algebraic formulation
F = [F1; F2]; % $F$ component of the algebraic formulation
semismoothAlgorithm = SemismoothNewton(F, E, B, phi_h, epsilon_lin); % Initialize Semismooth algorithm
solverStats = SolverStats(); % Inialize statistic handler of the Semismooth algorithm
addlistener(semismoothAlgorithm, "stepCompleted", @solverStats.LogIterationStatistics); % Register listener to store results of the Semismooth algorithm
% u1h_figure = figure();
u1h = zeros(mesh.dof, 1);
u1h(fixed) = g1(fixed);
u1h(free) = S1 \ b1;
% pdeplot(fem.p, fem.e, fem.t, XYData=u1h, ZData=u1h, ColorMap=jet, Mesh="on", colorbar="off"); % Plot solution u1h without effect of Lagrange Multiplier
% exportgraphics(u1h_figure, "u1h.eps", Resolution=600);
% u2h_figure = figure();
u2h = zeros(mesh.dof, 1);
u2h(fixed) = g2(fixed);
u2h(free) = S2 \ b2;
% pdeplot(fem.p, fem.e, fem.t, XYData=u1h, ZData=u2h, ColorMap=jet, Mesh="on", colorbar="off"); % Plot solution u1h without effect of Lagrange Multiplier
% exportgraphics(u2h_figure, "u2h.eps", Resolution=600);

%% Perform Semismooth optimization algorithm and plot solutions
disp(mesh); % Print mesh information
% plot(mesh, true)
x_h0 = rand(m_hash + m_star, 1); % Initial value
x_h = semismoothAlgorithm.optimize(x_h0); % Run optimization algorithm
x_h1 = zeros(mesh.dof, 1); % First component of the solution
x_h1(fixed) = g1(fixed); % Set boundary data
x_h1(free) = x_h(1:m_star, 1); % Set interior data
x_h2 = zeros(mesh.dof, 1); % Second component of the solution
x_h2(fixed) = g2(fixed); % Set boundary data
x_h2(free) = x_h(m_star+1 : m_star+m_star, 1); % Set interior data
% solutionFigure = figure(); % Prepare solution plot of the membranes
% pdeplot(fem.p, fem.e, fem.t, "XYData", x_h2, "ZData", x_h2, Mesh="on", FaceAlpha=1, ColorMap="jet", ColorBar="off"); % Plot solution of the lower membrane
% hold on;
% pdeplot(fem.p, fem.e, fem.t, "XYData", x_h1, "ZData", x_h1, Mesh="on", FaceAlpha=1, ColorMap="jet", ColorBar="off"); % Plot solution of the upper membrane
% hold off;
% exportgraphics(solutionFigure, "solution.eps", Resolution=600);
lambdaPlot = figure(); % Prepare solution plot of Lagrange multiplier
lambda = zeros(mesh.dof, 1); % Set boundary data
lambda(free) = x_h(m_hash+1: m_hash + m_star); % Set interior data
% pdeplot(fem.p, fem.e, fem.t, XYData=lambda, ZData=lambda, ColorMap=jet, Mesh="on", colorbar="off"); % Plot solution of Lagrange multiplier
% exportgraphics(lambdaPlot, "lambda.eps", Resolution=600);
%% Compute and plot error
[errH1Sum, errH1, errL2Sum, errL2] = fem.ComputeError(x_h1, x_h2, @contact.u1, @contact.u2, @contact.u1_r, @contact.u2_r, mu_1, mu_2); % Compute L2 and energy errors
fprintf("H1-error: %e, L2-error: %e\n", errH1Sum, errL2Sum); % Print the error values
% errorPlot = figure(); % Prepare error plot
% pdeplot(fem.p, fem.e, fem.t, "XYData", errH1, Mesh="on", XYStyle="flat", ColorBar="on", colormap=hot(32)); % Plot contribution of each element of the energy error
% exportgraphics(errorPlot, "h1_errorMap.eps", Resolution=600);

% h1Errors = [1.125891e-02, 6.856354e-03, 3.452680e-03, 1.715248e-03, 8.586837e-04; 
%             5.663814e-03, 1.795185e-03, 4.531888e-04, 1.149797e-04, 2.919847e-05;
%             1.827071e-03, 2.760345e-04, 3.444766e-05, 4.410187e-06, 5.602548e-07];
% newtonIterations = [4, 6, 9, 14, 25; 
%             5, 8, 14, 24, 40;
%             6, 12, 21, 36, 59];

% h1Errors = [1.686337e-01, 8.195822e-02, 4.165298e-02, 2.086354e-02, 1.044136e-02;
%             2.729281e-02, 8.180433e-03, 2.086476e-03, 6.831079e-04, 2.167134e-04;
%             5.621724e-03, 2.631884e-03, 7.654535e-04, 2.990958e-04, 1.021925e-04];
% newtonIterations = [3, 4, 6, 12, 21;
%                     5, 8, 12, 21, 40;
%                     6, 10, 17, 32, 59];

h1Errors = [4.887373e-01, 2.347128e-01, 1.472170e-01, 8.444919e-02, 5.159996e-02, 3.298879e-02, 1.830933e-02, 1.539709e-02, 1.482083e-02, 1.475314e-02, 1.475312e-02, 1.475312e-02, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan;
    8.335193e-01, 4.732613e-01, 3.425572e-01, 2.300976e-01, 1.869455e-01, 1.425630e-01, 1.121423e-01, 8.162039e-02, 6.523649e-02, 4.823181e-02, 3.879203e-02, 2.811286e-02, 1.969283e-02, 1.045120e-02, 7.297586e-03, 4.147498e-03, 2.602288e-03, 1.202797e-03, 5.321860e-04, 4.920902e-04, 4.920902e-04, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan;
    1.085380e+00, 6.576880e-01, 4.711861e-01, 3.830153e-01, 2.998751e-01, 2.295507e-01, 2.016804e-01, 1.705173e-01, 1.419213e-01, 1.226577e-01, 1.013792e-01, 8.587933e-02, 7.411006e-02, 5.895851e-02, 4.805874e-02, 4.208117e-02, 3.492368e-02, 2.787648e-02, 2.260509e-02, 1.643229e-02, 1.036774e-02, 8.346530e-03, 6.050937e-03, 4.071565e-03, 3.065822e-03, 1.959512e-03, 1.066557e-03, 5.147363e-04, 3.069159e-04, 2.300940e-04, 2.313453e-04, 2.313453e-04];

h1Errors = [1.019647e-02, 2.528506e-03, 1.486958e-03, 1.227477e-03, 1.213915e-03, 1.212965e-03, 1.212879e-03, 1.212865e-03, 1.212864e-03, 1.212864e-03, 1.212864e-03, 1.212864e-03, 1.212864e-03, 1.212864e-03, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan;
            2.028361e-02, 9.193924e-03, 5.146180e-03, 2.096371e-03, 1.385356e-03, 7.775338e-04, 4.212630e-04, 2.714601e-04, 1.682774e-04, 9.884179e-05, 8.599178e-05, 8.238799e-05, 8.153459e-05, 8.136034e-05, 8.131423e-05, 8.130543e-05, 8.130337e-05, 8.130305e-05, 8.130297e-05, 8.130295e-05, 8.130295e-05, 8.130295e-05, 8.130295e-05, 8.130295e-05, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan;    
            2.782761e-02, 1.476258e-02, 9.066039e-03, 6.331131e-03, 3.895251e-03, 2.073524e-03, 1.608667e-03, 1.136202e-03, 7.594458e-04, 5.251108e-04, 3.354124e-04, 2.195021e-04, 1.496041e-04, 9.164462e-05, 5.831894e-05, 3.456720e-05, 2.012040e-05, 1.170137e-05, 7.037890e-06, 5.291488e-06, 4.032266e-06, 3.395992e-06, 3.168144e-06, 3.132786e-06, 3.120864e-06, 3.118970e-06, 3.118631e-06, 3.118512e-06, 3.118483e-06, 3.118475e-06, 3.118473e-06, 3.118472e-06, 3.118471e-06, 3.118471e-06, 3.118471e-06, 3.118471e-06, 3.118471e-06;
            ];
% 
% newtonIterationsFigure = figure();
% newtonIterationsPlot = plot(0:4, newtonIterations', LineWidth=1, MarkerFaceColor="auto");
% legend(['\bf{P}_1 FEM'; '\bf{P}_2 FEM'; '\bf{P}_3 FEM'], Interpreter="tex");
% xlabel("Refinement level");
% xticks(0:4);
% ylabel("Number of Newton-min iterations");
% newtonIterationsPlot(1).Marker = "^";
% newtonIterationsPlot(1).Color = "red";
% newtonIterationsPlot(1).MarkerFaceColor = "red";
% newtonIterationsPlot(2).Marker = "o";
% newtonIterationsPlot(2).Color = "blue";
% newtonIterationsPlot(2).MarkerFaceColor = "blue";
% newtonIterationsPlot(3).Marker = "square";
% newtonIterationsPlot(3).Color = "green";
% newtonIterationsPlot(3).MarkerFaceColor = "green";
% errorPlotL2(4).Marker = "diamond";
% errorPlotL2(4).Color = "magenta";
% errorPlotL2(4).MarkerFaceColor = "magenta";
% exportgraphics(newtonIterationsFigure, "newtonIterations.eps");
% % 
errorFigureH1 = figure();
errorPlotH1 = plot(0:36, h1Errors, LineWidth=1, MarkerFaceColor="auto");
legend(['\bf{P}_1 FEM'; '\bf{P}_2 FEM'; '\bf{P}_3 FEM'], Interpreter="tex");
xlabel("Iteration step");
ylabel("Energy-error");
% xticks(0:4);
errorPlotH1(1).Marker = "^";
errorPlotH1(1).Color = "red";
errorPlotH1(1).MarkerFaceColor = "red";
errorPlotH1(2).Marker = "o";
errorPlotH1(2).Color = "blue";
errorPlotH1(2).MarkerFaceColor = "blue";
errorPlotH1(3).Marker = "square";
errorPlotH1(3).Color = "green";
errorPlotH1(3).MarkerFaceColor = "green";
% errorPlotH1(4).Marker = "diamond";
% errorPlotH1(4).Color = "magenta";
% errorPlotH1(4).MarkerFaceColor = "magenta";
exportgraphics(errorFigureH1, "h1_error.eps");