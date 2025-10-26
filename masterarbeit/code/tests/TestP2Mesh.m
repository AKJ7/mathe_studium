%% Plot P2-mesh
% Plot P2-mesh focusing on the edges and elements

ResetEnv(); % Clear and reset environment

hmax = 0.5; % Set max length of side of triangular element
unitSquareGeometry = Rectg(0, 0, 1, 1); % Create unit square geometry
order = 2; % Set polynom order to 2
unitSquareMesh = Mesh.LoadFromGeometry(unitSquareGeometry, hmax); % Create P1 mesh from unit square geometry
filename = "mesh_p2_0_5.eps"; % Set name of the output file

fem = FemSpace(unitSquareMesh, order); % Create finite element space
mesh = fem.GetMesh(); % Get P2 unit squre mesh from finite element space
plot(mesh, true, filename); % Plot and store mesh with detailed information