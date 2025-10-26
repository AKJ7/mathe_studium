%% Reset 
ResetEnv();

%% Variable initialization
center_x = 0;
center_y = 0;
R = 1/3;
hmax = 0.1;
N = 3;
order = 1;
geometry = Rectg(0, 0, 1, 1);
penalty = 36;
sipg_parameter = -1;
mesh = Mesh.LoadFromGeometry(geometry, hmax);
contact = contact_two_membranes(center_x, center_y, R, N);
dg = dgMethod(penalty, penalty, mesh, order);
[A, b] = dg.dG1PoissonSolver2D(hmax, contact);
x = A \ b;

%% Computation
