ResetEnv();

%% Initialize variables
R = 1/3;
N = 6;
mu_1 = 1;
mu_2 = 1;
epsilon_lin = 1E-12;
center_x = 0.5;
center_y = 0.5;
hmax = 0.25;
geometry = Rectg(0, 0, 1, 1);
geometricOrder = "linear";
contact = ContactProblemSmooth(center_x, center_y, R, N);

model = createpde();
geometryFromEdges(model, geometry);
f = @(condition, state) contact.f1(condition.x, condition.y);
specifyCoefficients(model, m=0, d=0, c=1, a=0, f=f);
g = @(condition, state) contact.u1(condition.x, condition.y);
applyBoundaryCondition(model, "dirichlet", Edge=1:model.Geometry.NumEdges, u=g);
generateMesh(model, Hmax=hmax, GeometricOrder=geometricOrder);
FEM = assembleFEMatrices(model);
FEM3 = assembleFEMatrices(model, "nullspace");

model2 = createpde;
geometryFromEdges(model2, geometry);
f2 = @(condition, state) contact.f2(condition.x, condition.y);
specifyCoefficients(model2, m=0, d=0, c=1, a=0, f=f2);
g2 = @(condition, state) contact.u2(condition.x, condition.y);
applyBoundaryCondition(model2, "dirichlet", Edge=1:model.Geometry.NumEdges, u=g2);
generateMesh(model2, Hmax=hmax, GeometricOrder=geometricOrder);
FEM2 = assembleFEMatrices(model2);

sol = model.solvepde();
un = FEM3.B * (FEM3.Kc \ FEM3.Fc) + FEM3.ud;

S = FEM.K;
b1 = FEM.F;
b2 = FEM2.F;
b11 = FEM.F;

[p, e, t] = meshToPet(model.Mesh);
np = size(p, 2);
fixed = unique([e(1,:), e(2,:)]);
free = setdiff([1:np], fixed);
x = p(1, :);
y = p(2, :);

g2 = contact.u2(x, y)';
b2 = b2(free) - mu_2 * ( S(free, fixed) * g2(fixed) );
S2 = S(free, free);

g1 = contact.u1(x, y)';
b1 = b1(free) - mu_1 * ( S(free, fixed) * g1(fixed) );
S1 = S(free, free);

xi = zeros(np, 1);
xi(fixed) = g1(fixed);
xi(free) = S1 \ b1;

f3 = figure();
figure(f3);
pdeplot(model, "XYData", xi, "ZData", xi, ColorMap="jet", Mesh="on", FaceAlpha=0.85);
% pdeplot(model, "XYData", xi, ColorMap="jet", Mesh="on", FaceAlpha=0.85, NodeLabels="on");

xi2 = zeros(np, 1);
xi2(fixed) = g2(fixed);
xi2(free) = S2 \ b2;

% f10 = figure();
% figure(f10);
% pdeplot(model, "XYData", xi2, "ZData", xi2, ColorMap="jet", Mesh="on", FaceAlpha=0.85);

[m_star, ~] = size(S1); 
m_hash = 2 * m_star;

zero_matrix = zeros(m_star);
identity_matrix = eye(m_star);

A = [mu_1 * S1, zero_matrix;
    zero_matrix, mu_2 * S2];
B = [identity_matrix; -identity_matrix];
E = [A, -B];
x_h0 = rand(m_hash + m_star, 1);
phi_h = zeros(m_star, 1);
F1 = b1 - zeros(m_star, 1);
F2 = b2 - zeros(m_star, 1);
myF = ones(size(xi));
myF(free) = F2;
F = [F1', F2'];

newton = SemismoothNewton(F, E, B, phi_h, epsilon_lin);

u = newton.optimize(x_h0);

x_res1 = zeros(size(xi));
x_res1(fixed) = g1(fixed);
x_res1(free) = u(1:m_star, 1);

% f1 = figure();
% figure(f1);
% pdeplot(model.Mesh, XYData=x_res1, ZData=x_res1, ColorMap=jet, Mesh="on", NodeLabels="off");

x_res2 = zeros(size(xi));
x_res2(fixed) = g2(fixed);
x_res2(free) = u(m_star+1 : m_star+m_star, 1);

% f4 = figure();
% figure(f4);
lambda = zeros(size(xi));
lambda(free) = u(m_hash+1: m_hash + m_star)';
% pdeplot(model.Mesh, XYData=lambda, ZData=lambda, ColorMap=jet, Mesh="off", NodeLabels="off");
pdeplot(model.Mesh, XYData=lambda, ZData=lambda, ColorMap=jet, Mesh="off", NodeLabels="on");

% nt = size(t, 2);
% np = size(p, 2);

% residual = vecnorm(g1 - xi, 2, 2);
% for i=1:nt
%     nodes = t(1:3, i);
%     residual(i) = norm(g1(nodes) - xi(nodes));
% end

% residual = zeros(nt * 3, 1);
% 
% X = zeros(3 * nt, 1);
% Y = zeros(3 * nt, 1);
% i = t(1,:);
% j = t(2,:);
% k = t(3,:);
% X(1:3:end) = p(1,i);
% X(2:3:end) = p(1,j);
% X(3:3:end) = p(1,k);
% Y(1:3:end) = p(2,i);
% Y(2:3:end) = p(2,j);
% Y(3:3:end) = p(2,k);
% trisurf(t, p(1,:), p(2,:), g1)
% Z = peaks(nt * 3);
% trisurf(reshape(1:3*nt, 3, nt), X, Y, Z);

% 
% f5 = figure();
% figure(f5);
% lambda_u = contact.lambda(x, y);
% pdeplot(model.Mesh, XYData=lambda_u, ColorMap=jet, Mesh="on", NodeLabels="on");

% interpolant = pdeInterpolant(p, t, x_res1);

% syms r positive real;
% u = sym(@(r, M, P) (r ^2 - M^2) ^ P);
% u_r = diff(u, r);
% u_rr = diff(u_r, r);
% % u_rr = @(r) 12*(r^2 - 1/9)^5 + 120*r^2*(r^2 - 1/9)^4;
% 
% f1 = @(r) -4 * (N * (r^2 - R^2)^(N - 2)) * (N * r^2 - R^2);
% f1_sym = sym(f1);
% 
% r_val = contact.radial_params(x,y);
% val = zeros(size(r_val));
% for i=1:length(r_val)
%     if (r_val(i) >= R)
%         val(i) = u_rr(r_val(i)) - f1_sym(r_val(i));
%     end
% end

% [nodes, elements] = size(t);
% res = 0;
% gradientXi = interpolant.nodalGradients();
% u1_r = contact.u1_r(x, y);
% res2 = 0;
% u1 = contact.u1(x,y);

% for element=1:elements
%     nodalValues = t(1:3, element);
%     res = res + norm(vecnorm(u1_r(nodalValues) - gradientXi(nodalValues)));
%     res2 = res2 + norm(vecnorm(x_res1(nodalValues) - u1(nodalValues)));
% end