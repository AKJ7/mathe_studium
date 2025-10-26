%% Reset variables and terminal
clear all;
clc();
beep off; % Disable madening beeping

%% Initialize variables
R = 1/3;
N = 6;
mu_1 = 1;
mu_2 = 1;
epsilon_lin = 1E-12;
center_x = 0.5;
center_y = 0.5;
% hmax = 0.03125;
hmax = 0.1;
geometry = Rectg(0, 0, 1, 1);
order = 2;
fem = fem_method(hmax, geometry, order);
x = fem.p(1,:)';
y = fem.p(2,:)';
contact = contact_two_membranes(center_x, center_y, R, N);
contact.plot(x, y, fem.p, fem.e, fem.t);

% S = fem.StiffnessAssembler(@(x, y) 1);
S = fem.IsoP2StiffnessAssembler(fem.p, fem.t);
b2 = fem.LoadAssembler2D(@(x, y) contact.f2(x, y));
b1 = fem.LoadAssembler2D(@(x, y) contact.f1(x, y));

np = size(fem.p, 2);

fixed = unique([fem.e(1,:), fem.e(2,:)]);
free = setdiff([1:np], fixed);
g2 = contact.u2(x(fixed, 1), y(fixed, 1));
b2 = b2(free) - S(free, fixed) * g2;
S2 = S(free, free);
xi = zeros(np, 1);
xi(fixed) = g2;
xi(free) = S2 \ b2;

g1 = contact.u1(x(fixed, 1), y(fixed,  1));
b1 = b1(free) - S(free, fixed) * g1;
S1 = S(free, free);


[m_star, ~] = size(S1); 
m_hash = 2 * m_star;

zero_matrix = zeros(m_star);
identity_matrix = eye(m_star);

A = [mu_1 * S1, zero_matrix;
    zero_matrix, mu_2 * S2];
B = [-identity_matrix; identity_matrix];
E = [A, -B];
x_h0 = rand(m_hash + m_star, 1);
phi_h = zeros(m_star, 1);
F1 = zeros(m_star, 1);
F2 = zeros(m_star, 1);
F = [b1; b2];

newton = SemismoothNewton(F, E, B, phi_h, epsilon_lin);
x = newton.optimize(x_h0);
x_res1 = zeros(size(xi));
x_res1(fixed) = g1;
x_res1(free) = x(1:m_star, 1);

x_res2 = zeros(size(xi));
x_res2(fixed) = g2;
x_res2(free) = x(m_star+1 : m_star+m_star, 1);

% axis equal

% pdemesh(fem.p, fem.e, fem.t, NodeLabels="on", ElementLabels="on");
% pdeplot(fem.p, fem.e, fem.t, "XYData", xi, "ZData", xi, ...
%     ColorMap="jet", Mesh="on", FaceAlpha=0.8);


% f1 = figure;
% f2 = figure;
% f3 = figure;

% figure(f1);
% pdeplot(fem.p, fem.e, fem.t, "XYData", x_res1, ...
    % ColorMap="jet", Mesh="on", FaceAlpha=0.8,  NodeLabels="on", ElementLabels="on");

% pdeplot(fem.p, fem.e, fem.t, "XYData", x_res1, "ZData", x_res1, ...
%                 ColorMap="jet", Mesh="on", FaceAlpha=0.8);
% hold on
% pdeplot(fem.p, fem.e, fem.t, "XYData", x_res2, "ZData", x_res2, ...
%               ColorMap="jet", Mesh="on", FaceAlpha=0.8); 
% hold off


% figure(f2);
% lambda = zeros(size(xi));
% lambda(free) = x(m_hash + 1 : m_hash + m_star, 1);
% sizeLambda = size(lambda, 1);
% lambda2 = zeros(size(xi));
% for i=1:2:sizeLambda / 3
%     lambda2((i - 1) * 3 + 1: (i) * 3, 1) = lambda((i - 1) * 3 + 1: i * 3, 1);
%     lambda2( sizeLambda / 2 + (i) * 3 + 1: sizeLambda / 2 + (i + 1) * 3, 1) = lambda((i) * 3 + 1: (i + 1) * 3, 1);
%     lambda2(sizeLambda/ 2 + (i * 3) + 1: (sizeLambda / 2) +(i + 1) * 3, 1) = lambda((i + 1) * 3 + 1: (i + 2) * 3, 1);
% end

% pdeplot(fem.p, fem.e, fem.t, "XYData", lambda, "ZData", lambda, ...
%          ColorMap="jet", Mesh="on", FaceAlpha=0.8);

% figure(f3);
% pdeplot(fem.p, fem.e, fem.t, "XYData", lambda, ...
%            ColorMap="jet", Mesh="on", FaceAlpha=0.8, NodeLabels="on", ElementLabels="on");

% x = fem.p(1,:)';
% y = fem.p(2,:)';
% f2 = figure();
% lambda2 = contact.lambda(contact.radial_params(x, y));
% pdeplot(fem.p, fem.e, fem.t, "XYData", lambda2, "ZData", lambda2, ...
           % ColorMap="jet", Mesh="on", FaceAlpha=0.8);

%% OOP
% 
% hmax = 1;
% geometry = Rectg(0, 0, 1, 1);
% mesh = Mesh.LoadFromGeometry(geometry, hmax);
% mesh.Plot(false);
% 
% mesh2 = Mesh.LoadFromGeometry(geometry, 0.1);
% mesh2.Plot(false);
% 
% mesh3 = Mesh.LoadFromGeometry(geometry, 0.05);
% Plot(mesh3, false);
%
% order = Order(2);
% femType = HighOrderPFe(order);
% femSpace = FeSpace(mesh, femType, []);
% 
% blf = BilinearForm();
% blf.a = Constant(mesh, [1;0;0;2]);
% blf.b = Constant(mesh, [1;1]);
% 
% lf = LinearForm();
