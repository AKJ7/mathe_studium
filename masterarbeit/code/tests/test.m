ResetEnv();

geometry = Rectg(0, 0, 1, 1);
% hmax = 0.1;
% order = 5;
% space = HigherOrderH1dG(geometry, hmax, order);
% [A, b] = space.Assemble();

model = createpde();
geometryFromEdges(model, geometry);
specifyCoefficients(model, m = 0, d = 0, c = 1, a = 0, f= 1)