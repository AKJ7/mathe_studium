ClearWorkspace();

hmax = 0.1;
order = 2;
rectGeometry = Rectg(0, 0, 1, 1);
mesh = Mesh.LoadFromGeometry(rectGeometry, hmax);
fes = FeSpace(mesh, HigherOrderH1Fe(order));   

blf = BilinearForm();

lf = LinearForm();
lf.f = 1;

% Assemble(lf, fes);