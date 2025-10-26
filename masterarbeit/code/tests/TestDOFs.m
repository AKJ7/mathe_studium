%% DOFs Generator
% Calculate the DOF of the FEM mesh

hmax = 0.25; % Set maximum length of elements
unitSquareGeometry = Rectg(0, 0, 1, 1); % Create unit square geometry

for refinement = 0:4
    h = hmax / (2 ^ refinement); % Compute max length for each refinement level
    mesh = Mesh.LoadFromGeometry(unitSquareGeometry, h); % Create P1-mesh from unit square geometry
    for order = 1:4
        fem = FemSpace(mesh, order); % Create finite element space
        mesh = fem.GetMesh(); % Get unit square mesh for given order and refinement
        fprintf("Refinement: %d | hmax: %f | Order: %d | nElements: %d | Free DOFs: %d | Fixed DOFs: %d\n", refinement, h, order, mesh.numberElements, mesh.freeDof * 3, mesh.fixedDof * 3); % Print result
    end
    fprintf("\n");
end
