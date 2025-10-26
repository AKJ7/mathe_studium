%% Plot and save meshes
% Plot and save meshes for every refinement

ResetEnv(); % Clear and reset environment
unitSquareGeometry = Rectg(0, 0, 1, 1); % Create unit square geometry
hmax = [0.25, 0.125, 0.0625, 0.03125, 0.015625]; % Set list of maximum length of elements

for current_hmax = hmax
    mesh = Mesh.LoadFromGeometry(unitSquareGeometry, current_hmax); % Create P1-mesh from unit square geometry
    filename = sprintf("mesh_%f.eps", mesh.size); % Create output filename
    plot(mesh, false, filename); % Plot and save mesh to file
end
