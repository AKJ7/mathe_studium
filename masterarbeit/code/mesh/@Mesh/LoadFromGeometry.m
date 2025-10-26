function self = LoadFromGeometry(identifier, hmax)
arguments
    identifier (:,:) double {mustBeMatrix}
    hmax (1,1) double {mustBeFloat, mustBePositive}
end
    geometry = fegeometry(identifier);
    mesh = generateMesh(geometry, "Hmax", hmax, GeometricOrder="linear");
    [coordinates, boundaries, elements] = meshToPet(mesh.Mesh); 
    self = Mesh(coordinates, elements, boundaries, hmax, 1);
end