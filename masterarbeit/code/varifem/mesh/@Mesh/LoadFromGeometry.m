function self = LoadFromGeometry(identifier, hmax)
    geometry = fegeometry(identifier);
    mesh = generateMesh(geometry, "Hmax", hmax, GeometricOrder="linear");
    [coordinates, boundaries, elements] = meshToPet(mesh.Mesh);
    self = Mesh(coordinates, elements, boundaries);
end