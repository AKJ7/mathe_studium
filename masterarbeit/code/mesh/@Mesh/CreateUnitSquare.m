function self = CreateUnitSquare(refinement)
    arguments
        refinement {mustBeInteger, mustBeNonnegative}
    end
    unitSquareGeometry = Rectg(0, 0, 1, 1);
    [coordinates, boundaries, elements] = initmesh(unitSquareGeometry, "Hmax", Inf);
    totalRefinement = 2 + refinement;
    hmax = 1 / (2 ^ totalRefinement);
    for refinement=1:totalRefinement
        [coordinates, boundaries, elements] = refinemesh(unitSquareGeometry, coordinates, boundaries, elements);
    end
    self = Mesh(coordinates, elements, boundaries, hmax, 1);
end
