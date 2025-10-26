function [edges, element2edges, flipEdges, boundary2edges] = ComputeEdgeInformation(coordinates, boundaries)
    edges = [coordinates(:,boundaries(1,:)); coordinates(:, boundaries(2,:))];
    element2edges = [];
    flipEdges = [];
    boundary2edges = [];
end