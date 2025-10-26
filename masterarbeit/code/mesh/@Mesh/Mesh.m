classdef Mesh < handle
   % Mesh: Because pde.FeMesh only supports meshes of linear and quadratic
   % order

    properties(GetAccess=public, SetAccess=private)
        nodes (2, :) double
        elements (:, :) double
        edges (:, :) double
        size (1,1) double
        order (1,1) double
        element2edges (:, :) double
        flipEdges (:, :) logical
        boundaries (:,:) double
        numberElements (1,1) double
        numberNodes (1,1) double
        freeDof (1,1) double
        fixedDof (1,1) double
        dof (1, 1) double
    end

    properties(Access=private)
        trafo = []
    end
    
    methods(Access=public)
        function self = Mesh(nodes, elements, boundaries, size_h, order)
            arguments
                nodes (2, :) double {mustBeMatrix}
                elements (:, :) double {mustBeMatrix}  
                boundaries (:, :) double {mustBeMatrix}
                size_h (1, 1) double {mustBeFloat, mustBePositive}
                order (1, 1) double {mustBeInteger, mustBePositive}
            end
            self.nodes = nodes;
            self.elements = elements;
            self.element2edges = boundaries;
            self.boundaries = boundaries;
            self.size = size_h;
            self.order = order;
            [~, self.numberElements] = size(self.elements);
            [~, self.numberNodes] = size(self.nodes);
            [~, self.fixedDof] = size(self.GetFixedEdges());
            [~, self.freeDof] = size(self.GetFreeEdges());
            [self.edges, self.element2edges, self.flipEdges, ~] = self.ComputeEdgeInformation(self.nodes, self.boundaries);
            self.trafo = [];
            self.dof = self.freeDof + self.fixedDof;
        end

        function fixed = GetFixedEdges(self)
            arguments
                self Mesh
            end
            fixed = unique([self.boundaries(1,:), self.boundaries(2,:)]);
        end

        function free = GetFreeEdges(self)
            arguments
                self Mesh
            end
            fixed = self.GetFixedEdges();
            free = setdiff(1:self.numberNodes, fixed);
        end

        function plot(self, verbose, exportFilename)
            arguments
                self Mesh
                verbose (1,1) logical = false
                exportFilename (1, 1) string = ""
            end
            fig = figure();
            figure(fig);
            if verbose
                pdemesh(self.nodes, self.boundaries, self.elements, ...
                    NodeLabels="on", ElementLabels="on", EdgeColor="blue");
                hold on;
                x = self.nodes(1,:);
                y = self.nodes(2,:);
                scatter(x, y, "MarkerFaceColor", [0, 1, 0], "MarkerEdgeColor", ...
                    [0, 1, 0], "Marker", "+");
                hold off;
            else
                pdemesh(self.nodes, self.boundaries, self.elements, ...
                    NodeLabels="off", ElementLabels="off", EdgeColor="blue");
            end
            axis("tight");
            if exportFilename ~= ""
                exportgraphics(gcf, exportFilename);
                fprintf("Exported graphic to '%s'\n", exportFilename);
            end
        end

        function disp(self)
            fprintf("Mesh Info: Number of elements: %d | Mesh size: %f | Order: " + ...
                "%d | DOF: %d | FreeDOF: %d | FixedDOF: %d\n", ...
                self.numberElements, self.size, self.order, self.dof, self.freeDof, self.fixedDof);
        end

        function [p, e, t] = meshToPet(self)
            p = self.nodes;
            e = self.boundaries;
            t = self.elements;
        end
    end

    methods(Static)
        self = LoadFromGeometry(identifier, hmax)
        self = CreateUnitSquare(refinement)
        [edges, element2edges, flipEdges, boundary2edges] = ComputeEdgeInformation(coordinates, boundaries)
    end
end

