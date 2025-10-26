classdef Mesh < handle

    properties(GetAccess=public, SetAccess=private)
        coordinates (2, :) double
        elements (:, :) double
        edges (:, :) double
        element2edges (:, :) double
        flipEdges (:, :) logical
        boundaries (:,:) double
    end

    properties(Access=private)
        trafo = []
    end

    properties(Dependent)
        nCoordinates
        nElements
        nEdges
        nBoundaries
    end
    
    events
        IsAboutToRefine
        JustRefined
        RefineCompleted
        CompletelyChanged
    end

    methods(Access=public)
        function self = Mesh(coordinates, elements, boundaries)
            self.coordinates = coordinates;
            self.elements = elements;
            self.element2edges = boundaries;
            self.boundaries = boundaries;
            [self.edges, self.element2edges, self.flipEdges, ~] = self.ComputeEdgeInformation(self.coordinates, self.boundaries);
            self.trafo = [];

        end

        function Plot(self, verbose, exportFilename)
            arguments
                self
                verbose (1,1) logical = false
                exportFilename (1,1) string = ""
            end

            if verbose
                pdemesh(self.coordinates, self.boundaries, self.elements, NodeLabels="on", ElementLabels="on", EdgeColor="blue");
            else
                pdemesh(self.coordinates, self.boundaries, self.elements, NodeLabels="off", ElementLabels="off", EdgeColor="blue");
            end
            grid("off");
            axis("tight");
            box("off");
            if exportFilename ~= ""
                exportgraphics(gcf, exportFilename);
                fprintf("Exported graphic to '%s'\n", exportFilename);
            end
        end

    end

    methods
        function val = get.nCoordinates(self)
            val = size(self.coordinates, Dim.Elements);
        end

        function val = get.nElements(self)
            val = size(self.elements, 2);
        end

        function val = get.nEdges(self)
            val = size(self.edges, 2);
        end

        function val = get.nBoundaries(self)
            val = numel(self.boundaries);
        end
    end

    methods(Static)
        self = LoadFromGeometry(identifier, hmax)
        [edges, element2edges, flipEdges, boundary2edges] = ComputeEdgeInformation(coordinates, boundaries)
    end
end
