classdef FeFunction < handle
    properties
        mesh Mesh
        fes FeSpace
        data (1,:) double
        dataIsValid (1,1) logical
    end
    
    methods
        function self = FeFunction(finiteElementSpace)
            self.fes = finiteElementSpace;
            self.mesh = finiteElementSpace.mesh;
            self.data = [];
            self.dataIsValid = true;
        end

        function SetData(self, data)
            self.data = data;
            self.dataIsValid = true;
        end
    end
end

