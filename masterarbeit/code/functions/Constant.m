classdef Constant < handle
    %CONSTANT Summary of this class goes here
    %   Detailed explanation goes here
    
    properties (GetAccess=public, SetAccess=protected)
        mesh
        value (1,1) double
    end
    
    methods
        function self = Constant(mesh, value)
            self.mesh = mesh;
            self.value = value;
        end

        function val = eval(self, ~, ~)
            val = self.value;
        end
    end
end

