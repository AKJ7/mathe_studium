classdef TestFunctionGradient < handle
    
    properties
        fes
        mesh
    end
    
    methods
        function self = TestFunctionGradient(fes)
            self.fes = fes;
            self.mesh = fes.mesh;
        end
    end
end

