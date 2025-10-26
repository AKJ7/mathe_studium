classdef Linearform < handle
    %LINEARFORM Summary of this class goes here
    %   Detailed explanation goes here
    
    properties(Access=public)
        f = []
        fvec = []
        robin = []
        neuman = []
        qrf (1,1) QuadratureRule
        qrfVec (1,1) QuadratureRule
        qrfRobin (1,1) QuadratureRule
        qrtNeumann (1,1) QuadratureRule
    end
    
    methods(Access=public)
        vec = assemble(self, fes);
    end

    methods (Static, Access=protected)
        val = scalarPart(f, phi);
        val = vectorPart(fvec, Dphi);
        val = neumannPart(neumann, phi);
        val = robinPart(robin, phi);
    end
end

