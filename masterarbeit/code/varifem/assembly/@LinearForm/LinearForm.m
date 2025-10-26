classdef LinearForm < handle

    properties(Access=public)
        f = []
        fvec = []
        robin = []
        neuman = []
        qrf (1,1) QuadratureRule
        qrfvec (1,1) QuadratureRule
        qrRobin (1,1) QuadratureRule
        qrNeuman (1,1) QuadratureRule
    end
    
    methods (Access=public)
        vec = Assemble(self, fes);
    end

    methods (Static, Access=protected)
        val = ScalarPart(f, phi);
        val = VectorPart(fvec, Dphi);
        val = neumannPart(neumann, phi);
        val = robinPart(robin, phi);
    end
end

