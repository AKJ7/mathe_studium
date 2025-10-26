classdef BilinearForm < handle
    
    properties(Access=public)
        a
        b
        c
        robin
        qra (1,1) QuadratureRule
        qrb (1,1) QuadratureRule
        qrc (1,1) QuadratureRule
        qrRobin (1,1) QuadratureRule
    end
    
    methods(Access=public)
        mat = Assemble(self, fes);
        mat = AssemblePatchwise(self, fes);
    end

    methods(Access=protected)
        data = ComputeVolumeData(self, fes);
    end

    methods(Static, Access=protected)
        val = DiffusionPart(a, Dphi);
        val = ConvectionPart(b, Dphi, phi);
        val = ReactionPart(c, phi);
        val = RobinPart(robin, phi);
    end
end

