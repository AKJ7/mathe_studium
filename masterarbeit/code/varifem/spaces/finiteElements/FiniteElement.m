classdef FiniteElement < handle
   
    methods(Abstract, Access=public)
        EvalShapeFunctions(self, bary);
        EvalShapeFunctionDerivs(self, bary);
        EvalShapeFunctionHessian(self, bary);
        EvalEdgeShapeFunctions(self, bary);
        GetDofConnectivity(self);
    end

end

