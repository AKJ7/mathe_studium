classdef FiniteElement
    %FINITEELEMENT Summary of this class goes here
    %   Detailed explanation goes here
    
    methods (Abstract, Access=public)
        evalShapeFunctions(obj, bary)
        evalShapeFunctionDerivs(obj, bary)
        evalShapeFunctionHessian(obj, bary)
        evalEdgeFunction(obj, bary)
        getDofConnectivity(obj)
    end
end

