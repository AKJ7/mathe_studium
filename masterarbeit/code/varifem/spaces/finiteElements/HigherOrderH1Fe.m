classdef HigherOrderH1Fe < FiniteElement

    properties(GetAccess=public, SetAccess=protected)
        order
        nodeDofLocations
        edgeDofLocations
        innerDofLocations
    end

    methods(Access=public)
        function self = HigherOrderH1Fe(order)
            arguments
                order (1,1) double {mustBeInteger, mustBePositive}
            end
            self.order = order;
            self.nodeDofLocations = 1;
        end

        function EvalShapeFunctions(self, bary)
        end

        function EvalShapeFunctionDerivs(self, bary)
        end

        function EvalShapeFunctionHessian(self, bary)
        
        end
        
        function EvalEdgeShapeFunctions(self, bary)
        end
        
        function GetDofConnectivity(self)
        end
    end
    
end

