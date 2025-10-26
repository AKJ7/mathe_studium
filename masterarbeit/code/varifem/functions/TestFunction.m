classdef TestFunction
    properties(SetAccess=protected, GetAccess=public)
        fes
        mesh
    end

    methods(Access=public)
        function self = TestFunction(fes)
            arguments
                fes (1,1) FeSpace
            end
            self.fes = fes;
            self.mesh = fes.mesh;
        end

        function val = Eval(self, bary, ~)
            val = EvalShapeFunction(self.fes.finiteElement, bary);
        end

        function val = EvalEdge(self, bary, ~)
            val = EvalEdgeShapeFunction(self.fes.finiteElement, bary);
        end
    end
end

