classdef (ConstructOnLoad) IterativSolverEventData < event.EventData
    
    properties(Access=public)
        currentIteration
        currentData
        residual
        threshold
    end
    
    methods (Access=public)
        function self = IterativSolverEventData(currentIteration, currentData, residual, threshold)
            self.currentIteration = currentIteration;
            self.currentData = currentData;
            self.residual = residual;
            self.threshold = threshold;
        end
    end
end