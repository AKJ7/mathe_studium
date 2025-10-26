classdef NashProblem
    %NASHPROBLEM Summary of this class goes here
    %   Detailed explanation goes here
    
    properties
    end
    
    methods
        function self = NashProblem()
        end
        
        function u = u1(~, x1, x2)
            u = 34 * x1 - (x1).^2 - (8/3).* x1 .* x2;
        end
        
        function u = u2(~, x1, x2)
            u = 24.25 * x2 - (x2).^2 - (5/4).* x1 .* x2;
        end
        
        function u = u1_x1(~, x1, x2)
            u = 34 -2 .* (x1) - (8/3) .* x2;
        end
        
        function u = u2_x2(~, x1, x2)
            u = 24.25 -2 .* (x2) - (5/4).* x1;
        end
    end
end

