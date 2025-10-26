classdef HigherOrderH1Fe
    %HIGHERORDERH1FE Summary of this class goes here
    %   Detailed explanation goes here
    
    properties
        order
        r 
        s
    end
    
    methods
        function self = HigherOrderH1Fe(order)
            self.order = order;
            [nodex, nodey] = Nodes2D(order);
            [self.r, self.s] = xytors(nodex,nodey);
        end
    end
end

