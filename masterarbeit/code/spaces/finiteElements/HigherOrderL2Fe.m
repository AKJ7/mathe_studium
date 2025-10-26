classdef HigherOrderL2Fe
    %HIGHERORDERL2FE Summary of this class goes here
    %   Detailed explanation goes here
    
    properties(GetAccess=public, SetAccess=protected)
        order {mustBeInteger, mustBePositive}
        nodeDofLocations 
        edgeDofLocations
        innerDofLocations        
    end
    
    methods
        function self = HigherOrderL2Fe(order)
            self.order = order;
            self.nodeDofLocations = [];
            self.edgeDofLocations = [];
            [x, y] = meshgrid((0:order)/order, (0:order)/order);
            z = x + y;
            ind = find(z < 1+10*eps);
            self.innerDofLocations = [1-z(ind)'; x(ind)'; y(ind)'];
            if order == 0
                self.innerDofLocations = [1;1;1] / 3;
            end
            delta = 0.95;
            self.innerDofLocations = delta  * self.innerDofLocations + (1-delta) /3;
        end
        
        function outputArg = method1(obj,inputArg)
            %METHOD1 Summary of this method goes here
            %   Detailed explanation goes here
            outputArg = obj.Property1 + inputArg;
        end
    end
end

