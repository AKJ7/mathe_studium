classdef HigherOrderH1Fe2
    %HIGHERORDERH1FE Summary of this class goes here
    %   Detailed explanation goes here
    
    properties
        order {mustBeInteger, mustBePositive}
        nodeDofLocations
        edgeDofLocations 
        innerDofLocations
    end
    
    methods
        function self = HigherOrderH1Fe2(order)
            self.order = order;
            self.nodeDofLocations = 1;
            if order >= 2
                edgeDofLocations = (1:(order-1)) / order;
                self.edgeDofLocations = [edgeDofLocations ; 1-edgeDofLocations]; 
            end
            if order >= 3
                [x, y] = meshgrid((1:(order-1)) / order, (1:(order-1)) / order);
                z = x + y;
                ind = find(z < 1-10*eps);
                self.innerDofLocations = [1-z(ind)'; x(ind)'; y(ind)'];
            end
        end
        
        function outputArg = method1(obj,inputArg)
            %METHOD1 Summary of this method goes here
            %   Detailed explanation goes here
            outputArg = obj.Property1 + inputArg;
        end
    end
end

