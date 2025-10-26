classdef Order
    properties(GetAccess=public, SetAccess=immutable)
        order {mustBePositive}
    end
    
    methods(Access=public)
        function self = Order(order)
            arguments
                order {mustBeInteger}
            end

            validateStatus = Order.Validate(order);
            if ~validateStatus
                error("Invalid or unsupported order: %d\n", order);
            end
           self.order = order;
        end
    end

    methods(Static)
        function validateStatus = Validate(order)
            validateStatus = order >= 1 && order <= 4;
        end
    end
end

