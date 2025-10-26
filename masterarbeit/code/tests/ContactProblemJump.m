classdef ContactProblemJump < ContactProblem
    %CONTACTPROBLEMJUMP Contact Problem with a jump for the multiplier 
    %   Analytical solution and data for the numerical test of the 
    % contact problem with a jump for the multiplier

    methods(Access=public)
        function self = ContactProblemJump(center_x, center_y, radius, N)
            self@ContactProblem(center_x, center_y, radius, N);
        end
        
        function val = u1(self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector}
                y {mustBeVector}
            end
            r = self.radial_params(x, y);
            val = zeros(size(r));
            for i=1:length(r)
                if r(i) > self.radius
                    val(i) = (r(i)^2 - self.radius^2)^2;
                end
            end
         end

         function [dx, dy] = u1_r(self, x, y)
             arguments
                 self ContactProblem
                 x {mustBeVector}
                 y {mustBeVector}
             end
             r = self.radial_params(x, y);
             dx = zeros(size(r));
             dy = zeros(size(r));
             for i=1:length(r)
                if r(i) > self.radius
                    dx(i) = 2 * (x(i) - self.center_x) * 2 * (r(i)^2 - self.radius^2);
                    dy(i) = 2 * (y(i) - self.center_y) * 2 * (r(i)^2 - self.radius^2);
                end
             end
         end

        function val = u2(self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector}
                y {mustBeVector}
            end
            r = self.radial_params(x, y);
            val = zeros(size(r));
        end

        function [dx, dy] = u2_r(self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector}
                y {mustBeVector}
            end
            r = self.radial_params(x, y);
            dx = zeros(size(r));
            dy = zeros(size(r));
        end

        function val = lambda(self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector}
                y {mustBeVector}
            end
            r = self.radial_params(x, y);
            val = zeros(size(r));
            for i = 1:length(val)
                if r(i) <= self.radius
                    val(i) = 8 * self.radius^2;
                end
            end
        end

        function val = f1(self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector}
                y {mustBeVector}
            end
            r = self.radial_params(x,y);
            val = zeros(size(r));
            for i = 1:length(val)
                if r(i) <= self.radius
                    val(i) = -8 * self.radius^2;
                else
                    val(i) = 8 * self.radius^2 - 16 * r(i)^2;
                end
            end
        end

        function val = f2(self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector}
                y {mustBeVector}
            end
            r = self.radial_params(x,y);
            val = zeros(size(r));
            for i = 1:length(val)
                if r(i) <= self.radius
                    val(i) = 8 * self.radius^2;
                end
            end
        end
    end
end

