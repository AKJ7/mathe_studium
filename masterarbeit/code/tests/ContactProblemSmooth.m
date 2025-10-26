classdef ContactProblemSmooth < ContactProblem
    %CONTACTPROBLEMSMOOTH Contact Problem with smooth solution
    %   Analytical solution and data for the numerical test of the 
    % contact problem with a smooth solution
    
    methods (Access=public)
        function self = ContactProblemSmooth(center_x, center_y, radius, N)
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
            for i = 1:length(val)
                if r(i) >= self.radius
                    val(i) = (r(i)^2 - self.radius^2)^self.N;
                end
            end
        end

        function [dx, dy] = u1_r (self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector}
                y {mustBeVector}
            end
            r = self.radial_params(x, y);
            dx = zeros(size(r));
            dy = zeros(size(r));
            for i = 1:length(dx)
                if r(i) >= self.radius
                    dx(i) = 2 * self.N * (x(i) - self.center_x) * (r(i)^2 - self.radius^2)^(self.N - 1);
                    dy(i) = 2 * self.N * (y(i) - self.center_y) * (r(i)^2 - self.radius^2)^(self.N - 1);
                end
            end
        end

        function val = u2(self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector}
                y {mustBeVector}
            end
            val = -self.u1(x, y);
        end

        function [dx, dy] = u2_r(self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector}
                y {mustBeVector}
            end
            [dx, dy] = self.u1_r(x, y);
            dx = -dx;
            dy = -dy;
        end

        function val = f2(self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector}
                y {mustBeVector}
            end
            val = -self.f1(x, y);
        end

        function val = f1(self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector}
                y {mustBeVector}
            end
            r = self.radial_params(x, y);
            val = zeros(size(r));
            for i = 1:length(r)
                if r(i) >= self.radius
                    val(i) = -4 * self.N * (r(i)^2 - self.radius^2)^(self.N - 2) * (self.N * r(i)^2 - self.radius^2);
                else
                    val(i) = -1000 * r(i)^3 * (self.radius^2 - r(i)^2)^3;
                end
            end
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
                if r(i) < self.radius
                    val(i) = 1000 * r(i).^3 * (self.radius.^2 - r(i).^2).^3;
                end
            end
        end

    end
end

