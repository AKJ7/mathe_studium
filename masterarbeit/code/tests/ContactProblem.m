classdef (Abstract) ContactProblem
    %CONTACTPROBLEM Contact Problem's base class
    %   Base class to represent test data for contact problem
    %   with different data and solution
    
    properties(SetAccess=protected, GetAccess=public)
        center_x {mustBeNumeric}
        center_y {mustBeNumeric}
        radius {mustBeNumeric}
        N {mustBeNumeric}
    end
    
    methods (Access=public)
        function self = ContactProblem(center_x, center_y, radius, N)
            arguments
                center_x (1,1) double {mustBeNumeric, mustBePositive}
                center_y (1,1) double {mustBeNumeric, mustBePositive}
                radius (1,1) double {mustBeNumeric, mustBePositive}
                N (1,1) double {mustBeNumeric, mustBePositive}
            end
            self.center_x = center_x;
            self.center_y = center_y;
            self.radius = radius;
            self.N = N;
        end

        function r = radial_params(self, x, y)
            arguments
                self ContactProblem
                x {mustBeVector, mustBeNonempty}
                y {mustBeVector, mustBeNonempty}
            end
            r = sqrt((x - self.center_x).^2 + (y - self.center_y).^2);
        end

        function plot(self, p, e, t, outputFileName)
            arguments
                self ContactProblem
                p {mustBeMatrix}
                e {mustBeMatrix}
                t {mustBeMatrix}
                outputFileName (1,1) string = ""
            end
            x = p(1,:);
            y = p(2,:);
            u1 = self.u1(x, y);
            u2 = self.u2(x, y);
            axis("equal");
            f1 = figure();
            figure(f1);
            pdeplot(p, e, t, "XYData", u2, "ZData", u2, FaceAlpha=0.9, Mesh="on", ColorMap='jet', ColorBar='off');
            hold("on");
            pdeplot(p ,e, t, "XYData", u1, "ZData", u1, FaceAlpha=0.9, Mesh="on", ColorMap='jet', ColorBar='off');
            hold("off");
            f2 = figure();
            figure(f2);
            lambda = self.lambda(x, y);
            pdeplot(p, e, t, XYData= lambda, ZData=lambda, FaceAlpha=0.9, ColorMap="jet", Mesh="on", Colorbar='off');
            if outputFileName ~= ""
                exportgraphics(f1, outputFileName, "Resolution", 600);
            end
        end
    end

    methods(Abstract, Access=public)
        val = u1(self, x, y);
        val = u2(self, x, y);
        [dx, dy] = u1_r(self, x, y);
        [dx, dy] = u2_r(self, x, y);
        val = f1(self, x, y);
        val = f2(self, x, y);
        val = lambda(self, x, y);
    end
end

