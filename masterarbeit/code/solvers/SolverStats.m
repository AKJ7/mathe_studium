classdef SolverStats < handle
    %SOLVERSTATS Store and print iteration information
    %   coming from a solver
    
    properties(SetAccess=private, GetAccess=public)
        maxIterations {mustBeNumeric, mustBePositive}
        femSpace
        contact
        mesh
        g1
        g2 
        m_star
        fixed
        free
    end
    
    methods(Access=public)
        function self = SolverStats(femSpace, contact, mesh, g1, g2, m_star)
            arguments
                femSpace (1,1) FemSpace
                contact ContactProblem
                mesh Mesh
                g1 {mustBeVector}
                g2 {mustBeVector}
                m_star (1,1) double
            end
            self.femSpace = femSpace;
            self.contact = contact;
            self.mesh = mesh;
            self.g1 = g1;
            self.g2 = g2;
            self.m_star = m_star;
            self.fixed = self.mesh.GetFixedEdges();
            self.free = self.mesh.GetFreeEdges();
        end

        function self = LogIterationStatistics(self, src, data)
        arguments
            self SolverStats
            src SemismoothNewton
            data IterativSolverEventData 
        end
            x_h = data.currentData;
            x_h1 = zeros(self.mesh.dof, 1);
            x_h1(self.fixed) = self.g1(self.fixed);
            x_h1(self.free) = x_h(1:self.m_star, 1);
            x_h2 = zeros(self.mesh.dof, 1);
            x_h2(self.fixed) = self.g2(self.fixed);
            x_h2(self.free) = x_h(self.m_star + 1: self.m_star + self.m_star, 1);
            [errH1Sum, ~, ~, ~] = self.femSpace.ComputeError(x_h1, x_h2, @(x, y) self.contact.u1(x, y), @(x, y) self.contact.u2(x, y), @(x, y) self.contact.u1_r(x,y), @(x, y) self.contact.u2_r(x, y), 1, 1);
            fprintf("Iteration: %d. Residual: %e, Threshold %e, Error: %e\n", data.currentIteration, data.residual, data.threshold, errH1Sum);
            if (self.maxIterations > data.currentIteration)
                error("Invalid iteration received. Expected at least: %d. Got %d", self.maxIterations, data.currentIteration);
            end
            self.maxIterations = data.currentIteration;
        end
    end
end

