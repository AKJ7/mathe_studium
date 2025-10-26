classdef SolverConvergence < handle
    %SOLVERCONVERGENCE Plot convergence rate of solver 
    
    properties
        femSpace
        contact
        mesh
        g1
        g2
        m_star
        convergence_figure
        convergence
        convergencel2
        max_iteration
        u1
        u2
    end
    
    methods
        function self = SolverConvergence(femSpace, contact, mesh, g1, g2, m_star)
            arguments
                femSpace (1,1) FemSpace
                contact
                mesh (1,1) Mesh
                g1 
                g2 
                m_star 
            end
            self.femSpace = femSpace;
            self.contact = contact;
            self.mesh = mesh;
            self.g1 = g1;
            self.g2 = g2;
            self.m_star = m_star;
            self.convergence_figure = figure();
            self.max_iteration = 0;
            self.u1 = zeros(size(g1));
            self.u2 = zeros(size(g2));
        end
        
        function PlotConvergence(self, src, data)
            arguments
                self SolverConvergence
                src SemismoothNewton
                data IterativSolverEventData
            end
            x_h = data.currentData;
            fixed = self.mesh.GetFixedEdges();
            free = self.mesh.GetFreeEdges();
            x_h1 = zeros(self.mesh.dof, 1);
            x_h1(fixed) = self.g1(fixed);
            x_h1(free) = x_h(1:self.m_star, 1);
            x_h2 = zeros(self.mesh.dof, 1);
            x_h2(fixed) = self.g2(fixed);
            x_h2(free) = x_h(self.m_star + 1: self.m_star + self.m_star, 1);

            % 
            [errH1Sum, errH1, errL2Sum, errL2] = self.femSpace.ComputeError(x_h1, x_h2, @(x, y) self.contact.u1(x, y), @(x, y) self.contact.u2(x, y), ...
                @(x, y) self.contact.u1_r(x,y), @(x, y) self.contact.u2_r(x, y), 1, 1);
            fprintf("%e, ", errH1Sum);
            self.convergence(data.currentIteration) = errH1Sum;
            self.convergencel2(data.currentIteration) = errL2Sum;
            self.max_iteration = data.currentIteration;
        end
    end
end

