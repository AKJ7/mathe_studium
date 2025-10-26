classdef HigherOrderH1dG
    
    properties
        order
        r
        s
        x
        y
        np
        numberElements = 0
        NODETOL = 1e-12
    end
    
    methods
        function self = HigherOrderH1dG(geometry, hmax, order)
            self.order = order;
            [nodex, nodey] = Nodes2D(self.order);
            [self.r, self.s] = xytors(nodex,nodey);
            % build coordinates of all the nodes
            mesh = Mesh.LoadFromGeometry(geometry, hmax);
            va = mesh.elements(1, :)';
            vb = mesh.elements(2, :)';
            vc = mesh.elements(3, :)';
            VX = mesh.coordinates(1, :);
            VY = mesh.coordinates(1, :);
            self.x = 0.5*(-(self.r + self.s) * VX(va)+(1 + self.r) * VX(vb)+(1 + self.s) * VX(vc));
            self.y = 0.5*(-(self.r + self.s) * VY(va)+(1 + self.r) * VY(vb)+(1 + self.s) * VY(vc));
            % find all the nodes that lie on each edge
            fmask1 = find( abs(self.s+1) < self.NODETOL)';
            self.np = ((self.order + 1) * (self.order + 2))  / 2;
            self.numberElements = size(mesh.elements, 2);
        end
        
        function Plot(self)
            
        end

        function A = AssembleStiffness(self)
            dataSize = self.numberElements * self.np;
            A = zeros(dataSize);
            g = zeros(dataSize, 1);
            for i = 1: dataSize
                g(i) = 1.0;
                gmat = reshape(g, self.np, self.numberElements);
                Avec = PoissonCstabRHS1D(gmat);
                A(:, i) = reshape(Avec, self.numberElements * self.np, 1);
                g(i) = 0.0;
            end
        end


        function [A, b] = Assemble(self)
            % A = spalloc(3, 2);
            % b = zeros(3, 3);
            A = 2;
            b = 0;
             
            % Build reference element matrices
            V = Vandermonde2D(self.order,self.r, self.s); 
            invV = inv(V);
            MassMatrix = invV'*invV;
            [Dr,Ds] = Dmatrices2D(self.order, self.r, self.s, V);
            [rx, sx, ry, sy, J] = GeometricFactors2D(self.x, self.y, Dr, Ds);
            f = -J .* ((invV' * invV) * sin(self.x));
            % A = ;
            % solvec = A \ f(:);
            % u = reshape(solvec, self.np, self.numberElements);
        end
    end
end

