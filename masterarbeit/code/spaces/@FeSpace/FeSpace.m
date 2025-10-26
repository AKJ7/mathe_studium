classdef FeSpace < handle
    
    properties(GetAccess=public, SetAccess=protected)
        mesh
        finiteElement
        x
        y
        dofsx = [];
        dofsy = [];
        vertexCountPerElement = 0;
    end

    properties(Access=private)
        dofs = [];
        freeDofs = [];
    end
    
    methods(Access=public)
        function self = FeSpace(mesh, fes)
            self.mesh = mesh;
            self.finiteElement = fes;
            self.vertexCountPerElement = (fes.order  + 1) * (fes.order + 2) / 2;
        end
        
        function [dofsx, dofsy] = GetDofs(self)
            if isempty(self.dofsx) || isempty(self.dofsy)
                [self.dofsx, self.dofsy] = self.AssembleDofs();
            end
            dofsx = self.dofsx;
            dofsy = self.dofsy;
        end

        function freeDofs = GetFreeDofs(self)
            if isempty(self.freeDofs)
                self.freeDofs = self.AssembleFreeDofs();
            end
            freeDofs = self.freeDofs;
        end

        function [p, e, t] = ToPet(self)
            [dofsx, dofsy] = self.GetDofs();
            p = [reshape(dofsx, 1, []); reshape(dofsy, 1, [])];
            e = [];
            [dofsPerTriangles, elementsCount] = size(dofsx);
            pUnique = zeros(size(p));
            uniqueCount = 0;
            for i=1:size(p,2)
                current = p(:,i);
                uniqueFound = 0;
                for j=1:uniqueCount
                    if current(1,1) == pUnique(1, j) && current(2,1) == pUnique(2, j)
                        uniqueFound = 1;
                        continue;
                    end
                end
                if uniqueFound == 0
                    uniqueCount = uniqueCount + 1;
                    pUnique(:,uniqueCount) = current;
                end
            end
            pUnique = pUnique(:,1:uniqueCount);
            t = zeros(dofsPerTriangles, elementsCount);
            for i=1:elementsCount
                for j=1:dofsPerTriangles
                    t(j,i) = (i - 1) * dofsPerTriangles + j;
                    current = p(:, t(j, i));
                    for k=1:uniqueCount
                        if current(1,1) == pUnique(1,k) && current(2,1) == pUnique(2,k)
                            t(j,i) = k;
                            break;
                        end
                    end
                end
            end
            if dofsPerTriangles == 6
                a = t(2,:);
                t(2,:) = t(3,:);
                t(3,:) = a;
                a = t(3,:);
                t(3,:) = t(6,:);
                t(6,:) = a;
                a = t(4,:);
                t(4,:) = t(6,:);
                t(6,:) = a;
            end
            t(dofsPerTriangles + 1, :) = 1;
            maxIndex = max(t, [], "all");
            p = p(:, 1:maxIndex);
            p = pUnique;

            e1 = self.mesh.boundaries;
            e = self.mesh.boundaries;
            p1 = self.mesh.coordinates;
            boundariesCount = size(e, 2);
            for i=1:boundariesCount
                for j=1:2
                    current = p1(:, e1(j, i));
                    for k=1:uniqueCount
                        if current(1,1) == p(1,k) && current(2,1) == p(2,k)
                            e(j,i) = k;
                        end
                    end
                end
            end

            e = FeSpace.ExtractEdges(p, e);
        end

        function PlotMesh(self, filename)
            arguments
                self FeSpace
                filename (1,1) string = "" 
            end
            f = figure('Name', "Mesh");
            grid off;
            axis tight;
            box off;
            [p, e, t] = self.ToPet();
            pdeplot(p, e, t, NodeLabels="on", ElementLabels="on");
            hold on 
            scatter(p(1,:), p(2,:), "filled","MarkerFaceColor","#77AC30");
            hold off
            if filename ~= ""
                exportgraphics(f, filename);
                fprintf("Exported graphic to '%s'\n", filename);
            end
        end

        function [p, e, t] = ToPet2(self)
            [dofsx, dofsy] = self.GetDofs();
            p = [reshape(dofsx, 1, []); reshape(dofsy, 1, [])];
            e = [];
            [dofsPerTriangles, elementsCount] = size(dofsx);
            t = zeros(dofsPerTriangles, elementsCount);
            for i=1:elementsCount
                for j=1:dofsPerTriangles
                    t(j,i) = (i - 1) * dofsPerTriangles + j;
                    t(j,i) = FeSpace.reIndex(p, p(:, t(j,i)));
                end
            end
            if dofsPerTriangles == 6
                a = t(2,:);
                t(2,:) = t(3,:);
                t(3,:) = a;
                a = t(3,:);
                t(3,:) = t(6,:);
                t(6,:) = a;
                a = t(4,:);
                t(4,:) = t(6,:);
                t(6,:) = a;
            end
            t(dofsPerTriangles + 1, :) = 1;
            maxIndex = max(t, [], "all");
            p = p(:, 1:maxIndex);
        end

        function S = StiffnessAssembler(self, a)
            [p, ~, t] = self.ToPet();
            np = size(p, 2);
            nt = size(t, 2);
            S = zeros(np, np);
            for K = 1:nt
                for current_element = 1:self.finiteElement.order
                    loc2glb = t(3*(current_element - 1) + 1: 3*current_element, K);
                    x = p(1, loc2glb);
                    y = p(2, loc2glb);
                    [area, b, c] = self.HatGradients(x, y);
                    xc = mean(x);
                    yc = mean(y);
                    abar = a(xc, yc);
                    AK = abar*(b*b' + c*c') * area;
                    S(loc2glb, loc2glb) = S(loc2glb, loc2glb) + AK;
                end
            end
        end

        function b = LoadAssembler2D(obj,f)
            [p,~,t] = obj.ToPet();
            np = size(p,2);
            nt = size(t,2);
            b = zeros(np,1);
            for K = 1:nt
                nodes = t(1:obj.vertexCountPerElement, K);
                x = p(1, nodes);
                y = p(2, nodes);
                area = polyarea(x(1:3), y(1:3));
                bK = f(x,y) / 3 * area;
                b(nodes) = b(nodes) + bK;
            end
        end

        function b = LoadAssembler2D2(self, f)
            [x, y] = self.GetDofs();
            np = size(x, 2);
            b = zeros(np, 1);
            for i=1:np
                area = polyarea(x(1:3, i), y(1:3, i));
                bK = f(x(1:3, i), y(1:3, i));
                b() = b() + bK;
            end
        end
    end


    methods(Access=protected)
        [dofsx, dotsy] = AssembleDofs(self)
        freeDofs = AssembleFreeDofs(self)
    end

    methods(Static) 
        function [area, b, c] = HatGradients(x, y)
            area = polyarea(x, y);
            b = [y(2)-y(3); y(3)-y(1); y(1)-y(2)]/2/area;
            c = [x(3)-x(2); x(1)-x(3); x(2)-x(1)]/2/area;
        end

        function e1 = reIndex(inputValue, data)
            sizeP = size(inputValue, 2);
            e1 = nan;
            for i=1:sizeP
                if inputValue(1,i) == data(1,1) && inputValue(2, i) == data(2,1)
                    e1 = i;
                    return;
                end
            end
        end

        function oldEdges = ExtractEdges(p, e)
            oldEdges = e;
            numberBoundaries = size(e,2);
            for i=1:numberBoundaries
                boundary = e(:,i);
                p1 = p(:, boundary(1,1));
                p2 = p(:, boundary(2,1));
                pointsCount = size(p, 2);
                for j=1:pointsCount
                    currentPoint = p(:, j);
                    isInBetween = fem_method.IsInBetween(currentPoint, p1, p2, true);
                    if isInBetween
                        currentEdge = oldEdges(:,i);
                        diff = norm(p1 - currentPoint);
                        newEdge = [j, currentEdge(2, 1), diff, 1, currentEdge(5:end, 1)']';
                        currentEdge(2, 1) = j;
                        currentEdge(4,1) = diff;
                        oldEdges(:,i) = currentEdge;
                        oldEdges = [oldEdges, newEdge];
                    end
                end
            end
        end

        function state = IsInBetween(point, a, b, strict)
            if strict && (all(point == a) || all(point == b))
                state = false;
                return;
            end
            p1 = point - a;
            p2 = b - a;
            crossProduct = p1(1,1) * p2(2,1) - p1(2,1) * p2(1,1);
            if abs(crossProduct) > eps 
                state = false;
                return
            end
            dotProduct =  dot(point - a, b - a);
            if dotProduct < 0
                state = false;
                return
            end
            squaredLengthArea = norm(b - a);
            if dotProduct > squaredLengthArea
                state = false;
                return;
            end
            if all(cross([p1; 0], [p2; 0]) == 0) && norm(p1) > norm(p2)
                state = false;
                return
            end
            state = true;
        end
    end
end

