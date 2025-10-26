classdef FemSpace < handle
    %FEMSpace Continuous Galerkin routines encapsulated
    % to ease numerical analysis

    properties(GetAccess=public, SetAccess=private)
        hmax {mustBeNumeric}
        geometry
        p {mustBeMatrix}
        t {mustBeMatrix}
        e {mustBeMatrix}
        order {mustBePositive}
        vertexCountPerElement {mustBeInteger}
    end

    properties (Constant)
        shapeFunctions = {@FemSpace.ChangeP1toP1Mesh, @FemSpace.P1shapes; 
            @FemSpace.ChangeP1toP2Mesh, @FemSpace.P2shapes;
            @FemSpace.ChangeP1toP3Mesh, @FemSpace.P3shapes;
            @FemSpace.ChangeP1toP4Mesh, @FemSpace.P4Shapes};
        gaussPrecision = 8;
    end
    
    methods
        function self = FemSpace(mesh, order)
            arguments
                mesh (1,1) Mesh
                order (1,1) double {mustBeInteger, mustBePositive}
            end
            self.order = order;
            [self.p, self.e, self.t] = mesh.meshToPet();
            self.hmax = mesh.size;
            highOrderDiscretizationFunction = self.shapeFunctions{order, 1};
            [self.p, self.e, self.t] = highOrderDiscretizationFunction(self.p, self.e, self.t);
            self.vertexCountPerElement = (order + 2) * (order + 1) / 2; 
        end

        function b = LoadAssembler(self, f)
            arguments
                self FemSpace
                f function_handle
            end
            np = size(self.p, 2);
            nt = size(self.t, 2);
            b = zeros(np, 1);
            [rspts, qwgts] = FemSpace.Gausspoints(self.gaussPrecision);
            shapeFunction = self.shapeFunctions{self.order, 2};   
            for K = 1:nt
                nodes = self.t(1:self.vertexCountPerElement, K);
                x = self.p(1, nodes);
                y = self.p(2, nodes);
                bK = zeros(self.vertexCountPerElement, 1);
                for q=1:length(qwgts)
                    r = rspts(q,1);
                    s = rspts(q,2);
                    [S, ~, ~, detJ, J] = FemSpace.Isopmap(x, y, r, s, shapeFunction);
                    wxarea = qwgts(q) * abs(detJ) / 2;
                    z = [x(1); y(1)] + J * [r; s];
                    bK = bK + f(z(1), z(2)) * S * wxarea;
                end
                b(nodes) = b(nodes) + bK;
            end
        end

        function A = IsoStiffnessAssembler(self)
            arguments
                self FemSpace
            end
            [rspts,qwgts] = FemSpace.Gausspoints(self.gaussPrecision);
            np = size(self.p, 2); 
            nt = size(self.t, 2);
            A = sparse(np, np);
            shapeFunction = self.shapeFunctions{self.order, 2};
            for i=1:nt
                nodes = self.t(1:self.vertexCountPerElement,i);
                x = self.p(1,nodes);
                y = self.p(2,nodes);
                AK = zeros(self.vertexCountPerElement, self.vertexCountPerElement);
                for q=1:length(qwgts)
                    r=rspts(q,1);
                    s=rspts(q,2);
                    [~, dSdx, dSdy, detJ, ~] = FemSpace.Isopmap(x, y, r, s, shapeFunction);
                    wxarea = qwgts(q) * detJ / 2;
                    dS = [dSdx dSdy];
                    AK = AK + dS * dS' * wxarea;
                end
                A(nodes,nodes) = A(nodes,nodes) + AK;
            end
        end

        function [errH1Sum, errH1, errL2Sum, errL2] = ComputeError(self, u1h, u2h, u1, u2, u1_r, u2_r, mu_1, mu_2)
            arguments
                self FemSpace
                u1h {mustBeVector}
                u2h {mustBeVector}
                u1 function_handle 
                u2 function_handle
                u1_r function_handle
                u2_r function_handle
                mu_1 (1,1) double
                mu_2 (1,1) double
            end
            [~, nt] = size(self.t);
            [rspts, qwgts] = FemSpace.Gausspoints(self.gaussPrecision);
            shapeFunction = self.shapeFunctions{self.order, 2};
            errH1 = zeros(nt, 1);
            errL2 = zeros(nt, 1);
            for k = 1:nt
                nodes = self.t(1:self.vertexCountPerElement, k);
                x = self.p(1, nodes);
                y = self.p(2, nodes);
                bK1_H1 = 0;
                bK2_H1 = 0;
                bK1_L2 = 0;
                bK2_L2 = 0;
                for q=1:length(qwgts)
                    r = rspts(q,1);
                    s = rspts(q,2);
                    [S, dSdx, dSdy, detJ, J] = FemSpace.Isopmap(x, y, r, s, shapeFunction);
                    wxarea = qwgts(q) * detJ / 2;
                    z = [x(1); y(1)] + J * [r; s];
                    diff1_local = S' * u1h(nodes) - u1(z(1), z(2));
                    diff2_local = S' * u2h(nodes) - u2(z(1), z(2));
                    bK1_L2 = bK1_L2 + wxarea * (diff1_local' * diff1_local);
                    bK2_L2 = bK2_L2 + wxarea * (diff2_local' * diff2_local);
                    grad_u1h = [dSdx, dSdy]' * u1h(nodes);
                    grad_u2h = [dSdx, dSdy]' * u2h(nodes);
                    [grad_u1x, grad_u1y] = u1_r(z(1), z(2));
                    [grad_u2x, grad_u2y] = u2_r(z(1), z(2));
                    diff1_grad = [grad_u1x; grad_u1y] - grad_u1h;
                    diff2_grad = [grad_u2x; grad_u2y] - grad_u2h;
                    bK1_H1 = bK1_H1 + wxarea * (diff1_grad' * diff1_grad);
                    bK2_H1 = bK2_H1 + wxarea * (diff2_grad' * diff2_grad);
                end
                errH1(k) = mu_1 * bK1_H1 + mu_2 * bK2_H1;
                errL2(k) = mu_1 * bK1_L2 + mu_2 * bK2_L2;
            end
            errH1Sum = sqrt(sum(errH1));
            errL2Sum = sqrt(sum(errL2));
        end

        function m = GetMesh(self)
            m = Mesh(self.p, self.t, self.e, self.hmax, self.order);
        end
    end

    methods(Static)
        function [S,dSdx,dSdy,detJ,J] = Isopmap(x, y, r, s, shapefcn)
            [S,dSdr,dSds]=shapefcn(r,s);
            j11 = dot(dSdr,x); 
            j12 = dot(dSdr,y);
            j21 = dot(dSds,x);
            j22 = dot(dSds,y);
            detJ = (j11*j22-j12*j21);
            dSdx = ( j22*dSdr-j12*dSds)/detJ;
            dSdy = (-j21*dSdr+j11*dSds)/detJ;
            J = [j11, j12; j21, j22]';
        end
        
        function [p, e, t] = ChangeP1toP1Mesh(p, e, t)
            % noop
        end

        function [p, e, t] = ChangeP1toP2Mesh(p, e, t)
            np=size(p,2);
            edges=Tri2Edge(p,t);
            edges=edges+np;
            oldEdges = e;
            i=t(1,:); j=t(2,:); k=t(3,:);
            e=edges(:,1);
            p(1,e)=0.5*(p(1,i)+p(1,j));
            p(2,e)=0.5*(p(2,i)+p(2,j));
            e=edges(:,2);
            p(1,e)=0.5*(p(1,j)+p(1,k));
            p(2,e)=0.5*(p(2,j)+p(2,k));
            e=edges(:,3);
            p(1,e)=0.5*(p(1,k)+p(1,i));
            p(2,e)=0.5*(p(2,k)+p(2,i));
            t(7,:)=t(4,:);
            t(4:6,:)=edges';
            newEdges = FemSpace.ExtractEdges(oldEdges, p);
            e = newEdges;
        end

        function [p, e, t] = ChangeP1toP3Mesh(p, e, t)
            np = size(p, 2);
            nt = size(t, 2);
            edges = Tri2Edge(p,t);           
            edges = edges + np;
            edgesCount = size(unique(edges), 1);
            edges2 = edges + edgesCount;
            oldEdges = e;
            p(:, edges) = nan;
            p(:, edges2) = nan;
            i = t(1,:); j = t(2,:); k = t(3,:);
            edge = edges(:,1);
            edge2 = edges2(:,1);
            edge = edge(isnan(p(1, edge)));
            edge2 = edge2(isnan(p(1, edge2)));
            p(1, edge) = (1/3) * (p(1,j) - p(1,i)) + p(1,i);
            p(2, edge) = (1/3) * (p(2,j) - p(2,i)) + p(2, i);
            p(1, edge2) = (2/3) * (p(1,j) - p(1,i)) + p(1,i);
            p(2, edge2) = (2/3) * (p(2,j) - p(2,i)) + p(2,i);
            edge = edges(:,2);
            edge2 = edges2(:,2);
            nanPoints1 = isnan(p(1, edge));
            nanPoints2 = isnan(p(1, edge2));
            edge = edge(nanPoints1);
            edge2 = edge2(nanPoints2);
            tempEdge1 = (1/3)*(p(1,k) - p(1,j)) + p(1,j);
            tempEdge2 = (1/3)*(p(2,k) - p(2,j)) + p(2,j);
            p(1, edge) = tempEdge1(nanPoints1);
            p(2, edge) = tempEdge2(nanPoints1);
            tempEdge1 = (2/3)*(p(1,k) - p(1,j)) + p(1,j);
            tempEdge2 = (2/3)*(p(2,k) - p(2,j)) + p(2,j);
            p(1, edge2) = tempEdge1(nanPoints2);
            p(2, edge2) = tempEdge2(nanPoints2);
            edge=edges(:,3);
            edge2=edges2(:,3);
            nanPoints1 = isnan(p(1, edge));
            nanPoints2 = isnan(p(1, edge2));
            edge = edge(nanPoints1);
            edge2 = edge2(nanPoints2);
            tempEdge1= 1/3 *(p(1,i) - p(1,k)) + p(1,k);
            tempEdge2= 1/3 * (p(2,i) - p(2,k)) + p(2,k);
            p(1, edge) = tempEdge1(nanPoints1);
            p(2, edge) = tempEdge2(nanPoints1);
            tempEdge1=2/3*(p(1,i) - p(1,k)) + p(1,k);
            tempEdge2=2/3*(p(2,i) - p(2,k)) + p(2,k);
            p(1, edge2)=tempEdge1(nanPoints2);
            p(2, edge2) = tempEdge2(nanPoints2);
            t(11,:)=t(4,:);
            t(4:6, :) = edges';
            t(7:9, :) = edges2';
            for i=1:nt
                centroidX = mean(p(1, t(1:3, i)));
                centroidY = mean(p(2, t(1:3, i)));
                p(:, i + np + edgesCount * 2) = [centroidX, centroidY]';
                t(10, i) = i + np + edgesCount * 2;
                for j=1:3
                    nodes = t(j:3:9, i);
                    inBetween = FemSpace.IsInBetween(p(:, nodes(2)), p(:, nodes(3)), p(:, nodes(1)), true);
                    if (~inBetween) 
                        temp = t(6 + j, i);
                        t(6 + j, i) = t(j + 3, i);
                        t(j + 3, i) = temp;
                    end
                end
            end
            newEdges = FemSpace.ExtractEdges(oldEdges, p);
            e = newEdges;
        end

        function [p, e, t] = ChangeP1toP4Mesh(p, e, t)
            np = size(p,2);
            nt = size(t, 2);
            edges = Tri2Edge(p,t);   
            edges = edges + np;
            edgesCount = size(unique(edges), 1);
            edges2 = edges + edgesCount;
            edges3 = edges + edgesCount * 2;
            oldEdges = e;
            p(:, edges) = nan;
            p(:, edges3) = nan;
            i = t(1, :); j = t(2,:); k=t(3,:);
            edge = edges(:,1);
            edge2 = edges2(:,1);
            edge3 = edges3(:,1);
            p(1, edge) = (1/4) * (p(1,j) - p(1,i)) + p(1,i);
            p(2, edge) = (1/4) * (p(2,j) - p(2,i)) + p(2, i);
            p(1, edge2) = (2/4) * (p(1,j) - p(1,i)) + p(1,i);
            p(2, edge2) = (2/4) * (p(2,j) - p(2,i)) + p(2,i);
            p(1, edge3) = (3/4) * (p(1,j) - p(1,i)) + p(1,i);
            p(2, edge3) = (3/4) * (p(2,j) - p(2,i)) + p(2,i);
            edge = edges(:,2);
            edge2 = edges2(:,2);
            edge3 = edges3(:,2);
            nanPoints1 = isnan(p(1, edge));
            nanPoints3 = isnan(p(1, edge3));
            edge = edge(nanPoints1);
            edge3 = edge3(nanPoints3);
            tempEdge1 = (1/4)*(p(1,k) - p(1,j)) + p(1,j);
            tempEdge3 = (1/4)*(p(2,k) - p(2,j)) + p(2,j);
            p(1, edge) = tempEdge1(nanPoints1);
            p(2, edge) = tempEdge3(nanPoints1);
            p(1, edge2) = (2/4)*(p(1,k) - p(1,j)) + p(1,j);
            p(2, edge2) = (2/4)*(p(2,k) - p(2,j)) + p(2,j);
            tempEdge1 = (3/4)*(p(1,k) - p(1,j)) + p(1,j);
            tempEdge3 = (3/4)*(p(2,k) - p(2,j)) + p(2,j);
            p(1, edge3) = tempEdge1(nanPoints3);
            p(2, edge3) = tempEdge3(nanPoints3);
            edge=edges(:,3);
            edge2=edges2(:,3);
            edge3=edges3(:,3);
            nanPoints1 = isnan(p(1, edge));
            nanPoints3 = isnan(p(1, edge3));
            edge = edge(nanPoints1);
            edge3 = edge3(nanPoints3);
            tempEdge1 = 1/4*(p(1,i) - p(1,k)) + p(1,k); 
            tempEdge2 = 1/4*(p(2,i) - p(2,k)) + p(2,k); 
            p(1,edge) = tempEdge1(nanPoints1);
            p(2,edge) = tempEdge2(nanPoints1);
            p(1,edge2) = 2/4*(p(1,i) - p(1,k)) + p(1,k);
            p(2,edge2) = 2/4*(p(2,i) - p(2,k)) + p(2,k);
            tempEdge1 = 3/4*(p(1,i) - p(1,k)) + p(1,k); 
            tempEdge2 = 3/4*(p(2,i) - p(2,k)) + p(2,k); 
            p(1,edge3) = tempEdge1(nanPoints3);
            p(2,edge3) = tempEdge2(nanPoints3);
            t(16,:)=t(4,:);
            t(4:6, :) = edges';
            t(7:9, :) = edges2';
            t(10:12, :) = edges3';
            for i=1:nt
                for j=1:3
                    nodes = t(j:3:12, i);
                    inBetween = FemSpace.IsInBetween(p(:, nodes(2)), p(:, nodes(3)), p(:, nodes(1)), true);
                    if (~inBetween)
                        temp = t(9 + j, i);
                        t(9 + j, i) = t(j + 3, i);
                        t(j + 3, i) = temp;
                    end
                end
                nodes = t(:, i);
                p1 = 1 / 3 * (p(:, nodes(11)) - p(:, nodes(4))) + p(:, nodes(4));
                p3 = 2 / 3 * (p(:, nodes(11)) - p(:, nodes(4))) + p(:, nodes(4));
                p2 = 1 / 2 * (p(:, nodes(8)) - p(:, nodes(7))) + p(:, nodes(7));
                p(:, i + np + edgesCount * 3) = p1;
                p(:, i + np + edgesCount * 3 + nt) = p2;
                p(:, i + np + edgesCount * 3 + nt * 2) = p3;
                t(13, i) = i + np + edgesCount * 3;
                t(14, i) = i + np + edgesCount * 3 + nt;
                t(15, i) = i + np + edgesCount * 3 + nt*2;
            end
            newEdges = FemSpace.ExtractEdges(oldEdges, p);
            e = newEdges;
        end

        function oldEdges = ExtractEdges(e, p)
            oldEdges = e;
            numberBoundaries = size(e,2);
            for i=1:numberBoundaries
                boundary = e(:,i);
                p1 = p(:, boundary(1,1));
                p2 = p(:, boundary(2,1));
                pointsCount = size(p, 2);
                for j=1:pointsCount
                    currentPoint = p(:, j);
                    isInBetween = FemSpace.IsInBetween(currentPoint, p1, p2, true);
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
    
        function [S,dSdr,dSds] = P1shapes(r,s)
            S = [1-r-s; r; s];
            dSdr = [-1; 1; 0];
            dSds = [-1; 0; 1];
        end

        function [S,dSdr,dSds] = P2shapes(r,s)
            S = [2*r^2 + 4*r*s - 3*r + 2*s^2 - 3*s + 1, 2*r^2 - r, 2*s^2 - s, 4*r - 4*r*s - 4*r^2, 4*r*s, 4*s - 4*r*s - 4*s^2]';
            dSdr = [4*r + 4*s - 3, 4*r - 1, 0, 4 - 4*s - 8*r, 4*s, -4*s]';
            dSds = [4*r + 4*s - 3, 0, 4*s - 1, -4*r, 4*r, 4 - 8*s - 4*r]'; 
        end

        function [S, dSdr, dSds] = P3shapes(r, s)
            S = [- 4.5*r^3 - 13.5*r^2*s + 9*r^2 - 13.5*r*s^2 + 18*r*s - 5.5*r - 4.5*s^3 + 9*s^2 - 5.5*s + 1, 4.5*r^3 - 4.5*r^2 + r, 4.5*s^3 - 4.5*s^2 + s, 13.5*r^3 + 27*r^2*s - 22.5*r^2 + 13.5*r*s^2 - 22.5*r*s + 9*r, 13.5*s*r^2 - 4.5*s*r, 4.5*r*s - 4.5*s - 13.5*r*s^2 + 18*s^2 - 13.5*s^3, 4.5*r*s - 4.5*r - 13.5*r^2*s + 18*r^2 - 13.5*r^3, 13.5*r*s^2 - 4.5*r*s, 13.5*r^2*s + 27*r*s^2 - 22.5*r*s + 13.5*s^3 - 22.5*s^2 + 9*s, - 27*r^2*s - 27*r*s^2 + 27*r*s]';
            dSdr = [- 13.5*r^2 - 27.0*r*s + 18*r - 13.5*s^2 + 18*s - 5.5, 13.5*r^2 - 9.0*r + 1, 0, 40.5*r^2 + 54*r*s - 45.0*r + 13.5*s^2 - 22.5*s + 9, 27.0*r*s - 4.5*s, - 13.5*s^2 + 4.5*s, 36*r + 4.5*s - 27.0*r*s - 40.5*r^2 - 4.5, 13.5*s^2 - 4.5*s, 27.0*r*s - 22.5*s + 27*s^2, 27*s - 54*r*s - 27*s^2]';
            dSds = [- 13.5*r^2 - 27.0*r*s + 18*r - 13.5*s^2 + 18*s - 5.5, 0, 13.5*s^2 - 9.0*s + 1, 27.0*r*s - 22.5*r + 27*r^2, 13.5*r^2 - 4.5*r, 4.5*r + 36*s - 27.0*r*s - 40.5*s^2 - 4.5, - 13.5*r^2 + 4.5*r, 27.0*r*s - 4.5*r, 13.5*r^2 + 54*r*s - 22.5*r + 40.5*s^2 - 45.0*s + 9, 27*r - 54*r*s - 27*r^2]';
        end

        function [S, dSdr, dSds] = P4Shapes(r,s )
            S = [10.6667*r^4 + 42.6667*r^3*s - 26.6667*r^3 + 64*r^2*s^2 - 80*r^2*s + 23.3333*r^2 + 42.6667*r*s^3 - 80*r*s^2 + 46.6667*r*s - 8.33333*r + 10.6667*s^4 - 26.6667*s^3 + 23.3333*s^2 - 8.33333*s + 1, 10.6667*r^4 - 16*r^3 + 7.33333*r^2 - r, 10.6667*s^4 - 16*s^3 + 7.33333*s^2 - s, - 42.6667*r^4 - 128*r^3*s + 96*r^3 - 128*r^2*s^2 + 192*r^2*s - 69.3333*r^2 - 42.6667*r*s^3 + 96*r*s^2 - 69.3333*r*s + 16*r, 42.6667*s*r^3 - 32*s*r^2 + 5.33333*s*r, 5.33333*s - 5.33333*r*s + 32*r*s^2 - 42.6667*r*s^3 - 37.3333*s^2 + 74.6667*s^3 - 42.6667*s^4, 64*r^4 + 128*r^3*s - 128*r^3 + 64*r^2*s^2 - 144*r^2*s + 76*r^2 - 16*r*s^2 + 28*r*s - 12*r, 64*r^2*s^2 - 16*r^2*s - 16*r*s^2 + 4*r*s, 64*r^2*s^2 - 16*r^2*s + 128*r*s^3 - 144*r*s^2 + 28*r*s + 64*s^4 - 128*s^3 + 76*s^2 - 12*s, 5.33333*r - 5.33333*r*s + 32*r^2*s - 42.6667*r^3*s - 37.3333*r^2 + 74.6667*r^3 - 42.6667*r^4, 42.6667*r*s^3 - 32*r*s^2 + 5.33333*r*s, - 42.6667*r^3*s - 128*r^2*s^2 + 96*r^2*s - 128*r*s^3 + 192*r*s^2 - 69.3333*r*s - 42.6667*s^4 + 96*s^3 - 69.3333*s^2 + 16*s, 128*r^3*s + 256*r^2*s^2 - 224*r^2*s + 128*r*s^3 - 224*r*s^2 + 96*r*s, - 128*r^3*s - 128*r^2*s^2 + 160*r^2*s + 32*r*s^2 - 32*r*s, - 128*r^2*s^2 + 32*r^2*s - 128*r*s^3 + 160*r*s^2 - 32*r*s]';
            dSdr = [42.6668*r^3 + 128.0001*r^2*s - 80.0001*r^2 + 128*r*s^2 - 160*r*s + 46.6666*r + 42.6667*s^3 - 80*s^2 + 46.6667*s - 8.33333, 42.6668*r^3 - 48*r^2 + 14.66666*r - 1, 0, - 170.6668*r^3 - 384*r^2*s + 288*r^2 - 256*r*s^2 + 384*r*s - 138.6666*r - 42.6667*s^3 + 96*s^2 - 69.3333*s + 16, 128.0001*s*r^2 - 64*s*r + 5.33333*s, - 42.6667*s^3 + 32*s^2 - 5.33333*s, 256*r^3 + 384*r^2*s - 384*r^2 + 128*r*s^2 - 288*r*s + 152*r - 16*s^2 + 28*s - 12, 4*s - 32*r*s + 128*r*s^2 - 16*s^2, 28*s - 32*r*s + 128*r*s^2 - 144*s^2 + 128*s^3, 64*r*s - 5.33333*s - 74.6666*r - 128.0001*r^2*s + 224.0001*r^2 - 170.6668*r^3 + 5.33333, 42.6667*s^3 - 32*s^2 + 5.33333*s, - 128.0001*r^2*s - 256*r*s^2 + 192*r*s - 128*s^3 + 192*s^2 - 69.3333*s, 384*r^2*s + 512*r*s^2 - 448*r*s + 128*s^3 - 224*s^2 + 96*s, - 384*r^2*s - 256*r*s^2 + 320*r*s + 32*s^2 - 32*s, 64*r*s - 32*s - 256*r*s^2 + 160*s^2 - 128*s^3]';
            dSds = [42.6667*r^3 + 128*r^2*s - 80*r^2 + 128.0001*r*s^2 - 160*r*s + 46.6667*r + 42.6668*s^3 - 80.0001*s^2 + 46.6666*s - 8.33333, 0, 42.6668*s^3 - 48*s^2 + 14.66666*s - 1, - 128*r^3 - 256*r^2*s + 192*r^2 - 128.0001*r*s^2 + 192*r*s - 69.3333*r, 42.6667*r^3 - 32*r^2 + 5.33333*r, 64*r*s - 74.6666*s - 5.33333*r - 128.0001*r*s^2 + 224.0001*s^2 - 170.6668*s^3 + 5.33333, 28*r - 32*r*s + 128*r^2*s - 144*r^2 + 128*r^3, 4*r - 32*r*s + 128*r^2*s - 16*r^2, 128*r^2*s - 16*r^2 + 384*r*s^2 - 288*r*s + 28*r + 256*s^3 - 384*s^2 + 152*s - 12, - 42.6667*r^3 + 32*r^2 - 5.33333*r, 128.0001*r*s^2 - 64*r*s + 5.33333*r, - 42.6667*r^3 - 256*r^2*s + 96*r^2 - 384*r*s^2 + 384*r*s - 69.3333*r - 170.6668*s^3 + 288*s^2 - 138.6666*s + 16, 128*r^3 + 512*r^2*s - 224*r^2 + 384*r*s^2 - 448*r*s + 96*r, 64*r*s - 32*r - 256*r^2*s + 160*r^2 - 128*r^3, - 256*r^2*s + 32*r^2 - 384*r*s^2 + 320*r*s - 32*r]';
        end

        function [rspts,qwgts] = Gausspoints(order)
            switch order
                case 1
                    qwgts = [1];
                    rspts = [0.333333333333333 0.333333333333333];
                case 2
                    qwgts = [0.333333333333333 
                        0.333333333333333 
                        0.333333333333333];
                    rspts = [0.166666666666667 0.666666666666667; 
                        0.166666666666667 0.166666666666667;
                        0.666666666666667 0.166666666666667];
                case 3
                    qwgts = [-0.5625
                        0.520833333333333
                        0.520833333333333
                        0.520833333333333];
                    rspts = [0.333333333333333 0.333333333333333; 
                        0.2 0.6;
                        0.2 0.2 
                        0.6 0.2];
                case 4
                    qwgts = [0.223381589678011
                        0.223381589678011
                        0.223381589678011
                        0.109951743655322
                        0.109951743655322
                        0.109951743655322];	
                    rspts = [0.445948490915965 0.108103018168070; 
                        0.445948490915965 0.445948490915965;
                        0.108103018168070 0.445948490915965; 
                        0.091576213509771 0.816847572980459;
                        0.091576213509771 0.091576213509771; 
                        0.816847572980459 0.091576213509771];
                case 5
                    qwgts = [0.225
                        0.132394152788506
                        0.132394152788506
                        0.132394152788506
                        0.125939180544827
                        0.125939180544827
                        0.125939180544827];
                    rspts = [0.333333333333333 0.333333333333333;
                        0.470142064105115 0.059715871789770;
                        0.470142064105115 0.470142064105115; 
                        0.059715871789770 0.470142064105115;
                        0.101286507323456 0.797426985353087; 
                        0.101286507323456 0.101286507323456;
                        0.797426985353087 0.101286507323456];
                case 6
                    qwgts = [0.050844906370207
                        0.050844906370207
                        0.050844906370207
                        0.082851075618374
                        0.082851075618374
                        0.082851075618374
                        0.082851075618374
                        0.082851075618374
                        0.082851075618374
                        0.116786275726379
                        0.116786275726379
                        0.116786275726379];
                    rspts = [0.063089014491502 0.873821971016996; 
                        0.063089014491502 0.063089014491502;
                        0.873821971016996 0.063089014491502;
                        0.053145049844817 0.636502499121399;
                        0.310352451033784 0.053145049844817;
                        0.636502499121399 0.310352451033784;
                        0.310352451033784 0.636502499121399;
                        0.053145049844817 0.310352451033784;
                        0.636502499121399 0.053145049844817;
                        0.249286745170910 0.501426509658179;
                        0.249286745170910 0.249286745170910; 
                        0.501426509658179 0.249286745170910];
                case 7
                    qwgts = [-0.149570044467682
                        0.053347235608838
                        0.053347235608838
                        0.053347235608838
                        0.077113760890257
                        0.077113760890257
                        0.077113760890257
                        0.077113760890257
                        0.077113760890257
                        0.077113760890257
                        0.175615257433208
                        0.175615257433208
                        0.175615257433208];
                    rspts =[0.333333333333333 0.333333333333333
                        0.065130102902216 0.869739794195568
                        0.065130102902216 0.065130102902216
                        0.869739794195568 0.065130102902216
                        0.048690315425316 0.638444188569810
                        0.312865496004874 0.048690315425316
                        0.638444188569810 0.312865496004874
                        0.312865496004874 0.638444188569810
                        0.048690315425316 0.312865496004874
                        0.638444188569810 0.048690315425316
                        0.260345966079040 0.479308067841920
                        0.260345966079040 0.260345966079040
                        0.479308067841920 0.260345966079040];
                case 8
                    qwgts = [0.144315607677787
                        0.095091634267285
                        0.095091634267285
                        0.095091634267285
                        0.103217370534718
                        0.103217370534718
                        0.103217370534718
                        0.027230314174435
                        0.027230314174435
                        0.027230314174435
                        0.027230314174435
                        0.027230314174435
                        0.027230314174435
                        0.032458497623198
                        0.032458497623198
                        0.032458497623198];
                    rspts = [0.333333333333333 0.333333333333333;
                        0.459292588292723 0.081414823414554;
                        0.459292588292723 0.459292588292723;
                        0.081414823414554 0.459292588292723;
                        0.170569307751760 0.658861384496480;
                        0.170569307751760 0.170569307751760;
                        0.658861384496480 0.170569307751760;
                        0.008394777409958 0.728492392955404;
                        0.263112829634638 0.008394777409958;
                        0.728492392955404 0.263112829634638;
                        0.263112829634638 0.728492392955404;
                        0.008394777409958 0.263112829634638;
                        0.728492392955404 0.008394777409958;
                        0.050547228317031 0.898905543365938;
                        0.050547228317031 0.050547228317031;
                        0.898905543365938 0.050547228317031];
                case 9
                    qwgts = [0.097135796282799
                        0.031334700227139
                        0.031334700227139
                        0.031334700227139
                        0.077827541004774
                        0.077827541004774
                        0.077827541004774
                        0.079647738927210
                        0.079647738927210
                        0.079647738927210
                        0.043283539377289
                        0.043283539377289
                        0.043283539377289
                        0.043283539377289
                        0.043283539377289
                        0.043283539377289
                        0.025577675658698
                        0.025577675658698
                        0.025577675658698];
                    rspts = [
                    0.333333333333333 0.333333333333333;
                    0.489682519198738 0.020634961602525;
                    0.489682519198738 0.489682519198738;
                    0.020634961602525 0.489682519198738;
                    0.437089591492937 0.125820817014127;
                    0.437089591492937 0.437089591492937;
                    0.125820817014127 0.437089591492937;
                    0.188203535619033 0.623592928761935;
                    0.188203535619033 0.188203535619033;
                    0.623592928761935 0.188203535619033;
                    0.036838412054736 0.741198598784498;
                    0.221962989160766 0.036838412054736;
                    0.741198598784498 0.221962989160766;
                    0.221962989160766 0.741198598784498;
                    0.036838412054736 0.221962989160766;
                    0.741198598784498 0.036838412054736;
                    0.044729513394453 0.910540973211095;
                    0.044729513394453 0.044729513394453;
                    0.910540973211095 0.044729513394453];
                case 10
                    qwgts = [0.090817990382754
                    0.036725957756467
                    0.036725957756467
                    0.036725957756467
                    0.072757916845420
                    0.072757916845420
                    0.072757916845420
                    0.072757916845420
                    0.072757916845420
                    0.072757916845420
                    0.028327242531057
                    0.028327242531057
                    0.028327242531057
                    0.028327242531057
                    0.028327242531057
                    0.028327242531057
                    0.009421666963733
                    0.009421666963733
                    0.009421666963733
                    0.009421666963733
                    0.009421666963733
                    0.009421666963733
                    0.045321059435528
                    0.045321059435528
                    0.045321059435528];
                    rspts = [
                    0.333333333333333 0.333333333333333
                    0.485577633383657 0.028844733232685
                    0.485577633383657 0.485577633383657
                    0.028844733232685 0.485577633383657
                    0.141707219414880 0.550352941820999
                    0.307939838764121 0.141707219414880
                    0.550352941820999 0.307939838764121
                    0.307939838764121 0.550352941820999
                    0.141707219414880 0.307939838764121
                    0.550352941820999 0.141707219414880
                    0.025003534762686 0.728323904597411
                    0.246672560639903 0.025003534762686
                    0.728323904597411 0.246672560639903
                    0.246672560639903 0.728323904597411
                    0.025003534762686 0.246672560639903
                    0.728323904597411 0.025003534762686
                    0.009540815400299 0.923655933587500
                    0.066803251012200 0.009540815400299
                    0.923655933587500 0.066803251012200
                    0.066803251012200 0.923655933587500
                    0.009540815400299 0.066803251012200
                    0.923655933587500 0.009540815400299
                    0.109481575485037 0.781036849029926
                    0.109481575485037 0.109481575485037
                    0.781036849029926 0.109481575485037];
                otherwise
                    error('Unsupported order: %d. Expected orders between: %d and %d\n', order, 0, 10);
            end
        end

    end
end

