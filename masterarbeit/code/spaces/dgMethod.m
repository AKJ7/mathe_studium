classdef dgMethod < handle
    properties(GetAccess=public, SetAccess=private)
        mesh
        order {mustBeInteger, mustBePositive}
        penalty {mustBeFloat}
        sipg_parameter {mustBeFloat}
    end


    methods(Access=public)
        function self = dgMethod(penalty, sipg_parameter, mesh, order)
            arguments
                penalty (1,1) double
                sipg_parameter (1,1) double
                mesh (1,1) Mesh
                order (1,1) double
            end
            self.penalty = penalty;
            self.sipg_parameter = sipg_parameter;
            self.mesh = mesh;
            self.order = order;
        end

        function [v,b,c] = HatCoefficients(~, xc, yc, ex, ey)
            V=[ones(3,1) xc yc];
            A=V\eye(3,3);
            a=A(1,:); b=A(2,:); c=A(3,:);
            v=a+b*ex+c*ey;
        end

        function [area,b,c] = HatGradients(~, x,y)
            area=polyarea(x,y);
            b=[y(2)-y(3); y(3)-y(1); y(1)-y(2)]/2/area;
            c=[x(3)-x(2); x(1)-x(3); x(2)-x(1)]/2/area;
        end

        function [A,B] = dG1CellAssembler2D(obj, p, t, force)
            nt=size(t,2);
            A=sparse(3*nt,3*nt); % stiffness matrix
            B=zeros(3*nt,1); % load vector
            for i=1:nt
                nodes=t(1:3,i);
                xv=p(1,nodes)';
                yv=p(2,nodes)';
                [area,b,c]=obj.HatGradients(xv,yv);
                dofs=[1:3]+3*(i-1); % element degrees of freedom
                AK=(b*b'+c*c')*area;
                BK=force(mean(xv), mean(yv))*ones(3,1)/3*area;
                A(dofs,dofs)=A(dofs,dofs)+AK;
                B(dofs)=B(dofs)+BK;
            end
        end

        function [P,S] = dG1EdgeAssembler2D(obj, p, t, neighbours)
            nt=size(t,2);
            S=sparse(3*nt,3*nt); % flux matrix
            P=sparse(3*nt,3*nt); % penalty matrix
            edge2node=[2 3; 1 3; 1 2]; % edge-to-node lookup table
            cmat=[2 0; 1 1; 0 2]/2; wvec=[1 4 1]/6; % Simpson’s formula
            for i=1:nt
                pnodes=t(1:3,i); % nodes on "plus" element
                xp=p(1,pnodes)';
                yp=p(2,pnodes)';
                [area,ds,nx,ny]=Triutils(xp,yp);
                for j=1:3 % loop over edges
                    n=neighbours(i,j); % element neighbour
                    if n>i, continue; end % only assemble once on each edge
                    if n<0, n=i; end % boundary?
                    e2n=edge2node(j,:); % nodes on edge
                    ex=cmat*xp(e2n); % x-coordinates of quadrature points
                    ey=cmat*yp(e2n); % y-
                    SE=zeros(6,6);
                    PE=zeros(6,6);
                    mnodes=t(1:3,n); % nodes on "minus" element
                    xm=p(1,mnodes)';
                    ym=p(2,mnodes)';
                    for q=1:length(wvec) % quadrature loop on edge
                        wxlen=wvec(q)*ds(j); % quadrature weight times edge length
                        [vp,bp,cp]= obj.HatCoefficients(xp,yp,ex(q),ey(q));
                        [vm,bm,cm]= obj.HatCoefficients(xm,ym,ex(q),ey(q));
                        jump=[vp -vm]; % jump
                        avgdn=[nx(j)*bp+ny(j)*cp nx(j)*bm+ny(j)*cm]/2; % average
                        PE=PE+jump'*jump*wxlen;
                        SE=SE+jump'*avgdn*wxlen;
                    end
                    dofs=[[1:3]+3*(i-1) [1:3]+3*(n-1)];
                    if n==i % boundary
                        PE=PE(1:3,1:3);
                        SE=SE(1:3,1:3)*2; % no average on boundary
                        dofs=dofs(1:3);
                    end
                    P(dofs,dofs)=P(dofs,dofs)+PE;
                    S(dofs,dofs)=S(dofs,dofs)+SE;
                end
            end
        end

        function [A_ret, B_ret] = dG1PoissonSolver2D(obj, h, contact)
            arguments
                obj 
                h (1,1) double
                contact (1,1) contact_two_membranes 
            end

            % clear all, close all
            % g=Rectg(0,0,1,1); % unit square
            % beta=9; % penalty parameter
            beta=36; % penalty parameter
            alpha=-1; % SIPG parameter
            rectg = Rectg(0,0,1,1);
            geometry = fegeometry(rectg);
            mesh = generateMesh(geometry, "Hmax", h, GeometricOrder="linear");
            [p, e, t] = meshToPet(mesh.Mesh);
            
            neighbours=Tri2Tri(p,t); % element neighbours

            % force = @(x, y) 2*pi^2*sin(pi*x)*sin(pi*y);
            force = @contact.f1;
            % force = @contact.f1;
            [A,B]=obj.dG1CellAssembler2D(p,t,force);
            [P,S]=obj.dG1EdgeAssembler2D(p,t,neighbours);
            A_ret = A -S+alpha*S'+beta/h*P;
            B_ret = B;
            U= A_ret\B_ret;

            % - visualization ---
            nt=size(t,2);
            X=zeros(3*nt,1); Y=zeros(3*nt,1);
            i=t(1,:); j=t(2,:); k=t(3,:);
            X(1:3:end)=p(1,i);
            X(2:3:end)=p(1,j);
            X(3:3:end)=p(1,k);
            Y(1:3:end)=p(2,i); 
            Y(2:3:end)=p(2,j); 
            Y(3:3:end)=p(2,k);
            trisurf(reshape([1:3*nt],3,nt)',X,Y,U);
            xlabel('x_1'), ylabel('x_2');
        end
    end
end