classdef FeSpace < handle
    
    properties(GetAccess=public, SetAccess=protected)
        mesh (1,1) 
        finiteElement (1,1)
        bnd
    end

    properties(Access=private)
        dofs
        freeDofs
    end

    properties(Access=private)
        listenerHandle
    end
    
    methods(Access=public)
        function self = FeSpace(mesh, fes, bnd)
            arguments
                mesh 
                fes FiniteElement
                bnd.dirichlet = []
                bnd.neumann = []
                bnd.robin = []
            end
            self.listenerHandle = mesh.listener('JustRefined', @self.handleChangedMesh);
            self.dofs = [];
            self.freeDofs = [];
            self.mesh = mesh;
            self.finiteElement = fes;
            self.bnd = bnd;
            if all(structfun(@isempty, bnd))
                self.bnd.dirichlet = ':';
            end
            bndNames = {'dirichlet', 'neumann', 'robin'};
            referenceCount = zeros(1, mesh.nBoundaries);
            for k=1:numel(bndNames)
                idx = self.bnd.(bndNames{k});
                if ~ischar(idx)
                    mustBeInRange(idx, 1, mesh.nBoundaries);
                end
                referenceCount(idx) = referenceCount(idx) + 1;
            end
            if any(referenceCount ~= 1)
                error('FeSpace:invalidBoundary', 'Every boundary part must be connected to exacty one');
            end
        end

        function dofs = GetDofs(self)
            if isempty(self.dofs)
                self.dofs = self.AssembleDofs();
            end
            dofs = self.dofs;
        end

        function freeDofs = GetFreeDofs(self)
            if isempty(self.freeDofs)
                self.freeDofs = self.AssembleFreeDofs();
            end
            freeDofs = self.freeDofs;
        end

        dofs = CreateVertexDofs(self, idx);
        dofs = CreateInnerEdgeDofs(self, idx);
        dofs = CreateInnerElementDofs(self, idx);
    end
    
    methods(Access=protected)
        dofs = AssembleDofs(self);
        freeDofs = AssembleFreeDofs(self);
    end

    methods(Access=private)
        handleChangedMesh(self, src, event);
    end
end

