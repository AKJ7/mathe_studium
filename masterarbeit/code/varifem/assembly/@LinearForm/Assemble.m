function vec = Assemble(self, fes)
arguments
    self LinearForm
    fes FeSpace
end

if all([isempty(self.f), isempty(self.fvec), isempty(self.neuman), isempty(self.robin)])
    error('Linearform:Nocoefficients', 'No coefficients are given');
end
vec = 0;
phi = TestFunction(fes);
DPhi = TestFunctionGradient(fes);
p = fes.finiteElement.order;
if ~isempty(self.f)
    qr = QuadratureRule.IfEmptyOrOrder(self.qrf, p);
    f = CompositeFunction(@Linearform.scalarPart, self.f, phi);
    vec = vec + IntegrateElement(f, qr);
end
if ~isempty(self.qrfvec)
    qr = QuadratureRule.IfEmptyOfOrder(self.qrfvec, p-1);
    f = CompositeFunction(@Linearform.vectorPart, self.fvec, DPhi);
    vec = vec + IntegrateElement(f, qr);
end
dofs = fes.GetDofs(fes);
vec = accumarray(dofs.elements2Dofs(:), vec(:), [dofs.nDofs, 1]);
if ~isempty(self.robin)
    qr = QuadratureRule.IfEmptyOfOrder(self.qrRobin, p, "1D");
    f = CompositeFunction(@LinearForm.robinPart, self.robin, phi);
    idx = GetCombinedBndEdges(fes.mesh, fes.bnd.robin);
    edgeData = IntegrateEdge(f, qr, idx);
    edge2Dofs = dofs.edge2Dofs(:, idx);
    vec = vec + accumarray(edge2Dofs(:), edgeData(:), [dofs.nDofs, 1]);
end
if ~isempty(self.neuman)
    qr = QuadratureRule.IfEmptyOfOrder(self.qrNeuman, p-1, "1D");
    f = CompositeFunction(@LinearForm.neumannPart, self.neuman, phi);
    idx = GetCombinedBndEdges(fes.mesh, fes.bnd.neumann);
    edgeData = IntegrateEdge(f, qr, idx);
    edge2Dofs = dofs.edge2Dofs(:, idx);
    vec = vec + accumarray(edge2Dofs(:), edgeData(:), [dofs.nDofs, 1]);
end

end