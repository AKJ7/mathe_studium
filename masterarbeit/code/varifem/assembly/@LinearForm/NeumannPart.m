function val = NeumannPart(neumann, phi)
arguments
    neumann (1,1) {mustBeVector}
    phi (:,1) {mustBeVector}
end
    val = neumann.*phi;
end