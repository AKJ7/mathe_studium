function val = RobinPart(robin, phi)
arguments
    robin (:,1) {mustBeVector}
    phi (:,1) {mustBeVector}
end
    val = robin.*phi;
end