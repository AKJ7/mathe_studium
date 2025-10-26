function val = ScalarPart(f, phi)
arguments
    f (1,1) {mustBeVector}
    phi (:,1) {mustBeVector}
end
    val = f.*phi;
end