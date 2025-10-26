function val = VectorPart(fVec, DPhi)
arguments
    fVec (:,1) {mustBeVector}
    DPhi (:,1) {mustBeVector}
end
    sizeFVec = size(fVec, 1);
    assert(sizeFVec > 1, "fVec must be a vector");
    val = fVec.*DPhi;
end