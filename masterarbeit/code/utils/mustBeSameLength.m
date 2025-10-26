function mustBeSameLength(A, B, dim)
    %MUSTBESAMELENGTH Assert that arguments are of the same size at given dimension

    if nargin == 3
        sizeA = size(A, dim);
        sizeB = size(B, dim);
    else
        sizeA = size(A);
        sizeB = size(B);
    end 
    if ~all(sizeA == sizeB)
        throwAsCaller(MException('mustBeSameLength:validationError', ['Argument mismatch! ' ...
            'Expected: (%d,%d). Got: (%d,%d).'], sizeA(1,1), sizeA(1,2), sizeB(1,1), sizeB(1,2)));

    end
end