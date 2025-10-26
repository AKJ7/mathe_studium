function mustBeOfSize(A, dims, expectedSize)
    %MUSTBEOFSIZE Assert that argument A at given dimension is of valid size
    arguments
        A (:,:) double {mustBeMatrix}
        dims (1,:) double {mustBeVector}
        expectedSize (1,:) double {mustBeVector}
    end

    sizeA = size(A, dims);
    if ~all(sizeA == expectedSize)
        format = ['Argument size mismatch! Expected: [' repmat(' %1.0f', 1, numel(expectedSize)) '], Got: [' repmat(' %1.0f', 1, numel(sizeA)) ']!'];
        msg = sprintf(format, expectedSize, sizeA);
        throwAsCaller(MException("mustBeofSize:validationError", msg))
    end
end