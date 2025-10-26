function [y] = VectorLinspace(x1, x2, n)
    arguments
        x1 (:,1) double {mustBeVector} 
        x2 (:,1) double {mustBeVector, mustBeSameLength(x2, x1, 1)} 
        n {mustBeInteger, mustBePositive}
    end
    sizeX = size(x1, 1);
    y = zeros(sizeX, n);
    for i=1:sizeX
        y(i, :) = linspace(x1(i, 1), x2(i, 1), n);
    end
    y = y';
end