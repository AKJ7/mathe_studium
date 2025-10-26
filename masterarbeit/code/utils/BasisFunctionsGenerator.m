verticesP1 = [0 0; 1 0; 0 1];
namesP1 = ["1", "r", "s"];

verticesP2 = [0 0; 1 0; 0 1; 0.5 0; 0.5 0.5; 0 0.5];
namesP2 = ["1", "r", "s", "r^2", "r*s", "s^2"];

verticesP3 = [0 0; 1 0; 0 1; 1/3 0; 2/3 1/3; 0 2/3; 2/3 0; 1/3 2/3; 0 1/3; 1/3 1/3];
namesP3 = ["1", "r", "s", "r^3", "r * s^2", "s^2", "r^2", "r^2 * s", "s^3", "r*s"];

verticesP4 = [0 0; 1 0; 0 1; 1/4 0; 3/4 1/4; 0 3/4; 2/4 0; 2/4 2/4; 0 2/4; 3/4 0; 1/4 3/4; 0 1/4; 1/4 1/4; 2/4 1/4; 1/4 2/4];
namesP4 = ["1", "r", "s", "r^4", "r * s^3", "s^2", "r^3", "r * s", "s^3", "r^2", "r^3 * s", "s^4", "r^2 * s^2", "r * s^2", "r^2 * s"];


function [A, X] = GenerateBasisFunctions(vertices, names)
    arguments
        vertices {mustBeMatrix}
        names (1, :) string {mustBeVector}
    end
    count = size(vertices, 1);
    A = zeros(count, count);
    X = zeros(count, count);
    basisFunctions = [];
    basisFunctionsSymb = [];
    basisFunctionsDerivR = [];
    basisFunctionsDerivS = [];
    for i=1:count 
        vertice = vertices(i,:);
        for j=1:count
            funcStr = strcat("@(r,s)", names(j));
            fh = str2func(funcStr);
            A(i, j) = fh(vertice(1,1), vertice(1,2));
        end
    end
    for i=1:count
        e_i = zeros(count, 1);
        e_i(i) = 1;
        x = A \ e_i;
        X(i, :) = x(:,1);
        res = "";
        for j=1:count
            if x(j) ~= 0 && norm(x(j)) >= 1E-8
                monoFunction = sprintf("%+g*%s", x(j), names(j));
                res = strcat(res, monoFunction);
            end
        end
        basisFunctions = [basisFunctions, res];
    end
    syms r s real;
    for i=1:count
        basisFunction = str2sym(basisFunctions(i));
        basisFunctionsSymb = [basisFunctionsSymb, basisFunction];
        diffR = diff(basisFunction, r);
        basisFunctionsDerivR = [basisFunctionsDerivR, diffR];
        diffS = diff(basisFunction, s);
        basisFunctionsDerivS = [basisFunctionsDerivS, diffS];
    end
    S = basisFunctionsSymb
    dSdr = basisFunctionsDerivR
    dSds = basisFunctionsDerivS
end

[A, Z] = GenerateBasisFunctions(verticesP4, namesP4);