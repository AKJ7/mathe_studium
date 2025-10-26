function [dotsx, dotsy]= AssembleDofs(self)
    r = self.finiteElement.r;
    s = self.finiteElement.s;
    coordinates = self.mesh.coordinates;
    VX = coordinates(1,:);
    VY = coordinates(2,:);
    EToV = self.mesh.elements(1:3, :);
    va = EToV(1,:);
    vb = EToV(2,:);
    vc = EToV(3,:);
    dotsx = 0.5*(-(r+s)*VX(va)+(1+r)*VX(vb)+(1+s)*VX(vc));
    dotsy = 0.5*(-(r+s)*VY(va)+(1+r)*VY(vb)+(1+s)*VY(vc));
end