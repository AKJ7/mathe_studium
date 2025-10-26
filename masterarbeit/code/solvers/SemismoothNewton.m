classdef SemismoothNewton < handle
    % SEMISMOOTHNEWTON Iteratively solve a variational problem using 
    % the semismooth Newton method

    properties(GetAccess=public, SetAccess=private)
        f (:,1) double {mustBeVector}
        E (:,:) double {mustBeMatrix}
        B (:,:) double {mustBeMatrix}
        phi_h (:,:) double {mustBeMatrix}
        epsilon {mustBePositive, mustBeNumeric}
        m_hash {mustBePositive, mustBeInteger}
        m_star {mustBePositive, mustBeInteger}
        G (:,:) {mustBeMatrix}
        K (:,:) {mustBeMatrix}
        maxIteration (1, 1) {mustBeInteger}
    end

    events (ListenAccess=public)
        stepCompleted 
    end
    
    methods
        function self = SemismoothNewton(f, E, B, phi_h, epsilon_lin, maxIteration)
            arguments
                f double {mustBeVector}
                E (:,:) double {mustBeMatrix}
                B (:,:) double {mustBeMatrix}
                phi_h (:,:) double {mustBeMatrix}
                epsilon_lin double {mustBePositive, mustBeNumeric}
                maxIteration (1,1) double {mustBePositive, mustBeInteger} = 100
            end
            self.f = f;
            self.E = E;
            self.B = B;
            self.phi_h = phi_h;
            self.epsilon = epsilon_lin;
            [self.m_hash, self.m_star] = size(self.B);
            self.maxIteration = maxIteration;
            zero_matrix = sparse(self.m_star, self.m_star);
            identity_matrix = speye(self.m_star);
            zero_matrix_2 = sparse(self.m_star, self.m_hash);
            self.K = [self.B', zero_matrix];
            self.G = [zero_matrix_2, identity_matrix];
        end

        function x = optimize(self, x_h0)
            arguments (Input)
                self SemismoothNewton
                x_h0 (:,1) double {mustBeVector}
            end
            arguments (Output)
                x (:, 1) double {mustBeVector}
            end
            m_hash = size(self.f, 1);
            E_dims = size(self.E);
            m_star = E_dims(2) - m_hash;
            phi_h_cols = size(self.phi_h, 1);
            x_dim = size(x_h0, 1);
            B_dims = size(self.B);

            assert(E_dims(1) == m_hash, "Mismatch size of E matrix. Expected: E " + ...
                "\\in R^{%dx%d}. Got R^{%dx%d}", m_hash, m_hash+m_star, ...
                E_dims(1), E_dims(2));
            assert((B_dims(1) == m_hash) & (B_dims(2) == m_star), "Mismatch size of B" + ...
                " matrix! Expected B \\in R^{%dx%d}. Got R^{%dx%d}", m_hash, m_star, ...
                B_dims(1), B_dims(2));
            assert(isvector(self.phi_h) & (phi_h_cols == m_star), "Mismatch size of phi_h " + ...
                "vector! Expect phi_h \\in R^{%d}. Got R^{%d}", m_star, phi_h_cols);
            assert(x_dim == m_star + m_hash, "Invalid size of initial value. " + ...
                "Expected: %d. Received: %d.", m_star + m_hash, x_dim);

            c_tilde_func = @(x) self.MinComplementarity((self.B' * x(1:m_hash)) - self.phi_h, x(m_hash + 1: x_dim));
            c_tilde_jac = @(x) self.MinComplementarityJacobian((self.B'*x(1:m_hash)) - self.phi_h, x(m_hash + 1: x_dim));
            residual = @(x) norm([self.f - self.E*x; c_tilde_func(x)]);
            x = x_h0;
            k = 1;
            x_h0_norm = residual(x_h0);
            threshold = self.epsilon * x_h0_norm;
            while true
                x_norm = residual(x);
                continue_condition = x_norm >= threshold;
                if (~continue_condition || k >= self.maxIteration)
                    notify(self, 'stepCompleted', IterativSolverEventData(k, x, x_norm, threshold));
                    break
                end
                J_k = [self.E; c_tilde_jac(x)];
                B_k = [self.f; (c_tilde_jac(x)*x) - c_tilde_func(x)];
                x = J_k \ B_k;
                notify(self, 'stepCompleted', IterativSolverEventData(k, x, x_norm, threshold));
                k = k + 1;
            end
        end

        function jacobian = MinComplementarityJacobian(self, x, y)
            arguments
                self SemismoothNewton
                x (:,1) double {mustBeVector}
                y (:,1) double {mustBeVector}
            end
            [x_cols, ~] = size(x);
            [y_cols, ~] = size(y);
            assert(x_cols == self.m_star, "Expected rows of X: %d, got: %d\n", self.m_star, x_cols);
            assert(y_cols == self.m_star, "Expected rows of Y: %d, got: %d\n", self.m_star, y_cols);
            jacobian = self.G;
            index = x <= y;
            jacobian(index, :) = self.K(index, :);
            % Slower alternative:
            % jacobian = sparse(self.m_star, self.m_star + self.m_hash);
            % for l=1:self.m_star
            %     if x(l) <= y(l)
            %         jacobian(l,:) = self.K(l,:);
            %     else
            %         jacobian(l,:) = self.G(l,:);
            %     end
            % end
        end
    end

    methods(Static)
        function ret = MinComplementarity(x, y)
            arguments
                x (:,1) double {mustBeVector}
                y (:,1) double {mustBeVector, mustBeSameLength(y, x, 1)}
            end
            ret = min(x, y);
        end
    end
end