function [U, V, objective, iter_time] = THNMF(X, Options)
    % TH-NMF: Two-Stage Hypergraph Manifold-Prior Masked NMF
    X = X'; 
    [d, n] = size(X);
    c = Options.SelectClasses;
    
    % Stage I: Pre-computed Mask Generation
    
    [H, W, ~] = constructHW_Prob(X', Options.p); 
    
    invDe = spdiags(1./(sum(H, 2) + eps), 0, n, n); 
    S = H' * W * invDe * H;
    S = (S + S') / 2;
    
    D_vec = sum(S, 2);
    D_inv_sqrt = spdiags(1 ./ (sqrt(D_vec) + eps), 0, n, n);
    S_sym = D_inv_sqrt * S * D_inv_sqrt; 

    Y0 = zeros(n, c);
    for i = 1:Options.SampNum
        Y0(i, Options.SampGnd(i)) = 1;
    end
    
    gamma = 0.5; 
    tau_max = 5; 
    k = Options.k; 
    F = Y0;
    
    for tau = 1:tau_max
        TempF = F;
        for step = 1:k
            TempF = S_sym * TempF;
        end
        F = gamma * TempF + (1 - gamma) * Y0;
    end
    
    P_max = max(F, [], 2);
    P_max(P_max == 0) = 1; 
    P = F ./ repmat(P_max, 1, c);
    
    M = 1 - P;
    
    for i = 1:Options.SampNum
        M(i, :) = 1; 
        M(i, Options.SampGnd(i)) = 0; 
    end

    % Stage II: Mask-Guided NMF Optimization
    
    C = zeros(Options.SampNum, c);
    for i = 1:Options.SampNum
        C(i, Options.SampGnd(i)) = 1;
    end
    
    % Initialize variables
    U = rand(d, c);
    V = rand(n, c);
    beta = Options.beta; 
    objective = zeros(1, Options.maxIter);
    V(1:Options.SampNum, :) = C; 
    
    t_iter = tic; 
    
    for iter = 1:Options.maxIter
        recon_err = norm(X - U * V', 'fro')^2;
        mask_err  = beta * norm(M .* V, 'fro')^2; 
        objective(iter) = recon_err + mask_err;

        % Update U
        U_num = X * V;
        U_den = U * (V' * V);
        U = U .* (U_num ./ (U_den + eps));

        % Update V
        V_num = X' * U;
        V_den = V * (U' * U) + beta * (M .* M .* V);
        V = V .* (V_num ./ (V_den + eps));
    end
    
    iter_time = toc(t_iter); 
end